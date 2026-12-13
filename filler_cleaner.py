"""AI Filler-Word Detector & Surgical Auto-Cutter (Beats Cleanvoice AI / Descript, 100% local)."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List

from analyzer import analyze_audio, get_ffmpeg_exe, get_ffmpeg_filter_script_flag
from processor import _codec_args
from transcriber import _decode_to_16k_mono_float32, _get_model

DEFAULT_FILLERS = {
    # English verbal fillers
    "um", "uh", "uhm", "erm", "er", "ah", "ahh", "hmm", "hm", "umm", "uhh",
    # Arabic verbal fillers
    "يعني", "آه", "اه", "امم", "ممم", "ايه",
}


@dataclass(frozen=True)
class FillerHit:
    """A single detected verbal filler word with exact millisecond bounds."""

    word: str
    start_sec: float
    end_sec: float


@dataclass(frozen=True)
class FillerCleanResult:
    """Result of detecting and optionally cutting verbal filler words."""

    fillers_found: List[FillerHit]
    fillers_removed: int
    time_saved_sec: float
    output_path: str


def _normalize_word(raw: str) -> str:
    return re.sub(r"[^\w\u0600-\u06FF]+", "", raw.strip().lower())


def detect_fillers(
    audio_path: str | Path,
    *,
    model_size: str = "tiny",
    language: str | None = None,
    extra_fillers: set[str] | None = None,
) -> List[FillerHit]:
    """Detect verbal filler words with word-level Whisper timestamps."""
    src = Path(audio_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Audio file not found: {src}")

    vocab = set(DEFAULT_FILLERS)
    if extra_fillers:
        vocab |= {_normalize_word(w) for w in extra_fillers if _normalize_word(w)}

    audio_np = _decode_to_16k_mono_float32(src)
    model = _get_model(model_size)
    lang_arg = language.strip().lower() if language and language.strip() and language != "auto" else None
    raw_segments, _info = model.transcribe(audio_np, language=lang_arg, vad_filter=True, word_timestamps=True)

    hits: List[FillerHit] = []
    for seg in raw_segments:
        for w in getattr(seg, "words", None) or []:
            norm = _normalize_word(w.word)
            if norm in vocab and (w.end - w.start) >= 0.05:
                hits.append(
                    FillerHit(
                        word=w.word.strip(),
                        start_sec=round(float(w.start), 3),
                        end_sec=round(float(w.end), 3),
                    )
                )
    return hits


def remove_fillers(
    audio_path: str | Path,
    output_path: str | Path,
    *,
    model_size: str = "tiny",
    language: str | None = None,
    extra_fillers: set[str] | None = None,
) -> FillerCleanResult:
    """Detect and surgically cut filler words out of an audio file using FFmpeg concat."""
    src = Path(audio_path).resolve()
    dst = Path(output_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)

    metrics = analyze_audio(src)
    duration = metrics.duration_sec
    hits = detect_fillers(src, model_size=model_size, language=language, extra_fillers=extra_fillers)

    if not hits or duration <= 0.1:
        # No fillers detected — copy cleanly without reading entire file into RAM
        shutil.copyfile(src, dst)
        return FillerCleanResult(fillers_found=[], fillers_removed=0, time_saved_sec=0.0, output_path=str(dst))

    # Build keep-ranges by inverting filler hits (with small 20 ms safety margin)
    keep: List[tuple[float, float]] = []
    cursor = 0.0
    for h in hits:
        cut_start = max(cursor, h.start_sec - 0.02)
        cut_end = min(duration, h.end_sec + 0.02)
        if cut_start - cursor >= 0.04:
            keep.append((cursor, cut_start))
        cursor = max(cursor, cut_end)
    if duration - cursor >= 0.04:
        keep.append((cursor, duration))

    if not keep:
        shutil.copyfile(src, dst)
        return FillerCleanResult(fillers_found=hits, fillers_removed=0, time_saved_sec=0.0, output_path=str(dst))

    # Build FFmpeg atrim + 12ms anti-click afade + concat filtergraph via -filter_complex_script (safe on 100+ fillers!)
    parts: List[str] = []
    labels: List[str] = []
    for i, (s, e) in enumerate(keep):
        seg_dur = max(0.04, e - s)
        fd = min(0.012, seg_dur * 0.25)
        f_out_st = max(0.0, seg_dur - fd)
        parts.append(
            f"[0:a]atrim=start={s:.3f}:end={e:.3f},asetpts=PTS-STARTPTS,"
            f"afade=t=in:st=0:d={fd:.4f},afade=t=out:st={f_out_st:.4f}:d={fd:.4f}[s{i}]"
        )
        labels.append(f"[s{i}]")
    fc = ";\n".join(parts) + f";\n{''.join(labels)}concat=n={len(keep)}:v=0:a=1[out]"

    from presets import get_preset

    ffmpeg = get_ffmpeg_exe()
    codec = _codec_args(dst, get_preset("youtube"))
    with tempfile.TemporaryDirectory(prefix="aura_fillers_") as tmp:
        fc_file = Path(tmp) / "fillers.ffscript"
        fc_file.write_text(fc, encoding="utf-8")
        cmd = [
            ffmpeg, "-hide_banner", "-y", "-i", str(src),
            get_ffmpeg_filter_script_flag(), str(fc_file), "-map", "[out]",
            *codec, str(dst),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Filler removal failed (rc={proc.returncode}):\n{proc.stderr[-600:]}")

    after = analyze_audio(dst)
    saved = max(0.0, round(duration - after.duration_sec, 2))
    return FillerCleanResult(
        fillers_found=hits,
        fillers_removed=len(hits),
        time_saved_sec=saved,
        output_path=str(dst),
    )
