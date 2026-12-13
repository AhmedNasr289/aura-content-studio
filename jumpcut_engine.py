"""Synchronized A/V Video Jump-Cut Dead-Air, False-Start Retake & Filler Remover (Silero VAD v6 ONNX)."""

from __future__ import annotations

import difflib
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

from analyzer import analyze_audio, get_ffmpeg_exe, get_ffmpeg_filter_script_flag
from transcriber import _decode_to_16k_mono_float32, _get_model
from vad_engine import analyze_speech_vad


@dataclass(frozen=True)
class JumpCutResult:
    """Summary of an automated synchronized video/audio jump-cut pass."""

    output_path: str
    original_duration_sec: float
    new_duration_sec: float
    time_saved_sec: float
    cuts_applied: int
    retakes_pruned: int
    vad_engine: str = "silero_vad_v6_onnx"
    keep_ranges: Tuple[Tuple[float, float], ...] = ()
    jumpcut_bypassed: bool = False


def _detect_false_start_retakes(
    src: Path,
    *,
    model_size: str = "tiny",
    language: str | None = None,
    precomputed_segments: Sequence[Tuple[float, float, str]] | None = None,
) -> List[Tuple[float, float]]:
    """Detect consecutive duplicate/false-start spoken takes via precomputed segments or Whisper + prefix similarity."""
    if precomputed_segments is not None:
        segs = [(float(s), float(e), str(t).strip().lower()) for s, e, t in precomputed_segments if str(t).strip()]
    else:
        audio_np = _decode_to_16k_mono_float32(src)
        model = _get_model(model_size)
        lang_arg = language.strip().lower() if language and language.strip() and language != "auto" else None
        raw_segs, _info = model.transcribe(audio_np, language=lang_arg, vad_filter=True)
        segs = [(float(s.start), float(s.end), s.text.strip().lower()) for s in raw_segs if s.text.strip()]

    retakes: List[Tuple[float, float]] = []
    for i in range(len(segs) - 1):
        s1, e1, t1 = segs[i]
        _s2, _e2, t2 = segs[i + 1]
        words1 = t1.split()
        words2 = t2.split()
        if len(words1) < 3 or len(words2) < 3:
            continue
        prefix1 = " ".join(words1[:4])
        prefix2 = " ".join(words2[:4])
        sim = max(
            difflib.SequenceMatcher(None, prefix1, prefix2).ratio(),
            difflib.SequenceMatcher(None, t1, t2).ratio(),
        )
        if sim >= 0.72:
            retakes.append((s1, e1))
    return retakes


def _merge_cut_intervals(intervals: List[Tuple[float, float]], duration: float, pad_sec: float = 0.10) -> List[Tuple[float, float]]:
    """Convert raw silence/retake intervals into safe padded keep-ranges (preserves breaths/word tails)."""
    if not intervals:
        return [(0.0, duration)]

    cuts: List[Tuple[float, float]] = []
    for s, e in sorted(intervals):
        cs = max(0.0, s + pad_sec)
        ce = min(duration, e - pad_sec)
        if ce - cs >= 0.15:
            cuts.append((cs, ce))

    if not cuts:
        return [(0.0, duration)]

    merged: List[Tuple[float, float]] = [cuts[0]]
    for cs, ce in cuts[1:]:
        if cs <= merged[-1][1] + 0.05:
            merged[-1] = (merged[-1][0], max(merged[-1][1], ce))
        else:
            merged.append((cs, ce))

    keep: List[Tuple[float, float]] = []
    cursor = 0.0
    for cs, ce in merged:
        if cs - cursor >= 0.12:
            keep.append((round(cursor, 3), round(cs, 3)))
        cursor = max(cursor, ce)
    if duration - cursor >= 0.12:
        keep.append((round(cursor, 3), round(duration, 3)))

    return keep or [(0.0, duration)]


def _coalesce_segments_to_limit(keep: List[Tuple[float, float]], max_segments: int = 85) -> List[Tuple[float, float]]:
    """Never truncate the end of a long video! Merge shortest gaps first until under max_segments."""
    segs = list(keep)
    while len(segs) > max_segments:
        min_idx = 0
        min_gap = float("inf")
        for i in range(len(segs) - 1):
            gap = segs[i + 1][0] - segs[i][1]
            if gap < min_gap:
                min_gap = gap
                min_idx = i
        segs[min_idx] = (segs[min_idx][0], segs[min_idx + 1][1])
        segs.pop(min_idx + 1)
    return segs


def _quantize_keep_ranges(keep: List[Tuple[float, float]], duration: float, fps: int = 30) -> List[Tuple[float, float]]:
    """Quantize keep-ranges to exact video frame boundaries so A/V and remapped captions stay locked."""
    if fps <= 0:
        return keep
    out: List[Tuple[float, float]] = []
    for s, e in keep:
        qs = max(0.0, round(round(s * fps) / fps, 3))
        qe = min(round(duration, 3), round(round(e * fps) / fps, 3))
        if qe - qs >= 0.12:
            if out and qs <= out[-1][1] + (1.0 / fps):
                out[-1] = (out[-1][0], max(out[-1][1], qe))
            else:
                out.append((qs, qe))
    return out or [(0.0, round(duration, 3))]


def jumpcut_media(
    input_path: str | Path,
    output_path: str | Path,
    *,
    is_video: bool = True,
    noise_db: float = -36.0,
    min_silence_sec: float = 0.65,
    pad_sec: float = 0.10,
    prune_retakes: bool = True,
    model_size: str = "tiny",
    language: str | None = None,
    vad_profile: str = "balanced",
    fps: int = 30,
    max_cut_ratio: float = 0.65,
    min_kept_sec: float = 3.0,
    precomputed_segments: Sequence[Tuple[float, float, str]] | None = None,
) -> JumpCutResult:
    """Remove dead air (Silero VAD v6 ONNX) & false-start retakes with synchronized A/V trim + over-trim guard."""
    src = Path(input_path).resolve()
    dst = Path(output_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)

    orig_metrics = analyze_audio(src)
    duration = orig_metrics.duration_sec
    if duration <= 0.5:
        shutil.copyfile(src, dst)
        return JumpCutResult(
            str(dst), duration, duration, 0.0, 0, 0, "passthrough",
            keep_ranges=((0.0, round(duration, 3)),), jumpcut_bypassed=True,
        )

    vad = analyze_speech_vad(
        src,
        profile=vad_profile,
        min_silence_sec_override=min_silence_sec,
        noise_db_fallback=noise_db,
    )
    silences = vad.silence_ranges
    retakes = (
        _detect_false_start_retakes(
            src, model_size=model_size, language=language, precomputed_segments=precomputed_segments
        )
        if prune_retakes
        else []
    )

    keep = _merge_cut_intervals(silences, duration, pad_sec=pad_sec)
    if retakes:
        refined: List[Tuple[float, float]] = []
        for ks, ke in keep:
            segs = [(ks, ke)]
            for rs, re_ in retakes:
                next_segs: List[Tuple[float, float]] = []
                for a, b in segs:
                    if re_ <= a or rs >= b:
                        next_segs.append((a, b))
                    else:
                        if rs - a >= 0.12:
                            next_segs.append((a, rs))
                        if b - re_ >= 0.12:
                            next_segs.append((re_, b))
                segs = next_segs
            refined.extend(segs)
        if refined:
            keep = refined

    # Safely coalesce shortest gaps instead of truncating the tail of long videos!
    keep = _coalesce_segments_to_limit(keep, max_segments=85)
    if is_video:
        keep = _quantize_keep_ranges(keep, duration, fps=fps)

    kept_total = sum(e - s for s, e in keep)

    # Over-Trim Guardrail: never collapse non-speech / B-roll / music slices to <3s or >65% removed
    min_required = min(duration, max(min_kept_sec, (1.0 - max_cut_ratio) * duration))
    if duration >= min_kept_sec and kept_total < min_required:
        shutil.copyfile(src, dst)
        return JumpCutResult(
            str(dst), round(duration, 2), round(duration, 2), 0.0, 0, 0, vad.engine,
            keep_ranges=((0.0, round(duration, 3)),), jumpcut_bypassed=True,
        )

    if len(keep) == 1 and (duration - kept_total) < 0.25:
        shutil.copyfile(src, dst)
        return JumpCutResult(
            str(dst), round(duration, 2), round(duration, 2), 0.0, 0, len(retakes), vad.engine,
            keep_ranges=((0.0, round(duration, 3)),), jumpcut_bypassed=False,
        )

    ffmpeg = get_ffmpeg_exe()
    fc_parts: List[str] = []
    concat_inputs: List[str] = []

    for idx, (s, e) in enumerate(keep):
        seg_dur = max(0.05, e - s)
        fade_d = min(0.015, seg_dur / 4.0)
        fade_out_st = max(0.0, seg_dur - fade_d)
        if is_video:
            fc_parts.append(f"[0:v]trim=start={s:.3f}:end={e:.3f},setpts=PTS-STARTPTS[v{idx}]")
            fc_parts.append(
                f"[0:a]atrim=start={s:.3f}:end={e:.3f},asetpts=PTS-STARTPTS,"
                f"afade=t=in:st=0:d={fade_d:.3f},afade=t=out:st={fade_out_st:.3f}:d={fade_d:.3f}[a{idx}]"
            )
            concat_inputs.append(f"[v{idx}][a{idx}]")
        else:
            fc_parts.append(
                f"[0:a]atrim=start={s:.3f}:end={e:.3f},asetpts=PTS-STARTPTS,"
                f"afade=t=in:st=0:d={fade_d:.3f},afade=t=out:st={fade_out_st:.3f}:d={fade_d:.3f}[a{idx}]"
            )
            concat_inputs.append(f"[a{idx}]")

    with tempfile.TemporaryDirectory(prefix="aura_jc_") as tmp:
        fc_file = Path(tmp) / "jumpcut.ffscript"
        if is_video:
            fc = ";\n".join(fc_parts) + f";\n{''.join(concat_inputs)}concat=n={len(keep)}:v=1:a=1[vout][aout]"
            fc_file.write_text(fc, encoding="utf-8")
            cmd = [
                ffmpeg, "-hide_banner", "-y", "-i", str(src),
                get_ffmpeg_filter_script_flag(), str(fc_file), "-map", "[vout]", "-map", "[aout]",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-movflags", "+faststart",
                "-c:a", "aac", "-b:a", "192k", str(dst),
            ]
        else:
            fc = ";\n".join(fc_parts) + f";\n{''.join(concat_inputs)}concat=n={len(keep)}:v=0:a=1[aout]"
            fc_file.write_text(fc, encoding="utf-8")
            codec = ["-c:a", "pcm_s24le"] if dst.suffix.lower() == ".wav" else ["-c:a", "libmp3lame", "-b:a", "192k"]
            cmd = [ffmpeg, "-hide_banner", "-y", "-i", str(src), get_ffmpeg_filter_script_flag(), str(fc_file), "-map", "[aout]", *codec, str(dst)]

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Jump-cut render failed (rc={proc.returncode}):\n{proc.stderr[-700:]}")

    new_m = analyze_audio(dst)
    saved = max(0.0, round(duration - new_m.duration_sec, 2))
    return JumpCutResult(
        output_path=str(dst),
        original_duration_sec=round(duration, 2),
        new_duration_sec=round(new_m.duration_sec, 2),
        time_saved_sec=saved,
        cuts_applied=max(0, len(keep) - 1),
        retakes_pruned=len(retakes),
        vad_engine=vad.engine,
        keep_ranges=tuple((round(s, 3), round(e, 3)) for s, e in keep),
        jumpcut_bypassed=False,
    )
