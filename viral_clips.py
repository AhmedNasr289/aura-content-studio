"""AI Viral Clip & Hook Finder + 1-Click Multi-Platform Creator Bundle."""

from __future__ import annotations

import re
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

from analyzer import get_ffmpeg_exe
from creator_kit import build_creator_pack
from presets import ProcessingOptions, get_preset
from processor import process_voice
from segments import detect_speech_segments, format_audacity_labels, format_youtube_chapters
from transcriber import TranscriptSegment, transcribe_audio

HOOK_WORDS = {
    "secret", "mistake", "never", "always", "best", "worst", "truth", "why", "how",
    "stop", "actually", "nobody", "million", "percent", "hack", "tip", "lesson",
    "changed", "important", "listen", "imagine", "first", "finally", "wait",
    "watch", "proven", "warning", "shocking", "money", "free", "discover", "instant",
    # Arabic hook words
    "سر", "السر", "غلط", "أفضل", "ليه", "إزاي", "الحقيقة", "مهم", "أهم",
    "احذر", "توقف", "نصيحة", "فعلا", "تخيل", "مفاجأة", "كارثة", "ببلاش",
}


@dataclass(frozen=True)
class ViralClip:
    """A high-retention clip candidate ranked by hook strength."""

    rank: int
    start_sec: float
    end_sec: float
    duration_sec: float
    score: int  # 0 to 100
    reason: str
    hook_text: str


def _score_window(text: str, duration: float) -> tuple[int, str]:
    score = 52
    reasons: List[str] = []
    clean_text = text.strip()

    if "?" in clean_text or "؟" in clean_text:
        score += 14
        reasons.append("curiosity question")
    if re.search(r"\d+", clean_text):
        score += 10
        reasons.append("concrete number/stat")
    if "!" in clean_text:
        score += 8
        reasons.append("high energy")

    raw_tokens = [re.sub(r"[^\w\u0600-\u06FF]+", "", w.lower()) for w in clean_text.split()]
    words = {w for w in raw_tokens if w}
    hits = words & HOOK_WORDS
    if hits:
        score += min(18, len(hits) * 6)
        reasons.append(f"hook words ({', '.join(sorted(hits)[:3])})")

    # Strong opening hook bonus (first 6 words grab attention immediately)
    opening_words = set(raw_tokens[:6])
    if (opening_words & HOOK_WORDS) or ("?" in " ".join(clean_text.split()[:7])) or ("؟" in " ".join(clean_text.split()[:7])):
        score += 7
        reasons.append("strong 3s opener")

    # Clean sentence completion bonus
    if clean_text and clean_text[-1] in ".!?؟":
        score += 4

    if 15.0 <= duration <= 55.0:
        score += 10
        reasons.append("ideal Shorts length")
    elif 8.0 <= duration < 15.0:
        score += 4
        reasons.append("punchy micro-Short")
    elif duration < 6.0:
        score -= 8

    final = max(25, min(99, score))
    return final, (", ".join(reasons) if reasons else "clean standalone thought")


def _overlap_ratio(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    if inter <= 0.0:
        return 0.0
    min_dur = max(0.1, min(a_end - a_start, b_end - b_start))
    return inter / min_dur


def rank_viral_clips_from_segments(
    segments: Sequence[TranscriptSegment],
    *,
    max_clips: int = 3,
    min_dur: float = 12.0,
    target_dur: float = 28.0,
    max_dur: float = 55.0,
    max_overlap: float = 0.25,
    audio_path: str | Path | None = None,
    total_duration_sec: float = 0.0,
) -> List[ViralClip]:
    """Sliding-start viral hook ranker with NMS deduplication & short/no-speech fallbacks (zero Whisper call)."""
    limit = max(1, min(10, int(max_clips)))
    segs = list(segments)

    if not segs:
        if audio_path and Path(audio_path).is_file():
            acoustic = detect_speech_segments(audio_path)
            if acoustic:
                merged_ac: List[ViralClip] = []
                for idx, s in enumerate(acoustic[:limit]):
                    merged_ac.append(
                        ViralClip(
                            rank=idx + 1,
                            start_sec=round(s.start_sec, 2),
                            end_sec=round(s.end_sec, 2),
                            duration_sec=round(s.duration_sec, 2),
                            score=72 - idx * 3,
                            reason="clear continuous speech section",
                            hook_text=f"Spoken highlight ({s.start_sec:.1f}s - {s.end_sec:.1f}s)",
                        )
                    )
                return merged_ac
        # Last-resort clean even-split fallback (for non-speech / B-roll / short synthetic videos)
        if total_duration_sec >= 1.5:
            n_slices = min(limit, max(1, int(total_duration_sec // max(4.0, min_dur * 0.5))))
            slice_len = total_duration_sec / n_slices
            return [
                ViralClip(
                    rank=k + 1,
                    start_sec=round(k * slice_len, 2),
                    end_sec=round(min(total_duration_sec, (k + 1) * slice_len), 2),
                    duration_sec=round(min(total_duration_sec, (k + 1) * slice_len) - k * slice_len, 2),
                    score=68 - k * 4,
                    reason="high-energy visual highlight slice",
                    hook_text=f"Visual highlight #{k + 1}",
                )
                for k in range(n_slices)
            ]
        return []

    # Sliding-start candidate generator (tests both crisp target_dur and extended max_dur windows)
    candidates: List[tuple[int, float, float, str, str]] = []
    n = len(segs)
    for i in range(n):
        w_start = segs[i].start_sec
        texts: List[str] = []
        emitted_target = False
        for j in range(i, n):
            w_end = segs[j].end_sec
            texts.append(segs[j].text)
            dur = round(w_end - w_start, 2)
            if dur > max_dur and j > i:
                break
            is_last = j == n - 1
            if (not emitted_target and dur >= target_dur) or (is_last and dur >= min(min_dur, 2.5)):
                combined = " ".join(texts).strip()
                sc, reason = _score_window(combined, dur)
                candidates.append((sc, w_start, w_end, reason, combined[:220]))
                if dur >= target_dur:
                    emitted_target = True
            elif emitted_target and dur >= min(max_dur - 5.0, target_dur + 16.0):
                combined = " ".join(texts).strip()
                sc, reason = _score_window(combined, dur)
                candidates.append((sc, w_start, w_end, reason, combined[:220]))
                break

    if not candidates:
        # Short transcript (< min_dur): emit full spoken span as Rank #1
        combined = " ".join(s.text for s in segs).strip()
        w_start, w_end = segs[0].start_sec, segs[-1].end_sec
        sc, reason = _score_window(combined, max(0.5, w_end - w_start))
        candidates.append((sc, w_start, w_end, reason, combined[:220]))

    # Sort descending by score, tie-break by closeness to ideal 28s Shorts length
    candidates.sort(key=lambda c: (c[0], -abs((c[2] - c[1]) - target_dur)), reverse=True)

    # Non-Maximum Suppression (NMS): keep strictly distinct clips (overlap <= max_overlap)
    chosen: List[tuple[int, float, float, str, str]] = []
    for cand in candidates:
        if len(chosen) >= limit:
            break
        _, cs, ce, _, _ = cand
        if any(_overlap_ratio(cs, ce, ps, pe) > max_overlap for _, ps, pe, _, _ in chosen):
            continue
        chosen.append(cand)

    return [
        ViralClip(
            rank=idx + 1,
            start_sec=round(c[1], 2),
            end_sec=round(c[2], 2),
            duration_sec=round(max(0.2, c[2] - c[1]), 2),
            score=c[0],
            reason=c[3],
            hook_text=c[4],
        )
        for idx, c in enumerate(chosen)
    ]


def find_viral_clips(
    audio_path: str | Path,
    *,
    model_size: str = "tiny",
    language: str | None = None,
    max_clips: int = 3,
) -> List[ViralClip]:
    """Identify the top high-retention viral clip windows from any audio/video file."""
    tr = transcribe_audio(audio_path, model_size=model_size, language=language)
    return rank_viral_clips_from_segments(tr.segments, max_clips=max_clips, audio_path=audio_path)


def extract_clip(
    audio_path: str | Path,
    start_sec: float,
    end_sec: float,
    output_path: str | Path,
) -> Path:
    """Extract an exact time window from an audio file with clean fade-in/out."""
    src = Path(audio_path).resolve()
    dst = Path(output_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    dur = max(0.2, end_sec - start_sec)
    fade_out_start = max(0.0, dur - 0.15)
    ffmpeg = get_ffmpeg_exe()
    ext = dst.suffix.lower()
    codec = ["-c:a", "pcm_s24le"] if ext == ".wav" else ["-c:a", "libmp3lame", "-b:a", "192k"]
    cmd = [
        ffmpeg, "-hide_banner", "-y",
        "-ss", f"{max(0.0, start_sec):.3f}",
        "-to", f"{end_sec:.3f}",
        "-i", str(src),
        "-af", f"afade=t=in:st=0:d=0.08,afade=t=out:st={fade_out_start:.3f}:d=0.15",
        *codec, str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Clip extraction failed (rc={proc.returncode}):\n{proc.stderr[-500:]}")
    return dst


def build_multi_platform_bundle(
    input_path: str | Path,
    output_zip_path: str | Path,
    *,
    title: str = "AURA Episode",
    targets: List[str] | None = None,
    options: ProcessingOptions | None = None,
) -> Path:
    """Master one recording into a ready-to-publish ZIP for YouTube, Podcast, Shorts + Labels + Notes."""
    src = Path(input_path).resolve()
    dst_zip = Path(output_zip_path).resolve()
    dst_zip.parent.mkdir(parents=True, exist_ok=True)
    chosen = targets or ["youtube", "podcast", "shorts_reels"]

    with tempfile.TemporaryDirectory(prefix="aura_bundle_") as tmp:
        tdir = Path(tmp)
        first_metrics = {}
        first_master: Path | None = None
        produced: List[Path] = []

        for t_name in chosen:
            preset = get_preset(t_name)
            out_f = tdir / f"{src.stem}_{t_name}.{preset.default_format}"
            res = process_voice(src, preset, out_f, options=options)
            produced.append(out_f)
            if first_master is None:
                first_master = out_f
                first_metrics = {
                    "integrated_lufs": res.after.integrated_lufs,
                    "true_peak_dbtp": res.after.true_peak_dbtp,
                    "duration_sec": res.after.duration_sec,
                }

        # Audacity Labels + YouTube Chapters + Creator Notes
        assert first_master is not None
        segs = detect_speech_segments(first_master)
        labels_file = tdir / f"{src.stem}_audacity_labels.txt"
        labels_file.write_text(format_audacity_labels(segs), encoding="utf-8")
        chapters = format_youtube_chapters(segs)
        pack = build_creator_pack(
            title=title,
            preset=chosen[0],
            transcript="",
            chapters=chapters,
            metrics=first_metrics,
        )
        notes_file = tdir / f"{src.stem}_creator_notes.md"
        notes_file.write_text(
            f"# {title}\n\n## YouTube Description\n\n{pack['youtube_description']}\n\n"
            f"## Podcast Show Notes\n\n{pack['podcast_show_notes']}\n\n"
            f"## Social Caption\n\n{pack['social_caption']}\n",
            encoding="utf-8",
        )
        produced.extend([labels_file, notes_file])

        with zipfile.ZipFile(dst_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in produced:
                zf.write(item, arcname=item.name)

    return dst_zip
