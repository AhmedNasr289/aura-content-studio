"""Speech segment detection (Silero VAD v6 ONNX + acoustic fallback), Audacity Labels, and YouTube Chapters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

from analyzer import analyze_audio
from vad_engine import analyze_speech_vad


@dataclass(frozen=True)
class SpeechSegment:
    """A continuous spoken section bounded by silence."""

    index: int
    start_sec: float
    end_sec: float
    duration_sec: float
    label: str


def _format_timestamp(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def detect_speech_segments(
    audio_path: str | Path,
    *,
    noise_db: float = -38.0,
    min_silence_sec: float = 0.8,
    min_segment_sec: float = 0.4,
    vad_profile: str = "balanced",
) -> List[SpeechSegment]:
    """Detect spoken segments separated by pauses using Silero VAD v6 ONNX with acoustic fallback."""
    src = Path(audio_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Audio file not found: {src}")

    metrics = analyze_audio(src)
    duration = metrics.duration_sec
    if duration <= 0.0:
        return []

    vad = analyze_speech_vad(
        src,
        profile=vad_profile,
        min_silence_sec_override=min_silence_sec,
        noise_db_fallback=noise_db,
    )

    segments: List[SpeechSegment] = []
    idx = 1
    for s_start, s_end in vad.speech_ranges:
        seg_dur = s_end - s_start
        if seg_dur >= min_segment_sec:
            segments.append(
                SpeechSegment(
                    index=idx,
                    start_sec=round(s_start, 3),
                    end_sec=round(s_end, 3),
                    duration_sec=round(seg_dur, 3),
                    label=f"Section {idx}",
                )
            )
            idx += 1

    return segments


def format_audacity_labels(segments: List[SpeechSegment]) -> str:
    """Format segments as tab-separated Audacity Labels (.txt) for File -> Import -> Labels."""
    lines = [f"{s.start_sec:.6f}\t{s.end_sec:.6f}\t{s.label}" for s in segments]
    return "\n".join(lines) + ("\n" if lines else "")


def format_youtube_chapters(segments: List[SpeechSegment]) -> str:
    """Format segments as YouTube description timestamp chapters."""
    if not segments:
        return "00:00 Intro\n"
    lines = [f"{_format_timestamp(s.start_sec)} {s.label}" for s in segments]
    if not lines[0].startswith("00:00"):
        lines.insert(0, "00:00 Intro")
    return "\n".join(lines) + "\n"
