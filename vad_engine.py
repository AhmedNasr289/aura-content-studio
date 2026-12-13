"""Neural Speech-Activity Detector powered by bundled Silero VAD v6 ONNX (438x RT on CPU, mod-512 padded)."""

from __future__ import annotations

import importlib.util
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from analyzer import get_ffmpeg_exe

VAD_SR = 16000
_VAD_AVAIL_CACHE: bool | None = None

VAD_PROFILES: Dict[str, Dict[str, float | int | str]] = {
    "tight": {
        "label": "Tight Viral Shorts",
        "threshold": 0.52,
        "neg_threshold": 0.38,
        "min_silence_duration_ms": 320,
        "speech_pad_ms": 70,
        "min_speech_duration_ms": 180,
        "best_for": "TikTok, Shorts, Reels & fast-paced punchy edits",
        "pro_tip": "Cuts breaths & micro-pauses >0.32s for hyper-retention pacing.",
    },
    "balanced": {
        "label": "Balanced YouTube / Tutorial",
        "threshold": 0.45,
        "neg_threshold": 0.30,
        "min_silence_duration_ms": 550,
        "speech_pad_ms": 110,
        "min_speech_duration_ms": 220,
        "best_for": "YouTube talking-head, courses & explainers",
        "pro_tip": "Preserves natural rhythm while removing awkward >0.55s dead air.",
    },
    "natural": {
        "label": "Natural Podcast / Story",
        "threshold": 0.38,
        "neg_threshold": 0.22,
        "min_silence_duration_ms": 850,
        "speech_pad_ms": 160,
        "min_speech_duration_ms": 250,
        "best_for": "Podcasts, audiobooks & relaxing storytelling",
        "pro_tip": "Leaves dramatic breathing room intact; only trims long pauses >0.85s.",
    },
}


@dataclass(frozen=True)
class VADAnalysis:
    """Neural voice-activity analysis summary with speech/silence intervals and cadence stats."""

    speech_ranges: List[Tuple[float, float]]
    silence_ranges: List[Tuple[float, float]]
    frame_probs: np.ndarray
    duration_sec: float
    speech_ratio: float
    avg_pause_sec: float
    long_pause_count: int
    engine: str
    profile: str


def pad_to_multiple(audio: np.ndarray, window: int = 512) -> np.ndarray:
    """Pad 1D audio cleanly to an exact multiple of `window` samples (required by SileroVADModel)."""
    rem = len(audio) % window
    if rem == 0:
        return audio
    return np.pad(audio, (0, window - rem), mode="constant")


def _decode_16k_mono(src: Path) -> np.ndarray:
    ffmpeg = get_ffmpeg_exe()
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        "-i", str(src), "-vn", "-ac", "1", "-ar", str(VAD_SR),
        "-f", "f32le", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _fallback_silencedetect(
    src: Path,
    duration_sec: float,
    *,
    noise_db: float = -36.0,
    min_silence_sec: float = 0.55,
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    ffmpeg = get_ffmpeg_exe()
    cmd = [
        ffmpeg, "-hide_banner", "-i", str(src),
        "-af", f"silencedetect=noise={noise_db:.1f}dB:d={min_silence_sec:.2f}",
        "-f", "null", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    silences: List[Tuple[float, float]] = []
    if proc.returncode == 0:
        cur_start: float | None = None
        for line in proc.stderr.splitlines():
            ms = re.search(r"silence_start:\s*([0-9\.]+)", line)
            if ms:
                cur_start = float(ms.group(1))
                continue
            me = re.search(r"silence_end:\s*([0-9\.]+)", line)
            if me:
                s_end = float(me.group(1))
                silences.append((round(cur_start if cur_start is not None else 0.0, 3), round(s_end, 3)))
                cur_start = None
        if cur_start is not None and duration_sec > cur_start:
            silences.append((round(cur_start, 3), round(duration_sec, 3)))

    speech: List[Tuple[float, float]] = []
    cursor = 0.0
    for ss, se in silences:
        if ss - cursor >= 0.15:
            speech.append((round(cursor, 3), round(ss, 3)))
        cursor = max(cursor, se)
    if duration_sec - cursor >= 0.15:
        speech.append((round(cursor, 3), round(duration_sec, 3)))
    return speech, silences


def _invert_speech_to_silences(
    speech_ranges: List[Tuple[float, float]],
    duration_sec: float,
    min_silence_sec: float,
) -> List[Tuple[float, float]]:
    if not speech_ranges:
        return [(0.0, round(duration_sec, 3))] if duration_sec >= min_silence_sec else []
    silences: List[Tuple[float, float]] = []
    cursor = 0.0
    for s, e in speech_ranges:
        if s - cursor >= min_silence_sec:
            silences.append((round(cursor, 3), round(s, 3)))
        cursor = max(cursor, e)
    if duration_sec - cursor >= min_silence_sec:
        silences.append((round(cursor, 3), round(duration_sec, 3)))
    return silences


def is_silero_vad_available() -> bool:
    """Fast (<2 ms) cached check verifying bundled Silero VAD v6 ONNX + onnxruntime without loading ONNX session."""
    global _VAD_AVAIL_CACHE
    if _VAD_AVAIL_CACHE is not None:
        return _VAD_AVAIL_CACHE
    try:
        if importlib.util.find_spec("onnxruntime") is None:
            _VAD_AVAIL_CACHE = False
            return False
        from faster_whisper.utils import get_assets_path

        onnx_path = Path(get_assets_path()) / "silero_vad_v6.onnx"
        _VAD_AVAIL_CACHE = onnx_path.is_file()
        return _VAD_AVAIL_CACHE
    except Exception:
        _VAD_AVAIL_CACHE = False
        return False


def _extract_speech_ranges_from_probs(
    probs: np.ndarray,
    duration_sec: float,
    *,
    threshold: float,
    neg_threshold: float,
    min_speech_ms: int,
    min_silence_ms: int,
    speech_pad_ms: int,
) -> List[Tuple[float, float]]:
    """Single-pass hysteresis timestamp extraction directly from Silero VAD v6 frame probabilities (32 ms/frame)."""
    frame_sec = 512.0 / float(VAD_SR)
    pad_sec = speech_pad_ms / 1000.0
    min_sp_sec = min_speech_ms / 1000.0
    min_sil_frames = max(1, int(round((min_silence_ms / 1000.0) / frame_sec)))

    triggered = False
    speech_start = 0
    temp_end = 0
    raw: List[Tuple[float, float]] = []

    for i, p in enumerate(probs):
        if p >= threshold and temp_end:
            temp_end = 0
        if p >= threshold and not triggered:
            triggered = True
            speech_start = i
            continue
        if triggered and p < neg_threshold:
            if not temp_end:
                temp_end = i
            if (i - temp_end) >= min_sil_frames:
                s_sec = max(0.0, speech_start * frame_sec - pad_sec)
                e_sec = min(duration_sec, temp_end * frame_sec + pad_sec)
                if e_sec - s_sec >= min_sp_sec:
                    raw.append((round(s_sec, 3), round(e_sec, 3)))
                triggered = False
                temp_end = 0

    if triggered:
        s_sec = max(0.0, speech_start * frame_sec - pad_sec)
        e_sec = duration_sec
        if e_sec - s_sec >= min_sp_sec:
            raw.append((round(s_sec, 3), round(e_sec, 3)))

    # Merge any overlapping padded intervals cleanly
    merged: List[Tuple[float, float]] = []
    for s, e in raw:
        if merged and s <= merged[-1][1] + 0.02:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def analyze_speech_vad(
    audio_path: str | Path,
    *,
    profile: str = "balanced",
    min_silence_sec_override: float | None = None,
    noise_db_fallback: float = -36.0,
) -> VADAnalysis:
    """Run bundled Silero VAD v6 ONNX once (mod-512 padded!) with automatic acoustic fallback for non-speech."""
    src = Path(audio_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Audio/video file not found: {src}")

    prof_key = profile if profile in VAD_PROFILES else "balanced"
    cfg = VAD_PROFILES[prof_key]
    min_sil_ms = int(round(min_silence_sec_override * 1000)) if min_silence_sec_override is not None else int(cfg["min_silence_duration_ms"])
    min_sil_sec = max(0.15, min_sil_ms / 1000.0)

    audio = _decode_16k_mono(src)
    duration_sec = round(len(audio) / float(VAD_SR), 3) if len(audio) > 0 else 0.0
    if duration_sec <= 0.1:
        return VADAnalysis([], [], np.zeros(0, dtype=np.float32), 0.0, 0.0, 0.0, 0, "empty", prof_key)

    engine = "ffmpeg_silencedetect_fallback"
    speech_ranges: List[Tuple[float, float]] = []
    silences: List[Tuple[float, float]] = []
    frame_probs = np.zeros(max(1, (len(audio) + 511) // 512), dtype=np.float32)

    try:
        from faster_whisper.vad import get_vad_model

        vad_model = get_vad_model()
        padded = pad_to_multiple(audio.astype(np.float32), 512)
        probs = vad_model(padded)
        frame_probs = np.asarray(probs, dtype=np.float32).reshape(-1)

        speech_ranges = _extract_speech_ranges_from_probs(
            frame_probs,
            duration_sec,
            threshold=float(cfg["threshold"]),
            neg_threshold=float(cfg["neg_threshold"]),
            min_speech_ms=int(cfg["min_speech_duration_ms"]),
            min_silence_ms=min_sil_ms,
            speech_pad_ms=int(cfg["speech_pad_ms"]),
        )
        if speech_ranges:
            silences = _invert_speech_to_silences(speech_ranges, duration_sec, min_sil_sec)
            engine = "silero_vad_v6_onnx"
    except Exception:
        speech_ranges = []

    # Smart guard: if Silero saw zero human speech on non-silent audio (e.g. synthetic tones/music), fall back
    if not speech_ranges and float(np.max(np.abs(audio))) > 0.015:
        speech_ranges, silences = _fallback_silencedetect(
            src, duration_sec, noise_db=noise_db_fallback, min_silence_sec=min_sil_sec
        )
        n_frames = max(1, len(audio) // 512)
        trimmed = audio[: n_frames * 512].reshape(n_frames, 512)
        rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
        peak_rms = max(float(np.percentile(rms, 95)), 1e-4)
        frame_probs = np.clip((rms / peak_rms) * 1.4, 0.0, 1.0).astype(np.float32)
        engine = "ffmpeg_silencedetect_fallback"

    speech_total = sum(max(0.0, e - s) for s, e in speech_ranges)
    speech_ratio = round(min(1.0, speech_total / max(duration_sec, 1e-6)), 3)
    pause_durs = [max(0.0, e - s) for s, e in silences]
    avg_pause = round(sum(pause_durs) / len(pause_durs), 3) if pause_durs else 0.0
    long_pauses = sum(1 for d in pause_durs if d >= 0.75)

    return VADAnalysis(
        speech_ranges=speech_ranges,
        silence_ranges=silences,
        frame_probs=frame_probs,
        duration_sec=duration_sec,
        speech_ratio=speech_ratio,
        avg_pause_sec=avg_pause,
        long_pause_count=long_pauses,
        engine=engine,
        profile=prof_key,
    )
