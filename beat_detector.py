"""Pure-NumPy Dual-Band Spectral-Flux Beat, BPM & Energy Peak Detector (Zero SciPy/Librosa)."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

from analyzer import get_ffmpeg_exe

BEAT_SR = 22050
N_FFT = 1024
HOP = 256


@dataclass(frozen=True)
class BeatAnalysis:
    """Detected tempo, beat grid, high-impact drops, onsets, and peak energy timestamp."""

    bpm: float
    confidence: float
    duration_sec: float
    beats_sec: List[float]
    strong_beats_sec: List[float]
    onsets_sec: List[float]
    peak_energy_sec: float
    suggested_cuts: List[Dict[str, float | str]]


def _decode_22k_mono(src: Path) -> np.ndarray:
    ffmpeg = get_ffmpeg_exe()
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        "-i", str(src), "-vn", "-ac", "1", "-ar", str(BEAT_SR),
        "-f", "f32le", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _moving_median_and_std(arr: np.ndarray, radius: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(arr)
    if n == 0:
        return arr, arr
    padded = np.pad(arr, (radius, radius), mode="reflect")
    win = np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1)
    return np.median(win, axis=1), np.std(win, axis=1)


def analyze_beats(
    media_path: str | Path,
    *,
    sensitivity: float = 1.25,
    min_onset_gap_sec: float = 0.25,
) -> BeatAnalysis:
    """Compute vectorized dual-band spectral flux, BPM (65-175), DP beat grid & strong drops."""
    src = Path(media_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Media file not found: {src}")

    y = _decode_22k_mono(src)
    duration_sec = round(len(y) / float(BEAT_SR), 3) if len(y) > 0 else 0.0
    if len(y) < N_FFT * 2:
        return BeatAnalysis(120.0, 0.0, duration_sec, [], [], [], round(duration_sec * 0.3, 2), [])

    frame_rate = BEAT_SR / float(HOP)  # ~86.13 Hz
    hann = np.hanning(N_FFT).astype(np.float32)
    padded = np.pad(y, (N_FFT // 2, N_FFT // 2), mode="constant")
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP]
    mag = np.abs(np.fft.rfft(frames * hann, axis=1))
    freqs = np.fft.rfftfreq(N_FFT, d=1.0 / BEAT_SR)

    # Log-compressed dual-band half-wave rectified spectral flux
    log_mag = np.log1p(10.0 * mag)
    flux = np.maximum(0.0, np.diff(log_mag, axis=0, prepend=log_mag[:1]))
    sub_mask = (freqs >= 30.0) & (freqs < 180.0)
    mid_mask = (freqs >= 180.0) & (freqs <= 5500.0)

    onset_env = (
        1.4 * np.mean(flux[:, sub_mask], axis=1)
        + 1.0 * np.mean(flux[:, mid_mask], axis=1)
    ).astype(np.float64)

    max_o = float(np.max(onset_env))
    if max_o > 1e-9:
        onset_env /= max_o

    # Peak RMS energy timestamp (great for Thumbnail frame picking!)
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    margin = min(len(frame_rms) // 8, int(frame_rate * 0.4))
    inner = frame_rms[margin : len(frame_rms) - margin] if len(frame_rms) > 2 * margin + 1 else frame_rms
    peak_idx = int(np.argmax(inner)) + margin
    peak_energy_sec = round(min(max(0.2, peak_idx / frame_rate), max(0.2, duration_sec - 0.2)), 2)

    # Adaptive peak picking for raw onsets
    radius = max(3, int(round(0.18 * frame_rate)))
    med, std = _moving_median_and_std(onset_env, radius)
    thresh = med + sensitivity * np.maximum(std, 0.02)
    min_gap_frames = max(2, int(round(min_onset_gap_sec * frame_rate)))

    onsets_idx: List[int] = []
    n_f = len(onset_env)
    for i in range(1, n_f - 1):
        if onset_env[i] > thresh[i] and onset_env[i] >= onset_env[i - 1] and onset_env[i] >= onset_env[i + 1]:
            if not onsets_idx or (i - onsets_idx[-1]) >= min_gap_frames:
                onsets_idx.append(i)
            elif onset_env[i] > onset_env[onsets_idx[-1]]:
                onsets_idx[-1] = i
    onsets_sec = [round(i / frame_rate, 3) for i in onsets_idx]

    # Autocorrelation BPM estimator (65 - 175 BPM with gentle 120 BPM perceptual prior)
    o_zero = onset_env - np.mean(onset_env)
    fft_len = 1 << (2 * n_f - 1).bit_length()
    spec_o = np.fft.rfft(o_zero, n=fft_len)
    ac = np.fft.irfft(spec_o * np.conj(spec_o), n=fft_len)[:n_f]
    if ac[0] > 1e-9:
        ac = ac / ac[0]

    min_lag = max(4, int(round(frame_rate * 60.0 / 175.0)))
    max_lag = min(n_f - 2, int(round(frame_rate * 60.0 / 65.0)))
    if max_lag <= min_lag:
        bpm = 120.0
        confidence = 0.0
        period_frames = max(10, int(round(frame_rate * 0.5)))
    else:
        lags = np.arange(min_lag, max_lag + 1)
        bpms = 60.0 * frame_rate / lags
        prior = np.exp(-0.5 * (np.log2(bpms / 120.0) / 0.65) ** 2)
        weighted = np.maximum(0.0, ac[lags]) * prior
        best_pos = int(np.argmax(weighted))
        period_frames = int(lags[best_pos])
        # Parabolic sub-frame refinement for high-accuracy BPM
        if 0 < best_pos < len(weighted) - 1:
            y0, y1, y2 = weighted[best_pos - 1], weighted[best_pos], weighted[best_pos + 1]
            denom = y0 - 2.0 * y1 + y2
            delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-9 else 0.0
            exact_lag = period_frames + float(np.clip(delta, -0.5, 0.5))
        else:
            exact_lag = float(period_frames)
        bpm = round(float(60.0 * frame_rate / max(exact_lag, 1.0)), 1)
        confidence = round(float(np.clip(ac[period_frames] * 1.4, 0.0, 1.0)), 3)

    # Ellis-style DP Beat Grid Alignment
    beats_idx: List[int] = []
    if n_f > period_frames and period_frames >= 4:
        scores = np.copy(onset_env)
        backlink = np.full(n_f, -1, dtype=np.int32)
        tightness = 18.0
        w_lo = max(1, int(round(period_frames * 0.55)))
        w_hi = max(w_lo + 1, int(round(period_frames * 1.65)))
        offsets = np.arange(w_lo, w_hi + 1)
        penalties = -tightness * (np.log(offsets / float(period_frames)) ** 2)

        for t in range(w_lo, n_f):
            p_end = t - w_lo + 1
            p_start = max(0, t - w_hi)
            prev_slice = scores[p_start:p_end]
            pen_slice = penalties[: len(prev_slice)][::-1]
            cand = prev_slice + pen_slice
            best_rel = int(np.argmax(cand))
            if cand[best_rel] > 0.0:
                scores[t] = onset_env[t] + cand[best_rel]
                backlink[t] = p_start + best_rel

        tail_start = max(0, n_f - int(round(period_frames * 1.5)))
        cur = tail_start + int(np.argmax(scores[tail_start:]))
        while cur >= 0:
            beats_idx.append(cur)
            cur = int(backlink[cur])
        beats_idx.reverse()

    beats_sec = [round(i / frame_rate, 3) for i in beats_idx]

    # Identify strong beats (every 4th beat or high-flux transient > P80)
    p80 = float(np.percentile(onset_env[beats_idx], 75)) if beats_idx else 0.5
    strong_beats_sec = [
        round(idx / frame_rate, 3)
        for pos, idx in enumerate(beats_idx)
        if pos % 4 == 0 or onset_env[idx] >= p80
    ]

    suggested_cuts = plan_beat_cuts_from_beats(beats_sec, strong_beats_sec, duration_sec)

    return BeatAnalysis(
        bpm=bpm,
        confidence=confidence,
        duration_sec=duration_sec,
        beats_sec=beats_sec,
        strong_beats_sec=strong_beats_sec,
        onsets_sec=onsets_sec,
        peak_energy_sec=peak_energy_sec,
        suggested_cuts=suggested_cuts,
    )


def plan_beat_cuts_from_beats(
    beats_sec: List[float],
    strong_beats_sec: List[float],
    duration_sec: float,
    *,
    mode: str = "every_2_beats",
    min_shot_sec: float = 0.85,
    max_shot_sec: float = 3.8,
) -> List[Dict[str, float | str]]:
    """Convert beat timestamps into clean montage cut points with suggested SFX triggers."""
    if duration_sec <= 0.5:
        return []
    if mode == "strong_drops" and len(strong_beats_sec) >= 2:
        pts = list(strong_beats_sec)
    elif mode == "every_beat" and len(beats_sec) >= 2:
        pts = list(beats_sec)
    else:
        pts = beats_sec[::2] if len(beats_sec) >= 4 else list(beats_sec)

    cuts: List[Dict[str, float | str]] = []
    cursor = 0.0
    strong_set = set(strong_beats_sec)
    for bt in pts:
        if bt - cursor < min_shot_sec:
            continue
        if duration_sec - bt < 0.45:
            break
        sfx = "sub_boom" if bt in strong_set else "whoosh"
        cuts.append({"start": round(cursor, 2), "end": round(bt, 2), "sfx": sfx})
        cursor = bt
    if duration_sec - cursor >= 0.4:
        cuts.append({"start": round(cursor, 2), "end": round(duration_sec, 2), "sfx": "none"})
    # Enforce max_shot_sec split if sparse audio
    final_cuts: List[Dict[str, float | str]] = []
    for c in cuts:
        s, e = float(c["start"]), float(c["end"])
        while e - s > max_shot_sec + 0.5:
            mid = round(s + max_shot_sec, 2)
            final_cuts.append({"start": round(s, 2), "end": mid, "sfx": "whoosh"})
            s = mid
        final_cuts.append({"start": round(s, 2), "end": round(e, 2), "sfx": str(c["sfx"])})
    return final_cuts
