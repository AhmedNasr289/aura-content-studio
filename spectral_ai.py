"""Psychoacoustic 6-Band Spectral AI Analyzer, Multi-Window F0 Estimator, Mains Hum Detector & Adaptive EQ Architect."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import numpy as np

from analyzer import analyze_audio, get_ffmpeg_exe
from neural_enhancer import build_dehum_filters, detect_mains_hum_hz


@dataclass(frozen=True)
class SpectralProfile:
    """Measured psychoacoustic voice timbre, spectral balance, hum status & precision Adaptive EQ."""

    f0_hz: float
    voice_register: str
    band_scores: Dict[str, int]  # 0-100 visual display scores for 6 bands
    band_rel_db: Dict[str, float]  # relative dB vs vocal core (180-1200 Hz)
    mud_excess_db: float
    harshness_excess_db: float
    sibilance_excess_db: float
    air_deficit_db: float
    recommended_highpass_hz: int
    adaptive_eq_filters: List[str]
    spectral_insights: List[str]
    detected_hum_hz: int | None = None
    warmth_deficit_db: float = 0.0
    timbre_score: int = 85


def _decode_48k_window(path: Path, *, start_sec: float = 0.0, dur_sec: float = 8.0) -> np.ndarray:
    ffmpeg = get_ffmpeg_exe()
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error"]
    if start_sec > 0.0:
        cmd.extend(["-ss", f"{start_sec:.2f}"])
    cmd.extend([
        "-t", f"{dur_sec:.1f}", "-i", str(path),
        "-vn", "-ac", "1", "-ar", "48000", "-f", "f32le", "-",
    ])
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _decode_representative_48k(path: Path) -> np.ndarray:
    """Decode up to 3 representative windows (start, middle, 75%) for long recordings so intros don't skew timbre."""
    try:
        dur = analyze_audio(path).duration_sec
    except Exception:
        dur = 0.0
    if dur <= 18.0:
        seg = _decode_48k_window(path, start_sec=0.0, dur_sec=16.0)
        return seg if len(seg) > 0 else np.zeros(48000, dtype=np.float32)

    chunks = [
        _decode_48k_window(path, start_sec=0.0, dur_sec=8.0),
        _decode_48k_window(path, start_sec=max(0.0, dur * 0.45), dur_sec=8.0),
        _decode_48k_window(path, start_sec=max(0.0, dur * 0.78), dur_sec=8.0),
    ]
    valid = [c for c in chunks if len(c) > 0]
    return np.concatenate(valid) if valid else np.zeros(48000, dtype=np.float32)


def _estimate_f0_hz(samples: np.ndarray, sr: int = 48000) -> float:
    """Estimate median fundamental vocal pitch (F0) on voiced frames via autocorrelation."""
    frame_len = int(sr * 0.04)  # 40 ms frames
    hop = int(sr * 0.02)
    min_lag = int(sr / 360.0)  # 360 Hz upper bound
    max_lag = int(sr / 70.0)   # 70 Hz lower bound

    if len(samples) < frame_len * 2:
        return 145.0

    rms_all = float(np.sqrt(np.mean(samples * samples) + 1e-12))
    thresh = max(1e-4, rms_all * 0.55)

    f0s: List[float] = []
    step_frames = max(1, ((len(samples) - frame_len) // hop) // 140)
    idx = 0
    for start in range(0, len(samples) - frame_len, hop * step_frames):
        frame = samples[start : start + frame_len]
        rms = float(np.sqrt(np.mean(frame * frame) + 1e-12))
        if rms < thresh:
            continue
        x = frame - np.mean(frame)
        corr = np.correlate(x, x, mode="full")[len(x) - 1 :]
        if corr[0] <= 1e-9:
            continue
        seg = corr[min_lag:max_lag]
        if len(seg) == 0:
            continue
        peak_i = int(np.argmax(seg))
        clarity = float(seg[peak_i] / corr[0])
        if clarity > 0.35:
            f0s.append(sr / float(min_lag + peak_i))
        idx += 1
        if idx >= 140:
            break

    if not f0s:
        return 145.0
    return round(float(np.median(f0s)), 1)


def analyze_spectral_profile(audio_path: str | Path) -> SpectralProfile:
    """Run multi-window 6-band psychoacoustic FFT + F0 estimation + 50/60 Hz hum check + precision Adaptive EQ."""
    src = Path(audio_path).resolve()
    samples = _decode_representative_48k(src)
    sr = 48000

    # Detect electrical 50/60 Hz mains hum (works across ALL denoise modes, not only GTCRN!)
    samples_16k = samples[::3] if len(samples) >= 3 else samples
    hum_hz = detect_mains_hum_hz(samples_16k, sr=16000)

    # Keep only active speech frames so silence doesn't distort spectral balance
    frame_len = 2048
    hop = 1024
    win = np.hanning(frame_len).astype(np.float32)
    rms_global = float(np.sqrt(np.mean(samples * samples) + 1e-12))
    gate = max(1e-5, rms_global * 0.45)

    psd_accum = np.zeros(frame_len // 2 + 1, dtype=np.float64)
    active_count = 0
    for start in range(0, max(1, len(samples) - frame_len), hop):
        fr = samples[start : start + frame_len]
        if len(fr) < frame_len:
            break
        if float(np.sqrt(np.mean(fr * fr) + 1e-12)) < gate:
            continue
        mag = np.abs(np.fft.rfft(fr * win))
        psd_accum += mag * mag
        active_count += 1

    if active_count == 0:
        mag = np.abs(np.fft.rfft(samples[:frame_len] * win)) if len(samples) >= frame_len else np.ones(frame_len // 2 + 1)
        psd = mag * mag + 1e-12
    else:
        psd = (psd_accum / active_count) + 1e-12

    freqs = np.fft.rfftfreq(frame_len, d=1.0 / sr)

    def _band_db(lo: float, hi: float) -> float:
        mask = (freqs >= lo) & (freqs < hi)
        if not np.any(mask):
            return -90.0
        return float(10.0 * np.log10(np.mean(psd[mask]) + 1e-12))

    core_db = _band_db(180.0, 1200.0)
    raw_bands = {
        "rumble": _band_db(20.0, 80.0) - core_db,
        "warmth": _band_db(80.0, 220.0) - core_db,
        "mud": _band_db(220.0, 450.0) - core_db,
        "presence": _band_db(2200.0, 4500.0) - core_db,
        "sibilance": _band_db(5500.0, 9000.0) - core_db,
        "air": _band_db(9000.0, 18000.0) - core_db,
    }

    band_scores = {
        k: int(max(8, min(100, round((v + 34.0) / 38.0 * 100.0))))
        for k, v in raw_bands.items()
    }

    f0_hz = _estimate_f0_hz(samples, sr)
    if f0_hz < 120.0:
        register = "Deep Bass / Low Baritone"
        rec_hp = 62
    elif f0_hz < 175.0:
        register = "Warm Baritone / Alto"
        rec_hp = 76
    else:
        register = "Tenor / Bright Soprano"
        rec_hp = 90

    # Reference studio vocal curve offsets relative to 180-1200 Hz vocal core
    warmth_deficit = round(max(0.0, (-13.5) - raw_bands["warmth"]), 1)
    mud_excess = round(max(0.0, raw_bands["mud"] - (-2.0)), 1)
    harsh_excess = round(max(0.0, raw_bands["presence"] - (-14.0)), 1)
    sib_excess = round(max(0.0, raw_bands["sibilance"] - (-20.0)), 1)
    air_deficit = round(max(0.0, (-26.0) - raw_bands["air"]), 1)

    adaptive_filters: List[str] = []
    insights: List[str] = [
        f"Voice Pitch F0 ≈ {f0_hz:.0f} Hz ({register}) -> adaptive rumble cut at {rec_hp} Hz protects natural chest warmth."
    ]

    # Surgical 50/60 Hz electrical hum notches (protects RNNoise & clean-booth modes too!)
    if hum_hz in (50, 60):
        adaptive_filters.extend(build_dehum_filters(hum_hz))
        insights.append(f"Detected {hum_hz} Hz electrical mains hum -> surgical 4-harmonic notch cleanup applied.")

    # Thin/tinny microphone warmth restoration (Neumann-style organic chest fullness)
    if warmth_deficit >= 2.0:
        boost = min(2.6, round(warmth_deficit * 0.28, 1))
        adaptive_filters.append(f"lowshelf=f=135:g={boost:.1f}:t=s:w=0.68")
        insights.append(f"Detected thin low-end (-{warmth_deficit:.1f} dB) -> adding +{boost:.1f} dB organic vocal chest warmth.")

    if mud_excess >= 1.5:
        cut = min(3.5, round(mud_excess * 0.45, 1))
        adaptive_filters.append(f"equalizer=f=290:t=q:w=1.3:g=-{cut:.1f}")
        insights.append(f"Detected +{mud_excess:.1f} dB boxiness around 290 Hz -> surgical -{cut:.1f} dB mud cleanup.")

    if harsh_excess >= 2.0:
        cut = min(3.2, round(harsh_excess * 0.36, 1))
        adaptive_filters.append(f"equalizer=f=3200:t=q:w=1.4:g=-{cut:.1f}")
        insights.append(f"Detected +{harsh_excess:.1f} dB ear-fatigue harshness (2.2-4.5 kHz) -> soothing -{cut:.1f} dB dip.")

    if sib_excess >= 2.5:
        cut = min(2.8, round(sib_excess * 0.30, 1))
        adaptive_filters.append(f"equalizer=f=6800:t=q:w=1.6:g=-{cut:.1f}")
        insights.append(f"Detected sharp sibilance (5.5-9 kHz) -> silky -{cut:.1f} dB de-ess polish at 6.8 kHz.")

    if air_deficit >= 3.0:
        boost = min(2.6, round(air_deficit * 0.26, 1))
        adaptive_filters.append(f"highshelf=f=10800:g={boost:.1f}:t=s:w=0.65")
        insights.append(f"Detected dull high-end rolloff -> adding +{boost:.1f} dB studio air restoration at 10.8 kHz.")

    if len(insights) == 1:
        insights.append("Well-balanced studio vocal timbre across all 6 psychoacoustic bands.")

    # Perceptual Vocal Timbre Score (0-100)
    timbre = 100.0
    timbre -= min(18.0, mud_excess * 2.8)
    timbre -= min(22.0, harsh_excess * 3.2)
    timbre -= min(16.0, sib_excess * 2.5)
    timbre -= min(14.0, air_deficit * 1.4)
    timbre -= min(12.0, warmth_deficit * 1.6)
    if hum_hz:
        timbre -= 10.0
    timbre_score = int(max(25, min(100, round(timbre))))

    return SpectralProfile(
        f0_hz=f0_hz,
        voice_register=register,
        band_scores=band_scores,
        band_rel_db={k: round(v, 1) for k, v in raw_bands.items()},
        mud_excess_db=mud_excess,
        harshness_excess_db=harsh_excess,
        sibilance_excess_db=sib_excess,
        air_deficit_db=air_deficit,
        recommended_highpass_hz=rec_hp,
        adaptive_eq_filters=adaptive_filters,
        spectral_insights=insights,
        detected_hum_hz=hum_hz,
        warmth_deficit_db=warmth_deficit,
        timbre_score=timbre_score,
    )


@dataclass(frozen=True)
class ResonancePeak:
    """Detected narrowband room/mic resonance peak for Dynamic EQ taming."""

    zone: str
    freq_hz: int
    prominence_db: float
    threshold_lin: float
    range_val: float
    ratio: float
    ffmpeg_filter: str


@dataclass(frozen=True)
class DynamicDeEssPlan:
    """Auto-calibrated dynamic sibilance soothe parameters (6.2-7.8 kHz adynamicequalizer)."""

    fc_hz: int
    threshold_lin: float
    range_val: float
    spike_db: float
    sibilant_detected: bool
    ffmpeg_filter: str


@dataclass(frozen=True)
class PerceptualComparison:
    """Loudness-matched, zero-volume-bias Before vs After perceptual mastering scorecard + 10-band EQ curves."""

    before_score: float
    after_score: float
    net_improvement: float
    naturalness_pct: int
    before_match_gain_db: float
    verdict: str
    before_pillars: Dict[str, float]
    after_pillars: Dict[str, float]
    resonances_before: int
    resonances_after: int
    before_curve_10: Dict[str, float] = field(default_factory=dict)
    after_curve_10: Dict[str, float] = field(default_factory=dict)
    target_curve_10: Dict[str, float] = field(default_factory=dict)
    band_centers_hz: List[int] = field(default_factory=list)


def detect_dynamic_resonances(
    audio_path_or_samples: str | Path | np.ndarray,
    sr: int = 48000,
) -> List[ResonancePeak]:
    """Detect narrowband boxiness (220-550 Hz) & harshness (2100-5200 Hz) resonances for FFmpeg adynamicequalizer."""
    if isinstance(audio_path_or_samples, np.ndarray):
        samples = audio_path_or_samples
    else:
        samples = _decode_representative_48k(Path(audio_path_or_samples).resolve())

    x = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    n_fft, hop = 4096, 2048
    if len(x) < n_fft:
        return []
    win = np.hanning(n_fft).astype(np.float32)
    win_energy = float(np.sum(win * win))
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    act = frames[rms >= max(1e-5, float(np.percentile(rms, 70)) * 0.45)]
    if len(act) == 0:
        act = frames

    psd = np.mean(np.abs(np.fft.rfft(act * win, axis=1)) ** 2, axis=0) + 1e-15
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    centers = 100.0 * (2.0 ** (np.arange(43) / 6.0))
    band_db = np.full(len(centers), -100.0, dtype=np.float64)
    band_lin_rms = np.zeros(len(centers), dtype=np.float64)

    for i, fc in enumerate(centers):
        lo, hi = fc / (2.0 ** (1.0 / 12.0)), fc * (2.0 ** (1.0 / 12.0))
        m = (freqs >= lo) & (freqs <= hi)
        if np.any(m):
            band_db[i] = 10.0 * np.log10(float(np.mean(psd[m])) + 1e-15)
            band_lin_rms[i] = float(np.sqrt(2.0 * np.sum(psd[m]) / (n_fft * win_energy) + 1e-15))

    prom = np.zeros_like(band_db)
    for i in range(len(centers)):
        lo_i, hi_i = max(0, i - 3), min(len(centers), i + 4)
        nbrs = np.concatenate([band_db[lo_i:i], band_db[i + 1 : hi_i]])
        prom[i] = band_db[i] - float(np.median(nbrs)) if len(nbrs) else 0.0

    peaks: List[ResonancePeak] = []
    # Note FFmpeg 7.1 adynamicequalizer mode=cutabove polarity: release=engage time, attack=recovery time, max_cut = 2*range!
    for zname, zlo, zhi, q_val, atk, rel, min_prom in (
        ("boxiness",  220.0,  550.0, 3.0, 32, 12, 2.8),
        ("harshness", 2100.0, 5200.0, 3.6, 24, 8, 2.8),
    ):
        z_idx = np.where((centers >= zlo) & (centers <= zhi))[0]
        if len(z_idx) == 0:
            continue
        best_i = int(z_idx[int(np.argmax(prom[z_idx]))])
        p_db = float(prom[best_i])
        if p_db < min_prom:
            continue
        fc = int(round(centers[best_i]))
        thr = round(float(np.clip(band_lin_rms[best_i] * 0.70, 0.004, 0.18)), 4)
        rng_val = round(float(np.clip(p_db * 0.30, 1.0, 2.4)), 2)
        ratio_val = round(float(np.clip(2.2 + p_db * 0.35, 2.8, 4.8)), 1)
        flt = (
            f"adynamicequalizer=dfrequency={fc}:dqfactor={q_val}:tfrequency={fc}:tqfactor={q_val}:"
            f"threshold={thr:.4f}:ratio={ratio_val}:range={rng_val}:attack={atk}:release={rel}:mode=cutabove:auto=off"
        )
        peaks.append(ResonancePeak(zname, fc, round(p_db, 1), thr, rng_val, ratio_val, flt))
    return peaks


def calibrate_dynamic_sibilance(
    audio_path_or_samples: str | Path | np.ndarray,
    sr: int = 48000,
) -> DynamicDeEssPlan:
    """Auto-calibrate FFmpeg 7.1 adynamicequalizer dynamic sibilance soothe (6.2-7.8 kHz; 0 dB on airy vowels!)."""
    if isinstance(audio_path_or_samples, np.ndarray):
        samples = audio_path_or_samples
    else:
        samples = _decode_representative_48k(Path(audio_path_or_samples).resolve())

    x = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    n_win = max(256, int(round(0.020 * sr)))  # 20 ms frames
    hop = n_win // 2
    if len(x) < n_win * 4:
        return DynamicDeEssPlan(
            fc_hz=7000, threshold_lin=0.04, range_val=2.0, spike_db=0.0, sibilant_detected=False,
            ffmpeg_filter="adynamicequalizer=dfrequency=7000:dqfactor=1.35:dftype=bandpass:tfrequency=7000:tqfactor=1.85:tftype=bell:threshold=0.0400:ratio=6.0:range=2.00:attack=20:release=5:mode=cutabove:auto=off",
        )

    # 2nd-order analytic bandpass detector (fc=6900 Hz, Q=1.35) matching FFmpeg adynamicequalizer detector
    n_fft_sig = 1 << int(np.ceil(np.log2(len(x))))
    freqs_full = np.fft.rfftfreq(n_fft_sig, d=1.0 / float(sr))
    w0 = 2.0 * np.pi * 6900.0 / float(sr)
    alpha = np.sin(w0) / (2.0 * 1.35)
    cw0 = np.cos(w0)
    b0, b1, b2 = alpha, 0.0, -alpha
    a0, a1, a2 = 1.0 + alpha, -2.0 * cw0, 1.0 - alpha
    ejw = np.exp(-1j * (2.0 * np.pi * freqs_full / float(sr)))
    h_bp = (b0 + b1 * ejw + b2 * ejw * ejw) / (a0 + a1 * ejw + a2 * ejw * ejw)
    sib_sig = np.fft.irfft(np.fft.rfft(x, n=n_fft_sig) * h_bp, n=n_fft_sig)[: len(x)].astype(np.float32)

    raw_fr = np.lib.stride_tricks.sliding_window_view(x, n_win)[::hop]
    sib_fr = np.lib.stride_tricks.sliding_window_view(sib_sig, n_win)[::hop]
    raw_rms = np.sqrt(np.mean(raw_fr * raw_fr, axis=1) + 1e-12)
    sib_rms = np.sqrt(np.mean(sib_fr * sib_fr, axis=1) + 1e-12)

    act_mask = raw_rms >= max(1e-5, float(np.percentile(raw_rms, 80)) * 0.25)
    act_sib = sib_rms[act_mask] if int(np.sum(act_mask)) >= 5 else sib_rms

    p60 = float(np.percentile(act_sib, 60)) + 1e-9
    p80 = float(np.percentile(act_sib, 80)) + 1e-9
    p97 = float(np.percentile(act_sib, 97)) + 1e-9
    spike_db = round(float(20.0 * np.log10(p97 / p60)), 2)

    # Locate speaker's exact sibilance centroid (6200-7800 Hz) from top 8% sibilant frames
    top_cut = float(np.percentile(act_sib, 92))
    top_idx = np.where(act_mask & (sib_rms >= top_cut))[0]
    fc_sib = 7000
    if len(top_idx) >= 2:
        win = np.hanning(n_win).astype(np.float32)
        psd_top = np.mean(np.abs(np.fft.rfft(raw_fr[top_idx] * win, n=1024, axis=1)) ** 2, axis=0)
        f1024 = np.fft.rfftfreq(1024, d=1.0 / float(sr))
        m_sib = (f1024 >= 6200.0) & (f1024 <= 7800.0)
        if np.any(m_sib) and float(np.sum(psd_top[m_sib])) > 1e-12:
            fc_sib = int(round(float(np.sum(f1024[m_sib] * psd_top[m_sib]) / np.sum(psd_top[m_sib]))))
            fc_sib = max(6200, min(7800, fc_sib))

    sibilant = spike_db >= 5.0
    if sibilant:
        thr = float(np.clip(max(p80 * 2.4, min(p97 * 0.35, p80 * 4.0)), 0.004, 0.25))
        max_cut_db = float(np.clip(4.5 + (spike_db - 5.0) * 0.25, 5.0, 7.6))
    else:
        thr = float(np.clip(max(p97 * 1.6, p80 * 3.0), 0.004, 0.25))
        max_cut_db = 4.0

    # FFmpeg 7.1 calibrated scale: actual_max_cut_db = 2.0 * range; release=5ms engage, attack=20ms smooth recovery
    rng_val = round(max_cut_db / 2.0, 2)
    flt = (
        f"adynamicequalizer=dfrequency={fc_sib}:dqfactor=1.35:dftype=bandpass:"
        f"tfrequency={fc_sib}:tqfactor=1.85:tftype=bell:"
        f"threshold={thr:.4f}:ratio=6.0:range={rng_val:.2f}:attack=20:release=5:mode=cutabove:auto=off"
    )
    return DynamicDeEssPlan(
        fc_hz=fc_sib,
        threshold_lin=round(thr, 4),
        range_val=rng_val,
        spike_db=spike_db,
        sibilant_detected=sibilant,
        ffmpeg_filter=flt,
    )


def compare_loudness_matched(
    before_path: str | Path,
    after_path: str | Path,
    *,
    target_profile: str | None = None,
) -> PerceptualComparison:
    """Compute loudness-matched (zero-volume-bias) Before vs After Perceptual Scorecard + 10-band EQ curves."""
    from eq_matcher import (
        BAND_CENTERS,
        BAND_NAMES,
        BAND_WEIGHTS,
        STUDIO_TARGET_CURVE_10,
        compute_10band_curve_from_samples,
        load_reference_profiles,
    )

    sr = 48000
    bef_s = _decode_representative_48k(Path(before_path).resolve())
    aft_s = _decode_representative_48k(Path(after_path).resolve())

    # Evaluate tonal balance against the actual target studio reference curve when available
    target_vec = STUDIO_TARGET_CURVE_10
    if target_profile:
        try:
            profs = load_reference_profiles()
            if target_profile in profs:
                t_raw = np.array([float(profs[target_profile].curve_db[bn]) for bn in BAND_NAMES], dtype=np.float64)
                target_vec = t_raw - float(np.sum(t_raw * BAND_WEIGHTS) / np.sum(BAND_WEIGHTS))
        except Exception:
            target_vec = STUDIO_TARGET_CURVE_10

    def _eval(x: np.ndarray) -> tuple[float, Dict[str, float], np.ndarray, float, int]:
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        if len(x) < 4096:
            x = np.pad(x, (0, 4096 - len(x)), mode="constant")
        frames = np.lib.stride_tricks.sliding_window_view(x, 2048)[::1024]
        rms_db = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1) + 1e-12) + 1e-12)
        p85, p05 = float(np.percentile(rms_db, 85)), float(np.percentile(rms_db, 5))
        snr_db = max(0.0, p85 - p05)

        act_mask = rms_db >= (p85 - 12.0)
        act_rms = float(np.sqrt(np.mean(frames[act_mask] ** 2) + 1e-12)) if np.any(act_mask) else float(np.sqrt(np.mean(x * x) + 1e-12))
        act_rms_db = float(20.0 * np.log10(act_rms + 1e-12))
        norm_x = (x * ((10.0 ** (-18.0 / 20.0)) / max(act_rms, 1e-9))).astype(np.float32)

        snr_sc = float(np.clip((snr_db - 10.0) / 34.0 * 100.0, 10.0, 100.0))
        c10 = compute_10band_curve_from_samples(norm_x, sr)
        rmse_bal = float(np.sqrt(np.sum(BAND_WEIGHTS * (c10 - target_vec) ** 2) / np.sum(BAND_WEIGHTS)))
        bal_sc = float(np.clip(100.0 * np.exp(-((rmse_bal / 6.5) ** 1.35)), 15.0, 100.0))

        res_hits = detect_dynamic_resonances(norm_x, sr)
        prom_sum = sum(max(0.0, r.prominence_db - 2.5) for r in res_hits)
        clip_pen = min(40.0, float(np.mean(np.abs(x) >= 0.985)) * 2500.0)
        smooth_sc = float(np.clip(100.0 - prom_sum * 7.5 - clip_pen, 15.0, 100.0))

        w400, h200 = int(0.4 * sr), int(0.2 * sr)
        if len(norm_x) > w400:
            st_fr = np.lib.stride_tricks.sliding_window_view(norm_x, w400)[::h200]
            st_db = 20.0 * np.log10(np.sqrt(np.mean(st_fr * st_fr, axis=1) + 1e-12) + 1e-12)
            st_act = st_db[st_db >= np.max(st_db) - 18.0]
            spread = float(np.percentile(st_act, 90) - np.percentile(st_act, 10)) if len(st_act) >= 3 else 4.5
        else:
            spread = 4.5
        crest = float(20.0 * np.log10((np.percentile(np.abs(norm_x), 99.5) + 1e-9) / (10.0 ** (-18.0 / 20.0))))
        dyn_sc = float(
            np.clip(
                100.0 - max(0.0, spread - 7.0) * 4.5 - max(0.0, 7.0 - crest) * 7.5 - max(0.0, crest - 15.5) * 3.5,
                20.0,
                100.0,
            )
        )
        total = round(0.32 * snr_sc + 0.28 * bal_sc + 0.22 * smooth_sc + 0.18 * dyn_sc, 1)
        pillars = {
            "snr_db": round(snr_db, 1),
            "snr": round(snr_sc, 1),
            "balance": round(bal_sc, 1),
            "smoothness": round(smooth_sc, 1),
            "dynamics": round(dyn_sc, 1),
        }
        return total, pillars, c10, act_rms_db, len(res_hits)

    b_tot, b_pil, b_c10, b_rms_db, b_res = _eval(bef_s)
    a_tot, a_pil, a_c10, a_rms_db, a_res = _eval(aft_s)

    diff_core = float(np.sqrt(np.mean((a_c10[1:7] - b_c10[1:7]) ** 2)))
    naturalness = int(round(np.clip(100.0 - max(0.0, diff_core - 3.0) * 6.0, 40.0, 100.0)))
    net = round(a_tot - b_tot, 1)
    match_gain_db = round(float(np.clip(a_rms_db - b_rms_db, -18.0, 18.0)), 2)

    if net >= 14.0:
        verdict = "Studio Transformation"
    elif net >= 6.0:
        verdict = "Pro Broadcast Upgrade"
    elif net >= 1.5:
        verdict = "Subtle Master Polish"
    elif net <= -1.5:
        verdict = "Regression Detected"
    else:
        verdict = "Clean Reference"

    return PerceptualComparison(
        before_score=b_tot,
        after_score=a_tot,
        net_improvement=net,
        naturalness_pct=naturalness,
        before_match_gain_db=match_gain_db,
        verdict=verdict,
        before_pillars=b_pil,
        after_pillars=a_pil,
        resonances_before=b_res,
        resonances_after=a_res,
        before_curve_10={bn: round(float(v), 2) for bn, v in zip(BAND_NAMES, b_c10)},
        after_curve_10={bn: round(float(v), 2) for bn, v in zip(BAND_NAMES, a_c10)},
        target_curve_10={bn: round(float(v), 2) for bn, v in zip(BAND_NAMES, target_vec)},
        band_centers_hz=list(BAND_CENTERS),
    )
