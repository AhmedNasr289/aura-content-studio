"""10-Band Perceptual Reference Voice Tone Matcher (60 Hz - 14.5 kHz) & Saved Reference Tone Profiles."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from analyzer import analyze_audio, get_ffmpeg_exe
from spectral_ai import _estimate_f0_hz

SR_MATCH = 48000
REFERENCE_PROFILES_FILE = Path(__file__).resolve().parent / "reference_tone_profiles.json"
_REF_LOCK = threading.Lock()

# (name, center_hz, lo_hz, hi_hz, q_factor, perceptual_weight)
MATCH_BANDS: Tuple[Tuple[str, float, float, float, float, float], ...] = (
    ("sub_low",      65.0,    50.0,    90.0, 1.25, 0.5),
    ("chest",       125.0,    90.0,   175.0, 1.35, 1.1),
    ("warmth",      230.0,   175.0,   310.0, 1.35, 1.2),
    ("boxiness",    420.0,   310.0,   600.0, 1.35, 1.2),
    ("body",        800.0,   600.0,  1150.0, 1.35, 1.2),
    ("mid_core",   1500.0,  1150.0,  2100.0, 1.35, 1.3),
    ("presence",   2800.0,  2100.0,  3900.0, 1.40, 1.4),
    ("brilliance", 4800.0,  3900.0,  6200.0, 1.45, 1.2),
    ("sibilance",  7800.0,  6200.0, 10000.0, 1.45, 1.0),
    ("air",       12200.0, 10000.0, 14500.0, 1.30, 0.7),
)
BAND_NAMES: Tuple[str, ...] = tuple(b[0] for b in MATCH_BANDS)
BAND_CENTERS: Tuple[int, ...] = tuple(int(b[1]) for b in MATCH_BANDS)
BAND_WEIGHTS = np.array([b[5] for b in MATCH_BANDS], dtype=np.float64)

_STUDIO_LTASS_RAW = np.array([-8.0, +4.0, +6.0, +2.5, +1.5, -2.0, -6.5, -10.0, -13.5, -18.5], dtype=np.float64)
STUDIO_TARGET_CURVE_10 = _STUDIO_LTASS_RAW - float(np.sum(_STUDIO_LTASS_RAW * BAND_WEIGHTS) / np.sum(BAND_WEIGHTS))


@dataclass(frozen=True)
class ReferenceToneProfile:
    """Persisted 10-band active-speech spectral signature of a reference voice."""

    name: str
    curve_db: Dict[str, float]
    f0_hz: float
    voice_register: str
    duration_sec: float
    notes: str = ""
    created_ts: int = 0
    builtin: bool = False


@dataclass(frozen=True)
class ToneMatchResult:
    """Computed corrective 10-band EQ plan and perceptual similarity metrics."""

    reference_name: str
    raw_curve_db: Dict[str, float]
    ref_curve_db: Dict[str, float]
    delta_raw_db: Dict[str, float]
    eq_gains_db: Dict[str, float]
    predicted_curve_db: Dict[str, float]
    ffmpeg_filters: List[str]
    similarity_before_pct: int
    similarity_predicted_pct: int
    rmse_before_db: float
    rmse_predicted_db: float
    strength: float
    max_gain_db: float
    band_centers_hz: List[float] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.band_centers_hz is None:
            object.__setattr__(self, "band_centers_hz", list(BAND_CENTERS))


def _norm_dict(raw_vals: List[float]) -> Dict[str, float]:
    arr = np.array(raw_vals, dtype=np.float64)
    arr = arr - float(np.sum(arr * BAND_WEIGHTS) / np.sum(BAND_WEIGHTS))
    return {name: round(float(v), 2) for name, v in zip(BAND_NAMES, arr)}


BUILTIN_REFERENCE_PROFILES: Dict[str, ReferenceToneProfile] = {
    "studio_broadcast_u87": ReferenceToneProfile(
        name="studio_broadcast_u87",
        curve_db=_norm_dict([-7.5, +5.2, +6.2, +1.8, +1.2, -1.8, -5.8, -9.2, -12.8, -16.8]),
        f0_hz=130.0,
        voice_register="Warm Baritone / Broadcast",
        duration_sec=12.0,
        notes="Neumann U87 / SM7B pro podcast warmth: rich 125 Hz chest, tight 420 Hz cut, silky 12 kHz air.",
        builtin=True,
    ),
    "crisp_youtube_creator": ReferenceToneProfile(
        name="crisp_youtube_creator",
        curve_db=_norm_dict([-9.5, +3.5, +5.2, +1.2, +1.5, -1.2, -4.5, -7.8, -11.5, -15.5]),
        f0_hz=155.0,
        voice_register="Crisp Modern Creator",
        duration_sec=12.0,
        notes="Top-tier YouTube explainer curve: punchy clarity at 2.8-4.8 kHz, sparkling 12.2 kHz air.",
        builtin=True,
    ),
    "velvet_audiobook_acx": ReferenceToneProfile(
        name="velvet_audiobook_acx",
        curve_db=_norm_dict([-8.0, +4.6, +6.0, +2.2, +1.6, -2.0, -7.8, -10.8, -14.2, -18.0]),
        f0_hz=138.0,
        voice_register="Velvet Narrator",
        duration_sec=12.0,
        notes="Zero-fatigue long-form storytelling: smooth 2.8 kHz dip, organic chest warmth, gentle highs.",
        builtin=True,
    ),
}


def _rbj_peaking_db(freqs: np.ndarray, fc: float, q: float, gain_db: float, fs: float = float(SR_MATCH)) -> np.ndarray:
    if abs(gain_db) < 1e-6:
        return np.zeros_like(freqs, dtype=np.float64)
    a_amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * fc / fs
    alpha = np.sin(w0) / (2.0 * q)
    cw0 = np.cos(w0)
    b0, b1, b2 = 1.0 + alpha * a_amp, -2.0 * cw0, 1.0 - alpha * a_amp
    a0, a1, a2 = 1.0 + alpha / a_amp, -2.0 * cw0, 1.0 - alpha / a_amp
    w = 2.0 * np.pi * freqs / fs
    ejw = np.exp(-1j * w)
    h = (b0 + b1 * ejw + b2 * ejw * ejw) / (a0 + a1 * ejw + a2 * ejw * ejw)
    return 20.0 * np.log10(np.abs(h) + 1e-12)


def _build_coupling_matrix() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    freqs = np.fft.rfftfreq(4096, d=1.0 / SR_MATCH)
    mat = np.zeros((len(MATCH_BANDS), len(MATCH_BANDS)), dtype=np.float64)
    for j, (_n, fc, _lo, _hi, q, _w) in enumerate(MATCH_BANDS):
        resp = _rbj_peaking_db(freqs, fc, q, 1.0, float(SR_MATCH))
        for i, (_ni, _fci, lo, hi, _qi, _wi) in enumerate(MATCH_BANDS):
            mask = (freqs >= lo) & (freqs < hi)
            wf = 1.0 / np.maximum(freqs[mask], 20.0)
            mat[i, j] = float(np.sum(resp[mask] * wf) / np.sum(wf))
    d2 = np.zeros((len(MATCH_BANDS) - 2, len(MATCH_BANDS)), dtype=np.float64)
    for i in range(len(MATCH_BANDS) - 2):
        d2[i, i : i + 3] = [1.0, -2.0, 1.0]
    return freqs, mat, d2


_FREQS_GRID, _COUPLING_M, _DIFF2_MAT = _build_coupling_matrix()


def _decode_speech_sample_48k(path: Path, max_sec: float = 20.0) -> Tuple[np.ndarray, float]:
    """Decode up to 20s representative 48 kHz mono float32 audio (supports 5-20s references & long tracks)."""
    ffmpeg = get_ffmpeg_exe()
    try:
        dur = analyze_audio(path).duration_sec
    except Exception:
        dur = 0.0

    def _seg(start: float, length: float) -> np.ndarray:
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error"]
        if start > 0.0:
            cmd.extend(["-ss", f"{start:.2f}"])
        cmd.extend(["-t", f"{length:.2f}", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR_MATCH), "-f", "f32le", "-"])
        p = subprocess.run(cmd, capture_output=True, check=False)
        if p.returncode != 0 or not p.stdout:
            return np.zeros(0, dtype=np.float32)
        return np.frombuffer(p.stdout, dtype=np.float32).copy()

    if dur <= max_sec + 2.0:
        arr = _seg(0.0, max_sec)
        return (arr if len(arr) > 0 else np.zeros(SR_MATCH, dtype=np.float32)), max(dur, len(arr) / float(SR_MATCH))

    chunks = [_seg(0.0, 6.5), _seg(dur * 0.40, 6.5), _seg(dur * 0.72, 6.5)]
    valid = [c for c in chunks if len(c) > 0]
    merged = np.concatenate(valid) if valid else np.zeros(SR_MATCH, dtype=np.float32)
    return merged, dur


def compute_10band_curve_from_samples(samples_48k: np.ndarray, sr: int = SR_MATCH) -> np.ndarray:
    """Compute active-speech 10-band log-frequency weighted relative spectral curve (60 Hz - 14.5 kHz)."""
    x = np.nan_to_num(samples_48k, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    n_fft, hop = 4096, 2048
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)), mode="constant")

    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    rms_gate = max(1e-5, float(np.percentile(rms, 70)) * 0.45)
    active_mask = rms >= rms_gate

    try:
        from faster_whisper.vad import get_vad_model

        n16 = len(x) // 3
        if n16 >= 512:
            x16 = x[: n16 * 3].reshape(n16, 3).mean(axis=1).astype(np.float32)
            pad = (-len(x16)) % 512
            probs = np.asarray(get_vad_model()(np.pad(x16, (0, pad), mode="constant")), dtype=np.float32).reshape(-1)
            if len(probs) >= 2 and float(np.max(probs)) >= 0.35:
                t_vad = (np.arange(len(probs)) + 0.5) * (512.0 / 16000.0)
                t_fr = (np.arange(len(frames)) * hop + n_fft * 0.5) / float(sr)
                vad_fr = np.interp(t_fr, t_vad, probs)
                vad_mask = (vad_fr >= 0.35) & (rms >= rms_gate * 0.5)
                if int(np.sum(vad_mask)) >= 3:
                    active_mask = vad_mask
    except Exception:
        pass

    act = frames[active_mask] if np.any(active_mask) else frames
    win = np.hanning(n_fft).astype(np.float32)
    psd = np.mean(np.abs(np.fft.rfft(act * win, axis=1)) ** 2, axis=0) + 1e-15
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    vals: List[float] = []
    for _name, _fc, lo, hi, _q, _w in MATCH_BANDS:
        m = (freqs >= lo) & (freqs < hi)
        if not np.any(m):
            vals.append(-80.0)
            continue
        wf = 1.0 / np.maximum(freqs[m], 20.0)
        vals.append(10.0 * np.log10(float(np.sum(psd[m] * wf) / np.sum(wf)) + 1e-15))
    arr = np.array(vals, dtype=np.float64)
    return arr - float(np.sum(arr * BAND_WEIGHTS) / np.sum(BAND_WEIGHTS))


def spectral_similarity(curve_a: np.ndarray, curve_b: np.ndarray) -> Tuple[float, int]:
    """Return (weighted_rmse_db, similarity_0_to_100)."""
    rmse = float(np.sqrt(np.sum(BAND_WEIGHTS * (curve_a - curve_b) ** 2) / np.sum(BAND_WEIGHTS)))
    sim = int(round(max(0.0, min(100.0, 100.0 * np.exp(-((rmse / 5.5) ** 1.35))))))
    return round(rmse, 2), sim


def extract_reference_profile(
    audio_path: str | Path,
    name: str,
    *,
    notes: str = "",
    persist: bool = True,
    store_path: Path = REFERENCE_PROFILES_FILE,
) -> ReferenceToneProfile:
    """Analyze a 5-20s reference voice sample and optionally save it as a reusable ReferenceToneProfile."""
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Reference tone profile name cannot be empty.")
    src = Path(audio_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Reference audio not found: {src}")

    samples, dur = _decode_speech_sample_48k(src, max_sec=20.0)
    curve = compute_10band_curve_from_samples(samples, SR_MATCH)
    f0 = _estimate_f0_hz(samples, SR_MATCH)
    reg = "Deep Bass / Baritone" if f0 < 120.0 else ("Warm Baritone / Alto" if f0 < 175.0 else "Tenor / Bright Soprano")

    prof = ReferenceToneProfile(
        name=clean_name,
        curve_db={bn: round(float(v), 2) for bn, v in zip(BAND_NAMES, curve)},
        f0_hz=f0,
        voice_register=reg,
        duration_sec=round(dur, 2),
        notes=notes.strip() or f"Extracted from {src.name} (F0={f0:.0f} Hz, {dur:.1f}s).",
        created_ts=int(time.time()),
        builtin=False,
    )
    if persist:
        save_reference_profile(prof, store_path)
    return prof


def _load_custom_profiles_unlocked(store_path: Path) -> Dict[str, ReferenceToneProfile]:
    out: Dict[str, ReferenceToneProfile] = {}
    if store_path.is_file():
        try:
            raw = json.loads(store_path.read_text(encoding="utf-8"))
            for k, v in raw.items():
                if isinstance(v, dict) and "curve_db" in v:
                    out[k] = ReferenceToneProfile(**v)
        except (OSError, json.JSONDecodeError, TypeError):
            pass
    return out


def load_reference_profiles(
    store_path: Path = REFERENCE_PROFILES_FILE,
    *,
    include_builtin: bool = True,
) -> Dict[str, ReferenceToneProfile]:
    """Load built-in + user-saved ReferenceToneProfiles."""
    out: Dict[str, ReferenceToneProfile] = dict(BUILTIN_REFERENCE_PROFILES) if include_builtin else {}
    with _REF_LOCK:
        out.update(_load_custom_profiles_unlocked(store_path))
    return out


def save_reference_profile(
    profile: ReferenceToneProfile,
    store_path: Path = REFERENCE_PROFILES_FILE,
) -> ReferenceToneProfile:
    """Persist a user ReferenceToneProfile atomically to JSON under _REF_LOCK (no TOCTOU race)."""
    with _REF_LOCK:
        existing = _load_custom_profiles_unlocked(store_path)
        existing[profile.name] = profile
        tmp = store_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({k: asdict(v) for k, v in existing.items()}, indent=2), encoding="utf-8")
        os.replace(tmp, store_path)
    return profile


def delete_reference_profile(name: str, store_path: Path = REFERENCE_PROFILES_FILE) -> bool:
    """Delete a user-saved ReferenceToneProfile atomically under _REF_LOCK (built-ins are protected)."""
    with _REF_LOCK:
        existing = _load_custom_profiles_unlocked(store_path)
        if name not in existing:
            return False
        del existing[name]
        tmp = store_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({k: asdict(v) for k, v in existing.items()}, indent=2), encoding="utf-8")
        os.replace(tmp, store_path)
    return True


def compute_tone_match(
    raw_audio_path: str | Path,
    *,
    reference_audio_path: str | Path | None = None,
    reference_profile: ReferenceToneProfile | None = None,
    reference_profile_name: str | None = None,
    strength: float = 0.85,
    max_gain_db: float = 5.0,
    sibilance_cap_db: float | None = None,
    store_path: Path = REFERENCE_PROFILES_FILE,
) -> ToneMatchResult:
    """Compute smoothed, +/-5.0 dB clamped 10-band corrective EQ from raw voice to a reference voice/profile."""
    raw_src = Path(raw_audio_path).resolve()
    raw_samples, _ = _decode_speech_sample_48k(raw_src, max_sec=20.0)
    c_raw = compute_10band_curve_from_samples(raw_samples, SR_MATCH)
    raw_f0 = _estimate_f0_hz(raw_samples, SR_MATCH)

    if reference_audio_path is not None:
        ref_samples, _ = _decode_speech_sample_48k(Path(reference_audio_path).resolve(), max_sec=20.0)
        c_ref = compute_10band_curve_from_samples(ref_samples, SR_MATCH)
        ref_name = Path(reference_audio_path).stem
    elif reference_profile is not None:
        c_ref = np.array([float(reference_profile.curve_db[bn]) for bn in BAND_NAMES], dtype=np.float64)
        ref_name = reference_profile.name
    elif reference_profile_name:
        profs = load_reference_profiles(store_path)
        if reference_profile_name not in profs:
            raise ValueError(f"Unknown reference tone profile '{reference_profile_name}'.")
        prof = profs[reference_profile_name]
        c_ref = np.array([float(prof.curve_db[bn]) for bn in BAND_NAMES], dtype=np.float64)
        ref_name = prof.name
    else:
        raise ValueError("Provide reference_audio_path, reference_profile, or reference_profile_name.")

    c_ref = c_ref - float(np.sum(c_ref * BAND_WEIGHTS) / np.sum(BAND_WEIGHTS))
    s_val = float(np.clip(strength, 0.0, 1.0))
    cap = float(np.clip(max_gain_db, 1.0, 5.0))

    delta_raw = c_ref - c_raw
    delta_scaled = delta_raw * s_val
    if raw_f0 >= 170.0 and delta_scaled[0] > 0.0:
        delta_scaled[0] *= 0.50

    kernel = np.array([0.10, 0.80, 0.10], dtype=np.float64)
    delta_smooth = np.convolve(np.pad(delta_scaled, 1, mode="edge"), kernel, mode="valid")

    a_mat = (_COUPLING_M.T @ _COUPLING_M) + 0.025 * np.eye(len(MATCH_BANDS)) + 0.015 * (_DIFF2_MAT.T @ _DIFF2_MAT)
    gains = np.linalg.solve(a_mat, _COUPLING_M.T @ delta_smooth)
    gains = np.clip(gains - float(np.mean(gains)), -cap, cap)

    def _predict_shift(g_vec: np.ndarray) -> np.ndarray:
        shift = np.zeros(len(MATCH_BANDS), dtype=np.float64)
        for j, (_n, fc, _lo, _hi, q, _w) in enumerate(MATCH_BANDS):
            if abs(g_vec[j]) >= 0.05:
                resp = _rbj_peaking_db(_FREQS_GRID, fc, q, float(g_vec[j]), float(SR_MATCH))
                for i, (_ni, _fci, lo, hi, _qi, _wi) in enumerate(MATCH_BANDS):
                    mask = (_FREQS_GRID >= lo) & (_FREQS_GRID < hi)
                    wf = 1.0 / np.maximum(_FREQS_GRID[mask], 20.0)
                    shift[i] += float(np.sum(resp[mask] * wf) / np.sum(wf))
        return shift - float(np.sum(shift * BAND_WEIGHTS) / np.sum(BAND_WEIGHTS))

    pred_shift = _predict_shift(gains)
    residual = delta_smooth - pred_shift
    gains = np.clip(gains + np.linalg.solve(a_mat, _COUPLING_M.T @ residual) * 0.65, -cap, cap)
    gains = np.clip(gains - float(np.mean(gains)), -cap, cap)

    gains_clean = np.where(np.abs(gains) >= 0.25, np.round(gains, 2), 0.0)
    if sibilance_cap_db is not None and len(gains_clean) > 8 and gains_clean[8] > sibilance_cap_db:
        gains_clean[8] = round(float(sibilance_cap_db), 2)
    filters = [
        f"equalizer=f={int(b[1])}:t=q:w={b[4]:.2f}:g={g:.2f}"
        for b, g in zip(MATCH_BANDS, gains_clean)
        if abs(g) >= 0.25
    ]

    c_pred = c_raw + _predict_shift(gains_clean)
    rmse_bef, sim_bef = spectral_similarity(c_raw, c_ref)
    rmse_aft, sim_aft = spectral_similarity(c_pred, c_ref)

    return ToneMatchResult(
        reference_name=ref_name,
        raw_curve_db={bn: round(float(v), 2) for bn, v in zip(BAND_NAMES, c_raw)},
        ref_curve_db={bn: round(float(v), 2) for bn, v in zip(BAND_NAMES, c_ref)},
        delta_raw_db={bn: round(float(v), 2) for bn, v in zip(BAND_NAMES, delta_raw)},
        eq_gains_db={bn: round(float(v), 2) for bn, v in zip(BAND_NAMES, gains_clean)},
        predicted_curve_db={bn: round(float(v), 2) for bn, v in zip(BAND_NAMES, c_pred)},
        ffmpeg_filters=filters,
        similarity_before_pct=sim_bef,
        similarity_predicted_pct=sim_aft,
        rmse_before_db=rmse_bef,
        rmse_predicted_db=rmse_aft,
        strength=round(s_val, 2),
        max_gain_db=cap,
    )


def estimate_post_eq_active_rms_db(
    samples_48k: np.ndarray,
    eq_gains_db: Dict[str, float] | None = None,
    hp_hz: float = 80.0,
    sr: int = SR_MATCH,
) -> float:
    """Fast (~4 ms) Parseval analytical post-HPF + post-EQ active-speech RMS estimate for exact 0 VU (-18 dBFS) staging."""
    x = np.nan_to_num(samples_48k, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    n_fft, hop = 2048, 1024
    if len(x) < n_fft:
        return -18.0
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    fr_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    p85 = float(np.percentile(fr_rms, 85))
    act = frames[fr_rms >= max(1e-5, p85 * 0.35)]
    if len(act) == 0:
        act = frames

    win = np.hanning(n_fft).astype(np.float32)
    win_norm = float(np.sum(win * win))
    psd = np.mean(np.abs(np.fft.rfft(act * win, axis=1)) ** 2, axis=0)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))

    # 6th-order HPF power response + stacked RBJ peaking EQ response
    hp_resp = 1.0 / (1.0 + (hp_hz / np.maximum(freqs, 1.0)) ** 12)
    total_db = np.zeros_like(freqs, dtype=np.float64)
    if eq_gains_db:
        for bn, fc, _lo, _hi, q, _w in MATCH_BANDS:
            g = float(eq_gains_db.get(bn, 0.0))
            if abs(g) >= 0.25:
                total_db += _rbj_peaking_db(freqs, fc, q, g, float(sr))
    eq_pwr = (10.0 ** (total_db / 10.0)) * hp_resp

    # One-sided rfft Parseval RMS
    weights = np.full(len(freqs), 2.0, dtype=np.float64)
    weights[0] = 1.0
    if n_fft % 2 == 0:
        weights[-1] = 1.0
    post_var = float(np.sum(psd * eq_pwr * weights) / (n_fft * win_norm))
    return round(float(10.0 * np.log10(max(post_var, 1e-12))), 2)
