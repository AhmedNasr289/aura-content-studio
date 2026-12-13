"""Next-Gen ONNX Deep Neural Speech Enhancer (GTCRN + Single-Pass Dual-Neural RNNoise Ensemble) + Mod-512 Silero VAD Air + De-Breath + Auto De-Hum."""

from __future__ import annotations

import os
import subprocess
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from analyzer import get_ffmpeg_exe
from debreath import apply_surgical_debreath_array
from deplosive import apply_deplosive_array
from models import ensure_model, ffmpeg_escape_path
from vad_engine import pad_to_multiple

GTCRN_URL = "https://raw.githubusercontent.com/Xiaobin-Rong/gtcrn/main/stream/onnx_models/gtcrn_simple.onnx"
GTCRN_PATH = Path(__file__).resolve().parent / "models" / "gtcrn_simple.onnx"

_GTCRN_LOCK = threading.RLock()
_GTCRN_SESSION: ort.InferenceSession | None = None


@dataclass(frozen=True)
class NeuralEnhanceResult:
    """Summary of GTCRN or Dual-Neural Hybrid speech enhancement."""

    output_path: str
    detected_hum_hz: int | None
    frames_processed: int
    mix_ratio: float
    engine_tag: str = "gtcrn_deep_onnx"
    breaths_attenuated: int = 0
    plosives_tamed: int = 0


def ensure_gtcrn_model() -> Path | None:
    """Ensure the GTCRN ONNX neural speech enhancement model exists locally (atomic download)."""
    with _GTCRN_LOCK:
        GTCRN_PATH.parent.mkdir(parents=True, exist_ok=True)
        if GTCRN_PATH.is_file() and GTCRN_PATH.stat().st_size > 100_000:
            return GTCRN_PATH
        try:
            req = urllib.request.Request(GTCRN_URL, headers={"User-Agent": "AURA-VoiceStudio/15.0"})
            data = urllib.request.urlopen(req, timeout=25).read()
            tmp = GTCRN_PATH.with_suffix(".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, GTCRN_PATH)
            return GTCRN_PATH
        except Exception:
            return None


def _get_gtcrn_session() -> ort.InferenceSession:
    global _GTCRN_SESSION
    if _GTCRN_SESSION is not None:
        return _GTCRN_SESSION
    with _GTCRN_LOCK:
        if _GTCRN_SESSION is None:
            model_path = ensure_gtcrn_model()
            if model_path is None:
                raise RuntimeError("GTCRN ONNX model unavailable.")
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            _GTCRN_SESSION = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        return _GTCRN_SESSION


def _build_trim_args(trim_start: float | None, trim_end: float | None) -> list[str]:
    args: list[str] = []
    if trim_start is not None and trim_start > 0:
        args.extend(["-ss", f"{trim_start:.3f}"])
    if trim_end is not None and trim_end > 0:
        if trim_start is None or trim_end > trim_start:
            args.extend(["-to", f"{trim_end:.3f}"])
    return args


def _decode_pcm_f32(
    src: Path,
    sample_rate: int,
    *,
    af: str | None = None,
    trim_start: float | None = None,
    trim_end: float | None = None,
    max_sec: float | None = None,
) -> np.ndarray:
    ffmpeg = get_ffmpeg_exe()
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", *_build_trim_args(trim_start, trim_end)]
    if max_sec is not None and max_sec > 0:
        cmd.extend(["-t", f"{max_sec:.2f}"])
    cmd.extend(["-i", str(src), "-vn"])
    if af:
        cmd.extend(["-af", af])
    cmd.extend(["-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-"])
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg decode failed: {proc.stderr.decode(errors='replace')[-400:]}")
    if not proc.stdout:
        return np.zeros(sample_rate, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _resample_16k_to_48k_lf(samples_16k: np.ndarray) -> np.ndarray:
    """Single-pipe stdin->stdout FFmpeg 16 kHz -> 48 kHz lowpass (<7.4 kHz) — zero temp disk I/O!"""
    ffmpeg = get_ffmpeg_exe()
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        "-f", "f32le", "-ar", "16000", "-ac", "1", "-i", "-",
        "-af", "lowpass=f=7400:p=2",
        "-ar", "48000", "-ac", "1", "-f", "f32le", "-",
    ]
    proc = subprocess.run(cmd, input=samples_16k.astype(np.float32).tobytes(), capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        return np.repeat(samples_16k.astype(np.float32), 3)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _split_lf_hf_48k(samples_48k: np.ndarray, cutoff_hz: float = 7300.0) -> tuple[np.ndarray, np.ndarray]:
    """Zero-phase FFT crossover at 7.3 kHz (500 Hz smooth cosine transition) — eliminates duplicate RNNoise FFmpeg pass!"""
    n = len(samples_48k)
    if n < 64:
        return samples_48k, np.zeros_like(samples_48k)
    spec = np.fft.rfft(samples_48k.astype(np.float32))
    freqs = np.fft.rfftfreq(n, d=1.0 / 48000.0)
    t_lo, t_hi = cutoff_hz - 250.0, cutoff_hz + 250.0
    u = np.clip((freqs - t_lo) / (t_hi - t_lo), 0.0, 1.0)
    hf_mask = (0.5 * (1.0 - np.cos(np.pi * u))).astype(np.float32)
    lf_mask = 1.0 - hf_mask
    lf = np.fft.irfft(spec * lf_mask, n=n).astype(np.float32)
    hf = np.fft.irfft(spec * hf_mask, n=n).astype(np.float32)
    return lf, hf


def _encode_pcm_wav(samples: np.ndarray, sample_rate: int, dst: Path) -> None:
    clipped = np.clip(samples, -1.0, 1.0).astype(np.float32)
    ffmpeg = get_ffmpeg_exe()
    cmd = [
        ffmpeg, "-hide_banner", "-y", "-loglevel", "error",
        "-f", "f32le", "-ar", str(sample_rate), "-ac", "1", "-i", "-",
        "-c:a", "pcm_s24le", str(dst),
    ]
    proc = subprocess.run(cmd, input=clipped.tobytes(), capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg WAV encode failed: {proc.stderr.decode(errors='replace')[-400:]}")


def detect_mains_hum_hz(samples_16k: np.ndarray, sr: int = 16000) -> int | None:
    """Detect whether 50 Hz (MENA/EU) or 60 Hz (US) electrical mains hum is present."""
    if len(samples_16k) < sr // 2:
        return None
    seg = samples_16k[: min(len(samples_16k), sr * 6)]
    win = np.hanning(len(seg)).astype(np.float32)
    spec = np.abs(np.fft.rfft(seg * win))
    freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)

    def _band_peak_ratio(target_hz: float) -> float:
        near = (freqs >= target_hz - 1.5) & (freqs <= target_hz + 1.5)
        surround = ((freqs >= target_hz - 8.0) & (freqs < target_hz - 2.5)) | (
            (freqs > target_hz + 2.5) & (freqs <= target_hz + 8.0)
        )
        if not np.any(near) or not np.any(surround):
            return 0.0
        peak = float(np.max(spec[near]))
        floor = float(np.median(spec[surround])) + 1e-9
        return peak / floor

    r50 = (_band_peak_ratio(50.0) + _band_peak_ratio(100.0)) / 2.0
    r60 = (_band_peak_ratio(60.0) + _band_peak_ratio(120.0)) / 2.0
    if r50 > 4.0 and r50 >= r60:
        return 50
    if r60 > 4.0 and r60 > r50:
        return 60
    return None


def build_dehum_filters(hum_hz: int | None) -> list[str]:
    """Return surgical harmonic notch filters for 50 Hz or 60 Hz mains hum."""
    if hum_hz not in (50, 60):
        return []
    return [
        f"bandreject=f={hum_hz}:width_type=h:w=2",
        f"bandreject=f={hum_hz * 2}:width_type=h:w=3",
        f"bandreject=f={hum_hz * 3}:width_type=h:w=4",
        f"bandreject=f={hum_hz * 4}:width_type=h:w=4",
    ]


def _compute_speech_envelope(enh_16k: np.ndarray, target_len_48k: int) -> np.ndarray:
    """Fuse mod-512 padded Silero VAD v6 neural speech probabilities with RMS energy to cleanly gate >7.2 kHz Air."""
    hop = 160
    n_frames = max(1, len(enh_16k) // hop)
    trimmed = enh_16k[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms + 1e-9)
    rms_gate = np.clip((db - (-48.0)) / 18.0, 0.0, 1.0).astype(np.float32)

    raw_gate = rms_gate
    try:
        from faster_whisper.vad import get_vad_model

        padded = pad_to_multiple(enh_16k.astype(np.float32), 512)
        vad_probs = np.asarray(get_vad_model()(padded), dtype=np.float32).reshape(-1)
        if len(vad_probs) >= 2 and float(np.max(vad_probs)) >= 0.35:
            vx = np.linspace(0.0, 1.0, len(vad_probs), dtype=np.float32)
            rx = np.linspace(0.0, 1.0, len(rms_gate), dtype=np.float32)
            vad_up = np.interp(rx, vx, vad_probs).astype(np.float32)
            raw_gate = np.clip(0.55 * vad_up + 0.45 * rms_gate, 0.0, 1.0)
    except Exception:
        pass

    smoothed = np.empty_like(raw_gate)
    cur = 0.0
    for i, g in enumerate(raw_gate):
        coeff = 0.55 if g > cur else 0.08
        cur += coeff * (float(g) - cur)
        smoothed[i] = cur

    x_old = np.linspace(0.0, 1.0, len(smoothed), dtype=np.float32)
    x_new = np.linspace(0.0, 1.0, target_len_48k, dtype=np.float32)
    return np.interp(x_new, x_old, smoothed).astype(np.float32)


def _run_gtcrn_16k(audio_16k: np.ndarray) -> tuple[np.ndarray, int]:
    """Run GTCRN streaming STFT neural speech enhancement & dereverb at 16 kHz (contiguous 4D + vectorized OLA)."""
    n_fft = 512
    hop = 256
    hann = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    win = np.sqrt(hann)

    orig_len = len(audio_16k)
    pad_len = (hop - (orig_len % hop)) % hop + n_fft
    padded = np.pad(audio_16k, (hop, pad_len), mode="constant")

    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop]
    n_frames = len(frames)
    stft_all = np.fft.rfft(frames * win, n=n_fft, axis=1)
    mix_all_4d = np.ascontiguousarray(np.stack([stft_all.real, stft_all.imag], axis=-1).astype(np.float32)[:, :, None, :])

    sess = _get_gtcrn_session()
    conv_cache = np.zeros((2, 1, 16, 16, 33), dtype=np.float32)
    tra_cache = np.zeros((2, 3, 1, 1, 16), dtype=np.float32)
    inter_cache = np.zeros((2, 1, 33, 16), dtype=np.float32)

    enh_spec = np.empty((n_frames, n_fft // 2 + 1), dtype=np.complex64)
    feed = {"mix": None, "conv_cache": conv_cache, "tra_cache": tra_cache, "inter_cache": inter_cache}
    for i in range(n_frames):
        feed["mix"] = mix_all_4d[i : i + 1]
        enh, conv_cache, tra_cache, inter_cache = sess.run(None, feed)
        feed["conv_cache"] = conv_cache
        feed["tra_cache"] = tra_cache
        feed["inter_cache"] = inter_cache
        enh_spec[i] = enh[0, :, 0, 0] + 1j * enh[0, :, 0, 1]

    # Exact 2-line vectorized overlap-add (win[:256]^2 + win[256:]^2 == 1.0 identically for sqrt(hann)!)
    rec_frames = np.fft.irfft(enh_spec, n=n_fft, axis=1).astype(np.float32) * win
    out_buf = np.zeros((n_frames + 1) * hop, dtype=np.float32)
    out_buf[: n_frames * hop] += rec_frames[:, :hop].reshape(-1)
    out_buf[hop : (n_frames + 1) * hop] += rec_frames[:, hop:].reshape(-1)
    enhanced = out_buf[hop : hop + orig_len]
    return enhanced, n_frames


def enhance_with_gtcrn_fullband(
    input_path: str | Path,
    output_wav_path: str | Path,
    *,
    mix: float = 0.85,
    dehum_mode: str = "auto",
    trim_start: float | None = None,
    trim_end: float | None = None,
    debreath: bool = False,
    deplosive: bool = False,
) -> NeuralEnhanceResult:
    """Full-band 48 kHz GTCRN neural speech enhancement + Silero-VAD-gated air + Optional De-Breath + Auto De-Hum."""
    src = Path(input_path).resolve()
    dst = Path(output_wav_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    wet = max(0.0, min(1.0, float(mix)))

    if dehum_mode == "50":
        hum_hz: int | None = 50
    elif dehum_mode == "60":
        hum_hz = 60
    elif dehum_mode == "off":
        hum_hz = None
    else:
        probe_16k = _decode_pcm_f32(src, 16000, trim_start=trim_start, trim_end=trim_end, max_sec=6.0)
        hum_hz = detect_mains_hum_hz(probe_16k, 16000)

    dehum_chain = ",".join(build_dehum_filters(hum_hz))
    clean_in_16k = _decode_pcm_f32(src, 16000, af=dehum_chain or None, trim_start=trim_start, trim_end=trim_end)

    enh_16k, n_frames = _run_gtcrn_16k(clean_in_16k)
    blended_16k = (wet * enh_16k) + ((1.0 - wet) * clean_in_16k)

    lf_48k = _resample_16k_to_48k_lf(blended_16k)
    air_af = f"{dehum_chain + ',' if dehum_chain else ''}highpass=f=7200:p=2,afftdn=nf=-36:nr=10:nt=w"
    hf_air_48k = _decode_pcm_f32(src, 48000, af=air_af, trim_start=trim_start, trim_end=trim_end)

    n = min(len(lf_48k), len(hf_air_48k))
    combined = lf_48k if n == 0 else (lf_48k[:n] + hf_air_48k[:n] * _compute_speech_envelope(enh_16k, n) * (0.65 if wet > 0.7 else 0.80))

    plosives_n = 0
    if deplosive and len(combined) > 0:
        combined, p_events = apply_deplosive_array(combined, sr=48000)
        plosives_n = len(p_events)

    breaths_n = 0
    if debreath and len(combined) > 0:
        combined, b_events, _ = apply_surgical_debreath_array(combined, sr=48000, min_atten_db=8.0, max_atten_db=11.5)
        breaths_n = len(b_events)

    _encode_pcm_wav(combined, 48000, dst)
    return NeuralEnhanceResult(
        output_path=str(dst),
        detected_hum_hz=hum_hz,
        frames_processed=n_frames,
        mix_ratio=wet,
        engine_tag="gtcrn_deep_onnx",
        breaths_attenuated=breaths_n,
        plosives_tamed=plosives_n,
    )


def enhance_with_gtcrn_rnnoise_ensemble(
    input_path: str | Path,
    output_wav_path: str | Path,
    *,
    mix: float = 0.85,
    dehum_mode: str = "auto",
    trim_start: float | None = None,
    trim_end: float | None = None,
    debreath: bool = False,
    deplosive: bool = False,
) -> NeuralEnhanceResult:
    """Dual-Neural Hybrid 48 kHz: Parallel GTCRN ONNX + Single-Pass RNNoise 48 kHz with SNR-Adaptive Blend, Silero-VAD Air & De-Breath."""
    src = Path(input_path).resolve()
    dst = Path(output_wav_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    wet = max(0.0, min(1.0, float(mix)))

    if dehum_mode == "50":
        hum_hz: int | None = 50
    elif dehum_mode == "60":
        hum_hz = 60
    elif dehum_mode == "off":
        hum_hz = None
    else:
        probe_16k = _decode_pcm_f32(src, 16000, trim_start=trim_start, trim_end=trim_end, max_sec=6.0)
        hum_hz = detect_mains_hum_hz(probe_16k, 16000)

    dehum_chain = ",".join(build_dehum_filters(hum_hz))
    clean_in_16k = _decode_pcm_f32(src, 16000, af=dehum_chain or None, trim_start=trim_start, trim_end=trim_end)

    rnnoise_model = ensure_model("voice")
    prefix = f"{dehum_chain}," if dehum_chain else ""

    def _run_branch_gtcrn() -> tuple[np.ndarray, int]:
        return _run_gtcrn_16k(clean_in_16k)

    def _run_branch_rnnoise_single_pass() -> tuple[np.ndarray, np.ndarray]:
        if rnnoise_model is not None:
            esc = ffmpeg_escape_path(rnnoise_model)
            base_af = f"{prefix}aresample=48000,arnndn=m='{esc}':mix={min(0.85, max(0.45, wet)):.2f}"
        else:
            base_af = f"{prefix}aresample=48000,afftdn=nf=-30:nr=12:nt=w"
        full_48k = _decode_pcm_f32(src, 48000, af=base_af, trim_start=trim_start, trim_end=trim_end)
        return _split_lf_hf_48k(full_48k, cutoff_hz=7300.0)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_gt = pool.submit(_run_branch_gtcrn)
        f_rn = pool.submit(_run_branch_rnnoise_single_pass)
        enh_16k, n_frames = f_gt.result()
        rn_lf_48k, rn_hf_48k = f_rn.result()

    gt_lf_48k = _resample_16k_to_48k_lf(enh_16k)
    n = min(len(gt_lf_48k), len(rn_lf_48k), len(rn_hf_48k))
    if n == 0:
        combined = gt_lf_48k
    else:
        hop = 480
        nf = max(1, n // hop)
        rn_frames = rn_lf_48k[: nf * hop].reshape(nf, hop)
        energy_db = 20.0 * np.log10(np.sqrt(np.mean(rn_frames * rn_frames, axis=1) + 1e-12) + 1e-9)
        floor_db = float(np.percentile(energy_db, 15))
        snr_db = energy_db - floor_db
        sigm = 1.0 / (1.0 + np.exp(0.22 * (snr_db - 10.0)))
        alpha_f = np.clip(wet * sigm + 0.28, 0.25, 0.94).astype(np.float32)
        x_f = np.linspace(0.0, 1.0, nf, dtype=np.float32)
        x_s = np.linspace(0.0, 1.0, n, dtype=np.float32)
        alpha = np.interp(x_s, x_f, alpha_f).astype(np.float32)

        speech_env = _compute_speech_envelope(enh_16k, n)
        lf_blend = alpha * gt_lf_48k[:n] + (1.0 - alpha) * rn_lf_48k[:n]
        combined = lf_blend + (rn_hf_48k[:n] * speech_env * 0.85)

    plosives_n = 0
    if deplosive and len(combined) > 0:
        combined, p_events = apply_deplosive_array(combined, sr=48000)
        plosives_n = len(p_events)

    breaths_n = 0
    if debreath and len(combined) > 0:
        combined, b_events, _ = apply_surgical_debreath_array(combined, sr=48000, min_atten_db=8.0, max_atten_db=11.5)
        breaths_n = len(b_events)

    _encode_pcm_wav(combined, 48000, dst)
    return NeuralEnhanceResult(
        output_path=str(dst),
        detected_hum_hz=hum_hz,
        frames_processed=n_frames,
        mix_ratio=wet,
        engine_tag="gtcrn_rnnoise_ensemble",
        breaths_attenuated=breaths_n,
        plosives_tamed=plosives_n,
    )
