"""Surgical Natural De-Breath Engine (Silero VAD v6 + 700-4200 Hz Spectral Flatness + 25 ms Raised-Cosine Ramps)."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

from analyzer import get_ffmpeg_exe

SR_48K = 48000
SR_16K = 16000


@dataclass(frozen=True)
class BreathEvent:
    """Single detected audible inhalation event."""

    start_sec: float
    end_sec: float
    duration_ms: int
    peak_db: float
    attenuation_db: float
    spectral_flatness: float


@dataclass(frozen=True)
class DeBreathResult:
    """Summary of Surgical Natural De-Breath pass."""

    output_path: str
    breaths_detected: int
    total_breath_sec: float
    avg_attenuation_db: float
    room_floor_db: float
    events: List[BreathEvent]


def _decode_48k_mono(src: Path, trim_start: float | None = None, trim_end: float | None = None) -> np.ndarray:
    ffmpeg = get_ffmpeg_exe()
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error"]
    if trim_start is not None and trim_start > 0:
        cmd.extend(["-ss", f"{trim_start:.3f}"])
    if trim_end is not None and trim_end > 0 and (trim_start is None or trim_end > trim_start):
        cmd.extend(["-to", f"{trim_end:.3f}"])
    cmd.extend(["-i", str(src), "-vn", "-ac", "1", "-ar", str(SR_48K), "-f", "f32le", "-"])
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _encode_48k_wav(samples: np.ndarray, dst: Path) -> None:
    ffmpeg = get_ffmpeg_exe()
    clipped = np.clip(samples, -1.0, 1.0).astype(np.float32)
    cmd = [
        ffmpeg, "-hide_banner", "-y", "-loglevel", "error",
        "-f", "f32le", "-ar", str(SR_48K), "-ac", "1", "-i", "-",
        "-c:a", "pcm_s24le", str(dst),
    ]
    proc = subprocess.run(cmd, input=clipped.tobytes(), capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"De-breath WAV encode failed: {proc.stderr.decode(errors='replace')[-400:]}")


def apply_surgical_debreath_array(
    audio_48k: np.ndarray,
    *,
    sr: int = SR_48K,
    min_atten_db: float = 7.0,
    max_atten_db: float = 10.0,
    ramp_ms: float = 25.0,
    speech_guard_ms: float = 50.0,
) -> Tuple[np.ndarray, List[BreathEvent], float]:
    """Attenuate ONLY audible inhales (-38 to -18 dB in Silero VAD non-speech gaps) with 25 ms raised-cosine ramps."""
    x = np.nan_to_num(audio_48k, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    n48 = len(x)
    if n48 < sr // 2:
        return x, [], -60.0

    n16 = n48 // 3
    audio_16k = x[: n16 * 3].reshape(n16, 3).mean(axis=1).astype(np.float32)
    dur_sec = n48 / float(sr)

    # 1. Silero VAD v6 frame probabilities (padded to exact multiple of 512 samples!)
    # Fail-safe: if Silero VAD is unavailable/errors, abort de-breath cleanly instead of risking consonant attenuation!
    try:
        from faster_whisper.vad import get_vad_model

        pad16 = (-len(audio_16k)) % 512
        a16_pad = np.pad(audio_16k, (0, pad16), mode="constant")
        vad_probs = np.asarray(get_vad_model()(a16_pad), dtype=np.float32).reshape(-1)
        if len(vad_probs) == 0:
            return x, [], -60.0
    except Exception:
        return x, [], -60.0

    fl, hop = 320, 160
    n_fr = max(1, (len(audio_16k) - fl) // hop + 1)
    frames = np.lib.stride_tricks.sliding_window_view(audio_16k, fl)[::hop][:n_fr]
    win = np.hanning(fl).astype(np.float32)

    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    rms_db = 20.0 * np.log10(rms + 1e-9)

    t_vad = (np.arange(len(vad_probs)) + 0.5) * (512.0 / float(SR_16K))
    t_fr = (np.arange(n_fr) * hop + fl * 0.5) / float(SR_16K)
    vad_10ms = np.interp(t_fr, t_vad, vad_probs)

    spec_pwr = np.abs(np.fft.rfft(frames * win, n=512, axis=1)) ** 2 + 1e-15
    f512 = np.fft.rfftfreq(512, d=1.0 / SR_16K)
    m_sfm = (f512 >= 800.0) & (f512 <= 3600.0)
    m_breath = (f512 >= 500.0) & (f512 <= 6000.0)
    m_low = (f512 >= 80.0) & (f512 < 450.0)

    sfm_core = np.exp(np.mean(np.log(spec_pwr[:, m_sfm]), axis=1)) / (np.mean(spec_pwr[:, m_sfm], axis=1) + 1e-15)
    e_total = np.sum(spec_pwr, axis=1) + 1e-15
    r_breath = np.sum(spec_pwr[:, m_breath], axis=1) / e_total
    r_low = np.sum(spec_pwr[:, m_low], axis=1) / e_total

    centered = frames - np.mean(frames, axis=1, keepdims=True)
    ac = np.fft.irfft(np.abs(np.fft.rfft(centered, n=1024, axis=1)) ** 2, n=1024, axis=1)
    tonality = np.max(ac[:, 44:229], axis=1) / (ac[:, 0] + 1e-12)

    is_voiced = (vad_10ms >= 0.35) | ((tonality >= 0.42) & (rms_db > -32.0))
    guard_frames = max(1, int(round(speech_guard_ms / 10.0)))
    speech_protected = (
        np.convolve(is_voiced.astype(np.int32), np.ones(2 * guard_frames + 1, dtype=np.int32), mode="same") > 0
    )

    speech_ref_db = float(np.percentile(rms_db[is_voiced], 75)) if np.any(is_voiced) else -18.0
    non_speech = ~speech_protected
    room_floor_db = float(np.percentile(rms_db[non_speech], 25)) if int(np.sum(non_speech)) >= 10 else -60.0

    norm_db = rms_db + (-16.0 - speech_ref_db)
    in_level = ((rms_db >= -38.0) & (rms_db <= -18.0)) | ((norm_db >= -38.0) & (norm_db <= -18.0))
    above_floor = rms_db >= (room_floor_db + 5.0)
    breath_tex = (sfm_core >= 0.28) & (r_breath >= 0.55) & (r_low <= 0.35) & (tonality < 0.38)
    cand = non_speech & in_level & above_floor & breath_tex

    cand_clean = cand.copy()
    idx = np.where(cand_clean)[0]
    if len(idx) > 1:
        for a, b in zip(idx[:-1], idx[1:]):
            if b - a <= 4 and not np.any(speech_protected[a : b + 1]):
                cand_clean[a : b + 1] = True

    min_a = max(3.0, min(12.0, float(min_atten_db)))
    max_a = max(min_a, min(14.0, float(max_atten_db)))
    events: List[BreathEvent] = []
    i = 0
    while i < len(cand_clean):
        if cand_clean[i]:
            j = i
            while j < len(cand_clean) and cand_clean[j]:
                j += 1
            dur_ms = int((j - i) * 10)
            if 110 <= dur_ms <= 1100:
                t0 = max(0.0, i * 0.010)
                t1 = min(dur_sec, j * 0.010 + 0.020)
                pk_db = float(np.max(rms_db[i:j]))
                pk_norm = pk_db + (-16.0 - speech_ref_db)
                eff_pk = max(pk_db, pk_norm)
                rel = float(np.clip((eff_pk - (-36.0)) / 16.0, 0.0, 1.0))
                atten_db = round(-(min_a + (max_a - min_a) * rel), 2)
                events.append(
                    BreathEvent(
                        start_sec=round(t0, 3),
                        end_sec=round(t1, 3),
                        duration_ms=dur_ms,
                        peak_db=round(pk_db, 1),
                        attenuation_db=atten_db,
                        spectral_flatness=round(float(np.mean(sfm_core[i:j])), 2),
                    )
                )
            i = j
        else:
            i += 1

    if not events:
        return x, [], round(room_floor_db, 1)

    gain_env = np.ones(n48, dtype=np.float32)
    ramp_n = max(64, int(round((ramp_ms / 1000.0) * sr)))
    for ev in events:
        g_min = float(10.0 ** (ev.attenuation_db / 20.0))
        s_i = max(0, int(round(ev.start_sec * sr)))
        e_i = min(n48, int(round(ev.end_sec * sr)))
        seg_len = e_i - s_i
        r = min(ramp_n, seg_len // 2)
        if r < 16:
            continue
        env_seg = np.full(seg_len, g_min, dtype=np.float32)
        rd = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, r, dtype=np.float32)))
        env_seg[:r] = 1.0 - (1.0 - g_min) * rd
        env_seg[-r:] = 1.0 - (1.0 - g_min) * rd[::-1]
        gain_env[s_i:e_i] = np.minimum(gain_env[s_i:e_i], env_seg)

    return (x * gain_env).astype(np.float32), events, round(room_floor_db, 1)


def debreath_audio_file(
    input_path: str | Path,
    output_wav_path: str | Path,
    *,
    min_atten_db: float = 7.0,
    max_atten_db: float = 10.0,
    ramp_ms: float = 25.0,
    trim_start: float | None = None,
    trim_end: float | None = None,
) -> DeBreathResult:
    """Run Surgical Natural De-Breath on an audio file and write a clean 48 kHz 24-bit WAV."""
    src = Path(input_path).resolve()
    dst = Path(output_wav_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    audio = _decode_48k_mono(src, trim_start=trim_start, trim_end=trim_end)
    out, events, floor_db = apply_surgical_debreath_array(
        audio,
        sr=SR_48K,
        min_atten_db=min_atten_db,
        max_atten_db=max_atten_db,
        ramp_ms=ramp_ms,
    )
    _encode_48k_wav(out, dst)
    tot_sec = round(sum(e.end_sec - e.start_sec for e in events), 2)
    avg_att = round(sum(e.attenuation_db for e in events) / len(events), 2) if events else 0.0
    return DeBreathResult(
        output_path=str(dst),
        breaths_detected=len(events),
        total_breath_sec=tot_sec,
        avg_attenuation_db=avg_att,
        room_floor_db=floor_db,
        events=events,
    )


def preclean_deplosive_debreath_file(
    input_path: str | Path,
    output_wav_path: str | Path,
    *,
    deplosive: bool = True,
    debreath: bool = True,
    min_atten_db: float = 8.0,
    max_atten_db: float = 11.5,
    trim_start: float | None = None,
    trim_end: float | None = None,
) -> Tuple[Path, int, int]:
    """Single-pass 48 kHz decode -> De-Plosive -> Surgical De-Breath -> 24-bit WAV (zero double disk I/O!)."""
    from deplosive import apply_deplosive_array

    src = Path(input_path).resolve()
    dst = Path(output_wav_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    audio = _decode_48k_mono(src, trim_start=trim_start, trim_end=trim_end)

    plosives_n = 0
    breaths_n = 0
    if len(audio) > 0:
        if deplosive:
            audio, p_events = apply_deplosive_array(audio, sr=SR_48K)
            plosives_n = len(p_events)
        if debreath:
            audio, b_events, _ = apply_surgical_debreath_array(
                audio, sr=SR_48K, min_atten_db=min_atten_db, max_atten_db=max_atten_db
            )
            breaths_n = len(b_events)

    _encode_48k_wav(audio, dst)
    return dst, plosives_n, breaths_n
