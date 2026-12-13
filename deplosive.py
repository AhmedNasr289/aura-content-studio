"""Surgical Sub-140 Hz De-Plosive Transient Shield (Pure NumPy Overlap-Save Zero-Phase Crossover)."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

from analyzer import get_ffmpeg_exe

SR_48K = 48000


@dataclass(frozen=True)
class PlosiveEvent:
    """Single detected aerodynamic P/B plosive puff event."""

    start_sec: float
    end_sec: float
    duration_ms: int
    peak_lf_to_mid_db: float
    attenuation_db: float


@dataclass(frozen=True)
class DePlosiveResult:
    """Summary of a De-Plosive Transient Shield pass."""

    output_path: str
    plosives_tamed: int
    avg_attenuation_db: float
    events: List[PlosiveEvent]


def _zero_phase_band_split_chunked(
    x: np.ndarray,
    sr: int = SR_48K,
    cutoff_hz: float = 140.0,
    blk: int = 524288,
    pad: int = 8192,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Memory-safe overlap-save zero-phase split into LF (<cutoff), residual HF (x - LF), and Mid (200-1500 Hz)."""
    n = len(x)
    if n < 256:
        return np.zeros_like(x), x.copy(), x.copy()

    lf_out = np.empty(n, dtype=np.float32)
    mid_out = np.empty(n, dtype=np.float32)

    fft_len = 1 << int(np.ceil(np.log2(min(n, blk) + 2 * pad)))
    freqs = np.fft.rfftfreq(fft_len, d=1.0 / float(sr))

    # Smooth cosine transition 122-168 Hz around cutoff_hz (exact unity sum: lf + hf == x!)
    lo_c = max(60.0, cutoff_hz - 18.0)
    hi_c = cutoff_hz + 28.0
    u = np.clip((freqs - lo_c) / max(1.0, hi_c - lo_c), 0.0, 1.0)
    lf_mask = (0.5 * (1.0 + np.cos(np.pi * u))).astype(np.float32)

    # Smooth mid-vowel reference band (200 - 1500 Hz)
    m_lo = np.clip((freqs - 170.0) / 60.0, 0.0, 1.0)
    m_hi = np.clip((1650.0 - freqs) / 300.0, 0.0, 1.0)
    mid_mask = (0.5 * (1.0 - np.cos(np.pi * m_lo)) * 0.5 * (1.0 - np.cos(np.pi * m_hi))).astype(np.float32)

    pos = 0
    while pos < n:
        end = min(n, pos + blk)
        s0 = max(0, pos - pad)
        s1 = min(n, end + pad)
        left_pad = pos - s0
        seg = x[s0:s1]
        if len(seg) < fft_len:
            seg_fft = np.pad(seg, (0, fft_len - len(seg)), mode="constant")
        else:
            seg_fft = seg[:fft_len]

        spec = np.fft.rfft(seg_fft)
        lf_blk = np.fft.irfft(spec * lf_mask, n=fft_len).astype(np.float32)
        mid_blk = np.fft.irfft(spec * mid_mask, n=fft_len).astype(np.float32)

        take = end - pos
        lf_out[pos:end] = lf_blk[left_pad : left_pad + take]
        mid_out[pos:end] = mid_blk[left_pad : left_pad + take]
        pos = end

    hf_out = (x - lf_out).astype(np.float32)
    return lf_out, hf_out, mid_out


def apply_deplosive_array(
    audio_48k: np.ndarray,
    *,
    sr: int = SR_48K,
    cutoff_hz: float = 140.0,
    min_atten_db: float = 6.0,
    max_atten_db: float = 13.5,
    max_burst_ms: float = 125.0,
    ramp_ms: float = 8.0,
) -> Tuple[np.ndarray, List[PlosiveEvent]]:
    """Attenuate ONLY aerodynamic P/B plosive puffs (<140 Hz) by -6..-13.5 dB while leaving vowels +0.00 dB untouched."""
    x = np.nan_to_num(audio_48k, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    n = len(x)
    if n < sr // 4:
        return x, []

    lf_sig, hf_sig, mid_sig = _zero_phase_band_split_chunked(x, sr=sr, cutoff_hz=cutoff_hz)

    win_n = max(64, int(round(0.012 * sr)))  # 12 ms window
    hop_n = max(32, int(round(0.005 * sr)))  # 5 ms hop
    n_fr = max(1, (n - win_n) // hop_n + 1)
    if n_fr < 10:
        return x, []

    lf_fr = np.lib.stride_tricks.sliding_window_view(lf_sig, win_n)[::hop_n][:n_fr]
    mid_fr = np.lib.stride_tricks.sliding_window_view(mid_sig, win_n)[::hop_n][:n_fr]
    full_fr = np.lib.stride_tricks.sliding_window_view(x, win_n)[::hop_n][:n_fr]

    lf_db = 20.0 * np.log10(np.sqrt(np.mean(lf_fr * lf_fr, axis=1) + 1e-12) + 1e-9)
    mid_db = 20.0 * np.log10(np.sqrt(np.mean(mid_fr * mid_fr, axis=1) + 1e-12) + 1e-9)
    full_db = 20.0 * np.log10(np.sqrt(np.mean(full_fr * full_fr, axis=1) + 1e-12) + 1e-9)

    speech_p85 = float(np.percentile(full_db, 85))
    level_floor = max(-50.0, speech_p85 - 14.0)
    lf_to_mid = lf_db - mid_db

    # Vectorized local 80 ms pre/post median context for fast O(N) transient jump detection (even on 1h podcasts)
    ctx = max(4, int(round(0.080 / 0.005)))  # 16 frames = 80 ms
    if n_fr > ctx + 4:
        pad_pre = np.pad(lf_db, (ctx + 2, 0), mode="edge")
        pre_wins = np.lib.stride_tricks.sliding_window_view(pad_pre, ctx)[:n_fr]
        pre_med = np.median(pre_wins, axis=1)
        pad_post = np.pad(lf_db, (0, ctx + 3), mode="edge")
        post_wins = np.lib.stride_tricks.sliding_window_view(pad_post[3:], ctx)[:n_fr]
        post_med = np.median(post_wins, axis=1)
        lf_jump = (lf_db - np.minimum(pre_med, post_med)).astype(np.float32)
    else:
        lf_jump = np.zeros(n_fr, dtype=np.float32)

    cand = (lf_db >= level_floor) & (lf_to_mid >= 6.0) & ((lf_jump >= 5.5) | (lf_to_mid >= 10.5))

    # Close 1-frame (5 ms) micro-gaps inside a burst
    cand_c = cand.copy()
    for k in range(1, n_fr - 1):
        if not cand_c[k] and cand_c[k - 1] and cand_c[k + 1]:
            cand_c[k] = True

    events: List[PlosiveEvent] = []
    i = 0
    while i < n_fr:
        if cand_c[i]:
            j = i
            while j < n_fr and cand_c[j]:
                j += 1
            dur_ms = int(round((j - i) * 5.0 + 12.0))
            if 15 <= dur_ms <= int(max_burst_ms):
                s_i = max(0, i * hop_n - int(0.006 * sr))
                e_i = min(n, (j - 1) * hop_n + win_n + int(0.006 * sr))
                seg = x[s_i:e_i]
                peak_ratio = float(np.max(lf_to_mid[i:j]))

                # Aerodynamic sub-fundamental check: protects short tonal nasals (/m/ at 112 Hz)
                n_fft = max(1024, 1 << int(np.ceil(np.log2(max(256, len(seg))))))
                sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=n_fft)) ** 2
                fr = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
                m_sub = (fr >= 25.0) & (fr <= 98.0)
                m_f0 = (fr > 98.0) & (fr <= 145.0)
                sub_db = 10.0 * np.log10(float(np.mean(sp[m_sub])) + 1e-15) if np.any(m_sub) else -100.0
                f0_db = 10.0 * np.log10(float(np.mean(sp[m_f0])) + 1e-15) if np.any(m_f0) else -100.0

                if (sub_db >= f0_db - 6.0) or (peak_ratio >= 12.0):
                    sev = float(np.clip((peak_ratio - 6.0) / 10.0, 0.0, 1.0))
                    atten_db = round(-(min_atten_db + (max_atten_db - min_atten_db) * sev), 2)
                    events.append(
                        PlosiveEvent(
                            start_sec=round(s_i / float(sr), 4),
                            end_sec=round(e_i / float(sr), 4),
                            duration_ms=dur_ms,
                            peak_lf_to_mid_db=round(peak_ratio, 1),
                            attenuation_db=atten_db,
                        )
                    )
            i = j
        else:
            i += 1

    if not events:
        return x, []

    gain_lf = np.ones(n, dtype=np.float32)
    ramp_n = max(32, int(round((ramp_ms / 1000.0) * sr)))
    for ev in events:
        g_min = float(10.0 ** (ev.attenuation_db / 20.0))
        s_i = max(0, int(round(ev.start_sec * sr)))
        e_i = min(n, int(round(ev.end_sec * sr)))
        seg_len = e_i - s_i
        if seg_len < 32:
            continue
        r = min(ramp_n, seg_len // 2)
        env = np.full(seg_len, g_min, dtype=np.float32)
        rd = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, r, dtype=np.float32)))
        env[:r] = 1.0 - (1.0 - g_min) * rd
        env[-r:] = 1.0 - (1.0 - g_min) * rd[::-1]
        gain_lf[s_i:e_i] = np.minimum(gain_lf[s_i:e_i], env)

    out = (lf_sig * gain_lf + hf_sig).astype(np.float32)
    return out, events


def deplosive_audio_file(
    input_path: str | Path,
    output_wav_path: str | Path,
    *,
    trim_start: float | None = None,
    trim_end: float | None = None,
) -> DePlosiveResult:
    """Run De-Plosive Transient Shield on an audio file and write a clean 48 kHz 24-bit WAV."""
    ffmpeg = get_ffmpeg_exe()
    src = Path(input_path).resolve()
    dst = Path(output_wav_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)

    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error"]
    if trim_start is not None and trim_start > 0:
        cmd.extend(["-ss", f"{trim_start:.3f}"])
    if trim_end is not None and trim_end > 0 and (trim_start is None or trim_end > trim_start):
        cmd.extend(["-to", f"{trim_end:.3f}"])
    cmd.extend(["-i", str(src), "-vn", "-ac", "1", "-ar", str(SR_48K), "-f", "f32le", "-"])
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(f"De-plosive decode failed: {proc.stderr.decode(errors='replace')[-400:]}")
    audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()

    out, events = apply_deplosive_array(audio, sr=SR_48K)
    enc = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-y", "-loglevel", "error",
            "-f", "f32le", "-ar", str(SR_48K), "-ac", "1", "-i", "-",
            "-c:a", "pcm_s24le", str(dst),
        ],
        input=np.clip(out, -1.0, 1.0).astype(np.float32).tobytes(),
        capture_output=True,
        check=False,
    )
    if enc.returncode != 0:
        raise RuntimeError(f"De-plosive encode failed: {enc.stderr.decode(errors='replace')[-400:]}")

    avg_att = round(sum(e.attenuation_db for e in events) / len(events), 2) if events else 0.0
    return DePlosiveResult(
        output_path=str(dst),
        plosives_tamed=len(events),
        avg_attenuation_db=avg_att,
        events=events,
    )
