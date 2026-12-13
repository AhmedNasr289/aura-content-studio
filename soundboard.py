"""Royalty-Free Studio SFX & Ambience Soundboard Synthesizer (16 Procedural 48 kHz WAVs)."""

from __future__ import annotations

import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

SFX_DIR = Path(__file__).resolve().parent / "sfx_library"
SR = 48000


@dataclass(frozen=True)
class SFXItem:
    """Metadata for a royalty-free studio sound effect."""

    id: str
    name: str
    category: str
    description: str
    duration_sec: float
    filename: str


SFX_CATEGORY_GUIDES: Dict[str, Dict[str, str]] = {
    "All": {
        "best_for": "Full 16-SFX Creator Toolkit covering transitions, callouts, drama, intros & beds",
        "pro_tip": "Click + Intro / + Outro / + Bed on any card to link it straight into Voice Episode Stitcher!",
    },
    "Transition": {
        "best_for": "B-roll cuts, visual whip-pans, jump-cuts & scene shifts",
        "pro_tip": "Mix transitions at -12 to -8 dBFS right across your montage xfade cut point.",
    },
    "Callout": {
        "best_for": "On-screen stats, bullet reveals, price drops & win highlights",
        "pro_tip": "Place 50 ms before text pops on screen for crisp subconscious polish.",
    },
    "Dramatic": {
        "best_for": "Cold-open hooks, plot twists, suspense pauses & documentary reveals",
        "pro_tip": "Drop music to silence right before Sub Boom or Heartbeat for maximum impact.",
    },
    "Intro/Outro": {
        "best_for": "Branded podcast openings, breaking news segments & clean sign-offs",
        "pro_tip": "Use + Intro / + Outro to crossfade automatically with your mastered voice.",
    },
    "Relaxing": {
        "best_for": "Chapter chimes, mindfulness transitions & soothing storytelling",
        "pro_tip": "Keep chimes subtle (-16 dBFS) so calm listeners stay completely relaxed.",
    },
    "Relaxing Bed": {
        "best_for": "Loopable background warmth under voiceovers, tutorials & calm essays",
        "pro_tip": "Click + Bed — AURA auto-ducks beds cleanly to -18/-22 dB beneath speech.",
    },
    "Dramatic Bed": {
        "best_for": "Investigative documentaries, true crime, deep dives & thriller narration",
        "pro_tip": "Click + Bed to layer beneath your voice with automatic sidechain ducking.",
    },
    "Tutorial": {
        "best_for": "Screen recordings, UI walkthroughs, screenshot pop-ins & checklists",
        "pro_tip": "Camera Shutter & Clean UI Click keep educational videos feeling tactile and modern.",
    },
}

SFX_CATALOG: List[SFXItem] = [
    SFXItem("whoosh", "⚡ Cinema Whoosh", "Transition", "Smooth filtered sweep for scene & B-roll cuts.", 1.1, "sfx_whoosh.wav"),
    SFXItem("pop_ding", "🔔 Crisp Pop Ding", "Callout", "Bright harmonic chime for on-screen tips & bullets.", 0.65, "sfx_pop_ding.wav"),
    SFXItem("sub_boom", "🎬 Sub Boom Impact", "Dramatic", "Deep cinematic drop for hooks & big reveals.", 1.6, "sfx_sub_boom.wav"),
    SFXItem("soft_chime", "✨ Velvet Chime", "Relaxing", "Gentle warm bell for calm storytelling & chapters.", 1.8, "sfx_soft_chime.wav"),
    SFXItem("riser", "📈 Tension Riser", "Transition", "Rising harmonic sweep leading into a key reveal.", 2.2, "sfx_riser.wav"),
    SFXItem("ui_click", "✅ Clean UI Click", "Tutorial", "Tactile modern click for step confirmations.", 0.18, "sfx_ui_click.wav"),
    SFXItem("podcast_bumper", "🎙 Podcast Chord Sting", "Intro/Outro", "Warm studio major-9th chord stinger for intros & outros.", 2.8, "sfx_podcast_bumper.wav"),
    SFXItem("calm_rain_bed", "🌊 Soft Rain Ambience (10s)", "Relaxing Bed", "Gentle loopable lo-fi rain bed for calm narration.", 10.0, "sfx_calm_rain_bed.wav"),
    SFXItem("tape_stop", "📼 Tape Stop Slowdown", "Transition", "Analog turntable brake slowdown for plot-twist pauses & comedic freeze-frames.", 1.15, "sfx_tape_stop.wav"),
    SFXItem("glitch_stutter_zap", "👾 Glitch Stutter Zap", "Transition", "Cyber FM zap with buffer-repeat stutter for fast tech & Shorts cuts.", 0.58, "sfx_glitch_stutter_zap.wav"),
    SFXItem("suspense_heartbeat", "💓 Suspense Heartbeat Pulse", "Dramatic", "Accelerating 3-beat cinematic lub-dub pulse for tension hooks & reveals.", 3.2, "sfx_suspense_heartbeat.wav"),
    SFXItem("level_up_cash", "💰 Level-Up / Cash Ding", "Callout", "Coin-drawer clink + sparkling upward bell triad for ROI stats & wins.", 0.95, "sfx_level_up_cash.wav"),
    SFXItem("breaking_news_stinger", "🚨 Breaking News Stinger", "Intro/Outro", "Urgent broadcast teletype pulses dropping into a punchy brass-synth sting.", 2.1, "sfx_breaking_news_stinger.wav"),
    SFXItem("lofi_chord_loop", "🎹 Lo-Fi Warm Chord Loop (8s)", "Relaxing Bed", "Seamless 4-bar Rhodes chord loop (Fmaj7-Em7-Dm7-Cmaj7) with subtle vinyl warmth.", 8.0, "sfx_lofi_chord_loop.wav"),
    SFXItem("cinematic_drone_bed", "🌌 Deep Cinematic Drone Bed (10s)", "Dramatic Bed", "Evolving D-minor documentary sub-drone with breathing atmospheric shimmer.", 10.0, "sfx_cinematic_drone_bed.wav"),
    SFXItem("camera_shutter", "📸 Camera Shutter Click", "Tutorial", "Crisp two-curtain DSLR mirror-slap click for screenshot & B-roll pop-ins.", 0.32, "sfx_camera_shutter.wav"),
]


def _write_wav_16(path: Path, samples: np.ndarray) -> None:
    peak = float(np.max(np.abs(samples))) + 1e-9
    norm = samples / max(1.0, peak / 0.88)
    pcm = (np.clip(norm, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def _lowpass_smooth(x: np.ndarray, kernel_size: int) -> np.ndarray:
    k = max(3, kernel_size | 1)
    win = np.hanning(k).astype(np.float32)
    win /= np.sum(win)
    return np.convolve(x, win, mode="same").astype(np.float32)


def _synth_sfx(sfx_id: str) -> np.ndarray:
    rng = np.random.default_rng(2026)

    if sfx_id == "whoosh":
        t = np.linspace(0.0, 1.1, int(SR * 1.1), endpoint=False, dtype=np.float32)
        noise = rng.normal(0.0, 1.0, size=t.shape).astype(np.float32)
        soft = _lowpass_smooth(noise, 45)
        bright = _lowpass_smooth(noise, 9) - soft
        env = np.sin(np.pi * (t / 1.1)) ** 2.2
        sweep = np.sin(np.pi * (t / 1.1)) ** 4.0
        tone = 0.15 * np.sin(2.0 * np.pi * (90.0 + 220.0 * sweep) * t)
        return (0.75 * soft * env + 0.55 * bright * sweep + tone * env) * 0.75

    if sfx_id == "pop_ding":
        t = np.linspace(0.0, 0.65, int(SR * 0.65), endpoint=False, dtype=np.float32)
        env = np.exp(-t * 7.5) * (1.0 - np.exp(-t * 250.0))
        sig = 0.6 * np.sin(2 * np.pi * 880.0 * t) + 0.3 * np.sin(2 * np.pi * 1318.5 * t) + 0.15 * np.sin(2 * np.pi * 1760.0 * t)
        return sig * env * 0.8

    if sfx_id == "sub_boom":
        t = np.linspace(0.0, 1.6, int(SR * 1.6), endpoint=False, dtype=np.float32)
        freq = 95.0 * np.exp(-t * 2.2) + 34.0
        phase = (2.0 * np.pi * np.cumsum(freq, dtype=np.float64) / SR).astype(np.float32)
        env = np.exp(-t * 2.4) * (1.0 - np.exp(-t * 180.0))
        punch = _lowpass_smooth(rng.normal(0.0, 0.4, size=t.shape).astype(np.float32), 25) * np.exp(-t * 14.0)
        return (0.85 * np.sin(phase) * env + punch) * 0.85

    if sfx_id == "soft_chime":
        t = np.linspace(0.0, 1.8, int(SR * 1.8), endpoint=False, dtype=np.float32)
        env = np.exp(-t * 2.3) * (1.0 - np.exp(-t * 80.0))
        sig = (
            0.55 * np.sin(2 * np.pi * 523.25 * t)
            + 0.30 * np.sin(2 * np.pi * 659.25 * t)
            + 0.20 * np.sin(2 * np.pi * 1046.5 * t) * np.exp(-t * 1.5)
        )
        return sig * env * 0.72

    if sfx_id == "riser":
        t = np.linspace(0.0, 2.2, int(SR * 2.2), endpoint=False, dtype=np.float32)
        p = t / 2.2
        freq = 140.0 + 780.0 * (p ** 2.2)
        phase = (2.0 * np.pi * np.cumsum(freq, dtype=np.float64) / SR).astype(np.float32)
        noise = _lowpass_smooth(rng.normal(0.0, 0.35, size=t.shape).astype(np.float32), 15)
        env = (p ** 1.8) * np.where(t > 2.12, np.maximum(0.0, (2.2 - t) / 0.08), 1.0)
        return (0.55 * np.sin(phase) + 0.35 * noise) * env * 0.8

    if sfx_id == "ui_click":
        t = np.linspace(0.0, 0.18, int(SR * 0.18), endpoint=False, dtype=np.float32)
        env = np.exp(-t * 55.0)
        sig = 0.65 * np.sin(2 * np.pi * 1400.0 * t) + 0.35 * np.sin(2 * np.pi * 2400.0 * t)
        return sig * env * 0.75

    if sfx_id == "podcast_bumper":
        t = np.linspace(0.0, 2.8, int(SR * 2.8), endpoint=False, dtype=np.float32)
        notes = [130.81, 196.00, 246.94, 293.66, 329.63]
        chord = np.zeros_like(t)
        for idx, hz in enumerate(notes):
            delay = idx * 0.055
            local_t = np.maximum(0.0, t - delay)
            n_env = np.where(t >= delay, (1.0 - np.exp(-local_t * 25.0)) * np.exp(-local_t * 1.15), 0.0)
            chord += (0.28 / (1.0 + idx * 0.15)) * (np.sin(2 * np.pi * hz * local_t) + 0.2 * np.sin(4 * np.pi * hz * local_t)) * n_env
        return chord * 0.85

    if sfx_id == "tape_stop":
        dur = 1.15
        t = np.linspace(0.0, dur, int(SR * dur), endpoint=False, dtype=np.float32)
        hold = 0.12
        u = np.clip((t - hold) / (dur - hold), 0.0, 1.0)
        speed = (1.0 - u) ** 2.35
        phase_base = (2.0 * np.pi * np.cumsum(speed, dtype=np.float64) / SR).astype(np.float32)
        notes = [261.63, 392.00, 493.88, 659.25]
        sig = np.zeros_like(t)
        for i, hz in enumerate(notes):
            w = 0.30 / (1.0 + i * 0.18)
            sig += w * (
                np.sin(hz * phase_base)
                + 0.30 * np.sin(2.0 * hz * phase_base)
                + 0.12 * np.sin(3.0 * hz * phase_base)
            )
        dull = _lowpass_smooth(sig, 55)
        tone = sig * speed + dull * (1.0 - speed)
        thump_t = np.maximum(0.0, t - (dur - 0.14))
        thump = np.where(t >= dur - 0.14, np.sin(2.0 * np.pi * 55.0 * thump_t) * np.exp(-thump_t * 32.0), 0.0)
        env = (1.0 - np.exp(-t * 140.0)) * np.clip(1.0 - np.maximum(0.0, (u - 0.88) / 0.12), 0.0, 1.0)
        return np.tanh((tone * env + 0.22 * thump) * 1.4).astype(np.float32) * 0.82

    if sfx_id == "glitch_stutter_zap":
        dur = 0.58
        t = np.linspace(0.0, dur, int(SR * dur), endpoint=False, dtype=np.float32)
        freq = 2400.0 * np.exp(-11.0 * t) + 75.0
        phase = (2.0 * np.pi * np.cumsum(freq, dtype=np.float64) / SR).astype(np.float32)
        mod = 4.5 * np.exp(-6.0 * t) * np.sin(2.73 * phase)
        zap = np.sin(phase + mod)
        grain = int(0.026 * SR)
        stut = zap.copy()
        s0 = int(0.06 * SR)
        chunk = stut[s0 : s0 + grain]
        for k in range(1, 4):
            a = s0 + k * grain
            b = min(len(stut), a + grain)
            stut[a:b] = chunk[: b - a]
        crushed = np.round(stut * 6.0) / 6.0
        sh = crushed[::8].repeat(8)[: len(crushed)]
        blend = np.where((t > 0.18) & (t < 0.42), sh, crushed)
        noise = rng.normal(0.0, 1.0, size=t.shape).astype(np.float32)
        hp_noise = noise - _lowpass_smooth(noise, 7)
        gate = np.where(np.sin(2.0 * np.pi * 38.0 * t + 12.0 * t * t) > -0.25, 1.0, 0.12)
        env = (1.0 - np.exp(-t * 350.0)) * np.exp(-t * 4.2) * np.minimum(1.0, (dur - t) / 0.02)
        return (0.68 * blend * gate + 0.30 * hp_noise * gate) * env * 0.85

    if sfx_id == "suspense_heartbeat":
        dur = 3.2
        t = np.linspace(0.0, dur, int(SR * dur), endpoint=False, dtype=np.float32)
        out = np.zeros_like(t)
        beats = [(0.15, 1.0), (1.15, 1.05), (2.02, 1.12)]
        for bt, gain in beats:
            for off, length, f0, f1, amp in [
                (0.0, 0.16, 68.0, 38.0, 1.0),
                (0.24, 0.11, 96.0, 52.0, 0.72),
            ]:
                i0 = int((bt + off) * SR)
                i1 = min(len(out), i0 + int(length * SR))
                lt = np.linspace(0.0, (i1 - i0) / SR, i1 - i0, endpoint=False, dtype=np.float32)
                f_inst = f1 + (f0 - f1) * np.exp(-lt * 16.0)
                ph = (2.0 * np.pi * np.cumsum(f_inst, dtype=np.float64) / SR).astype(np.float32)
                env = np.sin(np.pi * lt / length) ** 1.8
                thud = np.sin(ph) + 0.25 * np.sin(2.0 * ph)
                muffle = _lowpass_smooth(rng.normal(0.0, 0.35, size=lt.shape).astype(np.float32), 29)
                out[i0:i1] += gain * amp * (0.82 * thud + muffle) * env
        sub_bed = 0.07 * np.sin(2.0 * np.pi * 42.0 * t) * np.minimum(1.0, np.minimum(t / 0.25, (dur - t) / 0.35))
        return (_lowpass_smooth(out, 19) + sub_bed) * 0.90

    if sfx_id == "level_up_cash":
        dur = 0.95
        t = np.linspace(0.0, dur, int(SR * dur), endpoint=False, dtype=np.float32)
        out = np.zeros_like(t)
        noise = rng.normal(0.0, 1.0, size=t.shape).astype(np.float32)
        clink = (noise - _lowpass_smooth(noise, 5)) * np.exp(-t * 95.0) * 0.25
        clink += (0.18 * np.sin(2.0 * np.pi * 3850.0 * t) + 0.12 * np.sin(2.0 * np.pi * 5420.0 * t)) * np.exp(-t * 70.0)
        out += clink
        arp = [
            (0.02, 659.25, 0.28, 12.0),
            (0.085, 830.61, 0.32, 11.0),
            (0.15, 987.77, 0.38, 10.0),
            (0.215, 1318.51, 0.65, 4.2),
        ]
        for start, hz, amp, dec in arp:
            lt = np.maximum(0.0, t - start)
            active = (t >= start).astype(np.float32)
            env = active * (1.0 - np.exp(-lt * 260.0)) * np.exp(-lt * dec)
            bell = (
                np.sin(2.0 * np.pi * hz * lt)
                + 0.35 * np.sin(2.0 * np.pi * 2.0 * hz * lt) * np.exp(-lt * 6.0)
                + 0.18 * np.sin(2.0 * np.pi * 2.756 * hz * lt) * np.exp(-lt * 11.0)
                + 0.10 * np.sin(2.0 * np.pi * 4.07 * hz * lt) * np.exp(-lt * 16.0)
            )
            out += amp * bell * env
        return out * 0.80

    if sfx_id == "breaking_news_stinger":
        dur = 2.1
        t = np.linspace(0.0, dur, int(SR * dur), endpoint=False, dtype=np.float32)
        out = np.zeros_like(t)
        for k in range(6):
            st = k * 0.115
            lt = np.maximum(0.0, t - st)
            gate = ((t >= st) & (t < st + 0.052)).astype(np.float32)
            p_env = gate * (1.0 - np.exp(-lt * 400.0)) * np.exp(-lt * 22.0)
            out += 0.26 * (np.sin(2.0 * np.pi * 1046.5 * lt) + 0.45 * np.sin(2.0 * np.pi * 2093.0 * lt)) * p_env
        w_noise = _lowpass_smooth(rng.normal(0.0, 1.0, size=t.shape).astype(np.float32), 11)
        w_env = np.where(t < 0.74, (t / 0.74) ** 2.4, np.exp(-(t - 0.74) * 14.0))
        out += 0.24 * w_noise * w_env
        hit_t = np.maximum(0.0, t - 0.72)
        hit_on = (t >= 0.72).astype(np.float32)
        sub_f = 115.0 * np.exp(-hit_t * 6.0) + 55.0
        sub_ph = (2.0 * np.pi * np.cumsum(sub_f * hit_on, dtype=np.float64) / SR).astype(np.float32)
        out += 0.55 * np.sin(sub_ph) * hit_on * (1.0 - np.exp(-hit_t * 240.0)) * np.exp(-hit_t * 3.4)
        brass = np.zeros_like(t)
        for hz in (146.83, 220.00, 293.66, 369.99, 440.00):
            for h in range(1, 7):
                brass += (1.0 / (h ** 1.15)) * np.sin(2.0 * np.pi * hz * h * hit_t)
        b_env = hit_on * (1.0 - np.exp(-hit_t * 90.0)) * np.exp(-hit_t * 2.1) * np.minimum(1.0, (dur - t) / 0.08)
        out += 0.16 * brass * b_env
        return np.tanh(out * 1.25).astype(np.float32) * 0.85

    if sfx_id == "lofi_chord_loop":
        dur = 8.0
        n_samp = int(SR * dur)
        t = np.linspace(0.0, dur, n_samp, endpoint=False, dtype=np.float32)
        drift = 1.0 + 0.0022 * np.sin(2.0 * np.pi * 0.375 * t) + 0.0008 * np.sin(2.0 * np.pi * 1.125 * t)
        tau = (np.cumsum(drift, dtype=np.float64) / SR).astype(np.float32)
        chords = [
            (0.0, [174.61, 220.00, 261.63, 329.63]),
            (2.0, [164.81, 196.00, 246.94, 293.66]),
            (4.0, [146.83, 174.61, 220.00, 261.63]),
            (6.0, [130.81, 164.81, 196.00, 246.94]),
        ]
        pad = np.zeros(n_samp, dtype=np.float32)
        for start, notes in chords:
            for idx, hz in enumerate(notes):
                st = start + idx * 0.028
                lt = (t - st) % dur
                env = (1.0 - np.exp(-lt * 45.0)) * np.exp(-lt * 1.15) * np.where(lt < 2.4, 1.0, np.exp(-(lt - 2.4) * 3.0))
                tine = 0.22 * np.sin(2.0 * np.pi * 3.0 * hz * tau) * np.exp(-lt * 7.0)
                tone = np.sin(2.0 * np.pi * hz * tau) + 0.18 * np.sin(4.0 * np.pi * hz * tau) + tine
                pad += 0.20 * tone * env
        pad = _lowpass_smooth(pad, 15)
        white = rng.normal(0.0, 1.0, size=n_samp).astype(np.float32)
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n_samp, d=1.0 / SR)
        pink = np.fft.irfft(spec / np.maximum(1.0, np.sqrt(freqs / 200.0)), n=n_samp).astype(np.float32)
        pink /= float(np.max(np.abs(pink))) + 1e-9
        crackle = (rng.random(n_samp) < (7.0 / SR)).astype(np.float32) * rng.uniform(-0.18, 0.18, size=n_samp).astype(np.float32)
        crackle = _lowpass_smooth(crackle, 5)
        mix = np.tanh((pad + 0.03 * pink + crackle) * 1.15).astype(np.float32)
        fade = np.minimum(1.0, np.minimum(t / 0.06, (dur - t) / 0.06))
        return mix * fade * 0.42

    if sfx_id == "cinematic_drone_bed":
        dur = 10.0
        n_samp = int(SR * dur)
        t = np.linspace(0.0, dur, n_samp, endpoint=False, dtype=np.float32)
        lfo1 = 0.65 + 0.35 * np.sin(2.0 * np.pi * 0.10 * t)
        lfo2 = 0.55 + 0.45 * np.sin(2.0 * np.pi * 0.20 * t + 1.4)
        drone = (
            0.34 * np.sin(2.0 * np.pi * 36.71 * t)
            + 0.30 * np.sin(2.0 * np.pi * 73.42 * t)
            + 0.24 * np.sin(2.0 * np.pi * 73.78 * t)
            + 0.20 * np.sin(2.0 * np.pi * 110.00 * t) * lfo1
            + 0.16 * np.sin(2.0 * np.pi * 146.83 * t) * lfo2
            + 0.12 * np.sin(2.0 * np.pi * 147.25 * t) * lfo1
            + 0.10 * np.sin(2.0 * np.pi * 174.61 * t) * lfo2
        )
        white = rng.normal(0.0, 1.0, size=n_samp).astype(np.float32)
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n_samp, d=1.0 / SR)
        bp = np.exp(-0.5 * ((freqs - 750.0) / 380.0) ** 2)
        air = np.fft.irfft(spec * bp, n=n_samp).astype(np.float32)
        air /= float(np.max(np.abs(air))) + 1e-9
        fade = np.minimum(1.0, np.minimum(t / 0.6, (dur - t) / 0.6))
        return np.tanh((drone + 0.10 * air * lfo1) * 1.1).astype(np.float32) * fade * 0.38

    if sfx_id == "camera_shutter":
        dur = 0.32
        t = np.linspace(0.0, dur, int(SR * dur), endpoint=False, dtype=np.float32)
        noise = rng.normal(0.0, 1.0, size=t.shape).astype(np.float32)
        hp = noise - _lowpass_smooth(noise, 5)
        t1 = np.maximum(0.0, t - 0.005)
        on1 = (t >= 0.005).astype(np.float32)
        c1 = on1 * (
            0.65 * hp * np.exp(-t1 * 175.0)
            + (0.30 * np.sin(2.0 * np.pi * 1650.0 * t1) + 0.22 * np.sin(2.0 * np.pi * 3120.0 * t1) + 0.15 * np.sin(2.0 * np.pi * 5200.0 * t1)) * np.exp(-t1 * 110.0)
            + 0.38 * np.sin(2.0 * np.pi * 145.0 * t1) * np.exp(-t1 * 85.0)
        )
        t2 = np.maximum(0.0, t - 0.073)
        on2 = (t >= 0.073).astype(np.float32)
        c2 = on2 * (
            0.78 * hp * np.exp(-t2 * 210.0)
            + (0.28 * np.sin(2.0 * np.pi * 2240.0 * t2) + 0.20 * np.sin(2.0 * np.pi * 4350.0 * t2) + 0.14 * np.sin(2.0 * np.pi * 6800.0 * t2)) * np.exp(-t2 * 135.0)
            + 0.25 * np.sin(2.0 * np.pi * 210.0 * t2) * np.exp(-t2 * 105.0)
        )
        fade = np.minimum(1.0, (dur - t) / 0.03)
        return (c1 + c2) * fade * 0.88

    # Default: calm_rain_bed (10s soft pink rain ambience)
    t = np.linspace(0.0, 10.0, int(SR * 10.0), endpoint=False, dtype=np.float32)
    white = rng.normal(0.0, 1.0, size=t.shape).astype(np.float32)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(len(white), d=1.0 / SR)
    shaping = 1.0 / np.maximum(1.0, np.sqrt(freqs / 180.0))
    shaping[freqs < 90.0] *= 0.25
    shaping[freqs > 6500.0] *= 0.35
    rain = np.fft.irfft(spec * shaping, n=len(white)).astype(np.float32)
    rain /= float(np.max(np.abs(rain))) + 1e-9
    swell = 0.82 + 0.18 * np.sin(2 * np.pi * 0.15 * t)
    fade = np.minimum(1.0, np.minimum(t / 0.5, (10.0 - t) / 0.5))
    return rain * swell * fade * 0.28


def ensure_sfx_library() -> List[Dict[str, object]]:
    """Generate and cache all 16 royalty-free studio SFX files on disk."""
    SFX_DIR.mkdir(parents=True, exist_ok=True)
    out: List[Dict[str, object]] = []
    for item in SFX_CATALOG:
        p = SFX_DIR / item.filename
        if not p.is_file() or p.stat().st_size < 2000:
            _write_wav_16(p, _synth_sfx(item.id))
        d = asdict(item)
        d["url"] = f"/api/sfx/{item.filename}"
        d["download_url"] = f"/api/sfx/{item.filename}?download=1"
        out.append(d)
    return out
