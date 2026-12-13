"""Agentic Audio Advisor, Dynamic Best-Quality Guide, and Self-Learning Preference Memory."""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List

from analyzer import AudioMetrics, analyze_audio
from deplosive import apply_deplosive_array
from presets import ULTRA_STUDIO_PROFILES, ProcessingOptions, get_preset, select_noise_tier
from spectral_ai import (
    _decode_representative_48k,
    analyze_spectral_profile,
    calibrate_dynamic_sibilance,
    detect_dynamic_resonances,
)

LEARNING_FILE = Path(__file__).resolve().parent / "learning_store.json"
LEARNING_LOCK = threading.Lock()


@dataclass(frozen=True)
class AudioAdvice:
    """Real-time acoustic diagnosis and optimal studio settings recommendation."""

    health_score: int  # 0 to 100
    grade: str  # "Studio Ready", "Good", "Needs Cleanup", "Rescue Needed"
    diagnoses: List[str]
    tips: List[str]
    recommended_denoise_mode: str
    recommended_ai_mix: int  # 0 to 100
    recommended_tone: str
    recommended_repair: bool
    recommended_dereverb: bool
    recommended_multiband: bool
    recommended_trim_silence: bool
    learned_bias_applied: bool
    metrics: Dict[str, Any]
    spectral: Dict[str, Any] | None = None
    plosives_detected: int = 0
    sibilance_spike_db: float = 0.0
    sibilance_fc_hz: int = 7000
    resonances_detected: int = 0
    recommended_ultra_studio: bool = True
    recommended_deplosive: bool = True
    recommended_debreath: bool = True
    recommended_dynamic_deess: bool = True
    recommended_reference_profile: str = "crisp_youtube_creator"
    recommended_analog_sheen: str = "subtle"


DYNAMIC_GUIDES: Dict[str, Dict[str, Any]] = {
    "youtube": {
        "title": "YouTube & Video Voiceover — Ultimate Quality Guide",
        "target_summary": "-14.0 LUFS | -1.0 dBTP True Peak | 48 kHz WAV / Lossless MP4 Remux",
        "mic_tips": [
            "Keep mic 15–20 cm (6–8 in) away, angled 30° off-axis to stop harsh 'P'/'B' plosives.",
            "Record in 48 kHz mono so your voice matches YouTube's native video audio clock.",
            "Leave 4 seconds of room silence before speaking — helps AI separate room hiss cleanly.",
        ],
        "settings_guide": [
            "Noise Engine: Use 'RNNoise Neural AI' at 75–85% for normal rooms, or 'Extreme Dual-Stage AI' for AC/traffic.",
            "Tone: 'Crisp YouTube' boosts 3.8 kHz speech clarity and 11 kHz air so your voice cuts through phone speakers.",
            "Video Workflow: Drop your raw .MP4 directly — AURA remuxes studio audio with zero video quality loss (-c:v copy).",
        ],
    },
    "podcast": {
        "title": "Podcast (Spotify & Apple) — Ultimate Quality Guide",
        "target_summary": "-16.0 LUFS | -1.0 dBTP True Peak | 44.1 kHz 192 kbps MP3",
        "mic_tips": [
            "Speak closer (10–15 cm) with a pop filter for rich, intimate broadcast proximity bass.",
            "Use headphones during recording so guest audio or music never bleeds into your mic.",
            "Aim for raw peaks between -12 dB and -6 dB — never hit 0 dB red.",
        ],
        "settings_guide": [
            "Tone: 'Warm Broadcast Radio' adds silky low-end warmth (+2.5 dB at 130 Hz) while cutting 300 Hz boxiness.",
            "Multiband Compression: Keep 3-Band Multiband ON so excited laughs and quiet remarks stay effortlessly balanced.",
            "Show Notes: Run Whisper AI + Creator Pack after mastering to get instant timestamped show notes and social quotes.",
        ],
    },
    "audiobook": {
        "title": "Audiobook (ACX / Audible) — Ultimate Quality Guide",
        "target_summary": "-20.0 LUFS | -3.0 dBTP Max Peak | -23 to -18 dB RMS | 192 kbps CBR MP3",
        "mic_tips": [
            "Drink room-temperature water before recording to minimize dry mouth clicks (Click Repair catches the rest).",
            "Maintain consistent seating posture across chapters so your voice tone stays identical.",
            "Keep room noise floor below -60 dB if possible (turn off fans/AC during chapter takes).",
        ],
        "settings_guide": [
            "Tone: 'Natural (Transparent)' preserves authentic narrator emotion without artificial radio coloration.",
            "AI Mix: Keep RNNoise AI around 60–75% so subtle breath realism stays intact and never sounds gated.",
            "ACX Auto-Pilot: Use 'Agentic Auto-Master' — it verifies RMS (-23 to -18 dB) and -3.0 dBTP peak automatically.",
        ],
    },
    "voicememo": {
        "title": "Voice Memo & Noisy Room Rescue — Ultimate Quality Guide",
        "target_summary": "-16.0 LUFS | Heavy Dual-Stage AI Denoise | Auto-Trim Silence",
        "mic_tips": [
            "Hold your phone bottom-mic 12–18 cm from your chin, slightly off to the side (not directly in front of breath).",
            "Face a soft surface (curtains, closet, couch) instead of bare glass or tile walls to cut room echo in half.",
        ],
        "settings_guide": [
            "Noise Engine: 'Extreme Dual-Stage AI' combines RNNoise neural separation + Non-Local Means spectral cleanup.",
            "Room Echo Tightener: Keep ON to pull down hollow reverb tails between words.",
            "Auto-Trim Silence: Keep ON to tighten long pauses and make voice notes crisp and fast to listen to.",
        ],
    },
    "shorts_reels": {
        "title": "TikTok / YouTube Shorts / Reels — Viral Mobile Guide",
        "target_summary": "-13.0 LUFS | -1.0 dBTP | Fast 4:1 Punch + Auto-Trim Dead Air",
        "mic_tips": [
            "Deliver the first 2 seconds with high energy — mobile viewers scroll fast if the hook starts quiet.",
            "Keep sentences crisp; Auto-Trim + Filler-Word Cleaner tighten pacing automatically for maximum retention.",
        ],
        "settings_guide": [
            "Loudness: -13 LUFS hits loud and clear on tiny phone speakers without distorting.",
            "Audiogram Studio: Render directly to 9:16 (1080x1920) with Glowing Waveform + burned-in Whisper captions!",
        ],
    },
    "course_tutorial": {
        "title": "Online Courses & Tutorials (Udemy / YouTube) — Clarity Guide",
        "target_summary": "-15.0 LUFS | -1.0 dBTP | Non-Fatiguing Natural Tone | 48 kHz WAV",
        "mic_tips": [
            "Place mechanical keyboards behind the mic's null point (cardioid rejection zone).",
            "Keep consistent mic distance across all lessons so students never touch their volume knob.",
        ],
        "settings_guide": [
            "Tone: 'Natural' prevents ear fatigue during 30–60 minute lessons while keeping consonants crisp.",
            "Batch/Inbox: Drop all recorded lessons into C:\\dev\\voice-studio\\inbox for identical studio loudness across the entire course.",
        ],
    },
    "streaming_gaming": {
        "title": "Streaming & Gaming Commentary (Twitch / Kick) — Pro Guide",
        "target_summary": "-14.0 LUFS | -1.0 dBTP | Heavy Keyboard/Fan AI + Fast Shout Limiter",
        "mic_tips": [
            "Use a boom arm with shock mount so desk slams and mouse clicks don't rumble into the mic.",
            "Fast 8 ms compressor attack catches hype screams smoothly without ear-piercing clipping.",
        ],
        "settings_guide": [
            "Noise Engine: Heavy RNNoise AI strips PC fans and mechanical keyboard clacks while keeping voice punchy.",
            "Viral Clips: Run Viral Clip Finder on stream highlights to extract the best 30–60s moments for Shorts!",
        ],
    },
    "broadcast_tv": {
        "title": "Broadcast TV & Radio Commercial (EBU R128) — Compliance Guide",
        "target_summary": "-23.0 LUFS | -1.0 dBTP | Strict EBU R128 Broadcast Spec | 48 kHz 24-bit WAV",
        "mic_tips": [
            "Record in 48 kHz 24-bit WAV in a dry room for maximum broadcast headroom.",
            "Leave 0.5 seconds of clean lead-in and lead-out silence for broadcast ingest systems.",
        ],
        "settings_guide": [
            "Strict Compliance: Targets exact -23.0 LUFS (±0.5) and -1.0 dBTP ceiling required by European/global TV & radio stations.",
            "Tone: 'Warm Broadcast Radio' delivers authoritative, agency-ready commercial voiceover presence.",
        ],
    },
    "relaxing_story": {
        "title": "Relaxing / Calm Narration & Storytelling — Velvet Voice Guide",
        "target_summary": "-18.0 LUFS | -1.5 dBTP | Velvet Anti-Harshness EQ | Ultra-Natural 35% AI Mix",
        "mic_tips": [
            "Speak softly and slightly closer (12–15 cm) — calm vocal cords naturally produce richer, warmer chest harmonics.",
            "Keep AI Denoise light (25–40%) on quiet rooms so your natural breath and human warmth stay 100% intact.",
        ],
        "settings_guide": [
            "Velvet Tone: Gently dips the 3.1 kHz ear-fatigue zone (-1.6 dB) while warming 135 Hz lows and 11.5 kHz silky air.",
            "Optical Smoothness: 2.0:1 soft-knee compression keeps every word soothing and even — zero pumping or harshness.",
        ],
    },
}


def _load_store(path: Path = LEARNING_FILE) -> Dict[str, Any]:
    if not path.is_file():
        return {"events": [], "preferences": {}}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"events": [], "preferences": {}}


def _save_store(data: Dict[str, Any], path: Path = LEARNING_FILE) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def record_feedback(
    *,
    preset: str,
    tone: str,
    denoise_mode: str,
    ai_mix: float,
    rating: int,  # +1 (thumbs up) or -1 (thumbs down)
    note: str = "",
    path: Path = LEARNING_FILE,
) -> Dict[str, Any]:
    """Record user thumbs-up/down feedback to self-improve future recommendations (thread-safe & atomic)."""
    with LEARNING_LOCK:
        store = _load_store(path)
        events: List[Dict[str, Any]] = store.setdefault("events", [])
        events.append(
            {
                "ts": int(time.time()),
                "preset": preset,
                "tone": tone,
                "denoise_mode": denoise_mode,
                "ai_mix": round(float(ai_mix), 2),
                "rating": 1 if rating > 0 else -1,
                "note": note.strip()[:160],
            }
        )
        store["events"] = events[-200:]

        prefs: Dict[str, Any] = store.setdefault("preferences", {})
        pos_for_preset = [e for e in store["events"] if e["preset"] == preset and e["rating"] > 0]
        neg_for_preset = [e for e in store["events"] if e["preset"] == preset and e["rating"] < 0]

        if pos_for_preset:
            avg_mix = sum(e["ai_mix"] for e in pos_for_preset) / len(pos_for_preset)
            tones = [e["tone"] for e in pos_for_preset]
            modes = [e["denoise_mode"] for e in pos_for_preset]
            best_tone = max(set(tones), key=tones.count)
            best_mode = max(set(modes), key=modes.count)
            prefs[preset] = {
                "preferred_tone": best_tone,
                "preferred_denoise_mode": best_mode,
                "preferred_ai_mix": round(avg_mix, 2),
                "likes": len(pos_for_preset),
                "dislikes": len(neg_for_preset),
            }
        elif neg_for_preset:
            last_mix = neg_for_preset[-1]["ai_mix"]
            prefs[preset] = {
                "preferred_tone": "natural",
                "preferred_denoise_mode": "ai",
                "preferred_ai_mix": round(max(0.55, last_mix - 0.12), 2),
                "likes": 0,
                "dislikes": len(neg_for_preset),
            }

        _save_store(store, path)
    return get_learning_summary(path)


def get_learning_summary(path: Path = LEARNING_FILE) -> Dict[str, Any]:
    """Return a summary of what the self-learning advisor has learned."""
    with LEARNING_LOCK:
        store = _load_store(path)
    events = store.get("events", [])
    likes = sum(1 for e in events if e.get("rating", 0) > 0)
    dislikes = sum(1 for e in events if e.get("rating", 0) < 0)
    return {
        "total_feedback": len(events),
        "likes": likes,
        "dislikes": dislikes,
        "learned_preferences": store.get("preferences", {}),
    }


def get_dynamic_guide(preset_name: str, studio: str = "voice", path: Path = LEARNING_FILE) -> Dict[str, Any]:
    """Return studio-aware dynamic quality guidance + learned preferences & Creator DNA."""
    from ai_director import STUDIO_COACH_RECIPES, get_creator_dna

    key = preset_name.strip().lower()
    st_key = (studio or "voice").strip().lower()
    guide = DYNAMIC_GUIDES.get(key, DYNAMIC_GUIDES["youtube"])
    learning = get_learning_summary(path)
    studio_recipe = STUDIO_COACH_RECIPES.get(st_key, STUDIO_COACH_RECIPES["voice"])
    return {
        "preset": key,
        "studio": st_key,
        "guide": guide,
        "studio_recipe": studio_recipe,
        "learning": learning,
        "dna": get_creator_dna(path),
    }


def diagnose_and_advise(
    audio_path: str | Path,
    target_preset: str = "youtube",
    *,
    store_path: Path = LEARNING_FILE,
) -> AudioAdvice:
    """Analyze raw audio and return Health Score, diagnoses, tips, and optimal settings."""
    preset = get_preset(target_preset)
    m: AudioMetrics = analyze_audio(audio_path)

    score = 100
    diagnoses: List[str] = []
    tips: List[str] = []

    # 1. Unified 4-tier noise floor & Creator DNA assessment (shared with Agent Master & AI Director!)
    with LEARNING_LOCK:
        store = _load_store(store_path)
    learned = store.get("preferences", {}).get(preset.name)
    dna = store.get("dna_traits") or {}
    nat_dna = float(dna.get("audio_naturalness", 0.0))

    rec_mode, tier_mix = select_noise_tier(m.noise_floor_db, nat_dna=nat_dna, preset_name=preset.name)
    rec_mix = int(round(tier_mix * 100))
    rec_dereverb = False

    if m.noise_floor_db > -40.0:
        score -= 28
        diagnoses.append(f"Heavy background noise detected (floor {m.noise_floor_db:.1f} dB).")
        tips.append("Ultra Booth: GTCRN Deep Neural ONNX Denoise & Dereverb (48 kHz Silero-VAD Air + Auto 50/60 Hz De-Hum).")
    elif m.noise_floor_db > -54.0:
        score -= 14
        diagnoses.append(f"Moderate room noise / echo detected (floor {m.noise_floor_db:.1f} dB).")
        tips.append(f"Ultra Booth: Dual-Neural Hybrid 48 kHz ({rec_mix}%) for clean pauses + warm human vowels.")
    elif m.noise_floor_db > -60.0:
        diagnoses.append(f"Quiet room detected (floor {m.noise_floor_db:.1f} dB).")
        tips.append(f"Naturalness Guard: gentle {rec_mix}% RNNoise AI mix protects human breath & texture.")
    else:
        diagnoses.append(f"Treated studio booth (floor {m.noise_floor_db:.1f} dB) — zero neural coloration needed!")
        tips.append("Treated Studio Air Guard: neural denoise OFF (0%) preserves 100% natural shimmer & air.")

    # 2. Clipping / Peak headroom assessment
    rec_repair = True
    if m.true_peak_dbtp > -0.3:
        score -= 22
        diagnoses.append(f"Clipping risk detected (peak {m.true_peak_dbtp:.2f} dBTP).")
        tips.append("De-Clipper & 4x Oversampled True-Peak ASC Limiter active. Lower mic gain slightly on future takes.")
    elif m.integrated_lufs < -28.0:
        score -= 12
        diagnoses.append(f"Low recording volume ({m.integrated_lufs:.1f} LUFS).")
        tips.append(f"Analytical 0 VU staging + 2-Pass EBU R128 will cleanly lift your voice to {preset.target_lufs:.0f} LUFS.")
    else:
        diagnoses.append(f"Healthy input level ({m.integrated_lufs:.1f} LUFS, peak {m.true_peak_dbtp:.2f} dBTP).")

    # 3. Dynamics / Crest factor & Loudness Range (LRA) assessment
    rec_multiband = False  # Ultra Studio uses 0 VU Serial 1176 FET -> LA-2A Optical
    rec_tone = preset.default_tone
    uprof = ULTRA_STUDIO_PROFILES.get(preset.name, ULTRA_STUDIO_PROFILES["youtube"])
    rec_ref = str(uprof["ref"])
    rec_sheen = str(uprof["sheen"])

    if m.lra_lu > 10.5:
        score -= 8
        diagnoses.append(f"Uneven volume swings across sentences (LRA {m.lra_lu:.1f} LU).")
        tips.append("0 VU Gain-Staged Serial 1176 FET -> LA-2A Optical keeps quiet and loud sentences effortlessly level.")
    if m.crest_factor_db > 16.0:
        score -= 8
        diagnoses.append(f"Wide vocal transients (crest {m.crest_factor_db:.1f} dB — sharp peaks vs soft words).")
        tips.append("Fast 1176 FET peak-catcher + smooth LA-2A optical glue will round off sharp peaks transparently.")
    elif m.crest_factor_db < 8.0 and m.rms_db > -50.0:
        diagnoses.append(f"Already dense/close-mic voice (crest {m.crest_factor_db:.1f} dB).")
        tips.append("Using Velvet/Natural Studio curve so the voice stays open, warm, and non-fatiguing.")
        rec_tone = "velvet_relaxing" if preset.name == "relaxing_story" else "natural"
    else:
        diagnoses.append(f"Balanced vocal dynamics (crest {m.crest_factor_db:.1f} dB, LRA {m.lra_lu:.1f} LU).")

    # 4. Blend in self-learned user preferences (including dislike-only & preferred_denoise_mode!) + Creator DNA
    learned_applied = False
    if learned and (learned.get("likes", 0) >= 1 or learned.get("dislikes", 0) >= 1):
        rec_tone = learned.get("preferred_tone", rec_tone)
        if rec_mode != "off":
            learned_mix = int(round(float(learned.get("preferred_ai_mix", rec_mix / 100.0)) * 100))
            rec_mix = int(round((rec_mix + learned_mix) / 2.0))
            pref_dm = str(learned.get("preferred_denoise_mode") or "").strip()
            if pref_dm in ("ai", "gtcrn_ensemble", "gtcrn_ultra") and m.noise_floor_db > -58.0 and learned.get("likes", 0) >= 2:
                rec_mode = pref_dm
        learned_applied = True
        if learned.get("likes", 0) >= 1:
            tips.append(
                f"Self-Learning AI applied your preferred '{rec_tone}' tone & {rec_mix}% mix "
                f"(learned from {learned['likes']} liked master(s))."
            )
        else:
            tips.append(
                f"Self-Learning AI softened mix to {rec_mix}% after {learned['dislikes']} 'Too Processed' rating(s)."
            )
    if abs(nat_dna) >= 0.25:
        if nat_dna >= 0.40 and rec_tone == "crisp_youtube":
            rec_tone = "velvet_relaxing"
            rec_ref = "velvet_audiobook_acx"
        if nat_dna >= 0.45 and rec_sheen == "subtle":
            rec_sheen = "warm"
        learned_applied = True
        tips.append(
            f"Creator DNA ({'Velvet Organic' if nat_dna > 0 else 'Max Neural Rescue'} bias) tuned Ultra Studio parameters."
        )

    # 5. Deep v17 Acoustic Diagnostics: 6-Band Spectral + Plosives + Dynamic Sibilance + Narrowband Resonances
    spec = analyze_spectral_profile(audio_path)
    diagnoses.extend(spec.spectral_insights[:5])
    if spec.detected_hum_hz:
        score -= 8
    if spec.harshness_excess_db >= 2.0:
        score -= 6
    if spec.mud_excess_db >= 2.0:
        score -= 5
    if spec.sibilance_excess_db >= 2.5:
        score -= 5

    plosives_n = 0
    sib_spike = 0.0
    sib_fc = 7000
    res_n = 0
    try:
        probe_arr = _decode_representative_48k(Path(audio_path).resolve())
        _, dp_evs = apply_deplosive_array(probe_arr, sr=48000)
        plosives_n = len(dp_evs)
        if plosives_n >= 1:
            score -= min(10, 4 + plosives_n * 2)
            diagnoses.append(f"Detected {plosives_n} low-end P/B mic plosive pop(s) (<140 Hz) -> De-Plosive Shield will cut -12 dB transparently.")
        sib_plan = calibrate_dynamic_sibilance(probe_arr, sr=48000)
        sib_spike = float(sib_plan.spike_db)
        sib_fc = int(sib_plan.fc_hz)
        if sib_plan.sibilant_detected:
            score -= min(9, int(round(4 + max(0.0, sib_spike - 5.0) * 0.5)))
            diagnoses.append(f"Sharp sibilance bursts (+{sib_spike:.1f} dB @ {sib_fc} Hz) -> Dynamic Sibilance Soothe calibrated.")
        res_peaks = detect_dynamic_resonances(probe_arr, sr=48000)
        res_n = len(res_peaks)
        if res_n >= 1:
            score -= min(6, res_n * 3)
            hz_str = ", ".join(f"{p.freq_hz} Hz" for p in res_peaks)
            diagnoses.append(f"Detected {res_n} narrow room/mic resonance(s) ({hz_str}) -> Dynamic Resonance Tamer active.")
    except Exception:
        pass

    score = max(15, min(100, score))
    if score >= 85:
        grade = "Studio Ready"
    elif score >= 68:
        grade = "Good"
    elif score >= 48:
        grade = "Needs Cleanup"
    else:
        grade = "Rescue Needed"

    return AudioAdvice(
        health_score=score,
        grade=grade,
        diagnoses=diagnoses,
        tips=tips,
        recommended_denoise_mode=rec_mode,
        recommended_ai_mix=rec_mix,
        recommended_tone=rec_tone,
        recommended_repair=rec_repair,
        recommended_dereverb=rec_dereverb,
        recommended_multiband=rec_multiband,
        recommended_trim_silence=preset.trim_silence_default,
        learned_bias_applied=learned_applied,
        metrics=asdict(m),
        spectral=asdict(spec),
        plosives_detected=plosives_n,
        sibilance_spike_db=round(sib_spike, 1),
        sibilance_fc_hz=sib_fc,
        resonances_detected=res_n,
        recommended_ultra_studio=True,
        recommended_deplosive=True,
        recommended_debreath=True,
        recommended_dynamic_deess=True,
        recommended_reference_profile=rec_ref,
        recommended_analog_sheen=rec_sheen,
    )


def advice_to_options(advice: AudioAdvice) -> ProcessingOptions:
    """Convert an AudioAdvice recommendation directly into v17 Ultra Studio ProcessingOptions."""
    spec = advice.spectral or {}
    hp_override = spec.get("recommended_highpass_hz")
    adaptive_eq = tuple(spec.get("adaptive_eq_filters") or ())
    return ProcessingOptions(
        denoise_mode=advice.recommended_denoise_mode,
        ai_mix=advice.recommended_ai_mix / 100.0,
        tone=advice.recommended_tone,
        repair=advice.recommended_repair,
        dereverb=advice.recommended_dereverb,
        multiband=advice.recommended_multiband,
        trim_silence=advice.recommended_trim_silence,
        highpass_override_hz=int(hp_override) if hp_override else None,
        adaptive_eq_filters=adaptive_eq,
        deplosive=advice.recommended_deplosive,
        debreath=advice.recommended_debreath,
        dynamic_deess=advice.recommended_dynamic_deess,
        dynamic_resonance_tamer=True,
        serial_studio_comp=advice.recommended_ultra_studio,
        ultra_studio=advice.recommended_ultra_studio,
        analog_sheen=advice.recommended_analog_sheen,
        reference_profile=advice.recommended_reference_profile,
        reference_match_strength=0.55,
    )
