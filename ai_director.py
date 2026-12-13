"""Cross-Studio Self-Improving Agentic Production Director (4-Agent Council + Contextual Bandits + Creator DNA)."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List

from advisor import LEARNING_FILE, LEARNING_LOCK as _STORE_LOCK
from analyzer import analyze_audio
from beat_detector import analyze_beats
from brand_kit import load_brand_kit
from spectral_ai import analyze_spectral_profile
from transcriber import list_whisper_models
from vad_engine import analyze_speech_vad

DNA_TRAIT_KEYS = (
    "energy_pacing",       # -1 Calm <-> +1 Punchy/Viral
    "visual_boldness",     # -1 Minimal <-> +1 High-Contrast/Neon
    "audio_naturalness",   # -1 Max Neural Rescue <-> +1 Organic Velvet
    "sfx_density",         # -1 Speech Only <-> +1 Rich Cinematic SFX
    "accuracy_vs_speed",   # -1 Ultra-Fast Draft <-> +1 Pro Max Accuracy
)

# 8 Built-In Cross-Studio Production Archetypes
DIRECTOR_ARCHETYPES: Dict[str, Dict[str, Any]] = {
    "viral_short": {
        "label": "🔥 Viral TikTok / Shorts / Reels (9:16)",
        "keywords": ["short", "shorts", "tiktok", "reel", "reels", "viral", "vertical", "hook", "ريلز", "شورتس", "تيك توك", "سريع"],
        "best_for": "30–60s vertical hooks, high-retention talking-head clips & rapid story cuts",
        "pro_tip": "Combines -13 LUFS punch, Tight Silero VAD jump-cuts, Hormozi Gold captions, Progress Bar & Whoosh cuts.",
        "voice": {"preset": "shorts_reels", "tone": "crisp_youtube", "creative_fx": "broadcast_exciter", "denoise_mode": "ai", "ai_mix": 74},
        "video": {
            "reframe_mode": "blurred_916", "auto_jumpcut": True, "vad_profile": "tight",
            "caption_style": "hormozi_gold", "words_per_chunk": 3, "color_grade": "clean_studio",
            "dynamic_zoom": "punch_in_pulse", "progress_bar": True, "playback_speed": 1.08,
        },
        "montage": {"aspect_mode": "blurred_916", "transition": "zoomin", "transition_sec": 0.35, "ken_burns": True, "color_grade": "clean_studio", "beat_sync": True, "beat_grid": "every_2_beats", "beat_sfx": True},
        "thumbnail": {"format_type": "shorts", "theme": "viral_yellow_shock", "fx_layers": ["subject_pop", "speed_stripes", "focus_ring"], "badge": "MUST WATCH"},
        "soundboard": {"intro_sfx": "sub_boom", "outro_sfx": "whoosh", "bed_sfx": "lofi_chord_loop", "music_volume_db": -17.0, "cues": ["sub_boom", "whoosh", "pop_ding"]},
        "teleprompter": {"template": "viral_short", "wpm": 165},
    },
    "youtube_pro": {
        "label": "📺 Pro YouTube Explainer / Review (16:9)",
        "keywords": ["youtube", "video", "review", "explainer", "vlog", "channel", "يوتيوب", "فيديو", "شرح"],
        "best_for": "Flagship 8–20 min YouTube videos, tech reviews & commentary",
        "pro_tip": "Pairs -14 LUFS Crisp YouTube voice with Teal & Orange cinema look, Lower-Thirds & High-CTR 1280×720 Thumbnail.",
        "voice": {"preset": "youtube", "tone": "crisp_youtube", "creative_fx": "velvet_studio", "denoise_mode": "ai", "ai_mix": 68},
        "video": {
            "reframe_mode": "keep_original", "auto_jumpcut": True, "vad_profile": "balanced",
            "caption_style": "neon_cyber", "words_per_chunk": 4, "color_grade": "teal_orange",
            "dynamic_zoom": "ken_burns_in", "progress_bar": True, "playback_speed": 1.0,
        },
        "montage": {"aspect_mode": "landscape_169", "transition": "smoothleft", "transition_sec": 0.45, "ken_burns": True, "color_grade": "teal_orange"},
        "thumbnail": {"format_type": "youtube", "theme": "aurora_dark", "fx_layers": ["subject_pop", "vignette_rim_glow"], "badge": "PRO GUIDE"},
        "soundboard": {"intro_sfx": "whoosh", "outro_sfx": "pop_ding", "bed_sfx": "lofi_chord_loop", "music_volume_db": -19.0, "cues": ["whoosh", "pop_ding", "camera_shutter"]},
        "teleprompter": {"template": "youtube_hook", "wpm": 145},
    },
    "podcast_interview": {
        "label": "🎙️ Broadcast Podcast & Interview (-16 LUFS)",
        "keywords": ["podcast", "interview", "episode", "spotify", "apple", "guest", "host", "بودكاست", "حوار", "حلقة"],
        "best_for": "Spotify/Apple Podcasts, 2-speaker interviews & video podcasts",
        "pro_tip": "Warm Radio + Tube Warmth voice, Kodak Film warmth, 1400×1400 Cover Art & Podcast Chord Sting intro.",
        "voice": {"preset": "podcast", "tone": "warm_radio", "creative_fx": "vintage_tube_warmth", "denoise_mode": "gtcrn_ensemble", "ai_mix": 65, "debreath": True},
        "video": {
            "reframe_mode": "blurred_916", "auto_jumpcut": False, "vad_profile": "natural",
            "caption_style": "minimal_luxury", "words_per_chunk": 5, "color_grade": "kodak_film",
            "dynamic_zoom": "none", "progress_bar": True, "playback_speed": 1.0, "waveform_overlay": True, "waveform_style": "bars",
        },
        "montage": {"aspect_mode": "landscape_169", "transition": "dissolve", "transition_sec": 0.60, "ken_burns": False, "color_grade": "kodak_film"},
        "thumbnail": {"format_type": "podcast", "theme": "golden_luxury", "fx_layers": ["vignette_rim_glow", "episode_pill"], "badge": "NEW EPISODE"},
        "soundboard": {"intro_sfx": "podcast_bumper", "outro_sfx": "soft_chime", "bed_sfx": "lofi_chord_loop", "music_volume_db": -22.0, "cues": ["podcast_bumper", "soft_chime"]},
        "teleprompter": {"template": "podcast_intro", "wpm": 135},
    },
    "calm_storytelling": {
        "label": "🌙 Relaxing Storytelling / Documentary Velvet",
        "keywords": ["calm", "relax", "relaxing", "story", "sleep", "meditation", "audiobook", "velvet", "arabic", "هادي", "مريح", "قصة", "حكاية", "رايق"],
        "best_for": "Relaxing narration, audiobooks, Arabic/English stories & late-night essays",
        "pro_tip": "Naturalness Guard keeps voice 100% organic & soothing + Royal Gold or Golden Hour warmth + Rain Ambience.",
        "voice": {"preset": "relaxing_story", "tone": "velvet_relaxing", "creative_fx": "velvet_studio", "denoise_mode": "ai", "ai_mix": 35, "debreath": True},
        "video": {
            "reframe_mode": "keep_original", "auto_jumpcut": False, "vad_profile": "natural",
            "caption_style": "minimal_luxury", "words_per_chunk": 5, "color_grade": "golden_hour",
            "dynamic_zoom": "ken_burns_in", "progress_bar": False, "playback_speed": 0.96,
        },
        "montage": {"aspect_mode": "landscape_169", "transition": "fade", "transition_sec": 0.75, "ken_burns": True, "color_grade": "golden_hour"},
        "thumbnail": {"format_type": "youtube", "theme": "arabic_gold_royal", "fx_layers": ["vignette_rim_glow", "film_grain"], "badge": "STORY TIME"},
        "soundboard": {"intro_sfx": "soft_chime", "outro_sfx": "soft_chime", "bed_sfx": "calm_rain_bed", "music_volume_db": -23.0, "cues": ["soft_chime", "calm_rain_bed"]},
        "teleprompter": {"template": "calm_story", "wpm": 112},
    },
    "documentary_cinema": {
        "label": "🕵️ Netflix Documentary & Deep Dive",
        "keywords": ["documentary", "doc", "mystery", "history", "crime", "netflix", "cinema", "deep dive", "وثائقي", "تاريخ", "غموض"],
        "best_for": "Investigative essays, historical stories, finance deep-dives & mini-docs",
        "pro_tip": "Pairs Moody Documentary grade, Netflix Dark thumbnail + film grain, Deep Cinematic Drone & Heartbeat cues.",
        "voice": {"preset": "youtube", "tone": "warm_radio", "creative_fx": "cinematic_trailer", "denoise_mode": "gtcrn_ensemble", "ai_mix": 68},
        "video": {
            "reframe_mode": "keep_original", "auto_jumpcut": True, "vad_profile": "natural",
            "caption_style": "minimal_luxury", "words_per_chunk": 5, "color_grade": "moody_doc",
            "dynamic_zoom": "ken_burns_in", "progress_bar": True, "playback_speed": 1.0,
        },
        "montage": {"aspect_mode": "landscape_169", "transition": "fadeblack", "transition_sec": 0.65, "ken_burns": True, "color_grade": "moody_doc"},
        "thumbnail": {"format_type": "youtube", "theme": "netflix_doc_dark", "fx_layers": ["subject_pop", "vignette_rim_glow", "film_grain"], "badge": "DOCUMENTARY"},
        "soundboard": {"intro_sfx": "suspense_heartbeat", "outro_sfx": "sub_boom", "bed_sfx": "cinematic_drone_bed", "music_volume_db": -21.0, "cues": ["suspense_heartbeat", "riser", "sub_boom"]},
        "teleprompter": {"template": "youtube_hook", "wpm": 128},
    },
    "hype_montage": {
        "label": "⚡ High-Energy Beat-Synced Montage Reel",
        "keywords": ["montage", "edit", "hype", "reel", "beat", "music", "action", "trailer", "sport", "fitness", "مونتاج", "حماس", "اعلان"],
        "best_for": "Multi-clip travel, fitness, product launch & event highlight montages",
        "pro_tip": "Uses Random Pro xfade variety, Bleach Bypass / Teal-Orange punch, Deep Trailer Bass & Glitch/Boom drops.",
        "voice": {"preset": "shorts_reels", "tone": "crisp_youtube", "creative_fx": "deep_trailer_bass", "denoise_mode": "ai", "ai_mix": 78},
        "video": {
            "reframe_mode": "crop_916", "auto_jumpcut": True, "vad_profile": "tight",
            "caption_style": "hormozi_gold", "words_per_chunk": 3, "color_grade": "bleach_bypass",
            "dynamic_zoom": "punch_in_pulse", "progress_bar": True, "playback_speed": 1.05,
        },
        "montage": {"aspect_mode": "crop_916", "transition": "random_pro", "transition_sec": 0.35, "ken_burns": True, "color_grade": "teal_orange", "beat_sync": True, "beat_grid": "every_2_beats", "beat_sfx": True},
        "thumbnail": {"format_type": "shorts", "theme": "crimson_impact", "fx_layers": ["subject_pop", "speed_stripes"], "badge": "EPIC REEL"},
        "soundboard": {"intro_sfx": "riser", "outro_sfx": "sub_boom", "bed_sfx": "cinematic_drone_bed", "music_volume_db": -16.0, "cues": ["riser", "sub_boom", "glitch_stutter_zap", "whoosh"]},
        "teleprompter": {"template": "viral_short", "wpm": 162},
    },
    "course_tutorial": {
        "label": "🎓 Online Course, Coding & Tech Tutorial",
        "keywords": ["course", "tutorial", "lesson", "udemy", "coding", "teach", "guide", "how to", "كورس", "تعليم", "درس"],
        "best_for": "Udemy/YouTube tutorials, walkthroughs & educational series",
        "pro_tip": "Non-fatiguing Natural voice (-15 LUFS), Clean Apple Minimalist / Emerald cover, Episode Pill & UI Click/Shutter cues.",
        "voice": {"preset": "course_tutorial", "tone": "natural", "creative_fx": "none", "denoise_mode": "gtcrn_ensemble", "ai_mix": 65},
        "video": {
            "reframe_mode": "keep_original", "auto_jumpcut": True, "vad_profile": "balanced",
            "caption_style": "neon_cyber", "words_per_chunk": 5, "color_grade": "clean_studio",
            "dynamic_zoom": "none", "progress_bar": True, "playback_speed": 1.0,
        },
        "montage": {"aspect_mode": "landscape_169", "transition": "wipeleft", "transition_sec": 0.40, "ken_burns": False, "color_grade": "clean_studio"},
        "thumbnail": {"format_type": "youtube", "theme": "apple_minimalist", "fx_layers": ["episode_pill", "focus_ring"], "badge": "FULL TUTORIAL"},
        "soundboard": {"intro_sfx": "ui_click", "outro_sfx": "level_up_cash", "bed_sfx": "lofi_chord_loop", "music_volume_db": -22.0, "cues": ["ui_click", "camera_shutter", "pop_ding"]},
        "teleprompter": {"template": "youtube_hook", "wpm": 138},
    },
    "gaming_cyber": {
        "label": "🎮 Gaming & AI Cyber Highlight",
        "keywords": ["gaming", "game", "stream", "twitch", "ai", "cyber", "tech", "جيمنج", "العاب", "ذكاء"],
        "best_for": "Gaming clips, Twitch highlights, AI agent demos & futuristic tech Shorts",
        "pro_tip": "Dual-Neural Hybrid strips keyboard/fan noise + Cyber Neon grade + Neon Synthwave Grid thumbnail + Glitch Zap.",
        "voice": {"preset": "streaming_gaming", "tone": "crisp_youtube", "creative_fx": "vocal_doubler", "denoise_mode": "gtcrn_ensemble", "ai_mix": 84},
        "video": {
            "reframe_mode": "blurred_916", "auto_jumpcut": True, "vad_profile": "tight",
            "caption_style": "neon_cyber", "words_per_chunk": 3, "color_grade": "cyber_neon",
            "dynamic_zoom": "punch_in_pulse", "progress_bar": True, "playback_speed": 1.05,
        },
        "montage": {"aspect_mode": "blurred_916", "transition": "pixelize", "transition_sec": 0.35, "ken_burns": False, "color_grade": "cyber_neon"},
        "thumbnail": {"format_type": "youtube", "theme": "neon_synthwave", "fx_layers": ["subject_pop", "speed_stripes", "focus_ring"], "badge": "NEXT-GEN"},
        "soundboard": {"intro_sfx": "glitch_stutter_zap", "outro_sfx": "level_up_cash", "bed_sfx": "lofi_chord_loop", "music_volume_db": -18.0, "cues": ["glitch_stutter_zap", "level_up_cash", "sub_boom"]},
        "teleprompter": {"template": "viral_short", "wpm": 158},
    },
}

# Studio-Aware Coach Recipes for "Guide Me Everywhere" Drawer across all 5 Studios!
STUDIO_COACH_RECIPES: Dict[str, Dict[str, Any]] = {
    "voice": {
        "studio_label": "🎙️ Voice & AI Mastering Studio",
        "headline": "Turn Any Room Into a Broadcast Vocal Booth",
        "steps": [
            {"label": "Pick Creator Target (9 Platform Specs)", "selector": ".presets", "tip": "Sets exact EBU R128 LUFS, True Peak & tone curve automatically."},
            {"label": "Drop Audio/Video or Record Live Mic", "selector": "#dropzone", "tip": "Aim live mic peaks between -12 dB and -6 dB for maximum clarity."},
            {"label": "Review Spectral AI & Health Diagnosis", "selector": "#copilotCard", "tip": "Click 'Apply & Master Now' or use Dual-Neural Hybrid for noisy/echo rooms."},
            {"label": "Master, A/B Listen & Teach AURA (👍/👎)", "selector": "#agentMasterBtn", "tip": "Every 👍/👎 rating trains your cross-studio Creator DNA automatically!"},
        ],
    },
    "teleprompter": {
        "studio_label": "📜 Script & Teleprompter Studio",
        "headline": "Write Hooks & Record Smooth One-Take Reads",
        "steps": [
            {"label": "Load a Creator Hook Template or Saved Script", "selector": "#scriptTemplateSelect", "tip": "Templates structure your Hook → Value → CTA for maximum watch-time."},
            {"label": "Save to Your Persistent Script Vault", "selector": "#saveScriptBtn", "tip": "Your script title auto-syncs to Audiogram & Thumbnail headlines!"},
            {"label": "Dial WPM Pacing & Font Size", "selector": "#prompterSpeedSlider", "tip": "110 WPM = Calm Story · 140 WPM = YouTube/Podcast · 165 WPM = Viral Shorts."},
            {"label": "Click Record & Auto-Master Directly", "selector": "#prompterRecBtn", "tip": "Stopping the take sends your voice straight to Voice Studio with AI diagnosis!"},
        ],
    },
    "video": {
        "studio_label": "🎬 Video, Montage & Cinema FX Studio",
        "headline": "CapCut + Descript + OpusClip Power — 100% Local",
        "steps": [
            {"label": "Choose Single Cinema Video OR Multi-Clip Montage", "selector": "#videoModeSwitch", "tip": "Switch cleanly between 1-clip Reframe+Karaoke and 2–8 clip xfade Montages."},
            {"label": "Turn On Silero VAD Jump-Cut + Cinema Color Grade", "selector": "#vsColorGrade", "tip": "Jump-Cut runs BEFORE karaoke so captions never drift out of sync!"},
            {"label": "Add Retention Progress Bar & Animated Lower-Third", "selector": "#vsLowerThirdTitle", "tip": "Uses your Brand Kit colors automatically with smooth cubic slide-in."},
            {"label": "Pick Karaoke Style & Flagship Whisper Model", "selector": "#vsWhisperModel", "tip": "Large-v3-Turbo is cached locally for razor-sharp Arabic + English captions!"},
        ],
    },
    "thumbnails": {
        "studio_label": "🖼️ High-CTR Thumbnails & Brand Kit Studio",
        "headline": "Design Scroll-Stopping Covers & Share Brand Colors",
        "steps": [
            {"label": "Set Persistent Brand Kit Once", "selector": "#saveBrandKitBtn", "tip": "Shared across Thumbnails (brand_custom), Karaoke Words & Lower-Thirds!"},
            {"label": "Choose From 12 High-CTR Themes", "selector": "#thTheme", "tip": "Try Split-Tone Duel, Netflix Doc Dark, Viral Yellow Shock, or Arabic Royal Gold."},
            {"label": "Stack Composable Visual FX Layers", "selector": "#thumbFxGrid", "tip": "Add Subject Pop, Focus Ring Arrow, Episode Pill (top-right safe zone!) & 35mm Grain."},
            {"label": "Keep Headline to 2–4 Punchy Words", "selector": "#thHeadline", "tip": "Watch the live CTR word-count badge so text passes the 120px mobile squint test."},
        ],
    },
    "soundboard": {
        "studio_label": "🎛️ Royalty-Free Soundboard & SFX Studio",
        "headline": "16 Broadcast 48 kHz WAV SFX — Direct 1-Click Stitcher",
        "steps": [
            {"label": "Filter 16 SFX by Production Category", "selector": "#sfxCategoryBar", "tip": "Transitions, Callouts, Dramatic, Intro/Outro, Lo-Fi/Drone Beds & Tutorial."},
            {"label": "Audition Instantly in 48 kHz Studio Quality", "selector": "#sfxGrid", "tip": "100% procedurally synthesized locally — zero copyright strikes ever!"},
            {"label": "Click + Intro, + Outro, or + Bed", "selector": "#sfxActiveStrip", "tip": "Links straight into Voice Episode Stitcher with zero manual re-uploading."},
            {"label": "Download WAVs for Audacity or Montage", "selector": "#sfxGrid", "tip": "Use Whoosh & Glitch Zap on montage xfade cuts for pro-editor polish."},
        ],
    },
}


@dataclass(frozen=True)
class AgentProposal:
    """Single specialist agent's output inside the Production Council."""

    agent: str
    studio: str
    settings: Dict[str, Any]
    rationale: List[str]
    learned_overrides: List[str]


def _default_store() -> Dict[str, Any]:
    return {
        "schema_version": 2,
        "events": [],
        "preferences": {},
        "dna_traits": {k: 0.0 for k in DNA_TRAIT_KEYS},
        "bandits": {},
        "continuous_ema": {},
        "cross_studio_events": [],
    }


def _load_v2_store(path: Path = LEARNING_FILE) -> Dict[str, Any]:
    base = _default_store()
    if not path.is_file():
        return base
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return base
        base.update(raw)
        base.setdefault("events", [])
        base.setdefault("preferences", {})
        dna = dict(base.get("dna_traits") or {})
        for k in DNA_TRAIT_KEYS:
            dna[k] = float(dna.get(k, 0.0))
        base["dna_traits"] = dna
        base.setdefault("bandits", {})
        base.setdefault("continuous_ema", {})
        base.setdefault("cross_studio_events", [])
        base["schema_version"] = 2
        return base
    except (OSError, json.JSONDecodeError, ValueError):
        return base


def _save_v2_store(store: Dict[str, Any], path: Path = LEARNING_FILE) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(store, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _clamp(val: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(val)))


def _detect_archetype(brief: str, explicit_archetype: str | None = None) -> tuple[str, List[str]]:
    if explicit_archetype and explicit_archetype.strip().lower() in DIRECTOR_ARCHETYPES:
        key = explicit_archetype.strip().lower()
        return key, [f"Selected goal archetype: {DIRECTOR_ARCHETYPES[key]['label']}."]

    text = (brief or "").strip().lower()
    if not text:
        return "youtube_pro", ["Defaulted to Pro YouTube Explainer blueprint (add a brief to customize!)."]

    best_key = "youtube_pro"
    best_score = 0
    for key, cfg in DIRECTOR_ARCHETYPES.items():
        score = 0
        for kw in cfg["keywords"]:
            pat = rf"(?<![\w\u0600-\u06FF]){re.escape(kw.lower())}(?![\w\u0600-\u06FF])"
            if re.search(pat, text):
                score += 2
        if score > best_score:
            best_score = score
            best_key = key

    reason = (
        f"Matched creator brief to '{DIRECTOR_ARCHETYPES[best_key]['label']}'."
        if best_score > 0
        else "Interpreted brief as Pro YouTube Creator workflow."
    )
    return best_key, [reason]


def _pick_bandit_choice(
    store: Dict[str, Any],
    archetype: str,
    studio: str,
    param: str,
    default_choice: str,
    candidates: List[str],
    dna_bonus_fn: Dict[str, float] | None = None,
) -> tuple[str, str | None]:
    """Select best option via recency-decayed Beta-Bernoulli posterior + Creator DNA bonus."""
    bkey = f"{archetype}:{studio}:{param}"
    bucket: Dict[str, Dict[str, float]] = store.get("bandits", {}).get(bkey, {})
    n_total = sum(int(v.get("n", 0)) for v in bucket.values())
    w_learn = 0.72 * min(1.0, n_total / 3.0) if n_total > 0 else 0.0

    best_c = default_choice
    best_score = -999.0
    override_note: str | None = None

    for cand in candidates:
        base_fit = 0.62 if cand == default_choice else 0.45
        stat = bucket.get(cand)
        if stat:
            alpha = float(stat.get("alpha", 1.2))
            beta = float(stat.get("beta", 1.2))
            post = alpha / max(0.1, alpha + beta)
            learn_delta = w_learn * (post - 0.5)
            # Active dislike avoidance penalty
            if post < 0.38 and int(stat.get("n", 0)) >= 2:
                learn_delta -= 0.42
        else:
            learn_delta = 0.0
        dna_delta = float((dna_bonus_fn or {}).get(cand, 0.0))
        total = base_fit + learn_delta + dna_delta
        if total > best_score:
            best_score = total
            best_c = cand

    if best_c != default_choice:
        if n_total > 0 and bucket.get(default_choice, {}).get("beta", 1.2) > bucket.get(default_choice, {}).get("alpha", 1.2):
            override_note = f"Switched {param} '{default_choice}' -> '{best_c}' (avoiding prior 👎 feedback)."
        elif n_total > 0:
            override_note = f"Self-learned {param}='{best_c}' from your past 👍 studio ratings."
        else:
            override_note = f"Adapted {param}='{best_c}' via your shared Cross-Studio Creator DNA."
    return best_c, override_note


def _distill_headline(brief: str, fallback: str) -> str:
    clean = re.sub(r"[^\w\s\u0600-\u06FF!?-]", " ", (brief or "").strip())
    words = [w for w in clean.split() if len(w) > 1]
    if not words:
        return fallback
    return " ".join(words[:4]).upper()


def record_cross_studio_feedback(
    *,
    studio: str,
    archetype: str = "youtube_pro",
    preset: str = "youtube",
    settings: Dict[str, Any] | None = None,
    rating: int = 1,
    adjust_reason: str = "",
    note: str = "",
    path: Path = LEARNING_FILE,
) -> Dict[str, Any]:
    """Record 👍/👎 feedback from ANY of the 5 studios -> updates Bandits + Shared Creator DNA + legacy prefs."""
    s_key = (studio or "voice").strip().lower()
    arch_key = archetype if archetype in DIRECTOR_ARCHETYPES else "youtube_pro"
    cfg = dict(settings or {})
    r_val = 1 if rating > 0 else -1
    reason = (adjust_reason or "").strip().lower()

    with _STORE_LOCK:
        store = _load_v2_store(path)
        dna: Dict[str, float] = store["dna_traits"]
        bandits: Dict[str, Dict[str, Dict[str, float]]] = store["bandits"]
        ema: Dict[str, float] = store["continuous_ema"]

        # Gentle decay toward neutral so evolving creator tastes stay fresh
        for k in DNA_TRAIT_KEYS:
            dna[k] = round(dna[k] * 0.985, 4)

        # 1. Update discrete contextual bandits for reported parameters (all 14 cross-studio + v16 Ultra params!)
        tracked_params = (
            "tone", "creative_fx", "denoise_mode", "whisper_model",
            "caption_style", "color_grade", "dynamic_zoom", "transition",
            "theme", "intro_sfx", "bed_sfx", "reference_profile", "analog_sheen", "quality_tier",
        )
        for param in tracked_params:
            val = cfg.get(param)
            if not isinstance(val, str) or not val.strip():
                continue
            val = val.strip()
            bkey = f"{arch_key}:{s_key}:{param}"
            bucket = bandits.setdefault(bkey, {})
            # Recency decay sibling arms
            for arm in bucket.values():
                arm["alpha"] = round(1.2 + 0.92 * (float(arm.get("alpha", 1.2)) - 1.2), 3)
                arm["beta"] = round(1.2 + 0.92 * (float(arm.get("beta", 1.2)) - 1.2), 3)
            stat = bucket.setdefault(val, {"alpha": 1.2, "beta": 1.2, "n": 0})
            if r_val > 0:
                stat["alpha"] = round(float(stat["alpha"]) + 1.0, 3)
            else:
                stat["beta"] = round(float(stat["beta"]) + 1.0, 3)
            stat["n"] = int(stat.get("n", 0)) + 1

        # 2. Update Shared Cross-Studio Creator DNA from choices & reason pills
        tone = str(cfg.get("tone", "")).lower()
        cap = str(cfg.get("caption_style", "")).lower()
        theme = str(cfg.get("theme", "")).lower()
        grade = str(cfg.get("color_grade", "")).lower()
        sign = 1.0 if r_val > 0 else -1.0

        # Implicit tone/style DNA nudge (skip inverting when user gave an explicit adjust_reason!)
        if not reason or r_val > 0:
            if tone == "velvet_relaxing" or cap == "minimal_luxury" or theme in ("apple_minimalist", "golden_luxury", "arabic_gold_royal"):
                dna["energy_pacing"] = _clamp(dna["energy_pacing"] - 0.16 * sign)
                dna["audio_naturalness"] = _clamp(dna["audio_naturalness"] + 0.16 * sign)
                dna["visual_boldness"] = _clamp(dna["visual_boldness"] - 0.14 * sign)
            if tone in ("crisp_youtube", "crisp_yt") or cap in ("hormozi_gold", "neon_cyber") or theme in ("viral_yellow_shock", "crimson_impact", "neon_synthwave") or grade in ("cyber_neon", "bleach_bypass"):
                dna["energy_pacing"] = _clamp(dna["energy_pacing"] + 0.14 * sign)
                dna["visual_boldness"] = _clamp(dna["visual_boldness"] + 0.16 * sign)

        # Structured Adjust Reason nudges (zero typing needed!)
        if reason == "too_robotic":
            dna["audio_naturalness"] = _clamp(dna["audio_naturalness"] + 0.24)
            ema[f"{arch_key}:ai_mix"] = round(max(25.0, float(ema.get(f"{arch_key}:ai_mix", 60.0)) - 12.0), 1)
        elif reason == "too_noisy":
            dna["audio_naturalness"] = _clamp(dna["audio_naturalness"] - 0.22)
            ema[f"{arch_key}:ai_mix"] = round(min(95.0, float(ema.get(f"{arch_key}:ai_mix", 65.0)) + 12.0), 1)
        elif reason == "too_fast":
            dna["energy_pacing"] = _clamp(dna["energy_pacing"] - 0.24)
        elif reason == "too_slow":
            dna["energy_pacing"] = _clamp(dna["energy_pacing"] + 0.24)
        elif reason == "too_flashy":
            dna["visual_boldness"] = _clamp(dna["visual_boldness"] - 0.28)
            dna["sfx_density"] = _clamp(dna["sfx_density"] - 0.20)
        elif reason == "too_plain":
            dna["visual_boldness"] = _clamp(dna["visual_boldness"] + 0.28)
            dna["sfx_density"] = _clamp(dna["sfx_density"] + 0.20)
        elif reason == "wrong_transcript":
            dna["accuracy_vs_speed"] = _clamp(dna["accuracy_vs_speed"] + 0.30)
        elif reason == "too_slow_render":
            dna["accuracy_vs_speed"] = _clamp(dna["accuracy_vs_speed"] - 0.25)
        elif reason == "too_busy":
            dna["sfx_density"] = _clamp(dna["sfx_density"] - 0.28)
        elif reason == "too_quiet":
            dna["sfx_density"] = _clamp(dna["sfx_density"] + 0.28)

        if "ai_mix" in cfg and r_val > 0:
            raw_mix = float(cfg["ai_mix"])
            mix_pct = raw_mix * 100.0 if raw_mix <= 1.0 else raw_mix
            prev_m = float(ema.get(f"{arch_key}:ai_mix", mix_pct))
            ema[f"{arch_key}:ai_mix"] = round(0.7 * prev_m + 0.3 * mix_pct, 1)

        # 3. Record cross-studio event + keep legacy voice events synced
        cs_events: List[Dict[str, Any]] = store["cross_studio_events"]
        cs_events.append(
            {
                "ts": int(time.time()),
                "studio": s_key,
                "archetype": arch_key,
                "preset": preset,
                "rating": r_val,
                "adjust_reason": reason,
                "note": note.strip()[:160],
                "settings": cfg,
            }
        )
        store["cross_studio_events"] = cs_events[-300:]

        for k in DNA_TRAIT_KEYS:
            dna[k] = round(dna[k], 3)

        _save_v2_store(store, path)

        # Deduplicate legacy voice events so Voice Studio feedback never double-counts (+1 per click, not +2!)
        cs_list = store.get("cross_studio_events", [])
        legacy_only = [
            e for e in store.get("events", [])
            if not any(abs(int(e.get("ts", 0)) - int(c.get("ts", 0))) <= 2 and c.get("studio") == "voice" for c in cs_list)
        ]
        all_unique = cs_list + legacy_only
        total_cs = len(all_unique)
        likes_cs = sum(1 for e in all_unique if e.get("rating", 0) > 0)
        dislikes_cs = total_cs - likes_cs
        msg = (
            f"AURA AI Director learned from your {s_key.upper()} feedback"
            + (f" ({reason.replace('_', ' ')})" if reason else "")
            + " — shared Creator DNA updated across all 5 studios!"
        )
        return {
            "total_feedback": total_cs,
            "likes": likes_cs,
            "dislikes": dislikes_cs,
            "dna_traits": dict(dna),
            "learned_preferences": store.get("preferences", {}),
            "learned_message": msg,
        }


def reset_learning_store(path: Path = LEARNING_FILE) -> Dict[str, Any]:
    """Reset self-learning weights and Creator DNA cleanly."""
    with _STORE_LOCK:
        fresh = _default_store()
        _save_v2_store(fresh, path)
        return {"status": "reset", "dna_traits": fresh["dna_traits"]}


def get_creator_dna(path: Path = LEARNING_FILE) -> Dict[str, Any]:
    """Return current Cross-Studio Creator DNA traits and deduplicated feedback totals."""
    with _STORE_LOCK:
        store = _load_v2_store(path)
    cs_list = store.get("cross_studio_events", [])
    legacy_only = [
        e for e in store.get("events", [])
        if not any(abs(int(e.get("ts", 0)) - int(c.get("ts", 0))) <= 2 and c.get("studio") == "voice" for c in cs_list)
    ]
    all_ev = cs_list + legacy_only
    return {
        "dna_traits": dict(store["dna_traits"]),
        "total_feedback": len(all_ev),
        "likes": sum(1 for e in all_ev if e.get("rating", 0) > 0),
        "dislikes": sum(1 for e in all_ev if e.get("rating", 0) < 0),
        "bandit_arms": len(store.get("bandits", {})),
    }


def plan_production(
    brief: str = "",
    *,
    archetype: str | None = None,
    language: str = "auto",
    media_path: str | Path | None = None,
    script_body: str = "",
    quality_tier: str | None = None,
    store_path: Path = LEARNING_FILE,
) -> Dict[str, Any]:
    """Run the v17 Multimodal 4-Agent Cross-Studio Production Council + Executive Coherence Arbiter."""
    from montage_engine import probe_clip_info
    from presets import ULTRA_STUDIO_PROFILES, select_noise_tier
    from script_coach import analyze_script

    with _STORE_LOCK:
        store = _load_v2_store(store_path)

    dna: Dict[str, float] = store["dna_traits"]
    arch_key, nlu_notes = _detect_archetype(brief, archetype)
    base = DIRECTOR_ARCHETYPES[arch_key]
    brief_low = (brief or "").lower()
    kit = load_brand_kit()
    whisper_info = {str(m["id"]): m for m in list_whisper_models()}
    has_custom_brand = bool(kit.channel_name and kit.channel_name.strip().upper() not in ("AURA CONTENT STUDIO", "AURA CREATOR STUDIO"))

    # Stage 0A: Optional real acoustic + spectral + Silero VAD + Beat + Video Aspect perception
    media_stats: Dict[str, Any] = {}
    if media_path and Path(media_path).is_file():
        mp = Path(media_path)
        am = analyze_audio(mp)
        sp = analyze_spectral_profile(mp)
        vad = analyze_speech_vad(mp, profile=str(base["video"]["vad_profile"]))
        bt = analyze_beats(mp)
        vprobe = probe_clip_info(mp) if mp.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm") else None
        media_stats = {
            "duration_sec": am.duration_sec,
            "noise_floor_db": am.noise_floor_db,
            "integrated_lufs": am.integrated_lufs,
            "f0_hz": sp.f0_hz,
            "timbre_score": sp.timbre_score,
            "detected_hum_hz": sp.detected_hum_hz,
            "harshness_excess_db": sp.harshness_excess_db,
            "sibilance_excess_db": sp.sibilance_excess_db,
            "mud_excess_db": sp.mud_excess_db,
            "speech_ratio": vad.speech_ratio,
            "long_pause_count": vad.long_pause_count,
            "vad_engine": vad.engine,
            "bpm": bt.bpm,
            "peak_energy_sec": bt.peak_energy_sec,
            "has_video": bool(vprobe is not None and vprobe.width > 0),
            "width": int(vprobe.width) if vprobe else 0,
            "height": int(vprobe.height) if vprobe else 0,
        }

    # Stage 0B: Optional real Script & Pacing Coach perception
    script_analysis: Dict[str, Any] | None = None
    if (script_body or "").strip():
        sc_rep = analyze_script(script_body, archetype=arch_key, language=language)
        script_analysis = asdict(sc_rep)

    # --- AGENT 1: AUDIO ENGINEER AGENT (v17 ULTRA RECORDING STUDIO AWARE) ---
    v_cfg = dict(base["voice"])
    audio_why: List[str] = []
    audio_learned: List[str] = []

    want_arabic = (
        language == "ar"
        or bool(script_analysis and script_analysis.get("detected_language") == "ar")
        or any(k in brief_low for k in ("arabic", "عربي", "مصري", "خليجي"))
        or bool(re.search(r"[\u0600-\u06FF]", brief or ""))
    )
    want_noisy = bool(re.search(r"(?<![\w\u0600-\u06FF])(noisy|echo|reverb|ac|fan|traffic|دوشة|صدى)(?![\w\u0600-\u06FF])", brief_low))

    # Determine Studio Quality Tier from explicit arg or accuracy_vs_speed DNA
    if quality_tier in ("ultra", "pro", "fast"):
        q_tier = quality_tier
    elif dna["accuracy_vs_speed"] <= -0.55:
        q_tier = "fast"
    else:
        q_tier = "ultra"
    use_ultra = q_tier == "ultra"

    uprof = ULTRA_STUDIO_PROFILES.get(str(v_cfg["preset"]), ULTRA_STUDIO_PROFILES["youtube"])
    v_cfg["quality_tier"] = q_tier
    v_cfg["ultra_studio"] = use_ultra
    v_cfg["deplosive"] = use_ultra
    v_cfg["debreath"] = True if use_ultra else bool(v_cfg.get("debreath", False))
    v_cfg["dynamic_deess"] = use_ultra
    v_cfg["dynamic_resonance_tamer"] = True
    v_cfg["serial_studio_comp"] = use_ultra
    v_cfg["reference_profile"] = str(uprof["ref"]) if use_ultra else ""
    v_cfg["reference_match_strength"] = round(max(0.32, min(0.72, float(uprof["strength"]) - 0.14 * dna["audio_naturalness"])), 2)
    v_cfg["analog_sheen"] = (
        "off" if q_tier == "fast"
        else ("warm" if (dna["audio_naturalness"] >= 0.40 or str(uprof["sheen"]) == "warm") else "subtle")
    )

    # Unified 4-tier acoustic ground-truth noise routing (matches advisor & agent_master: <=-60 dB -> off!)
    if media_stats:
        nf = float(media_stats["noise_floor_db"])
        dm_tier, mix_tier = select_noise_tier(nf, nat_dna=dna["audio_naturalness"], preset_name=str(v_cfg["preset"]))
        v_cfg["denoise_mode"] = dm_tier
        v_cfg["ai_mix"] = int(round(mix_tier * 100))
        if dm_tier == "off":
            audio_why.append(f"Treated studio floor ({nf:.1f} dB) -> Treated Studio Air Guard (0% neural denoise).")
        else:
            audio_why.append(f"Measured room floor ({nf:.1f} dB) -> {dm_tier} ({v_cfg['ai_mix']}% mix).")
    elif want_noisy:
        v_cfg["denoise_mode"] = "gtcrn_ensemble"
        v_cfg["ai_mix"] = int(round(max(65, min(92, 84 - 12 * dna["audio_naturalness"]))))
        audio_why.append("Detected noisy/echo brief cue -> Dual-Neural Hybrid 48 kHz (GTCRN + RNNoise).")
    else:
        dm_dna = {
            "ai": 0.10 * dna["audio_naturalness"],
            "gtcrn_ensemble": -0.14 * dna["audio_naturalness"],
            "gtcrn_ultra": -0.22 * dna["audio_naturalness"],
        }
        v_cfg["denoise_mode"], ov_dm = _pick_bandit_choice(
            store, arch_key, "voice", "denoise_mode", str(v_cfg["denoise_mode"]),
            ["ai", "gtcrn_ensemble", "gtcrn_ultra"], dm_dna,
        )
        if ov_dm:
            audio_learned.append(ov_dm)
        v_cfg["ai_mix"] = int(round(max(25, min(95, int(v_cfg["ai_mix"]) - 12.0 * dna["audio_naturalness"]))))

    # Avoid creative_fx fighting v16 Ultra Studio 10-band Reference Match & 4x Console Sheen!
    default_fx = "none" if (use_ultra and str(v_cfg.get("creative_fx", "none")) in ("velvet_studio", "broadcast_exciter", "vintage_tube_warmth")) else str(v_cfg.get("creative_fx", "none"))
    v_cfg["creative_fx"], ov_fx = _pick_bandit_choice(
        store, arch_key, "voice", "creative_fx", default_fx,
        ["none", "velvet_studio", "broadcast_exciter", "vintage_tube_warmth", "radio_host", "meditation_calm", "cinematic_trailer"],
        {"none": 0.12 if use_ultra else 0.0, "meditation_calm": 0.18 * dna["audio_naturalness"] - 0.15 * dna["energy_pacing"]},
    )
    if ov_fx:
        audio_learned.append(ov_fx)

    tone_dna = {
        "velvet_relaxing": 0.26 * dna["audio_naturalness"] - 0.16 * dna["energy_pacing"],
        "natural": 0.14 * dna["audio_naturalness"],
        "warm_radio": 0.08 * dna["audio_naturalness"],
        "crisp_youtube": 0.22 * dna["energy_pacing"] - 0.12 * dna["audio_naturalness"],
    }
    v_cfg["tone"], ov = _pick_bandit_choice(
        store, arch_key, "voice", "tone", str(v_cfg["tone"]),
        ["velvet_relaxing", "natural", "warm_radio", "crisp_youtube"], tone_dna,
    )
    if ov:
        audio_learned.append(ov)

    turbo_cached = bool(whisper_info.get("large-v3-turbo", {}).get("cached"))
    default_wm = "large-v3-turbo" if ((want_arabic or dna["accuracy_vs_speed"] > 0.25) and turbo_cached) else ("tiny" if dna["accuracy_vs_speed"] <= 0.1 else ("large-v3-turbo" if turbo_cached else "small"))
    v_cfg["whisper_model"], ov_wm = _pick_bandit_choice(
        store, arch_key, "voice", "whisper_model", default_wm,
        ["tiny", "base", "small", "distil-large-v3", "large-v3-turbo"],
        {"large-v3-turbo": 0.24 * dna["accuracy_vs_speed"], "tiny": -0.22 * dna["accuracy_vs_speed"]},
    )
    if ov_wm:
        audio_learned.append(ov_wm)
    v_cfg["language"] = "ar" if want_arabic else (language or "auto")

    if f"{arch_key}:ai_mix" in store.get("continuous_ema", {}) and v_cfg["denoise_mode"] != "off":
        learned_mix = int(round(float(store["continuous_ema"][f"{arch_key}:ai_mix"])))
        v_cfg["ai_mix"] = int(round(0.5 * v_cfg["ai_mix"] + 0.5 * learned_mix))
        audio_learned.append(f"Blended AI Denoise Mix toward your preferred {learned_mix}%.")

    if not audio_why:
        audio_why.append(
            f"Configured {v_cfg['preset']} ({q_tier.upper()} Studio, ref={v_cfg['reference_profile'] or 'tone'}, sheen={v_cfg['analog_sheen']}, de-plosive+1176->LA-2A)."
        )

    # --- AGENT 2: VIDEO, MONTAGE & AUTO-SHORTS EDITOR AGENT ---
    vid_cfg = dict(base["video"])
    mon_cfg = dict(base["montage"])
    # Explicit booleans on EVERY archetype (prevents sticky UI toggles across archetype switches!)
    vid_cfg.setdefault("waveform_overlay", False)
    vid_cfg.setdefault("waveform_style", "bars")
    mon_cfg.setdefault("beat_sync", arch_key in ("viral_short", "hype_montage", "gaming_cyber"))
    mon_cfg.setdefault("beat_grid", "every_2_beats")
    mon_cfg.setdefault("beat_sfx", arch_key in ("viral_short", "hype_montage", "gaming_cyber"))
    vid_cfg["audio_preset"] = str(v_cfg["preset"])
    vid_cfg["denoise_mode"] = str(v_cfg["denoise_mode"]) if str(v_cfg["denoise_mode"]) in ("ai", "gtcrn_ensemble", "gtcrn_ultra") else "ai"
    vid_why: List[str] = []
    vid_learned: List[str] = []

    # Respect native aspect ratio of uploaded video
    if media_stats.get("has_video") and media_stats["height"] > media_stats["width"] and vid_cfg["reframe_mode"] == "blurred_916":
        vid_cfg["reframe_mode"] = "crop_916"
        vid_why.append(f"Detected native vertical clip ({media_stats['width']}x{media_stats['height']}) -> crisp full-screen 9:16 framing.")

    cap_dna = {
        "minimal_luxury": -0.26 * dna["visual_boldness"] - 0.20 * dna["energy_pacing"],
        "hormozi_gold": 0.24 * dna["visual_boldness"] + 0.20 * dna["energy_pacing"],
        "neon_cyber": 0.22 * dna["visual_boldness"] + 0.10 * dna["energy_pacing"],
        "brand_custom": 0.14 if has_custom_brand else 0.0,
    }
    vid_cfg["caption_style"], ov = _pick_bandit_choice(
        store, arch_key, "video", "caption_style", str(vid_cfg["caption_style"]),
        ["hormozi_gold", "neon_cyber", "minimal_luxury", "brand_custom"], cap_dna,
    )
    if ov:
        vid_learned.append(ov)

    grade_dna = {
        "golden_hour": -0.20 * dna["visual_boldness"] - 0.16 * dna["energy_pacing"],
        "dreamy_pastel": -0.22 * dna["visual_boldness"],
        "clean_studio": -0.05 * dna["visual_boldness"],
        "teal_orange": 0.12 * dna["visual_boldness"],
        "cyber_neon": 0.26 * dna["visual_boldness"] + 0.16 * dna["energy_pacing"],
        "bleach_bypass": 0.22 * dna["energy_pacing"],
        "kodak_film": -0.10 * dna["energy_pacing"],
        "moody_doc": -0.08 * dna["energy_pacing"],
    }
    vid_cfg["color_grade"], ov = _pick_bandit_choice(
        store, arch_key, "video", "color_grade", str(vid_cfg["color_grade"]),
        list(grade_dna.keys()), grade_dna,
    )
    mon_cfg["color_grade"] = vid_cfg["color_grade"]
    if ov:
        vid_learned.append(ov)

    zoom_dna = {
        "none": -0.18 * dna["energy_pacing"] - 0.12 * dna["visual_boldness"],
        "ken_burns_in": -0.05 * dna["energy_pacing"],
        "ken_burns_out": -0.08 * dna["energy_pacing"],
        "punch_in_pulse": 0.24 * dna["energy_pacing"] + 0.16 * dna["visual_boldness"],
    }
    vid_cfg["dynamic_zoom"], ov_z = _pick_bandit_choice(
        store, arch_key, "video", "dynamic_zoom", str(vid_cfg["dynamic_zoom"]),
        ["none", "ken_burns_in", "ken_burns_out", "punch_in_pulse"], zoom_dna,
    )
    if ov_z:
        vid_learned.append(ov_z)

    trans_dna = {
        "fade": -0.22 * dna["energy_pacing"],
        "dissolve": -0.16 * dna["energy_pacing"],
        "smoothleft": 0.14 * dna["energy_pacing"],
        "zoomin": 0.22 * dna["energy_pacing"] + 0.14 * dna["visual_boldness"],
        "hblur": 0.18 * dna["energy_pacing"],
        "pixelize": 0.20 * dna["visual_boldness"],
        "random_pro": 0.16 * dna["energy_pacing"],
    }
    mon_cfg["transition"], ov_t = _pick_bandit_choice(
        store, arch_key, "video", "transition", str(mon_cfg["transition"]),
        list(trans_dna.keys()), trans_dna,
    )
    if ov_t:
        vid_learned.append(ov_t)

    # Energy DNA modulates playback_speed & transition speed cleanly
    base_spd = float(vid_cfg.get("playback_speed", 1.0))
    vid_cfg["playback_speed"] = round(max(0.90, min(1.25, base_spd + 0.08 * dna["energy_pacing"])), 2)
    if dna["energy_pacing"] >= 0.35:
        vid_cfg["vad_profile"] = "tight"
    elif dna["energy_pacing"] <= -0.35:
        vid_cfg["vad_profile"] = "natural"

    if media_stats:
        if int(media_stats["long_pause_count"]) >= 2 or float(media_stats["speech_ratio"]) < 0.78:
            vid_cfg["auto_jumpcut"] = True
            vid_why.append(
                f"Silero VAD v6 detected {media_stats['long_pause_count']} long pauses (speech density {int(media_stats['speech_ratio']*100)}%) -> enabled Auto Jump-Cut."
            )
        bpm_val = float(media_stats.get("bpm") or 120.0)
        mon_cfg["beat_grid"] = "every_2_beats" if bpm_val >= 122.0 else "every_beat"
        vid_why.append(f"Beat Detector measured {bpm_val:.0f} BPM -> aligned montage beat_grid='{mon_cfg['beat_grid']}'.")
    else:
        vid_why.append(f"Selected {vid_cfg['color_grade']} grade, {vid_cfg['caption_style']} karaoke, {vid_cfg['dynamic_zoom']} zoom & {mon_cfg['transition']} transitions.")

    # --- AGENT 3: THUMBNAIL & CTR STRATEGIST AGENT ---
    th_cfg = dict(base["thumbnail"])
    th_why: List[str] = []
    th_learned: List[str] = []

    th_dna = {
        "apple_minimalist": -0.32 * dna["visual_boldness"] - 0.16 * dna["energy_pacing"],
        "golden_luxury": -0.24 * dna["visual_boldness"] + 0.12 * dna["audio_naturalness"],
        "arabic_gold_royal": -0.20 * dna["visual_boldness"] + (0.28 if want_arabic else 0.05),
        "editorial_clean": -0.18 * dna["visual_boldness"],
        "emerald_tech": 0.06 * dna["visual_boldness"],
        "aurora_dark": 0.08 * dna["visual_boldness"],
        "netflix_doc_dark": -0.06 * dna["energy_pacing"],
        "viral_yellow_shock": 0.30 * dna["visual_boldness"] + 0.22 * dna["energy_pacing"],
        "crimson_impact": 0.28 * dna["visual_boldness"] + 0.18 * dna["energy_pacing"],
        "neon_synthwave": 0.30 * dna["visual_boldness"] + 0.14 * dna["energy_pacing"],
        "split_tone_duel": 0.24 * dna["visual_boldness"],
        "brand_custom": 0.16 if has_custom_brand else 0.0,
    }
    th_cfg["theme"], ov = _pick_bandit_choice(
        store, arch_key, "thumbnails", "theme", str(th_cfg["theme"]),
        list(th_dna.keys()), th_dna,
    )
    if ov:
        th_learned.append(ov)

    # Visual Boldness DNA adapts composable FX layers!
    fx_l = list(th_cfg.get("fx_layers") or [])
    if dna["visual_boldness"] >= 0.40 and "speed_stripes" not in fx_l:
        fx_l.append("speed_stripes")
        th_learned.append("Added kinetic Speed Stripes FX via high Visual Boldness DNA.")
    elif dna["visual_boldness"] <= -0.40:
        fx_l = [x for x in fx_l if x not in ("speed_stripes", "focus_ring")]
        th_learned.append("Simplified cover FX layers for clean Minimalist DNA.")
    th_cfg["fx_layers"] = fx_l

    if script_analysis and script_analysis.get("suggested_thumbnail_headline") and not (brief or "").strip():
        th_cfg["headline"] = str(script_analysis["suggested_thumbnail_headline"])
    else:
        th_cfg["headline"] = _distill_headline(brief, "INSTANT STUDIO QUALITY")
    th_cfg["frame_time_sec"] = float(media_stats.get("peak_energy_sec", 1.0))
    if media_stats:
        th_why.append(f"Locked video thumbnail frame extraction to peak energy moment ({th_cfg['frame_time_sec']}s).")
    th_why.append(f"Paired {th_cfg['theme']} theme + {', '.join(th_cfg['fx_layers'])} FX + closed-loop WCAG 4.5:1 Contrast Guard.")

    # Coordinated Mode C Auto-Shorts Factory Blueprint
    shorts_cfg = {
        "max_clips": 3 if arch_key in ("viral_short", "hype_montage", "podcast_interview") else 2,
        "reframe_mode": "crop_916" if vid_cfg["reframe_mode"] == "crop_916" else "blurred_916",
        "color_grade": vid_cfg["color_grade"],
        "caption_style": vid_cfg["caption_style"],
        "thumb_theme": th_cfg["theme"] if th_cfg["theme"] in ("crimson_impact", "viral_yellow_shock", "aurora_dark", "arabic_gold_royal", "brand_custom") else "crimson_impact",
        "language": v_cfg["language"],
        "whisper_model": v_cfg["whisper_model"],
        "burn_karaoke": True,
        "auto_jumpcut": True,
        "progress_bar": True,
        "waveform_overlay": bool(vid_cfg["waveform_overlay"]),
    }

    # --- AGENT 4: PACING & SFX AGENT ---
    sfx_cfg = dict(base["soundboard"])
    tp_cfg = dict(base["teleprompter"])
    sfx_why: List[str] = []
    sfx_learned: List[str] = []

    sfx_cfg["intro_sfx"], ov_in = _pick_bandit_choice(
        store, arch_key, "soundboard", "intro_sfx", str(sfx_cfg["intro_sfx"]),
        ["soft_chime", "podcast_stinger", "cinema_whoosh", "sub_boom", "glitch_zap", "riser_tension"],
        {"soft_chime": -0.22 * dna["sfx_density"], "sub_boom": 0.22 * dna["sfx_density"]},
    )
    if ov_in:
        sfx_learned.append(ov_in)
    sfx_cfg["bed_sfx"], ov_bed = _pick_bandit_choice(
        store, arch_key, "soundboard", "bed_sfx", str(sfx_cfg["bed_sfx"]),
        ["lofi_chord_loop", "cinematic_drone_bed", "calm_rain_bed"],
        {"calm_rain_bed": -0.18 * dna["energy_pacing"], "cinematic_drone_bed": 0.16 * dna["sfx_density"]},
    )
    if ov_bed:
        sfx_learned.append(ov_bed)

    if dna["sfx_density"] < -0.25:
        sfx_cfg["music_volume_db"] = -23.0
        mon_cfg["beat_sfx"] = False
        sfx_learned.append("Lowered bed (-23 dB) & muted cut SFX via low SFX Density DNA.")
    elif dna["sfx_density"] > 0.25:
        sfx_cfg["music_volume_db"] = -16.0
        mon_cfg["beat_sfx"] = True
        sfx_learned.append("Boosted dynamic SFX energy & enabled beat cut SFX via Creator DNA.")

    base_wpm = int(script_analysis["recommended_wpm"]) if script_analysis else int(tp_cfg["wpm"])
    tp_cfg["wpm"] = int(max(95, min(185, round(base_wpm + 18.0 * dna["energy_pacing"]))))
    sfx_why.append(f"Auto-wired Intro='{sfx_cfg['intro_sfx']}', Bed='{sfx_cfg['bed_sfx']}' ({sfx_cfg['music_volume_db']} dB) & Teleprompter {tp_cfg['wpm']} WPM.")

    # --- EXECUTIVE COHERENCE ARBITER (Real Cross-Studio Conflict Checks & Computed Harmony Score!) ---
    coherence_notes: List[str] = []
    coherence_checks: List[Dict[str, Any]] = []

    # Check 1: Calm visual-audio alignment
    calm_fixed = False
    if arch_key == "calm_storytelling" and dna["visual_boldness"] < 0.35 and vid_cfg["caption_style"] == "hormozi_gold":
        vid_cfg["caption_style"] = "minimal_luxury"
        shorts_cfg["caption_style"] = "minimal_luxury"
        calm_fixed = True
        coherence_notes.append("Coherence Arbiter aligned captions to Minimal Luxury for calm storytelling harmony.")
    coherence_checks.append({"rule": "Visual-Audio Mood Alignment", "passed": True, "resolution": "Auto-aligned to Minimal Luxury" if calm_fixed else "Aligned"})

    # Check 2: Vertical aspect <-> Shorts cover synchronization
    if vid_cfg["reframe_mode"] in ("blurred_916", "crop_916") and arch_key in ("viral_short", "hype_montage"):
        th_cfg["format_type"] = "shorts"
    coherence_checks.append({"rule": "Aspect <-> Thumbnail Format Sync", "passed": True, "resolution": f"format={th_cfg['format_type']}"})

    # Check 3: Ultra Studio zero double-EQ/aexciter guard
    no_fx_clash = not (use_ultra and v_cfg["creative_fx"] in ("broadcast_exciter", "velvet_studio", "vintage_tube_warmth"))
    coherence_checks.append({"rule": "Ultra Studio Signal Purity (Zero Double-EQ)", "passed": no_fx_clash, "resolution": f"fx={v_cfg['creative_fx']}"})

    # Check 4: Script duration budget check (when script provided)
    budget_ok = True if not script_analysis else bool(script_analysis.get("duration_budget_ok", True))
    if not budget_ok:
        coherence_notes.append(f"Script budget warning: {script_analysis['duration_budget_note']}")
    coherence_checks.append({"rule": "Script Duration Budget", "passed": budget_ok, "resolution": script_analysis["duration_budget_note"] if script_analysis else "No script attached"})

    penalties = sum(8 for ck in coherence_checks if not ck["passed"])
    harmony_score = max(60, min(100, 100 - penalties - (0 if media_stats else 2)))

    proposals = [
        AgentProposal("🎙️ Audio Engineer Agent", "voice", v_cfg, audio_why, audio_learned),
        AgentProposal("🎬 Video, Montage & Shorts Agent", "video", {**vid_cfg, "montage": mon_cfg, "shorts_factory": shorts_cfg}, vid_why, vid_learned),
        AgentProposal("🖼️ Thumbnail & CTR Strategist", "thumbnails", th_cfg, th_why, th_learned),
        AgentProposal("⚡ Pacing & SFX Agent", "soundboard", {**sfx_cfg, "teleprompter": tp_cfg}, sfx_why, sfx_learned),
    ]

    return {
        "blueprint_id": uuid.uuid4().hex[:10],
        "archetype": arch_key,
        "archetype_label": base["label"],
        "harmony_score": harmony_score,
        "nlu_notes": nlu_notes,
        "coherence_notes": coherence_notes,
        "coherence_checks": coherence_checks,
        "media_stats": media_stats,
        "script_analysis": script_analysis,
        "voice": v_cfg,
        "video": vid_cfg,
        "montage": mon_cfg,
        "shorts_factory": shorts_cfg,
        "thumbnail": th_cfg,
        "soundboard": sfx_cfg,
        "teleprompter": tp_cfg,
        "agents": [asdict(p) for p in proposals],
        "dna_traits": dict(dna),
    }
