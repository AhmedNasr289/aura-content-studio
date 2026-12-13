"""Broadcast presets, vocal tone profiles, and studio processing options."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class VocalTone:
    """EQ tone-shaping signature for voice coloration."""

    name: str
    label: str
    lowshelf_hz: int
    lowshelf_db: float
    mud_cut_hz: int
    mud_cut_db: float
    presence_hz: int
    presence_db: float
    air_hz: int
    air_db: float


VOCAL_TONES: Dict[str, VocalTone] = {
    "natural": VocalTone(
        name="natural",
        label="Natural (Transparent)",
        lowshelf_hz=120,
        lowshelf_db=0.5,
        mud_cut_hz=260,
        mud_cut_db=-1.5,
        presence_hz=3200,
        presence_db=1.2,
        air_hz=10500,
        air_db=0.8,
    ),
    "warm_radio": VocalTone(
        name="warm_radio",
        label="Warm Broadcast Radio",
        lowshelf_hz=130,
        lowshelf_db=2.5,
        mud_cut_hz=300,
        mud_cut_db=-2.5,
        presence_hz=3200,
        presence_db=1.5,
        air_hz=10000,
        air_db=1.5,
    ),
    "crisp_youtube": VocalTone(
        name="crisp_youtube",
        label="Crisp YouTube / Clarity",
        lowshelf_hz=140,
        lowshelf_db=1.5,
        mud_cut_hz=280,
        mud_cut_db=-3.0,
        presence_hz=3800,
        presence_db=2.2,
        air_hz=11000,
        air_db=2.0,
    ),
    "velvet_relaxing": VocalTone(
        name="velvet_relaxing",
        label="Velvet Relaxing (Warm & Natural)",
        lowshelf_hz=135,
        lowshelf_db=2.2,
        mud_cut_hz=280,
        mud_cut_db=-2.2,
        presence_hz=3100,
        presence_db=-1.6,  # Anti-harshness ear-comfort dip (removes listener fatigue!)
        air_hz=11500,
        air_db=1.4,
    ),
}


@dataclass(frozen=True)
class VoicePreset:
    """Processing parameters and compliance targets for a voice production goal."""

    name: str
    description: str
    target_lufs: float
    target_true_peak: float
    target_lra: float
    sample_rate: int
    channels: int
    default_format: str
    mp3_bitrate: str
    # Studio chain defaults
    default_tone: str
    rnnoise_profile: str  # "voice", "std", or "heavy"
    ai_denoise_mix: float  # 0.0 to 1.0 wet/dry for arnndn
    highpass_hz: int
    lowpass_hz: int | None
    denoise_nf: float  # fallback afftdn noise floor
    denoise_nr: float  # fallback afftdn reduction dB
    use_repair: bool  # adeclip + adeclick
    use_dereverb: bool  # gentle room-tail downward expander
    use_multiband: bool  # 3-band mcompand
    use_deesser: bool
    comp_threshold_db: float
    comp_ratio: float
    comp_attack_ms: float
    comp_release_ms: float
    trim_silence_default: bool
    # QC bounds (optional)
    min_rms_db: float | None = None
    max_rms_db: float | None = None
    max_true_peak_db: float = -1.0


@dataclass(frozen=True)
class ProcessingOptions:
    """Per-job overrides from CLI or Web UI."""

    denoise_mode: str = "ai"  # "ai" | "ai_extreme" | "fft" | "nlm" | "off"
    ai_mix: float | None = None  # 0.0 - 1.0 override
    denoise_nr: float | None = None  # FFT fallback strength dB
    tone: str | None = None  # "natural" | "warm_radio" | "crisp_youtube"
    creative_fx: str = "none"  # "none" | "cinematic_trailer" | "radio_host" | "asmr_intimate" | "vintage_vinyl" | "walkie_talkie"
    pitch_semitones: float = 0.0  # -6.0 to +6.0
    speed: float = 1.0  # 0.75 to 1.50
    repair: bool | None = None  # adeclip + adeclick
    dereverb: bool | None = None  # room echo tail tightener
    multiband: bool | None = None  # 3-band mcompand
    trim_silence: bool | None = None
    trim_start: float | None = None  # optional start trim in seconds
    trim_end: float | None = None  # optional end trim in seconds
    highpass_override_hz: int | None = None  # F0 pitch-adaptive rumble cutoff
    adaptive_eq_filters: tuple[str, ...] = ()  # surgical spectral AI EQ filters
    debreath: bool = False  # Surgical Natural De-Breath (-7 to -10 dB, 25ms cosine ramps)
    deplosive: bool = False  # Surgical <140 Hz P/B Plosive Transient Shield (-6 to -13.5 dB)
    dynamic_resonance_tamer: bool = True  # Auto-calibrated FFmpeg 7.1 adynamicequalizer
    dynamic_deess: bool = False  # Auto-calibrated 6.2-7.8 kHz Dynamic Sibilance Soothe
    serial_studio_comp: bool = False  # 0 VU Gain-Staged Serial 1176 FET -> LA-2A Optical
    ultra_studio: bool = False  # Full Recording Studio Console Master chain
    analog_sheen: str = "subtle"  # "off" | "subtle" | "warm" (4x oversampled unity tanh)
    reference_profile: str | None = None  # Saved ReferenceToneProfile name for 10-band tone match
    reference_match_strength: float = 0.85  # 0.0 - 1.0 tone match blend strength
    serial_comp_scale: float = 1.0  # Dynamics multiplier (<1.0 gentler 1176/LA-2A on over-compressed retries)
    debreath_max_atten_db: float = 10.5  # Adaptive de-breath ceiling (modulated by Creator DNA)


# Empirically Verified 9-Target Ultra Recording Studio Console Profiles (18/18 QC PASS)
ULTRA_STUDIO_PROFILES: Dict[str, Dict[str, object]] = {
    "youtube": {
        "ref": "crisp_youtube_creator", "strength": 0.55, "sheen": "subtle",
        "fet": (-13.0, 4.2, 0.9, 50.0), "opt": (-20.0, 2.5, 15.0, 210.0, 1.25),
    },
    "podcast": {
        "ref": "studio_broadcast_u87", "strength": 0.55, "sheen": "warm",
        "fet": (-12.5, 3.8, 1.2, 60.0), "opt": (-20.0, 2.3, 18.0, 240.0, 1.22),
    },
    "audiobook": {
        "ref": "velvet_audiobook_acx", "strength": 0.48, "sheen": "subtle",
        "fet": (-11.5, 3.2, 1.8, 70.0), "opt": (-21.0, 2.1, 22.0, 280.0, 1.18),
    },
    "voicememo": {
        "ref": "crisp_youtube_creator", "strength": 0.58, "sheen": "subtle",
        "fet": (-13.0, 4.2, 1.0, 55.0), "opt": (-19.5, 2.6, 14.0, 200.0, 1.28),
    },
    "shorts_reels": {
        "ref": "crisp_youtube_creator", "strength": 0.58, "sheen": "warm",
        "fet": (-15.0, 5.2, 0.6, 42.0), "opt": (-21.5, 3.2, 10.0, 155.0, 1.45),
    },
    "course_tutorial": {
        "ref": "crisp_youtube_creator", "strength": 0.50, "sheen": "subtle",
        "fet": (-12.5, 3.6, 1.4, 62.0), "opt": (-20.5, 2.3, 18.0, 240.0, 1.22),
    },
    "streaming_gaming": {
        "ref": "crisp_youtube_creator", "strength": 0.52, "sheen": "subtle",
        "fet": (-13.5, 4.5, 0.8, 48.0), "opt": (-20.0, 2.7, 12.0, 185.0, 1.30),
    },
    "broadcast_tv": {
        "ref": "studio_broadcast_u87", "strength": 0.55, "sheen": "warm",
        "fet": (-12.0, 3.6, 1.4, 60.0), "opt": (-20.5, 2.3, 18.0, 240.0, 1.20),
    },
    "relaxing_story": {
        "ref": "velvet_audiobook_acx", "strength": 0.48, "sheen": "warm",
        "fet": (-11.0, 3.0, 2.0, 75.0), "opt": (-21.0, 1.9, 24.0, 300.0, 1.16),
    },
}


PRESETS: Dict[str, VoicePreset] = {
    "youtube": VoicePreset(
        name="youtube",
        description="YouTube / Video Voiceover (-14 LUFS, AI denoise, 3-band comp, crisp clarity, 48 kHz)",
        target_lufs=-14.0,
        target_true_peak=-1.0,
        target_lra=7.0,
        sample_rate=48000,
        channels=1,
        default_format="wav",
        mp3_bitrate="192k",
        default_tone="crisp_youtube",
        rnnoise_profile="voice",
        ai_denoise_mix=0.82,
        highpass_hz=80,
        lowpass_hz=None,
        denoise_nf=-30.0,
        denoise_nr=10.0,
        use_repair=True,
        use_dereverb=True,
        use_multiband=True,
        use_deesser=True,
        comp_threshold_db=-18.0,
        comp_ratio=3.2,
        comp_attack_ms=15.0,
        comp_release_ms=200.0,
        trim_silence_default=False,
        max_true_peak_db=-1.0,
    ),
    "podcast": VoicePreset(
        name="podcast",
        description="Podcast (Spotify/Apple: -16 LUFS, warm radio tone, AI denoise, 3-band comp, 44.1 kHz MP3)",
        target_lufs=-16.0,
        target_true_peak=-1.0,
        target_lra=8.0,
        sample_rate=44100,
        channels=1,
        default_format="mp3",
        mp3_bitrate="192k",
        default_tone="warm_radio",
        rnnoise_profile="voice",
        ai_denoise_mix=0.85,
        highpass_hz=80,
        lowpass_hz=None,
        denoise_nf=-30.0,
        denoise_nr=11.0,
        use_repair=True,
        use_dereverb=True,
        use_multiband=True,
        use_deesser=True,
        comp_threshold_db=-19.0,
        comp_ratio=2.8,
        comp_attack_ms=20.0,
        comp_release_ms=240.0,
        trim_silence_default=False,
        max_true_peak_db=-1.0,
    ),
    "audiobook": VoicePreset(
        name="audiobook",
        description="Audiobook / ACX Compliant (-20 LUFS, -3 dBTP ceiling, natural tone, mouth-click repair)",
        target_lufs=-20.0,
        target_true_peak=-3.0,
        target_lra=9.0,
        sample_rate=44100,
        channels=1,
        default_format="mp3",
        mp3_bitrate="192k",
        default_tone="natural",
        rnnoise_profile="std",
        ai_denoise_mix=0.70,
        highpass_hz=75,
        lowpass_hz=None,
        denoise_nf=-35.0,
        denoise_nr=9.0,
        use_repair=True,
        use_dereverb=False,
        use_multiband=True,
        use_deesser=True,
        comp_threshold_db=-22.0,
        comp_ratio=2.4,
        comp_attack_ms=25.0,
        comp_release_ms=300.0,
        trim_silence_default=False,
        min_rms_db=-23.0,
        max_rms_db=-18.0,
        max_true_peak_db=-3.0,
    ),
    "voicememo": VoicePreset(
        name="voicememo",
        description="Voice Memo Cleanup (heavy AI denoise, room echo tightener, click repair, auto-trim, -16 LUFS)",
        target_lufs=-16.0,
        target_true_peak=-1.0,
        target_lra=7.0,
        sample_rate=44100,
        channels=1,
        default_format="mp3",
        mp3_bitrate="160k",
        default_tone="crisp_youtube",
        rnnoise_profile="heavy",
        ai_denoise_mix=0.95,
        highpass_hz=95,
        lowpass_hz=13000,
        denoise_nf=-25.0,
        denoise_nr=16.0,
        use_repair=True,
        use_dereverb=True,
        use_multiband=True,
        use_deesser=True,
        comp_threshold_db=-20.0,
        comp_ratio=3.8,
        comp_attack_ms=10.0,
        comp_release_ms=180.0,
        trim_silence_default=True,
        max_true_peak_db=-1.0,
    ),
    "shorts_reels": VoicePreset(
        name="shorts_reels",
        description="TikTok / YouTube Shorts / Reels (-13 LUFS punchy mobile loudness, fast pacing, auto-trim)",
        target_lufs=-13.0,
        target_true_peak=-1.0,
        target_lra=6.0,
        sample_rate=48000,
        channels=1,
        default_format="mp3",
        mp3_bitrate="192k",
        default_tone="crisp_youtube",
        rnnoise_profile="voice",
        ai_denoise_mix=0.86,
        highpass_hz=90,
        lowpass_hz=None,
        denoise_nf=-28.0,
        denoise_nr=12.0,
        use_repair=True,
        use_dereverb=True,
        use_multiband=True,
        use_deesser=True,
        comp_threshold_db=-17.0,
        comp_ratio=4.0,
        comp_attack_ms=10.0,
        comp_release_ms=150.0,
        trim_silence_default=True,
        max_true_peak_db=-1.0,
    ),
    "course_tutorial": VoicePreset(
        name="course_tutorial",
        description="Online Courses / Tutorials / Udemy (-15 LUFS, non-fatiguing long-listen clarity, 48 kHz WAV)",
        target_lufs=-15.0,
        target_true_peak=-1.0,
        target_lra=7.5,
        sample_rate=48000,
        channels=1,
        default_format="wav",
        mp3_bitrate="192k",
        default_tone="natural",
        rnnoise_profile="voice",
        ai_denoise_mix=0.84,
        highpass_hz=85,
        lowpass_hz=None,
        denoise_nf=-30.0,
        denoise_nr=11.0,
        use_repair=True,
        use_dereverb=True,
        use_multiband=True,
        use_deesser=True,
        comp_threshold_db=-19.0,
        comp_ratio=2.8,
        comp_attack_ms=18.0,
        comp_release_ms=220.0,
        trim_silence_default=False,
        max_true_peak_db=-1.0,
    ),
    "streaming_gaming": VoicePreset(
        name="streaming_gaming",
        description="Twitch / Gaming / Live Commentary (-14 LUFS, heavy keyboard/fan AI denoise, fast shout limiter)",
        target_lufs=-14.0,
        target_true_peak=-1.0,
        target_lra=6.5,
        sample_rate=48000,
        channels=1,
        default_format="wav",
        mp3_bitrate="192k",
        default_tone="crisp_youtube",
        rnnoise_profile="heavy",
        ai_denoise_mix=0.92,
        highpass_hz=95,
        lowpass_hz=None,
        denoise_nf=-26.0,
        denoise_nr=15.0,
        use_repair=True,
        use_dereverb=True,
        use_multiband=True,
        use_deesser=True,
        comp_threshold_db=-16.0,
        comp_ratio=4.2,
        comp_attack_ms=8.0,
        comp_release_ms=140.0,
        trim_silence_default=False,
        max_true_peak_db=-1.0,
    ),
    "broadcast_tv": VoicePreset(
        name="broadcast_tv",
        description="EBU R128 Broadcast TV / Radio Commercial (-23 LUFS strict broadcast spec, 48 kHz 24-bit WAV)",
        target_lufs=-23.0,
        target_true_peak=-1.0,
        target_lra=7.0,
        sample_rate=48000,
        channels=1,
        default_format="wav",
        mp3_bitrate="192k",
        default_tone="warm_radio",
        rnnoise_profile="std",
        ai_denoise_mix=0.75,
        highpass_hz=80,
        lowpass_hz=None,
        denoise_nf=-34.0,
        denoise_nr=9.0,
        use_repair=True,
        use_dereverb=False,
        use_multiband=True,
        use_deesser=True,
        comp_threshold_db=-22.0,
        comp_ratio=3.0,
        comp_attack_ms=20.0,
        comp_release_ms=250.0,
        trim_silence_default=False,
        max_true_peak_db=-1.0,
    ),
    "relaxing_story": VoicePreset(
        name="relaxing_story",
        description="Relaxing / Calm Narration & Storytelling (-18 LUFS, velvet anti-harshness EQ, gentle optical dynamics)",
        target_lufs=-18.0,
        target_true_peak=-1.5,
        target_lra=9.5,
        sample_rate=48000,
        channels=1,
        default_format="wav",
        mp3_bitrate="192k",
        default_tone="velvet_relaxing",
        rnnoise_profile="std",
        ai_denoise_mix=0.35,  # Ultra-transparent: preserves natural human warmth & breath
        highpass_hz=70,
        lowpass_hz=None,
        denoise_nf=-38.0,
        denoise_nr=6.0,
        use_repair=True,
        use_dereverb=False,
        use_multiband=True,
        use_deesser=True,
        comp_threshold_db=-22.0,
        comp_ratio=2.0,  # Silky optical-style LA-2A smoothness
        comp_attack_ms=30.0,
        comp_release_ms=320.0,
        trim_silence_default=False,
        max_true_peak_db=-1.5,
    ),
}


def get_preset(name: str) -> VoicePreset:
    """Return a VoicePreset by name (case-insensitive)."""
    key = name.strip().lower()
    if key not in PRESETS:
        available = ", ".join(PRESETS.keys())
        raise ValueError(f"Unknown preset '{name}'. Available presets: {available}")
    return PRESETS[key]


def get_tone(name: str) -> VocalTone:
    """Return a VocalTone by name (case-insensitive)."""
    key = name.strip().lower()
    if key not in VOCAL_TONES:
        available = ", ".join(VOCAL_TONES.keys())
        raise ValueError(f"Unknown tone '{name}'. Available tones: {available}")
    return VOCAL_TONES[key]


def select_noise_tier(
    noise_floor_db: float,
    nat_dna: float = 0.0,
    preset_name: str = "",
) -> tuple[str, float]:
    """Unified empirically verified 4-tier neural booth routing shared across Advisor, Agent Master & AI Director."""
    nat = max(-1.0, min(1.0, float(nat_dna)))
    if noise_floor_db <= -60.0:
        # Treated studio air guard: 0% neural denoise preserves 100% natural vocal shimmer!
        return ("off", 0.0)
    if noise_floor_db <= -54.0:
        base = 0.32 if preset_name == "relaxing_story" else 0.38
        mix = max(0.24, min(0.48, round(base - 0.08 * nat, 2)))
        return ("ai", mix)
    if noise_floor_db <= -40.0:
        base = 0.68 if preset_name == "relaxing_story" else 0.76
        mix = max(0.54, min(0.88, round(base - 0.12 * nat, 2)))
        return ("gtcrn_ensemble", mix)
    base = 0.84 if preset_name == "relaxing_story" else 0.88
    mix = max(0.70, min(0.96, round(base - 0.10 * nat, 2)))
    return ("gtcrn_ultra", mix)


def preserve_video_audio_options(
    opts: ProcessingOptions | None,
    *,
    ultra_studio: bool = True,
) -> ProcessingOptions:
    """Preserve all v16/v17 Ultra Studio fields while locking speed=1.0 & trim_silence=False for A/V sync safety."""
    base = opts or ProcessingOptions(denoise_mode="ai")
    use_u = bool(base.ultra_studio or ultra_studio)
    return ProcessingOptions(
        denoise_mode=base.denoise_mode,
        ai_mix=base.ai_mix,
        denoise_nr=base.denoise_nr,
        tone=base.tone,
        creative_fx=base.creative_fx,
        pitch_semitones=base.pitch_semitones,
        speed=1.0,
        repair=base.repair,
        dereverb=base.dereverb,
        multiband=base.multiband,
        trim_silence=False,
        trim_start=None,
        trim_end=None,
        highpass_override_hz=base.highpass_override_hz,
        adaptive_eq_filters=base.adaptive_eq_filters,
        debreath=True if use_u else base.debreath,
        deplosive=True if use_u else base.deplosive,
        dynamic_resonance_tamer=True if use_u else base.dynamic_resonance_tamer,
        dynamic_deess=True if use_u else base.dynamic_deess,
        serial_studio_comp=True if use_u else base.serial_studio_comp,
        ultra_studio=use_u,
        analog_sheen=base.analog_sheen,
        reference_profile=base.reference_profile,
        reference_match_strength=base.reference_match_strength,
        serial_comp_scale=base.serial_comp_scale,
        debreath_max_atten_db=base.debreath_max_atten_db,
    )
