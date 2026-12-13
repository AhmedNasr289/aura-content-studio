"""Creative studio voice FX (16 verified presets), spatial presets, and pitch/speed transforms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class CreativeFX:
    """Named creative audio transformation preset with dynamic creator guidance."""

    name: str
    label: str
    description: str
    filters: tuple[str, ...]
    force_stereo: bool = False
    category: str = "Studio & Broadcast"
    hint: str = ""
    best_for: str = ""
    pro_tip: str = ""


CREATIVE_FX: Dict[str, CreativeFX] = {
    "none": CreativeFX(
        name="none",
        label="Pure Mastered Voice",
        description="Clean broadcast voice with no creative coloration.",
        filters=(),
        force_stereo=False,
        category="Studio & Broadcast",
        hint="Pure Mastered Voice: Zero extra coloration — lets your natural voice + Studio Tone shine cleanly.",
        best_for="Daily YouTube, courses, client voiceovers & clean interviews",
        pro_tip="Pair with Velvet Calm or Natural tone for maximum intelligibility.",
    ),
    "velvet_studio": CreativeFX(
        name="velvet_studio",
        label="✨ Velvet Studio Mic (Warm & Silky)",
        description="Neumann-inspired warm chest richness, anti-fatigue smoothness, and natural presence.",
        filters=(
            "lowshelf=f=130:g=2.0:t=s:w=0.7",
            "equalizer=f=3000:t=q:w=1.4:g=-1.8",
            "highshelf=f=11000:g=1.4:t=s:w=0.65",
            "acompressor=threshold=-24dB:ratio=1.8:attack=32:release=340:knee=8:makeup=1.0",
        ),
        force_stereo=False,
        category="Studio & Broadcast",
        hint="✨ Velvet Studio Mic: Neumann-style warm chest richness + anti-fatigue 3 kHz dip for soothing long listens.",
        best_for="Podcasts, audiobooks, long-form YouTube & calm narration",
        pro_tip="Eliminates ear fatigue during 30+ minute episodes while sounding expensive.",
    ),
    "broadcast_exciter": CreativeFX(
        name="broadcast_exciter",
        label="💎 Broadcast Crystal Exciter (Air & Sparkle)",
        description="Harmonic high-frequency air exciter and micro-transient polish for ultra-crisp speech.",
        filters=(
            "equalizer=f=260:t=q:w=1.3:g=-2.2",
            "aexciter=level_in=1:level_out=1:amount=2.4:drive=5.8:blend=1.5:freq=6800:ceil=16500",
            "crystalizer=i=1.15:c=true",
            "equalizer=f=4200:t=q:w=1.8:g=-1.2",
            "highshelf=f=12000:g=1.8:t=s:w=0.6",
        ),
        force_stereo=False,
        category="Studio & Broadcast",
        hint="💎 Broadcast Crystal Exciter: Synthesizes silky harmonic air above 6.8 kHz + crisp transient focus.",
        best_for="Dark dynamic mics (SM7B / MV7 / PodMic), tech reviews & Shorts hooks",
        pro_tip="Revives dull mics instantly without harsh sibilance thanks to the 4.2 kHz guard.",
    ),
    "vintage_tube_warmth": CreativeFX(
        name="vintage_tube_warmth",
        label="🔥 Vintage Tube Warmth (Analog Console)",
        description="Pultec low-end richness driven through smooth arctangent tube saturation and optical glue.",
        filters=(
            "lowshelf=f=135:g=2.8:t=s:w=0.65",
            "equalizer=f=3400:t=q:w=1.4:g=-1.6",
            "tiltshelf=f=1500:g=-1.2:t=s:w=0.6",
            "volume=5dB",
            "asoftclip=type=atan:threshold=0.55:param=1.45:output=1.0:oversample=1",
            "volume=-3.5dB",
            "acompressor=threshold=-22dB:ratio=2.2:attack=24:release=280:knee=7:makeup=1.0",
        ),
        force_stereo=False,
        category="Studio & Broadcast",
        hint="🔥 Vintage Tube Warmth: Analog console low-shelf + gentle triode saturation + LA-2A optical glue.",
        best_for="Thin USB/lavalier mics, founder interviews & premium brand videos",
        pro_tip="Adds subtle 3rd-harmonic richness so voices sound thicker even on phone speakers.",
    ),
    "radio_host": CreativeFX(
        name="radio_host",
        label="📻 Late-Night FM Radio Host",
        description="Rich proximity chest bass, glossy broadcast sheen, and tight studio glue.",
        filters=(
            "lowshelf=f=115:g=3.5:t=s:w=0.65",
            "equalizer=f=320:t=q:w=1.2:g=-2.0",
            "highshelf=f=9500:g=2.0:t=s:w=0.6",
            "aecho=0.9:0.8:18:0.08",
        ),
        force_stereo=False,
        category="Studio & Broadcast",
        hint="📻 Late-Night FM Radio: Rich proximity bass + glossy broadcast sheen + tight studio room glue.",
        best_for="Solo podcasts, commentary channels & live-stream intros",
        pro_tip="Combine with Warm Radio tone for classic late-night talk-show authority.",
    ),
    "meditation_calm": CreativeFX(
        name="meditation_calm",
        label="🌙 Calm Meditation / Soothing Story (Stereo)",
        description="Ultra-relaxing silky voice with subtle warm stereo bloom and gentle speech leveling.",
        filters=(
            "lowshelf=f=125:g=2.5:t=s:w=0.75",
            "equalizer=f=2900:t=q:w=1.5:g=-2.4",
            "highshelf=f=10500:g=1.2:t=s:w=0.7",
            "speechnorm=e=4.5:r=0.0004:l=1",
            "aformat=channel_layouts=stereo",
            "aecho=0.92:0.85:28|46:0.09|0.06",
            "extrastereo=m=1.12",
        ),
        force_stereo=True,
        category="Calm & Storytelling",
        hint="🌙 Calm Meditation: Ultra-gentle speech leveling + airy warm stereo bloom for deep listener relaxation.",
        best_for="Sleep stories, mindfulness, guided meditation & emotional narration",
        pro_tip="Outputs stereo — pair with Soft Rain Ambience bed at -22 dB.",
    ),
    "asmr_intimate": CreativeFX(
        name="asmr_intimate",
        label="🎧 Intimate Storytelling / ASMR",
        description="Upward micro-detail speech leveling with silky breathy air.",
        filters=(
            "speechnorm=e=6.0:r=0.0005:l=1",
            "highshelf=f=8500:g=3.0:t=s:w=0.6",
            "lowshelf=f=130:g=1.5:t=s:w=0.7",
        ),
        force_stereo=False,
        category="Calm & Storytelling",
        hint="🎧 Intimate ASMR: Upward micro-detail lifting brings out soft whispers & close-mic intimacy.",
        best_for="Close-mic stories, ASMR, soft-spoken essays & poetry",
        pro_tip="Use in quiet rooms with Naturalness Guard (AI Mix 25–40%).",
    ),
    "lofi_study": CreativeFX(
        name="lofi_study",
        label="☕ Lo-Fi Intimate Study / Warm Vinyl (Stereo)",
        description="Cozy analog tilt, subtle 12-bit sampler texture, soft tape warmth, and bedroom stereo air.",
        filters=(
            "highpass=f=145:p=2",
            "lowpass=f=5200:p=2",
            "tiltshelf=f=1200:g=-2.5:t=s:w=0.7",
            "acrusher=bits=12:mix=0.22:mode=log:aa=0.85:samples=1.5",
            "asoftclip=type=tanh:threshold=0.75:output=1.0:oversample=1",
            "aformat=channel_layouts=stereo",
            "aecho=0.90:0.82:19|33:0.11|0.07",
            "haas=level_in=1:level_out=1:side_gain=0.22:left_delay=5.5:right_delay=9.5",
        ),
        force_stereo=True,
        category="Calm & Storytelling",
        hint="☕ Lo-Fi Intimate Study: Rolled-off 5.2 kHz warmth, subtle 12-bit patina & cozy bedroom stereo air.",
        best_for="Chill essays, study-with-me videos, aesthetic Shorts & journaling",
        pro_tip="Pairs natively with Lo-Fi Warm Chord Loop SFX + Vintage VHS video grade.",
    ),
    "cinematic_trailer": CreativeFX(
        name="cinematic_trailer",
        label="🎬 Cinematic Movie Narrator (Stereo)",
        description="Deep sub-warmth, subtle concert-hall depth, and wide epic presence.",
        filters=(
            "lowshelf=f=95:g=4.0:t=s:w=0.7",
            "equalizer=f=2400:t=q:w=1.1:g=2.5",
            "aformat=channel_layouts=stereo",
            "aecho=0.85:0.75:38|62:0.18|0.12",
            "extrastereo=m=1.25",
        ),
        force_stereo=True,
        category="Cinematic & Spatial",
        hint="🎬 Cinematic Narrator: Deep sub-chest weight + wide concert-hall depth for epic trailers & hooks.",
        best_for="Channel trailers, documentary cold opens & product launch teasers",
        pro_tip="Drop pitch by -0.5 to -1.0 st for instant movie-trailer gravitas.",
    ),
    "deep_trailer_bass": CreativeFX(
        name="deep_trailer_bass",
        label="🔊 Deep Trailer Bass Boost (Sub Authority)",
        description="Heavy movie-trailer sub-chest authority with tight 300 Hz mud cleanup.",
        filters=(
            "highpass=f=42:p=2",
            "lowshelf=f=95:g=5.2:t=s:w=0.65",
            "equalizer=f=125:t=q:w=1.2:g=2.4",
            "asubboost=dry=1.0:wet=0.50:boost=3.0:decay=0.05:feedback=0.60:cutoff=120:slope=0.5:delay=5",
            "equalizer=f=300:t=q:w=1.3:g=-3.0",
            "equalizer=f=2500:t=q:w=1.1:g=2.4",
            "acompressor=threshold=-20dB:ratio=2.4:attack=16:release=220:knee=6:makeup=1.0",
        ),
        force_stereo=False,
        category="Cinematic & Spatial",
        hint="🔊 Deep Trailer Bass: +5.2 dB sub-chest authority + sub-harmonic boost + -3 dB mud carve.",
        best_for="Motivational Shorts, bold sports edits & dramatic voiceover hooks",
        pro_tip="Keeps mono punch rock-solid while giving thin laptop mics colossal chest bass.",
    ),
    "cathedral_cinema": CreativeFX(
        name="cathedral_cinema",
        label="🏛️ Epic Cathedral / Cinema Reverb (Stereo)",
        description="Grand prime-ratio concert hall reflections with clean low-end and wide cinematic depth.",
        filters=(
            "highpass=f=110:p=2",
            "equalizer=f=340:t=q:w=1.1:g=-2.0",
            "equalizer=f=2800:t=q:w=1.2:g=1.8",
            "aformat=channel_layouts=stereo",
            "aecho=0.82:0.78:53|89|149|233:0.34|0.26|0.19|0.12",
            "highshelf=f=9500:g=-1.5:t=s:w=0.6",
            "haas=level_in=1:level_out=1:side_gain=0.45:left_delay=8.5:right_delay=13.5",
        ),
        force_stereo=True,
        category="Cinematic & Spatial",
        hint="🏛️ Epic Cathedral / Cinema: Prime-ratio multi-tap hall reflections + Haas stereo width with mud-free lows.",
        best_for="Historical documentaries, epic reveals, inner-monologue flashbacks",
        pro_tip="Speak slightly slower so grand hall reflections bloom cleanly between phrases.",
    ),
    "spatial_8d": CreativeFX(
        name="spatial_8d",
        label="🌀 8D Spatial Surround Auto-Pan (Stereo)",
        description="Hypnotic 360-degree headphone orbit with atmospheric stereo cushion.",
        filters=(
            "aformat=channel_layouts=stereo",
            "aecho=0.86:0.78:34|67|113:0.22|0.15|0.09",
            "apulsator=mode=sine:hz=0.14:amount=0.78:offset_l=0.0:offset_r=0.5",
            "extrastereo=m=1.18:c=true",
            "highshelf=f=10000:g=1.0:t=s:w=0.7",
        ),
        force_stereo=True,
        category="Cinematic & Spatial",
        hint="🌀 8D Spatial Surround: Hypnotic 7-second sinusoidal L/R headphone orbit inside a warm 3D room.",
        best_for="Viral 8D headphone Shorts, immersive thrillers & sleep stories",
        pro_tip="Add '🎧 Use Headphones' badge in your Thumbnail for massive comment engagement.",
    ),
    "vocal_doubler": CreativeFX(
        name="vocal_doubler",
        label="👯 Studio Vocal Doubler / Wide Chorus (Stereo)",
        description="Thick dual-voice pitch-modulated stereo widening that preserves center vocal punch.",
        filters=(
            "aformat=channel_layouts=stereo",
            "chorus=0.68:0.86:26|38:0.36|0.28:0.35|0.52:1.2|1.6",
            "haas=level_in=1:level_out=1:side_gain=0.42:left_delay=9.0:right_delay=14.5",
            "equalizer=f=280:t=q:w=1.2:g=-1.8",
            "highshelf=f=9000:g=1.6:t=s:w=0.65",
        ),
        force_stereo=True,
        category="Cinematic & Spatial",
        hint="👯 Studio Vocal Doubler: Dual micro-detuned chorus layers + Haas stereo spread for huge stacked hooks.",
        best_for="YouTube hooks, promo jingles, callouts & hype channel intros",
        pro_tip="Keeps center vocal crisp while spreading lush stereo width to L/R edges.",
    ),
    "vintage_vinyl": CreativeFX(
        name="vintage_vinyl",
        label="🎞️ Warm Vintage Tape / Nostalgic",
        description="Cozy analog mid-range focus with rolled-off digital harshness.",
        filters=(
            "highpass=f=220:p=2",
            "lowpass=f=6800:p=2",
            "equalizer=f=900:t=q:w=1.0:g=2.5",
            "aecho=0.88:0.75:24:0.10",
        ),
        force_stereo=False,
        category="Retro & Character",
        hint="🎞️ Vintage Tape: Warm analog midrange focus with nostalgic rolled-off highs.",
        best_for="Flashbacks, historical voiceovers & storytelling B-roll",
        pro_tip="Pair with Kodak 2383 Film Warmth color grade for instant nostalgia.",
    ),
    "intercom_phone": CreativeFX(
        name="intercom_phone",
        label="📞 Intercom / Crisp Phone Call (Dramatic Cut)",
        description="Tight 24 dB/oct telecom bandpass, handset presence peak, cellular AGC clamp, and PA slapback.",
        filters=(
            "highpass=f=380:p=2",
            "highpass=f=380:p=2",
            "lowpass=f=3400:p=2",
            "lowpass=f=3400:p=2",
            "equalizer=f=1850:t=q:w=1.5:g=5.0",
            "equalizer=f=650:t=q:w=1.2:g=-3.0",
            "acompressor=threshold=-28dB:ratio=6.0:attack=4:release=90:knee=3:makeup=2.5",
            "asoftclip=type=cubic:threshold=0.62:output=1.0:oversample=1",
            "aecho=0.92:0.84:14:0.14",
        ),
        force_stereo=False,
        category="Retro & Character",
        hint="📞 Intercom / Phone Call: Steep 380–3400 Hz telecom bandpass + cellular AGC + tight PA slapback.",
        best_for="True-crime reenactments, comedy skits & dramatic phone-call cuts",
        pro_tip="Cleaner and more authentic than bitcrushed radio when you want crisp phone realism.",
    ),
    "walkie_talkie": CreativeFX(
        name="walkie_talkie",
        label="📡 Walkie-Talkie / Lo-Fi Radio Skit",
        description="Classic 300-3200 Hz communications bandpass with gritty 10-bit radio crunch.",
        filters=(
            "highpass=f=320:p=2",
            "lowpass=f=3100:p=2",
            "equalizer=f=1400:t=q:w=1.2:g=4.0",
            "acrusher=bits=10:mode=log:aa=1",
        ),
        force_stereo=False,
        category="Retro & Character",
        hint="📡 Walkie-Talkie Skit: Gritty 10-bit communications bandpass for tactical, gaming & comedy skits.",
        best_for="Gaming comms skits, military/sci-fi stories & comic cutaways",
        pro_tip="Great for short 5–15 second cutaway lines between clean narration.",
    ),
}


def get_creative_fx(name: str) -> CreativeFX:
    """Return a CreativeFX preset by name."""
    key = (name or "none").strip().lower()
    if key not in CREATIVE_FX:
        available = ", ".join(CREATIVE_FX.keys())
        raise ValueError(f"Unknown creative FX '{name}'. Available: {available}")
    return CREATIVE_FX[key]


def build_pitch_speed_filters(
    *,
    pitch_semitones: float = 0.0,
    speed: float = 1.0,
    base_rate: int = 48000,
) -> List[str]:
    """Build FFmpeg filters for pitch shifting (semitones) and tempo scaling."""
    filters: List[str] = []
    pitch = max(-6.0, min(6.0, float(pitch_semitones)))
    spd = max(0.75, min(1.50, float(speed)))

    if abs(pitch) >= 0.05:
        factor = 2.0 ** (pitch / 12.0)
        shifted_rate = int(round(base_rate * factor))
        filters.append(f"aresample={base_rate}")
        filters.append(f"asetrate={shifted_rate}")
        filters.append(f"aresample={base_rate}")
        comp_tempo = spd / factor
    else:
        comp_tempo = spd

    if abs(comp_tempo - 1.0) >= 0.01:
        rem = comp_tempo
        while rem > 2.0:
            filters.append("atempo=2.0")
            rem /= 2.0
        while rem < 0.5:
            filters.append("atempo=0.5")
            rem /= 0.5
        filters.append(f"atempo={rem:.4f}")

    return filters
