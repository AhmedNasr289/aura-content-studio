"""Custom voice profile calibration and JSON persistence."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict

from analyzer import analyze_audio
from presets import ProcessingOptions

PROFILES_FILE = Path(__file__).resolve().parent / "custom_profiles.json"


@dataclass(frozen=True)
class VoiceProfile:
    """User-calibrated mic & voice mastering profile."""

    name: str
    denoise_mode: str
    ai_mix: float
    tone: str
    repair: bool
    dereverb: bool
    multiband: bool
    notes: str


def load_profiles(path: Path = PROFILES_FILE) -> Dict[str, VoiceProfile]:
    """Load all saved custom voice profiles from disk."""
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    result: Dict[str, VoiceProfile] = {}
    for key, val in raw.items():
        if isinstance(val, dict):
            result[key] = VoiceProfile(**val)
    return result


def save_profile(profile: VoiceProfile, path: Path = PROFILES_FILE) -> VoiceProfile:
    """Save or overwrite a custom voice profile."""
    profiles = load_profiles(path)
    profiles[profile.name] = profile
    serializable = {k: asdict(v) for k, v in profiles.items()}
    path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    return profile


def delete_profile(name: str, path: Path = PROFILES_FILE) -> bool:
    """Delete a custom voice profile by name. Returns True if it existed."""
    profiles = load_profiles(path)
    if name not in profiles:
        return False
    del profiles[name]
    serializable = {k: asdict(v) for k, v in profiles.items()}
    path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    return True


def calibrate_profile(audio_path: str | Path, name: str) -> VoiceProfile:
    """Analyze a reference recording of the user's mic/room and build a tailored VoiceProfile."""
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Profile name cannot be empty.")

    m = analyze_audio(audio_path)

    # Decide AI denoise intensity from measured noise floor
    if m.noise_floor_db > -45.0:
        ai_mix = 0.92
        dereverb = True
        room_note = f"Noisy room detected (floor {m.noise_floor_db:.1f} dB) -> high RNNoise AI (92%) + echo tightener"
    elif m.noise_floor_db > -60.0:
        ai_mix = 0.80
        dereverb = True
        room_note = f"Moderate room noise (floor {m.noise_floor_db:.1f} dB) -> balanced RNNoise AI (80%) + echo tightener"
    else:
        ai_mix = 0.60
        dereverb = False
        room_note = f"Clean studio room (floor {m.noise_floor_db:.1f} dB) -> gentle RNNoise AI (60%), natural room preserved"

    # Decide tone from dynamic crest factor
    if m.crest_factor_db > 15.0:
        tone = "warm_radio"
        dyn_note = f"Wide dynamics (crest {m.crest_factor_db:.1f} dB) -> Warm Radio tone + 3-band multiband"
    elif m.crest_factor_db < 10.0:
        tone = "natural"
        dyn_note = f"Dense/close-mic voice (crest {m.crest_factor_db:.1f} dB) -> Natural transparent tone"
    else:
        tone = "crisp_youtube"
        dyn_note = f"Balanced dynamics (crest {m.crest_factor_db:.1f} dB) -> Crisp YouTube clarity"

    profile = VoiceProfile(
        name=clean_name,
        denoise_mode="ai",
        ai_mix=ai_mix,
        tone=tone,
        repair=True,
        dereverb=dereverb,
        multiband=True,
        notes=f"{room_note}; {dyn_note}.",
    )
    return save_profile(profile)


def profile_to_options(profile: VoiceProfile, *, trim_silence: bool | None = None) -> ProcessingOptions:
    """Convert a VoiceProfile into ProcessingOptions for processor.process_voice."""
    return ProcessingOptions(
        denoise_mode=profile.denoise_mode,
        ai_mix=profile.ai_mix,
        tone=profile.tone,
        repair=profile.repair,
        dereverb=profile.dereverb,
        multiband=profile.multiband,
        trim_silence=trim_silence,
    )
