"""RNNoise neural speech model manager for FFmpeg arnndn."""

from __future__ import annotations

import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent / "models"

# Official GregorR/rnnoise-models (nu-format supported by FFmpeg arnndn)
MODEL_URLS = {
    "std": "https://raw.githubusercontent.com/GregorR/rnnoise-models/master/somnolent-hogwash-2018-09-01/sh.rnnn",
    "voice": "https://raw.githubusercontent.com/GregorR/rnnoise-models/master/conjoined-burgers-2018-08-28/cb.rnnn",
    "heavy": "https://raw.githubusercontent.com/GregorR/rnnoise-models/master/beguiling-drafter-2018-08-30/bd.rnnn",
}


def ensure_model(profile: str = "voice") -> Path | None:
    """Ensure the requested RNNoise .rnnn model exists locally and is valid."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    key = profile if profile in MODEL_URLS else "voice"
    target = MODELS_DIR / f"{key}.rnnn"

    if target.is_file() and _is_valid_rnnn(target):
        return target

    url = MODEL_URLS[key]
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "VoiceStudio/2.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = resp.read()
        if not data.startswith(b"rnnoise-nu model file"):
            return None
        target.write_bytes(data)
        return target
    except Exception:
        return None


def _is_valid_rnnn(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            header = fh.read(32)
        return header.startswith(b"rnnoise-nu model file") and path.stat().st_size > 10_000
    except OSError:
        return False


def ffmpeg_escape_path(path: Path) -> str:
    """Escape a Windows path for use inside an FFmpeg filter argument (e.g., arnndn=m=...)."""
    posix = path.resolve().as_posix()
    # In FFmpeg filtergraph syntax, ':' separates options so drive letter 'C:' must be 'C\:'
    return posix.replace(":", r"\:")


def list_installed_models() -> dict[str, str]:
    """Return a mapping of installed RNNoise model profiles to their local paths."""
    found: dict[str, str] = {}
    for key in MODEL_URLS:
        p = MODELS_DIR / f"{key}.rnnn"
        if p.is_file() and _is_valid_rnnn(p):
            found[key] = str(p)
    return found
