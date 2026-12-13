"""Persistent Creator Brand Kit shared across Thumbnails, Audiograms, Karaoke & QC Certificates."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Tuple

BRAND_FILE = Path(__file__).resolve().parent / "brand_kit.json"


@dataclass(frozen=True)
class BrandKit:
    """Immutable local creator branding (never paywalled or reset)."""

    channel_name: str = "AURA CONTENT STUDIO"
    tagline: str = "Studio AI · Broadcast Mastering"
    badge_text: str = "STUDIO SECRET"
    primary_hex: str = "#7C3AED"
    accent_hex: str = "#22D3EE"
    karaoke_highlight_hex: str = "#FFE500"


def hex_to_rgb(hex_color: str, fallback: Tuple[int, int, int] = (34, 211, 238)) -> Tuple[int, int, int]:
    """Convert '#RRGGBB' to (R, G, B)."""
    s = (hex_color or "").strip().lstrip("#")
    if len(s) != 6:
        return fallback
    try:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except ValueError:
        return fallback


def hex_to_ass_bgr(hex_color: str, fallback: str = "&H0000E5FF&") -> str:
    """Convert '#RRGGBB' to ASS '&H00BBGGRR&' color string."""
    s = (hex_color or "").strip().lstrip("#")
    if len(s) != 6:
        return fallback
    try:
        r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
        return f"&H00{b:02X}{g:02X}{r:02X}&"
    except ValueError:
        return fallback


def load_brand_kit(path: Path = BRAND_FILE) -> BrandKit:
    """Load the saved Creator Brand Kit or return studio defaults."""
    if not path.is_file():
        return BrandKit()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        valid = {k: v for k, v in raw.items() if k in BrandKit.__dataclass_fields__}
        return BrandKit(**valid)
    except (OSError, json.JSONDecodeError, TypeError):
        return BrandKit()


def save_brand_kit(kit: BrandKit, path: Path = BRAND_FILE) -> BrandKit:
    """Persist the Creator Brand Kit to disk."""
    path.write_text(json.dumps(asdict(kit), indent=2), encoding="utf-8")
    return kit
