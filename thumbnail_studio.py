"""High-CTR YouTube Thumbnail (1280x720), Podcast Cover (1400x1400) & Shorts Cover Generator (12 Themes + 6 FX Layers)."""

from __future__ import annotations

import math
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from analyzer import get_ffmpeg_exe
from brand_kit import hex_to_rgb, load_brand_kit

THUMB_THEMES: Dict[str, Dict[str, Any]] = {
    "aurora_dark": {
        "label": "🌌 Aurora Dark (Cyber Indigo)",
        "top": (14, 16, 42), "bot": (6, 32, 54), "accent": (34, 211, 238), "badge_bg": (124, 58, 237),
        "backdrop_mode": "orbs", "font_style": "sans",
        "best_for": "AI tools, tech explainers, coding & studio demos",
        "pro_tip": "High-contrast cyan glow pops cleanly on both dark & light YouTube feeds.",
        "swatches": ["#0e102a", "#7c3aed", "#22d3ee"],
    },
    "crimson_impact": {
        "label": "🔥 Crimson Viral Impact",
        "top": (38, 10, 18), "bot": (15, 8, 20), "accent": (251, 191, 36), "badge_bg": (225, 29, 72),
        "backdrop_mode": "orbs", "font_style": "impact",
        "best_for": "Urgent warnings, hot takes, myth-busting & dramatic hooks",
        "pro_tip": "Red + gold triggers instant visual stop-scroll energy.",
        "swatches": ["#260a12", "#e11d48", "#fbbf24"],
    },
    "golden_luxury": {
        "label": "✨ Golden Luxury (Warm Studio)",
        "top": (26, 20, 12), "bot": (10, 10, 14), "accent": (250, 204, 21), "badge_bg": (180, 83, 9),
        "backdrop_mode": "orbs", "font_style": "serif",
        "best_for": "Finance, business podcasts, audiobooks & luxury storytelling",
        "pro_tip": "Warm amber tones communicate authority and premium trust.",
        "swatches": ["#1a140c", "#b45309", "#facc15"],
    },
    "emerald_tech": {
        "label": "🟢 Emerald Tech Pro",
        "top": (6, 30, 26), "bot": (8, 14, 26), "accent": (52, 211, 153), "badge_bg": (5, 150, 105),
        "backdrop_mode": "orbs", "font_style": "condensed",
        "best_for": "Data engineering, ROI tutorials, productivity & finance",
        "pro_tip": "Emerald signals growth, profit & verified engineering craft.",
        "swatches": ["#061e1a", "#059669", "#34d399"],
    },
    "editorial_clean": {
        "label": "🗞️ Editorial Slate Studio",
        "top": (20, 24, 36), "bot": (32, 38, 56), "accent": (244, 114, 182), "badge_bg": (79, 70, 229),
        "backdrop_mode": "orbs", "font_style": "sans",
        "best_for": "Interviews, creator diaries, design & podcast covers",
        "pro_tip": "Balanced slate depth lets uploaded portraits breathe cleanly.",
        "swatches": ["#141824", "#4f46e5", "#f472b6"],
    },
    "split_tone_duel": {
        "label": "⚔️ Split-Tone Duel (VS / Before-After)",
        "top": (10, 32, 88), "bot": (6, 16, 48), "secondary": (115, 16, 26), "secondary_bot": (48, 8, 16),
        "accent": (255, 214, 10), "badge_bg": (239, 68, 68),
        "backdrop_mode": "split_duel", "font_style": "impact",
        "best_for": "A vs B comparisons, Before/After transformations & tool showdowns",
        "pro_tip": "Diagonal cobalt-vs-crimson lightning split instantly signals contrast.",
        "swatches": ["#0a2058", "#ffd60a", "#73101a"],
    },
    "netflix_doc_dark": {
        "label": "🎬 Netflix Documentary Dark",
        "top": (8, 9, 12), "bot": (20, 14, 16), "accent": (229, 9, 20), "badge_bg": (229, 9, 20),
        "text": (248, 248, 248), "sub": (203, 213, 225),
        "backdrop_mode": "doc_noir", "font_style": "serif",
        "best_for": "Deep-dive essays, true crime, history & investigative documentaries",
        "pro_tip": "Desaturates photos slightly with crimson accent bar for Netflix authority.",
        "swatches": ["#08090c", "#e50914", "#f8f8f8"],
    },
    "viral_yellow_shock": {
        "label": "⚡ Viral Yellow-Black Shock (Max CTR)",
        "top": (250, 204, 21), "bot": (234, 155, 6), "accent": (12, 12, 14), "badge_bg": (220, 38, 38),
        "text": (12, 12, 14), "sub": (30, 30, 34), "stroke": None, "light_mode": True,
        "backdrop_mode": "sunburst", "font_style": "impact", "headline_bar": True,
        "best_for": "Challenge videos, bold listicles, viral YouTube & Shorts covers",
        "pro_tip": "Exceeds 10:1 mobile legibility at 120px — impossible to ignore in feeds.",
        "swatches": ["#facc15", "#0c0c0e", "#dc2626"],
    },
    "apple_minimalist": {
        "label": "🍏 Clean Apple Minimalist (Light Keynote)",
        "top": (248, 250, 252), "bot": (226, 232, 240), "accent": (0, 113, 227), "badge_bg": (15, 23, 42),
        "text": (15, 23, 42), "sub": (71, 85, 105), "stroke": None, "light_mode": True,
        "backdrop_mode": "apple_mesh", "font_style": "sans",
        "best_for": "SaaS launches, Apple/hardware reviews, courses & calm minimal brands",
        "pro_tip": "Stands out sharply on dark-mode YouTube feeds with clean editorial poise.",
        "swatches": ["#f8fafc", "#0071e3", "#0f172a"],
    },
    "neon_synthwave": {
        "label": "🌆 Neon Synthwave Grid (Cyber / AI)",
        "top": (14, 6, 36), "bot": (36, 8, 66), "accent": (244, 63, 194), "secondary": (34, 211, 238),
        "badge_bg": (147, 51, 234),
        "backdrop_mode": "synth_grid", "font_style": "condensed",
        "best_for": "AI agents, gaming, synthwave mixes & futuristic coding tutorials",
        "pro_tip": "3D perspective neon horizon grid + glowing sun disc with zero stock art needed.",
        "swatches": ["#0e0624", "#f43fc2", "#22d3ee"],
    },
    "arabic_gold_royal": {
        "label": "👑 Arabic / Gold Royal Luxury",
        "top": (6, 26, 22), "bot": (10, 12, 16), "accent": (218, 178, 86), "secondary": (250, 224, 145),
        "badge_bg": (161, 114, 28), "text": (252, 246, 228), "sub": (218, 198, 152),
        "backdrop_mode": "royal_arabesque", "font_style": "serif",
        "best_for": "Arabic/English storytelling, cultural podcasts, Ramadan/history & executive shows",
        "pro_tip": "Double gold filigree frame + Rub el Hizb geometric star motif in emerald-obsidian.",
        "swatches": ["#061a16", "#dab256", "#fcf6e4"],
    },
}

THUMB_FX_CATALOG: Dict[str, Dict[str, str]] = {
    "subject_pop": {
        "label": "🔥 Subject Contrast & Pop Boost",
        "best_for": "Uploaded portraits, webcam frames & video stills",
        "pro_tip": "Applies Camera-Raw style clarity S-curve + vibrance + razor crispness while protecting text legibility.",
    },
    "vignette_rim_glow": {
        "label": "✨ Vignette + Rim Halo Glow",
        "best_for": "Any thumbnail needing studio spotlight depth",
        "pro_tip": "Darkens corners smoothly and adds a feathered accent rim halo around the right focal zone.",
    },
    "speed_stripes": {
        "label": "⚡ Diagonal Speed Stripes",
        "best_for": "Action, gaming, Shorts & fast-paced creator challenges",
        "pro_tip": "Right-tapered 28° motion lines inject energy without touching left headline clarity.",
    },
    "focus_ring": {
        "label": "🎯 Focus Ring & Pointer Arrow",
        "best_for": "Tutorials, tech reveals, reactions & 'Look Here' CTR hooks",
        "pro_tip": "Adds a glowing dashed target reticle + smooth Bezier arrow pointing straight to the focal subject.",
    },
    "episode_pill": {
        "label": "🏷️ Episode / Part Pill Stamp",
        "best_for": "Podcast episodes, multi-part courses & series playlists",
        "pro_tip": "Placed in the top-right safe zone so YouTube's bottom-right timestamp never covers it!",
    },
    "film_grain": {
        "label": "🎞️ Subtle 35mm Film Grain",
        "best_for": "Documentaries, Kodak Film videos & premium editorial covers",
        "pro_tip": "Luma-weighted analog grain bonds photo & typography together cleanly.",
    },
}


@dataclass(frozen=True)
class ThumbnailResult:
    """Rendered Thumbnail or Podcast Cover Art summary."""

    output_path: str
    width: int
    height: int
    format_type: str
    theme: str
    fx_layers: List[str]
    visual_qc: Dict[str, Any] | None = None


@dataclass(frozen=True)
class ThumbnailQCReport:
    """Autonomous WCAG luminance contrast, safe-zone & CTR quality verification."""

    all_qc_passed: bool
    quality_score: int
    wcag_headline_contrast: float
    wcag_subheadline_contrast: float
    wcag_min_contrast: float
    safe_zone_passed: bool
    safe_zone_violations: List[str]
    word_count: int
    truncated: bool
    iterations: int
    auto_fixes_applied: List[str]
    reasoning_trace: List[str]


def _wcag_rel_lum(rgb: Sequence[float]) -> float:
    def _lin(v: float) -> float:
        s = max(0.0, min(1.0, float(v) / 255.0))
        return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4

    return 0.2126 * _lin(rgb[0]) + 0.7152 * _lin(rgb[1]) + 0.0722 * _lin(rgb[2])


def _wcag_contrast_ratio(fg_rgb: Sequence[float], bg_rgb: Sequence[float]) -> float:
    l1 = _wcag_rel_lum(fg_rgb)
    l2 = _wcag_rel_lum(bg_rgb)
    hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
    return round((hi + 0.05) / (lo + 0.05), 2)


def _measure_box_contrast(bg_arr: np.ndarray, box: tuple[int, int, int, int], fg_rgb: Sequence[float]) -> float:
    h, w = bg_arr.shape[:2]
    x0 = max(0, min(w - 1, int(box[0])))
    y0 = max(0, min(h - 1, int(box[1])))
    x1 = max(x0 + 1, min(w, int(box[2])))
    y1 = max(y0 + 1, min(h, int(box[3])))
    crop = bg_arr[y0:y1, x0:x1]
    if crop.size == 0:
        return 7.0
    mean_rgb = crop.reshape(-1, 3).mean(axis=0)
    # Also check worst-case bright/dark patch (80th percentile for light text, 20th for dark text)
    fg_lum = _wcag_rel_lum(fg_rgb)
    pct = 80 if fg_lum >= 0.4 else 20
    worst_rgb = np.percentile(crop.reshape(-1, 3), pct, axis=0)
    return min(_wcag_contrast_ratio(fg_rgb, mean_rgb), _wcag_contrast_ratio(fg_rgb, worst_rgb))


def _maybe_shape_arabic(text: str) -> str:
    if not any("\u0600" <= c <= "\u06FF" for c in text):
        return text
    try:
        import arabic_reshaper  # type: ignore[import-not-found]
        from bidi.algorithm import get_display  # type: ignore[import-not-found]

        return get_display(arabic_reshaper.reshape(text))
    except Exception:
        return text


def _load_font(
    size: int,
    bold: bool = True,
    style: str = "sans",
    text: str = "",
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    has_arabic = any("\u0600" <= c <= "\u06FF" for c in text)
    if has_arabic:
        candidates = (
            [
                r"C:\Windows\Fonts\tahomabd.ttf", r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\tahoma.ttf",
                "/System/Library/Fonts/Supplemental/Tahoma Bold.ttf", "/System/Library/Fonts/GeezaPro.ttc",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Bold.ttf",
            ]
            if bold
            else [
                r"C:\Windows\Fonts\tahoma.ttf", r"C:\Windows\Fonts\arial.ttf",
                "/System/Library/Fonts/Supplemental/Tahoma.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
            ]
        )
    elif style == "impact" and bold:
        candidates = [
            r"C:\Windows\Fonts\impact.ttf", r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf",
            "/System/Library/Fonts/Supplemental/Impact.ttf", "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
    elif style == "serif":
        candidates = (
            [
                r"C:\Windows\Fonts\georgiab.ttf", r"C:\Windows\Fonts\timesbd.ttf", r"C:\Windows\Fonts\segoeuib.ttf",
                "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
            ]
            if bold
            else [
                r"C:\Windows\Fonts\georgia.ttf", r"C:\Windows\Fonts\segoeui.ttf",
                "/System/Library/Fonts/Supplemental/Georgia.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
            ]
        )
    elif style == "condensed":
        candidates = [
            r"C:\Windows\Fonts\bahnschrift.ttf", r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf",
            "/System/Library/Fonts/Supplemental/Arial Narrow Bold.ttf", "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf",
        ]
    elif style == "mono":
        candidates = [
            r"C:\Windows\Fonts\consolab.ttf", r"C:\Windows\Fonts\segoeuib.ttf",
            "/System/Library/Fonts/Menlo.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        ]
    else:
        candidates = (
            [
                r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf",
                "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            ]
            if bold
            else [
                r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf",
                "/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            ]
        )
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size)
            except OSError:
                continue
    return ImageFont.load_default()


def extract_video_frame(video_path: Path, time_sec: float, out_png: Path) -> Path:
    """Extract a crisp frame from a video file at time_sec via FFmpeg."""
    ffmpeg = get_ffmpeg_exe()
    cmd = [
        ffmpeg, "-hide_banner", "-y", "-loglevel", "error",
        "-ss", f"{max(0.0, time_sec):.2f}", "-i", str(video_path),
        "-frames:v", "1", "-q:v", "2", str(out_png),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not out_png.is_file():
        raise RuntimeError(f"Could not extract frame from video: {proc.stderr[-300:]}")
    return out_png


def _wrap_by_pixels(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_px: int,
    max_lines: int = 3,
) -> List[str]:
    """Wrap logical words first, then apply Arabic reshaping per visual line (fixes RTL vertical reversal!)."""
    _, shaped, _ = _wrap_logical_and_shape(draw, text, font, max_px, max_lines=max_lines)
    return shaped


def _wrap_logical_and_shape(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_px: int,
    max_lines: int = 3,
) -> tuple[List[str], List[str], bool]:
    words = text.strip().split()
    if not words:
        return ["AURA STUDIO"], ["AURA STUDIO"], False
    logical: List[str] = []
    cur = words[0]
    truncated = False
    for idx, w in enumerate(words[1:], 1):
        test = f"{cur} {w}"
        if draw.textlength(_maybe_shape_arabic(test), font=font) <= max_px:
            cur = test
        else:
            logical.append(cur)
            cur = w
            if len(logical) >= max_lines:
                truncated = True
                break
    if len(logical) < max_lines:
        logical.append(cur)
    else:
        truncated = True
    shaped = [_maybe_shape_arabic(ln) for ln in logical[:max_lines]]
    return logical[:max_lines], shaped, truncated


def _make_vector_gradient(width: int, height: int, top_c: tuple[int, int, int], bot_c: tuple[int, int, int]) -> Image.Image:
    t = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    top_arr = np.array(top_c, dtype=np.float32)[None, None, :]
    bot_arr = np.array(bot_c, dtype=np.float32)[None, None, :]
    col = (top_arr * (1.0 - t) + bot_arr * t).astype(np.uint8)
    arr = np.broadcast_to(col, (height, width, 3)).copy()
    return Image.fromarray(arr, mode="RGB")


def _apply_subject_pop(img: Image.Image) -> Image.Image:
    """Photoshop Camera-Raw style local clarity + S-curve + vibrance pop."""
    img = img.filter(ImageFilter.UnsharpMask(radius=14, percent=50, threshold=4))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = 0.5 + 0.5 * np.tanh(1.32 * (arr - 0.5)) / math.tanh(0.66)
    img = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    img = ImageEnhance.Color(img).enhance(1.25)
    return img.filter(ImageFilter.UnsharpMask(radius=2, percent=80, threshold=3))


def _apply_theme_backdrop(
    canvas: Image.Image,
    tcfg: Dict[str, Any],
    *,
    has_photo: bool,
) -> Image.Image:
    width, height = canvas.size
    mode = str(tcfg.get("backdrop_mode", "orbs"))
    ac = tuple(tcfg["accent"])
    badge_bg = tuple(tcfg["badge_bg"])

    if mode == "split_duel":
        xx = np.arange(width, dtype=np.float32)[None, :]
        yy = np.arange(height, dtype=np.float32)[:, None]
        dist = xx - (0.53 * width - 0.22 * (yy - 0.5 * height))
        if not has_photo:
            left_grad = np.asarray(_make_vector_gradient(width, height, tcfg["top"], tcfg["bot"]), dtype=np.float32)
            right_grad = np.asarray(
                _make_vector_gradient(width, height, tcfg.get("secondary", (115, 16, 26)), tcfg.get("secondary_bot", (48, 8, 16))),
                dtype=np.float32,
            )
            blend = np.clip(0.5 + dist / 14.0, 0.0, 1.0)[..., None]
            base = left_grad * (1.0 - blend) + right_grad * blend
        else:
            base = np.asarray(canvas, dtype=np.float32)
            cool = np.array([15.0, 48.0, 120.0], dtype=np.float32)[None, None, :]
            warm = np.array([145.0, 24.0, 36.0], dtype=np.float32)[None, None, :]
            side_tint = np.where(dist[..., None] < 0, cool, warm)
            base = base * 0.78 + side_tint * 0.22
        seam_glow = np.exp(-0.5 * (dist / 10.0) ** 2)[..., None]
        seam_core = np.exp(-0.5 * (dist / 2.2) ** 2)[..., None]
        gold = np.array(ac, dtype=np.float32)[None, None, :]
        out = base + seam_glow * gold * 0.65 + seam_core * 255.0 * 0.85
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

    if mode == "sunburst":
        if not has_photo:
            xx = np.arange(width, dtype=np.float32)[None, :] - 0.72 * width
            yy = np.arange(height, dtype=np.float32)[:, None] - 0.52 * height
            ang = np.arctan2(yy, xx)
            rays = (np.sin(ang * 16.0) > 0.0).astype(np.float32)[..., None]
            arr = np.asarray(canvas, dtype=np.float32)
            arr = arr * (1.0 - 0.11 * rays)
            canvas = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
        return canvas

    if mode == "synth_grid":
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        sec = tuple(tcfg.get("secondary", (34, 211, 238)))
        horizon_y = int(height * 0.62)
        vx = int(width * 0.55)
        # Glowing sliced synth sun on right horizon
        sun_r = int(min(width, height) * 0.20)
        sx, sy = int(width * 0.78), int(horizon_y - sun_r * 0.25)
        od.ellipse([sx - sun_r, sy - sun_r, sx + sun_r, sy + sun_r], fill=(244, 63, 194, 120))
        for cut_i in range(4):
            cy = sy + int(sun_r * (0.15 + cut_i * 0.20))
            od.rectangle([sx - sun_r - 4, cy, sx + sun_r + 4, cy + max(4, cut_i * 3 + 4)], fill=(22, 8, 48, 220))
        # Perspective horizon grid lines
        for i in range(-6, 7):
            bx = int(vx + i * width * 0.18)
            od.line([(vx, horizon_y), (bx, height)], fill=(*ac, 145), width=2)
        for j in range(1, 10):
            gy = int(horizon_y + (height - horizon_y) * ((j / 9.0) ** 2.0))
            od.line([(0, gy), (width, gy)], fill=(*sec, 130), width=2)
        od.line([(0, horizon_y), (width, horizon_y)], fill=(*sec, 220), width=3)
        bloom = overlay.filter(ImageFilter.GaussianBlur(radius=8))
        res = Image.alpha_composite(canvas.convert("RGBA"), bloom)
        return Image.alpha_composite(res, overlay).convert("RGB")

    if mode == "royal_arabesque":
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        # Warm champagne glow + 8-pointed Rub el Hizb Islamic geometric star on right focal zone
        cx, cy = int(width * 0.78), int(height * 0.50)
        r_star = int(min(width, height) * 0.27)
        od.ellipse([cx - r_star * 2, cy - r_star * 2, cx + r_star * 2, cy + r_star * 2], fill=(*ac, 36))
        glow = overlay.filter(ImageFilter.GaussianBlur(radius=54))
        star_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        sd = ImageDraw.Draw(star_layer)
        for angle_deg in (0.0, 45.0):
            pts = []
            for k in range(4):
                rad = math.radians(angle_deg + k * 90.0 + 45.0)
                pts.append((cx + r_star * math.cos(rad), cy + r_star * math.sin(rad)))
            sd.polygon(pts, outline=(*ac, 80), width=3)
            inner_pts = []
            for k in range(4):
                rad = math.radians(angle_deg + k * 90.0 + 45.0)
                inner_pts.append((cx + r_star * 0.72 * math.cos(rad), cy + r_star * 0.72 * math.sin(rad)))
            sd.polygon(inner_pts, outline=(*ac, 55), width=2)
        res = Image.alpha_composite(canvas.convert("RGBA"), glow)
        return Image.alpha_composite(res, star_layer).convert("RGB")

    if mode == "doc_noir":
        if has_photo:
            canvas = ImageEnhance.Color(canvas).enhance(0.62)
            canvas = ImageEnhance.Contrast(canvas).enhance(1.22)
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        matte_h = max(14, int(height * 0.032))
        od.rectangle([0, 0, width, matte_h], fill=(0, 0, 0, 215))
        od.rectangle([0, height - matte_h, width, height], fill=(0, 0, 0, 215))
        od.ellipse([int(width * 0.55), int(height * -0.1), int(width * 1.15), int(height * 0.85)], fill=(*ac, 34))
        return Image.alpha_composite(canvas.convert("RGBA"), overlay.filter(ImageFilter.GaussianBlur(radius=30))).convert("RGB")

    if mode == "apple_mesh":
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        if has_photo:
            # Frosted light scrim on left 62% so dark typography stays Apple-clean
            od.rectangle([0, 0, int(width * 0.64), height], fill=(248, 250, 252, 210))
        else:
            od.ellipse([int(width * 0.55), int(height * -0.15), int(width * 1.15), int(height * 0.75)], fill=(147, 197, 253, 72))
            od.ellipse([int(width * -0.15), int(height * 0.55), int(width * 0.45), int(height * 1.15)], fill=(196, 181, 253, 62))
        return Image.alpha_composite(canvas.convert("RGBA"), overlay.filter(ImageFilter.GaussianBlur(radius=56))).convert("RGB")

    # Default: smooth dual glowing studio orbs
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.ellipse([int(width * 0.58), int(height * -0.15), int(width * 1.15), int(height * 0.72)], fill=(ac[0], ac[1], ac[2], 46))
    od.ellipse([int(width * -0.20), int(height * 0.58), int(width * 0.42), int(height * 1.20)], fill=(badge_bg[0], badge_bg[1], badge_bg[2], 42))
    return Image.alpha_composite(canvas.convert("RGBA"), overlay.filter(ImageFilter.GaussianBlur(radius=48))).convert("RGB")


def _apply_vignette_rim_glow(canvas: Image.Image, accent: tuple[int, int, int], light_mode: bool) -> Image.Image:
    w, h = canvas.size
    arr = np.asarray(canvas, dtype=np.float32)
    xx = (np.arange(w, dtype=np.float32)[None, :] - 0.5 * w) / (0.5 * w)
    yy = (np.arange(h, dtype=np.float32)[:, None] - 0.5 * h) / (0.5 * h)
    r2 = xx * xx + yy * yy
    strength = 0.16 if light_mode else 0.52
    vig = np.clip(1.0 - strength * (r2 ** 1.15) * 0.52, 0.36 if not light_mode else 0.84, 1.0)[..., None]
    arr = arr * vig
    # Feathered rim-light halo around right focal zone
    rx = (np.arange(w, dtype=np.float32)[None, :] - 0.76 * w) / (0.28 * w)
    ry = (np.arange(h, dtype=np.float32)[:, None] - 0.50 * h) / (0.42 * h)
    ring = np.exp(-((np.sqrt(rx * rx + ry * ry) - 0.84) ** 2) / 0.14)[..., None]
    ac_arr = np.array(accent, dtype=np.float32)[None, None, :]
    arr = arr + ring * ac_arr * (0.24 if light_mode else 0.40)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def _apply_speed_stripes(canvas: Image.Image, accent: tuple[int, int, int]) -> Image.Image:
    w, h = canvas.size
    arr = np.asarray(canvas, dtype=np.float32)
    xx = np.arange(w, dtype=np.float32)[None, :]
    yy = np.arange(h, dtype=np.float32)[:, None]
    proj = xx * 0.88 - yy * 0.47
    mask = ((np.sin(proj * 0.095) > 0.78) | (np.sin(proj * 0.042 + 1.2) > 0.88)).astype(np.float32)
    taper = (np.clip((xx / w - 0.35) / 0.65, 0.0, 1.0) ** 1.4) * mask
    alpha = (taper * 0.22)[..., None]
    ac_arr = np.array(accent, dtype=np.float32)[None, None, :]
    out = arr * (1.0 - alpha) + ac_arr * alpha
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


def _apply_focus_ring(canvas: Image.Image, accent: tuple[int, int, int]) -> Image.Image:
    w, h = canvas.size
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    cx, cy = int(w * 0.79), int(h * 0.50)
    r = int(min(w, h) * 0.145)
    # Soft outer glow ring
    glow_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow_layer)
    gd.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(*accent, 175), width=14)
    glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=9))
    # Crisp dashed outer ring + thin white inner ring
    for i in range(12):
        st = i * 30
        ld.arc([cx - r, cy - r, cx + r, cy + r], start=st, end=st + 19, fill=(*accent, 245), width=5)
    r_in = int(r * 0.74)
    ld.ellipse([cx - r_in, cy - r_in, cx + r_in, cy + r_in], outline=(255, 255, 255, 210), width=2)
    # Sweeping curved pointer arrow from headline-right to reticle
    p0 = (int(w * 0.57), int(h * 0.62))
    p1 = (int(w * 0.65), int(h * 0.72))
    p2 = (cx - r - 12, cy + int(r * 0.25))
    pts = []
    for k in range(25):
        t = k / 24.0
        px = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t ** 2 * p2[0]
        py = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t ** 2 * p2[1]
        pts.append((px, py))
    ld.line(pts, fill=(*accent, 245), width=6)
    ex, ey = p2
    ld.polygon([(ex + 10, ey - 2), (ex - 14, ey - 12), (ex - 8, ey + 14)], fill=(*accent, 255))
    res = Image.alpha_composite(canvas.convert("RGBA"), glow_layer)
    return Image.alpha_composite(res, layer).convert("RGB")


def _apply_episode_pill(canvas: Image.Image, accent: tuple[int, int, int], stamp_text: str, pad: int) -> Image.Image:
    w, h = canvas.size
    raw_lbl = (stamp_text.strip().upper()[:16] or "EP. 01")
    label = _maybe_shape_arabic(raw_lbl)
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    f_pill = _load_font(max(22, int(w * 0.021)), bold=True, style="mono", text=raw_lbl)
    bb = ld.textbbox((0, 0), label, font=f_pill)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    pw, ph = tw + 60, th + 26
    x2 = w - pad - 20
    x1 = x2 - pw
    y1 = pad + 20
    y2 = y1 + ph
    ld.rounded_rectangle([x1, y1, x2, y2], radius=999, fill=(10, 14, 26, 224), outline=(*accent, 240), width=2)
    dot_r = 6
    ld.ellipse([x1 + 20 - dot_r, (y1 + y2) // 2 - dot_r, x1 + 20 + dot_r, (y1 + y2) // 2 + dot_r], fill=(239, 68, 68, 255))
    ld.text((x1 + 36, y1 + 11), label, font=f_pill, fill=(248, 250, 252, 255))
    return Image.alpha_composite(canvas.convert("RGBA"), layer).convert("RGB")


def _apply_film_grain(canvas: Image.Image) -> Image.Image:
    arr = np.asarray(canvas, dtype=np.float32)
    rng = np.random.default_rng(2026)
    noise = rng.normal(0.0, 8.0, size=(arr.shape[0], arr.shape[1], 1)).astype(np.float32)
    lum = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]) / 255.0
    mid_w = np.clip(4.0 * lum * (1.0 - lum), 0.15, 1.0)[..., None]
    out = np.clip(arr + noise * mid_w, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def generate_thumbnail(
    output_png_path: str | Path,
    *,
    headline: str = "STUDIO VOICE SECRETS",
    subheadline: str = "Master Broadcast Audio in 1 Click",
    badge: str = "PRO GUIDE",
    format_type: str = "youtube",  # "youtube" (1280x720) | "podcast" (1400x1400) | "shorts" (1080x1920)
    theme: str = "aurora_dark",
    bg_media_path: str | Path | None = None,
    frame_time_sec: float = 1.0,
    fx_layers: Sequence[str] = (),
    stamp_text: str = "",
) -> ThumbnailResult:
    """Generate a high-CTR YouTube thumbnail, Podcast Cover, or Shorts Cover with 12 Themes & 6 Composable FX."""
    sizes = {"youtube": (1280, 720), "podcast": (1400, 1400), "shorts": (1080, 1920)}
    width, height = sizes.get(format_type, (1280, 720))
    kit = load_brand_kit()
    active_fx = [fx for fx in fx_layers if fx in THUMB_FX_CATALOG]

    if theme == "brand_custom":
        tcfg: Dict[str, Any] = {
            "top": (12, 14, 28),
            "bot": (8, 12, 22),
            "accent": hex_to_rgb(kit.accent_hex, (34, 211, 238)),
            "badge_bg": hex_to_rgb(kit.primary_hex, (124, 58, 237)),
            "backdrop_mode": "orbs",
            "font_style": "sans",
        }
    else:
        tcfg = THUMB_THEMES.get(theme, THUMB_THEMES["aurora_dark"])

    light_mode = bool(tcfg.get("light_mode", False))
    ac = tuple(tcfg["accent"])
    badge_bg = tuple(tcfg["badge_bg"])
    text_color = tuple(tcfg.get("text", (255, 255, 255)))
    sub_color = tuple(tcfg.get("sub", (226, 232, 240)))
    stroke_color = tcfg.get("stroke", (8, 12, 22))
    font_style = str(tcfg.get("font_style", "sans"))
    dst = Path(output_png_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)

    # 1. Build background canvas (user photo, extracted video frame, or vectorized theme gradient)
    bg_img: Image.Image | None = None
    has_photo = False
    with tempfile.TemporaryDirectory(prefix="aura_thumb_") as tmp:
        if bg_media_path and Path(bg_media_path).is_file():
            media_p = Path(bg_media_path)
            if media_p.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm"):
                frame_p = Path(tmp) / "frame.png"
                extract_video_frame(media_p, frame_time_sec, frame_p)
                with Image.open(frame_p) as im:
                    raw_bg = im.convert("RGB")
            else:
                with Image.open(media_p) as im:
                    raw_bg = im.convert("RGB")
            src_ratio = raw_bg.width / max(1, raw_bg.height)
            dst_ratio = width / height
            if src_ratio > dst_ratio:
                new_w = int(raw_bg.height * dst_ratio)
                left = (raw_bg.width - new_w) // 2
                raw_bg = raw_bg.crop((left, 0, left + new_w, raw_bg.height))
            else:
                new_h = int(raw_bg.width / dst_ratio)
                top = (raw_bg.height - new_h) // 2
                raw_bg = raw_bg.crop((0, top, raw_bg.width, top + new_h))
            bg_img = raw_bg.resize((width, height), Image.Resampling.LANCZOS)
            has_photo = True
            if "subject_pop" in active_fx:
                bg_img = _apply_subject_pop(bg_img)
                bg_img = ImageEnhance.Brightness(bg_img).enhance(0.74)
                # Left-side smooth readability scrim so text pops while right-side subject stays vivid
                scrim = Image.new("RGBA", (width, height), (0, 0, 0, 0))
                arr_s = np.zeros((height, width, 4), dtype=np.uint8)
                x_grad = np.clip(1.0 - (np.arange(width, dtype=np.float32) / (width * 0.72)), 0.0, 1.0)
                arr_s[..., 3] = (x_grad * 155.0).astype(np.uint8)[None, :]
                scrim = Image.fromarray(arr_s, mode="RGBA")
                bg_img = Image.alpha_composite(bg_img.convert("RGBA"), scrim).convert("RGB")
            else:
                bg_img = ImageEnhance.Contrast(bg_img).enhance(1.15)
                bg_img = ImageEnhance.Brightness(bg_img).enhance(0.58)
                bg_img = bg_img.filter(ImageFilter.GaussianBlur(radius=1.2))

    if bg_img is None:
        bg_img = _make_vector_gradient(width, height, tcfg["top"], tcfg["bot"])

    # 2. Theme-specific geometric backdrop (base reusable across closed-loop WCAG auto-refinement passes!)
    base_canvas = _apply_theme_backdrop(bg_img, tcfg, has_photo=has_photo)

    # 3. Pre-typography FX layers
    if "vignette_rim_glow" in active_fx:
        base_canvas = _apply_vignette_rim_glow(base_canvas, ac, light_mode=light_mode)
    if "speed_stripes" in active_fx:
        base_canvas = _apply_speed_stripes(base_canvas, ac)

    pad = int(min(width, height) * 0.045)
    is_sq = format_type == "podcast"
    is_shorts = format_type == "shorts"
    margin_x = int(width * 0.085)
    head_logical_raw = headline.strip() or kit.channel_name
    sub_logical_raw = subheadline.strip()
    word_count = len(head_logical_raw.split())

    def _render_pass(pass_idx: int) -> tuple[Image.Image, float, float, List[str], bool]:
        canvas_p = base_canvas.copy()
        # Pass 2+: add full readability scrim tailored to light_mode vs dark theme
        if pass_idx >= 2:
            sc_arr = np.zeros((height, width, 4), dtype=np.uint8)
            if light_mode:
                sc_arr[..., :3] = (250, 250, 248)
                x_g = np.clip(1.0 - (np.arange(width, dtype=np.float32) / (width * 1.08)), 0.72, 1.0)
                sc_arr[..., 3] = (x_g * (212.0 if pass_idx == 2 else 236.0)).astype(np.uint8)[None, :]
            else:
                sc_arr[..., :3] = (8, 11, 18)
                x_g = np.clip(1.0 - (np.arange(width, dtype=np.float32) / (width * 1.10)), 0.65, 1.0)
                sc_arr[..., 3] = (x_g * (198.0 if pass_idx == 2 else 228.0)).astype(np.uint8)[None, :]
            canvas_p = Image.alpha_composite(canvas_p.convert("RGBA"), Image.fromarray(sc_arr, mode="RGBA")).convert("RGB")

        draw = ImageDraw.Draw(canvas_p)
        # Outer accent frame
        if tcfg.get("backdrop_mode") == "royal_arabesque":
            draw.rounded_rectangle([pad, pad, width - pad, height - pad], radius=22, outline=ac, width=3)
            draw.rounded_rectangle([pad + 10, pad + 10, width - pad - 10, height - pad - 10], radius=16, outline=ac, width=1)
        elif tcfg.get("backdrop_mode") == "sunburst":
            draw.rounded_rectangle([pad, pad, width - pad, height - pad], radius=16, outline=(12, 12, 14), width=8)
        elif tcfg.get("backdrop_mode") == "apple_mesh":
            draw.rounded_rectangle([pad, pad, width - pad, height - pad], radius=28, outline=(203, 213, 225), width=2)
        else:
            draw.rounded_rectangle([pad, pad, width - pad, height - pad], radius=28, outline=ac, width=3)

        # Snapshot pre-typography pixels for genuine WCAG luminance contrast measurement!
        pre_text_arr = np.asarray(canvas_p, dtype=np.float32)

        y_cursor = int(height * (0.15 if not is_sq else 0.17))
        if is_shorts:
            y_cursor = int(height * 0.17)  # safely below Shorts top overlay bar (0.12H)

        # Badge Pill
        raw_badge = badge.strip().upper()[:28]
        clean_badge = _maybe_shape_arabic(raw_badge)
        if clean_badge:
            f_badge = _load_font(max(24, int(width * 0.025)), bold=True, style="sans", text=raw_badge)
            bb = draw.textbbox((0, 0), clean_badge, font=f_badge)
            bw, bh = bb[2] - bb[0], bb[3] - bb[1]
            draw.rounded_rectangle(
                [margin_x, y_cursor, margin_x + bw + 40, y_cursor + bh + 22],
                radius=999,
                fill=badge_bg,
            )
            draw.text((margin_x + 20, y_cursor + 9), clean_badge, fill=(255, 255, 255), font=f_badge)
            y_cursor += bh + 48

        # High-CTR Headline: wrap logical words FIRST -> shape Arabic per line -> auto-step font down to avoid word loss!
        base_head_size = max(54, int(width * (0.072 if not is_shorts else 0.086)))
        max_text_w = int(width - margin_x * 2 - (120 if "focus_ring" in active_fx else 0))
        if is_shorts:
            max_text_w = min(max_text_w, int(width * 0.74))  # stay left of Shorts right-rail buttons (0.84W)
        chosen_font = _load_font(base_head_size, bold=True, style=font_style, text=head_logical_raw)
        lines: List[str] = []
        truncated = False
        for scale in (1.0, 0.90, 0.80, 0.70, 0.62):
            f_try = _load_font(max(34, int(round(base_head_size * scale))), bold=True, style=font_style, text=head_logical_raw)
            _, shaped_try, trunc_try = _wrap_logical_and_shape(draw, head_logical_raw, f_try, max(300, max_text_w), max_lines=3)
            chosen_font, lines, truncated = f_try, shaped_try, trunc_try
            if not trunc_try:
                break

        head_y_start = y_cursor
        head_contrasts: List[float] = []
        drawn_boxes: List[tuple[str, int, int, int, int]] = []
        force_pill_head = pass_idx >= 3

        for idx, line in enumerate(lines):
            lb = draw.textbbox((0, 0), line, font=chosen_font)
            lw, lh = lb[2] - lb[0], lb[3] - lb[1]
            box = (margin_x, y_cursor, margin_x + lw, y_cursor + lh)
            drawn_boxes.append(("headline", *box))

            if tcfg.get("headline_bar") and has_photo:
                pill_rgb = (250, 204, 21)
                draw.rounded_rectangle([margin_x - 14, y_cursor - 6, margin_x + lw + 18, y_cursor + lh + 14], radius=10, fill=pill_rgb)
                color = (12, 12, 14)
                head_contrasts.append(_wcag_contrast_ratio(color, pill_rgb))
            elif force_pill_head:
                pill_rgb = (250, 250, 248) if light_mode else (10, 12, 18)
                draw.rounded_rectangle([margin_x - 14, y_cursor - 6, margin_x + lw + 18, y_cursor + lh + 12], radius=10, fill=pill_rgb)
                color = (15, 23, 42) if light_mode else (255, 255, 255)
                head_contrasts.append(_wcag_contrast_ratio(color, pill_rgb))
            else:
                color = ac if (idx == len(lines) - 1 and len(lines) > 1 and not light_mode) else text_color
                c_ratio = _measure_box_contrast(pre_text_arr, box, color)
                head_contrasts.append(c_ratio)

            if not light_mode and not force_pill_head:
                draw.text((margin_x + 5, y_cursor + 6), line, fill=(0, 0, 0), font=chosen_font)
            eff_stroke = stroke_color if stroke_color is not None else ((255, 255, 255) if light_mode and pass_idx >= 2 else None)
            if eff_stroke is not None and not (tcfg.get("headline_bar") and has_photo) and not force_pill_head:
                draw.text((margin_x, y_cursor), line, fill=color, font=chosen_font, stroke_width=3, stroke_fill=eff_stroke)
            else:
                draw.text((margin_x, y_cursor), line, fill=color, font=chosen_font)
            y_cursor += lh + 20

        if tcfg.get("backdrop_mode") == "doc_noir":
            draw.rectangle([margin_x - 22, head_y_start + 4, margin_x - 12, y_cursor - 14], fill=ac)

        # Subheadline (logical-first wrap + high-contrast guard!)
        sub_contrasts: List[float] = []
        if sub_logical_raw:
            y_cursor += 12
            f_sub = _load_font(max(24, int(width * 0.028)), bold=False, style="sans", text=sub_logical_raw)
            _, sub_lines, _ = _wrap_logical_and_shape(draw, sub_logical_raw, f_sub, max(300, max_text_w), max_lines=2)
            for sline in sub_lines:
                sb = draw.textbbox((0, 0), sline, font=f_sub)
                sw, sh = sb[2] - sb[0], sb[3] - sb[1]
                sbox = (margin_x, y_cursor, margin_x + sw, y_cursor + sh)
                drawn_boxes.append(("subheadline", *sbox))
                s_col = sub_color
                need_sub_pill = (pass_idx >= 3) or (pass_idx >= 2 and has_photo and tcfg.get("headline_bar"))
                if need_sub_pill:
                    sp_rgb = (250, 250, 248) if light_mode else (10, 12, 18)
                    s_col = (15, 23, 42) if light_mode else (248, 250, 252)
                    draw.rounded_rectangle([margin_x - 10, y_cursor - 4, margin_x + sw + 12, y_cursor + sh + 8], radius=8, fill=sp_rgb)
                    sub_contrasts.append(_wcag_contrast_ratio(s_col, sp_rgb))
                else:
                    sub_contrasts.append(_measure_box_contrast(pre_text_arr, sbox, s_col))
                    if not light_mode:
                        draw.text((margin_x + 2, y_cursor + 2), sline, fill=(0, 0, 0), font=f_sub)
                draw.text((margin_x, y_cursor), sline, fill=s_col, font=f_sub)
                y_cursor += sh + 14

        # Brand Kit footer (safe-zone aware: top-safe on 9:16 Shorts so Shorts bottom captions never cover it!)
        raw_brand = kit.channel_name.upper()[:36]
        shaped_brand = _maybe_shape_arabic(raw_brand)
        f_foot = _load_font(max(18, int(width * 0.017)), bold=True, style="sans", text=raw_brand)
        foot_y = (pad + 26) if is_shorts else (height - pad - 44)
        fb = draw.textbbox((0, 0), shaped_brand, font=f_foot)
        draw.text((margin_x, foot_y), shaped_brand, fill=ac, font=f_foot)
        drawn_boxes.append(("brand_footer", margin_x, foot_y, margin_x + (fb[2] - fb[0]), foot_y + (fb[3] - fb[1])))

        # Safe-Zone Critique
        violations: List[str] = []
        for bname, x0, y0, x1, y1 in drawn_boxes:
            if format_type == "youtube":
                # YouTube bottom-right duration timestamp pill: [0.80W..W, 0.80H..H]
                if x1 > int(width * 0.80) and y1 > int(height * 0.80):
                    violations.append(f"{bname} overlaps YouTube bottom-right timestamp")
            elif is_shorts:
                if y1 > int(height * 0.78):
                    violations.append(f"{bname} enters Shorts bottom caption zone (y>{int(height*0.78)}px)")
                if x1 > int(width * 0.86) and y0 > int(height * 0.35):
                    violations.append(f"{bname} enters Shorts right action rail")

        # Post-typography FX layers
        if "focus_ring" in active_fx:
            canvas_p = _apply_focus_ring(canvas_p, ac)
        if "episode_pill" in active_fx:
            canvas_p = _apply_episode_pill(canvas_p, ac, stamp_text, pad)
        if "film_grain" in active_fx:
            canvas_p = _apply_film_grain(canvas_p)

        h_c = round(min(head_contrasts), 2) if head_contrasts else 7.0
        s_c = round(min(sub_contrasts), 2) if sub_contrasts else h_c
        return canvas_p, h_c, s_c, violations, truncated

    # Closed-loop autonomous WCAG Contrast & Safe-Zone Critic (up to 3 passes)
    auto_fixes: List[str] = []
    trace: List[str] = []
    final_canvas: Image.Image | None = None
    h_con, s_con, min_con = 7.0, 7.0, 7.0
    violations: List[str] = []
    truncated = False
    iters = 1

    for p_idx in (1, 2, 3):
        iters = p_idx
        c_img, h_con, s_con, violations, truncated = _render_pass(p_idx)
        min_con = min(h_con, s_con)
        final_canvas = c_img
        if min_con >= 4.5 and not violations:
            trace.append(
                f"[Thumbnail Visual Critic · Pass {p_idx}] PASS — WCAG Headline {h_con:.1f}:1, Sub {s_con:.1f}:1, Safe-Zone OK."
            )
            break
        if p_idx == 1:
            auto_fixes.append("Boosted directional readability scrim & text stroke")
            trace.append(f"[Thumbnail Visual Critic · Pass 1] Contrast {min_con:.1f}:1 (<4.5:1) -> boosting readability scrim...")
        elif p_idx == 2:
            auto_fixes.append("Applied high-contrast frosted pill backing behind headline/subheadline")
            trace.append(f"[Thumbnail Visual Critic · Pass 2] Contrast {min_con:.1f}:1 (<4.5:1) -> adding high-contrast frosted backing...")

    assert final_canvas is not None
    final_canvas.save(str(dst), format="PNG", optimize=True)

    safe_ok = len(violations) == 0
    all_ok = (min_con >= 4.5) and safe_ok and (not truncated)
    q_sc = 100
    if min_con < 4.5:
        q_sc -= 25
    elif min_con < 7.0:
        q_sc -= 6
    if not safe_ok:
        q_sc -= 20
    if truncated:
        q_sc -= 15
    if word_count > 6:
        q_sc -= 8
    q_sc = max(35, min(100, q_sc))

    qc_rep = ThumbnailQCReport(
        all_qc_passed=all_ok,
        quality_score=q_sc,
        wcag_headline_contrast=h_con,
        wcag_subheadline_contrast=s_con,
        wcag_min_contrast=min_con,
        safe_zone_passed=safe_ok,
        safe_zone_violations=violations,
        word_count=word_count,
        truncated=truncated,
        iterations=iters,
        auto_fixes_applied=auto_fixes,
        reasoning_trace=trace,
    )
    return ThumbnailResult(
        output_path=str(dst),
        width=width,
        height=height,
        format_type=format_type,
        theme=theme,
        fx_layers=active_fx,
        visual_qc=asdict(qc_rep),
    )
