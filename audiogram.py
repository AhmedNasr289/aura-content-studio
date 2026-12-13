"""Animated Social Audiogram Video Generator (YouTube Shorts, Reels, Square, 16:9)."""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from analyzer import get_ffmpeg_exe
from models import ffmpeg_escape_path

ASPECT_PRESETS = {
    "shorts": (1080, 1920),
    "square": (1080, 1080),
    "youtube": (1920, 1080),
}

THEMES = {
    "cyber_indigo": {
        "top": (12, 16, 36),
        "bottom": (8, 28, 48),
        "accent": (34, 211, 238),
        "wave_colors": "0x22d3ee|0x6366f1",
    },
    "sunset_gold": {
        "top": (32, 14, 24),
        "bottom": (58, 26, 16),
        "accent": (251, 191, 36),
        "wave_colors": "0xfbbf24|0xf43f5e",
    },
    "emerald_noir": {
        "top": (8, 24, 22),
        "bottom": (10, 14, 24),
        "accent": (16, 185, 129),
        "wave_colors": "0x10b981|0x38bdf8",
    },
}


@dataclass(frozen=True)
class AudiogramResult:
    """Output summary of a rendered audiogram MP4 video."""

    output_video: str
    width: int
    height: int
    style: str
    theme: str
    burned_subtitles: bool


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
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
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _render_background(
    width: int,
    height: int,
    *,
    title: str,
    subtitle: str,
    theme_name: str,
    out_png: Path,
) -> None:
    theme = THEMES.get(theme_name, THEMES["cyber_indigo"])
    top_rgb = theme["top"]
    bot_rgb = theme["bottom"]
    accent = theme["accent"]

    img = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(img)

    # Smooth vertical gradient
    for y in range(height):
        t = y / max(1, height - 1)
        r = int(top_rgb[0] + (bot_rgb[0] - top_rgb[0]) * t)
        g = int(top_rgb[1] + (bot_rgb[1] - top_rgb[1]) * t)
        b = int(top_rgb[2] + (bot_rgb[2] - top_rgb[2]) * t)
        draw.line([(0, y), (width, y)], fill=(r, g, b))

    # Subtle framing border & accent bar
    pad = int(min(width, height) * 0.055)
    draw.rounded_rectangle(
        [pad, pad, width - pad, height - pad],
        radius=32,
        outline=(accent[0], accent[1], accent[2]),
        width=2,
    )

    title_size = max(44, int(width * 0.052))
    sub_size = max(26, int(width * 0.028))
    badge_size = max(20, int(width * 0.020))

    f_title = _load_font(title_size, bold=True)
    f_sub = _load_font(sub_size, bold=False)
    f_badge = _load_font(badge_size, bold=True)

    # Top badge
    badge_text = "VOICE STUDIO · MASTERED AUDIO"
    bb = draw.textbbox((0, 0), badge_text, font=f_badge)
    bw = bb[2] - bb[0]
    bx = (width - bw) // 2
    by = int(height * 0.14)
    draw.rounded_rectangle(
        [bx - 22, by - 10, bx + bw + 22, by + (bb[3] - bb[1]) + 14],
        radius=999,
        outline=accent,
        width=2,
    )
    draw.text((bx, by), badge_text, fill=accent, font=f_badge)

    # Main Title (centered, wrapped if long)
    clean_title = (title.strip() or "Voice Studio Clip")[:64]
    tb = draw.textbbox((0, 0), clean_title, font=f_title)
    tx = (width - (tb[2] - tb[0])) // 2
    ty = int(height * 0.24)
    draw.text((tx, ty), clean_title, fill=(241, 245, 249), font=f_title)

    # Subtitle
    if subtitle.strip():
        clean_sub = subtitle.strip()[:90]
        sb = draw.textbbox((0, 0), clean_sub, font=f_sub)
        sx = (width - (sb[2] - sb[0])) // 2
        sy = ty + (tb[3] - tb[1]) + 26
        draw.text((sx, sy), clean_sub, fill=(148, 163, 184), font=f_sub)

    img.save(str(out_png), format="PNG")


def create_audiogram(
    audio_path: str | Path,
    output_video_path: str | Path,
    *,
    title: str = "Voice Studio Master",
    subtitle: str = "Studio AI · Broadcast Mastering",
    aspect: str = "shorts",
    style: str = "waveform",
    theme: str = "cyber_indigo",
    srt_path: str | Path | None = None,
) -> AudiogramResult:
    """Render an animated audiogram MP4 video from an audio track."""
    src = Path(audio_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Audio file not found: {src}")

    dst = Path(output_video_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)

    width, height = ASPECT_PRESETS.get(aspect, ASPECT_PRESETS["shorts"])
    theme_cfg = THEMES.get(theme, THEMES["cyber_indigo"])
    wave_w = int(width * 0.84)
    wave_h = int(height * 0.22)
    wave_y = int(height * 0.50)

    ffmpeg = get_ffmpeg_exe()
    with tempfile.TemporaryDirectory(prefix="voice_studio_ag_") as tmp:
        bg_png = Path(tmp) / "bg.png"
        _render_background(
            width,
            height,
            title=title,
            subtitle=subtitle,
            theme_name=theme,
            out_png=bg_png,
        )

        colors = theme_cfg["wave_colors"]
        if style == "spectrum":
            vis = f"[1:a]showfreqs=s={wave_w}x{wave_h}:mode=bar:ascale=sqrt:fscale=log:colors={colors},format=rgba[vis]"
        else:
            vis = f"[1:a]showwaves=s={wave_w}x{wave_h}:mode=cline:rate=30:colors={colors},format=rgba[vis]"

        burned = False
        sub_filter = ""
        if srt_path and Path(srt_path).is_file() and Path(srt_path).stat().st_size > 10:
            esc_srt = ffmpeg_escape_path(Path(srt_path))
            font_sz = 20 if aspect == "shorts" else 24
            sub_filter = (
                f",subtitles='{esc_srt}':force_style="
                f"'FontName=Segoe UI,FontSize={font_sz},PrimaryColour=&H00FFFFFF,"
                f"OutlineColour=&H00080B12,BorderStyle=1,Outline=2,MarginV=75'"
            )
            burned = True

        filter_complex = (
            f"[0:v]format=rgba[bg];"
            f"{vis};"
            f"[bg][vis]overlay=(W-w)/2:{wave_y}:shortest=1{sub_filter},format=yuv420p[vout]"
        )

        cmd = [
            ffmpeg,
            "-hide_banner",
            "-y",
            "-loop",
            "1",
            "-framerate",
            "30",
            "-i",
            str(bg_png),
            "-i",
            str(src),
            "-filter_complex",
            filter_complex,
            "-map",
            "[vout]",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-tune",
            "stillimage",
            "-crf",
            "21",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(dst),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Audiogram render failed (rc={proc.returncode}):\n{proc.stderr[-800:]}")

    return AudiogramResult(
        output_video=str(dst),
        width=width,
        height=height,
        style=style,
        theme=theme,
        burned_subtitles=burned,
    )
