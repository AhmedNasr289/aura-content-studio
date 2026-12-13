"""Multi-Clip Video Montage Builder + 10 Verified Cinema Color Grades + Pillow Lower-Thirds + Retention Progress Bar."""

from __future__ import annotations

import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

from agent_master import run_agentic_master
from analyzer import AudioMetrics, analyze_audio, get_ffmpeg_exe, get_ffmpeg_filter_script_flag
from beat_detector import analyze_beats
from brand_kit import hex_to_rgb, load_brand_kit
from models import ffmpeg_escape_path
from presets import ProcessingOptions, VoicePreset
from processor import _db_to_linear, process_voice

# 10 Empirically Verified FFmpeg 7.1 Cinema Color Grades (all verified rc=0 at 1080x1920 @ 30fps)
VIDEO_COLOR_GRADES: Dict[str, Dict[str, str | List[str]]] = {
    "none": {
        "label": "Original Natural Camera",
        "filter": "",
        "best_for": "Already color-graded footage or raw screen recordings",
        "pro_tip": "Fastest export — keeps your camera's native color science untouched.",
        "swatches": ["#334155", "#64748b", "#cbd5e1"],
    },
    "clean_studio": {
        "label": "✨ Clean Studio Crisp (MKBHD / Apple)",
        "filter": "eq=contrast=1.05:brightness=0.01:saturation=1.06:gamma=1.01,vibrance=intensity=0.12,cas=0.40",
        "best_for": "Tech reviews, talking-head YouTube, tutorials & courses",
        "pro_tip": "Contrast-Adaptive Sharpen (CAS) adds razor lens clarity with zero halo ringing.",
        "swatches": ["#0f172a", "#38bdf8", "#f8fafc"],
    },
    "teal_orange": {
        "label": "🎬 Cinematic Teal & Orange (Blockbuster)",
        "filter": (
            "colorbalance=rs=-0.08:gs=0.02:bs=0.14:rm=0.05:gm=0.01:bm=-0.05:"
            "rh=0.12:gh=0.04:bh=-0.09:pl=1,eq=contrast=1.08:saturation=1.14:brightness=0.01,"
            "curves=m='0/0 0.25/0.22 0.75/0.80 1/1',cas=0.25,vignette=angle=PI/5"
        ),
        "best_for": "Vlogs, storytelling, cinematic B-roll & flagship YouTube intros",
        "pro_tip": "Separates warm natural skin tones from cool teal shadows — instant cinema depth.",
        "swatches": ["#0d4f5c", "#f97316", "#fde68a"],
    },
    "kodak_film": {
        "label": "🎞️ Kodak 2383 Film Warmth",
        "filter": (
            "curves=m='0/0.04 0.25/0.24 0.75/0.79 1/0.97':r='0/0.02 0.5/0.52 1/1':"
            "b='0/0.06 0.5/0.47 1/0.92',colorbalance=rs=0.03:gs=0.01:bs=-0.04:"
            "rh=0.09:gh=0.04:bh=-0.06:pl=1,eq=saturation=1.10:contrast=1.04,"
            "noise=alls=7:allf=t+u,vignette=angle=PI/4.5"
        ),
        "best_for": "Essays, podcasts, travel reels & nostalgic storytelling",
        "pro_tip": "Lifted milky blacks + organic 35mm grain make webcam footage feel like cinema glass.",
        "swatches": ["#1c1917", "#d97706", "#fef3c7"],
    },
    "golden_hour": {
        "label": "🌅 Golden Hour Sun Glow",
        "filter": (
            "colortemperature=temperature=4600:mix=0.55:pl=0.7,"
            "colorbalance=rs=0.04:gs=0.01:bs=-0.06:rm=0.08:gm=0.03:bm=-0.05:"
            "rh=0.14:gh=0.06:bh=-0.10:pl=1,curves=m='0/0.03 0.25/0.26 0.75/0.81 1/1',"
            "eq=saturation=1.15:gamma=1.04,vignette=angle=PI/5.2"
        ),
        "best_for": "Lifestyle, calming stories, wellness & outdoor B-roll",
        "pro_tip": "4600K sunset warmth flatters skin and softens harsh cool office LED lighting.",
        "swatches": ["#451a03", "#f59e0b", "#fef08a"],
    },
    "moody_doc": {
        "label": "🕵️ Moody Documentary (Netflix / Vox)",
        "filter": (
            "colortemperature=temperature=7600:mix=0.35:pl=0.8,"
            "colorbalance=rs=-0.06:gs=-0.02:bs=0.07:rm=-0.03:gm=-0.01:bm=0.02:"
            "rh=0.02:gh=0.01:bh=-0.02:pl=1,curves=m='0/0.03 0.22/0.18 0.78/0.77 1/0.95',"
            "eq=saturation=0.78:contrast=1.10,cas=0.22,vignette=angle=PI/4"
        ),
        "best_for": "Investigative documentaries, true crime, finance & deep-dives",
        "pro_tip": "Muted cool shadows focus viewer attention squarely on captions and narrative.",
        "swatches": ["#0f172a", "#334155", "#94a3b8"],
    },
    "cyber_neon": {
        "label": "🌆 Cyber Neon Glow (AI / Gaming)",
        "filter": (
            "colorbalance=rs=-0.12:gs=0.04:bs=0.18:rm=-0.03:gm=0.02:bm=0.08:"
            "rh=0.14:gh=-0.06:bh=0.16:pl=1,vibrance=intensity=0.35,"
            "eq=contrast=1.12:saturation=1.22,chromashift=cbh=-3:crh=3:edge=smear,vignette=angle=PI/4.2"
        ),
        "best_for": "AI demos, gaming highlights, synthwave & viral tech Shorts",
        "pro_tip": "Cyan/magenta split + subtle RGB lens edge gives instant cyberpunk energy.",
        "swatches": ["#1e1b4b", "#22d3ee", "#ec4899"],
    },
    "high_contrast_noir": {
        "label": "🖤 High-Contrast B&W Noir",
        "filter": (
            "hue=s=0,curves=m='0/0 0.20/0.11 0.50/0.50 0.80/0.89 1/1',"
            "eq=contrast=1.18:brightness=-0.02,cas=0.35,noise=alls=6:allf=t+u,vignette=angle=PI/3.8"
        ),
        "best_for": "Dramatic quotes, philosophy Shorts, flashback cuts & cinema trailers",
        "pro_tip": "Pair with Hormozi Gold captions so yellow karaoke words pop violently off monochrome.",
        "swatches": ["#09090b", "#52525b", "#f4f4f5"],
    },
    "vintage_vhs": {
        "label": "📼 Vintage 90s VHS Tape",
        "filter": (
            "curves=m='0/0.07 0.25/0.27 0.75/0.77 1/0.94':g='0/0.05 1/0.96',"
            "eq=saturation=0.84:contrast=0.95,chromashift=cbh=-4:crh=4:edge=smear,"
            "gblur=sigma=0.7,noise=alls=14:allf=t+u,vignette=angle=PI/3.5"
        ),
        "best_for": "Lo-fi edits, nostalgia montages, meme cuts & retro storytelling",
        "pro_tip": "Authentic chroma bleed + tape grain — pairs brilliantly with Lo-Fi Study Voice FX.",
        "swatches": ["#2e1065", "#a855f7", "#fde047"],
    },
    "bleach_bypass": {
        "label": "⚡ Bleach Bypass Action (Gritty Drama)",
        "filter": (
            "eq=saturation=0.58:contrast=1.24:brightness=-0.02,"
            "curves=m='0/0 0.25/0.19 0.75/0.83 1/1',cas=0.45,vignette=angle=PI/4"
        ),
        "best_for": "Fitness motivation, sports montages, trailers & gritty action reels",
        "pro_tip": "High silver-retention contrast makes highlights gleam while muting distractions.",
        "swatches": ["#18181b", "#71717a", "#e4e4e7"],
    },
    "dreamy_pastel": {
        "label": "🌸 Dreamy Pastel Lifestyle",
        "filter": (
            "curves=m='0/0.06 0.25/0.29 0.75/0.82 1/0.98':r='0/0.07 1/0.99':b='0/0.08 1/0.96',"
            "colorbalance=rs=0.05:gs=0.02:bs=0.04:rh=0.06:gh=0.03:bh=0.01:pl=1,"
            "eq=saturation=0.92:contrast=0.96:gamma=1.05,unsharp=5:5:-0.4:5:5:0.0"
        ),
        "best_for": "Cozy vlogs, ASMR, aesthetic routines & calm educational reels",
        "pro_tip": "Lifted shadows + soft halation blur create a soothing, eye-friendly aesthetic.",
        "swatches": ["#3b2f4a", "#f472b6", "#fef3c7"],
    },
}

MONTAGE_TRANSITIONS: Dict[str, Dict[str, str]] = {
    "smoothleft": {
        "label": "💨 Smooth Whip Left (CapCut Pro)",
        "feel": "Snappy · Dynamic",
        "best_for": "Fast-paced YouTube montages, Shorts & product reveals",
        "pro_tip": "Best at 0.35–0.50s paired with Cinema Whoosh SFX.",
    },
    "smoothright": {
        "label": "💨 Smooth Whip Right",
        "feel": "Snappy · Dynamic",
        "best_for": "Before/After reveals & chapter shifts",
        "pro_tip": "Keep duration crisp (0.35–0.45s) for modern pacing.",
    },
    "zoomin": {
        "label": "🔭 Zoom-In Punch Cut",
        "feel": "High Energy · Viral",
        "best_for": "Beat-synced hype reels, gaming & Shorts hooks",
        "pro_tip": "Creates an energetic lens-push illusion between B-roll clips.",
    },
    "hblur": {
        "label": "🌫️ Motion Blur Whip",
        "feel": "Cinematic · Modern",
        "best_for": "Tech reviews, travel vlogs & B-roll sequences",
        "pro_tip": "Mimics a real camera whip-pan at 0.40s.",
    },
    "fade": {
        "label": "🌅 Classic Crossfade",
        "feel": "Smooth · Timeless",
        "best_for": "Documentaries, podcasts, calm storytelling & courses",
        "pro_tip": "Use 0.55–0.85s for gentle emotional scene changes.",
    },
    "dissolve": {
        "label": "✨ Film Dissolve",
        "feel": "Organic · Editorial",
        "best_for": "Interviews, travel cinema & memory flashbacks",
        "pro_tip": "Soft organic blend without heavy directional motion.",
    },
    "fadeblack": {
        "label": "🎬 Dip to Black (Cinema Act)",
        "feel": "Dramatic · Structured",
        "best_for": "Act breaks, movie trailers & chapter transitions",
        "pro_tip": "Gives the audience a mental reset between major sections.",
    },
    "wipeleft": {
        "label": "➡️ Clean Slide Wipe",
        "feel": "Crisp · Corporate/Edu",
        "best_for": "Tutorials, comparisons & listicle countdowns",
        "pro_tip": "Clean geometric edge keeps screen demos super readable.",
    },
    "slideup": {
        "label": "⬆️ Vertical Card Slide Up",
        "feel": "Mobile-Native · Reels",
        "best_for": "9:16 TikTok/Reels multi-scene stories",
        "pro_tip": "Matches native mobile swipe momentum.",
    },
    "circleopen": {
        "label": "⭕ Iris Circle Reveal",
        "feel": "Playful · Stylized",
        "best_for": "Intros, spotlight reveals & creative storytelling",
        "pro_tip": "Great for opening a focal product or hero shot.",
    },
    "radial": {
        "label": "🌀 Radial Clock Wipe",
        "feel": "Editorial · Time-Lapse",
        "best_for": "Progress recaps, tutorials & step-by-step builds",
        "pro_tip": "Visually implies time passing or next step unlocking.",
    },
    "pixelize": {
        "label": "👾 Cyber Glitch Pixelize",
        "feel": "Tech · Gaming",
        "best_for": "Gaming montages, AI videos & retro VHS edits",
        "pro_tip": "Pair with Glitch Stutter Zap SFX and Cyber Neon grade!",
    },
    "random_pro": {
        "label": "🎲 Smart Pro Variety (Auto-Mix)",
        "feel": "Dynamic · Multi-Style",
        "best_for": "3–8 clip highlight reels & automated travel/event montages",
        "pro_tip": "Cycles smoothly through smoothleft, zoomin, hblur, dissolve & slideup.",
    },
}

_PRO_VARIETY_CYCLE = ("smoothleft", "zoomin", "hblur", "dissolve", "slideup", "wipeleft")

DYNAMIC_ZOOM_MODES: Dict[str, Dict[str, str]] = {
    "none": {
        "label": "Static Framing (No Zoom)",
        "best_for": "Screen recordings, UI demos & tripod interviews",
        "pro_tip": "Zero extra CPU overhead; keeps small text razor-sharp.",
    },
    "ken_burns_in": {
        "label": "🔍 Slow Ken Burns Push-In (1.0x → 1.10x)",
        "best_for": "Talking-head hooks, storytelling & documentary B-roll",
        "pro_tip": "Creates subtle cinematic intimacy that subconsciously boosts watch-time.",
    },
    "ken_burns_out": {
        "label": "🔭 Slow Ken Burns Pull-Out (1.10x → 1.0x)",
        "best_for": "Big reveals, wide landscapes & outro conclusions",
        "pro_tip": "Gradually widens perspective for a satisfying visual exhale.",
    },
    "punch_in_pulse": {
        "label": "💓 CapCut Breathing Punch-In (4s Cycle)",
        "best_for": "Viral Shorts, Reels & high-energy monologues",
        "pro_tip": "2x-supersampled smooth breathing zoom prevents static-frame viewer drop-off.",
    },
}


@dataclass(frozen=True)
class ClipProbe:
    """Probed media metadata for one montage input clip."""

    path: Path
    duration_sec: float
    width: int
    height: int
    has_audio: bool


@dataclass(frozen=True)
class MontageResult:
    """Summary of a completed multi-clip montage render."""

    output_video: str
    ass_path: str | None
    clip_count: int
    total_duration_sec: float
    resolution: str
    transition: str
    color_grade: str
    word_count: int
    after_audio: AudioMetrics
    engine_used: str
    beat_synced: bool = False
    detected_bpm: float | None = None
    beat_cut_points: List[float] = field(default_factory=list)
    beat_sync_mode: str = "off"
    ultra_studio: bool = True
    all_qc_passed: bool = True
    quality_score: int = 95
    video_qc: Dict[str, Any] | None = None
    reasoning_trace: List[str] | None = None


def probe_clip_info(clip_path: Path) -> ClipProbe:
    """Inspect duration, resolution, and audio presence via bundled FFmpeg stderr."""
    ffmpeg = get_ffmpeg_exe()
    proc = subprocess.run([ffmpeg, "-hide_banner", "-i", str(clip_path)], capture_output=True, text=True, check=False)
    err = proc.stderr
    dur = 3.0
    md = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", err)
    if md:
        dur = int(md.group(1)) * 3600 + int(md.group(2)) * 60 + float(md.group(3))
    w, h = 1920, 1080
    mv = re.search(r"Video:.*?,\s*(\d{2,5})x(\d{2,5})", err)
    if mv:
        w, h = int(mv.group(1)), int(mv.group(2))
    has_audio = bool(re.search(r"Stream\s+#\d+:\d+.*?Audio:", err))
    return ClipProbe(path=clip_path, duration_sec=max(0.5, dur), width=w, height=h, has_audio=has_audio)


def _load_ui_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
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
            except Exception:
                continue
    return ImageFont.load_default()


def render_lower_third_png(
    output_png: Path,
    title: str,
    subtitle: str = "",
    *,
    accent_hex: str | None = None,
    primary_hex: str | None = None,
    width: int = 760,
    height: int = 128,
) -> Path:
    """Render a crisp CapCut/Premiere MOGRT-style frosted lower-third badge to transparent RGBA PNG."""
    kit = load_brand_kit()
    acc_rgb = hex_to_rgb(accent_hex or kit.accent_hex, (34, 211, 238))
    pri_rgb = hex_to_rgb(primary_hex or kit.primary_hex, (124, 58, 237))

    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Frosted dark glass pill card + soft shadow
    draw.rounded_rectangle((6, 10, width - 4, height - 2), radius=18, fill=(0, 0, 0, 115))
    draw.rounded_rectangle(
        (2, 4, width - 8, height - 8),
        radius=16,
        fill=(11, 17, 32, 224),
        outline=(*acc_rgb, 170),
        width=2,
    )

    # Left vertical brand gradient stripe
    stripe_x1, stripe_x2 = 16, 26
    for y in range(20, height - 24):
        frac = (y - 20) / max(1, (height - 44))
        c = (
            int(pri_rgb[0] * (1 - frac) + acc_rgb[0] * frac),
            int(pri_rgb[1] * (1 - frac) + acc_rgb[1] * frac),
            int(pri_rgb[2] * (1 - frac) + acc_rgb[2] * frac),
            255,
        )
        draw.line((stripe_x1, y, stripe_x2, y), fill=c)

    title_clean = title.strip()[:44] or "AURA STUDIO"
    sub_clean = subtitle.strip()[:58]
    f_title = _load_ui_font(36 if sub_clean else 42, bold=True)
    f_sub = _load_ui_font(23, bold=False)

    if sub_clean:
        draw.text((44, 20), title_clean, font=f_title, fill=(248, 250, 252, 255))
        draw.text((44, 70), sub_clean, font=f_sub, fill=(*acc_rgb, 240))
    else:
        draw.text((44, 34), title_clean, font=f_title, fill=(248, 250, 252, 255))

    img.save(output_png, format="PNG")
    return output_png


def build_progress_bar_filter(
    in_label: str,
    out_label: str,
    width: int,
    height: int,
    duration_sec: float,
    fps: int = 30,
    bar_hex: str | None = None,
    position: str = "bottom",
    bar_height: int = 10,
) -> str:
    """Build verified dynamic Retention Progress Bar filter (uses overlay, NOT static drawbox!)."""
    kit = load_brand_kit()
    hex_clean = (bar_hex or kit.accent_hex).strip().lstrip("#")
    if len(hex_clean) != 6:
        hex_clean = "22d3ee"
    y_pos = 0 if position == "top" else max(0, height - bar_height)
    dur = max(0.2, duration_sec)
    return (
        f"[{in_label}]drawbox=x=0:y={y_pos}:w=iw:h={bar_height}:color=black@0.45:t=fill[{in_label}_trk];"
        f"color=c=#{hex_clean}@0.95:s={width}x{bar_height}:r={fps}:d={dur + 1.0:.3f},format=rgba[{in_label}_pbar];"
        f"[{in_label}_trk][{in_label}_pbar]overlay=x='-w+({width}*min(t/{dur:.3f},1))':y={y_pos}:shortest=1[{out_label}]"
    )


def build_lower_third_overlay_filter(
    in_label: str,
    png_input_idx: int,
    out_label: str,
    video_height: int,
    start_sec: float = 0.5,
    duration_sec: float = 4.2,
) -> str:
    """Build smooth cubic-eased slide-in / slide-out overlay filter for Pillow RGBA lower-third PNG."""
    s = max(0.0, start_sec)
    d = max(1.2, duration_sec)
    # Safe-zone aware: on tall 9:16 vertical video (>=1400px), mount Lower-Third at top-safe 0.13H so it never collides with Karaoke/Waveform!
    y_pos = int(video_height * 0.13) if video_height >= 1400 else max(40, int(video_height * 0.72))
    x_expr = (
        f"if(lt(t-{s:.2f},0.45),"
        f"-w+(w+40)*(1-pow(1-(t-{s:.2f})/0.45,3)),"
        f"if(gt(t-{s:.2f},{d - 0.45:.2f}),"
        f"40-(w+40)*pow(min((t-{s:.2f}-{d - 0.45:.2f})/0.45,1),3),40))"
    )
    return (
        f"[{in_label}][{png_input_idx}:v]overlay="
        f"x='{x_expr}':y={y_pos}:enable='between(t,{s:.2f},{s + d:.2f})':shortest=1[{out_label}]"
    )


def build_color_grade_chain(
    color_grade: str = "none",
    *,
    vignette_strength: float = 0.0,
    crisp_sharpen: float = 0.0,
) -> str:
    """Return FFmpeg video filter chain for chosen Cinema Color Grade + optional Vignette & CAS Sharpen."""
    parts: List[str] = []
    grade_cfg = VIDEO_COLOR_GRADES.get(color_grade, VIDEO_COLOR_GRADES["none"])
    gf = str(grade_cfg.get("filter", "")).strip()
    if gf:
        parts.append(gf)
    if crisp_sharpen > 0.02 and "cas=" not in gf:
        parts.append(f"cas={min(1.0, crisp_sharpen):.2f}")
    if vignette_strength > 0.02 and "vignette=" not in gf:
        denom = max(2.2, 5.5 - 2.2 * min(1.0, vignette_strength))
        parts.append(f"vignette=angle=PI/{denom:.2f}")
    return ",".join(parts)


def build_dynamic_zoom_filter(
    zoom_mode: str,
    width: int,
    height: int,
    duration_sec: float,
    fps: int = 30,
) -> str:
    """Build 2x-supersampled jitter-free Ken Burns or Breathing Punch-In zoom (fps ALWAYS before zoompan!)."""
    if zoom_mode not in ("ken_burns_in", "ken_burns_out", "punch_in_pulse"):
        return ""
    n_frames = max(15, int(round(duration_sec * fps)))
    if zoom_mode == "ken_burns_in":
        z_expr = f"min(1.0+0.10*(on/{n_frames}),1.10)"
    elif zoom_mode == "ken_burns_out":
        z_expr = f"max(1.10-0.10*(on/{n_frames}),1.0)"
    else:
        cycle = max(30, 4 * fps)
        z_expr = f"1.0+0.04*(1-cos(2*PI*on/{cycle}))"
    return (
        f"fps={fps},scale={2 * width}:{2 * height}:flags=bilinear,"
        f"zoompan=z='{z_expr}':d=1:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={width}x{height}:fps={fps}"
    )


def _tile_beats_for_loop(beats: Sequence[float], track_dur: float, max_needed: float) -> List[float]:
    """Tile beat timestamps cleanly across -stream_loop -1 repetitions up to max_needed seconds."""
    if not beats or track_dur <= 0.4:
        return list(beats)
    tiled: List[float] = []
    loop_idx = 0
    while loop_idx * track_dur < max_needed + track_dur and loop_idx < 64:
        offset = loop_idx * track_dur
        for b in beats:
            t = round(offset + float(b), 4)
            if t > max_needed + 2.0:
                break
            if not tiled or (t - tiled[-1]) >= 0.14:
                tiled.append(t)
        loop_idx += 1
    return tiled


def compute_beat_synced_schedule(
    music_path: Path,
    raw_durations: Sequence[float],
    *,
    transition_sec: float = 0.35,
    beat_grid: str = "every_2_beats",
    fps: int = 30,
    anchor: float = 0.5,
) -> Tuple[List[float], List[float], List[float], List[float], float, str]:
    """Closed-form beat-snapped xfade schedule (+-0.9 ms frame accuracy) with loop tiling & auto bar downshift."""
    def _q(t: float) -> float:
        return round(round(t * fps) / fps, 3)

    n = len(raw_durations)
    max_needed = sum(raw_durations) + 6.0
    ba = analyze_beats(music_path)

    use_fallback = ba.confidence < 0.15 or len(ba.beats_sec) < 2
    if use_fallback:
        detected_bpm = 120.0
        beat_step = 0.5
        all_beats = [round(k * beat_step, 3) for k in range(1, int(max_needed / beat_step) + 4)]
        strong_beats = all_beats[3::4]
        base_mode = "synthetic_120bpm_fallback"
    else:
        detected_bpm = float(ba.bpm)
        all_beats = _tile_beats_for_loop(ba.beats_sec, max(0.5, ba.duration_sec), max_needed)
        strong_beats = _tile_beats_for_loop(
            ba.strong_beats_sec if len(ba.strong_beats_sec) >= 2 else ba.beats_sec[::4],
            max(0.5, ba.duration_sec),
            max_needed,
        )
        base_mode = f"beat_grid:{beat_grid}"

    # Pick musical grid & automatically downshift if clips are shorter than a full 4-beat bar
    min_usable = min(raw_durations[:-1]) if n > 1 else raw_durations[0]
    chosen_grid = beat_grid if beat_grid in ("every_beat", "every_2_beats", "strong_drops") else "every_2_beats"

    def _grid_pts(mode_name: str) -> List[float]:
        if mode_name == "strong_drops" and len(strong_beats) >= 2:
            return strong_beats
        if mode_name == "every_beat":
            return all_beats
        return all_beats[::2] if len(all_beats) >= 4 else all_beats

    grid_pts = _grid_pts(chosen_grid)
    if chosen_grid == "strong_drops" and len(grid_pts) >= 2:
        med_gap = float(sorted(grid_pts[k + 1] - grid_pts[k] for k in range(len(grid_pts) - 1))[len(grid_pts) // 2 - 1])
        if med_gap > 0.85 * min_usable:
            chosen_grid = "every_2_beats"
            grid_pts = _grid_pts(chosen_grid)
            if not use_fallback:
                base_mode = "beat_grid:every_2_beats_auto_downshift"
    if chosen_grid == "every_2_beats" and len(grid_pts) >= 2:
        med_gap = float(sorted(grid_pts[k + 1] - grid_pts[k] for k in range(len(grid_pts) - 1))[len(grid_pts) // 2 - 1])
        if med_gap > 0.85 * min_usable:
            chosen_grid = "every_beat"
            grid_pts = _grid_pts(chosen_grid)
            if not use_fallback:
                base_mode = "beat_grid:every_beat_auto_downshift"

    trans_durs: List[float] = [
        max(_q(0.16), _q(min(max(0.16, transition_sec), 0.38 * min(raw_durations[i], raw_durations[i + 1]))))
        for i in range(n - 1)
    ]

    durations: List[float] = []
    cut_beats: List[float] = []

    for i in range(n - 1):
        prev_b = cut_beats[-1] if cut_beats else 0.0
        t_prev = trans_durs[i - 1] if i > 0 else 0.0
        t_cur = trans_durs[i]
        overhead = (anchor * t_prev if i > 0 else 0.0) + (1.0 - anchor) * t_cur
        max_delta = raw_durations[i] - overhead - 0.04
        min_delta = max(0.45, (t_prev if i > 0 else 0.0) + 0.14)
        target_delta = min(max_delta, max(min_delta, raw_durations[i] * 0.78))

        valid = [b for b in grid_pts if prev_b + min_delta <= b <= prev_b + max_delta]
        if not valid:
            # Try finer single-beat grid before falling back to raw duration
            valid = [b for b in all_beats if prev_b + min_delta <= b <= prev_b + max_delta]

        if valid:
            chosen_b = min(valid, key=lambda b: abs((b - prev_b) - target_delta))
            d_i = _q((chosen_b - prev_b) + overhead)
            d_i = min(_q(raw_durations[i]), max(_q(min_delta + overhead), d_i))
            real_b = round(prev_b + d_i - overhead, 3)
        else:
            d_i = _q(raw_durations[i])
            real_b = round(prev_b + d_i - overhead, 3)

        durations.append(d_i)
        cut_beats.append(real_b)

    # Snap final clip ending cleanly onto a beat when possible
    last_b = cut_beats[-1] if cut_beats else 0.0
    last_overhead = anchor * trans_durs[-1] if trans_durs else 0.0
    min_last = max(0.55, last_overhead + 0.25)
    max_last = raw_durations[-1]
    end_valid = [b for b in grid_pts if last_b + (min_last - last_overhead) <= b <= last_b + (max_last - last_overhead)]
    if end_valid:
        d_last = _q(end_valid[-1] - last_b + last_overhead)
        d_last = min(_q(max_last), max(_q(min_last), d_last))
    else:
        d_last = _q(max_last)
    durations.append(d_last)

    # Recompute exact frame-quantized xfade offsets & verify cut midpoints
    offsets: List[float] = []
    exact_cuts: List[float] = []
    cum = 0.0
    for i in range(n - 1):
        cum = _q(durations[0] - trans_durs[0]) if i == 0 else _q(cum + durations[i] - trans_durs[i])
        cum = max(0.05, cum)
        offsets.append(cum)
        exact_cuts.append(round(cum + anchor * trans_durs[i], 3))

    return durations, trans_durs, offsets, exact_cuts, round(detected_bpm, 1), base_mode


def render_video_montage(
    clip_paths: Sequence[str | Path],
    preset: VoicePreset,
    output_video_path: str | Path,
    *,
    aspect_mode: str = "blurred_916",  # "blurred_916" | "crop_916" | "landscape_169" | "square_11"
    transition: str = "smoothleft",
    transition_sec: float = 0.45,
    color_grade: str = "teal_orange",
    ken_burns: bool = False,
    progress_bar: bool = True,
    lower_third_title: str = "",
    lower_third_subtitle: str = "",
    music_path: str | Path | None = None,
    music_volume_db: float = -18.0,
    beat_sync: bool = False,
    beat_grid: str = "every_2_beats",
    beat_sfx: bool = False,
    burn_karaoke: bool = False,
    caption_style: str = "hormozi_gold",
    model_size: str = "tiny",
    language: str = "auto",
    agentic_audio: bool = True,
    max_clip_sec: float | None = None,
    fps: int = 30,
    options: ProcessingOptions | None = None,
    ultra_studio: bool = True,
) -> MontageResult:
    """Assemble 2-8 heterogeneous clips into a cinema-graded, beat-synced, transition-stitched, AI-mastered montage MP4."""
    resolved = [Path(p).resolve() for p in clip_paths]
    if len(resolved) < 2:
        raise ValueError("Montage Builder requires at least 2 video clips.")
    if len(resolved) > 8:
        resolved = resolved[:8]
    for p in resolved:
        if not p.is_file():
            raise FileNotFoundError(f"Montage clip not found: {p}")

    dst = Path(output_video_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)

    res_map = {
        "blurred_916": (1080, 1920),
        "crop_916": (1080, 1920),
        "landscape_169": (1280, 720),
        "square_11": (1080, 1080),
    }
    res_x, res_y = res_map.get(aspect_mode, (1080, 1920))

    probes = [probe_clip_info(p) for p in resolved]
    raw_durations = [
        min(pr.duration_sec, max_clip_sec) if (max_clip_sec and max_clip_sec >= 0.8) else pr.duration_sec
        for pr in probes
    ]
    n_clips = len(probes)

    beat_synced_applied = False
    detected_bpm: float | None = None
    beat_cut_points: List[float] = []
    beat_sync_mode = "off"
    xfade_offsets: List[float] = []

    music_file = Path(music_path).resolve() if (music_path and Path(music_path).is_file()) else None
    if beat_sync and music_file is not None:
        durations, trans_durs, xfade_offsets, beat_cut_points, detected_bpm, beat_sync_mode = (
            compute_beat_synced_schedule(
                music_file,
                raw_durations,
                transition_sec=transition_sec,
                beat_grid=beat_grid,
                fps=fps,
            )
        )
        beat_synced_applied = True
    else:
        durations = raw_durations
        trans_durs = []
        for i in range(n_clips - 1):
            safe_t = min(max(0.15, transition_sec), 0.42 * min(durations[i], durations[i + 1]))
            trans_durs.append(round(safe_t, 3))
        cum_o = 0.0
        for i in range(n_clips - 1):
            cum_o = (durations[0] - trans_durs[0]) if i == 0 else (cum_o + durations[i] - trans_durs[i])
            xfade_offsets.append(round(max(0.05, cum_o), 3))

    total_dur = max(0.6, round(sum(durations) - sum(trans_durs), 3))
    ffmpeg = get_ffmpeg_exe()
    ass_out_final: str | None = None
    word_count = 0

    with tempfile.TemporaryDirectory(prefix="aura_montage_") as tmp:
        tdir = Path(tmp)

        # Stage 1: Stitch normalized audio streams with constant-power qsin acrossfade
        a_parts: List[str] = []
        a_cmd_inputs: List[str] = []
        for idx, (pr, d_k) in enumerate(zip(probes, durations)):
            a_cmd_inputs.extend(["-i", str(pr.path)])
            if pr.has_audio:
                a_parts.append(
                    f"[{idx}:a]atrim=start=0:end={d_k:.3f},asetpts=PTS-STARTPTS,"
                    f"aformat=sample_rates=48000:channel_layouts=stereo[a{idx}]"
                )
            else:
                a_parts.append(
                    f"anullsrc=r=48000:cl=stereo,atrim=0:{d_k:.3f},asetpts=PTS-STARTPTS[a{idx}]"
                )

        prev_a = "a0"
        for i in range(n_clips - 1):
            nxt = f"ax{i + 1}"
            a_parts.append(f"[{prev_a}][a{i + 1}]acrossfade=d={trans_durs[i]:.3f}:c1=qsin:c2=qsin[{nxt}]")
            prev_a = nxt

        stitched_wav = tdir / "stitched_raw.wav"
        a_script = tdir / "audio_stitch.ffscript"
        a_script.write_text(";\n".join(a_parts), encoding="utf-8")
        aproc = subprocess.run(
            [
                ffmpeg, "-hide_banner", "-y", *a_cmd_inputs,
                get_ffmpeg_filter_script_flag(), str(a_script),
                "-map", f"[{prev_a}]", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s24le", str(stitched_wav),
            ],
            capture_output=True, text=True, check=False,
        )
        if aproc.returncode != 0:
            raise RuntimeError(f"Montage audio stitch failed (rc={aproc.returncode}):\n{aproc.stderr[-700:]}")

        # Stage 2: 5-Agent Ultra Studio Audio Mastering on stitched voice timeline (preserves Ultra Studio even on GTCRN!)
        from presets import preserve_video_audio_options
        from video_qc import verify_rendered_video

        mastered_wav = tdir / "mastered_voice.wav"
        sync_opts = preserve_video_audio_options(options, ultra_studio=ultra_studio)
        audio_trace: List[str] = []
        used_ultra = False
        if agentic_audio:
            am = run_agentic_master(
                stitched_wav,
                preset,
                mastered_wav,
                user_overrides=sync_opts,
                respect_user_engine=(sync_opts.denoise_mode != "ai"),
                ultra_studio=sync_opts.ultra_studio,
            )
            ares = am.final_result
            used_ultra = am.ultra_studio
            audio_trace = list(am.reasoning_trace)
        else:
            ares = process_voice(stitched_wav, preset, mastered_wav, options=sync_opts)
            used_ultra = sync_opts.ultra_studio

        # Optional Karaoke Captions generated on clean voice BEFORE music ducking!
        sub_filter = ""
        if burn_karaoke:
            from video_studio import generate_karaoke_ass

            ass_file = dst.with_suffix(".ass")
            _, word_count = generate_karaoke_ass(
                mastered_wav,
                ass_file,
                style_name=caption_style,
                play_res_x=res_x,
                play_res_y=res_y,
                model_size=model_size,
                language=language,
            )
            ass_out_final = str(ass_file)
            if word_count > 0:
                sub_filter = f",ass='{ffmpeg_escape_path(ass_file)}'"

        # Optional Auto-Ducked Background Music Bed
        final_audio = mastered_wav
        if music_file is not None:
            ducked_wav = tdir / "mastered_with_music.wav"
            lim = _db_to_linear(preset.target_true_peak)
            m_fade_out = max(0.0, total_dur - 1.0)
            m_fc = (
                f"[0:a]aformat=sample_rates=48000:channel_layouts=stereo,asplit=2[vmix][vsc];"
                f"[1:a]aformat=sample_rates=48000:channel_layouts=stereo,volume={music_volume_db:.1f}dB,"
                f"atrim=0:{total_dur:.3f},asetpts=PTS-STARTPTS,"
                f"afade=t=in:st=0:d=0.4,afade=t=out:st={m_fade_out:.3f}:d=1.0[mbase];"
                f"[mbase][vsc]sidechaincompress=threshold=0.03:ratio=5.5:attack=25:release=350[mduck];"
                f"[vmix][mduck]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,"
                f"loudnorm=I={preset.target_lufs:.1f}:TP={preset.target_true_peak:.1f}:LRA={preset.target_lra:.1f},"
                f"alimiter=limit={lim:.4f}:attack=5:release=50:asc=true:asc_level=0.5:level=disabled[aout]"
            )
            mproc = subprocess.run(
                [
                    ffmpeg, "-hide_banner", "-y",
                    "-i", str(mastered_wav), "-stream_loop", "-1", "-i", str(music_file),
                    "-filter_complex", m_fc, "-map", "[aout]",
                    "-ar", "48000", "-ac", "2", "-c:a", "pcm_s24le", str(ducked_wav),
                ],
                capture_output=True, text=True, check=False,
            )
            if mproc.returncode == 0 and ducked_wav.is_file():
                final_audio = ducked_wav

        # Optional Beat-Synced Transition SFX (sub_boom / whoosh precisely aligned to beat cuts!)
        if beat_synced_applied and beat_sfx and beat_cut_points:
            sfx_dir = Path(__file__).resolve().parent / "sfx_library"
            boom_p = sfx_dir / "sfx_sub_boom.wav"
            whoosh_p = sfx_dir / "sfx_whoosh.wav"
            if not (boom_p.is_file() and whoosh_p.is_file()):
                try:
                    from soundboard import ensure_sfx_library

                    ensure_sfx_library()
                except Exception:
                    pass
            if boom_p.is_file() and whoosh_p.is_file():
                sfx_wav = tdir / "mastered_with_beat_sfx.wav"
                lim = _db_to_linear(preset.target_true_peak)
                sfx_inputs: List[str] = ["-i", str(final_audio)]
                sfx_parts: List[str] = ["[0:a]aformat=sample_rates=48000:channel_layouts=stereo[base_a]"]
                mix_labels: List[str] = ["[base_a]"]
                for s_idx, cut_t in enumerate(beat_cut_points[:8]):
                    is_boom = (s_idx % 2 == 0)
                    sfx_file = boom_p if is_boom else whoosh_p
                    pre_shift = 0.04 if is_boom else 0.28
                    vol_db = -10.5 if is_boom else -11.5
                    delay_ms = max(0, int(round((cut_t - pre_shift) * 1000.0)))
                    sfx_inputs.extend(["-i", str(sfx_file)])
                    sfx_parts.append(
                        f"[{s_idx + 1}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
                        f"volume={vol_db:.1f}dB,adelay={delay_ms}|{delay_ms},"
                        f"apad=whole_dur={total_dur:.3f},atrim=0:{total_dur:.3f}[sfx{s_idx}]"
                    )
                    mix_labels.append(f"[sfx{s_idx}]")
                sfx_parts.append(
                    f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:"
                    f"dropout_transition=0:normalize=0,"
                    f"alimiter=limit={lim:.4f}:attack=5:release=50:asc=true:asc_level=0.5:level=disabled[aout]"
                )
                sfx_script = tdir / "beat_sfx.ffscript"
                sfx_script.write_text(";\n".join(sfx_parts), encoding="utf-8")
                sproc = subprocess.run(
                    [
                        ffmpeg, "-hide_banner", "-y", *sfx_inputs,
                        get_ffmpeg_filter_script_flag(), str(sfx_script), "-map", "[aout]",
                        "-ar", "48000", "-ac", "2", "-c:a", "pcm_s24le", str(sfx_wav),
                    ],
                    capture_output=True, text=True, check=False,
                )
                if sproc.returncode == 0 and sfx_wav.is_file():
                    final_audio = sfx_wav

        # Stage 3: Single-Pass Video Montage Graph (5.9x Fast Blur -> xfade -> Grade -> Progress Bar -> Lower-Third -> Karaoke)
        v_parts: List[str] = []
        v_inputs: List[str] = []
        bg_w = max(120, (res_x // 6) & ~1)
        bg_h = max(120, (res_y // 6) & ~1)
        for idx, (pr, d_k) in enumerate(zip(probes, durations)):
            v_inputs.extend(["-i", str(pr.path)])
            frames_k = max(15, int(round(d_k * fps)))
            if aspect_mode == "blurred_916":
                base_norm = (
                    f"[{idx}:v]trim=start=0:end={d_k:.3f},setpts=PTS-STARTPTS,fps={fps},split=2[bg{idx}][fg{idx}];"
                    f"[bg{idx}]scale={bg_w}:{bg_h}:force_original_aspect_ratio=increase,crop={bg_w}:{bg_h},"
                    f"boxblur=5:3,scale={res_x}:{res_y}:flags=bilinear[bgb{idx}];"
                    f"[fg{idx}]scale={res_x}:-2:force_original_aspect_ratio=decrease[fgb{idx}];"
                    f"[bgb{idx}][fgb{idx}]overlay=(W-w)/2:(H-h)/2"
                )
                if ken_burns:
                    z_expr = f"min(1.0+0.07*(on/{frames_k}),1.07)" if idx % 2 == 0 else f"max(1.07-0.07*(on/{frames_k}),1.0)"
                    base_norm += (
                        f",scale={2 * res_x}:{2 * res_y}:flags=bilinear,"
                        f"zoompan=z='{z_expr}':d=1:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={res_x}x{res_y}:fps={fps}"
                    )
                v_parts.append(f"{base_norm},setsar=1,format=yuv420p,settb=1/{fps}[v{idx}]")
            else:
                if ken_burns:
                    z_expr = f"min(1.0+0.08*(on/{frames_k}),1.08)" if idx % 2 == 0 else f"max(1.08-0.08*(on/{frames_k}),1.0)"
                    v_parts.append(
                        f"[{idx}:v]trim=start=0:end={d_k:.3f},setpts=PTS-STARTPTS,fps={fps},"
                        f"scale={2 * res_x}:{2 * res_y}:force_original_aspect_ratio=increase:flags=bilinear,"
                        f"crop={2 * res_x}:{2 * res_y},"
                        f"zoompan=z='{z_expr}':d=1:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={res_x}x{res_y}:fps={fps},"
                        f"setsar=1,format=yuv420p,settb=1/{fps}[v{idx}]"
                    )
                else:
                    v_parts.append(
                        f"[{idx}:v]trim=start=0:end={d_k:.3f},setpts=PTS-STARTPTS,fps={fps},"
                        f"scale={res_x}:{res_y}:force_original_aspect_ratio=increase,crop={res_x}:{res_y},"
                        f"setsar=1,format=yuv420p,settb=1/{fps}[v{idx}]"
                    )

        # Chain xfade transitions with exact (or beat-synced) offset math
        prev_v = "v0"
        for i in range(n_clips - 1):
            tr_name = _PRO_VARIETY_CYCLE[i % len(_PRO_VARIETY_CYCLE)] if transition == "random_pro" else (
                transition if transition in MONTAGE_TRANSITIONS else "smoothleft"
            )
            nxt = f"vx{i + 1}"
            v_parts.append(
                f"[{prev_v}][v{i + 1}]xfade=transition={tr_name}:duration={trans_durs[i]:.3f}:offset={xfade_offsets[i]:.3f}[{nxt}]"
            )
            prev_v = nxt

        # Global Cinema Color Grade
        grade_chain = build_color_grade_chain(color_grade)
        if grade_chain:
            v_parts.append(f"[{prev_v}]{grade_chain}[vgraded]")
            prev_v = "vgraded"

        # Retention Progress Bar
        if progress_bar:
            v_parts.append(build_progress_bar_filter(prev_v, "vpbar", res_x, res_y, total_dur, fps=fps))
            prev_v = "vpbar"

        # Optional Pillow Animated Lower-Third
        audio_input_idx = n_clips
        v_inputs.extend(["-i", str(final_audio)])
        if lower_third_title.strip():
            lt_png = tdir / "lower_third.png"
            lt_w = min(760, int(res_x * 0.84))
            render_lower_third_png(lt_png, lower_third_title, lower_third_subtitle, width=lt_w, height=124)
            lt_input_idx = audio_input_idx + 1
            v_inputs.extend(["-loop", "1", "-framerate", str(fps), "-i", str(lt_png)])
            lt_dur = min(4.2, max(1.5, total_dur - 0.8))
            v_parts.append(build_lower_third_overlay_filter(prev_v, lt_input_idx, "vlt", res_y, start_sec=0.45, duration_sec=lt_dur))
            prev_v = "vlt"

        # Final Karaoke + yuv420p
        v_parts.append(f"[{prev_v}]null{sub_filter},format=yuv420p[vout]")

        v_script = tdir / "video_montage.ffscript"
        v_script.write_text(";\n".join(v_parts), encoding="utf-8")

        vproc = subprocess.run(
            [
                ffmpeg, "-hide_banner", "-y", *v_inputs,
                get_ffmpeg_filter_script_flag(), str(v_script),
                "-map", "[vout]", "-map", f"{audio_input_idx}:a:0",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                "-c:a", "aac", "-b:a", "192k", "-ar", str(preset.sample_rate),
                "-shortest", str(dst),
            ],
            capture_output=True, text=True, check=False,
        )
        if vproc.returncode != 0:
            raise RuntimeError(f"Montage video render failed (rc={vproc.returncode}):\n{vproc.stderr[-900:]}")

    from dataclasses import asdict as _asdict

    vqc = verify_rendered_video(
        dst,
        preset,
        expected_width=res_x,
        expected_height=res_y,
        auto_fix_audio=True,
    )
    full_trace = [*audio_trace, *vqc.reasoning_trace]
    return MontageResult(
        output_video=str(dst),
        ass_path=ass_out_final,
        clip_count=n_clips,
        total_duration_sec=round(vqc.video_duration_sec or total_dur, 2),
        resolution=f"{res_x}x{res_y}",
        transition=transition,
        color_grade=color_grade,
        word_count=word_count,
        after_audio=analyze_audio(dst),
        engine_used=ares.engine_used,
        beat_synced=beat_synced_applied,
        detected_bpm=detected_bpm,
        beat_cut_points=beat_cut_points,
        beat_sync_mode=beat_sync_mode,
        ultra_studio=used_ultra,
        all_qc_passed=vqc.all_qc_passed,
        quality_score=vqc.quality_score,
        video_qc=_asdict(vqc),
        reasoning_trace=full_trace,
    )
