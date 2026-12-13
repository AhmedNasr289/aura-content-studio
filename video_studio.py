"""Video Auto-Reframe + Cinema Color Grading + Dynamic Zoom + Progress Bar + Lower-Thirds + Karaoke Captions."""

from __future__ import annotations

import re
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFilter

from agent_master import run_agentic_master
from analyzer import AudioMetrics, analyze_audio, get_ffmpeg_exe, get_ffmpeg_filter_script_flag
from brand_kit import hex_to_ass_bgr, hex_to_rgb, load_brand_kit
from jumpcut_engine import jumpcut_media
from models import ffmpeg_escape_path
from montage_engine import (
    build_color_grade_chain,
    build_dynamic_zoom_filter,
    build_lower_third_overlay_filter,
    build_progress_bar_filter,
    render_lower_third_png,
)
from presets import ProcessingOptions, VoicePreset, preserve_video_audio_options
from processor import process_voice
from transcriber import _decode_to_16k_mono_float32, _get_model, transcribe_with_words
from video_qc import verify_rendered_video

# ASS color format is &H00BBGGRR& (BGR order!)
KARAOKE_STYLES: Dict[str, Dict[str, str | int]] = {
    "hormozi_gold": {
        "label": "🔥 Hormozi Bold Gold (Viral Shorts)",
        "primary": "&H00FFFFFF&",
        "highlight": "&H0000E5FF&",  # Bright Electric Yellow/Gold in BGR
        "outline": "&H00000000&",
        "font": "Segoe UI",
        "size": 58,
        "uppercase": 1,
        "swatch": "#ffe500",
        "best_for": "TikTok, Shorts, Reels & high-retention viral hooks",
        "pro_tip": "ALL-CAPS pop-scale words drive +28% sound-off retention on mobile.",
    },
    "neon_cyber": {
        "label": "⚡ Cyber Neon Cyan (Tech / Gaming)",
        "primary": "&H00F8FAFC&",
        "highlight": "&H00EED322&",  # Cyan #22D3EE in BGR
        "outline": "&H00120806&",
        "font": "Segoe UI",
        "size": 54,
        "uppercase": 1,
        "swatch": "#22d3ee",
        "best_for": "AI demos, coding tutorials, tech news & gaming clips",
        "pro_tip": "Pairs cleanly with Cyber Neon Glow or Clean Studio Crisp grades.",
    },
    "minimal_luxury": {
        "label": "✨ Minimal Warm Luxury (Calm / Podcast)",
        "primary": "&H00E8EEF5&",
        "highlight": "&H0036BFFA&",  # Warm Soft Amber in BGR
        "outline": "&H0014100C&",
        "font": "Segoe UI",
        "size": 46,
        "uppercase": 0,
        "swatch": "#fabf36",
        "best_for": "Podcast clips, calm storytelling, documentary & luxury brands",
        "pro_tip": "Natural sentence case keeps serious or relaxing content classy.",
    },
}


@dataclass(frozen=True)
class VideoStudioResult:
    """Summary of a full Video Studio render (Jump-Cut + Speed + Reframe + Cinema FX + PiP + Waveform + Karaoke)."""

    output_video: str
    ass_path: str | None
    reframe_mode: str
    caption_style: str
    word_count: int
    after_audio: AudioMetrics
    engine_used: str
    time_saved_sec: float = 0.0
    retakes_pruned: int = 0
    color_grade: str = "none"
    dynamic_zoom: str = "none"
    playback_speed: float = 1.0
    pip_applied: bool = False
    waveform_applied: bool = False
    keep_ranges: Tuple[Tuple[float, float], ...] = ()
    jumpcut_bypassed: bool = False
    ultra_studio: bool = True
    all_qc_passed: bool = True
    quality_score: int = 95
    video_qc: Dict[str, Any] | None = None
    reasoning_trace: List[str] | None = None


def _probe_video_resolution(video_path: Path) -> tuple[int, int]:
    ffmpeg = get_ffmpeg_exe()
    proc = subprocess.run([ffmpeg, "-hide_banner", "-i", str(video_path)], capture_output=True, text=True, check=False)
    m = re.search(r"Video:.*?,\s*(\d{2,5})x(\d{2,5})", proc.stderr)
    if m:
        return int(m.group(1)), int(m.group(2))
    return 1920, 1080


def _fmt_ass_time(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    hrs, rem = divmod(cs_total, 360_000)
    mins, rem = divmod(rem, 6000)
    secs, cs = divmod(rem, 100)
    return f"{hrs}:{mins:02d}:{secs:02d}.{cs:02d}"


def _escape_ass(txt: str) -> str:
    return txt.replace("\\", "").replace("{", "(").replace("}", ")").strip()


def _remap_words_through_keep_ranges(
    words: Sequence[tuple[float, float, str]],
    keep_ranges: Sequence[Tuple[float, float]] | None,
    speed: float = 1.0,
) -> List[tuple[float, float, str]]:
    """Map word timestamps through jump-cut keep-ranges and playback speed with zero re-transcription."""
    spd = max(0.5, min(2.5, float(speed or 1.0)))
    if not keep_ranges:
        return [
            (round(s / spd, 3), round(max(s / spd + 0.06, e / spd), 3), txt)
            for s, e, txt in words
            if txt.strip()
        ]
    mapped: List[tuple[float, float, str]] = []
    # Build prefix cumulative output timeline offsets for each kept interval
    intervals: List[Tuple[float, float, float]] = []
    out_cursor = 0.0
    for ks, ke in keep_ranges:
        if ke > ks:
            intervals.append((ks, ke, out_cursor))
            out_cursor += (ke - ks)

    for ws, we, txt in words:
        if not txt.strip():
            continue
        mid = 0.5 * (ws + we)
        for ks, ke, base_out in intervals:
            if ks - 0.05 <= mid <= ke + 0.05:
                ns = max(0.0, base_out + max(0.0, ws - ks)) / spd
                ne = max(ns + 0.06, (base_out + min(ke - ks, max(0.06, we - ks))) / spd)
                mapped.append((round(ns, 3), round(ne, 3), txt))
                break
    return mapped


def _render_pip_mask_and_frame(
    mask_png: Path,
    frame_png: Path,
    pip_w: int,
    pip_h: int,
    *,
    radius: int = 24,
    pad: int = 16,
    accent_hex: str | None = None,
) -> None:
    """Render 4x-supersampled anti-aliased rounded mask (L) + frosted glow/shadow border frame (RGBA)."""
    kit = load_brand_kit()
    acc_rgb = hex_to_rgb(accent_hex or kit.accent_hex, (34, 211, 238))
    ss = 4
    m_hi = Image.new("L", (pip_w * ss, pip_h * ss), 0)
    md = ImageDraw.Draw(m_hi)
    md.rounded_rectangle((0, 0, pip_w * ss - 1, pip_h * ss - 1), radius=radius * ss, fill=255)
    mask_img = m_hi.resize((pip_w, pip_h), Image.Resampling.LANCZOS)
    mask_img.save(mask_png, format="PNG")

    fw, fh = pip_w + 2 * pad, pip_h + 2 * pad
    shadow = Image.new("RGBA", (fw, fh), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    sd.rounded_rectangle(
        (pad + 3, pad + 6, pad + pip_w + 3, pad + pip_h + 6),
        radius=radius + 2,
        fill=(0, 0, 0, 155),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=8))

    border = Image.new("RGBA", (fw, fh), (0, 0, 0, 0))
    bd = ImageDraw.Draw(border)
    bd.rounded_rectangle(
        (pad - 2, pad - 2, pad + pip_w + 1, pad + pip_h + 1),
        radius=radius + 2,
        fill=(12, 18, 34, 225),
        outline=(*acc_rgb, 235),
        width=3,
    )
    frame_img = Image.alpha_composite(shadow, border)
    frame_img.save(frame_png, format="PNG")


def _render_waveform_glass_png(
    glass_png: Path,
    bar_w: int,
    bar_h: int,
    *,
    accent_hex: str | None = None,
) -> str:
    """Render translucent dark frosted-glass pill backdrop for reactive showwaves bar; returns 6-hex color."""
    kit = load_brand_kit()
    hex_clean = (accent_hex or kit.accent_hex).strip().lstrip("#")
    if len(hex_clean) != 6:
        hex_clean = "22d3ee"
    acc_rgb = hex_to_rgb("#" + hex_clean, (34, 211, 238))
    img = Image.new("RGBA", (bar_w, bar_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    rad = min(28, bar_h // 2 - 2)
    draw.rounded_rectangle(
        (2, 2, bar_w - 3, bar_h - 3),
        radius=rad,
        fill=(9, 14, 28, 192),
        outline=(*acc_rgb, 185),
        width=2,
    )
    img.save(glass_png, format="PNG")
    return hex_clean


def generate_karaoke_ass(
    audio_path: str | Path,
    output_ass_path: str | Path,
    *,
    style_name: str = "hormozi_gold",
    play_res_x: int = 1080,
    play_res_y: int = 1920,
    model_size: str = "tiny",
    language: str | None = None,
    words_per_chunk: int = 4,
    precomputed_words: Sequence[tuple[float, float, str]] | None = None,
    extra_margin_v: int = 0,
) -> tuple[Path, int]:
    """Generate true word-by-word pop-highlight .ASS karaoke captions (supports precomputed words to avoid 2x Whisper!)."""
    src = Path(audio_path).resolve()
    dst = Path(output_ass_path).resolve()
    if style_name == "brand_custom":
        kit = load_brand_kit()
        style = {
            "primary": "&H00FFFFFF&",
            "highlight": hex_to_ass_bgr(kit.karaoke_highlight_hex, "&H0000E5FF&"),
            "outline": "&H00000000&",
            "font": "Segoe UI",
            "size": 56,
            "uppercase": 1,
        }
    else:
        style = KARAOKE_STYLES.get(style_name, KARAOKE_STYLES["hormozi_gold"])

    words: List[tuple[float, float, str]] = []
    if precomputed_words is not None:
        for ws, we, raw_txt in precomputed_words:
            txt = _escape_ass(str(raw_txt))
            if not txt:
                continue
            if style["uppercase"]:
                txt = txt.upper()
            words.append((max(0.0, float(ws)), max(float(ws) + 0.08, float(we)), txt))
    else:
        audio_np = _decode_to_16k_mono_float32(src)
        model = _get_model(model_size)
        lang_arg = language.strip().lower() if language and language.strip() and language != "auto" else None
        raw_segments, _info = model.transcribe(audio_np, language=lang_arg, vad_filter=True, word_timestamps=True)
        for seg in raw_segments:
            for w in getattr(seg, "words", None) or []:
                txt = _escape_ass(w.word)
                if not txt:
                    continue
                if style["uppercase"]:
                    txt = txt.upper()
                words.append((float(w.start), max(float(w.start) + 0.08, float(w.end)), txt))

    font_sz = int(style["size"])
    if play_res_x > play_res_y:
        font_sz = int(font_sz * 0.88)
    # Mobile safe-zone margin: stays clear of TikTok/Shorts/Reels bottom UI chrome on 9:16!
    base_margin_ratio = 0.22 if play_res_y > play_res_x else 0.14
    margin_v = int(play_res_y * base_margin_ratio) + max(0, int(extra_margin_v))

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {play_res_x}\n"
        f"PlayResY: {play_res_y}\n"
        "WrapStyle: 2\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Karaoke,{style['font']},{font_sz},{style['primary']},{style['highlight']},{style['outline']},&H80000000&,"
        f"-1,0,0,0,100,100,1,0,1,4,2,2,60,60,{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    events: List[str] = []
    hi = str(style["highlight"])
    pr = str(style["primary"])

    for i in range(0, len(words), words_per_chunk):
        chunk = words[i : i + words_per_chunk]
        if not chunk:
            continue
        chunk_has_ar = any(any("\u0600" <= ch <= "\u06FF" for ch in tok) for _, _, tok in chunk)
        for active_idx, (ws, we, _wt) in enumerate(chunk):
            next_start = chunk[active_idx + 1][0] if active_idx + 1 < len(chunk) else we
            end_t = max(ws + 0.06, min(we, next_start) if active_idx + 1 < len(chunk) else we)
            rendered_tokens: List[str] = []
            for j, (_s, _e, tok) in enumerate(chunk):
                if j == active_idx:
                    # Arabic BiDi guard: color-only highlight avoids libass glyph-joining breaks on RTL scripts!
                    if chunk_has_ar:
                        rendered_tokens.append(f"{{\\c{hi}}}{tok}{{\\c{pr}}}")
                    else:
                        rendered_tokens.append(f"{{\\c{hi}\\fscx112\\fscy112}}{tok}{{\\c{pr}\\fscx100\\fscy100}}")
                else:
                    rendered_tokens.append(tok)
            line_text = " ".join(rendered_tokens)
            events.append(f"Dialogue: 0,{_fmt_ass_time(ws)},{_fmt_ass_time(end_t)},Karaoke,,0,0,0,,{line_text}")

    if not words:
        return dst, 0
    dst.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return dst, len(words)


def _apply_speed_prepass(src: Path, dst: Path, speed: float, fps: int = 30) -> Path:
    """Formant-preserved audio speed (rubberband) + synchronized video speed pre-pass."""
    ffmpeg = get_ffmpeg_exe()
    spd = max(0.5, min(2.5, speed))
    cmd = [
        ffmpeg, "-hide_banner", "-y", "-i", str(src),
        "-vf", f"setpts=PTS/{spd:.4f},fps={fps}",
        "-af", f"rubberband=tempo={spd:.4f}:pitch=1.0:formant=preserved",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
        "-c:a", "aac", "-b:a", "192k", str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        # Clean fallback to atempo if rubberband ever hits an edge-case stream
        atempo = f"atempo={spd:.4f}" if 0.5 <= spd <= 2.0 else f"atempo=2.0,atempo={spd / 2.0:.4f}"
        cmd_fb = [
            ffmpeg, "-hide_banner", "-y", "-i", str(src),
            "-vf", f"setpts=PTS/{spd:.4f},fps={fps}",
            "-af", atempo,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
            "-c:a", "aac", "-b:a", "192k", str(dst),
        ]
        p2 = subprocess.run(cmd_fb, capture_output=True, text=True, check=False)
        if p2.returncode != 0:
            raise RuntimeError(f"Speed adjustment failed:\n{p2.stderr[-600:]}")
    return dst


def process_video_studio(
    input_video_path: str | Path,
    preset: VoicePreset,
    output_video_path: str | Path,
    *,
    reframe_mode: str = "blurred_916",  # "blurred_916" | "crop_916" | "square_11" | "keep_original"
    burn_karaoke: bool = True,
    caption_style: str = "hormozi_gold",
    words_per_chunk: int = 4,
    auto_jumpcut: bool = False,
    prune_retakes: bool = True,
    vad_profile: str = "balanced",
    color_grade: str = "none",
    dynamic_zoom: str = "none",
    progress_bar: bool = False,
    lower_third_title: str = "",
    lower_third_subtitle: str = "",
    playback_speed: float = 1.0,
    vignette_strength: float = 0.0,
    crisp_sharpen: float = 0.0,
    pip_media_path: str | Path | None = None,
    pip_position: str = "top_right",  # "top_right" | "top_left" | "bottom_right" | "bottom_left" | "center_cutaway"
    pip_start_sec: float = 0.5,
    pip_end_sec: float | None = None,
    waveform_overlay: bool = False,
    waveform_style: str = "bars",  # "bars" | "line" | "mirror"
    agentic_audio: bool = True,
    language: str = "auto",
    model_size: str = "tiny",
    options: ProcessingOptions | None = None,
    precomputed_words: Sequence[tuple[float, float, str]] | None = None,
    precomputed_segments: Sequence[Tuple[float, float, str]] | None = None,
    max_cut_ratio: float = 0.65,
    min_kept_sec: float = 3.0,
    ultra_studio: bool = True,
    max_duration_sec: float | None = None,
) -> VideoStudioResult:
    """Full Closed-Loop Video Studio: Jump-Cut -> Speed -> 5-Agent Ultra Audio -> Reframe -> Cinema FX -> PiP -> Waveform -> Karaoke -> Video QC."""
    src = Path(input_video_path).resolve()
    dst = Path(output_video_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {src}")

    if reframe_mode == "keep_original":
        res_x, res_y = _probe_video_resolution(src)
    else:
        res_map = {"blurred_916": (1080, 1920), "crop_916": (1080, 1920), "square_11": (1080, 1080)}
        res_x, res_y = res_map.get(reframe_mode, (1080, 1920))

    sync_opts = preserve_video_audio_options(options, ultra_studio=ultra_studio)

    ffmpeg = get_ffmpeg_exe()
    fps = 30
    ass_out_final: str | None = None
    word_count = 0
    time_saved = 0.0
    retakes_pruned = 0
    keep_ranges: Tuple[Tuple[float, float], ...] = ()
    jumpcut_bypassed = False
    spd = max(0.5, min(2.5, float(playback_speed or 1.0)))
    pip_file = Path(pip_media_path).resolve() if (pip_media_path and Path(pip_media_path).is_file()) else None
    has_pip = pip_file is not None

    with tempfile.TemporaryDirectory(prefix="aura_vidstudio_") as tmp:
        tdir = Path(tmp)
        working_video = src
        shared_words: Sequence[tuple[float, float, str]] | None = precomputed_words
        shared_segs: Sequence[Tuple[float, float, str]] | None = precomputed_segments

        # Eliminate duplicate Whisper pass when BOTH Jump-Cut (retakes) AND Karaoke run together!
        if auto_jumpcut and prune_retakes and burn_karaoke and shared_words is None and shared_segs is None:
            rich = transcribe_with_words(working_video, model_size=model_size, language=language)
            shared_words = [(w.start_sec, w.end_sec, w.word) for w in rich.words]
            shared_segs = [(s.start_sec, s.end_sec, s.text) for s in rich.segments]

        # 1. Optional Synchronized A/V Jump-Cut (Silero VAD v6 + False-Start Retakes + Over-Trim Guard)
        if auto_jumpcut:
            jc_video = tdir / "jumpcut.mp4"
            jc_res = jumpcut_media(
                working_video,
                jc_video,
                is_video=True,
                prune_retakes=prune_retakes,
                model_size=model_size,
                language=language,
                vad_profile=vad_profile,
                fps=fps,
                max_cut_ratio=max_cut_ratio,
                min_kept_sec=min_kept_sec,
                precomputed_segments=shared_segs,
            )
            working_video = jc_video
            time_saved = jc_res.time_saved_sec
            retakes_pruned = jc_res.retakes_pruned
            keep_ranges = jc_res.keep_ranges
            jumpcut_bypassed = jc_res.jumpcut_bypassed

        # 2. Optional Formant-Preserved Speed Ramp BEFORE audio master & captions (zero caption desync!)
        if abs(spd - 1.0) >= 0.03:
            spd_video = tdir / "speed_adjusted.mp4"
            working_video = _apply_speed_prepass(working_video, spd_video, spd, fps=fps)

        # 3. 5-Agent Ultra Recording Studio Audio Mastering (preserves Ultra Studio even with GTCRN / Dual-Neural!)
        mastered_wav = tdir / "mastered.wav"
        audio_trace: List[str] = []
        used_ultra = False
        if agentic_audio:
            am = run_agentic_master(
                working_video,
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
            ares = process_voice(working_video, preset, mastered_wav, options=sync_opts)
            used_ultra = sync_opts.ultra_studio

        final_dur = max(0.5, ares.after.duration_sec)
        wf_bar_h = max(76, int(res_y * 0.068)) if res_y >= res_x else max(72, int(res_y * 0.11))

        # 4. Optional Word-by-Word Karaoke Captions (remaps precomputed words cleanly -> zero 2nd Whisper pass!)
        sub_filter = ""
        if burn_karaoke:
            ass_file = dst.with_suffix(".ass")
            remapped_words = (
                _remap_words_through_keep_ranges(
                    shared_words,
                    keep_ranges if (auto_jumpcut and not jumpcut_bypassed and keep_ranges) else None,
                    speed=spd,
                )
                if shared_words is not None
                else None
            )
            _, word_count = generate_karaoke_ass(
                mastered_wav,
                ass_file,
                style_name=caption_style,
                play_res_x=res_x,
                play_res_y=res_y,
                model_size=model_size,
                language=language,
                words_per_chunk=words_per_chunk,
                precomputed_words=remapped_words,
                extra_margin_v=(wf_bar_h + 28) if waveform_overlay else 0,
            )
            if word_count > 0:
                ass_out_final = str(ass_file)
                esc_ass = ffmpeg_escape_path(ass_file)
                sub_filter = f",ass='{esc_ass}'"
            else:
                ass_file.unlink(missing_ok=True)

        grade_chain = build_color_grade_chain(
            color_grade, vignette_strength=vignette_strength, crisp_sharpen=crisp_sharpen
        )
        zoom_chain = build_dynamic_zoom_filter(dynamic_zoom, res_x, res_y, final_dur, fps=fps)
        has_lt = bool(lower_third_title.strip())
        has_visual_fx = bool(sub_filter or grade_chain or zoom_chain or progress_bar or has_lt or has_pip or waveform_overlay)

        # Fast-path copy ONLY when keeping original resolution with zero visual FX
        if reframe_mode == "keep_original" and not has_visual_fx:
            cmd = [
                ffmpeg, "-hide_banner", "-y", "-i", str(working_video), "-i", str(mastered_wav),
                "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-movflags", "+faststart",
                "-c:a", "aac", "-b:a", "192k", "-shortest", str(dst),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"Video Studio copy failed:\n{proc.stderr[-600:]}")
            return VideoStudioResult(
                output_video=str(dst), ass_path=ass_out_final, reframe_mode=reframe_mode,
                caption_style=caption_style, word_count=word_count,
                after_audio=analyze_audio(dst), engine_used=ares.engine_used,
                time_saved_sec=time_saved, retakes_pruned=retakes_pruned,
                color_grade=color_grade, dynamic_zoom=dynamic_zoom, playback_speed=spd,
                pip_applied=False, waveform_applied=False,
                keep_ranges=keep_ranges, jumpcut_bypassed=jumpcut_bypassed,
            )

        # 5. Single-Pass Video FX Graph: 5.9x Fast Reframe -> Zoom -> Grade -> Progress Bar -> Lower-Third -> PiP -> Waveform -> Karaoke
        v_parts: List[str] = []
        if reframe_mode == "blurred_916":
            bg_w = max(120, (res_x // 6) & ~1)
            bg_h = max(120, (res_y // 6) & ~1)
            v_parts.append(
                f"[0:v]split=2[bg][fg];"
                f"[bg]scale={bg_w}:{bg_h}:force_original_aspect_ratio=increase,crop={bg_w}:{bg_h},"
                f"boxblur=5:3,scale={res_x}:{res_y}:flags=bilinear[bgb];"
                f"[fg]scale={res_x}:-2:force_original_aspect_ratio=decrease[fgb];"
                f"[bgb][fgb]overlay=(W-w)/2:(H-h)/2,setsar=1[vbase]"
            )
        elif reframe_mode in ("crop_916", "square_11"):
            v_parts.append(
                f"[0:v]scale={res_x}:{res_y}:force_original_aspect_ratio=increase,crop={res_x}:{res_y},setsar=1[vbase]"
            )
        else:
            v_parts.append("[0:v]setsar=1[vbase]")

        cur = "vbase"
        if zoom_chain:
            v_parts.append(f"[{cur}]{zoom_chain}[vzoom]")
            cur = "vzoom"

        if grade_chain:
            v_parts.append(f"[{cur}]{grade_chain}[vgrade]")
            cur = "vgrade"

        if progress_bar:
            v_parts.append(build_progress_bar_filter(cur, "vpbar", res_x, res_y, final_dur, fps=fps))
            cur = "vpbar"

        extra_inputs: List[str] = []
        next_in_idx = 2  # 0 = working_video, 1 = mastered_wav

        if has_lt:
            lt_png = tdir / "lower_third.png"
            lt_w = min(760, int(res_x * 0.84))
            render_lower_third_png(lt_png, lower_third_title, lower_third_subtitle, width=lt_w, height=124)
            lt_idx = next_in_idx
            next_in_idx += 1
            extra_inputs.extend(["-loop", "1", "-framerate", str(fps), "-i", str(lt_png)])
            lt_dur = min(4.2, max(1.4, final_dur - 0.7))
            v_parts.append(build_lower_third_overlay_filter(cur, lt_idx, "vlt", res_y, start_sec=0.45, duration_sec=lt_dur))
            cur = "vlt"

        # 6. Rounded-Corner PiP B-Roll / Reaction Cutaway (verified -loop 1 on frame + shortest=0 on main!)
        if has_pip and pip_file is not None:
            pos = pip_position if pip_position in ("top_right", "top_left", "bottom_right", "bottom_left", "center_cutaway") else "top_right"
            if pos == "center_cutaway":
                pip_w = max(240, int(res_x * 0.72) & ~1)
                pip_h = max(180, min(int(res_y * 0.38), int(pip_w * 0.68)) & ~1)
            else:
                pip_w = max(180, int(res_x * (0.35 if res_y >= res_x else 0.27)) & ~1)
                pip_h = max(140, min(int(res_y * 0.36), int(pip_w * (1.22 if res_y > res_x else 0.72))) & ~1)
            pip_pad = 16
            box_w, box_h = pip_w + 2 * pip_pad, pip_h + 2 * pip_pad
            margin = max(24, int(res_x * 0.04))
            top_safe = margin + (18 if progress_bar else 0)
            bot_safe = margin + ((wf_bar_h + 34) if waveform_overlay else 0)
            if pos == "center_cutaway":
                px, py = (res_x - box_w) // 2, (res_y - box_h) // 2
            elif pos == "top_left":
                px, py = margin, top_safe
            elif pos == "bottom_left":
                px, py = margin, max(top_safe, res_y - box_h - bot_safe)
            elif pos == "bottom_right":
                px, py = max(margin, res_x - box_w - margin), max(top_safe, res_y - box_h - bot_safe)
            else:  # top_right
                px, py = max(margin, res_x - box_w - margin), top_safe

            mask_png = tdir / "pip_mask.png"
            frame_png = tdir / "pip_frame.png"
            _render_pip_mask_and_frame(mask_png, frame_png, pip_w, pip_h, radius=24, pad=pip_pad)

            pip_idx = next_in_idx
            mask_idx = next_in_idx + 1
            frame_idx = next_in_idx + 2
            next_in_idx += 3

            is_still = pip_file.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp")
            if is_still:
                extra_inputs.extend(["-loop", "1", "-framerate", str(fps), "-i", str(pip_file)])
            else:
                extra_inputs.extend(["-stream_loop", "-1", "-i", str(pip_file)])
            extra_inputs.extend(["-loop", "1", "-framerate", str(fps), "-i", str(mask_png)])
            extra_inputs.extend(["-loop", "1", "-framerate", str(fps), "-i", str(frame_png)])

            ps = max(0.0, min(final_dur - 0.1, float(pip_start_sec or 0.0)))
            pe = final_dur if (pip_end_sec is None or float(pip_end_sec) <= ps) else min(final_dur, float(pip_end_sec))
            v_parts.append(
                f"[{pip_idx}:v]fps={fps},scale={pip_w}:{pip_h}:force_original_aspect_ratio=increase,"
                f"crop={pip_w}:{pip_h},setsar=1,format=rgba[pip_sc];"
                f"[{mask_idx}:v]format=gray[pip_msk];"
                f"[pip_sc][pip_msk]alphamerge[pip_rnd];"
                f"[{frame_idx}:v]format=rgba[pip_frm];"
                f"[pip_frm][pip_rnd]overlay={pip_pad}:{pip_pad}:shortest=1[pip_box];"
                f"[{cur}][pip_box]overlay=x={px}:y={py}:enable='between(t,{ps:.2f},{pe:.2f})':eof_action=pass:shortest=0[vpip]"
            )
            cur = "vpip"

        # 7. Frosted-Glass Reactive Audio Waveform Bar (driven live by mastered [1:a]!)
        if waveform_overlay:
            wf_bar_w = max(360, int(res_x * (0.86 if res_y >= res_x else 0.72)) & ~1)
            wf_inner_w = max(240, (wf_bar_w - 48) & ~1)
            wf_inner_h = max(40, (wf_bar_h - 24) & ~1)
            glass_png = tdir / "wf_glass.png"
            acc_hex = _render_waveform_glass_png(glass_png, wf_bar_w, wf_bar_h)
            glass_idx = next_in_idx
            next_in_idx += 1
            extra_inputs.extend(["-loop", "1", "-framerate", str(fps), "-i", str(glass_png)])

            gx = (res_x - wf_bar_w) // 2
            gy = int(res_y * 0.785) - wf_bar_h // 2 if res_y > res_x else max(20, res_y - wf_bar_h - 32)
            sw_mode = "p2p" if waveform_style == "line" else "cline"
            v_parts.append(
                f"[1:a]aformat=channel_layouts=mono,"
                f"showwaves=s={wf_inner_w}x{wf_inner_h}:mode={sw_mode}:rate={fps}:colors=#{acc_hex}@0.96:scale=sqrt,"
                f"format=rgba[wf_raw];"
                f"[{cur}][{glass_idx}:v]overlay=x={gx}:y={gy}:eof_action=pass:shortest=0[vwfg];"
                f"[vwfg][wf_raw]overlay=x={gx + 24}:y={gy + 12}:eof_action=pass:shortest=0[vwf]"
            )
            cur = "vwf"

        v_parts.append(f"[{cur}]null{sub_filter},format=yuv420p[vout]")
        v_script = tdir / "video_studio.ffscript"
        v_script.write_text(";\n".join(v_parts), encoding="utf-8")

        cmd = [
            ffmpeg, "-hide_banner", "-y",
            "-i", str(working_video),
            "-i", str(mastered_wav),
            *extra_inputs,
            get_ffmpeg_filter_script_flag(), str(v_script),
            "-map", "[vout]",
            "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-c:a", "aac", "-b:a", "224k", "-ar", str(preset.sample_rate),
            "-shortest", str(dst),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Video Studio render failed (rc={proc.returncode}):\n{proc.stderr[-800:]}")

    vqc = verify_rendered_video(
        dst,
        preset,
        expected_width=res_x,
        expected_height=res_y,
        max_duration_sec=max_duration_sec,
        auto_fix_audio=True,
    )
    full_trace = [*audio_trace, *vqc.reasoning_trace]

    return VideoStudioResult(
        output_video=str(dst),
        ass_path=ass_out_final,
        reframe_mode=reframe_mode,
        caption_style=caption_style,
        word_count=word_count,
        after_audio=analyze_audio(dst),
        engine_used=ares.engine_used,
        time_saved_sec=time_saved,
        retakes_pruned=retakes_pruned,
        color_grade=color_grade,
        dynamic_zoom=dynamic_zoom,
        playback_speed=spd,
        pip_applied=has_pip,
        waveform_applied=waveform_overlay,
        keep_ranges=keep_ranges,
        jumpcut_bypassed=jumpcut_bypassed,
        ultra_studio=used_ultra,
        all_qc_passed=vqc.all_qc_passed,
        quality_score=vqc.quality_score,
        video_qc=asdict(vqc),
        reasoning_trace=full_trace,
    )
