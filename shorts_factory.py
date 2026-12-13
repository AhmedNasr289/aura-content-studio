"""1-Click Auto-Viral-Shorts Factory: 1 Whisper Pass -> Top N Vertical Karaoke Shorts + 1080x1920 Covers + Upload Pack ZIP."""

from __future__ import annotations

import re
import subprocess
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from analyzer import get_ffmpeg_exe
from beat_detector import analyze_beats
from montage_engine import probe_clip_info
from presets import ProcessingOptions, get_preset
from thumbnail_studio import generate_thumbnail
from transcriber import WordToken, transcribe_with_words
from video_studio import process_video_studio
from viral_clips import rank_viral_clips_from_segments


@dataclass(frozen=True)
class ShortClipArtifact:
    """One finished vertical Short MP4 + matched 1080x1920 cover + upload metadata."""

    rank: int
    title: str
    hook_text: str
    reason: str
    viral_score: int
    source_start_sec: float
    source_end_sec: float
    final_duration_sec: float
    video_filename: str
    video_path: str
    cover_filename: str
    cover_path: str
    ass_filename: str | None
    lufs: float
    word_count: int
    time_saved_sec: float
    jumpcut_bypassed: bool
    all_qc_passed: bool = True
    quality_score: int = 95
    video_qc: Dict[str, Any] | None = None
    cover_qc: Dict[str, Any] | None = None


@dataclass(frozen=True)
class ShortsFactoryResult:
    """Complete Auto-Viral-Shorts Factory batch deliverable."""

    source_filename: str
    language: str
    model_used: str
    clips: List[ShortClipArtifact]
    zip_filename: str
    zip_path: str
    upload_kit_filename: str
    upload_kit_path: str
    total_render_sec: float
    all_qc_passed: bool = True
    quality_score: int = 95
    ultra_studio: bool = True
    reasoning_trace: List[str] | None = None


def slice_video_clip(
    src: Path,
    start_sec: float,
    end_sec: float,
    dst: Path,
    *,
    fps: int = 30,
    has_audio: bool = True,
) -> Path:
    """Frame-accurate CFR video slice (attaches silent 48 kHz track if source is audio-less B-roll!)."""
    ffmpeg = get_ffmpeg_exe()
    s = max(0.0, float(start_sec))
    dur = max(0.6, min(58.0, float(end_sec) - s))
    dst.parent.mkdir(parents=True, exist_ok=True)
    if has_audio:
        cmd = [
            ffmpeg, "-hide_banner", "-y", "-loglevel", "error",
            "-ss", f"{s:.3f}",
            "-i", str(src),
            "-t", f"{dur:.3f}",
            "-vf", f"fps={fps},setsar=1",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            str(dst),
        ]
    else:
        cmd = [
            ffmpeg, "-hide_banner", "-y", "-loglevel", "error",
            "-ss", f"{s:.3f}",
            "-i", str(src),
            "-f", "lavfi", "-i", "anullsrc=channel_layout=mono:sample_rate=48000",
            "-t", f"{dur:.3f}",
            "-map", "0:v:0", "-map", "1:a:0",
            "-vf", f"fps={fps},setsar=1",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            "-shortest", str(dst),
        ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not dst.is_file():
        raise RuntimeError(f"Shorts video slice failed (rc={proc.returncode}): {proc.stderr[-500:]}")
    return dst


def remap_words_for_clip(
    words: Sequence[WordToken],
    clip_start: float,
    clip_end: float,
) -> List[tuple[float, float, str]]:
    """Translate global Whisper word timestamps into clip-local coordinates [0, clip_end - clip_start]."""
    out: List[tuple[float, float, str]] = []
    span = max(0.2, clip_end - clip_start)
    for w in words:
        if w.end_sec <= clip_start or w.start_sec >= clip_end:
            continue
        ls = max(0.0, w.start_sec - clip_start)
        le = min(span, max(ls + 0.06, w.end_sec - clip_start))
        if w.word.strip():
            out.append((round(ls, 3), round(le, 3), w.word.strip()))
    return out


def _distill_short_headline(hook_text: str, rank: int) -> str:
    """Turn raw spoken hook text into a punchy 3-5 word viral Shorts cover headline (never chops Arabic words mid-token!)."""
    clean = re.sub(r"[^\w\s\u0600-\u06FF?!'-]+", " ", hook_text or "").strip()
    tokens = [t for t in clean.split() if len(t) > 1 or t.isdigit()]
    if len(tokens) < 2 or clean.lower().startswith(("spoken highlight", "visual highlight")):
        return f"VIRAL HIGHLIGHT #{rank}"
    is_ar = any("\u0600" <= c <= "\u06FF" for c in clean)
    chosen: List[str] = []
    for tok in tokens[:5]:
        cand = " ".join([*chosen, tok])
        if len(cand) > 46 and chosen:
            break
        chosen.append(tok)
    out = " ".join(chosen)
    return out if is_ar else out.upper()


def run_shorts_factory(
    input_video_path: str | Path,
    output_dir: str | Path,
    *,
    job_prefix: str = "shorts",
    max_clips: int = 3,
    min_clip_sec: float = 12.0,
    max_clip_sec: float = 55.0,
    reframe_mode: str = "blurred_916",
    color_grade: str = "teal_orange",
    dynamic_zoom: str = "punch_in_pulse",
    caption_style: str = "hormozi_gold",
    burn_karaoke: bool = True,
    auto_jumpcut: bool = True,
    progress_bar: bool = True,
    waveform_overlay: bool = False,
    playback_speed: float = 1.0,
    thumb_theme: str = "crimson_impact",
    preset_name: str = "shorts_reels",
    model_size: str = "tiny",
    language: str = "auto",
    agentic_audio: bool = True,
    options: ProcessingOptions | None = None,
    ultra_studio: bool = True,
) -> ShortsFactoryResult:
    """Turn 1 long video into Top 1-3 ready-to-post vertical Karaoke Shorts + 1080x1920 Covers + ZIP Pack (1 Whisper pass!)."""
    t0 = time.perf_counter()
    src = Path(input_video_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Source video not found: {src}")

    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    preset = get_preset(preset_name)
    clip_limit = max(1, min(3, int(max_clips)))

    # Step 1: Probe duration & audio presence + ONE single Whisper pass (safe on audio-less B-roll!)
    src_probe = probe_clip_info(src)
    if src_probe.has_audio:
        rich_tr = transcribe_with_words(src, model_size=model_size, language=language)
        tr_segs = rich_tr.segments
        tr_words = rich_tr.words
        tr_lang = rich_tr.language
        tr_model = rich_tr.model_used
    else:
        tr_segs, tr_words, tr_lang, tr_model = [], [], (language if language != "auto" else "en"), "silent_fallback"

    # Step 2: Sliding-start + NMS viral hook ranking
    ranked = rank_viral_clips_from_segments(
        tr_segs,
        max_clips=clip_limit,
        min_dur=min_clip_sec,
        max_dur=min(56.0, max_clip_sec),
        audio_path=src if src_probe.has_audio else None,
        total_duration_sec=src_probe.duration_sec,
    )
    if not ranked:
        raise RuntimeError("Could not extract any candidate clip window from the source video.")

    artifacts: List[ShortClipArtifact] = []
    pack_files: List[Tuple[Path, str]] = []
    batch_trace: List[str] = [
        f"[Auto-Shorts Factory] Source={src.name} ({src_probe.duration_sec:.1f}s, audio={'yes' if src_probe.has_audio else 'no'}) -> ranked {len(ranked)} viral window(s)."
    ]

    with tempfile.TemporaryDirectory(prefix="aura_shorts_factory_") as tmp:
        tdir = Path(tmp)
        for clip in ranked:
            rank = clip.rank
            slice_mp4 = tdir / f"slice_{rank}.mp4"
            slice_video_clip(src, clip.start_sec, clip.end_sec, slice_mp4, fps=30, has_audio=src_probe.has_audio)

            clip_words = remap_words_for_clip(tr_words, clip.start_sec, clip.end_sec)
            clip_segs: List[Tuple[float, float, str]] = [
                (
                    round(max(0.0, s.start_sec - clip.start_sec), 3),
                    round(min(clip.duration_sec, s.end_sec - clip.start_sec), 3),
                    s.text,
                )
                for s in tr_segs
                if s.end_sec > clip.start_sec and s.start_sec < clip.end_sec
            ]

            short_name = f"{job_prefix}_short_{rank}.mp4"
            short_path = out_root / short_name
            vs_res = process_video_studio(
                slice_mp4,
                preset,
                short_path,
                reframe_mode=reframe_mode,
                burn_karaoke=burn_karaoke and src_probe.has_audio,
                caption_style=caption_style,
                auto_jumpcut=auto_jumpcut and src_probe.has_audio,
                prune_retakes=True,
                vad_profile="tight",
                color_grade=color_grade,
                dynamic_zoom=dynamic_zoom,
                progress_bar=progress_bar,
                waveform_overlay=waveform_overlay,
                playback_speed=playback_speed,
                agentic_audio=agentic_audio and src_probe.has_audio,
                language=language,
                model_size=model_size,
                options=options,
                precomputed_words=clip_words,
                precomputed_segments=clip_segs,
                ultra_studio=bool(ultra_studio and src_probe.has_audio),
                max_duration_sec=59.5,
            )

            # Pick peak-energy visual frame with graceful fallback so bad GOP never aborts batch!
            try:
                peak_sec = analyze_beats(slice_mp4).peak_energy_sec if src_probe.has_audio else 0.5
            except Exception:
                peak_sec = round(min(1.0, clip.duration_sec * 0.35), 2)

            headline = _distill_short_headline(clip.hook_text, rank)
            sub_line = f"{clip.reason.title()[:48]}"
            cover_name = f"{job_prefix}_short_{rank}_cover.png"
            cover_path = out_root / cover_name
            try:
                th_res = generate_thumbnail(
                    cover_path,
                    headline=headline,
                    subheadline=sub_line,
                    badge=f"SHORT #{rank}",
                    format_type="shorts",
                    theme=thumb_theme,
                    bg_media_path=slice_mp4,
                    frame_time_sec=peak_sec,
                    fx_layers=("subject_pop", "vignette_rim_glow"),
                )
            except Exception:
                th_res = generate_thumbnail(
                    cover_path,
                    headline=headline,
                    subheadline=sub_line,
                    badge=f"SHORT #{rank}",
                    format_type="shorts",
                    theme=thumb_theme,
                    bg_media_path=None,
                    fx_layers=("vignette_rim_glow",),
                )

            ass_name = Path(vs_res.ass_path).name if (vs_res.word_count > 0 and vs_res.ass_path and Path(vs_res.ass_path).is_file()) else None
            c_qc = th_res.visual_qc or {}
            clip_ok = bool(vs_res.all_qc_passed and c_qc.get("all_qc_passed", True))
            clip_score = int(round(0.65 * vs_res.quality_score + 0.35 * int(c_qc.get("quality_score", 95))))
            batch_trace.append(
                f"[Short #{rank} QC] Video={vs_res.quality_score}/100 ({'PASS' if vs_res.all_qc_passed else 'WARN'}) | "
                f"Cover WCAG={c_qc.get('wcag_min_contrast', 7.0)}:1 ({'PASS' if c_qc.get('all_qc_passed', True) else 'WARN'})"
            )
            art = ShortClipArtifact(
                rank=rank,
                title=headline,
                hook_text=clip.hook_text,
                reason=clip.reason,
                viral_score=clip.score,
                source_start_sec=clip.start_sec,
                source_end_sec=clip.end_sec,
                final_duration_sec=round(vs_res.after_audio.duration_sec, 2),
                video_filename=short_name,
                video_path=str(short_path),
                cover_filename=cover_name,
                cover_path=str(cover_path),
                ass_filename=ass_name,
                lufs=round(vs_res.after_audio.integrated_lufs, 1),
                word_count=vs_res.word_count,
                time_saved_sec=round(vs_res.time_saved_sec, 2),
                jumpcut_bypassed=vs_res.jumpcut_bypassed,
                all_qc_passed=clip_ok,
                quality_score=clip_score,
                video_qc=vs_res.video_qc,
                cover_qc=c_qc,
            )
            artifacts.append(art)
            pack_files.append((short_path, f"shorts/{short_name}"))
            pack_files.append((cover_path, f"covers/{cover_name}"))
            if ass_name and vs_res.ass_path:
                pack_files.append((Path(vs_res.ass_path), f"captions/{ass_name}"))

    # Step 3: Build Ready-to-Publish Upload Kit Markdown + Pack Everything into a single ZIP!
    kit_lines = [
        f"# AURA Auto-Viral-Shorts Upload Kit — {src.name}",
        "",
        f"- **Language Detected:** `{tr_lang}` (Whisper `{tr_model}`, single-pass word-aligned)",
        f"- **Shorts Generated:** {len(artifacts)} | **Target Loudness:** `{preset.target_lufs} LUFS` (`{preset.name}`)",
        "",
        "| Rank | Title | Source Window | Final Len | Viral Score | QC Score | Loudness | Video | Cover |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for a in artifacts:
        kit_lines.append(
            f"| #{a.rank} | {a.title} | {a.source_start_sec:.1f}s–{a.source_end_sec:.1f}s | "
            f"{a.final_duration_sec:.1f}s | **{a.viral_score}/100** | **{a.quality_score}/100** | {a.lufs} LUFS | "
            f"`{a.video_filename}` | `{a.cover_filename}` |"
        )
    kit_lines.append("")
    for a in artifacts:
        kit_lines.extend([
            f"## Short #{a.rank} — {a.title}",
            f"- **Why It Hooks:** {a.reason} (Score: {a.viral_score}/100)",
            f"- **Spoken Hook:** {a.hook_text}",
            f"- **Suggested Caption:** {a.title} — Watch till the end! #shorts #reels #creator",
            "",
        ])

    kit_name = f"{job_prefix}_shorts_upload_kit.md"
    kit_path = out_root / kit_name
    kit_path.write_text("\n".join(kit_lines), encoding="utf-8")
    pack_files.append((kit_path, "shorts_upload_kit.md"))

    zip_name = f"{job_prefix}_viral_shorts_pack.zip"
    zip_path = out_root / zip_name
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fpath, arc in pack_files:
            if fpath.is_file():
                zf.write(fpath, arcname=arc)

    batch_ok = all(a.all_qc_passed for a in artifacts) if artifacts else False
    batch_score = int(round(sum(a.quality_score for a in artifacts) / max(1, len(artifacts))))
    return ShortsFactoryResult(
        source_filename=src.name,
        language=tr_lang,
        model_used=tr_model,
        clips=artifacts,
        zip_filename=zip_name,
        zip_path=str(zip_path),
        upload_kit_filename=kit_name,
        upload_kit_path=str(kit_path),
        total_render_sec=round(time.perf_counter() - t0, 2),
        all_qc_passed=batch_ok,
        quality_score=batch_score,
        ultra_studio=src_probe.has_audio,
        reasoning_trace=batch_trace,
    )
