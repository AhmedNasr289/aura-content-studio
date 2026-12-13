"""Lossless video audio replacement (-c:v copy) and watch-folder automation."""

from __future__ import annotations

import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List

from analyzer import AudioMetrics, QCCheck, analyze_audio, get_ffmpeg_exe
from presets import ProcessingOptions, VoicePreset
from processor import SUPPORTED_EXTENSIONS, ProcessResult, process_voice

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm"}


@dataclass(frozen=True)
class VideoRemuxResult:
    """Result of replacing a video's audio track with studio-mastered voice."""

    input_video: str
    output_video: str
    preset_name: str
    engine_used: str
    stages_applied: List[str]
    before: AudioMetrics
    after: AudioMetrics
    qc_checks: List[QCCheck]


def remux_video_with_mastered_audio(
    video_path: str | Path,
    preset: VoicePreset,
    output_video_path: str | Path | None = None,
    *,
    options: ProcessingOptions | None = None,
) -> VideoRemuxResult:
    """Extract voice from video, master with Studio Hybrid AI, and remux losslessly (-c:v copy)."""
    src = Path(video_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {src}")

    if output_video_path is None:
        ext = src.suffix.lower() if src.suffix.lower() in (".mp4", ".mkv", ".mov") else ".mp4"
        dst = src.with_name(f"{src.stem}_{preset.name}_mastered{ext}")
    else:
        dst = Path(output_video_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)

    # Never trim silence when remuxing video (keeps exact A/V sync!)
    base_opts = options or ProcessingOptions()
    sync_opts = ProcessingOptions(
        denoise_mode=base_opts.denoise_mode,
        ai_mix=base_opts.ai_mix,
        denoise_nr=base_opts.denoise_nr,
        tone=base_opts.tone,
        creative_fx=base_opts.creative_fx,
        pitch_semitones=base_opts.pitch_semitones,
        speed=1.0,
        repair=base_opts.repair,
        dereverb=base_opts.dereverb,
        multiband=base_opts.multiband,
        trim_silence=False,
        trim_start=base_opts.trim_start,
        trim_end=base_opts.trim_end,
        debreath=base_opts.debreath,
        dynamic_resonance_tamer=base_opts.dynamic_resonance_tamer,
        analog_sheen=base_opts.analog_sheen,
        reference_profile=base_opts.reference_profile,
        reference_match_strength=base_opts.reference_match_strength,
    )

    ffmpeg = get_ffmpeg_exe()
    with tempfile.TemporaryDirectory(prefix="voice_studio_remux_") as tmp:
        mastered_wav = Path(tmp) / "mastered.wav"
        audio_res = process_voice(src, preset, mastered_wav, options=sync_opts)

        trim_args: List[str] = []
        if sync_opts.trim_start is not None and sync_opts.trim_start > 0:
            trim_args.extend(["-ss", f"{sync_opts.trim_start:.3f}"])
        if sync_opts.trim_end is not None and sync_opts.trim_end > 0:
            if sync_opts.trim_start is None or sync_opts.trim_end > sync_opts.trim_start:
                trim_args.extend(["-to", f"{sync_opts.trim_end:.3f}"])

        cmd = [
            ffmpeg,
            "-hide_banner",
            "-y",
            *trim_args,
            "-i",
            str(src),
            "-i",
            str(mastered_wav),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            str(preset.sample_rate),
            "-shortest",
            str(dst),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Video remux failed (rc={proc.returncode}):\n{proc.stderr[-800:]}")

    stages = [*audio_res.stages_applied, "Lossless Video Remux (-c:v copy)"]
    after_video = analyze_audio(dst)
    return VideoRemuxResult(
        input_video=str(src),
        output_video=str(dst),
        preset_name=preset.name,
        engine_used=audio_res.engine_used,
        stages_applied=stages,
        before=audio_res.before,
        after=after_video,
        qc_checks=audio_res.qc_checks,
    )


def watch_folder_once(
    inbox_dir: str | Path,
    outbox_dir: str | Path,
    preset: VoicePreset,
    *,
    options: ProcessingOptions | None = None,
    remux_videos: bool = True,
) -> List[ProcessResult | VideoRemuxResult]:
    """Process any new files in inbox_dir that do not yet exist in outbox_dir."""
    inbox = Path(inbox_dir).resolve()
    outbox = Path(outbox_dir).resolve()
    inbox.mkdir(parents=True, exist_ok=True)
    outbox.mkdir(parents=True, exist_ok=True)

    results: List[ProcessResult | VideoRemuxResult] = []
    for f in sorted(inbox.iterdir()):
        if not f.is_file() or f.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        if remux_videos and f.suffix.lower() in VIDEO_EXTENSIONS:
            dst = outbox / f"{f.stem}_{preset.name}_mastered.mp4"
            if dst.exists():
                continue
            results.append(remux_video_with_mastered_audio(f, preset, dst, options=options))
        else:
            dst = outbox / f"{f.stem}_{preset.name}.{preset.default_format}"
            if dst.exists():
                continue
            results.append(process_voice(f, preset, dst, options=options))
    return results


def watch_folder_loop(
    inbox_dir: str | Path,
    outbox_dir: str | Path,
    preset: VoicePreset,
    *,
    options: ProcessingOptions | None = None,
    poll_seconds: float = 3.0,
) -> None:
    """Continuously watch inbox_dir and auto-master every newly dropped file."""
    inbox = Path(inbox_dir).resolve()
    outbox = Path(outbox_dir).resolve()
    inbox.mkdir(parents=True, exist_ok=True)
    outbox.mkdir(parents=True, exist_ok=True)
    print(f"Watching {inbox} -> {outbox} (preset={preset.name}). Press Ctrl+C to stop.", flush=True)
    try:
        while True:
            done = watch_folder_once(inbox, outbox, preset, options=options)
            for item in done:
                out_p = item.output_video if isinstance(item, VideoRemuxResult) else item.output_path
                print(f"[AUTO-MASTERED] {Path(out_p).name} ({item.after.integrated_lufs:.1f} LUFS)", flush=True)
            time.sleep(poll_seconds)
    except KeyboardInterrupt:
        print("Watch folder stopped.")
