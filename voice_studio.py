"""Voice Studio CLI — Studio Hybrid AI Mastering & Audacity 4.0 companion."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from analyzer import AudioMetrics, QCCheck, analyze_audio, check_compliance
from audiogram import ASPECT_PRESETS, THEMES, create_audiogram
from automator import remux_video_with_mastered_audio, watch_folder_loop
from creative_fx import CREATIVE_FX
from presets import PRESETS, VOCAL_TONES, ProcessingOptions, get_preset
from processor import batch_process, mix_voice_with_music, process_voice
from profiles import calibrate_profile, load_profiles
from segments import detect_speech_segments, format_audacity_labels, format_youtube_chapters
from transcriber import transcribe_audio

BASE_DIR = Path(__file__).resolve().parent


def _find_audacity_exe() -> Path:
    env_path = os.environ.get("AURA_AUDACITY_EXE", "").strip()
    if env_path:
        return Path(env_path)
    for name in ("audacity", "Audacity4", "Audacity"):
        found = shutil.which(name)
        if found:
            return Path(found)
    for cand in (
        Path(r"C:\dev\tools\audacity\bin\Audacity4.exe"),
        Path(r"C:\Program Files\Audacity\Audacity.exe"),
        Path("/Applications/Audacity.app/Contents/MacOS/Audacity"),
        Path("/usr/bin/audacity"),
    ):
        if cand.is_file():
            return cand
    return Path("audacity")


AUDACITY_EXE = _find_audacity_exe()


def _print_metrics(title: str, m: AudioMetrics) -> None:
    print(f"\n[{title}] {m.path}")
    print(f"  Duration : {m.duration_sec:.2f} s | {m.sample_rate} Hz | {m.channels} ch")
    print(f"  Loudness : {m.integrated_lufs:.1f} LUFS (LRA {m.lra_lu:.1f} LU)")
    print(f"  True Peak: {m.true_peak_dbtp:.2f} dBTP | RMS: {m.rms_db:.1f} dB | Crest: {m.crest_factor_db:.1f} dB")
    print(f"  Noise Flr: {m.noise_floor_db:.1f} dB")


def _print_qc(checks: Sequence[QCCheck]) -> None:
    print("\n[Platform QC]")
    for c in checks:
        tag = "PASS" if c.passed else "WARN"
        print(f"  [{tag}] {c.name}: {c.detail}")


def _open_in_audacity(file_path: str | Path) -> None:
    if not AUDACITY_EXE.is_file():
        print(f"Audacity not found at {AUDACITY_EXE}", file=sys.stderr)
        return
    subprocess.Popen([str(AUDACITY_EXE), str(Path(file_path).resolve())])
    print(f"\nOpened in Audacity 4.0: {file_path}")


def _options_from_args(args: argparse.Namespace) -> ProcessingOptions:
    trim = True if getattr(args, "trim_silence", False) else (False if getattr(args, "no_trim_silence", False) else None)
    mode = "off" if getattr(args, "no_denoise", False) else getattr(args, "denoise_mode", "ai")
    return ProcessingOptions(
        denoise_mode=mode,
        ai_mix=getattr(args, "ai_mix", None),
        denoise_nr=getattr(args, "denoise", None),
        tone=getattr(args, "tone", None),
        creative_fx=getattr(args, "creative_fx", "none"),
        pitch_semitones=getattr(args, "pitch", 0.0),
        speed=getattr(args, "speed", 1.0),
        repair=False if getattr(args, "no_repair", False) else None,
        dereverb=False if getattr(args, "no_dereverb", False) else None,
        multiband=False if getattr(args, "no_multiband", False) else None,
        trim_silence=trim,
        trim_start=getattr(args, "trim_start", None),
        trim_end=getattr(args, "trim_end", None),
    )


def cmd_presets(_args: argparse.Namespace) -> int:
    print("Available Voice Studio Presets (Studio Hybrid Engine):")
    for p in PRESETS.values():
        print(f"\n  {p.name.upper()}")
        print(f"    {p.description}")
        print(
            f"    Target: {p.target_lufs:.1f} LUFS | Max Peak: {p.target_true_peak:.1f} dBTP | "
            f"Tone: {p.default_tone} | AI Mix: {int(p.ai_denoise_mix * 100)}% | Export: .{p.default_format}"
        )
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    metrics = analyze_audio(args.input)
    _print_metrics("Analysis", metrics)
    if args.preset:
        preset = get_preset(args.preset)
        _print_qc(check_compliance(metrics, preset))
    return 0


def cmd_process(args: argparse.Namespace) -> int:
    preset = get_preset(args.preset)
    opts = _options_from_args(args)
    result = process_voice(args.input, preset, args.output, options=opts)
    print(f"\n[Engine] {result.engine_used}")
    print(f"[Chain ] {' -> '.join(result.stages_applied)}")
    _print_metrics("Before", result.before)
    _print_metrics(f"After ({preset.name})", result.after)
    _print_qc(result.qc_checks)
    if args.open_audacity:
        _open_in_audacity(result.output_path)
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    preset = get_preset(args.preset)
    opts = _options_from_args(args)
    results = batch_process(args.folder, preset, args.output_dir, options=opts)
    if not results:
        print("No supported audio/video files found in folder.")
        return 0
    for r in results:
        all_ok = all(c.passed for c in r.qc_checks)
        status = "PASS" if all_ok else "WARN"
        print(
            f"[{status}] {Path(r.input_path).name} -> {Path(r.output_path).name} | "
            f"{r.before.integrated_lufs:.1f} -> {r.after.integrated_lufs:.1f} LUFS | "
            f"TP {r.after.true_peak_dbtp:.2f} dBTP | {r.engine_used}"
        )
    print(f"\nProcessed {len(results)} file(s).")
    return 0


def cmd_mix(args: argparse.Namespace) -> int:
    preset = get_preset(args.preset)
    metrics, engine_used, stages = mix_voice_with_music(
        args.voice,
        args.music,
        args.output,
        preset,
        music_volume_db=args.music_db,
        duck_ratio=args.duck_ratio,
    )
    print(f"\n[Engine] {engine_used}")
    print(f"[Chain ] {' -> '.join(stages)}")
    _print_metrics(f"Mixed Output ({preset.name})", metrics)
    if args.open_audacity:
        _open_in_audacity(args.output)
    return 0


def cmd_remux_video(args: argparse.Namespace) -> int:
    preset = get_preset(args.preset)
    opts = _options_from_args(args)
    res = remux_video_with_mastered_audio(args.input, preset, args.output, options=opts)
    print(f"\n[Engine] {res.engine_used}")
    print(f"[Chain ] {' -> '.join(res.stages_applied)}")
    _print_metrics("Before", res.before)
    _print_metrics(f"After Video ({preset.name})", res.after)
    _print_qc(res.qc_checks)
    return 0


def cmd_labels(args: argparse.Namespace) -> int:
    segs = detect_speech_segments(args.input, noise_db=args.noise_db, min_silence_sec=args.min_silence)
    labels_txt = format_audacity_labels(segs)
    chapters_txt = format_youtube_chapters(segs)
    if args.output:
        Path(args.output).write_text(labels_txt, encoding="utf-8")
        print(f"Saved Audacity Labels ({len(segs)} sections) to: {args.output}")
    print("\n[YouTube Chapters]")
    print(chapters_txt.strip())
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    prof = calibrate_profile(args.input, args.name)
    print(f"\nSaved Custom Voice Profile: {prof.name}")
    print(f"  Tone: {prof.tone} | AI Mix: {int(prof.ai_mix * 100)}% | De-Reverb: {prof.dereverb}")
    print(f"  Notes: {prof.notes}")
    print(f"  Total saved profiles: {len(load_profiles())}")
    return 0


def cmd_watch(args: argparse.Namespace) -> int:
    preset = get_preset(args.preset)
    opts = _options_from_args(args)
    watch_folder_loop(args.inbox, args.outbox, preset, options=opts)
    return 0


def cmd_transcribe(args: argparse.Namespace) -> int:
    res = transcribe_audio(args.input, model_size=args.model, language=args.language)
    src = Path(args.input).resolve()
    srt_out = Path(args.output) if args.output else src.with_suffix(".srt")
    srt_out.write_text(res.srt, encoding="utf-8")
    vtt_out = srt_out.with_suffix(".vtt")
    vtt_out.write_text(res.vtt, encoding="utf-8")
    print(f"Language: {res.language} ({int(res.language_probability * 100)}% conf) | Cues: {len(res.segments)}")
    print(f"Saved SRT: {srt_out}")
    print(f"Saved VTT: {vtt_out}")
    print(f"\nTranscript:\n{res.text}")
    return 0


def cmd_audiogram(args: argparse.Namespace) -> int:
    src = Path(args.input).resolve()
    out = Path(args.output) if args.output else src.with_name(f"{src.stem}_audiogram_{args.aspect}.mp4")
    srt = Path(args.srt) if args.srt else None
    res = create_audiogram(
        src,
        out,
        title=args.title,
        subtitle=args.subtitle,
        aspect=args.aspect,
        style=args.style,
        theme=args.theme,
        srt_path=srt,
    )
    print(f"Rendered Audiogram ({res.width}x{res.height}, {res.style}, {res.theme}): {res.output_video}")
    return 0


def _add_studio_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--denoise-mode", choices=["ai", "ai_extreme", "nlm", "fft", "off"], default="ai")
    p.add_argument("--ai-mix", type=float, help="RNNoise AI wet/dry mix (0.0 to 1.0).")
    p.add_argument("--denoise", type=float, help="FFT fallback noise reduction dB.")
    p.add_argument("--no-denoise", action="store_true", help="Disable all denoising.")
    p.add_argument("--tone", choices=list(VOCAL_TONES.keys()), help="Override vocal tone EQ.")
    p.add_argument("--creative-fx", choices=list(CREATIVE_FX.keys()), default="none", help="Creative voice FX.")
    p.add_argument("--pitch", type=float, default=0.0, help="Pitch shift in semitones (-6 to +6).")
    p.add_argument("--speed", type=float, default=1.0, help="Playback speed (0.75 to 1.50).")
    p.add_argument("--no-repair", action="store_true", help="Disable de-clip & mouth-click repair.")
    p.add_argument("--no-dereverb", action="store_true", help="Disable room echo tightener.")
    p.add_argument("--no-multiband", action="store_true", help="Disable 3-band multiband compressor.")
    p.add_argument("--trim-silence", action="store_true", help="Force auto-trim long pauses.")
    p.add_argument("--no-trim-silence", action="store_true", help="Disable auto-trim.")
    p.add_argument("--trim-start", type=float, help="Optional start trim in seconds.")
    p.add_argument("--trim-end", type=float, help="Optional end trim in seconds.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice_studio",
        description="Studio Hybrid AI voice mastering for YouTube, Podcast, Audiobook (ACX), and Voice Memos.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pre = sub.add_parser("presets", help="List available voice mastering presets.")
    p_pre.set_defaults(func=cmd_presets)

    p_an = sub.add_parser("analyze", help="Measure LUFS, True Peak, RMS, Noise Floor, and platform QC.")
    p_an.add_argument("input", help="Path to audio or video file.")
    p_an.add_argument("--preset", choices=list(PRESETS.keys()), help="Optional preset for QC check.")
    p_an.set_defaults(func=cmd_analyze)

    p_proc = sub.add_parser("process", help="Master a voice file with the Studio Hybrid Engine.")
    p_proc.add_argument("input", help="Path to input audio or video file.")
    p_proc.add_argument("-p", "--preset", required=True, choices=list(PRESETS.keys()))
    p_proc.add_argument("-o", "--output", help="Optional output file path.")
    _add_studio_flags(p_proc)
    p_proc.add_argument("--open-audacity", action="store_true", help="Open result in Audacity 4.0.")
    p_proc.set_defaults(func=cmd_process)

    p_bat = sub.add_parser("batch", help="Batch-process all audio/video files in a folder.")
    p_bat.add_argument("folder", help="Folder containing input files.")
    p_bat.add_argument("-p", "--preset", required=True, choices=list(PRESETS.keys()))
    p_bat.add_argument("-o", "--output-dir", help="Optional output directory.")
    _add_studio_flags(p_bat)
    p_bat.set_defaults(func=cmd_batch)

    p_mix = sub.add_parser("mix", help="Mix studio-mastered voice with auto-ducked background music.")
    p_mix.add_argument("voice", help="Path to voice audio file.")
    p_mix.add_argument("music", help="Path to background music file.")
    p_mix.add_argument("-o", "--output", required=True, help="Output mixed audio path.")
    p_mix.add_argument("-p", "--preset", default="youtube", choices=list(PRESETS.keys()))
    p_mix.add_argument("--music-db", type=float, default=-18.0, help="Base music level in dB.")
    p_mix.add_argument("--duck-ratio", type=float, default=6.0, help="Sidechain ducking ratio.")
    p_mix.add_argument("--open-audacity", action="store_true", help="Open mix in Audacity 4.0.")
    p_mix.set_defaults(func=cmd_mix)

    p_vid = sub.add_parser("remux-video", help="Master video voice track and remux losslessly (-c:v copy).")
    p_vid.add_argument("input", help="Path to input MP4/MOV/MKV video.")
    p_vid.add_argument("-p", "--preset", default="youtube", choices=list(PRESETS.keys()))
    p_vid.add_argument("-o", "--output", help="Optional output video path.")
    _add_studio_flags(p_vid)
    p_vid.set_defaults(func=cmd_remux_video)

    p_lbl = sub.add_parser("labels", help="Generate Audacity Labels (.txt) and YouTube chapter timestamps.")
    p_lbl.add_argument("input", help="Path to audio or video file.")
    p_lbl.add_argument("-o", "--output", help="Optional .txt output path for Audacity Labels.")
    p_lbl.add_argument("--noise-db", type=float, default=-38.0)
    p_lbl.add_argument("--min-silence", type=float, default=0.8)
    p_lbl.set_defaults(func=cmd_labels)

    p_cal = sub.add_parser("calibrate", help="Calibrate and save a custom mic/voice profile from a sample.")
    p_cal.add_argument("input", help="Path to 10-30s voice sample.")
    p_cal.add_argument("--name", required=True, help="Profile name (e.g. 'MyDeskMic').")
    p_cal.set_defaults(func=cmd_calibrate)

    p_watch = sub.add_parser("watch", help="Watch an inbox folder and auto-master every dropped file.")
    p_watch.add_argument("--inbox", default=str(BASE_DIR / "inbox"))
    p_watch.add_argument("--outbox", default=str(BASE_DIR / "outbox"))
    p_watch.add_argument("-p", "--preset", default="youtube", choices=list(PRESETS.keys()))
    _add_studio_flags(p_watch)
    p_watch.set_defaults(func=cmd_watch)

    p_tr = sub.add_parser("transcribe", help="Generate Whisper AI transcript, .SRT, and .VTT subtitles.")
    p_tr.add_argument("input", help="Path to audio or video file.")
    p_tr.add_argument("-o", "--output", help="Optional .srt output path.")
    p_tr.add_argument("--model", choices=["tiny", "base", "small"], default="tiny")
    p_tr.add_argument("--language", default="auto", help="Language code (e.g. en, ar, auto).")
    p_tr.set_defaults(func=cmd_transcribe)

    p_ag = sub.add_parser("audiogram", help="Render an animated social audiogram video (.MP4).")
    p_ag.add_argument("input", help="Path to mastered audio file.")
    p_ag.add_argument("-o", "--output", help="Optional output .mp4 path.")
    p_ag.add_argument("--title", default="Voice Studio Master")
    p_ag.add_argument("--subtitle", default="Studio AI · Broadcast Mastering")
    p_ag.add_argument("--aspect", choices=list(ASPECT_PRESETS.keys()), default="shorts")
    p_ag.add_argument("--style", choices=["waveform", "spectrum"], default="waveform")
    p_ag.add_argument("--theme", choices=list(THEMES.keys()), default="cyber_indigo")
    p_ag.add_argument("--srt", help="Optional .srt subtitle file to burn into video.")
    p_ag.set_defaults(func=cmd_audiogram)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
