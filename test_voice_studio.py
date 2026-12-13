"""End-to-end verification tests for Voice Studio using synthesized noisy voice audio."""

from __future__ import annotations

import tempfile
import wave
from pathlib import Path

import numpy as np

from analyzer import analyze_audio, get_ffmpeg_exe
from automator import remux_video_with_mastered_audio, watch_folder_once
from presets import PRESETS, ProcessingOptions, get_preset
from processor import batch_process, mix_voice_with_music, process_voice
from profiles import calibrate_profile, delete_profile, load_profiles
from segments import detect_speech_segments, format_audacity_labels, format_youtube_chapters
import subprocess


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int = 44100) -> None:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _make_synthetic_voice(duration_sec: float = 8.0, sample_rate: int = 44100) -> np.ndarray:
    rng = np.random.default_rng(42)
    t = np.linspace(0.0, duration_sec, int(duration_sec * sample_rate), endpoint=False)

    # Voice-like harmonic series modulated into speech-like syllables
    f0 = 155.0 + 18.0 * np.sin(2.0 * np.pi * 1.3 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / sample_rate
    voice = (
        0.55 * np.sin(phase)
        + 0.30 * np.sin(2.0 * phase)
        + 0.15 * np.sin(3.0 * phase)
        + 0.08 * np.sin(5.0 * phase)
    )

    # Speech cadence with a 1.5s pause in the middle + varying loudness
    envelope = np.where((t >= 0.8) & (t < 3.5), 0.25, 0.0)
    envelope += np.where((t >= 5.0) & (t < 7.4), 0.12, 0.0)
    syllables = 0.5 + 0.5 * np.sin(2.0 * np.pi * 4.0 * t)
    signal = voice * envelope * syllables

    # Add room hiss + 50 Hz mains hum
    noise = rng.normal(0.0, 0.004, size=t.shape) + 0.003 * np.sin(2.0 * np.pi * 50.0 * t)
    return signal + noise


def _make_synthetic_music(duration_sec: float = 4.0, sample_rate: int = 44100) -> np.ndarray:
    t = np.linspace(0.0, duration_sec, int(duration_sec * sample_rate), endpoint=False)
    chord = (
        0.25 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.20 * np.sin(2.0 * np.pi * 277.18 * t)
        + 0.20 * np.sin(2.0 * np.pi * 329.63 * t)
    )
    return chord * 0.5


def run_all_tests() -> None:
    with tempfile.TemporaryDirectory(prefix="voice_studio_test_") as tmp:
        tmp_dir = Path(tmp)
        voice_wav = tmp_dir / "raw_voice.wav"
        music_wav = tmp_dir / "bg_music.wav"
        _write_wav(voice_wav, _make_synthetic_voice())
        _write_wav(music_wav, _make_synthetic_music())

        raw_metrics = analyze_audio(voice_wav)
        print(f"RAW: {raw_metrics.integrated_lufs:.1f} LUFS, TP {raw_metrics.true_peak_dbtp:.2f} dBTP, dur {raw_metrics.duration_sec:.2f}s")
        assert raw_metrics.duration_sec > 7.5
        assert raw_metrics.sample_rate == 44100

        for name in PRESETS:
            preset = get_preset(name)
            res = process_voice(voice_wav, preset, tmp_dir / f"out_{name}.{preset.default_format}")
            print(
                f"PRESET {name:10s}: {res.after.integrated_lufs:6.1f} LUFS (target {preset.target_lufs:5.1f}) | "
                f"TP {res.after.true_peak_dbtp:6.2f} dBTP (max {preset.max_true_peak_db:4.1f}) | "
                f"dur {res.after.duration_sec:.2f}s | engine={res.engine_used}"
            )
            assert res.engine_used.startswith("rnnoise_ai"), f"Expected RNNoise AI, got {res.engine_used}"
            assert abs(res.after.integrated_lufs - preset.target_lufs) <= 1.5, f"{name} LUFS out of bounds"
            assert res.after.true_peak_dbtp <= preset.max_true_peak_db + 0.3, f"{name} TP out of bounds"
            if name == "voicememo":
                assert res.after.duration_sec < raw_metrics.duration_sec, "voicememo should trim silence"

        # Test auto-ducked music mix
        mixed_path = tmp_dir / "mixed_youtube.wav"
        mix_metrics, mix_engine, _ = mix_voice_with_music(voice_wav, music_wav, mixed_path, get_preset("youtube"))
        print(f"MIX youtube  : {mix_metrics.integrated_lufs:6.1f} LUFS | TP {mix_metrics.true_peak_dbtp:6.2f} dBTP | {mix_metrics.channels} ch | {mix_engine}")
        assert mixed_path.is_file()
        assert mix_metrics.channels == 2

        # Test batch mode
        batch_dir = tmp_dir / "batch_in"
        batch_dir.mkdir()
        _write_wav(batch_dir / "clip1.wav", _make_synthetic_voice(duration_sec=5.0))
        _write_wav(batch_dir / "clip2.wav", _make_synthetic_voice(duration_sec=5.0))
        batch_results = batch_process(batch_dir, get_preset("podcast"))
        assert len(batch_results) == 2
        print(f"BATCH podcast: {len(batch_results)} files processed OK")

        # Test v3: Custom Voice Profile calibration + persistence + cleanup
        prof = calibrate_profile(voice_wav, "_test_cal_profile")
        assert "_test_cal_profile" in load_profiles()
        assert delete_profile("_test_cal_profile") is True
        print(f"CALIBRATE    : tone={prof.tone}, ai_mix={prof.ai_mix}, dereverb={prof.dereverb} OK")

        # Test v3: Speech segment detection + Audacity Labels + YouTube Chapters
        segs = detect_speech_segments(voice_wav, noise_db=-32.0, min_silence_sec=0.5)
        labels_txt = format_audacity_labels(segs)
        yt_txt = format_youtube_chapters(segs)
        assert len(segs) >= 1 and "\t" in labels_txt and "00:00" in yt_txt
        print(f"SEGMENTS     : {len(segs)} speech sections, Audacity labels & YT chapters OK")

        # Test v3: Non-destructive Start/End Trim
        trimmed = process_voice(
            voice_wav,
            get_preset("youtube"),
            tmp_dir / "trimmed.wav",
            options=ProcessingOptions(trim_start=1.0, trim_end=4.0),
        )
        assert 2.6 <= trimmed.after.duration_sec <= 3.4, f"Unexpected trimmed dur {trimmed.after.duration_sec}"
        print(f"TRIM (1-4s)  : dur={trimmed.after.duration_sec:.2f}s OK")

        # Test v3: Lossless Video Remux (-c:v copy)
        sample_mp4 = tmp_dir / "sample_video.mp4"
        subprocess.run(
            [
                get_ffmpeg_exe(), "-hide_banner", "-y",
                "-f", "lavfi", "-i", "color=c=0x111622:s=320x180:d=5",
                "-i", str(voice_wav),
                "-c:v", "mpeg4", "-c:a", "aac", "-shortest",
                str(sample_mp4),
            ],
            capture_output=True, check=True,
        )
        v_out = tmp_dir / "sample_video_mastered.mp4"
        vres = remux_video_with_mastered_audio(sample_mp4, get_preset("youtube"), v_out)
        assert v_out.is_file() and abs(vres.after.integrated_lufs - (-14.0)) <= 1.5
        print(f"VIDEO REMUX  : {vres.after.integrated_lufs:.1f} LUFS | TP {vres.after.true_peak_dbtp:.2f} dBTP | -c:v copy OK")

        # Test v3: Watch folder idempotency
        inbox = tmp_dir / "inbox"
        outbox = tmp_dir / "outbox"
        inbox.mkdir()
        _write_wav(inbox / "drop1.wav", _make_synthetic_voice(duration_sec=4.0))
        run1 = watch_folder_once(inbox, outbox, get_preset("podcast"))
        run2 = watch_folder_once(inbox, outbox, get_preset("podcast"))
        assert len(run1) == 1 and len(run2) == 0
        print("WATCH FOLDER : processed 1 on pass 1, skipped 0 on pass 2 OK")

    print("\nALL VOICE STUDIO ULTIMATE (v3) TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()
