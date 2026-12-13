# Voice Studio Ultimate (v3) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade Voice Studio Pro into an ultimate end-to-end voice production suite with custom mic/voice calibration, interactive trimming & Audacity label/YouTube chapter export, lossless video audio-replacement (`-c:v copy`), watch-folder automation, and an upgraded studio web console.

**Architecture:** Four cleanly isolated Python modules (`profiles.py`, `segments.py`, `automator.py`, plus extensions to `processor.py`, `app.py`, `voice_studio.py`, and `web/index.html`) backed by FFmpeg 7.1 + RNNoise neural AI models (`models/`), zero external web dependencies, and verified end-to-end with synthesized audio & video fixtures.

**Tech Stack:** Python 3.14, FFmpeg 7.1 (`imageio_ffmpeg`), RNNoise (`arnndn`), NumPy, HTML5 Canvas + Web Audio API, Audacity 4.0 CLI handoff.

## Global Constraints
- Windows PowerShell 5.1 environment, no admin rights, zero extra binary installs required.
- Strict Python type annotations (`from __future__ import annotations`) and explicit error handling.
- All audio mastering preserves 2-pass EBU R128 loudness accuracy (`+/- 1.5 LUFS`) and True Peak ceilings (`-1.0 dBTP` standard, `-3.0 dBTP` ACX).
- Video audio replacement MUST use `-c:v copy` (zero video quality loss, near-instant remux).

---

### Task 1: Voice Profile Calibration & Persistent Custom Profiles (`profiles.py`)
**Files:**
- Create: `C:\dev\voice-studio\profiles.py`
- Test: `C:\dev\voice-studio\test_voice_studio.py`

**Interfaces:**
- Consumes: `analyzer.analyze_audio(path) -> AudioMetrics`, `presets.ProcessingOptions`
- Produces: `VoiceProfile` dataclass, `calibrate_profile(audio_path, name) -> VoiceProfile`, `load_profiles() -> dict[str, VoiceProfile]`, `save_profile(profile) -> VoiceProfile`, `delete_profile(name) -> bool`

- [ ] Implement `profiles.py` with acoustic calibration (analyzes noise floor, RMS, and crest factor to recommend optimal `ai_mix`, `tone`, `dereverb`, and `repair` settings) and JSON persistence in `C:\dev\voice-studio\custom_profiles.json`.
- [ ] Verify round-trip save/load/calibrate/delete in automated test.

---

### Task 2: Speech Segment Detection, Trim Support & Audacity Labels (`segments.py` + `processor.py`)
**Files:**
- Create: `C:\dev\voice-studio\segments.py`
- Modify: `C:\dev\voice-studio\presets.py` (add `trim_start: float | None`, `trim_end: float | None` to `ProcessingOptions`)
- Modify: `C:\dev\voice-studio\processor.py` (apply `-ss` / `-to` input trimming cleanly)

**Interfaces:**
- Consumes: `analyzer.get_ffmpeg_exe()`
- Produces: `SpeechSegment`, `detect_speech_segments(audio_path, noise_db=-38.0, min_silence=0.8) -> list[SpeechSegment]`, `format_audacity_labels(segments) -> str`, `format_youtube_chapters(segments) -> str`

- [ ] Implement `segments.py` using FFmpeg `silencedetect` to extract spoken sections, generate tab-separated Audacity Labels (`start\tend\tlabel`), and generate `MM:SS` YouTube chapter timestamps.
- [ ] Add `trim_start` / `trim_end` support to `ProcessingOptions` and `process_voice()`.
- [ ] Verify segment detection, Audacity label format, and trimmed duration in automated test.

---

### Task 3: Lossless Video Audio Replacement & Watch-Folder Automation (`automator.py`)
**Files:**
- Create: `C:\dev\voice-studio\automator.py`
- Modify: `C:\dev\voice-studio\voice_studio.py` (add `remux-video`, `labels`, `calibrate`, and `watch` subcommands)

**Interfaces:**
- Consumes: `processor.process_voice(...)`, `analyzer.get_ffmpeg_exe()`, `presets.VoicePreset`, `presets.ProcessingOptions`
- Produces: `remux_video_with_mastered_audio(video_path, preset, output_path, options) -> dict`, `watch_folder_once(inbox_dir, outbox_dir, preset, options) -> list[ProcessResult]`

- [ ] Implement lossless video remux (`-c:v copy -c:a aac -b:a 192k -map 0:v:0 -map 1:a:0 -shortest`) using studio-mastered WAV intermediate.
- [ ] Implement idempotent folder watcher (`watch_folder_once` + continuous `watch_folder_loop`) that skips already-processed files cleanly.
- [ ] Verify lossless video remux end-to-end on a synthesized MP4 fixture (video + noisy voice track).

---

### Task 4: Ultimate Studio Pro Web UI & API (`app.py` + `web/index.html`)
**Files:**
- Modify: `C:\dev\voice-studio\app.py` (add `/api/profiles`, `/api/calibrate`, `/api/segments`, `/api/history`, video remux option in `/api/process`, and Audacity label download)
- Modify: `C:\dev\voice-studio\web/index.html` (add Voice Profile selector & Calibrate button, Start/End Trim controls, Lossless Video Remux toggle, Audacity Labels + YouTube Chapters panel, and Recent History list)

- [ ] Wire all new endpoints in `app.py` with explicit error handling and path safety.
- [ ] Upgrade `web/index.html` with clean tabbed/panel controls while preserving instant A/B playback and canvas waveforms.
- [ ] Run full end-to-end test suite + live HTTP API verification + restart daemon on `http://127.0.0.1:8765`.
