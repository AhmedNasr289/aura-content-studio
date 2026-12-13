# AURA Voice Studio v10 (Pro Studio Release) Master Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver the complete Pro Studio release of **AURA Voice Studio v10** — achieving studio-booth silence between words via speech-gated 48 kHz air in GTCRN, Descript-style clickable transcript cues, Auphonic-style Intro/Outro/Music episode stitching, visual waveform trim & live frequency spectrum playback, client-ready HTML QC Certificates, and a unified master regression suite.

---

### Task 1: Speech-Gated 48 kHz Hi-Fi Air & Trim-Aware GTCRN (`neural_enhancer.py` + `processor.py`)
- In `neural_enhancer.py`, compute a smooth speech-activity envelope from GTCRN's denoised 16 kHz output and apply it to the `7.2–20 kHz` high-frequency air band (`agate`/envelope mask) so silky vocal air shines during speech while pauses drop to true studio silence (eliminating >7.2 kHz hiss bleed in silent gaps).
- Support optional `trim_start` / `trim_end` directly in `enhance_with_gtcrn_fullband()` so trimmed jobs only run ONNX inference on the selected region.

### Task 2: Episode Intro/Outro Stitcher & Client QC Certificate (`studio_mixer.py`)
- Create `studio_mixer.py` with:
  - `stitch_episode(main_voice, intro_path, outro_path, music_path, preset, output_path)` — masters main voice, smoothly crossfades Intro → Voice (+ optional auto-ducked background music) → Outro, and normalizes to exact platform LUFS & True Peak.
  - `generate_qc_certificate_html(job_payload)` — renders a clean, printable studio QC certificate HTML document with Before/After acoustic metrics, signal chain, and platform compliance badges for freelance voiceover/audiobook clients.

### Task 3: v10 API Endpoints & Workspace Hygiene (`app.py`)
- Update startup banner & `/api/health` to `10.0-pro-studio`.
- Return structured `segments` (`[{index, start_sec, end_sec, text}]`) from `/api/transcribe` for Descript-style clickable transcript editing.
- Add `POST /api/stitch-episode`, `GET /api/certificate/<job_id>`, `GET /api/workspace/stats`, and `POST /api/workspace/cleanup`.

### Task 4: Pro Studio UI Upgrades (`web/index.html`)
- **Live Audio Frequency Spectrum Visualizer** animating in real time during A/B playback (Web Audio `AnalyserNode`).
- **Clickable Playhead & Visual Trim Buttons** (`[ Set Start`, `Set End ]`) synced directly to the waveform.
- **Descript-Style Clickable Whisper Transcript** — click any cue to seek directly to that second, or click `🎬 Short` on any individual sentence to turn that exact line into a 9:16 Audiogram Short!
- **Episode Intro / Outro Stitcher** inputs + **📄 Client QC Certificate** download + **🧹 Workspace Storage Cleanup** badge in the header.

### Task 5: Unified Master Regression Suite (`run_all_tests.py`)
- Create `run_all_tests.py` running all unit, acoustic benchmark, API, UI/JS, and end-to-end tests cleanly with a single PASS/FAIL summary table and restart the live v10 server.
