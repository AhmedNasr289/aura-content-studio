# Changelog

All notable changes to **AURA Content Studio** are documented in this file.

## [17.0.1] — 2026-12-13 — FFmpeg 8.0+ Cross-Platform Compatibility

### Fixed
- Added auto-detecting `get_ffmpeg_filter_script_flag()` in `analyzer.py` returning `-/filter_complex` on FFmpeg 7.0+/8.0+ (where `-filter_complex_script` was removed) with fallback to `-filter_complex_script` on legacy FFmpeg 5/6, applied across `filler_cleaner.py`, `jumpcut_engine.py`, `montage_engine.py`, and `video_studio.py`.
- Verified GitHub Actions CI green on both `ubuntu-latest` and `windows-latest` (Python 3.12 + FFmpeg 8.x).

## [17.0.0] — 2026-12-13 — True Closed-Loop Multi-Agent Studio

### Added
- **Closed-Loop Best-Pass Rollback (`agent_master.py`, `spectral_ai.py`)**: Loudness-matched perceptual A/B comparison runs on *every* mastering pass with temp-staged outputs, composite quality objective `J`, `"Regression Detected"` guard, and automatic rollback if a retry degrades audio quality.
- **Creator DNA Inside Ultra Studio & Live Dynamics Retries (`agent_master.py`, `processor.py`, `presets.py`)**: Wired `audio_naturalness` / `energy_pacing` DNA into `ultra_studio=True`, added live `serial_comp_scale` retry attenuation for over-compressed/ACX passes, unified 4-tier acoustic noise routing (`select_noise_tier`, `<= -60 dB -> off`), and added codec-aware lossy limiter headroom (`0.42 dB`).
- **Parallel 3-Way Ultra Studio Shootout (`agent_master.py`, `app.py`)**: All three shootout signatures execute in parallel with full Ultra DSP, broadcast QC, loudness-matched perceptual scoring, and objective winner selection.
- **Closed-Loop Video/Montage/Shorts Critic (`video_qc.py`, `video_studio.py`, `montage_engine.py`, `shorts_factory.py`)**: Post-render verification of resolution, A/V sync (`±ms`), black-frame ratio, Shorts duration bounds (`<= 59.5s`), silent B-roll resilience, and automatic lossless `-c:v copy` 4× limiter audio remux when post-mux audio drifts.
- **Autonomous WCAG 2.1 Thumbnail Critic & Arabic Multi-Line Fix (`thumbnail_studio.py`)**: Fixed Arabic multi-line vertical reversal via logical-order wrapping before shaping, added font auto-stepping, and added a 3-pass WCAG 2.1 contrast & safe-zone critic with automatic scrim/stroke/backing escalation (`>= 4.5:1`).
- **Arabic + English Script & Teleprompter Coach (`script_coach.py`, `POST /api/scripts/analyze`)**: Hook score (`0–100`), RTL/language auto-detection, calibrated WPM, Shorts budget check, run-on breath & filler warnings, and 2–4 word thumbnail headline distillation; atomic writes in `scripts_vault.py`.
- **Multimodal 4-Agent AI Director (`ai_director.py`)**: Unicode word-boundary NLU, deduplicated feedback counting, full v16/v17 bandit & 5-trait DNA wiring, live media/script Stage 0 perception, `shorts_factory` blueprint, and executive coherence checks.
- **5-Studio Frontend UX & P0 Runtime Fixes (`web/index.html`)**: Fixed 10-band `#eqCurveCanvas` dict-vs-array rendering, `#previewToneMatchBtn` payload keys & true `BAND_CENTERS_10`, real `before_pillars -> after_pillars` certificate deltas, Coach Drawer mode-aware spotlighting, and wired AI Script Audit, Video VAD+BPM Inspection, WCAG Thumbnail QC Certificate, Soundboard AI Picks, and DNA Reset.
- **Open-Source Release Packaging**: Cross-platform portability (Windows/macOS/Linux fonts & optional Audacity auto-discovery), MIT `LICENSE`, 1-click installers (`install.ps1` / `run.bat` / `install.sh` / `run.sh`), `pyproject.toml`, and GitHub Actions CI.

### Fixed
- Fixed live `TypeError` crash in `filler_cleaner.py` (`_codec_args` signature) and added 12ms anti-click `afade` cross-fades.
- Fixed Host/Guest dialogue desync in `podcast_duet.py` by locking `trim_silence=False` under `preserve_video_audio_options()` and switching to constant-power stereo pan + parallel Ultra mastering.
- Fixed GTCRN noise mode disabling Ultra Studio inside `video_studio.py` and `montage_engine.py`, and audio-less B-roll crashing `shorts_factory.py`.

## [16.0.0] — Ultra Recording Studio DSP & Flagship Console UX
- Added Zero-Phase De-Plosive Transient Shield (`deplosive.py`), Dynamic Sibilance Soothe, Analytical `0 VU` Gain Staging, Serial `1176 FET -> LA-2A Optical` Vocal Compression, 4× Unity Console Sheen, 4× Oversampled True-Peak ASC Limiter, interactive 10-band EQ canvas, calibrated dBFS Mic VU meter, and `Ctrl+K` Command Palette.

## [15.0.0] — Pro Studio Masterpiece
- Added 1-Click Auto-Viral-Shorts Factory (`shorts_factory.py`), Beat-Synced Multi-Clip Montage (`beat_detector.py`, `montage_engine.py`), Reference Tone Matching (`eq_matcher.py`), Surgical De-Breath (`debreath.py`), Batch Season Mastering ZIP (`batch_season.py`), PiP Cutaways, Reactive Waveform Bar, and HTTP 206 byte-range streaming.

## [1.0.0 – 14.0.0] — Core Foundation
- Built 9-target EBU R128 broadcast mastering engine, RNNoise + GTCRN ONNX Dual-Neural Hybrid denoising, Silero VAD v6 jump-cut engine, faster-whisper local subtitles/filler/viral finder, 16 Creative Voice FX, 10 Cinema Color Grades, 12 Thumbnail Themes + 6 FX Layers + Brand Kit, 16-WAV Synthesized Soundboard, Persistent Script Vault & Teleprompter, and Self-Improving AI Production Director.
