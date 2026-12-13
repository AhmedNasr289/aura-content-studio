# AURA Content Studio v14 — AI Production Director, Video Montage, Cinema/Studio FX & Dynamic Guides Everywhere

**Date:** 2026-12-12  
**Workspace:** `C:\dev\voice-studio`  
**Stack:** Python 3.14.8 · FFmpeg 7.1 (`imageio_ffmpeg`) · ONNX Runtime 1.31 (CPU) · `faster-whisper 1.2.1` (INT8) · Pillow 12.3 · NumPy 2.5.3 · 100% Local & Offline

---

## 1. Executive Summary & Subagent Research Synthesis

Four parallel research subagents audited SaaS market leaders (CapCut, OpusClip, Descript, Submagic, Premiere Pro, Adobe Audition, Waves, Auphonic, Canva, Epidemic Sound), top open-source engines (`auto-editor`, `faster-whisper`, Silero VAD), and AURA's own v13 codebase. Key discoveries measured directly on this workstation:

1. **Bundled Neural VAD Ready Today:** `silero_vad_v6.onnx` is already bundled inside `faster_whisper/assets/` and runs at **438× real-time** on this CPU (`22.8 ms` per 10s audio) — replacing brittle fixed-dB `silencedetect` in Jump-Cut, Chapters, and 48 kHz Air Gating.
2. **Flagship Whisper Already Cached Locally:** `faster-whisper-large-v3-turbo` (`1.55 GB`) is already on disk in HuggingFace cache and was blocked by a 3-tier whitelist. Unlocking all 5 tiers (`tiny`, `base`, `small`, `distil-large-v3`, `large-v3-turbo`) enables instant studio-grade Arabic & English transcription.
3. **Empirically Verified FFmpeg 7.1 Cinema & Montage Pipeline:** Bundled FFmpeg 7.1 includes 58 `xfade` transitions, `acrossfade` (`qsin`), `rubberband` (formant-preserved speed), `cas`, `colortemperature`, `colorbalance`, `curves`, `chromashift`, `zoompan`, and `libass`. Seven subtle Windows FFmpeg traps were caught upfront (`xfade` CFR ordering, static `drawbox`, 60fps `zoompan` slow-mo, `apulsator` `offset_l/offset_r`, `asoftclip` `oversample=1`, `-filter_complex_script` for large filtergraphs).
4. **Cross-Studio Self-Improving Director + Guides Everywhere:** Unifying all 5 studios under a 4-Agent Production Council (`ai_director.py`) with shared 5-trait Creator DNA (`learning_store.json` v2) and a studio-aware slide-over **Guide Me Everywhere** coach drawer eliminates siloed tooling and learns continuously from every 👍/👎 rating.

---

## 2. Architecture & File Plan

### Phase 1 — Local Neural AI Core & Video Montage / Cinema FX
| File | Action | Key Capabilities |
|---|---|---|
| `vad_engine.py` | **NEW** | Bundled Silero VAD v6 ONNX wrapper (`tight` / `balanced` / `natural`), cadence stats (`speech_ratio`, `long_pause_count`), graceful fallback |
| `beat_detector.py` | **NEW** | Pure-NumPy dual-band log-spectral-flux onset detector, autocorrelation BPM (`65–175`), DP beat grid, `plan_beat_cuts()` |
| `montage_engine.py` | **NEW** | 10 verified **Cinema Color Grades**, 12+ curated **`xfade` transitions** (`random_pro` supported), 2–8 heterogeneous clip normalizer (`setpts` -> `fps` -> `scale` -> `setsar=1,format=yuv420p,settb=1/FPS`), 2×-supersampled Ken Burns zoom, Pillow cubic-eased **Animated Lower-Thirds**, **Retention Progress Bar**, constant-power `qsin` `acrossfade`, silent B-roll `anullsrc` padding, 4-Agent voice master + auto-ducked music, `-filter_complex_script` |
| `video_studio.py` | **EDIT** | Add `color_grade`, `progress_bar`, `lower_third_title`, `lower_third_subtitle`, `dynamic_zoom`, `playback_speed` (`rubberband`), `vignette_strength`, `crisp_sharpen`, `vad_profile`, `model_size` |
| `jumpcut_engine.py` | **EDIT** | Upgrade primary silence detection to Silero VAD v6 (`vad_engine.py`), merge shortest gaps cleanly instead of slicing `[:60]`, pass `-filter_complex_script` |
| `segments.py` | **EDIT** | Upgrade speech segment detection to Silero VAD v6 with `silencedetect` fallback |

### Phase 2 — Studio FX Massive Expansion & Neural Hybrid Audio
| File | Action | Key Capabilities |
|---|---|---|
| `creative_fx.py` | **EDIT** | Expand **8 → 16 Voice FX** (`cathedral_cinema`, `spatial_8d`, `vocal_doubler`, `deep_trailer_bass`, `lofi_study`, `broadcast_exciter`, `vintage_tube_warmth`, `intercom_phone`) with `category`, `hint`, `best_for`, `pro_tip` |
| `thumbnail_studio.py` | **EDIT** | Expand **6 → 12 Themes** (`split_tone_duel`, `netflix_doc_dark`, `viral_yellow_shock`, `apple_minimalist`, `neon_synthwave`, `arabic_gold_royal`) + **6 Composable FX Layers** (`subject_pop`, `vignette_rim_glow`, `speed_stripes`, `focus_ring`, `episode_pill`, `film_grain`) + `stamp_text` + Arabic font fallback |
| `soundboard.py` | **EDIT** | Expand **8 → 16 Procedural 48 kHz WAV SFX** (`tape_stop`, `glitch_stutter_zap`, `suspense_heartbeat`, `level_up_cash`, `breaking_news_stinger`, `lofi_chord_loop`, `cinematic_drone_bed`, `camera_shutter`) |
| `transcriber.py` | **EDIT** | Unlock all **5 Whisper Tiers** (`tiny`, `base`, `small`, `distil-large-v3`, `large-v3-turbo`), `cpu_threads`, 2-model LRU cache, zero-network `list_whisper_models()`, async downloader |
| `neural_enhancer.py` & `processor.py` | **EDIT** | Optimize GTCRN (`intra_op_num_threads=1`), fuse Silero VAD v6 into 48 kHz Air gate, add **`gtcrn_ensemble` ("Dual-Neural Hybrid 48 kHz")** in `process_voice` & `mix_voice_with_music` |

### Phase 3 — Cross-Studio Self-Improving AI Director & API
| File | Action | Key Capabilities |
|---|---|---|
| `ai_director.py` | **NEW** | 8 creator archetypes + EN/AR brief NLU + 4-Agent Production Council (Audio, Video/Montage, Thumbnail/CTR, Pacing/SFX) + Executive Coherence Arbiter + v2 Contextual Bandits + 5 Shared Creator DNA traits in thread-safe `learning_store.json` |
| `advisor.py` | **EDIT** | Bridge legacy voice feedback cleanly with v2 cross-studio store; add `get_studio_guide(preset, studio)` for all 5 studios; add `gtcrn_ensemble` advice |
| `app.py` | **EDIT** | Bump to `14.0-ai-director-montage`, add `/api/director/plan`, `/api/director/execute`, `/api/montage`, `/api/models/status`, `/api/models/whisper/download`, `/api/analyze/beats`, `/api/analyze/vad`, `/api/targets` & `/api/advice` aliases, extend `/api/presets`, `/api/guide`, `/api/feedback`, `/api/thumbnail`, `/api/video-studio` |

### Phase 4 — v14 Dark-Glass UI & "Dynamic Guides Everywhere"
| File | Action | Key Capabilities |
|---|---|---|
| `web/index.html` | **EDIT** | Fix stale `<title>`/version labels; add collapsible **AI Production Director Bar**; add **Global Studio-Aware Coach Strip** + **Slide-Over Guide Me Everywhere Coach Drawer** with `🎯 Spot` spotlighting & 1-click `⚡ Apply Recommended Setup`; add live structured `.dynamic-hint` banners under EVERY effect selector across all 5 studios; add Tab 3 **2-Mode Switcher** (`Single Video + Cinema FX` | `Multi-Clip Montage Builder`); organize 16 Voice FX `<optgroup>`s, 12 Thumbnail Themes + 6 FX toggle chips + CTR word-count pill, 16 Soundboard SFX category filter + active stitcher slot indicators, Whisper 5-tier cache badges, and unified 👍/👎 self-learning pills in every studio |

---

## 3. Verification Gates (Must All Pass Before Completion)
1. **Unit & Live API Suite #11 (`test_v14_ai_director_montage.py`):**
   - Silero VAD v6 noisy speech detection (`RTF < 0.05`)
   - Pure-NumPy Beat Detector (`120 BPM ± 2.0 BPM`)
   - Whisper 5-tier cache inspector (`tiny` & `large-v3-turbo` cached)
   - GTCRN + RNNoise Dual-Neural Hybrid (`gtcrn_ensemble`) EBU R128 QC pass
   - All **16 Voice FX** rendered on mono input (`rc=0`, `48000 Hz`, stereo verification)
   - All **12 Thumbnail Themes** + **6 Stacked FX Layers** rendered cleanly (`1280×720`)
   - All **16 Procedural SFX WAVs** synthesized & valid RIFF 48 kHz
   - Single Video Cinema FX (`teal_orange` + progress bar + Pillow lower-third + `ken_burns_in` + `1.15x` rubberband speed)
   - Multi-Clip Montage Engine (3 heterogeneous clips + `xfade` + `acrossfade` + color grade + progress bar + lower-third + auto-ducked music)
   - Cross-Studio AI Director + Self-Improving DNA convergence & dislike avoidance proof
2. **Master Regression Runner (`run_all_tests.py`):** **11/11 SUITES PASS** (including updated `test_v12_content_studio.py` for 16 SFX, `test_combinations.py`, and `test_ui_and_webm.py` verifying 0 missing DOM IDs & clean `node --check`).
3. **Live Interactive Browser Verification (`http://127.0.0.1:8765/`):** Verified `v14` header & `<title>`, AI Director 1-click across studios, Guide Me Everywhere Coach Drawer on multiple tabs, Multi-Clip Montage Builder tab, 16 Voice FX, 12 Thumbnail themes + 6 FX layers, 16 Soundboard SFX category filter, **0 JS console errors**, **0 HTTP 4xx/5xx errors**, and visual inspection of captured screenshot.
