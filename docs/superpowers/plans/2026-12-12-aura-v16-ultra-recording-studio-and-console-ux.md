# AURA Content Studio v16 — Ultra Recording Studio Mastering & Flagship Mastering Console UX Plan

> **For agentic workers:** Executed sequentially with strict regression testing across all 13 suites (`run_all_tests.py`) and zero DOM ID loss (`test_ui_and_webm.py`).

**Goal:** Upgrade **`✨ Apply & Master Now`** to genuine recording-studio mastering quality (De-Plosive + Surgical De-Breath + Auto-Calibrated Dynamic Sibilance & Resonance Soothe + 10-Band Reference Match + 0 VU Post-EQ Gain Staging + Serial 1176 FET → LA-2A Optical Compression + Unity 4× Console Sheen + 4× True-Peak Limiter) AND transform `web/index.html` into an intentional, clutter-free **Flagship Mastering Console** (*Anodized Obsidian* dark / *Daylight Drafting Desk* light).

**Architecture:** Pure local Python 3.14.8 + NumPy 2.5.3 + ONNX Runtime + `faster-whisper` + bundled FFmpeg 7.1 + Pillow 12.3, zero external cloud APIs, zero scipy/librosa/soundfile.

## Global Constraints
- Windows PowerShell 5.1; zero scipy/librosa/soundfile; pure stdlib + NumPy + FFmpeg 7.1.
- Preserve 100% of all 317 existing HTML element IDs and all 20 AI Director coach selectors (`test_ui_and_webm.py` must pass `0 missing` + `node --check` exit `0`).
- Maintain full backward compatibility across all 12 prior regression suites (`v1` → `v15`) while adding Suite #13 (`test_v16_ultra_studio_ux.py`).
- All Ultra Studio runs on a 6s clip must pass broadcast QC in `< 12s`.

---

## Phase 1 — Ultra Recording Studio DSP Engine (`ultra_studio=True`)

### Task 1: De-Plosive Transient Shield (`deplosive.py`)
- **Create:** `C:\dev\voice-studio\deplosive.py`
- **Produces:** `PlosiveEvent`, `DePlosiveResult`, `apply_deplosive_array(audio_48k, sr=48000, cutoff_hz=140.0, min_atten_db=6.0, max_atten_db=13.5, max_burst_ms=125.0) -> tuple[np.ndarray, list[PlosiveEvent]]`, `deplosive_audio_file(...)`.
- **Method:** Memory-safe overlap-save chunked zero-phase FFT crossover (`blk=524288`, `pad=8192`, `122–168 Hz` cosine transition) + 4-cue psychoacoustic discriminator (level gate, `<140 Hz vs 200–1500 Hz >= 6 dB`, transient jump `>= 5.5 dB`, `15–125 ms` aerodynamic sub-fundamental ratio) attenuating ONLY `lf_sig` (`-6` to `-13.5 dB` via 8 ms raised-cosine ramps) while leaving deep baritone vowels and short close-mic nasals untouched (`+0.00 dB`).

### Task 2: Ultra Studio Options & 9-Target Matrix (`presets.py`)
- **Modify:** `C:\dev\voice-studio\presets.py`
- **Produces:** Add `deplosive: bool = False`, `dynamic_deess: bool = False`, `serial_studio_comp: bool = False`, `ultra_studio: bool = False` to `ProcessingOptions`, and `ULTRA_STUDIO_PROFILES: Dict[str, dict]` covering all 9 targets (`youtube`, `podcast`, `audiobook`, `voicememo`, `shorts_reels`, `course_tutorial`, `streaming_gaming`, `broadcast_tv`, `relaxing_story`) with empirically verified reference curve, match strength (`0.48–0.58`), console sheen (`subtle`/`warm`), 1176 FET, and LA-2A Optical parameters.

### Task 3: Zero-I/O In-Memory Pre-Clean Pipeline (`debreath.py`, `neural_enhancer.py`)
- **Modify:** `C:\dev\voice-studio\debreath.py`, `C:\dev\voice-studio\neural_enhancer.py`
- **Produces:**
  - `preclean_deplosive_debreath_file(src, dst, *, deplosive=True, debreath=True, ...)` in `debreath.py` (single decode/encode pass for `ai`/`off` denoise paths).
  - `deplosive: bool = False` & `plosives_tamed: int = 0` on `enhance_with_gtcrn_fullband()`, `enhance_with_gtcrn_rnnoise_ensemble()`, and `NeuralEnhanceResult` (runs `apply_deplosive_array` -> `apply_surgical_debreath_array` in-memory on the 48 kHz buffer).

### Task 4: Calibrated Dynamic Sibilance Soothe, Fixed Resonance Polarity & 10-Band Curves (`spectral_ai.py`, `eq_matcher.py`)
- **Modify:** `C:\dev\voice-studio\spectral_ai.py`, `C:\dev\voice-studio\eq_matcher.py`
- **Produces:**
  - Fix FFmpeg 7.1 `adynamicequalizer` `mode=cutabove` engage/recover polarity in `detect_dynamic_resonances()` (`attack=32, release=12` boxiness; `attack=24, release=8` harshness; `range=clip(p_db * 0.30, 1.0, 2.4)`).
  - `DynamicDeEssPlan` & `calibrate_dynamic_sibilance(audio_or_samples, sr=48000)` (`adynamicequalizer` at `6.2–7.8 kHz`, `attack=20, release=5, ratio=6.0`, auto-calibrated threshold between `p80*2.4` and `p97*0.35`).
  - Update `PerceptualComparison` & `compare_loudness_matched(before_path, after_path, *, target_profile=None)`: `p05` floor percentile, target-profile balance evaluation, plus `before_curve_10`, `after_curve_10`, `target_curve_10`, `band_centers_hz` for the FabFilter 10-band EQ canvas.
  - Add `estimate_post_eq_active_rms_db(samples_48k, eq_gains_db, hp_hz)` in `eq_matcher.py` for exact analytical `0 VU` (`-18 dBFS`) gain staging before serial compression.

### Task 5: Studio Console Chain, 4× True-Peak Limiter & Ultra Auto-Master (`processor.py`, `advisor.py`, `agent_master.py`, `app.py`)
- **Modify:** `C:\dev\voice-studio\processor.py`, `C:\dev\voice-studio\advisor.py`, `C:\dev\voice-studio\agent_master.py`, `C:\dev\voice-studio\app.py`
- **Produces:**
  - Clean unity-gain 4× oversampled `ANALOG_SHEEN_CHAINS` (`asoftclip=tanh`, zero `aexciter` phase comb).
  - Unified Ultra chain in `process_voice()`: De-Plosive + De-Breath -> Neural Booth (`off` when treated `<= -60 dB`, `ai 38%` when `-60..-54 dB`, `gtcrn_ensemble` when `-54..-40 dB`, `gtcrn_ultra` when `> -40 dB`) -> Dynamic Sibilance Soothe + Dynamic Resonance Tamer -> 10-Band Reference Match (sibilance-safe `+1.0 dB` cap at 7.8 kHz, bypassing redundant static 4-band tone EQ) -> Analytical `0 VU` Trim -> Serial `1176 FET -> LA-2A Optical` -> 4× Console Sheen -> Hybrid Linear/Exact-Gain + 4× Oversampled True-Peak ASC Limiter + Native Safety Guard!
  - `ultra_studio: bool = True` default in `run_agentic_master()` and `/api/agent-master` (plus `ultra_studio=false` respected cleanly for Fast/Manual modes), returning `plosives_tamed`, `breaths_attenuated`, `ultra_studio`, and 10-band `perceptual_comparison` curves.
  - Bump server version to `16.0-ultra-studio-console`.

---

## Phase 2 — Flagship Mastering Console UI/UX Redesign (`web/index.html`)

### Task 6: Anodized Obsidian (Dark) & Daylight Drafting Desk (Light) Design System
- Replace generic purple/cyan radial SaaS blobs with bespoke mastering-console surfaces (`#0B0D11` / `#13161D` / `#1B1F29` / `#080A0E` OLED wells, Warm VU Amber `#F59E0B`, Oscilloscope Telemetry Teal `#2DD4BF`, Broadcast Emerald `#22C55E`) and matching light desk theme (`#F2F0EB` / `#FFFFFF` with intentionally dark `#11141B` OLED meter wells).
- Typography: `Plus Jakarta Sans` UI + `Space Grotesk` display + `JetBrains Mono` (`tabular-nums`) telemetry; `:focus-visible` amber rings + `prefers-reduced-motion` support; fix Tab 3 `.mode-switch` to `repeat(3, 1fr)`.

### Task 7: Compact Console Chrome & Tab 1 Progressive Disclosure (~532px Reclaimed Above Fold)
- Slim single-row header with `Ctrl+K` Command Palette pill, slim 5-studio rail with `1–5` key hints, single-row collapsible AI Director bar, fused Step Strip + Coach rail, collapsible `<details id="dynamicGuideDrawer">` guide drawer, and symmetrical **3×3 Target Matrix**.
- Organize Tab 1 advanced controls into **4 tactile Collapsible Studio Rack Drawers** (`#rackTone`, `#rackDenoise`, `#rackProfiles`, `#rackProduction`) with live active-feature counter badges, **Studio Quality Tier** selector (`Fast Draft` / `Broadcast Pro` / `🏆 Ultra Recording Studio` default), and **Simple / Pro Rack** switcher.
- Upgrade **`✨ Apply & Master Now — Ultra Recording Studio`** to send `ultra_studio=true` and run the full recording-studio chain in 1 click!

### Task 8: High-Impact Studio Telemetry & Keyboard-First UX
- **Live 5-Stage Mastering LED Console** (`#masteringProgressConsole`) during mastering with live elapsed timer.
- **Studio Master Certificate Card (`#masterCertificateCard`) + Interactive Catmull-Rom 10-Band FabFilter EQ Curve `<canvas id="eqCurveCanvas">`** with hover frequency/dB readout (and graceful 6-band + Tone Match Preview plotting).
- **Calibrated dBFS Peak-Hold & Clip-Latch Mic Meter** (`#vuWrap`, `#vuFill`, `#vuPeakHold`, `#vuClipLed`, `#vuDbReadout`) using `getFloatTimeDomainData`.
- **Keyboard Transport Shortcuts** (`Space`, `A`, `B`, `M`, `[`, `]`, `1`–`5`, `Esc`) + **`Ctrl+K` Command Palette Modal** (`#cmdPaletteModal`).
- **Studio Polish on Tabs 2–5**: Teleprompter amber eye-line reticle, Tab 3 collapsible Secondary FX rack (`#rackVideoFx`) + responsive Shorts cards, Tab 4 dark proofing stage + live aspect badge, Tab 5 native dark audio styling + category accents, and amber waveform playhead needles.

---

## Phase 3 — Verification (13-Suite Master Regression)
- Create `C:\dev\voice-studio\test_v16_ultra_studio_ux.py` (Suite #11) verifying:
  1. `v16.0-ultra-studio-console` health & capabilities
  2. `deplosive.py` empirical gate (`-10+ dB` on P/B pop, `±0.2 dB` on 120 Hz baritone vowel)
  3. `calibrate_dynamic_sibilance()` gate (`-4+ dB` on harsh 7 kHz `'S'`, `±0.2 dB` on airy vowels)
  4. Treated clean studio (`-66 dB` floor) Ultra Auto-Master -> auto-routes `off` denoise (100% air intact!), QC PASS, perceptual improvement `> 0`, 10-band curves present (`len == 10`)
  5. Noisy room (`-44 dB + 50 Hz hum`) Ultra Auto-Master -> auto-routes `gtcrn_ensemble`, QC PASS, `perceptual_comparison.before_curve_10` / `after_curve_10` / `target_curve_10` populated, `ultra_studio == True`
  6. Level invariance across Quiet (`-28 LUFS`) vs Hot (`-10 LUFS`) inputs under `ultra_studio=true`
  7. All v16 Console UX DOM elements present (`#masterCertificateCard`, `#eqCurveCanvas`, `#cmdPaletteModal`, `#masteringProgressConsole`, `#qualityTierBar`, `#rackTone`, `#rackDenoise`, `#rackProfiles`, `#rackProduction`, `#vuClipLed`, `.mode-switch` 3-col rule) + `test_ui_and_webm.py` (`0 missing` IDs, `node --check` exit `0`).
- Run full **13-Suite Master Regression Runner** (`python C:\dev\voice-studio\run_all_tests.py`) -> **13/13 PASS (exit code 0)**.
