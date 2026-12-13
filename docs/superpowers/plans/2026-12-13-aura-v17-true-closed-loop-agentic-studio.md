# AURA Content Studio v17 — True Closed-Loop Agentic Studio Implementation Plan

**Goal:** Eliminate every open-loop bypass, silent contract mismatch, and runtime defect discovered across all 3 parallel audit teams, turning **all 5 studios** (Voice, Teleprompter, Video/Montage/Shorts, Thumbnails, Soundboard) + **AI Production Director** into genuinely closed-loop, self-verifying, Creator-DNA-adaptive agentic pipelines.

---

## Phase 1 — Closed-Loop Audio Mastering, Creator DNA & Down-Chain Parity
1. **`presets.py`**: Add `serial_comp_scale: float = 1.0` to `ProcessingOptions`, add unified `select_noise_tier(noise_floor_db, nat_dna=0.0)` (`<= -60 dB -> off`), and add `preserve_video_audio_options(opts, ultra_studio=True)` so down-chain callers never strip v16 Ultra fields.
2. **`deplosive.py` & `debreath.py`**: Relative low-level plosive floor (`max(-50.0, speech_p85 - 14.0)`) + vectorized median context in `deplosive.py`; abort de-breath safely (return untouched audio) if Silero VAD fails instead of zeroing `vad_probs` in `debreath.py`.
3. **`eq_matcher.py` & `spectral_ai.py`**: Thread-safe `_REF_LOCK` across load-modify-save + `band_centers_hz` on `ToneMatchResult` + `sr < 29000` guard in `eq_matcher.py`; add `"Regression Detected"` verdict when `net_improvement < -1.5` in `spectral_ai.py`.
4. **`processor.py`**: Wire `serial_comp_scale` into Serial `1176 FET -> LA-2A Optical`; fix `skip_static_tone = bool(ff_options.ultra_studio and len(extra_eq) > 0)`; static `deesser` fallback if dynamic sibilance fails; codec-aware limiter headroom (`0.42 dB` for lossy `.mp3`/`.m4a`); upgrade `mix_voice_with_music()` to preserve v16 Ultra options & 4× oversampled limiter.
5. **`advisor.py`**: Use shared `select_noise_tier()`, add v16 plosive/sibilance/resonance diagnostics + health penalties + full (untruncated) insights, honor `preferred_denoise_mode` and dislike-only preferences, and update `advice_to_options()` & `DYNAMIC_GUIDES` to v16/v17 Ultra Studio.
6. **`agent_master.py`**:
   - **Best-Pass Staging + Perceptual Regression Rollback**: stage each pass to a temp file, run `compare_loudness_matched()` + `after_spec` + `qc` on EVERY pass (no final-pass masking!), score via composite `J`, select & copy best pass cleanly with rollback logging.
   - **Creator DNA & Learned Prefs in `ultra_studio=True`**: modulate `ai_mix`, `reference_match_strength`, `analog_sheen`, and `debreath` from `audio_naturalness`/`energy_pacing` while preserving clean-booth `"off"` air protection.
   - **Decouple `respect_user_engine` from killing `ultra_studio`** + honor explicit `user_overrides.ultra_studio=False` + adjust `serial_comp_scale` on `over_compressed`/`ACX RMS Range` retries.
   - **Parallel v16 Ultra 3-Way Shootout**: concurrent 3-variant Ultra Studio runs with QC self-correction, `perceptual_comparison`, `master_quality_score`, `plosives_tamed`, `breaths_attenuated`, and objective perceptual winner selection.
7. **`filler_cleaner.py`, `studio_mixer.py`, `podcast_duet.py`, `batch_season.py`**:
   - Fix P0 crash in `filler_cleaner.py:132` (`_codec_args(dst, get_preset("youtube"))`) + 12ms `afade` de-click.
   - Upgrade `studio_mixer.py` (`stitch_episode` uses `run_agentic_master` + 2-pass linear + 4× limiter; `generate_qc_certificate_html` upgraded from v10 to v17 Ultra Certificate).
   - Fix `podcast_duet.py` sync-destruction bug (`trim_silence=False`), parallelize Host/Guest mastering, retain `AgentMasterResult`s, constant-power pan, and 4× ASC stereo limiter.
   - Upgrade `batch_season.py` to propagate `ultra_studio`/v16 flags & include perceptual/plosive/breath metrics in JSON & HTML report.

---

## Phase 2 — Cross-Studio Closed-Loop Critics & Multimodal AI Director
8. **`video_qc.py` (NEW)**: Closed-loop `VideoQCReport` & `verify_rendered_video()` measuring real FFmpeg video vs audio stream durations (`av_sync_delta_ms`), resolution, `blackdetect` ratio, audio broadcast `check_compliance()`, and Shorts bounds (`[min_dur, 59.5s]`).
9. **`video_studio.py`, `montage_engine.py`, `shorts_factory.py`**:
   - Fix v16 Ultra kill-switch (`preserve_video_audio_options()`), fix 9:16 safe-zone collisions (Karaoke/Lower-Third/Waveform) + Arabic Karaoke safety, fix `shorts_factory.py` audio-less crash (`anullsrc`), cover GOP fallback, and empty `.ass` guard.
   - Run closed-loop `verify_rendered_video()` post-render with automatic audio QC remux retry (4× ASC limiter + `-c:v copy`) when post-mux AAC/SFX overshoots True Peak/LUFS, returning standardized `video_qc`, `all_qc_passed`, `quality_score`, `ultra_studio`, `reasoning_trace`.
10. **`thumbnail_studio.py`**:
    - Fix critical Arabic multi-line vertical reversal (wrap logical lines FIRST, then `_maybe_shape_arabic()` per line, plus `stamp_text` & Brand Kit footer).
    - Auto-step font down cleanly before truncating (`truncated: bool`).
    - Autonomous **Visual & CTR Critic (`ThumbnailQCReport`) + Closed-Loop Auto-Re-Render** (up to 3 passes): measures true WCAG 2.1 luminance contrast on exact pre-text backdrop crops + platform safe-zone checks; auto-boosts scrim / stroke / high-contrast pill backing and relocates safe-zone collisions until `wcag_min_contrast >= 4.5` & `safe_zone_passed`.
11. **`script_coach.py` (NEW) & `scripts_vault.py`**:
    - `analyze_script(body, archetype, target_wpm, language) -> ScriptCoachReport` (strip `[...]` cues, AR/EN WPM calibration, hook strength 0–100, run-on & draft filler warnings, Shorts 60s budget check, punchy 2–4w Thumbnail headline distillation, annotated teleprompter script) + atomic JSON writes in `scripts_vault.py`.
12. **`ai_director.py` & `app.py`**:
    - Fix `"AURA CREATOR STUDIO"` typo, word-boundary Unicode NLU (no false `"ai"`/`"edit"` matches), voice feedback double-counting, `"emerald_tech"` DNA, full v16 Ultra fields + `shorts_factory` across all 8 archetypes, all 11 bandits read + all 5 DNA traits active, real `harmony_score` + `coherence_checks`, `script_body` & `probe_clip_info()` multimodal perception.
    - Expose `POST /api/scripts/analyze`, full v17 telemetry on `/api/process`, `/api/agent-shootout`, `/api/batch-season`, `/api/stitch-episode`, `/api/podcast-duet`, `/api/video-studio`, `/api/montage`, `/api/shorts-factory`, `/api/thumbnail`, `/api/tone-match`, and bump `/api/health` to `17.0-agentic-closed-loop`.

---

## Phase 3 — Flagship Agentic Console Frontend Fixes & Full 5-Studio Agentic UX (`web/index.html`)
13. Fix all 3 P0 runtime breakages (`curveToArray10()` + true `BAND_CENTERS` for `#eqCurveCanvas` & `#previewToneMatchBtn`, real `before_pillars -> after_pillars` in `#certPillarsGrid`), fix `spotControlInTab()`, `sendFeedback()` (`too_robotic`/`too_noisy`), `extractViral()` auto-opening `#drawerAudiogram`, `openAudacity`, `deleteScriptBtn`, `prompterRecBtn` CTR sync, teleprompter font-aware scroll + RTL auto-dir, and stale labels.
14. Upgrade `runDirectorPlan()` (attach active media + `#scriptBodyInput` via `FormData`) & `applyDirectorBlueprint()` (wire ALL v16/v17 + `#sf*` + `#vsAudioPreset` controls); upgrade Shootout, Batch Season, Episode Stitch, Duet, and Manual Master UI; wire Delete Reference Profile, Reference Match Strength slider, Reset Creator DNA, Tab 2 **🧠 AI Audit Script**, Tab 3 **🧠 AI Inspect Video (VAD + BPM)** + Video QC cards, Tab 4 **Visual & CTR WCAG Contrast Certificate**, and Tab 5 AI Pick SFX badges — preserving 100% of all 366 existing HTML IDs!

---

## Phase 4 — Suite #14 (`test_v17_closed_loop_agentic.py`) & 14/14 Master Regression Verification
15. Add Suite #14 testing every single P0/P1 gate empirically (Best-Pass Rollback, DNA sensitivity in Ultra Studio, 0-double-count feedback, `filler_cleaner` real cut, Arabic multi-line thumbnail + adversarial WCAG bright-photo auto-re-render, Video/Montage/Shorts closed-loop `video_qc` + audio-less Short + GTCRN keeping Ultra Studio, `POST /api/scripts/analyze` AR/EN, Multimodal AI Director NLU + v16 blueprint, Parallel Ultra 3-Way Shootout, and live 10-band EQ dict-handling JS gate) and pass **14/14 suites** via `run_all_tests.py`.
