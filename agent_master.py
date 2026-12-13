"""5-Agent True Closed-Loop Ultra Recording Studio Mastering Council & Parallel Ultra 3-Way Shootout."""

from __future__ import annotations

import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List

from advisor import LEARNING_FILE, LEARNING_LOCK, AudioAdvice, _load_store, advice_to_options, diagnose_and_advise
from analyzer import AudioMetrics
from presets import ULTRA_STUDIO_PROFILES, ProcessingOptions, VoicePreset, select_noise_tier
from processor import ProcessResult, process_voice
from spectral_ai import PerceptualComparison, SpectralProfile, analyze_spectral_profile, compare_loudness_matched


@dataclass(frozen=True)
class AgentMasterResult:
    """Result of an autonomous closed-loop multi-agent super-quality mastering session."""

    advice: AudioAdvice
    final_result: ProcessResult
    iterations: int
    all_qc_passed: bool
    reasoning_trace: List[str]
    master_quality_score: int = 95
    snr_improvement_db: float = 0.0
    after_spectral: SpectralProfile | None = None
    final_options: ProcessingOptions | None = None
    perceptual_comparison: PerceptualComparison | None = None
    ultra_studio: bool = False
    plosives_tamed: int = 0
    breaths_attenuated: int = 0
    best_pass_selected: int = 1
    rolled_back: bool = False


@dataclass(frozen=True)
class ShootoutVariant:
    """One broadcast-certified Ultra Studio candidate generated during a 3-Way AI Studio Shootout."""

    variant_id: str
    label: str
    tagline: str
    tone: str
    denoise_mode: str
    ai_mix_pct: int
    result: ProcessResult
    perceptual_comparison: PerceptualComparison | None = None
    master_quality_score: int = 92
    all_qc_passed: bool = True
    ultra_studio: bool = True
    plosives_tamed: int = 0
    breaths_attenuated: int = 0


@dataclass(frozen=True)
class ShootoutResult:
    """Complete 3-Way AI Studio Shootout package."""

    advice: AudioAdvice
    variants: List[ShootoutVariant]
    recommended_id: str


def _compute_master_quality_score(
    res: ProcessResult,
    after_spec: SpectralProfile,
    all_qc_passed: bool,
) -> int:
    """Holistic 0-100 Studio Master Quality Score (Broadcast QC + Spectral Balance + Clean Floor + Healthy Dynamics)."""
    score = 100.0
    if not all_qc_passed:
        failed_n = sum(1 for c in res.qc_checks if not c.passed)
        score -= failed_n * 14.0
    score -= max(0.0, (100 - after_spec.timbre_score) * 0.28)
    if res.after.noise_floor_db > -52.0:
        score -= min(14.0, (res.after.noise_floor_db - (-52.0)) * 0.9)
    if res.after.crest_factor_db < 7.0 and res.after.rms_db > -45.0:
        score -= (7.0 - res.after.crest_factor_db) * 2.5
    if res.after.true_peak_dbtp <= -0.95:
        score = min(100.0, score + 1.5)
    return int(max(40, min(100, round(score))))


def _composite_pass_objective(
    q_score: int,
    perc: PerceptualComparison,
    failed_qc_count: int,
) -> float:
    """Objective score J used to select the strictly best pass & guard against multi-pass regressions."""
    reg_pen = 12.0 if perc.net_improvement <= -1.5 else 0.0
    return round(
        0.45 * float(q_score)
        + 0.40 * float(perc.after_score)
        + 0.15 * float(perc.naturalness_pct)
        - 25.0 * float(failed_qc_count)
        - reg_pen,
        2,
    )


def _dedupe_filters(filters: tuple[str, ...]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: List[str] = []
    for f in filters:
        if f and f not in seen:
            seen.add(f)
            out.append(f)
    return tuple(out)


def _read_dna_and_prefs(preset_name: str, store_path: Path = LEARNING_FILE) -> tuple[Dict[str, float], Dict[str, Any]]:
    with LEARNING_LOCK:
        store = _load_store(store_path)
    dna = {k: float(v) for k, v in (store.get("dna_traits") or {}).items()}
    prefs = dict((store.get("preferences") or {}).get(preset_name) or {})
    return dna, prefs


def run_agentic_master(
    input_path: str | Path,
    preset: VoicePreset,
    output_path: str | Path,
    *,
    user_overrides: ProcessingOptions | None = None,
    respect_user_engine: bool = False,
    ultra_studio: bool = True,
    max_iterations: int = 3,
    store_path: Path = LEARNING_FILE,
) -> AgentMasterResult:
    """5-Agent True Closed-Loop Ultra Recording Studio Mastering Council:
    Agent 1 (Acoustic/Spectral/Plosive/Sibilance/Hum Diagnostician)
    -> Agent 2 (Creator-DNA-Modulated 4-Tier Neural Booth + Ultra Studio Console Architect)
    -> Agent 3 (Best-Pass Staged Broadcast QC + Loudness-Matched Perceptual Critic & Regression Rollback)
    """
    trace: List[str] = []
    out_path = Path(output_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    max_iters = max(1, min(4, int(max_iterations)))

    # --- AGENT 1: DEEP ACOUSTIC, SPECTRAL, PLOSIVE, SIBILANCE & HUM DIAGNOSTICIAN ---
    advice = diagnose_and_advise(input_path, preset.name, store_path=store_path)
    spec = advice.spectral or {}
    f0 = float(spec.get("f0_hz", 145.0))
    reg = str(spec.get("voice_register", "Natural"))
    hum_hz = spec.get("detected_hum_hz")
    timbre_before = int(spec.get("timbre_score", 85))
    raw_floor = float(advice.metrics.get("noise_floor_db", -55.0))
    hum_msg = f" | {hum_hz}Hz Hum" if hum_hz else ""
    pop_msg = f" | {advice.plosives_detected} Plosives" if advice.plosives_detected else ""
    sib_msg = f" | Sib +{advice.sibilance_spike_db:.1f}dB" if advice.sibilance_spike_db >= 5.0 else ""
    trace.append(
        f"[Agent 1 · Diagnostician] Health {advice.health_score}/100 ({advice.grade}) | "
        f"Timbre {timbre_before}/100 | Pitch F0={f0:.0f} Hz ({reg}) | "
        f"Raw {advice.metrics['integrated_lufs']:.1f} LUFS, Floor {raw_floor:.1f} dB{hum_msg}{pop_msg}{sib_msg}."
    )

    # --- AGENT 2: CREATOR-DNA-ADAPTIVE ULTRA RECORDING STUDIO ARCHITECT ---
    dna, learned_prefs = _read_dna_and_prefs(preset.name, store_path=store_path)
    nat_dna = max(-1.0, min(1.0, float(dna.get("audio_naturalness", 0.0))))
    energy_dna = max(-1.0, min(1.0, float(dna.get("energy_pacing", 0.0))))

    opts = advice_to_options(advice)
    uprof = ULTRA_STUDIO_PROFILES.get(preset.name, ULTRA_STUDIO_PROFILES["youtube"])

    # Honor explicit ultra_studio flag cleanly (decoupled from respect_user_engine!)
    if respect_user_engine and user_overrides is not None:
        use_ultra = bool(user_overrides.ultra_studio)
    else:
        use_ultra = bool(ultra_studio)

    dna_notes: List[str] = []
    if use_ultra:
        u_mode, u_mix = select_noise_tier(raw_floor, nat_dna=nat_dna, preset_name=preset.name)
        base_str = float(uprof["strength"])
        u_str = round(max(0.30, min(0.74, base_str - 0.14 * nat_dna)), 2)
        u_sheen = str(uprof["sheen"])
        u_ref = str(uprof["ref"])
        u_debreath_max = round(max(6.5, min(11.5, 10.0 - 2.5 * nat_dna)), 1)
        u_comp_scale = round(max(0.75, min(1.20, 1.0 + 0.12 * energy_dna - 0.08 * nat_dna)), 2)

        # Blend learned user preference smoothly into Ultra Studio (without overriding clean-booth air guard!)
        if learned_prefs and (learned_prefs.get("likes", 0) >= 1 or learned_prefs.get("dislikes", 0) >= 1):
            if u_mode != "off":
                pref_mix = float(learned_prefs.get("preferred_ai_mix", u_mix))
                u_mix = round(max(0.24, min(0.95, 0.65 * u_mix + 0.35 * pref_mix)), 2)
                dna_notes.append(f"learned mix={int(round(u_mix * 100))}%")
            if learned_prefs.get("preferred_tone") == "velvet_relaxing" and preset.name not in ("shorts_reels", "streaming_gaming"):
                u_ref = "velvet_audiobook_acx"
                dna_notes.append("learned Velvet curve")

        if abs(nat_dna) >= 0.20:
            if nat_dna >= 0.45 and preset.name not in ("shorts_reels", "streaming_gaming"):
                u_ref = "velvet_audiobook_acx"
                if u_sheen == "subtle":
                    u_sheen = "warm"
            dna_notes.append(f"DNA naturalness={nat_dna:+.2f} -> ref_str={int(round(u_str * 100))}%, debreath<={u_debreath_max}dB")

        opts = replace(
            opts,
            denoise_mode=u_mode,
            ai_mix=u_mix,
            dereverb=False,
            multiband=False,
            deplosive=True,
            debreath=True,
            dynamic_resonance_tamer=True,
            dynamic_deess=True,
            serial_studio_comp=True,
            ultra_studio=True,
            analog_sheen=u_sheen,
            reference_profile=u_ref,
            reference_match_strength=u_str,
            serial_comp_scale=u_comp_scale,
            debreath_max_atten_db=u_debreath_max,
        )
    else:
        opts = replace(
            opts,
            ultra_studio=False,
            serial_studio_comp=False,
            deplosive=False,
            debreath=False,
            dynamic_deess=False,
            multiband=preset.use_multiband,
            reference_profile=None,
        )

    if user_overrides is not None:
        new_mode = user_overrides.denoise_mode if (respect_user_engine and user_overrides.denoise_mode) else opts.denoise_mode
        new_mix = user_overrides.ai_mix if (respect_user_engine and user_overrides.ai_mix is not None) else opts.ai_mix
        new_tone = user_overrides.tone if (respect_user_engine and user_overrides.tone) else opts.tone
        new_repair = user_overrides.repair if (respect_user_engine and user_overrides.repair is not None) else opts.repair
        new_dereverb = (
            False
            if new_mode in ("gtcrn_ultra", "gtcrn_ensemble", "off")
            else (user_overrides.dereverb if (respect_user_engine and user_overrides.dereverb is not None) else opts.dereverb)
        )
        new_mb = user_overrides.multiband if (respect_user_engine and user_overrides.multiband is not None) else opts.multiband
        new_ref = user_overrides.reference_profile if user_overrides.reference_profile else (opts.reference_profile if use_ultra else None)
        new_ref_str = user_overrides.reference_match_strength if user_overrides.reference_profile else opts.reference_match_strength
        new_sheen = user_overrides.analog_sheen if (respect_user_engine or user_overrides.analog_sheen == "off") else (opts.analog_sheen if use_ultra else user_overrides.analog_sheen)
        opts = replace(
            opts,
            denoise_mode=new_mode,
            ai_mix=new_mix,
            tone=new_tone,
            repair=new_repair,
            dereverb=new_dereverb,
            multiband=new_mb,
            creative_fx=user_overrides.creative_fx,
            pitch_semitones=user_overrides.pitch_semitones,
            speed=user_overrides.speed,
            trim_start=user_overrides.trim_start,
            trim_end=user_overrides.trim_end,
            trim_silence=user_overrides.trim_silence if user_overrides.trim_silence is not None else opts.trim_silence,
            debreath=user_overrides.debreath if respect_user_engine else (True if use_ultra else user_overrides.debreath),
            deplosive=user_overrides.deplosive if respect_user_engine else (True if use_ultra else user_overrides.deplosive),
            dynamic_resonance_tamer=user_overrides.dynamic_resonance_tamer if respect_user_engine else (True if use_ultra else user_overrides.dynamic_resonance_tamer),
            dynamic_deess=user_overrides.dynamic_deess if respect_user_engine else (True if use_ultra else user_overrides.dynamic_deess),
            serial_studio_comp=user_overrides.serial_studio_comp if respect_user_engine else (True if use_ultra else user_overrides.serial_studio_comp),
            ultra_studio=use_ultra,
            analog_sheen=new_sheen,
            reference_profile=new_ref,
            reference_match_strength=new_ref_str,
        )

    fx_note = f", FX={opts.creative_fx}" if opts.creative_fx and opts.creative_fx != "none" else ""
    dna_tag = f" | DNA({'; '.join(dna_notes)})" if dna_notes else ""
    ultra_tag = (
        f"ULTRA STUDIO ({opts.reference_profile}@{int(round(opts.reference_match_strength * 100))}%, 1176->LA-2A x{opts.serial_comp_scale:.2f}, De-Plosive+De-Breath, 4x Sheen={opts.analog_sheen})"
        if opts.ultra_studio
        else f"Tone={opts.tone}"
    )
    trace.append(
        f"[Agent 2 · Architect] Engine={opts.denoise_mode} ({int(round((opts.ai_mix or 0.0) * 100))}%), "
        f"{ultra_tag}{fx_note}, F0 Rumble Cut={opts.highpass_override_hz or preset.highpass_hz} Hz{dna_tag}."
    )

    # --- AGENT 3: TRUE CLOSED-LOOP BEST-PASS STAGED QC & PERCEPTUAL CRITIC ---
    active_preset = preset
    active_opts = opts
    raw_before = AudioMetrics(**advice.metrics)
    iterations = 0
    best_cand: Dict[str, Any] | None = None

    with tempfile.TemporaryDirectory(prefix="aura_agent_passes_") as stage_dir:
        stage_root = Path(stage_dir)
        out_ext = out_path.suffix or f".{preset.default_format}"

        for attempt in range(1, max_iters + 1):
            iterations = attempt
            stage_file = stage_root / f"pass_{attempt}{out_ext}"
            res = process_voice(input_path, active_preset, stage_file, options=active_opts, before_metrics=raw_before)
            after_spec = analyze_spectral_profile(stage_file)
            failed_qc = [c for c in res.qc_checks if not c.passed]
            all_qc_ok = len(failed_qc) == 0
            q_score = _compute_master_quality_score(res, after_spec, all_qc_ok)
            perc = compare_loudness_matched(input_path, stage_file, target_profile=active_opts.reference_profile)
            obj_j = _composite_pass_objective(q_score, perc, len(failed_qc))

            cand = {
                "attempt": attempt,
                "path": stage_file,
                "res": res,
                "after_spec": after_spec,
                "all_qc_ok": all_qc_ok,
                "q_score": q_score,
                "perc": perc,
                "obj_j": obj_j,
                "opts": active_opts,
            }
            if best_cand is None or obj_j > best_cand["obj_j"]:
                best_cand = cand

            # Evaluate genuine perceptual issues on EVERY pass (zero false-green masking on final pass!)
            perceptual_issues: List[str] = []
            can_escalate_noise = (
                not respect_user_engine
                and raw_floor > -52.0
                and res.after.noise_floor_db > -50.0
                and active_opts.denoise_mode in ("ai", "gtcrn_ensemble")
            )
            if can_escalate_noise:
                perceptual_issues.append(f"residual noise floor {res.after.noise_floor_db:.1f} dB")

            # Respect active reference_profile brightness so Agent 3 doesn't fight crisp_youtube_creator!
            harsh_thr = 3.4 if active_opts.reference_profile == "crisp_youtube_creator" else 2.6
            mud_thr = 3.4 if active_opts.reference_profile == "studio_broadcast_u87" else 2.8
            need_harsh_polish = after_spec.harshness_excess_db >= harsh_thr
            need_sib_polish = after_spec.sibilance_excess_db >= 3.2
            need_mud_polish = after_spec.mud_excess_db >= mud_thr
            if need_harsh_polish:
                perceptual_issues.append(f"post-master 3.2 kHz harshness (+{after_spec.harshness_excess_db:.1f} dB)")
            if need_sib_polish:
                perceptual_issues.append(f"post-master sibilance (+{after_spec.sibilance_excess_db:.1f} dB)")
            if need_mud_polish:
                perceptual_issues.append(f"post-master 290 Hz mud (+{after_spec.mud_excess_db:.1f} dB)")

            acx_failed = any(c.name == "ACX RMS Range" for c in failed_qc)
            over_compressed = not acx_failed and res.after.crest_factor_db < 6.8 and res.after.rms_db > -45.0
            if over_compressed:
                perceptual_issues.append(f"over-dense dynamics (crest {res.after.crest_factor_db:.1f} dB)")

            perceptual_regressed = perc.net_improvement <= -1.5 and perc.naturalness_pct < 78
            if perceptual_regressed:
                perceptual_issues.append(f"perceptual regression ({perc.net_improvement:+.1f} pts, naturalness {perc.naturalness_pct}%)")

            if not failed_qc and not perceptual_issues:
                trace.append(
                    f"[Agent 3 · Critic Pass {attempt}] ALL BROADCAST & PERCEPTUAL GATES PASSED — "
                    f"J={obj_j:.1f} | Master Quality {q_score}/100 | Perceptual {perc.before_score}->{perc.after_score} ({perc.net_improvement:+.1f}, {perc.verdict}) | "
                    f"Naturalness {perc.naturalness_pct}% | {res.after.integrated_lufs:.1f} LUFS, {res.after.true_peak_dbtp:.2f} dBTP."
                )
                break

            issue_parts = [f"{c.name} ({c.detail})" for c in failed_qc] + perceptual_issues
            if attempt >= max_iters:
                trace.append(
                    f"[Agent 3 · Critic Pass {attempt}] Completed max passes (J={obj_j:.1f}; remaining notes: {'; '.join(issue_parts)})."
                )
                break

            trace.append(f"[Agent 3 · Critic Pass {attempt}] J={obj_j:.1f} | Refining: {'; '.join(issue_parts)}. Self-correcting...")

            prev_preset = active_preset
            prev_opts = active_opts
            new_lufs = active_preset.target_lufs
            new_tp = active_preset.target_true_peak
            new_ratio = active_preset.comp_ratio
            new_comp_scale = active_opts.serial_comp_scale
            extra_eq: List[str] = list(active_opts.adaptive_eq_filters)
            new_mode = active_opts.denoise_mode
            new_mix = active_opts.ai_mix
            new_dereverb = active_opts.dereverb
            new_ref_str = active_opts.reference_match_strength

            for c in failed_qc:
                if c.name == "True Peak Ceiling":
                    new_tp = active_preset.target_true_peak - 0.5
                    trace.append(f"  -> Tightening true-peak ceiling to {new_tp:.1f} dBTP.")
                elif c.name == "Integrated Loudness":
                    diff = preset.target_lufs - res.after.integrated_lufs
                    new_lufs = active_preset.target_lufs + max(-1.5, min(1.5, diff * 0.65))
                    trace.append(f"  -> Nudging loudness target to {new_lufs:.1f} LUFS.")
                elif c.name == "ACX RMS Range":
                    if res.after.rms_db < (preset.min_rms_db or -23.0):
                        new_ratio = min(4.0, active_preset.comp_ratio + 0.6)
                        new_comp_scale = min(1.40, round(new_comp_scale + 0.22, 2))
                        new_lufs = min(-18.5, active_preset.target_lufs + 1.0)
                        trace.append(f"  -> Lifting ACX RMS (comp_scale={new_comp_scale:.2f}, target={new_lufs:.1f} LUFS).")
                    else:
                        new_comp_scale = max(0.55, round(new_comp_scale - 0.22, 2))
                        new_lufs = max(-22.0, active_preset.target_lufs - 1.0)
                        trace.append(f"  -> Lowering ACX RMS (comp_scale={new_comp_scale:.2f}, target={new_lufs:.1f} LUFS).")

            if perceptual_regressed and not respect_user_engine:
                new_ref_str = max(0.25, round(new_ref_str - 0.18, 2))
                if new_mix is not None and new_mode != "off":
                    new_mix = max(0.25, round(new_mix - 0.15, 2))
                trace.append(f"  -> Guarding naturalness: softening reference match to {int(round(new_ref_str * 100))}% & AI mix.")

            if can_escalate_noise and not perceptual_regressed:
                if new_mode == "ai":
                    new_mode = "gtcrn_ensemble"
                    new_mix = max(0.76, float(new_mix or 0.72))
                    new_dereverb = False
                    trace.append("  -> Escalating noise engine: RNNoise -> Dual-Neural Hybrid 48 kHz (GTCRN + RNNoise).")
                elif new_mode == "gtcrn_ensemble":
                    new_mode = "gtcrn_ultra"
                    new_mix = 0.90
                    new_dereverb = False
                    trace.append("  -> Escalating noise engine: Dual-Neural Hybrid -> GTCRN Deep ONNX Rescue (90%).")

            cut_depth = 1.8 if attempt == 1 else 2.8
            if need_harsh_polish:
                extra_eq = [f for f in extra_eq if "f=3350:" not in f]
                extra_eq.append(f"equalizer=f=3350:t=q:w=1.5:g=-{cut_depth:.1f}")
                trace.append(f"  -> Applying anti-fatigue polish (-{cut_depth:.1f} dB @ 3.35 kHz).")
            if need_sib_polish:
                extra_eq = [f for f in extra_eq if "f=7000:" not in f]
                extra_eq.append(f"equalizer=f=7000:t=q:w=1.8:g=-{cut_depth - 0.2:.1f}")
                trace.append(f"  -> Applying silky post-master de-ess (-{cut_depth - 0.2:.1f} dB @ 7.0 kHz).")
            if need_mud_polish:
                extra_eq = [f for f in extra_eq if "f=275:" not in f]
                extra_eq.append(f"equalizer=f=275:t=q:w=1.4:g=-{cut_depth - 0.2:.1f}")
                trace.append(f"  -> Tightening residual low-mid boxiness (-{cut_depth - 0.2:.1f} dB @ 275 Hz).")
            if over_compressed:
                new_ratio = max(1.6, round(active_preset.comp_ratio - 0.6, 1))
                new_comp_scale = max(0.55, round(new_comp_scale - 0.25, 2))
                trace.append(f"  -> Softening studio dynamics (serial_scale={new_comp_scale:.2f}, ratio={new_ratio:.1f}:1) for open vocal breathing.")

            active_preset = replace(active_preset, target_lufs=new_lufs, target_true_peak=new_tp, comp_ratio=new_ratio)
            active_opts = replace(
                active_opts,
                denoise_mode=new_mode,
                ai_mix=new_mix,
                dereverb=new_dereverb,
                reference_match_strength=new_ref_str,
                serial_comp_scale=new_comp_scale,
                adaptive_eq_filters=_dedupe_filters(tuple(extra_eq)),
            )
            if active_preset == prev_preset and active_opts == prev_opts:
                break

        assert best_cand is not None
        shutil.copy2(best_cand["path"], out_path)
        win_res: ProcessResult = replace(best_cand["res"], output_path=str(out_path))
        win_spec: SpectralProfile = best_cand["after_spec"]
        win_perc: PerceptualComparison = best_cand["perc"]
        win_opts: ProcessingOptions = best_cand["opts"]
        win_q: int = best_cand["q_score"]
        win_ok: bool = best_cand["all_qc_ok"]
        win_pass: int = best_cand["attempt"]
        rolled_back = win_pass < iterations

        if rolled_back:
            trace.append(
                f"[Agent 3 · Best-Pass Rollback] Pass {win_pass} beat Pass {iterations} on composite quality "
                f"(J={best_cand['obj_j']:.1f}, Perceptual {win_perc.after_score}, Naturalness {win_perc.naturalness_pct}%) -> rolled back to Pass {win_pass}!"
            )

        snr_gain = round(max(0.0, raw_floor - win_res.after.noise_floor_db), 1)
        return AgentMasterResult(
            advice=advice,
            final_result=win_res,
            iterations=iterations,
            all_qc_passed=win_ok,
            reasoning_trace=trace,
            master_quality_score=win_q,
            snr_improvement_db=snr_gain,
            after_spectral=win_spec,
            final_options=win_opts,
            perceptual_comparison=win_perc,
            ultra_studio=win_opts.ultra_studio,
            plosives_tamed=win_res.plosives_tamed,
            breaths_attenuated=win_res.breaths_attenuated,
            best_pass_selected=win_pass,
            rolled_back=rolled_back,
        )


def run_agentic_shootout(
    input_path: str | Path,
    preset: VoicePreset,
    output_dir: str | Path,
    job_prefix: str,
    *,
    ultra_studio: bool = True,
) -> ShootoutResult:
    """Agent 4: Produce 3 distinct parallel Ultra Recording Studio masters & rank objectively by Perceptual + QC score."""
    advice = diagnose_and_advise(input_path, preset.name)
    base_opts = advice_to_options(advice)
    raw_before = AudioMetrics(**advice.metrics)
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = preset.default_format

    dna, _ = _read_dna_and_prefs(preset.name)
    nat_dna = float(dna.get("audio_naturalness", 0.0))
    noise_floor = float(advice.metrics.get("noise_floor_db", -55.0))
    velvet_mode, velvet_mix = ("off", 0.0) if noise_floor <= -60.0 else ("ai", 0.34 if noise_floor <= -54.0 else 0.62)
    bcast_mode, bcast_mix = select_noise_tier(noise_floor, nat_dna=0.0, preset_name=preset.name)

    specs = [
        (
            "velvet_natural",
            "🌙 Velvet Ultra Studio",
            "Warm Neumann silk + Velvet ACX 10-band curve + 4× warm tape sheen + De-Plosive/De-Breath.",
            replace(
                base_opts,
                denoise_mode=velvet_mode,
                ai_mix=velvet_mix,
                tone="velvet_relaxing",
                dereverb=False,
                multiband=not ultra_studio,
                creative_fx="none",
                ultra_studio=ultra_studio,
                deplosive=ultra_studio,
                debreath=ultra_studio,
                dynamic_deess=ultra_studio,
                serial_studio_comp=ultra_studio,
                analog_sheen="warm" if ultra_studio else "subtle",
                reference_profile="velvet_audiobook_acx" if ultra_studio else None,
                reference_match_strength=0.48,
            ),
        ),
        (
            "broadcast_pro",
            "🎙 Broadcast Ultra Studio",
            "Crisp/U87 10-band studio reference + 0 VU Serial 1176→LA-2A + 4× True-Peak ASC Limiter.",
            replace(
                base_opts,
                denoise_mode=bcast_mode,
                ai_mix=bcast_mix,
                tone="warm_radio" if preset.name in ("podcast", "broadcast_tv") else "crisp_youtube",
                dereverb=False,
                multiband=not ultra_studio,
                creative_fx="none",
                ultra_studio=ultra_studio,
                deplosive=ultra_studio,
                debreath=ultra_studio,
                dynamic_deess=ultra_studio,
                serial_studio_comp=ultra_studio,
                analog_sheen="subtle",
                reference_profile="studio_broadcast_u87" if preset.name in ("podcast", "broadcast_tv") else "crisp_youtube_creator",
                reference_match_strength=0.56,
            ),
        ),
        (
            "gtcrn_ultrapure",
            "🧠⚡ Dual-Neural Ultra Rescue",
            "Parallel GTCRN ONNX + RNNoise 48 kHz + Silero-VAD Air + Auto De-Hum + full Ultra Mastering.",
            replace(
                base_opts,
                denoise_mode="gtcrn_ensemble" if noise_floor < -40.0 else "gtcrn_ultra",
                ai_mix=0.86 if noise_floor > -48.0 else 0.74,
                tone=preset.default_tone,
                dereverb=False,
                multiband=not ultra_studio,
                creative_fx="none",
                ultra_studio=ultra_studio,
                deplosive=ultra_studio,
                debreath=ultra_studio,
                dynamic_deess=ultra_studio,
                serial_studio_comp=ultra_studio,
                analog_sheen="subtle",
                reference_profile=str(ULTRA_STUDIO_PROFILES.get(preset.name, ULTRA_STUDIO_PROFILES["youtube"])["ref"]) if ultra_studio else None,
                reference_match_strength=0.55,
            ),
        ),
    ]

    def _run_one(spec_tuple: tuple[str, str, str, ProcessingOptions]) -> tuple[ShootoutVariant, float]:
        vid, label, tagline, opts = spec_tuple
        dst = out_dir / f"{job_prefix}_shootout_{vid}.{ext}"
        active_p = preset
        res = process_voice(input_path, active_p, dst, options=opts, before_metrics=raw_before)
        # 1-retry closed-loop broadcast QC guard if Pass 1 misses LUFS or TP
        if not all(c.passed for c in res.qc_checks):
            nl = active_p.target_lufs
            ntp = active_p.target_true_peak
            for c in res.qc_checks:
                if not c.passed and c.name == "True Peak Ceiling":
                    ntp -= 0.5
                elif not c.passed and c.name == "Integrated Loudness":
                    nl += max(-1.5, min(1.5, (preset.target_lufs - res.after.integrated_lufs) * 0.65))
            res = process_voice(input_path, replace(active_p, target_lufs=nl, target_true_peak=ntp), dst, options=opts, before_metrics=raw_before)
        aspec = analyze_spectral_profile(dst)
        qc_ok = all(c.passed for c in res.qc_checks)
        q_sc = _compute_master_quality_score(res, aspec, qc_ok)
        perc = compare_loudness_matched(input_path, dst, target_profile=opts.reference_profile)
        obj = _composite_pass_objective(q_sc, perc, sum(1 for c in res.qc_checks if not c.passed))
        # Mild Creator DNA tie-break
        if vid == "velvet_natural" and nat_dna > 0.25:
            obj += 2.0 * nat_dna
        elif vid == "gtcrn_ultrapure" and (noise_floor > -48.0 or nat_dna < -0.25):
            obj += 2.0
        var = ShootoutVariant(
            variant_id=vid,
            label=label,
            tagline=tagline,
            tone=opts.tone or preset.default_tone,
            denoise_mode=opts.denoise_mode,
            ai_mix_pct=int(round((opts.ai_mix or 0.0) * 100)),
            result=res,
            perceptual_comparison=perc,
            master_quality_score=q_sc,
            all_qc_passed=qc_ok,
            ultra_studio=opts.ultra_studio,
            plosives_tamed=res.plosives_tamed,
            breaths_attenuated=res.breaths_attenuated,
        )
        return var, obj

    with ThreadPoolExecutor(max_workers=3) as pool:
        scored = list(pool.map(_run_one, specs))

    variants = [v for v, _ in scored]
    rec_id = max(scored, key=lambda pair: pair[1])[0].variant_id
    return ShootoutResult(advice=advice, variants=variants, recommended_id=rec_id)
