"""Studio Hybrid Engine: RNNoise AI + Repair + 3-Band Multiband + 2-Pass EBU R128."""

from __future__ import annotations

import json
import math
import re
import subprocess
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import List

from analyzer import AudioMetrics, QCCheck, analyze_audio, check_compliance, get_ffmpeg_exe
from creative_fx import build_pitch_speed_filters, get_creative_fx
from debreath import preclean_deplosive_debreath_file
from eq_matcher import compute_tone_match, estimate_post_eq_active_rms_db
from models import ensure_model, ffmpeg_escape_path
from neural_enhancer import enhance_with_gtcrn_fullband, enhance_with_gtcrn_rnnoise_ensemble
from presets import ULTRA_STUDIO_PROFILES, ProcessingOptions, VoicePreset, get_tone
from spectral_ai import _decode_representative_48k, calibrate_dynamic_sibilance, detect_dynamic_resonances

SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".wma", ".mp4", ".mkv", ".mov", ".webm"}

# Empirically Verified Unity-Gain 4x Oversampled Console Saturation (zero aexciter phase comb/sibilance lift!)
ANALOG_SHEEN_CHAINS: dict[str, tuple[str, ...]] = {
    "off": (),
    "subtle": (
        "volume=3.0dB",
        "asoftclip=type=tanh:threshold=1.0:param=1.20:output=1.62:oversample=4",
        "volume=-3.0dB",
    ),
    "warm": (
        "volume=4.5dB",
        "asoftclip=type=tanh:threshold=0.92:param=1.35:output=1.55:oversample=4",
        "volume=-4.5dB",
    ),
}
_SHEEN_SKIP_FX = {"vintage_tube_warmth", "broadcast_exciter", "walkie_talkie", "vintage_vinyl", "intercom_phone", "lofi_study"}


@dataclass(frozen=True)
class ProcessResult:
    """Summary of a completed studio mastering run."""

    input_path: str
    output_path: str
    preset_name: str
    engine_used: str
    stages_applied: List[str]
    before: AudioMetrics
    after: AudioMetrics
    qc_checks: List[QCCheck]
    plosives_tamed: int = 0
    breaths_attenuated: int = 0


def _db_to_linear(db: float) -> float:
    return min(1.0, max(0.0625, 10.0 ** (db / 20.0)))


def build_pre_chain(
    preset: VoicePreset,
    options: ProcessingOptions | None = None,
    *,
    dynamic_pre_filters: tuple[str, ...] = (),
    dynamic_pre_labels: tuple[str, ...] = (),
    extra_eq_filters: tuple[str, ...] = (),
    extra_stage_labels: tuple[str, ...] = (),
    vu_trim_db: float = 0.0,
    skip_static_tone: bool = False,
    skip_broad_adaptive_eq: bool = False,
) -> tuple[str, str, List[str]]:
    """Build the ordered studio filter chain prior to loudness normalization.

    Returns (filter_string, denoise_engine_used, list_of_stage_labels).
    """
    opts = options or ProcessingOptions()
    filters: List[str] = []
    stages: List[str] = []
    engine_used = "off"

    # Stage 1: Repair (de-clip + mouth-click removal + steep sub-sonic plosive cut)
    do_repair = preset.use_repair if opts.repair is None else opts.repair
    if do_repair:
        filters.append("adeclip")
        filters.append("adeclick=w=55:o=75:t=2.5")
        stages.append("De-Clip & Mouth-Click Repair")

    hp_hz = opts.highpass_override_hz or preset.highpass_hz
    filters.append(f"asubcut=cutoff={hp_hz}:order=6")
    stages.append(f"Plosive/Rumble Cut ({hp_hz} Hz)")
    if preset.lowpass_hz is not None:
        filters.append(f"lowpass=f={preset.lowpass_hz}:p=2")

    # Stage 2: Multi-Engine AI / DSP Noise Cancellation
    mode = opts.denoise_mode.lower()
    if mode in ("ai", "ai_extreme"):
        profile_key = "heavy" if mode == "ai_extreme" else preset.rnnoise_profile
        model_path = ensure_model(profile_key)
        if model_path is not None:
            mix = preset.ai_denoise_mix if opts.ai_mix is None else max(0.0, min(1.0, opts.ai_mix))
            esc_path = ffmpeg_escape_path(model_path)
            filters.append("aresample=48000")
            filters.append(f"arnndn=m='{esc_path}':mix={mix:.2f}")
            if mode == "ai_extreme":
                filters.append("anlmdn=s=0.002:p=0.002:r=0.006:m=15")
                engine_used = f"rnnoise_ai_extreme ({profile_key}, {int(round(mix * 100))}% + NLM)"
                stages.append(f"Extreme Dual-Stage AI Denoise ({int(round(mix * 100))}% + NLM)")
            else:
                engine_used = f"rnnoise_ai ({profile_key}, {int(round(mix * 100))}% mix)"
                stages.append(f"RNNoise Neural AI Denoise ({int(round(mix * 100))}%)")
        else:
            mode = "fft"

    if mode == "nlm":
        filters.append("anlmdn=s=0.003:p=0.002:r=0.006:m=15")
        engine_used = "nlm_acoustic_dsp"
        stages.append("Non-Local Means Acoustic Denoise")

    if mode == "fft":
        nr = preset.denoise_nr if opts.denoise_nr is None else max(0.01, min(97.0, opts.denoise_nr))
        filters.append(f"afftdn=nf={preset.denoise_nf:.1f}:nr={nr:.1f}:nt=w")
        engine_used = f"fft_dsp ({nr:.0f} dB)"
        stages.append(f"FFT Noise Reduction ({nr:.0f} dB)")

    # Stage 2b: Gentle Room Echo / De-Reverb Tightener (smooth downward expander)
    do_dereverb = preset.use_dereverb if opts.dereverb is None else opts.dereverb
    if do_dereverb:
        filters.append("compand=attacks=0.015:decays=0.18:points=-80/-90|-45/-54|-34/-34|0/0:soft-knee=6")
        stages.append("Room Echo Tightener (De-Reverb)")

    # Stage 2c: Pre-EQ Calibrated Dynamic Sibilance Soothe & Dynamic Resonance Tamer (at exact measured level!)
    if dynamic_pre_filters:
        filters.extend(dynamic_pre_filters)
        stages.extend(dynamic_pre_labels)

    # Stage 3: Studio Vocal Tone EQ + Reference Tone Match (zero double-EQ when Ultra Reference Match is active!)
    if not skip_static_tone:
        tone = get_tone(opts.tone or preset.default_tone)
        filters.append(f"lowshelf=f={tone.lowshelf_hz}:g={tone.lowshelf_db:.1f}:t=s:w=0.6")
        filters.append(f"equalizer=f={tone.mud_cut_hz}:t=q:w=1.2:g={tone.mud_cut_db:.1f}")
        filters.append(f"equalizer=f={tone.presence_hz}:t=q:w=1.0:g={tone.presence_db:.1f}")
        filters.append(f"highshelf=f={tone.air_hz}:g={tone.air_db:.1f}:t=s:w=0.6")
        stages.append(f"Vocal Tone EQ ({tone.label})")
    if opts.adaptive_eq_filters:
        kept_ad = (
            [f for f in opts.adaptive_eq_filters if f.startswith("bandreject=") or "f=3350:" in f or "f=7000:" in f or "f=275:" in f]
            if skip_broad_adaptive_eq
            else list(opts.adaptive_eq_filters)
        )
        if kept_ad:
            filters.extend(kept_ad)
            stages.append(f"Spectral AI Surgical EQ ({len(kept_ad)} bands)")
    if extra_eq_filters:
        filters.extend(extra_eq_filters)
        stages.extend(extra_stage_labels)

    # Stage 3b/4: Serial Recording Studio Compression (0 VU -> 1176 FET -> LA-2A Optical) OR Classic Multiband + Glue
    use_serial = bool(opts.serial_studio_comp or opts.ultra_studio)
    if use_serial:
        uprof = ULTRA_STUDIO_PROFILES.get(preset.name, ULTRA_STUDIO_PROFILES["youtube"])
        fet_thr, fet_rat, fet_atk, fet_rel = uprof["fet"]  # type: ignore[misc]
        opt_thr, opt_rat, opt_atk, opt_rel, opt_mk = uprof["opt"]  # type: ignore[misc]
        sc = max(0.50, min(1.45, float(opts.serial_comp_scale)))
        if abs(sc - 1.0) >= 0.05:
            fet_rat = max(1.5, round(1.0 + (float(fet_rat) - 1.0) * sc, 2))
            opt_rat = max(1.3, round(1.0 + (float(opt_rat) - 1.0) * sc, 2))
            thr_shift = (1.0 - sc) * 4.0
            fet_thr = round(float(fet_thr) + thr_shift, 1)
            opt_thr = round(float(opt_thr) + thr_shift * 0.75, 1)
        if abs(vu_trim_db) >= 0.25:
            filters.append(f"volume={vu_trim_db:.2f}dB")
            stages.append(f"0 VU Console Gain Stage ({vu_trim_db:+.1f} dB)")
        filters.append(
            f"acompressor=threshold={fet_thr:.1f}dB:ratio={fet_rat:.2f}:"
            f"attack={fet_atk:.1f}:release={fet_rel:.1f}:knee=2.2:detection=peak:makeup=1.0"
        )
        filters.append(
            f"acompressor=threshold={opt_thr:.1f}dB:ratio={opt_rat:.2f}:"
            f"attack={opt_atk:.1f}:release={opt_rel:.1f}:knee=6.0:detection=rms:makeup={opt_mk:.2f}"
        )
        stages.append("Serial 1176 FET -> LA-2A Optical Studio Comp")
    else:
        do_multiband = preset.use_multiband if opts.multiband is None else opts.multiband
        if do_multiband:
            filters.append(
                "mcompand='"
                "0.015,0.18 6 -70/-70,-24/-24,-12/-17,0/-11 220 | "
                "0.012,0.16 6 -70/-70,-22/-22,-10/-15,0/-9 3500 | "
                "0.008,0.12 6 -70/-70,-26/-26,-14/-20,0/-14 20000'"
            )
            stages.append("3-Band Multiband Compressor")

        if preset.use_deesser and not opts.dynamic_deess:
            filters.append("deesser=i=0.30:m=0.52:f=0.5:s=o")
            stages.append("Silky De-Esser")

        filters.append(
            f"acompressor=threshold={preset.comp_threshold_db:.1f}dB:"
            f"ratio={preset.comp_ratio:.1f}:"
            f"attack={preset.comp_attack_ms:.1f}:"
            f"release={preset.comp_release_ms:.1f}:"
            f"knee=6:makeup=1.5"
        )
        stages.append("Smooth Optical Glue Compressor")

    # Stage 4a: Creative Studio FX + Pitch/Speed (optional)
    fx = get_creative_fx(opts.creative_fx)
    if fx.filters:
        filters.extend(fx.filters)
        stages.append(f"Creative FX ({fx.label})")

    ps_filters = build_pitch_speed_filters(
        pitch_semitones=opts.pitch_semitones,
        speed=opts.speed,
        base_rate=48000,
    )
    if ps_filters:
        filters.extend(ps_filters)
        stages.append(f"Pitch/Speed ({opts.pitch_semitones:+.1f} st, {opts.speed:.2f}x)")

    # Stage 4b: Optional Silence Trimming
    do_trim = preset.trim_silence_default if opts.trim_silence is None else opts.trim_silence
    if do_trim:
        filters.append(
            "silenceremove=start_periods=1:start_duration=0.1:start_threshold=-42dB:"
            "stop_periods=-1:stop_duration=0.65:stop_threshold=-42dB"
        )
        stages.append("Auto-Trim Silence")

    # Stage 4c: Unity-Gain 4x Oversampled Analog Console Sheen (zero aexciter phase comb!)
    sheen_key = (opts.analog_sheen or "subtle").strip().lower()
    if sheen_key in ANALOG_SHEEN_CHAINS and ANALOG_SHEEN_CHAINS[sheen_key] and (opts.creative_fx or "none").lower() not in _SHEEN_SKIP_FX:
        filters.extend(ANALOG_SHEEN_CHAINS[sheen_key])
        stages.append(f"4x Oversampled Console Sheen ({sheen_key.title()})")

    return ",".join(filters), engine_used, stages


def _codec_args(output_path: Path, preset: VoicePreset) -> List[str]:
    ext = output_path.suffix.lower()
    if ext == ".wav":
        return ["-c:a", "pcm_s24le"]
    if ext == ".flac":
        return ["-c:a", "flac"]
    if ext == ".m4a":
        return ["-c:a", "aac", "-b:a", preset.mp3_bitrate]
    if ext == ".ogg":
        return ["-c:a", "libvorbis", "-q:a", "5"]
    return ["-c:a", "libmp3lame", "-b:a", preset.mp3_bitrate]


def _extract_loudnorm_stats(stderr: str) -> dict[str, str] | None:
    matches = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr, flags=re.DOTALL)
    if not matches:
        return None
    data = json.loads(matches[-1])
    for key in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset"):
        val = str(data.get(key, ""))
        try:
            fval = float(val)
            if not math.isfinite(fval):
                return None
        except ValueError:
            return None
    return data


def process_voice(
    input_path: str | Path,
    preset: VoicePreset,
    output_path: str | Path | None = None,
    *,
    options: ProcessingOptions | None = None,
    before_metrics: AudioMetrics | None = None,
    # Backwards-compatible keyword args
    trim_silence: bool | None = None,
    denoise_nr: float | None = None,
    disable_denoise: bool = False,
) -> ProcessResult:
    """Process a single voice file using the Studio Hybrid Engine + Pro Polish + 2-Pass EBU R128."""
    src = Path(input_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Input file not found: {src}")

    if output_path is None:
        dst = src.with_name(f"{src.stem}_{preset.name}.{preset.default_format}")
    else:
        dst = Path(output_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)

    if options is None:
        mode = "off" if disable_denoise else ("fft" if denoise_nr is not None else "ai")
        options = ProcessingOptions(
            denoise_mode=mode,
            denoise_nr=denoise_nr,
            trim_silence=trim_silence,
        )

    before = before_metrics if before_metrics is not None else analyze_audio(src)
    ffmpeg = get_ffmpeg_exe()

    # Validate trim bounds once up front for all engines
    if options.trim_start is not None and options.trim_start > 0:
        if before.duration_sec > 0 and options.trim_start >= before.duration_sec:
            raise ValueError(
                f"trim_start ({options.trim_start:.1f}s) must be less than audio duration ({before.duration_sec:.1f}s)."
            )
    if options.trim_end is not None and options.trim_end > 0:
        if options.trim_start is not None and options.trim_end <= options.trim_start:
            raise ValueError(
                f"trim_end ({options.trim_end:.1f}s) must be greater than trim_start ({options.trim_start:.1f}s)."
            )

    # Optional GTCRN / Dual-Neural Hybrid / Non-GTCRN De-Plosive + Surgical De-Breath pre-pass
    gtcrn_tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    active_src = src
    gtcrn_stage_labels: List[str] = []
    gtcrn_engine_label: str | None = None
    plosives_tamed = 0
    breaths_attenuated = 0

    if options.denoise_mode.lower() in ("gtcrn_ultra", "ultra_pure", "gtcrn_ensemble"):
        is_ensemble = options.denoise_mode.lower() == "gtcrn_ensemble"
        gtcrn_tmp_dir = tempfile.TemporaryDirectory(prefix="aura_gtcrn_pre_")
        gtcrn_wav = Path(gtcrn_tmp_dir.name) / "gtcrn_fullband.wav"
        mix_val = preset.ai_denoise_mix if options.ai_mix is None else max(0.0, min(1.0, options.ai_mix))
        enhancer_fn = enhance_with_gtcrn_rnnoise_ensemble if is_ensemble else enhance_with_gtcrn_fullband
        gres = enhancer_fn(
            src,
            gtcrn_wav,
            mix=mix_val,
            dehum_mode="auto",
            trim_start=options.trim_start,
            trim_end=options.trim_end,
            debreath=options.debreath,
            deplosive=options.deplosive,
        )
        active_src = gtcrn_wav
        plosives_tamed = gres.plosives_tamed
        breaths_attenuated = gres.breaths_attenuated
        hum_tag = f" + Auto De-Hum {gres.detected_hum_hz}Hz" if gres.detected_hum_hz else ""
        if is_ensemble:
            gtcrn_engine_label = f"gtcrn_rnnoise_ensemble ({int(round(mix_val * 100))}% SNR-Adaptive 48kHz{hum_tag})"
            gtcrn_stage_labels.append(f"Dual-Neural Hybrid 48 kHz (GTCRN + RNNoise {int(round(mix_val * 100))}%)")
        else:
            gtcrn_engine_label = f"gtcrn_deep_onnx ({int(round(mix_val * 100))}% + Gated 48kHz Air{hum_tag})"
            gtcrn_stage_labels.append(f"GTCRN Deep Neural Denoise & Dereverb ({int(round(mix_val * 100))}%)")
        if gres.detected_hum_hz:
            gtcrn_stage_labels.append(f"Surgical {gres.detected_hum_hz}Hz Harmonic De-Hum")
        gtcrn_stage_labels.append("Silero-VAD Speech-Gated 48 kHz Hi-Fi Air")
        if options.deplosive:
            gtcrn_stage_labels.append(f"De-Plosive Transient Shield ({plosives_tamed} puffs tamed)")
        if options.debreath:
            gtcrn_stage_labels.append(f"Surgical Natural De-Breath ({breaths_attenuated} softened)")
        ff_options = ProcessingOptions(
            denoise_mode="off",
            ai_mix=options.ai_mix,
            denoise_nr=options.denoise_nr,
            tone=options.tone,
            creative_fx=options.creative_fx,
            pitch_semitones=options.pitch_semitones,
            speed=options.speed,
            repair=options.repair,
            dereverb=False,
            multiband=options.multiband,
            trim_silence=options.trim_silence,
            trim_start=None,
            trim_end=None,
            highpass_override_hz=options.highpass_override_hz,
            adaptive_eq_filters=options.adaptive_eq_filters,
            debreath=False,
            deplosive=False,
            dynamic_resonance_tamer=options.dynamic_resonance_tamer,
            dynamic_deess=options.dynamic_deess,
            serial_studio_comp=options.serial_studio_comp,
            ultra_studio=options.ultra_studio,
            analog_sheen=options.analog_sheen,
            reference_profile=options.reference_profile,
            reference_match_strength=options.reference_match_strength,
            serial_comp_scale=options.serial_comp_scale,
            debreath_max_atten_db=options.debreath_max_atten_db,
        )
        skip_ff_trim = True
    elif options.debreath or options.deplosive:
        # Single-pass 48 kHz De-Plosive + Surgical De-Breath pre-clean for RNNoise / FFT / NLM / Off modes
        gtcrn_tmp_dir = tempfile.TemporaryDirectory(prefix="aura_preclean_")
        pre_wav = Path(gtcrn_tmp_dir.name) / "precleaned_48k.wav"
        _, plosives_tamed, breaths_attenuated = preclean_deplosive_debreath_file(
            src,
            pre_wav,
            deplosive=options.deplosive,
            debreath=options.debreath,
            max_atten_db=options.debreath_max_atten_db,
            trim_start=options.trim_start,
            trim_end=options.trim_end,
        )
        active_src = pre_wav
        if options.deplosive:
            gtcrn_stage_labels.append(f"De-Plosive Transient Shield ({plosives_tamed} puffs tamed)")
        if options.debreath:
            gtcrn_stage_labels.append(f"Surgical Natural De-Breath ({breaths_attenuated} softened)")
        ff_options = replace(
            options,
            trim_start=None,
            trim_end=None,
            debreath=False,
            deplosive=False,
        )
        skip_ff_trim = True
    else:
        ff_options = options
        skip_ff_trim = False

    try:
        # Single representative 48 kHz decode shared across Dynamic De-Ess, Dynamic Resonance & 0 VU staging!
        use_serial = bool(ff_options.serial_studio_comp or ff_options.ultra_studio)
        need_probe_arr = bool(ff_options.dynamic_deess or ff_options.dynamic_resonance_tamer or use_serial)
        probe_arr = _decode_representative_48k(active_src) if need_probe_arr else None

        dyn_pre: List[str] = []
        dyn_labels: List[str] = []
        sib_spike_db = 0.0

        if ff_options.dynamic_deess and probe_arr is not None:
            try:
                de_plan = calibrate_dynamic_sibilance(probe_arr, sr=48000)
                sib_spike_db = de_plan.spike_db
                dyn_pre.append(de_plan.ffmpeg_filter)
                dyn_labels.append(f"Dynamic Sibilance Soothe ({de_plan.fc_hz} Hz)")
            except Exception:
                pass

        if ff_options.dynamic_resonance_tamer and probe_arr is not None:
            try:
                res_peaks = detect_dynamic_resonances(probe_arr, sr=48000)
                if res_peaks:
                    dyn_pre.extend(p.ffmpeg_filter for p in res_peaks)
                    hz_str = "/".join(f"{p.freq_hz}Hz" for p in res_peaks)
                    dyn_labels.append(f"Dynamic Resonance Tamer ({hz_str})")
            except Exception:
                pass

        extra_eq: List[str] = []
        extra_labels: List[str] = []
        eq_gains_for_vu: dict[str, float] | None = None
        if ff_options.reference_profile:
            try:
                tm = compute_tone_match(
                    active_src,
                    reference_profile_name=ff_options.reference_profile,
                    strength=ff_options.reference_match_strength,
                    max_gain_db=4.2 if ff_options.ultra_studio else 5.0,
                    sibilance_cap_db=1.0 if (ff_options.ultra_studio and sib_spike_db >= 10.0) else None,
                )
                eq_gains_for_vu = tm.eq_gains_db
                if tm.ffmpeg_filters:
                    extra_eq.extend(tm.ffmpeg_filters)
                    extra_labels.append(
                        f"Studio Reference Match ({tm.reference_name} · {tm.similarity_before_pct}%→{tm.similarity_predicted_pct}%)"
                    )
            except Exception:
                pass

        vu_trim_db = 0.0
        if use_serial and probe_arr is not None:
            try:
                hp_hz = ff_options.highpass_override_hz or preset.highpass_hz
                post_eq_rms_db = estimate_post_eq_active_rms_db(probe_arr, eq_gains_for_vu, hp_hz=float(hp_hz))
                vu_trim_db = round(max(-12.0, min(20.0, -18.0 - post_eq_rms_db)), 2)
            except Exception:
                vu_trim_db = 0.0

        # Zero double-EQ guard: only bypass static Tone EQ when Reference Match ACTUALLY emitted filters!
        skip_static_tone = bool(ff_options.ultra_studio and len(extra_eq) > 0)
        if ff_options.dynamic_deess and not any("Dynamic Sibilance Soothe" in lb for lb in dyn_labels):
            ff_options = replace(ff_options, dynamic_deess=False)
        pre_chain, engine_used, stages = build_pre_chain(
            preset,
            ff_options,
            dynamic_pre_filters=tuple(dyn_pre),
            dynamic_pre_labels=tuple(dyn_labels),
            extra_eq_filters=tuple(extra_eq),
            extra_stage_labels=tuple(extra_labels),
            vu_trim_db=vu_trim_db,
            skip_static_tone=skip_static_tone,
            skip_broad_adaptive_eq=skip_static_tone,
        )
        if gtcrn_engine_label is not None:
            engine_used = gtcrn_engine_label
        elif ff_options.denoise_mode.lower() == "off" and ff_options.ultra_studio:
            engine_used = "treated_studio_transparent (0% neural denoise)"
            stages.insert(0, "Treated Studio Air Guard (Zero Neural Coloration)")
        if gtcrn_stage_labels:
            stages = [*gtcrn_stage_labels, *stages]

        trim_args: List[str] = []
        if not skip_ff_trim:
            if options.trim_start is not None and options.trim_start > 0:
                trim_args.extend(["-ss", f"{options.trim_start:.3f}"])
            if options.trim_end is not None and options.trim_end > 0:
                trim_args.extend(["-to", f"{options.trim_end:.3f}"])
        if trim_args or (skip_ff_trim and (options.trim_start or options.trim_end)):
            stages.insert(0, f"Trim ({options.trim_start or 0:.1f}s - {options.trim_end or before.duration_sec:.1f}s)")

        # Pass 1: measure post-chain loudness
        pass1_af = (
            f"{pre_chain},"
            f"loudnorm=I={preset.target_lufs:.1f}:TP={preset.target_true_peak:.1f}:"
            f"LRA={preset.target_lra:.1f}:print_format=json"
        )
        p1 = subprocess.run(
            [ffmpeg, "-hide_banner", "-y", *trim_args, "-i", str(active_src), "-af", pass1_af, "-f", "null", "-"],
            capture_output=True,
            text=True,
            check=False,
        )
        if p1.returncode != 0:
            raise RuntimeError(f"Pass 1 failed (rc={p1.returncode}):\n{p1.stderr[-900:]}")

        stats = _extract_loudnorm_stats(p1.stderr)
        use_4x_limiter = bool(ff_options.ultra_studio or ff_options.serial_studio_comp)
        margin_db = 0.30 if preset.target_lufs >= -14.5 else 0.15

        if stats is not None:
            in_i = float(stats["input_i"])
            in_tp = float(stats["input_tp"])
            pred_tp = in_tp + (preset.target_lufs - in_i)
            if use_4x_limiter and pred_tp > preset.target_true_peak:
                # Exact linear gain + mild ASC peak-reduction makeup prevents hot-target undershoot (-13/-14 LUFS)!
                overshoot_db = max(0.0, pred_tp - (preset.target_true_peak - margin_db))
                lim_makeup_db = min(1.5, overshoot_db * 0.28)
                gain_db = max(-18.0, min(24.0, (preset.target_lufs - in_i) + lim_makeup_db))
                loudnorm_pass2 = f"volume={gain_db:.2f}dB"
                stages.append(f"Linear Studio Master Gain ({preset.target_lufs:.0f} LUFS)")
            else:
                loudnorm_pass2 = (
                    f"loudnorm=I={preset.target_lufs:.1f}:TP={preset.target_true_peak:.1f}:"
                    f"LRA={preset.target_lra:.1f}:"
                    f"measured_I={stats['input_i']}:measured_LRA={stats['input_lra']}:"
                    f"measured_TP={stats['input_tp']}:measured_thresh={stats['input_thresh']}:"
                    f"offset={stats['target_offset']}:linear=true"
                )
                stages.append(f"2-Pass EBU R128 ({preset.target_lufs:.0f} LUFS)")
        else:
            loudnorm_pass2 = (
                f"loudnorm=I={preset.target_lufs:.1f}:TP={preset.target_true_peak:.1f}:"
                f"LRA={preset.target_lra:.1f}"
            )
            stages.append(f"1-Pass EBU R128 ({preset.target_lufs:.0f} LUFS)")

        if use_4x_limiter:
            is_lossy_out = dst.suffix.lower() in (".mp3", ".m4a", ".aac", ".ogg")
            nat_margin = 0.42 if is_lossy_out else 0.15
            lim_4x = _db_to_linear(preset.target_true_peak - max(margin_db, nat_margin))
            lim_nat = _db_to_linear(preset.target_true_peak - nat_margin)
            sr_out = preset.sample_rate
            limiter_chain = (
                f"aresample={sr_out * 4},"
                f"alimiter=limit={lim_4x:.4f}:attack=5:release=50:asc=true:asc_level=0.5:level=disabled,"
                f"aresample={sr_out},"
                f"alimiter=limit={lim_nat:.4f}:attack=2:release=40:level=disabled"
            )
            stages.append(f"4x Oversampled True-Peak ASC Limiter ({preset.target_true_peak:.1f} dBTP)")
        else:
            limiter_lin = _db_to_linear(preset.target_true_peak)
            limiter_chain = f"alimiter=limit={limiter_lin:.4f}:attack=5:release=50:asc=true:asc_level=0.5:level=disabled"
            stages.append(f"ASC True-Peak Limiter ({preset.target_true_peak:.1f} dBTP)")

        pass2_af = f"{pre_chain},{loudnorm_pass2},{limiter_chain}"

        fx = get_creative_fx(options.creative_fx)
        out_channels = 2 if fx.force_stereo else preset.channels

        cmd = [
            ffmpeg,
            "-hide_banner",
            "-y",
            *trim_args,
            "-i",
            str(active_src),
            "-vn",
            "-af",
            pass2_af,
            "-ar",
            str(preset.sample_rate),
            "-ac",
            str(out_channels),
            *_codec_args(dst, preset),
            str(dst),
        ]
        p2 = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if p2.returncode != 0:
            raise RuntimeError(f"Pass 2 failed (rc={p2.returncode}):\n{p2.stderr[-900:]}")
    finally:
        if gtcrn_tmp_dir is not None:
            gtcrn_tmp_dir.cleanup()

    after = analyze_audio(dst)
    qc = check_compliance(after, preset)
    return ProcessResult(
        input_path=str(src),
        output_path=str(dst),
        preset_name=preset.name,
        engine_used=engine_used,
        stages_applied=stages,
        before=before,
        after=after,
        qc_checks=qc,
        plosives_tamed=plosives_tamed,
        breaths_attenuated=breaths_attenuated,
    )


def mix_voice_with_music(
    voice_path: str | Path,
    music_path: str | Path,
    output_path: str | Path,
    preset: VoicePreset,
    *,
    options: ProcessingOptions | None = None,
    music_volume_db: float = -18.0,
    duck_ratio: float = 6.0,
    skip_voice_chain: bool = False,
) -> tuple[AudioMetrics, str, List[str]]:
    """Mix a studio-mastered voice track with auto-ducked background music (respects trim & skip_voice_chain)."""
    voice = Path(voice_path).resolve()
    music = Path(music_path).resolve()
    dst = Path(output_path).resolve()
    if not voice.is_file():
        raise FileNotFoundError(f"Voice file not found: {voice}")
    if not music.is_file():
        raise FileNotFoundError(f"Music file not found: {music}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg = get_ffmpeg_exe()
    opts = options or ProcessingOptions()
    if opts.trim_start is not None or opts.trim_end is not None:
        v_dur = analyze_audio(voice).duration_sec
        if opts.trim_start is not None and opts.trim_start > 0 and v_dur > 0 and opts.trim_start >= v_dur:
            raise ValueError(f"trim_start ({opts.trim_start:.1f}s) must be less than audio duration ({v_dur:.1f}s).")
        if opts.trim_end is not None and opts.trim_end > 0 and opts.trim_start is not None and opts.trim_end <= opts.trim_start:
            raise ValueError(f"trim_end ({opts.trim_end:.1f}s) must be greater than trim_start ({opts.trim_start:.1f}s).")

    gtcrn_tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    active_voice = voice
    gtcrn_stages: List[str] = []
    gtcrn_engine: str | None = None
    skip_ff_trim = False

    if not skip_voice_chain and opts.denoise_mode.lower() in ("gtcrn_ultra", "ultra_pure", "gtcrn_ensemble"):
        is_ensemble = opts.denoise_mode.lower() == "gtcrn_ensemble"
        gtcrn_tmp_dir = tempfile.TemporaryDirectory(prefix="aura_gtcrn_mix_")
        gtcrn_wav = Path(gtcrn_tmp_dir.name) / "gtcrn_voice.wav"
        mix_val = preset.ai_denoise_mix if opts.ai_mix is None else max(0.0, min(1.0, opts.ai_mix))
        enhancer_fn = enhance_with_gtcrn_rnnoise_ensemble if is_ensemble else enhance_with_gtcrn_fullband
        gres = enhancer_fn(
            voice, gtcrn_wav, mix=mix_val, dehum_mode="auto",
            trim_start=opts.trim_start, trim_end=opts.trim_end,
            debreath=opts.debreath, deplosive=opts.deplosive,
        )
        active_voice = gtcrn_wav
        skip_ff_trim = True
        hum_tag = f" + Auto De-Hum {gres.detected_hum_hz}Hz" if gres.detected_hum_hz else ""
        if is_ensemble:
            gtcrn_engine = f"gtcrn_rnnoise_ensemble ({int(round(mix_val * 100))}% SNR-Adaptive 48kHz{hum_tag})"
            gtcrn_stages.append(f"Dual-Neural Hybrid 48 kHz (GTCRN + RNNoise {int(round(mix_val * 100))}%)")
        else:
            gtcrn_engine = f"gtcrn_deep_onnx ({int(round(mix_val * 100))}% + Gated 48kHz Air{hum_tag})"
            gtcrn_stages.append(f"GTCRN Deep Neural Denoise & Dereverb ({int(round(mix_val * 100))}%)")
        if gres.detected_hum_hz:
            gtcrn_stages.append(f"Surgical {gres.detected_hum_hz}Hz Harmonic De-Hum")
        gtcrn_stages.append("Silero-VAD Speech-Gated 48 kHz Hi-Fi Air")
        ff_opts = replace(
            opts,
            denoise_mode="off",
            dereverb=False,
            debreath=False,
            deplosive=False,
            trim_start=None,
            trim_end=None,
        )
    else:
        ff_opts = opts

    try:
        trim_args: List[str] = []
        if not skip_ff_trim:
            if opts.trim_start is not None and opts.trim_start > 0:
                trim_args.extend(["-ss", f"{opts.trim_start:.3f}"])
            if opts.trim_end is not None and opts.trim_end > 0:
                trim_args.extend(["-to", f"{opts.trim_end:.3f}"])

        if skip_voice_chain:
            voice_filter = f"[0:a]aformat=sample_rates={preset.sample_rate}:channel_layouts=stereo,asplit=2[v_mix][v_sc];"
            engine_used = "pre_mastered_voice"
            stages = ["Auto-Ducked Background Music Mix"]
        else:
            pre_chain, engine_used, stages = build_pre_chain(preset, ff_opts)
            if gtcrn_engine is not None:
                engine_used = gtcrn_engine
                stages = [*gtcrn_stages, *stages]
            voice_filter = f"[0:a]{pre_chain},aformat=sample_rates={preset.sample_rate}:channel_layouts=stereo,asplit=2[v_mix][v_sc];"

        is_lossy_mix = dst.suffix.lower() in (".mp3", ".m4a", ".aac", ".ogg")
        mix_margin = 0.42 if is_lossy_mix else 0.25
        lim_4x_m = _db_to_linear(preset.target_true_peak - mix_margin)
        lim_nat_m = _db_to_linear(preset.target_true_peak - 0.15)
        sr_m = preset.sample_rate
        filter_complex = (
            f"{voice_filter}"
            f"[1:a]volume={music_volume_db:.1f}dB,aformat=sample_rates={sr_m}:channel_layouts=stereo[m_base];"
            f"[m_base][v_sc]sidechaincompress=threshold=0.03:ratio={duck_ratio:.1f}:attack=25:release=350[m_ducked];"
            f"[v_mix][m_ducked]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,"
            f"loudnorm=I={preset.target_lufs:.1f}:TP={preset.target_true_peak:.1f}:LRA={preset.target_lra:.1f},"
            f"aresample={sr_m * 4},alimiter=limit={lim_4x_m:.4f}:attack=5:release=50:asc=true:asc_level=0.5:level=disabled,"
            f"aresample={sr_m},alimiter=limit={lim_nat_m:.4f}:attack=2:release=40:level=disabled[out]"
        )

        cmd = [
            ffmpeg,
            "-hide_banner",
            "-y",
            *trim_args,
            "-i",
            str(active_voice),
            "-stream_loop",
            "-1",
            "-i",
            str(music),
            "-filter_complex",
            filter_complex,
            "-map",
            "[out]",
            "-ar",
            str(preset.sample_rate),
            "-ac",
            "2",
            *_codec_args(dst, preset),
            str(dst),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Mix failed (rc={proc.returncode}):\n{proc.stderr[-900:]}")
    finally:
        if gtcrn_tmp_dir is not None:
            gtcrn_tmp_dir.cleanup()

    stages.append(f"Auto-Duck Music Mix ({music_volume_db:.0f} dB)")
    return analyze_audio(dst), engine_used, stages


def batch_process(
    input_dir: str | Path,
    preset: VoicePreset,
    output_dir: str | Path | None = None,
    *,
    options: ProcessingOptions | None = None,
    trim_silence: bool | None = None,
    denoise_nr: float | None = None,
) -> List[ProcessResult]:
    """Process all supported audio/video files in a folder."""
    src_dir = Path(input_dir).resolve()
    if not src_dir.is_dir():
        raise NotADirectoryError(f"Input directory not found: {src_dir}")

    out_dir = Path(output_dir).resolve() if output_dir else src_dir / f"processed_{preset.name}"
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(
        p for p in src_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    results: List[ProcessResult] = []
    for f in files:
        dst = out_dir / f"{f.stem}_{preset.name}.{preset.default_format}"
        results.append(
            process_voice(
                f,
                preset,
                dst,
                options=options,
                trim_silence=trim_silence,
                denoise_nr=denoise_nr,
            )
        )
    return results
