"""Multi-Track 2-Speaker Podcast & Interview Leveler (Parallel Ultra Studio, Zero-Desync, Constant-Power Pan & 4x Limiter)."""

from __future__ import annotations

import math
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List

from agent_master import run_agentic_master
from analyzer import AudioMetrics, QCCheck, analyze_audio, check_compliance, get_ffmpeg_exe
from presets import ProcessingOptions, VoicePreset, preserve_video_audio_options
from processor import _codec_args, _db_to_linear, _extract_loudnorm_stats


@dataclass(frozen=True)
class PodcastDuetResult:
    """Output summary of a mastered 2-speaker podcast dialogue mix."""

    output_path: str
    host_before: AudioMetrics
    guest_before: AudioMetrics
    after: AudioMetrics
    qc_checks: List[QCCheck]
    stages_applied: List[str]
    ultra_studio: bool = True
    master_quality_score: int = 95
    plosives_tamed: int = 0
    breaths_attenuated: int = 0
    perceptual_comparison: Dict[str, Any] | None = None
    reasoning_trace: List[str] | None = None


def master_podcast_duet(
    host_path: str | Path,
    guest_path: str | Path,
    preset: VoicePreset,
    output_path: str | Path,
    *,
    cross_bleed_suppression: bool = True,
    stereo_pan_spread: float = 0.15,  # subtle natural stereo separation (0.0 = mono center)
    ultra_studio: bool = True,
) -> PodcastDuetResult:
    """Independently Ultra-master Host & Guest in parallel (trim_silence=False for zero desync!) & mix."""
    host_src = Path(host_path).resolve()
    guest_src = Path(guest_path).resolve()
    dst = Path(output_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not host_src.is_file() or not guest_src.is_file():
        raise FileNotFoundError("Both Host and Guest audio files are required.")

    # CRITICAL SYNC LOCK: trim_silence=False guarantees Host & Guest never drift out of dialogue sync!
    sync_opts = preserve_video_audio_options(ProcessingOptions(denoise_mode="ai"), ultra_studio=ultra_studio)
    stages: List[str] = []

    with tempfile.TemporaryDirectory(prefix="aura_duet_") as tmp:
        tdir = Path(tmp)
        host_wav = tdir / "host_mastered.wav"
        guest_wav = tdir / "guest_mastered.wav"

        # 1. Parallel 5-Agent Ultra Studio Mastering on Host & Guest
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_host = pool.submit(run_agentic_master, host_src, preset, host_wav, user_overrides=sync_opts, ultra_studio=ultra_studio)
            f_guest = pool.submit(run_agentic_master, guest_src, preset, guest_wav, user_overrides=sync_opts, ultra_studio=ultra_studio)
            am_host = f_host.result()
            am_guest = f_guest.result()

        host_before = am_host.final_result.before
        guest_before = am_guest.final_result.before
        plosives_total = am_host.plosives_tamed + am_guest.plosives_tamed
        breaths_total = am_host.breaths_attenuated + am_guest.breaths_attenuated
        avg_score = int(round((am_host.master_quality_score + am_guest.master_quality_score) / 2.0))
        trace = [
            f"[Host 5-Agent Council] Score {am_host.master_quality_score}/100 | {am_host.final_result.engine_used} | Plosives={am_host.plosives_tamed}",
            f"[Guest 5-Agent Council] Score {am_guest.master_quality_score}/100 | {am_guest.final_result.engine_used} | Plosives={am_guest.plosives_tamed}",
        ]
        stages.append("Parallel Per-Speaker 5-Agent Ultra Studio Mastering (Sync-Locked)")

        ffmpeg = get_ffmpeg_exe()
        sr = preset.sample_rate
        # Constant-power stereo pan law (prevents center power dip!)
        angle = (0.5 + max(-0.45, min(0.45, stereo_pan_spread))) * (math.pi / 2.0)
        pan_l = round(math.sin(angle), 3)
        pan_r = round(math.cos(angle), 3)

        raw_mix = tdir / "duet_raw_mix.wav"
        if cross_bleed_suppression:
            # Gentle threshold-gated ducking (ratio 2.2, threshold 0.06) avoids heavy mutual dip on natural cross-talk
            fc = (
                f"[0:a]aformat=sample_rates={sr}:channel_layouts=mono,asplit=2[h_in][h_sc];"
                f"[1:a]aformat=sample_rates={sr}:channel_layouts=mono,asplit=2[g_in][g_sc];"
                f"[h_in][g_sc]sidechaincompress=threshold=0.06:ratio=2.2:attack=25:release=240:knee=4[h_clean];"
                f"[g_in][h_sc]sidechaincompress=threshold=0.06:ratio=2.2:attack=25:release=240:knee=4[g_clean];"
                f"[h_clean]pan=stereo|c0={pan_l}*c0|c1={pan_r}*c0[h_st];"
                f"[g_clean]pan=stereo|c0={pan_r}*c0|c1={pan_l}*c0[g_st];"
                f"[h_st][g_st]amix=inputs=2:duration=longest:normalize=0[out]"
            )
            stages.append("Gentle Cross-Sidechain Mic Bleed Suppression (Constant-Power Pan)")
        else:
            fc = (
                f"[0:a]aformat=sample_rates={sr}:channel_layouts=mono,pan=stereo|c0={pan_l}*c0|c1={pan_r}*c0[h_st];"
                f"[1:a]aformat=sample_rates={sr}:channel_layouts=mono,pan=stereo|c0={pan_r}*c0|c1={pan_l}*c0[g_st];"
                f"[h_st][g_st]amix=inputs=2:duration=longest:normalize=0[out]"
            )

        mix_cmd = [
            ffmpeg, "-hide_banner", "-y",
            "-i", str(host_wav), "-i", str(guest_wav),
            "-filter_complex", fc, "-map", "[out]",
            "-ar", str(sr), "-ac", "2", "-c:a", "pcm_s24le", str(raw_mix),
        ]
        proc = subprocess.run(mix_cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"2-Speaker Podcast Mix failed (rc={proc.returncode}):\n{proc.stderr[-700:]}")

        # 2-Pass Linear EBU R128 + 4x Oversampled True-Peak ASC Limiter Stereo Dialogue Bus
        p1 = subprocess.run(
            [
                ffmpeg, "-hide_banner", "-y", "-i", str(raw_mix),
                "-af", f"loudnorm=I={preset.target_lufs:.1f}:TP={preset.target_true_peak:.1f}:LRA={preset.target_lra:.1f}:print_format=json",
                "-f", "null", "-",
            ],
            capture_output=True, text=True, check=False,
        )
        if p1.returncode != 0:
            raise RuntimeError(f"2-Speaker Loudnorm Pass 1 failed (rc={p1.returncode}):\n{p1.stderr[-700:]}")

        stats = _extract_loudnorm_stats(p1.stderr)
        is_lossy = dst.suffix.lower() in (".mp3", ".m4a", ".aac", ".ogg")
        nat_m = 0.42 if is_lossy else 0.15
        margin = max(0.30 if preset.target_lufs >= -14.5 else 0.15, nat_m)

        if stats is not None:
            in_i = float(stats["input_i"])
            in_tp = float(stats["input_tp"])
            pred_tp = in_tp + (preset.target_lufs - in_i)
            if pred_tp > preset.target_true_peak:
                ov = max(0.0, pred_tp - (preset.target_true_peak - margin))
                gain_db = max(-18.0, min(24.0, (preset.target_lufs - in_i) + min(1.4, ov * 0.26)))
                ln = f"volume={gain_db:.2f}dB"
            else:
                ln = (
                    f"loudnorm=I={preset.target_lufs:.1f}:TP={preset.target_true_peak:.1f}:LRA={preset.target_lra:.1f}:"
                    f"measured_I={stats['input_i']}:measured_LRA={stats['input_lra']}:"
                    f"measured_TP={stats['input_tp']}:measured_thresh={stats['input_thresh']}:"
                    f"offset={stats['target_offset']}:linear=true"
                )
        else:
            ln = f"loudnorm=I={preset.target_lufs:.1f}:TP={preset.target_true_peak:.1f}:LRA={preset.target_lra:.1f}"

        lim_4x = _db_to_linear(preset.target_true_peak - margin)
        lim_nat = _db_to_linear(preset.target_true_peak - nat_m)
        final_af = (
            f"{ln},aresample={sr * 4},"
            f"alimiter=limit={lim_4x:.4f}:attack=5:release=50:asc=true:asc_level=0.5:level=disabled,"
            f"aresample={sr},alimiter=limit={lim_nat:.4f}:attack=2:release=40:level=disabled"
        )
        stages.append(f"2-Pass EBU R128 + 4x True-Peak ASC Stereo Bus ({preset.target_lufs:.0f} LUFS)")

        p2 = subprocess.run(
            [
                ffmpeg, "-hide_banner", "-y", "-i", str(raw_mix),
                "-af", final_af, "-ar", str(sr), "-ac", "2", *_codec_args(dst, preset), str(dst),
            ],
            capture_output=True, text=True, check=False,
        )
        if p2.returncode != 0:
            raise RuntimeError(f"2-Speaker Loudnorm Pass 2 failed (rc={p2.returncode}):\n{p2.stderr[-700:]}")

    after = analyze_audio(dst)
    qc = check_compliance(after, preset)
    trace.append(f"[Duet Stereo Bus] Final {after.integrated_lufs:.1f} LUFS, {after.true_peak_dbtp:.2f} dBTP, QC={'PASS' if all(c.passed for c in qc) else 'WARN'}.")
    return PodcastDuetResult(
        output_path=str(dst),
        host_before=host_before,
        guest_before=guest_before,
        after=after,
        qc_checks=qc,
        stages_applied=stages,
        ultra_studio=am_host.ultra_studio or am_guest.ultra_studio,
        master_quality_score=avg_score,
        plosives_tamed=plosives_total,
        breaths_attenuated=breaths_total,
        perceptual_comparison=asdict(am_host.perceptual_comparison) if am_host.perceptual_comparison else None,
        reasoning_trace=trace,
    )
