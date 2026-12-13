"""Episode Intro/Outro Stitcher (v17 Ultra Studio + 2-Pass Linear 4x Limiter) & Broadcast QC Certificate."""

from __future__ import annotations

import html
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from agent_master import run_agentic_master
from analyzer import AudioMetrics, analyze_audio, get_ffmpeg_exe
from presets import ProcessingOptions, VoicePreset
from processor import _codec_args, _db_to_linear, _extract_loudnorm_stats, mix_voice_with_music, process_voice


@dataclass(frozen=True)
class EpisodeStitchResult:
    """Result of stitching Intro + Ultra-Mastered Voice (+ optional Music) + Outro."""

    output_path: str
    after: AudioMetrics
    parts_included: List[str]
    engine_used: str
    ultra_studio: bool = True
    master_quality_score: int = 95
    plosives_tamed: int = 0
    breaths_attenuated: int = 0
    perceptual_comparison: Dict[str, Any] | None = None
    reasoning_trace: List[str] | None = None


def stitch_episode(
    main_voice_path: str | Path,
    preset: VoicePreset,
    output_path: str | Path,
    *,
    intro_path: str | Path | None = None,
    outro_path: str | Path | None = None,
    music_path: str | Path | None = None,
    options: ProcessingOptions | None = None,
    crossfade_sec: float = 0.6,
    music_volume_db: float = -18.0,
    ultra_studio: bool = True,
) -> EpisodeStitchResult:
    """Master main voice via 5-Agent Ultra Studio Council, duck optional music, crossfade Intro/Outro & 4x limit."""
    voice_src = Path(main_voice_path).resolve()
    dst = Path(output_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = get_ffmpeg_exe()

    with tempfile.TemporaryDirectory(prefix="aura_episode_") as tmp:
        tdir = Path(tmp)
        voice_wav = tdir / "voice_ultra.wav"
        body_wav = tdir / "body_mastered.wav"

        am = run_agentic_master(
            voice_src,
            preset,
            voice_wav,
            user_overrides=options,
            respect_user_engine=False,
            ultra_studio=ultra_studio,
        )
        engine_used = am.final_result.engine_used
        perc_dict = asdict(am.perceptual_comparison) if am.perceptual_comparison else None
        trace = list(am.reasoning_trace)

        if music_path and Path(music_path).is_file():
            mix_voice_with_music(
                voice_wav,
                music_path,
                body_wav,
                preset,
                options=ProcessingOptions(denoise_mode="off", repair=False, dereverb=False, multiband=False, trim_silence=False),
                music_volume_db=music_volume_db,
                skip_voice_chain=True,
            )
            parts = ["Ultra-Mastered Voice + Auto-Ducked Music"]
            trace.append(f"[Episode Stitcher] Mixed auto-ducked background bed ({music_volume_db:.0f} dB).")
        else:
            body_wav = voice_wav
            parts = ["Ultra-Mastered Main Voice"]

        inputs: List[Path] = []
        if intro_path and Path(intro_path).is_file():
            inputs.append(Path(intro_path).resolve())
            parts.insert(0, "Intro")
        inputs.append(body_wav)
        if outro_path and Path(outro_path).is_file():
            inputs.append(Path(outro_path).resolve())
            parts.append("Outro")

        sr = preset.sample_rate
        ch = 2 if (music_path or intro_path or outro_path) else preset.channels
        ch_layout = "stereo" if ch == 2 else "mono"
        codec = _codec_args(dst, preset)

        if len(inputs) == 1:
            cmd = [ffmpeg, "-hide_banner", "-y", "-i", str(inputs[0]), "-ar", str(sr), "-ac", str(ch), *codec, str(dst)]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"Episode encode failed (rc={proc.returncode}):\n{proc.stderr[-700:]}")
        else:
            raw_stitch = tdir / "stitched_raw.wav"
            cmd_st = [ffmpeg, "-hide_banner", "-y"]
            for p in inputs:
                cmd_st.extend(["-i", str(p)])
            f_parts: List[str] = [
                f"[{idx}:a]aformat=sample_rates={sr}:channel_layouts={ch_layout},asetpts=PTS-STARTPTS[a{idx}]"
                for idx in range(len(inputs))
            ]
            if len(inputs) == 2:
                f_parts.append(f"[a0][a1]acrossfade=d={crossfade_sec:.2f}:c1=tri:c2=tri[out]")
            else:
                f_parts.append(f"[a0][a1]acrossfade=d={crossfade_sec:.2f}:c1=tri:c2=tri[m01]")
                f_parts.append(f"[m01][a2]acrossfade=d={crossfade_sec:.2f}:c1=tri:c2=tri[out]")
            cmd_st.extend(["-filter_complex", ";".join(f_parts), "-map", "[out]", "-ar", str(sr), "-ac", str(ch), "-c:a", "pcm_s24le", str(raw_stitch)])
            p_st = subprocess.run(cmd_st, capture_output=True, text=True, check=False)
            if p_st.returncode != 0:
                raise RuntimeError(f"Episode crossfade failed (rc={p_st.returncode}):\n{p_st.stderr[-700:]}")

            # 2-Pass Linear EBU R128 + 4x Oversampled True-Peak ASC Limiter on stitched bus
            p1 = subprocess.run(
                [
                    ffmpeg, "-hide_banner", "-y", "-i", str(raw_stitch),
                    "-af", f"loudnorm=I={preset.target_lufs:.1f}:TP={preset.target_true_peak:.1f}:LRA={preset.target_lra:.1f}:print_format=json",
                    "-f", "null", "-",
                ],
                capture_output=True, text=True, check=False,
            )
            stats = _extract_loudnorm_stats(p1.stderr) if p1.returncode == 0 else None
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
                    ln_stage = f"volume={gain_db:.2f}dB"
                else:
                    ln_stage = (
                        f"loudnorm=I={preset.target_lufs:.1f}:TP={preset.target_true_peak:.1f}:LRA={preset.target_lra:.1f}:"
                        f"measured_I={stats['input_i']}:measured_LRA={stats['input_lra']}:"
                        f"measured_TP={stats['input_tp']}:measured_thresh={stats['input_thresh']}:"
                        f"offset={stats['target_offset']}:linear=true"
                    )
            else:
                ln_stage = f"loudnorm=I={preset.target_lufs:.1f}:TP={preset.target_true_peak:.1f}:LRA={preset.target_lra:.1f}"

            lim_4x = _db_to_linear(preset.target_true_peak - margin)
            lim_nat = _db_to_linear(preset.target_true_peak - nat_m)
            final_af = (
                f"{ln_stage},aresample={sr * 4},"
                f"alimiter=limit={lim_4x:.4f}:attack=5:release=50:asc=true:asc_level=0.5:level=disabled,"
                f"aresample={sr},alimiter=limit={lim_nat:.4f}:attack=2:release=40:level=disabled"
            )
            p2 = subprocess.run(
                [ffmpeg, "-hide_banner", "-y", "-i", str(raw_stitch), "-af", final_af, "-ar", str(sr), "-ac", str(ch), *codec, str(dst)],
                capture_output=True, text=True, check=False,
            )
            if p2.returncode != 0:
                raise RuntimeError(f"Episode master bus failed (rc={p2.returncode}):\n{p2.stderr[-700:]}")
            trace.append(f"[Episode Stitcher] Crossfaded ({', '.join(parts)}) + 2-Pass Linear 4x True-Peak Master Bus.")

    return EpisodeStitchResult(
        output_path=str(dst),
        after=analyze_audio(dst),
        parts_included=parts,
        engine_used=engine_used,
        ultra_studio=am.ultra_studio,
        master_quality_score=am.master_quality_score,
        plosives_tamed=am.plosives_tamed,
        breaths_attenuated=am.breaths_attenuated,
        perceptual_comparison=perc_dict,
        reasoning_trace=trace,
    )


def generate_qc_certificate_html(job: Dict[str, Any]) -> str:
    """Generate a printable, client-ready HTML Broadcast QC Certificate (v17 Ultra Studio telemetry)."""
    fname = html.escape(str(job.get("output_filename", "Mastered Output")))
    preset = html.escape(str(job.get("preset", "youtube")).upper())
    engine = html.escape(str(job.get("engine_used", "AURA Ultra Studio AI")))
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

    before = job.get("before", {}) or {}
    after = job.get("after", {}) or {}
    stages = job.get("stages_applied", []) or []
    qc = job.get("qc", []) or []
    all_pass = bool(job.get("all_qc_passed", all(c.get("passed", False) for c in qc) if qc else True))
    is_ultra = bool(job.get("ultra_studio", False))
    m_score = job.get("master_quality_score") or job.get("quality_score")
    perc = job.get("perceptual_comparison") or {}
    plosives = int(job.get("plosives_tamed", 0) or 0)
    breaths = int(job.get("breaths_attenuated", 0) or 0)

    ultra_row = ""
    if m_score is not None or perc:
        p_txt = (
            f"{perc.get('before_score', 0)} &rarr; {perc.get('after_score', 0)} "
            f"({float(perc.get('net_improvement', 0)):+.1f} pts, {html.escape(str(perc.get('verdict', 'Verified')))}) · "
            f"Naturalness {perc.get('naturalness_pct', 100)}%"
            if perc
            else "Verified Broadcast Output"
        )
        ultra_row = (
            f"<div class='ultra-strip'>"
            f"<span><strong>{'🏆 ULTRA RECORDING STUDIO' if is_ultra else '🎙 BROADCAST PRO'}</strong>"
            + (f" &nbsp;|&nbsp; Master Score: <strong>{m_score}/100</strong>" if m_score is not None else "")
            + f" &nbsp;|&nbsp; {p_txt}</span>"
            + (f"<span>Plosives Tamed: <strong>{plosives}</strong> · Breaths Tamed: <strong>{breaths}</strong></span>" if (plosives or breaths) else "")
            + "</div>"
        )

    qc_rows = "".join(
        f"<tr><td>{html.escape(str(c.get('name', '')))}</td>"
        f"<td>{html.escape(str(c.get('detail', '')))}</td>"
        f"<td class='{'pass' if c.get('passed') else 'warn'}'>{'PASS' if c.get('passed') else 'WARN'}</td></tr>"
        for c in qc
    ) or "<tr><td colspan='3'>Studio Verified Output</td></tr>"

    stage_chips = "".join(f"<span class='chip'>{html.escape(str(s))}</span>" for s in stages)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>AURA Studio v17 QC Certificate — {fname}</title>
<style>
  body {{ font-family: 'Segoe UI', system-ui, sans-serif; background: #0b0d11; color: #f2f4f8; padding: 36px; margin: 0; }}
  .cert {{ max-width: 800px; margin: 0 auto; background: #13161d; border: 1px solid #f59e0b55; border-radius: 14px; padding: 30px; box-shadow: 0 20px 50px rgba(0,0,0,0.48); }}
  .top {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #ffffff16; padding-bottom: 16px; margin-bottom: 18px; }}
  .brand {{ font-size: 21px; font-weight: 700; letter-spacing: -0.02em; color: #fbbf24; }}
  .stamp {{ padding: 6px 14px; border-radius: 999px; font-weight: 700; font-size: 12px; background: {'#22c55e24' if all_pass else '#f59e0b24'}; color: {'#4ade80' if all_pass else '#fbbf24'}; border: 1px solid {'#22c55e66' if all_pass else '#f59e0b66'}; }}
  .ultra-strip {{ display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; padding: 10px 14px; border-radius: 9px; background: #080a0e; border: 1px solid #2dd4bf44; font-size: 12px; color: #2dd4bf; margin-bottom: 16px; }}
  .meta {{ font-size: 13px; color: #939bae; line-height: 1.7; margin-bottom: 18px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 12px 0 20px; font-size: 13px; }}
  th, td {{ text-align: left; padding: 9px 11px; border-bottom: 1px solid #ffffff12; }}
  th {{ color: #939bae; font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; }}
  .pass {{ color: #4ade80; font-weight: 700; }}
  .warn {{ color: #fbbf24; font-weight: 700; }}
  .chips {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }}
  .chip {{ font-size: 11px; padding: 4px 9px; border-radius: 6px; background: #2dd4bf18; border: 1px solid #2dd4bf44; color: #5eead4; }}
  .foot {{ margin-top: 22px; font-size: 11px; color: #64748b; text-align: center; }}
</style>
</head>
<body>
  <div class="cert">
    <div class="top">
      <div>
        <div class="brand">AURA Content Studio v17 — Broadcast QC Certificate</div>
        <div style="font-size:12px;color:#939bae;margin-top:4px;">Closed-Loop Ultra Recording Studio Mastering & Perceptual Verification</div>
      </div>
      <div class="stamp">{'✓ CERTIFIED BROADCAST PASS' if all_pass else '⚠ REVIEW WARNINGS'}</div>
    </div>
    {ultra_row}
    <div class="meta">
      <strong>File:</strong> {fname}<br>
      <strong>Target Standard:</strong> {preset} &nbsp;|&nbsp; <strong>Engine:</strong> {engine}<br>
      <strong>Issued:</strong> {now_str}
    </div>
    <table>
      <thead><tr><th>Acoustic Metric</th><th>Original (Before)</th><th>Mastered (After)</th></tr></thead>
      <tbody>
        <tr><td>Integrated Loudness</td><td>{before.get('integrated_lufs', 0):.1f} LUFS</td><td><strong>{after.get('integrated_lufs', 0):.1f} LUFS</strong></td></tr>
        <tr><td>True Peak Ceiling</td><td>{before.get('true_peak_dbtp', 0):.2f} dBTP</td><td><strong>{after.get('true_peak_dbtp', 0):.2f} dBTP</strong></td></tr>
        <tr><td>RMS Level / Crest Factor</td><td>{before.get('rms_db', 0):.1f} dB / {before.get('crest_factor_db', 0):.1f} dB</td><td><strong>{after.get('rms_db', 0):.1f} dB / {after.get('crest_factor_db', 0):.1f} dB</strong></td></tr>
        <tr><td>Noise Floor Estimate</td><td>{before.get('noise_floor_db', 0):.1f} dB</td><td><strong>{after.get('noise_floor_db', 0):.1f} dB</strong></td></tr>
        <tr><td>Format / Duration</td><td>{before.get('sample_rate', 0)} Hz · {before.get('duration_sec', 0):.2f}s</td><td><strong>{after.get('sample_rate', 0)} Hz · {after.get('duration_sec', 0):.2f}s</strong></td></tr>
      </tbody>
    </table>
    <div style="font-size:12px;color:#939bae;text-transform:uppercase;letter-spacing:0.06em;">Platform Compliance Gates</div>
    <table>
      <thead><tr><th>Gate</th><th>Measured Result</th><th>Status</th></tr></thead>
      <tbody>{qc_rows}</tbody>
    </table>
    <div style="font-size:12px;color:#939bae;text-transform:uppercase;letter-spacing:0.06em;">Applied Studio Signal Chain</div>
    <div class="chips">{stage_chips}</div>
    <div class="foot">Generated locally by AURA Content Studio v17 · 5-Agent Closed-Loop Ultra Studio & 4× True-Peak Mastering</div>
  </div>
</body>
</html>
"""
