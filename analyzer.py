"""Audio measurement and platform QC analyzer powered by FFmpeg."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List

import imageio_ffmpeg

from presets import VoicePreset


_FC_SCRIPT_FLAG: str | None = None


def get_ffmpeg_exe() -> str:
    """Return the path to the bundled FFmpeg executable."""
    return imageio_ffmpeg.get_ffmpeg_exe()


def get_ffmpeg_filter_script_flag() -> str:
    """Return '-/filter_complex' on FFmpeg 7.0+/8.0+ (where -filter_complex_script was removed), else '-filter_complex_script'."""
    global _FC_SCRIPT_FLAG
    if _FC_SCRIPT_FLAG is not None:
        return _FC_SCRIPT_FLAG
    ffmpeg = get_ffmpeg_exe()
    try:
        with tempfile.TemporaryDirectory(prefix="aura_fc_probe_") as tmp:
            probe_f = Path(tmp) / "probe.ffscript"
            probe_f.write_text("[0:a]anull[out]", encoding="utf-8")
            p = subprocess.run(
                [
                    ffmpeg, "-hide_banner", "-y", "-f", "lavfi", "-i", "sine=duration=0.1",
                    "-/filter_complex", str(probe_f), "-map", "[out]", "-f", "null", "-",
                ],
                capture_output=True, text=True, check=False,
            )
            _FC_SCRIPT_FLAG = "-/filter_complex" if p.returncode == 0 else "-filter_complex_script"
    except Exception:
        _FC_SCRIPT_FLAG = "-/filter_complex"
    return _FC_SCRIPT_FLAG


@dataclass(frozen=True)
class AudioMetrics:
    """Measured acoustic metrics for an audio or video file."""

    path: str
    duration_sec: float
    sample_rate: int
    channels: int
    integrated_lufs: float
    true_peak_dbtp: float
    lra_lu: float
    rms_db: float
    peak_db: float
    crest_factor_db: float
    noise_floor_db: float


@dataclass(frozen=True)
class QCCheck:
    """Result of a single compliance check."""

    name: str
    passed: bool
    detail: str


def _parse_duration(stderr: str) -> float:
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
    if not m:
        return 0.0
    hours, mins, secs = int(m.group(1)), int(m.group(2)), float(m.group(3))
    return hours * 3600.0 + mins * 60.0 + secs


def _parse_stream_info(stderr: str) -> tuple[int, int]:
    sr_match = re.search(r"Audio:.*?,\s*(\d+)\s*Hz,\s*([^,]+)", stderr)
    if not sr_match:
        return 0, 0
    sample_rate = int(sr_match.group(1))
    ch_str = sr_match.group(2).lower()
    if "mono" in ch_str:
        channels = 1
    elif "stereo" in ch_str:
        channels = 2
    else:
        num = re.search(r"(\d+)", ch_str)
        channels = int(num.group(1)) if num else 2
    return sample_rate, channels


def _parse_loudnorm_json(stderr: str) -> dict[str, str]:
    matches = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr, flags=re.DOTALL)
    if not matches:
        raise RuntimeError("Could not parse loudnorm measurement from FFmpeg output.")
    return json.loads(matches[-1])


def _parse_astats(stderr: str) -> tuple[float, float, float]:
    def _extract(label: str, default: float = -120.0) -> float:
        matches = re.findall(rf"Overall[\s\S]*?{re.escape(label)}:\s*([-\d\.inf]+)", stderr)
        if not matches:
            return default
        val = matches[-1]
        if "inf" in val.lower():
            return default
        return float(val)

    rms_db = _extract("RMS level dB", -120.0)
    peak_db = _extract("Peak level dB", -120.0)
    rms_trough = _extract("RMS trough dB", -90.0)
    return rms_db, peak_db, rms_trough


def analyze_audio(input_path: str | Path) -> AudioMetrics:
    """Measure LUFS, True Peak, LRA, RMS, Crest Factor, and Noise Floor."""
    path = Path(input_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")

    ffmpeg = get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-i",
        str(path),
        "-af",
        (
            "astats=measure_perchannel=0:measure_overall=RMS_level+Peak_level+RMS_trough,"
            "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json"
        ),
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg analysis failed (rc={proc.returncode}):\n{proc.stderr[-800:]}")

    stderr = proc.stderr
    duration = _parse_duration(stderr)
    sample_rate, channels = _parse_stream_info(stderr)
    ln = _parse_loudnorm_json(stderr)
    rms_db, peak_db, noise_floor_db = _parse_astats(stderr)

    def _safe_float(key: str, default: float = -120.0) -> float:
        raw = ln.get(key, str(default))
        if "inf" in raw.lower():
            return default
        return float(raw)

    crest_db = max(0.0, peak_db - rms_db) if rms_db > -110.0 else 0.0

    return AudioMetrics(
        path=str(path),
        duration_sec=duration,
        sample_rate=sample_rate,
        channels=channels,
        integrated_lufs=_safe_float("input_i"),
        true_peak_dbtp=_safe_float("input_tp"),
        lra_lu=_safe_float("input_lra", 0.0),
        rms_db=rms_db,
        peak_db=peak_db,
        crest_factor_db=crest_db,
        noise_floor_db=noise_floor_db,
    )


def check_compliance(metrics: AudioMetrics, preset: VoicePreset) -> List[QCCheck]:
    """Evaluate measured audio metrics against a target preset."""
    checks: List[QCCheck] = []

    lufs_diff = abs(metrics.integrated_lufs - preset.target_lufs)
    checks.append(
        QCCheck(
            name="Integrated Loudness",
            passed=lufs_diff <= 1.5,
            detail=f"{metrics.integrated_lufs:.1f} LUFS (target {preset.target_lufs:.1f} +/- 1.5 LUFS)",
        )
    )

    checks.append(
        QCCheck(
            name="True Peak Ceiling",
            passed=metrics.true_peak_dbtp <= preset.max_true_peak_db + 0.2,
            detail=f"{metrics.true_peak_dbtp:.2f} dBTP (max {preset.max_true_peak_db:.1f} dBTP)",
        )
    )

    if preset.min_rms_db is not None and preset.max_rms_db is not None:
        rms_ok = preset.min_rms_db <= metrics.rms_db <= preset.max_rms_db
        checks.append(
            QCCheck(
                name="ACX RMS Range",
                passed=rms_ok,
                detail=f"{metrics.rms_db:.1f} dB (required {preset.min_rms_db:.0f} to {preset.max_rms_db:.0f} dB)",
            )
        )

    return checks
