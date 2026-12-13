"""One-Click Batch Season & Course Mastering Engine (Uniform LUFS + Parallel Agentic Workers + ZIP Bundle + QC Report)."""

from __future__ import annotations

import html
import json
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

from agent_master import run_agentic_master
from presets import ProcessingOptions, VoicePreset
from segments import detect_speech_segments, format_audacity_labels


@dataclass(frozen=True)
class SeasonItemReport:
    """Broadcast QC & quality summary for a single mastered episode/lesson."""

    index: int
    source_name: str
    output_name: str
    status: str  # "pass" | "warn" | "error"
    before_lufs: float
    after_lufs: float
    true_peak_dbtp: float
    noise_floor_db: float
    master_quality_score: int
    engine_used: str
    error: str = ""
    ultra_studio: bool = True
    plosives_tamed: int = 0
    breaths_attenuated: int = 0
    perceptual_after: float = 0.0


@dataclass(frozen=True)
class SeasonBatchResult:
    """Complete Batch Season Mastering output bundle & consistency metrics."""

    zip_path: str
    season_name: str
    preset_name: str
    target_lufs: float
    total_files: int
    passed_count: int
    lufs_spread_db: float
    elapsed_sec: float
    items: List[SeasonItemReport]


def _render_season_qc_html(res_items: List[SeasonItemReport], season_name: str, preset: VoicePreset, spread: float) -> str:
    rows = []
    for it in res_items:
        color = "#10b981" if it.status == "pass" else ("#f59e0b" if it.status == "warn" else "#ef4444")
        rows.append(
            f"<tr>"
            f"<td>{it.index:02d}</td>"
            f"<td>{html.escape(it.source_name)}</td>"
            f"<td>{it.before_lufs:.1f} → <strong>{it.after_lufs:.1f} LUFS</strong></td>"
            f"<td>{it.true_peak_dbtp:.2f} dBTP</td>"
            f"<td>{it.noise_floor_db:.1f} dB</td>"
            f"<td><strong>{it.master_quality_score}/100</strong>{' · 🏆' if it.ultra_studio else ''}</td>"
            f"<td>{it.plosives_tamed}p / {it.breaths_attenuated}b</td>"
            f"<td style='color:{color};font-weight:700'>{it.status.upper()}</td>"
            f"</tr>"
        )
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>AURA v17 Season QC Report</title>"
        "<style>body{font-family:Segoe UI,Arial,sans-serif;background:#0b0d11;color:#f2f4f8;padding:32px;}"
        "h1{color:#fbbf24;margin-bottom:4px;}table{width:100%;border-collapse:collapse;margin-top:18px;}"
        "th,td{padding:10px 12px;border-bottom:1px solid #1e293b;text-align:left;font-size:13px;}"
        "th{background:#13161d;color:#939bae;text-transform:uppercase;font-size:11px;}</style></head><body>"
        f"<h1>AURA Content Studio v17 — Ultra Season Broadcast QC Certificate</h1>"
        f"<p><strong>Season:</strong> {html.escape(season_name)} &nbsp;|&nbsp; "
        f"<strong>Target:</strong> {html.escape(preset.name.upper())} ({preset.target_lufs:.1f} LUFS / {preset.target_true_peak:.1f} dBTP) &nbsp;|&nbsp; "
        f"<strong>Cross-Episode LUFS Spread:</strong> {spread:.2f} dB</p>"
        "<table><thead><tr><th>#</th><th>Episode / Lesson</th><th>Loudness</th><th>True Peak</th>"
        "<th>Floor</th><th>Master Score</th><th>Pre-Clean</th><th>QC</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></body></html>"
    )


def master_season_batch(
    input_files: Sequence[Tuple[str, Path]],  # (display_name, file_path)
    preset: VoicePreset,
    output_zip_path: str | Path,
    *,
    season_name: str = "AURA Season Master",
    output_format: str | None = None,
    options: ProcessingOptions | None = None,
    respect_user_engine: bool = False,
    ultra_studio: bool = True,
    max_workers: int = 3,
) -> SeasonBatchResult:
    """Master 2-20 episodes/lessons in parallel to uniform LUFS and pack a publish-ready ZIP with QC report."""
    if not input_files:
        raise ValueError("Upload at least 1 audio file for Batch Season Mastering.")

    t0 = time.perf_counter()
    dst_zip = Path(output_zip_path).resolve()
    dst_zip.parent.mkdir(parents=True, exist_ok=True)
    ext = (output_format or preset.default_format).strip().lower()
    if ext not in ("wav", "mp3", "flac", "m4a"):
        ext = preset.default_format

    with tempfile.TemporaryDirectory(prefix="aura_season_") as tmp:
        tdir = Path(tmp)

        def _process_one(idx: int, orig_name: str, src_path: Path) -> Tuple[SeasonItemReport, Path | None, Path | None]:
            clean_stem = "".join(c if c.isascii() and (c.isalnum() or c in "._-") else "_" for c in Path(orig_name).stem).strip("_") or f"track_{idx:02d}"
            out_name = f"{idx:02d}_{clean_stem}_{preset.name}.{ext}"
            out_file = tdir / out_name
            lbl_file = tdir / f"{idx:02d}_{clean_stem}_labels.txt"
            try:
                am = run_agentic_master(
                    src_path,
                    preset,
                    out_file,
                    user_overrides=options,
                    respect_user_engine=respect_user_engine,
                    ultra_studio=ultra_studio,
                )
                res = am.final_result
                segs = detect_speech_segments(out_file)
                lbl_file.write_text(format_audacity_labels(segs), encoding="utf-8")
                rep = SeasonItemReport(
                    index=idx,
                    source_name=orig_name,
                    output_name=out_name,
                    status="pass" if am.all_qc_passed else "warn",
                    before_lufs=round(res.before.integrated_lufs, 1),
                    after_lufs=round(res.after.integrated_lufs, 1),
                    true_peak_dbtp=round(res.after.true_peak_dbtp, 2),
                    noise_floor_db=round(res.after.noise_floor_db, 1),
                    master_quality_score=am.master_quality_score,
                    engine_used=res.engine_used,
                    ultra_studio=am.ultra_studio,
                    plosives_tamed=am.plosives_tamed,
                    breaths_attenuated=am.breaths_attenuated,
                    perceptual_after=round(am.perceptual_comparison.after_score, 1) if am.perceptual_comparison else 0.0,
                )
                return rep, out_file, lbl_file
            except Exception as exc:
                rep = SeasonItemReport(
                    index=idx,
                    source_name=orig_name,
                    output_name=out_name,
                    status="error",
                    before_lufs=0.0,
                    after_lufs=0.0,
                    true_peak_dbtp=0.0,
                    noise_floor_db=0.0,
                    master_quality_score=0,
                    engine_used="error",
                    error=str(exc)[:220],
                )
                return rep, None, None

        workers = max(1, min(max_workers, len(input_files), 3))
        indexed = [(i + 1, name, Path(fp).resolve()) for i, (name, fp) in enumerate(input_files[:20])]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_process_one, idx, name, fp) for idx, name, fp in indexed]
            outcomes = [f.result() for f in futs]

        outcomes.sort(key=lambda tup: tup[0].index)
        reports = [o[0] for o in outcomes]
        lufs_vals = [r.after_lufs for r in reports if r.status != "error"]
        spread = round(max(lufs_vals) - min(lufs_vals), 2) if len(lufs_vals) >= 2 else 0.0
        passed = sum(1 for r in reports if r.status == "pass")

        qc_html = _render_season_qc_html(reports, season_name, preset, spread)
        qc_json = json.dumps(
            {
                "season_name": season_name,
                "preset": preset.name,
                "target_lufs": preset.target_lufs,
                "lufs_spread_db": spread,
                "passed_count": passed,
                "total_files": len(reports),
                "items": [asdict(r) for r in reports],
            },
            indent=2,
        )

        with zipfile.ZipFile(dst_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("SEASON_QC_REPORT.html", qc_html)
            zf.writestr("season_qc_summary.json", qc_json)
            for rep, out_f, lbl_f in outcomes:
                if out_f and out_f.is_file():
                    zf.write(out_f, arcname=f"mastered/{out_f.name}")
                if lbl_f and lbl_f.is_file():
                    zf.write(lbl_f, arcname=f"audacity_labels/{lbl_f.name}")

    return SeasonBatchResult(
        zip_path=str(dst_zip),
        season_name=season_name,
        preset_name=preset.name,
        target_lufs=preset.target_lufs,
        total_files=len(reports),
        passed_count=passed,
        lufs_spread_db=spread,
        elapsed_sec=round(time.perf_counter() - t0, 2),
        items=reports,
    )
