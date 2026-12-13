"""Unified Master Regression Runner for AURA Content Studio (v1 -> v17, 14 Suites)."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

SUITES = [
    ("1. Core Engine + All 9 Targets + Remux + Watch", BASE_DIR / "test_voice_studio.py"),
    ("2. Market-Leader API (Filler, Viral, ZIP)", BASE_DIR / "test_v6_live.py"),
    ("3. Velvet Natural Voice & Naturalness Guard", BASE_DIR / "test_v7_velvet.py"),
    ("4. GTCRN Deep Neural ONNX + Auto De-Hum", BASE_DIR / "test_v9_gtcrn.py"),
    ("5. Pro Studio v10 (Gated Air, Stitch, Certs)", BASE_DIR / "test_v10_pro.py"),
    ("6. Multi-Agent Spectral AI & 3-Way Shootout", BASE_DIR / "test_v11_spectral_agents.py"),
    ("7. Full Content Studio v12 (5 Studios)", BASE_DIR / "test_v12_content_studio.py"),
    ("8. Subagent Competitor-Killer v13 Features", BASE_DIR / "test_v13_gaps_crushed.py"),
    ("9. AI Director, Montage & Studio FX v14", BASE_DIR / "test_v14_ai_director_montage.py"),
    ("10. Pro Masterpiece v15 (Shorts, Beat-Sync, EQ)", BASE_DIR / "test_v15_pro_masterpiece.py"),
    ("11. Ultra Recording Studio & Console UX v16", BASE_DIR / "test_v16_ultra_studio_ux.py"),
    ("12. True Closed-Loop Agentic Studio v17", BASE_DIR / "test_v17_closed_loop_agentic.py"),
    ("13. Exhaustive Cross-Feature Combinations", BASE_DIR / "test_combinations.py"),
    ("14. UI Integrity, JS Syntax & WebM Mic", BASE_DIR / "test_ui_and_webm.py"),
]


def main() -> int:
    print("=" * 70)
    print("  AURA CONTENT STUDIO — MASTER REGRESSION SUITE (14 SUITES)")
    print("=" * 70)
    results: list[tuple[str, bool, float]] = []
    t_total = time.perf_counter()

    for label, script in SUITES:
        t0 = time.perf_counter()
        print(f"\n>>> Running {label} ...")
        proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=False)
        dt = time.perf_counter() - t0
        ok = proc.returncode == 0
        results.append((label, ok, dt))
        if ok:
            lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
            print(f"    [PASS] ({dt:.1f}s) {lines[-1] if lines else 'OK'}")
        else:
            print(f"    [FAIL] ({dt:.1f}s) rc={proc.returncode}")
            print(proc.stdout[-500:])
            print(proc.stderr[-500:])

    total_dt = time.perf_counter() - t_total
    passed = sum(1 for _, ok, _ in results if ok)
    print("\n" + "=" * 70)
    print(f"  SUMMARY: {passed}/{len(results)} SUITES PASSED in {total_dt:.1f}s")
    print("=" * 70)
    for label, ok, dt in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label:<48s} {dt:5.1f}s")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
