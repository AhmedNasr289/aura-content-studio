"""Benchmark & live verification for GTCRN Deep Neural ONNX + Auto 50 Hz De-Hum + 48 kHz Hi-Fi Air."""

from __future__ import annotations

import json
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_voice_studio import _write_wav
from test_v6_live import post_mp

BASE = "http://127.0.0.1:8765"


def _make_noisy_hummed_voice(duration_sec: float = 5.0, sr: int = 48000) -> np.ndarray:
    rng = np.random.default_rng(99)
    t = np.linspace(0.0, duration_sec, int(duration_sec * sr), endpoint=False)
    f0 = 150.0 + 14.0 * np.sin(2.0 * np.pi * 1.4 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / sr
    voice = 0.55 * np.sin(phase) + 0.28 * np.sin(2 * phase) + 0.14 * np.sin(3 * phase)
    env = np.where((t >= 1.2) & (t < 3.8), 0.28, 0.0) * (0.5 + 0.5 * np.sin(2.0 * np.pi * 3.8 * t))
    # Heavy broadband fan hiss + strong 50 Hz & 100 Hz electrical mains hum
    hiss = rng.normal(0.0, 0.015, size=t.shape)
    hum = 0.018 * np.sin(2.0 * np.pi * 50.0 * t) + 0.010 * np.sin(2.0 * np.pi * 100.0 * t)
    return voice * env + hiss + hum


def main() -> None:
    h = json.loads(urllib.request.urlopen(BASE + "/api/health").read())
    assert h.get("gtcrn_onnx_available") is True
    print("HEALTH v9       : gtcrn_onnx_available=True OK")

    with tempfile.TemporaryDirectory() as tmp:
        noisy_wav = Path(tmp) / "noisy_50hz.wav"
        _write_wav(noisy_wav, _make_noisy_hummed_voice(), sample_rate=48000)
        wb = noisy_wav.read_bytes()

        # 1. Verify Advisor auto-selects gtcrn_ultra on noisy room
        adv = post_mp("/api/advise", {"preset": "youtube"}, {"audio": ("noisy_50hz.wav", wb)})["advice"]
        print(f"ADVISE_NOISY    : floor={adv['metrics']['noise_floor_db']:.1f} dB -> rec_mode={adv['recommended_denoise_mode']} OK")
        assert adv["recommended_denoise_mode"] == "gtcrn_ultra"

        # 2. Benchmark GTCRN Deep Neural ONNX + Auto 50 Hz De-Hum + 48 kHz Air via /api/process
        t0 = time.perf_counter()
        res = post_mp(
            "/api/process",
            {"preset": "youtube", "denoise_mode": "gtcrn_ultra", "ai_mix": "90"},
            {"audio": ("noisy_50hz.wav", wb)},
        )
        elapsed = time.perf_counter() - t0
        before_fl = res["before"]["noise_floor_db"]
        after_fl = res["after"]["noise_floor_db"]
        drop_db = before_fl - after_fl
        print(
            f"GTCRN_ULTRA     : {elapsed:.2f}s for 5.0s audio | engine={res['engine_used']} | "
            f"floor {before_fl:.1f} -> {after_fl:.1f} dB (noise drop {drop_db:+.1f} dB) | "
            f"LUFS={res['after']['integrated_lufs']:.1f} | TP={res['after']['true_peak_dbtp']:.2f}"
        )
        assert "gtcrn_deep_onnx" in res["engine_used"]
        assert "50Hz" in res["engine_used"], f"Expected Auto 50Hz De-Hum, got {res['engine_used']}"
        assert drop_db > 10.0, f"Expected >10 dB noise floor drop, got {drop_db:.1f} dB"

    for f in (Path(__file__).resolve().parent / "workspace").iterdir():
        if f.is_file():
            f.unlink(missing_ok=True)
    print("\nALL GTCRN DEEP NEURAL ONNX + AUTO DE-HUM TESTS PASSED!")


if __name__ == "__main__":
    main()
