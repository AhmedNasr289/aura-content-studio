"""Verify AURA Voice Studio v7 — Velvet Natural Voice & Naturalness Guard."""

from __future__ import annotations

import json
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_voice_studio import _write_wav
from test_v6_live import post_mp

BASE = "http://127.0.0.1:8765"


def _make_clean_studio_voice(duration_sec: float = 4.0, sr: int = 48000) -> np.ndarray:
    t = np.linspace(0.0, duration_sec, int(duration_sec * sr), endpoint=False)
    phase = 2.0 * np.pi * 145.0 * t
    voice = 0.5 * np.sin(phase) + 0.25 * np.sin(2 * phase) + 0.12 * np.sin(3 * phase)
    env = np.where((t >= 0.6) & (t < 3.4), 0.22, 0.0)
    # Ultra-clean studio floor (~ -80 dB)
    noise = np.random.default_rng(7).normal(0.0, 0.00008, size=t.shape)
    return voice * env + noise


def main() -> None:
    h = json.loads(urllib.request.urlopen(BASE + "/api/health").read())
    assert len(h["targets"]) == 9 and "relaxing_story" in h["targets"]
    assert "velvet_studio" in h["creative_fx"] and "meditation_calm" in h["creative_fx"]
    print("HEALTH v7       :", len(h["targets"]), "targets,", len(h["creative_fx"]), "creative FX OK")

    with tempfile.TemporaryDirectory() as tmp:
        clean_wav = Path(tmp) / "clean_studio.wav"
        _write_wav(clean_wav, _make_clean_studio_voice(), sample_rate=48000)
        wb = clean_wav.read_bytes()

        # 1. Verify Naturalness Guard picks whisper-light 28% AI mix on clean studio room
        adv = post_mp("/api/advise", {"preset": "relaxing_story"}, {"audio": ("clean_studio.wav", wb)})["advice"]
        assert adv["recommended_ai_mix"] <= 45, f"Expected gentle AI mix on clean room, got {adv['recommended_ai_mix']}"
        assert adv["recommended_dereverb"] is False
        print(f"NATURAL_GUARD   : floor={adv['metrics']['noise_floor_db']:.1f} dB -> AI mix={adv['recommended_ai_mix']}%, dereverb=False OK")

        # 2. Verify relaxing_story Agentic Master
        am = post_mp("/api/agent-master", {"preset": "relaxing_story"}, {"audio": ("clean_studio.wav", wb)})
        assert am["all_qc_passed"] is True
        print(f"RELAXING_STORY  : LUFS={am['after']['integrated_lufs']:.1f}, TP={am['after']['true_peak_dbtp']:.2f}, QC=PASS OK")

        # 3. Verify velvet_studio and meditation_calm FX
        for fx, exp_ch in (("velvet_studio", 1), ("meditation_calm", 2)):
            r = post_mp(
                "/api/process",
                {"preset": "relaxing_story", "tone": "velvet_relaxing", "creative_fx": fx},
                {"audio": ("clean_studio.wav", wb)},
            )
            assert r["after"]["channels"] == exp_ch
            print(f"FX {fx:15s}: {r['after']['channels']} ch, LUFS={r['after']['integrated_lufs']:.1f} OK")

    for f in (Path(__file__).resolve().parent / "workspace").iterdir():
        if f.is_file():
            f.unlink(missing_ok=True)
    print("\nALL AURA v7 VELVET NATURAL VOICE TESTS PASSED!")


if __name__ == "__main__":
    main()
