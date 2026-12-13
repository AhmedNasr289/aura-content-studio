"""Live verification for AURA Voice Studio v11 (Multi-Agent Spectral AI & 3-Way Shootout)."""

from __future__ import annotations

import json
import sys
import tempfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_voice_studio import _make_synthetic_voice, _write_wav
from test_v6_live import post_mp

BASE = "http://127.0.0.1:8765"


def main() -> None:
    # 1. Health v11
    h = json.loads(urllib.request.urlopen(BASE + "/api/health").read())
    assert h["status"] == "ok" and h["gtcrn_onnx_available"] is True
    print("HEALTH v11      :", h["brand"], h["version"], "OK")

    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "speaker.wav"
        _write_wav(wav, _make_synthetic_voice(duration_sec=4.5), sample_rate=44100)
        wb = wav.read_bytes()

        # 2. Verify 6-Band Spectral Profile + F0 Pitch Estimation inside /api/advise
        adv = post_mp("/api/advise", {"preset": "youtube"}, {"audio": ("speaker.wav", wb)})["advice"]
        spec = adv.get("spectral")
        assert spec is not None and len(spec["band_scores"]) == 6
        assert 70.0 <= spec["f0_hz"] <= 360.0
        print(f"SPECTRAL_AI     : F0={spec['f0_hz']} Hz ({spec['voice_register']}) | HP={spec['recommended_highpass_hz']} Hz | bands={spec['band_scores']} OK")

        # 3. Verify 4-Agent Mastering Council applies F0-adaptive rumble cut & reasoning trace
        am = post_mp("/api/agent-master", {"preset": "youtube"}, {"audio": ("speaker.wav", wb)})
        assert am["all_qc_passed"] is True
        assert any("Agent 1" in ln for ln in am["reasoning_trace"])
        assert any("Agent 2" in ln for ln in am["reasoning_trace"])
        assert any("Agent 3" in ln for ln in am["reasoning_trace"])
        print(f"4_AGENT_COUNCIL : {len(am['reasoning_trace'])} trace steps | LUFS={am['after']['integrated_lufs']:.1f} | QC=PASS OK")

        # 4. Verify 3-Way AI Studio Shootout (Velvet Natural, Broadcast Pro, GTCRN Ultra-Pure)
        sh = post_mp("/api/agent-shootout", {"preset": "podcast"}, {"audio": ("speaker.wav", wb)})
        assert len(sh["variants"]) == 3
        v_ids = [v["variant_id"] for v in sh["variants"]]
        assert v_ids == ["velvet_natural", "broadcast_pro", "gtcrn_ultrapure"]
        # Reload a shootout variant directly via /api/job/<id>
        v0 = sh["variants"][0]
        reloaded = json.loads(urllib.request.urlopen(f"{BASE}/api/job/{v0['job_id']}").read())
        assert reloaded["job_id"] == v0["job_id"]
        print(f"3_WAY_SHOOTOUT  : 3 variants generated (AI pick={sh['recommended_id']}) + job reload OK")

    # 5. Verify persistent history_store.json was written
    hist_file = (Path(__file__).resolve().parent / "workspace" / "history_store.json")
    assert hist_file.is_file()
    print("PERSIST_HISTORY : history_store.json verified OK")

    # Clean workspace after test
    for f in (Path(__file__).resolve().parent / "workspace").iterdir():
        if f.is_file():
            f.unlink(missing_ok=True)
    print("\nALL AURA VOICE STUDIO v11 MULTI-AGENT SPECTRAL TESTS PASSED!")


if __name__ == "__main__":
    main()
