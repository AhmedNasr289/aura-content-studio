"""Verify HTML IDs, JS syntax, and WebM mic recording -> Agentic Auto-Master."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyzer import get_ffmpeg_exe
from test_voice_studio import _make_synthetic_voice, _write_wav
from test_v6_live import post_mp

html_path = (Path(__file__).resolve().parent / "web" / "index.html")
html = html_path.read_text(encoding="utf-8")

# 1. Verify all JS getElementById references exist in HTML
ids = set(re.findall(r'id="([^"]+)"', html))
refs = set(re.findall(r'getElementById\(["\']([^"\']+)["\']\)', html))
missing = sorted(refs - ids)
assert not missing, f"Missing HTML IDs referenced in JS: {missing}"
print(f"HTML_IDS_CHECK  : {len(ids)} IDs, {len(refs)} JS refs, 0 missing OK")

# 2. Verify JS syntax using Node.js
m = re.search(r"<script>([\s\S]*?)</script>", html)
assert m, "No <script> tag found"
with tempfile.TemporaryDirectory() as tmp:
    js_file = Path(tmp) / "check.js"
    js_file.write_text(m.group(1), encoding="utf-8")
    p = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True, check=False)
    assert p.returncode == 0, f"JS syntax error:\n{p.stderr}"
    print("JS_SYNTAX_CHECK : node --check exit 0 OK")

    # 3. Verify WebM Opus mic recording -> /api/advise -> /api/agent-master
    wav = Path(tmp) / "mic.wav"
    webm = Path(tmp) / "mic_recording_live.webm"
    _write_wav(wav, _make_synthetic_voice(duration_sec=4.0))
    subprocess.run([get_ffmpeg_exe(), "-hide_banner", "-y", "-i", str(wav), "-c:a", "libopus", str(webm)], capture_output=True, check=True)
    wb = webm.read_bytes()

    adv = post_mp("/api/advise", {"preset": "youtube"}, {"audio": ("mic_recording_live.webm", wb)})["advice"]
    print(f"WEBM_ADVISE     : score={adv['health_score']}/100 ({adv['grade']}) OK")

    am = post_mp("/api/agent-master", {"preset": "youtube"}, {"audio": ("mic_recording_live.webm", wb)})
    assert am["all_qc_passed"] is True
    print(f"WEBM_AGENT_MSTR : LUFS={am['after']['integrated_lufs']:.1f}, TP={am['after']['true_peak_dbtp']:.2f}, QC=PASS OK")

for f in (Path(__file__).resolve().parent / "workspace").iterdir():
    if f.is_file():
        f.unlink(missing_ok=True)
print("\nALL UI + WEBM MIC RECORDING CHECKS PASSED!")
