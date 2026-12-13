"""Live end-to-end verification for AURA Voice Studio v6 (Market-Leader Edition)."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_voice_studio import _make_synthetic_voice, _write_wav

BASE = "http://127.0.0.1:8765"


def post_mp(path: str, fields: dict[str, str], files: dict[str, tuple[str, bytes]]) -> dict:
    b = "----AuraV6Verify"
    parts = [
        f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
        for k, v in fields.items()
    ]
    for k, (fn, data) in files.items():
        parts.append(
            f'--{b}\r\nContent-Disposition: form-data; name="{k}"; filename="{fn}"\r\n'
            f"Content-Type: application/octet-stream\r\n\r\n".encode()
            + data
            + b"\r\n"
        )
    parts.append(f"--{b}--\r\n".encode())
    req = urllib.request.Request(
        BASE + path,
        data=b"".join(parts),
        headers={"Content-Type": f"multipart/form-data; boundary={b}"},
        method="POST",
    )
    return json.loads(urllib.request.urlopen(req, timeout=120).read())


def post_json(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    return json.loads(urllib.request.urlopen(req, timeout=120).read())


def main() -> None:
    h = json.loads(urllib.request.urlopen(BASE + "/api/health").read())
    assert len(h["targets"]) >= 9
    print("HEALTH v6       :", len(h["targets"]), "targets ->", h["targets"])

    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "creator_take.wav"
        _write_wav(wav, _make_synthetic_voice(duration_sec=5.0))
        wb = wav.read_bytes()

        last_fn = ""
        for t in ("shorts_reels", "course_tutorial", "streaming_gaming", "broadcast_tv"):
            g = json.loads(urllib.request.urlopen(f"{BASE}/api/guide?preset={t}").read())
            assert g["guide"]["title"]
            res = post_mp("/api/agent-master", {"preset": t}, {"audio": ("creator_take.wav", wb)})
            assert res["all_qc_passed"] is True, f"{t} failed QC"
            last_fn = res["output_filename"]
            print(
                f"TARGET {t:16s}: LUFS={res['after']['integrated_lufs']:6.1f} | "
                f"TP={res['after']['true_peak_dbtp']:6.2f} | QC=PASS"
            )

        fc = post_json("/api/clean-fillers", {"filename": last_fn, "language": "auto"})
        print("FILLER_CLEANER  :", f"removed={fc['fillers_removed']}, saved={fc['time_saved_sec']}s, file={fc['filename']} OK")

        vc = post_json("/api/viral-clips", {"filename": last_fn, "language": "auto"})
        assert len(vc["clips"]) >= 1
        c0 = vc["clips"][0]
        ext = post_json(
            "/api/extract-clip",
            {"filename": last_fn, "rank": 1, "start_sec": c0["start_sec"], "end_sec": c0["end_sec"]},
        )
        print("VIRAL_CLIPS     :", f"found={len(vc['clips'])}, top_score={c0['score']}/100, extracted={ext['filename']} OK")

        me = post_json("/api/multi-export", {"filename": last_fn, "title": "Ultimate Creator Episode"})
        zip_bytes = urllib.request.urlopen(BASE + me["download_url"]).read()
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            names = zf.namelist()
        assert len(names) == 5, f"Expected 5 files in ZIP, got {names}"
        print("MULTI_EXPORT_ZIP:", len(names), "files ->", names)

    for f in (Path(__file__).resolve().parent / "workspace").iterdir():
        if f.is_file():
            f.unlink(missing_ok=True)
    print("\nALL AURA VOICE STUDIO v6 MARKET-LEADER TESTS PASSED!")


if __name__ == "__main__":
    main()
