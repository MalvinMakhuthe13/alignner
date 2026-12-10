"""Live capture: per-photo checks, background re-alignment, coverage score and the
phone upload server (token, image-only)."""
import json
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.live import LiveCapture, photo_check  # noqa: E402
from src.capture_server import CaptureServer  # noqa: E402
from tests.synthetic_scene import make_scene  # noqa: E402


def test_photo_check_flags_blur_and_darkness():
    with tempfile.TemporaryDirectory() as td:
        paths, _, _ = make_scene(td, n=1)
        img = cv2.imread(paths[0])
        assert photo_check(img)["ok"]
        assert "blurry" in " ".join(photo_check(cv2.GaussianBlur(img, (0, 0), 6))["issues"])
        assert "too dark" in photo_check((img * 0.1).astype(np.uint8))["issues"]


def test_live_session_places_photos_and_score_grows():
    with tempfile.TemporaryDirectory() as td:
        paths, _, _ = make_scene(td + "/img", n=12)
        lc = LiveCapture(td + "/live")
        for p in paths[:6]:
            assert lc.add(Path(p).read_bytes())["ok"]
        lc.solve(); s1 = lc.status()
        for p in paths[6:]:
            lc.add(Path(p).read_bytes())
        lc.solve(); s2 = lc.status(points=500)
        assert s2["placed"] == 12
        assert s2["score"] > s1["score"]
        assert sum(sum(1 for c in b["sectors"] if c) for b in s2["dome"]) >= 6
        assert s2["next"] and len(s2["points"]) == 500
        assert lc._sfm.focal_override is not None          # focal search done once, then kept


def test_capture_server_needs_token_and_takes_only_images():
    with tempfile.TemporaryDirectory() as td:
        paths, _, _ = make_scene(td + "/img", n=2)
        srv = CaptureServer(LiveCapture(td + "/live"), host="127.0.0.1").start()
        base = f"http://127.0.0.1:{srv.port}"

        def req(path, data=None):
            try:
                r = urllib.request.urlopen(urllib.request.Request(base + path, data=data,
                                                                  method="POST" if data else "GET"))
                return r.status, r.read()
            except urllib.error.HTTPError as e:
                return e.code, e.read()
        try:
            assert req("/")[0] == 403 and req("/status?t=wrong")[0] == 403
            assert req("/upload?t=wrong", b"x")[0] == 403
            assert req("/?t=" + srv.token)[0] == 200
            assert req("/upload?t=" + srv.token, b"not a photo")[0] == 400
            code, body = req("/upload?t=" + srv.token + "&mode=detail", Path(paths[0]).read_bytes())
            assert code == 200 and json.loads(body)["index"] == 0
            st = json.loads(req("/status?t=" + srv.token)[1])
            assert st["photos"] == 1 and st["shots"][0]["mode"] == "detail"
            names = [p.name for p in Path(td, "live").iterdir()]
            assert names == ["live_0000_detail.jpg"]
        finally:
            srv.stop()
