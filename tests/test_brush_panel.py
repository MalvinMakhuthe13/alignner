"""The brush on the cut-out panel: painting what stays and what goes on a photo in the app."""
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def photo(tmp_path):
    img = np.full((300, 400, 3), 235, np.uint8)
    cv2.circle(img, (120, 150), 60, (40, 40, 200), -1)
    cv2.rectangle(img, (250, 90), (360, 210), (200, 60, 40), -1)
    p = tmp_path / "two.png"
    cv2.imwrite(str(p), img)
    return str(p)


def test_painting_cuts_the_photo_out_and_undo_takes_it_back(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    p = photo(tmp_path)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at.session_state["inputs"] = [p]
    at.session_state["workdir"] = str(tmp_path / "work")
    at.session_state["by_angle"] = True
    at.session_state["thumbs"] = {}
    at = at.run()
    assert not at.exception, at.exception
    key = f"brush_{zlib.crc32(p.encode())}"
    # what the brush sends on Apply: green over the circle, in shown pixels (the photo is shown as it is)
    at.session_state[key] = {"key": key, "id": "a1",
                             "strokes": [{"keep": True, "r": 10, "pts": [[90, 150], [150, 150], [120, 180]]}]}
    at = at.run()
    assert not at.exception, at.exception
    assert at.session_state["photo_strokes"][p][0]["keep"]
    assert p in at.session_state["photo_boxes"]                       # counts as cut out
    undo = [b for b in at.button if b.label == "↶ Undo the last Apply"][0]
    at = undo.click().run()
    assert not at.exception
    assert p not in at.session_state["photo_strokes"] and p not in at.session_state["photo_boxes"]
