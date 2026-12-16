"""The brush beside the box and lasso: painting what is the object on a whole photo in the app."""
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
    draw = [r for r in at.radio if r.label == "Draw with"][0]
    assert draw.options == ["Box", "Lasso", "Brush"]                  # the brush sits beside the box and lasso
    at = draw.set_value("Brush").run()
    assert not at.exception, at.exception
    key = f"brush_{zlib.crc32(p.encode())}"
    # what the brush sends on Apply: green over the circle, in shown pixels (the photo is shown as it is)
    at.session_state[key] = {"key": key, "id": "a1",
                             "strokes": [{"keep": True, "r": 10, "pts": [[90, 150], [150, 150], [120, 180]]}]}
    at = at.run()
    assert not at.exception, at.exception
    assert at.session_state["photo_strokes"][p][0]["keep"]
    assert p in at.session_state["photo_boxes"]                       # counts as selected
    tg = [t for t in at.toggle if t.label == "Keep exactly what I paint"][0]
    assert tg.value
    at = tg.set_value(False).run()                                    # turn it off: the edges are followed again
    assert not at.exception, at.exception
    assert at.session_state["brush_exact"] is False
    undo = [b for b in at.button if b.label == "↶ Undo the last Apply"][0]
    at = undo.click().run()
    assert not at.exception
    assert p not in at.session_state["photo_strokes"] and p not in at.session_state["photo_boxes"]


def test_automatic_cutout_from_a_still_camera_in_the_app(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    rng = np.random.default_rng(2)
    bg = cv2.resize(rng.integers(60, 200, (30, 40, 3)).astype(np.uint8), (400, 300), interpolation=cv2.INTER_CUBIC)
    paths = []
    for i in range(5):
        img = bg.copy()
        cv2.rectangle(img, (20 + 60 * i, 120), (120 + 60 * i, 220), (30, 30, 220), -1)
        p = tmp_path / f"s{i}.png"; cv2.imwrite(str(p), img); paths.append(str(p))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at.session_state["inputs"] = paths
    at.session_state["workdir"] = str(tmp_path / "work")
    at.session_state["by_angle"] = True
    at.session_state["thumbs"] = {}
    at = at.run()
    assert not at.exception, at.exception
    go = [b for b in at.button if b.label.startswith("✨ Select on 5 photos")][0]
    at = go.click().run()
    assert not at.exception, at.exception
    auto = at.session_state["photo_auto"]
    assert set(auto) == set(paths)
    assert all(p in at.session_state["photo_boxes"] for p in paths)    # all count as selected
    m = cv2.imread(auto[paths[2]], cv2.IMREAD_GRAYSCALE) > 127
    assert m[170, 190] and not m[20, 20]
    clear = [b for b in at.button if b.label == "Remove the automatic selections"][0]
    at = clear.click().run()
    assert not at.exception
    assert not at.session_state["photo_auto"] and not at.session_state["photo_boxes"]
