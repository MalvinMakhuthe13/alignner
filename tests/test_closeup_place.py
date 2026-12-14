"""Close-up matching: a zoomed, slightly turned crop of a textured photo is found inside its box."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.closeup_place import box_H, even_colour, match  # noqa: E402


def _scene(w=800, h=500):
    rng = np.random.default_rng(1)
    img = np.full((h, w, 3), 200, np.uint8)
    for _ in range(400):
        c = tuple(int(x) for x in rng.integers(0, 255, 3))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        cv2.circle(img, (x, y), int(rng.integers(3, 14)), c, -1)
    for _ in range(60):
        cv2.putText(img, "ABC"[int(rng.integers(0, 3))], (int(rng.integers(0, w)), int(rng.integers(0, h))),
                    0, 0.6, (0, 0, 0), 2)
    return img


def test_match_finds_the_closeup_in_its_box():
    full = _scene()
    box = (300, 180, 500, 310)                                   # where the part is on the full shot
    # the close-up: that part, 4× bigger, a little turned and warmer (other light)
    src = np.float32([[300, 180], [500, 180], [500, 310], [300, 310]])
    dst = np.float32([[0, 20], [800, 0], [790, 520], [10, 500]])
    T = cv2.getPerspectiveTransform(src, dst)
    close = cv2.warpPerspective(full, T, (800, 520))
    close = np.clip(close.astype(np.int16) + [0, 10, 30], 0, 255).astype(np.uint8)
    loose = (280, 170, 530, 330)                                 # the person's box is only roughly right
    H, n = match(close, full, None, loose)
    assert H is not None and n >= 25
    Ht = np.linalg.inv(T)                                         # true close-up → full
    pts = np.float32([[100, 100], [700, 120], [400, 400]]).reshape(-1, 1, 2)
    err = np.abs(cv2.perspectiveTransform(pts, H) - cv2.perspectiveTransform(pts, Ht)).max()
    assert err < 3.0, err


def test_match_refuses_an_unrelated_closeup():
    full = _scene()
    other = np.random.default_rng(5).integers(0, 255, (400, 600, 3), dtype=np.uint8)
    H, _ = match(other, full, None, (300, 180, 500, 310))
    assert H is None


def test_box_and_colour():
    H = box_H((10, 20, 110, 70), 200, 100)
    p = cv2.perspectiveTransform(np.float32([[[200, 100]]]), H)[0, 0]
    assert np.allclose(p, [110, 70], atol=1e-3)
    a = np.full((50, 50, 3), (60, 90, 160), np.uint8); b = np.full((50, 50, 3), (90, 90, 90), np.uint8)
    out = even_colour(a, b, np.ones((50, 50), bool))
    assert np.abs(out.astype(int) - b.astype(int)).max() < 8
