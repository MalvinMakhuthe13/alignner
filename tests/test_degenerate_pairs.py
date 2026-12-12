"""One pair of photos OpenCV can't solve must never stop Align.

With OpenCV 5 the 5-point solver stops with "Assertion failed ... in function 'solvePoly'"
when a pair has no motion at all (the same frame twice, a video pause) or all its matches
lie on one line. Such a pair is left out and the rest still lines up."""
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sfm import Camera, IncrementalSfM, View  # noqa: E402
from tests.synthetic_scene import make_scene  # noqa: E402


def _views(a, b):
    z = np.zeros((len(a), 128), np.float32)
    c = np.zeros((len(a), 3), np.uint8)
    return [View(0, "a.jpg", 0, a, z, c), View(1, "b.jpg", 0, b, z.copy(), c.copy())]


def test_a_pair_opencv_cannot_solve_is_left_out():
    rng = np.random.default_rng(1)
    cam = {0: Camera(0, 960, 720, 800.0, 480, 360)}
    kp = rng.uniform([0, 0], [960, 720], (300, 2))
    line = np.c_[np.linspace(10, 950, 300), np.full(300, 360.0)]
    m = np.c_[np.arange(300), np.arange(300)]
    sfm = IncrementalSfM()
    assert sfm._verify_pair(cam, _views(kp, kp.copy()), 0, 1, m) is None          # same frame twice
    assert sfm._verify_pair(cam, _views(line, line * [1.01, 1]), 0, 1, m) is None  # all on one line


def test_align_goes_on_when_the_same_photo_is_in_twice():
    with tempfile.TemporaryDirectory() as td:
        paths, _, _ = make_scene(td + "/img", n=12, w=640, h=480, f=560.0)
        twin = str(Path(td) / "img" / "img_000_copy.jpg")
        shutil.copy(paths[0], twin)
        t0 = time.time()
        rec = IncrementalSfM().run(paths + [twin])
        placed = [v for v in rec.views if v.registered]
        assert len(placed) >= 12, rec.log[-5:]
        assert time.time() - t0 < 600
