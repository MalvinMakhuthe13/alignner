"""Two photos that only share look-alike parts must not be joined.

Real case: a car shot all round. Its four wheels look the same, so the rear-left wheel in one
photo matched the rear-right wheel in another, and the date stamp burned into the corner of
every photo matched too. Together that was enough to pass as a real pair, and Align put
photos of the left side on top of photos of the right side."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sfm import Camera, IncrementalSfM, View  # noqa: E402

W, H, F = 1200, 900, 1000.0
CAMS = {0: Camera(0, W, H, F, W / 2, H / 2)}


def _views(a, b):
    z = np.zeros((len(a), 128), np.float32)
    c = np.zeros((len(a), 3), np.uint8)
    return [View(0, "a.jpg", 0, a, z, c), View(1, "b.jpg", 0, b, z.copy(), c.copy())]


def _project(X, R, t):
    x = (R @ X.T).T + t
    return np.c_[F * x[:, 0] / x[:, 2] + W / 2, F * x[:, 1] / x[:, 2] + H / 2]


def _rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _stamp(n, rng):
    """Matches that sit still in the bottom-left corner, like a burned-in date."""
    p = rng.uniform([20, H - 60], [260, H - 20], (n, 2))
    return p, p + rng.normal(0, 0.3, p.shape)


def test_a_real_pair_with_a_date_stamp_still_lines_up_and_the_stamp_is_dropped():
    rng = np.random.default_rng(3)
    X = rng.uniform([-2, -1.5, 5], [2, 1.5, 9], (200, 3))
    a = _project(X, np.eye(3), np.zeros(3))
    b = _project(X, _rot_y(0.3), np.array([-2.0, 0, 0.3]))
    sa, sb = _stamp(40, rng)
    m = np.c_[np.arange(240), np.arange(240)]
    g = IncrementalSfM()._verify_pair(CAMS, _views(np.vstack([a, sa]), np.vstack([b, sb])), 0, 1, m)
    assert g is not None
    assert g.inliers >= 150
    assert (g.matches[:, 0] >= 200).sum() == 0          # none of the stamp matches kept


def test_a_pair_that_only_shares_a_look_alike_wheel_and_a_stamp_is_left_out():
    rng = np.random.default_rng(4)
    # one wheel seen in both photos: a flat, small patch, so it fits any camera motion
    wheel = rng.normal([300, 600], 35, (45, 2))
    Hm = np.array([[0.95, 0.05, 520], [-0.03, 1.02, -40], [0, 0, 1]])
    wb = (Hm @ np.c_[wheel, np.ones(len(wheel))].T).T
    wb = wb[:, :2] / wb[:, 2:] + rng.normal(0, 0.4, wheel.shape)
    stray_a = rng.uniform([0, 0], [W, H * 0.8], (6, 2))
    stray_b = rng.uniform([0, 0], [W, H * 0.8], (6, 2))
    sa, sb = _stamp(15, rng)
    a = np.vstack([wheel, stray_a, sa]); b = np.vstack([wb, stray_b, sb])
    m = np.c_[np.arange(len(a)), np.arange(len(a))]
    assert IncrementalSfM()._verify_pair(CAMS, _views(a, b), 0, 1, m) is None


def test_a_close_up_where_the_subject_fills_the_photo_is_kept():
    """Matches spread over the photo are fine even when they are many."""
    rng = np.random.default_rng(5)
    X = rng.uniform([-1, -0.8, 3], [1, 0.8, 4], (150, 3))
    a = _project(X, np.eye(3), np.zeros(3))
    b = _project(X, _rot_y(0.15), np.array([-0.7, 0, 0.1]))
    m = np.c_[np.arange(150), np.arange(150)]
    assert IncrementalSfM()._verify_pair(CAMS, _views(a, b), 0, 1, m) is not None
