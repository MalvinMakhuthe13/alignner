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


def _look_at(C, target, up=(0, -1.0, 0)):
    """World → camera R, t for a camera at C looking at target (camera y down)."""
    z = np.asarray(target, float) - C; z /= np.linalg.norm(z)
    x = np.cross(up, z); x /= np.linalg.norm(x); y = np.cross(z, x)
    R = np.stack([x, y, z]); return R, -R @ C


def test_a_closeup_at_a_slant_gets_its_own_camera(tmp_path):
    """Two full shots of a textured panel, and a close-up from much nearer at a slant: the close-up's
    camera is solved from the panel itself (no box drawn), and lands where it was taken."""
    from src.closeup_place import find_camera, surface_features
    from src.splat_make import Scene
    tex = _scene(800, 500)
    # the panel: z = 0, x in [-2, 2], y in [-1.25, 1.25], texture pixel (u, v) at x = u/200 - 2, y = v/200 - 1.25
    T = np.array([[1 / 200, 0, -2], [0, 1 / 200, -1.25], [0, 0, 1.0]])       # texture px → panel (x, y)
    ys, xs = np.mgrid[0:500:2, 0:800:2]
    P = np.c_[xs.ravel() / 200 - 2, ys.ravel() / 200 - 1.25, np.zeros(xs.size)]

    def shot(K, R, t, w, h):
        H = K @ np.c_[R[:, :2], t] @ T                                          # texture px → image px
        im = cv2.warpPerspective(tex, H, (w, h), flags=cv2.INTER_LINEAR)
        a = cv2.warpPerspective(np.full(tex.shape[:2], 255, np.uint8), H, (w, h), flags=cv2.INTER_NEAREST)
        return np.dstack([im, a])
    w, h = 800, 500
    names, paths, Ks, Rs, ts = [], [], [], [], []
    for k, C in enumerate([np.array([-1.0, -0.3, -7.0]), np.array([1.2, 0.2, -7.0])]):
        K = np.array([[1.2 * w, 0, w / 2], [0, 1.2 * w, h / 2], [0, 0, 1.0]])
        R, t = _look_at(C, (0, 0, 0)); p = tmp_path / f"{k:02d}_full.png"
        cv2.imwrite(str(p), shot(K, R, t, w, h))
        names.append(p.name); paths.append(str(p)); Ks.append(K); Rs.append(R); ts.append(t)
    lens = Ks[0][0, 0] / w
    scene = Scene(names, paths, Ks, Rs, ts, [(w, h)] * 2, P, np.zeros((len(P), 3), np.uint8))
    Cc = np.array([1.6, 0.4, -2.2])                                             # near, from the side
    Kc = np.array([[lens * w, 0, w / 2], [0, lens * w, h / 2], [0, 0, 1.0]])
    Rc, tc = _look_at(Cc, (0.4, 0.1, 0))
    close = shot(Kc, Rc, tc, w, h)[..., :3]
    feats = surface_features(scene, P, [0, 1])
    cam = find_camera(close, feats, scene, [0, 1], P, lens)
    assert cam is not None and cam["features"] >= 40
    C_found = -cam["R"].T @ cam["t"]
    assert np.linalg.norm(C_found - Cc) < 0.1 * np.linalg.norm(Cc), C_found
    assert cam["on"] in names and cam["box"][2] > cam["box"][0]


def test_a_closeup_that_matches_nothing_gets_no_camera(tmp_path):
    from src.closeup_place import find_camera
    other = np.random.default_rng(5).integers(0, 255, (400, 600, 3), dtype=np.uint8)
    assert find_camera(other, [(None, None, None)], None, [0], np.zeros((10, 3)), 1.2) is None
