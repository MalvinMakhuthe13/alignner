"""Low-texture photos must not keep a camera that landed in the wrong place.

The late-placement recheck used to demand 300 matches, 300 inliers and 40 occupied
cells. Wide-angle matching on a dull orbit still finds hundreds of matches, but those
matches cover only about 22–33 cells, so every neighbour pair was skipped and a
misplaced camera with ~1 px reprojection error stayed in the model.
"""
import math
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.rescue import odd_camera_ids, strong_pair_limits  # noqa: E402
from src.rescue_parts import _contradiction_degree  # noqa: E402
from src.sfm import IncrementalSfM, Track, View, camera_center  # noqa: E402
from tests.synthetic_scene import look_at, render  # noqa: E402
from tests import synthetic_scene as S  # noqa: E402


def umeyama(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, Svd, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = np.trace(np.diag(Svd) @ D) / (xs ** 2).sum(1).mean()
    return s, R, mu_d - s * R @ mu_s


def dull(seed, size=1024):
    rng = np.random.default_rng(seed)
    base = np.full((size, size, 3), 150, np.uint8)
    noise = rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)
    img = cv2.addWeighted(base, 0.85, cv2.resize(noise, (size, size), interpolation=cv2.INTER_CUBIC), 0.15, 0)
    return cv2.GaussianBlur(img, (0, 0), 6)


def make_lowtexture(out, n=24, w=1280, h=960, f=1100.0, radius=5.0, height=3.0):
    Path(out).mkdir(parents=True, exist_ok=True)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    orig = S.texture
    S.texture = lambda seed, size=1024: dull(seed, size)
    names, centres = [], []
    try:
        for i in range(n):
            a = 2 * math.pi * i / n
            C = np.array([radius * math.cos(a), radius * math.sin(a), height + 0.4 * math.sin(3 * a)])
            R, t = look_at(C, (0, 0, 0.5))
            name = f"img_{i:03d}.jpg"
            cv2.imwrite(str(Path(out) / name), render(R, t, K, w, h), [cv2.IMWRITE_JPEG_QUALITY, 95])
            names.append(name)
            centres.append(C)
    finally:
        S.texture = orig
    return [str(Path(out) / n) for n in names], np.asarray(centres, float)


def test_strong_pair_floors_stay_high_on_texture_and_drop_on_dull_photos():
    rich = strong_pair_limits(28000, 28000, 101, 103)
    dull_pair = strong_pair_limits(2832, 2147, 75, 66)
    sparse = strong_pair_limits(220, 180, 40, 38)
    assert rich == (300, 300, 40)
    assert dull_pair[0] == 258 and dull_pair[1] == 215          # 0.12 / 0.10 of 2147 wide features
    assert dull_pair[2] == 20                                   # 0.30 of 66 occupied cells
    assert sparse[0] == 40 and sparse[1] == 30                  # floors, not zero
    assert sparse[2] == 16
    # the measured low-texture neighbour pair: 479 inliers over 22 cells must now count
    assert 479 >= dull_pair[1] and 22 >= dull_pair[2]


def _ring_views(n=8, radius=5.0):
    views = []
    for i in range(n):
        a = 2 * math.pi * i / n
        C = np.array([radius * math.cos(a), radius * math.sin(a), 3.0])
        R, t = look_at(C, (0, 0, 0.5))
        rvec = cv2.Rodrigues(R)[0]
        views.append(View(id=i, path=f"img_{i:03d}.jpg", camera_id=0,
                          keypoints=np.zeros((0, 2)), descriptors=np.zeros((0, 128), np.float32),
                          colors=np.zeros((0, 3), np.uint8), rvec=rvec, tvec=t.reshape(3)))
    return views


def test_odd_camera_needs_both_far_spacing_and_few_observations():
    views = _ring_views()
    tracks = [Track(obs={i: 0 for i in range(8)}, xyz=np.array([0.0, 0.0, 0.5])) for _ in range(80)]
    assert odd_camera_ids(views, tracks) == []

    # shove camera 3 far away, but leave it with as many points as the others: spacing alone is not enough
    R, t = look_at(np.array([20.0, 0.0, 3.0]), (0, 0, 0.5))
    views[3].rvec, views[3].tvec = cv2.Rodrigues(R)[0], t.reshape(3)
    assert odd_camera_ids(views, tracks) == []

    thin = [Track(obs={i: 0 for i in range(8) if i != 3}, xyz=np.array([0.0, 0.0, 0.5])) for _ in range(80)]
    thin += [Track(obs={3: 0, 2: 0}, xyz=np.array([0.1, 0.0, 0.5])) for _ in range(8)]
    assert odd_camera_ids(views, thin) == [3]


def test_lowtexture_orbit_does_not_keep_a_misplaced_camera():
    with tempfile.TemporaryDirectory() as td:
        paths, gt = make_lowtexture(td + "/imgs", n=24)
        sfm = IncrementalSfM()
        rec = sfm.run(paths)
        st = rec.stats()
        names = [Path(p).name for p in paths]
        kept = rec.registered_views
        assert kept, "the dull orbit should still place most photos"
        est = np.array([camera_center(v) for v in kept])
        g = gt[[v.id for v in kept]]
        s, R, t = umeyama(est, g)
        err = np.linalg.norm((s * est @ R.T + t) - g, axis=1)
        size = np.linalg.norm(g - g.mean(0), axis=1).mean()
        pct = err / size * 100
        print("lowtexture", st, "kept", [names[v.id] for v in kept],
              f"centre RMSE {np.sqrt((pct ** 2).mean()):.3f}% max {pct.max():.3f}%")
        print("log", rec.log[-8:])
        # img_007 was the silent failure: 130 % of scene size, 87 deg, still counted as placed
        if rec.views[7].registered:
            assert pct[ [v.id for v in kept].index(7) ] < 5.0, pct
        else:
            assert any("img_007" in line for line in rec.log), rec.log
        assert pct.max() < 5.0, pct
        assert len(kept) >= 23
        assert any("warning:" in line and "pairs were verified" in line for line in rec.log), rec.log


def test_recheck_prioritizes_a_camera_with_multiple_independent_contradictions():
    bad_pairs = [(6, 7), (7, 8)]
    degree = _contradiction_degree(bad_pairs)
    hold = {6: 100, 7: 300, 8: 110}
    first_pair = bad_pairs[0]
    priority = sorted(first_pair, key=lambda view_id: (-degree[view_id], hold[view_id]))
    assert priority[0] == 7
