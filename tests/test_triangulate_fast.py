"""The batched triangulation must make exactly the points the per-track loop makes."""
import math

import cv2
import numpy as np

from src.sfm import Camera, IncrementalSfM, Track, View
from tests.synthetic_scene import look_at


def _scene(seed=0, n_views=7, n_pts=3000):
    rng = np.random.default_rng(seed)
    cams = {1: Camera(id=1, width=1200, height=900, f=1000.0, cx=600.0, cy=450.0, k=-0.05, k2=0.01),
            2: Camera(id=2, width=1000, height=1000, f=900.0, cx=500.0, cy=500.0)}
    X = rng.uniform(-1, 1, (n_pts, 3))
    views, P = [], []
    for i in range(n_views):
        a = 2 * math.pi * i / n_views * 0.4
        C = np.array([6 * math.cos(a), 6 * math.sin(a), 1.5])
        R, t = look_at(C, (0, 0, 0))
        cam = cams[1 + i % 2]
        from src.sfm import project
        rvec = cv2.Rodrigues(R)[0].reshape(3)
        px, _ = project(cam, rvec, t, X)
        px += rng.normal(0, 0.6, px.shape)
        bad = rng.random(len(px)) < 0.08                    # some wrong matches
        px[bad] += rng.normal(0, 25, (bad.sum(), 2))
        views.append(View(id=i, path=f"v{i}", camera_id=cam.id, keypoints=px, descriptors=np.zeros((len(px), 4), np.float32),
                          colors=np.zeros((len(px), 3), np.uint8), rvec=rvec, tvec=t))
    views[n_views - 1].rvec = views[n_views - 1].tvec = None      # one photo not placed yet
    tracks = []
    for j in range(n_pts):
        k = rng.integers(1, n_views + 1)
        obs = {int(v): j for v in rng.choice(n_views, k, replace=False)}
        tracks.append(Track(obs=obs))
    tracks[0].obs = {0: 0, 2: 0}
    return cams, views, tracks


def test_fast_triangulation_matches_loop():
    for seed in range(3):
        cams, views, tracks = _scene(seed)
        sfm = IncrementalSfM()
        sfm._diagnostics = None
        n_fast = sfm._triangulate_fast(cams, views, tracks)
        fast = [None if t.xyz is None else t.xyz.copy() for t in tracks]
        for t in tracks:
            t.xyz = None
        # with diagnostics on, the per-track loop runs
        sfm._diagnostics = type("D", (), {"triangulation_track_event": lambda *a: None,
                                          "triangulation_event": lambda *a: None})()
        n_loop = sfm.triangulate(cams, views, tracks)
        loop = [t.xyz for t in tracks]
        assert n_fast == n_loop > 100
        for a, b in zip(fast, loop):
            assert (a is None) == (b is None)
            if a is not None:
                assert np.allclose(a, b, atol=1e-9)


def test_fast_triangulation_keeps_existing_points():
    cams, views, tracks = _scene(5)
    tracks[3].xyz = np.array([9.0, 9.0, 9.0])
    sfm = IncrementalSfM()
    sfm._triangulate_fast(cams, views, tracks)
    assert np.allclose(tracks[3].xyz, 9.0)
