"""The refinement of all cameras and points (bundle adjustment) stays within a fixed
memory budget, however many photos see each point.

Each observation (a point seen in a photo) costs about 2-3 KB while the refinement
runs. A dense set, 700 photos a second apart with points seen by dozens of photos, can
have several million observations: the last minutes of the line-up needed more memory
than a 16 GB PC has free. Past `ba_max_obs`, the points seen by the most photos are
refined together and the others are triangulated again from the refined cameras."""
import sys
import tracemalloc
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sfm import Camera, IncrementalSfM, Track, View, project  # noqa: E402


def _scene(n_views=60, n_pts=1500, noise=0.3, seed=0, L=None):
    """Each point seen by L photos in a row (all of them by default): long tracks."""
    rng = np.random.default_rng(seed)
    cam = Camera(id=1, width=1280, height=960, f=1100.0, cx=640.0, cy=480.0)
    X = rng.normal(0, 0.6, (n_pts, 3))
    views, truth = [], []
    for k in range(n_views):
        a = 2 * np.pi * k / n_views
        C = np.array([6 * np.cos(a), 6 * np.sin(a), 1.5])
        z = -C / np.linalg.norm(C)
        x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.stack([x, y, z])
        rvec = cv2.Rodrigues(R)[0].ravel(); tvec = -R @ C
        px, _ = project(cam, rvec, tvec, X)
        px = px + rng.normal(0, noise, px.shape)
        views.append(View(id=k, path=f"v{k}.jpg", camera_id=1, keypoints=px, descriptors=np.zeros((n_pts, 1), np.uint8),
                          colors=np.zeros((n_pts, 3), np.uint8),
                          rvec=rvec + rng.normal(0, 0.003, 3) * (k > 1), tvec=tvec + rng.normal(0, 0.02, 3) * (k > 1)))
        truth.append((rvec, tvec))
    L = L or n_views
    tracks = [Track(obs={(p + k) % n_views: p for k in range(L)}, xyz=X[p] + rng.normal(0, 0.02, 3)) for p in range(n_pts)]
    return {1: cam}, views, tracks


def _rms(cams, views, tracks):
    errs = []
    for v in views:
        X = np.array([t.xyz for t in tracks])
        px, _ = project(cams[1], v.rvec, v.tvec, X)
        errs.append(np.linalg.norm(px - v.keypoints, axis=1))
    return float(np.sqrt(np.mean(np.concatenate(errs) ** 2)))


def _refine(cap, **scene):
    cams, views, tracks = _scene(**scene)
    s = IncrementalSfM()
    s.ba_max_obs = cap
    tracemalloc.start()
    s.bundle_adjust(cams, views, tracks, refine_intrinsics=True, max_nfev=20, tol=1e-6)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak, _rms(cams, views, tracks), s.log, views


def test_small_models_are_refined_whole_as_before():
    whole = _refine(None, n_views=24, n_pts=600)
    default = _refine(IncrementalSfM.ba_max_obs, n_views=24, n_pts=600)
    assert default[2] == []                                     # nothing said: under the budget
    assert default[1] == whole[1]
    for a, b in zip(whole[3], default[3]):
        assert np.array_equal(a.rvec, b.rvec) and np.array_equal(a.tvec, b.tvec)


def test_big_models_refine_within_the_budget_and_keep_every_point_accurate():
    # 60 photos x 1,500 points seen by 30 photos each: 45,000 observations, capped at 15,000
    whole = _refine(None, n_views=60, n_pts=1500, L=30)
    capped = _refine(15_000, n_views=60, n_pts=1500, L=30)
    assert capped[0] < 0.7 * whole[0], f"{capped[0] / 1e6:.0f} MB vs {whole[0] / 1e6:.0f} MB"
    assert any("refined together" in line for line in capped[2])
    assert whole[1] < 0.5 and capped[1] < 0.5                   # every point back to the 0.3 px noise
