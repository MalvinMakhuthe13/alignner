"""Regression tests for incremental image-registration candidate selection."""
import numpy as np

from src.sfm import Camera, IncrementalSfM, Track, View


def test_registration_skips_weak_candidate_and_tries_next(monkeypatch):
    camera = Camera(id=1, width=640, height=480, f=500.0, cx=320.0, cy=240.0)

    def make_view(view_id, count, registered=False):
        return View(
            id=view_id,
            path=f"image_{view_id}.jpg",
            camera_id=1,
            keypoints=np.column_stack(
                [np.linspace(50, 550, count), np.linspace(60, 420, count)]
            ).astype(np.float64),
            descriptors=np.zeros((count, 128), dtype=np.float32),
            colors=np.zeros((count, 3), dtype=np.uint8),
            rvec=np.zeros(3) if registered else None,
            tvec=np.zeros(3) if registered else None,
        )

    views = [
        make_view(0, 20, registered=True),
        make_view(1, 5),   # highest candidate count, but below PnP minimum
        make_view(2, 15),  # should still be attempted and registered
    ]
    tracks = [
        Track(obs={1: i}, xyz=np.array([float(i), 0.0, 5.0]))
        for i in range(5)
    ] + [
        Track(obs={2: i}, xyz=np.array([float(i), 1.0, 5.0]))
        for i in range(15)
    ]

    calls = []

    def fake_pnp(obj, img, *args, **kwargs):
        calls.append(len(obj))
        return (
            True,
            np.zeros((3, 1), dtype=np.float64),
            np.array([[0.0], [0.0], [1.0]], dtype=np.float64),
            np.arange(len(obj), dtype=np.int32).reshape(-1, 1),
        )

    def fake_refine(obj, img, K, dist, rvec, tvec):
        return rvec, tvec

    monkeypatch.setattr("src.sfm.cv2.solvePnPRansac", fake_pnp)
    monkeypatch.setattr("src.sfm.cv2.solvePnPRefineLM", fake_refine)

    sfm = IncrementalSfM(min_inliers=30)
    registered_id = sfm.register_next({1: camera}, views, tracks)

    assert registered_id == 2
    assert calls == [15]
    assert views[2].registered
    assert not views[1].registered
