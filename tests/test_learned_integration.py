"""Real DISK + LightGlue CPU reconstruction test under viewpoint and lighting change.

The optional dependency job installs the learned stack and runs this test.
The normal core suite skips it when the optional stack is not installed.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("lightglue")

from src.sfm import IncrementalSfM  # noqa: E402
from tests.synthetic_scene import make_scene  # noqa: E402


def test_disk_lightglue_reconstructs_two_views_across_exposure_change(tmp_path):
    paths, _, _ = make_scene(
        str(tmp_path / "scene"), n=24, w=640, h=480, f=550.0
    )
    original = cv2.imread(paths[1], cv2.IMREAD_COLOR)
    assert original is not None

    # Simulate a substantial exposure shift plus a soft spatial shadow.
    # The original capture pixels are not modified.
    h, w = original.shape[:2]
    shadow = np.linspace(0.58, 1.0, w, dtype=np.float32)[None, :, None]
    altered = np.clip(
        original.astype(np.float32) * shadow * 0.72 + 18, 0, 255
    ).astype(np.uint8)
    altered_path = tmp_path / "viewpoint_and_exposure_changed.jpg"
    assert cv2.imwrite(str(altered_path), altered)

    sfm = IncrementalSfM(
        detector="disk",
        max_features=1024,
        feature_max_side=640,
        focal_px=550.0,
        illumination_normalization=True,
    )
    rec = sfm.run([paths[0], str(altered_path)])
    stats = rec.stats()

    assert stats["images"] == 2
    assert stats["registered"] == 2
    assert stats["points"] >= 50
    assert stats["mean_reprojection_error_px"] < 2.0
    assert rec.pairs and rec.pairs[0].inliers >= 30

    matches = rec.pairs[0].matches
    assert matches.ndim == 2 and matches.shape[1] == 2
    assert matches.min() >= 0
    assert matches[:, 0].max() < len(rec.views[0].keypoints)
    assert matches[:, 1].max() < len(rec.views[1].keypoints)


def test_disk_lightglue_registers_third_view_after_lighting_change(tmp_path):
    paths, _, _ = make_scene(
        str(tmp_path / "three_view_scene"), n=24, w=640, h=480, f=550.0
    )
    original = cv2.imread(paths[1], cv2.IMREAD_COLOR)
    assert original is not None

    # The middle view has a different exposure and a broad spatial shadow.
    h, w = original.shape[:2]
    shadow = np.linspace(0.62, 1.0, w, dtype=np.float32)[None, :, None]
    altered = np.clip(
        original.astype(np.float32) * shadow * 0.70 + 20, 0, 255
    ).astype(np.uint8)
    altered_path = tmp_path / "middle_view_changed.jpg"
    assert cv2.imwrite(str(altered_path), altered)

    sfm = IncrementalSfM(
        detector="disk",
        max_features=1024,
        feature_max_side=640,
        focal_px=550.0,
        illumination_normalization=True,
    )
    rec = sfm.run([paths[0], str(altered_path), paths[2]])
    stats = rec.stats()

    assert stats["images"] == 3
    assert stats["registered"] == 3
    assert stats["points"] >= 60
    assert stats["mean_reprojection_error_px"] < 2.0
    assert sum(pair.inliers for pair in rec.pairs) >= 60
    assert all(view.rvec is not None and view.tvec is not None for view in rec.views)

