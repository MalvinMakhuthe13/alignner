"""Real DISK + LightGlue CPU smoke test.

The optional dependency job installs the learned stack and runs this test. The
normal core suite skips it when the optional stack is not installed.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("lightglue")

from src.sfm import IncrementalSfM  # noqa: E402
from tests.synthetic_scene import make_scene  # noqa: E402


def test_disk_lightglue_matches_across_exposure_change(tmp_path):
    paths, _, _ = make_scene(str(tmp_path / "scene"), n=1, w=640, h=480, f=550.0)
    original = cv2.imread(paths[0], cv2.IMREAD_COLOR)
    assert original is not None

    # Simulate a substantial exposure shift plus a soft spatial shadow. CLAHE
    # is applied only to the feature input; the saved source image stays intact.
    h, w = original.shape[:2]
    shadow = np.linspace(0.58, 1.0, w, dtype=np.float32)[None, :, None]
    altered = np.clip(original.astype(np.float32) * shadow * 0.72 + 18, 0, 255).astype(np.uint8)
    altered_path = tmp_path / "exposure_changed.jpg"
    assert cv2.imwrite(str(altered_path), altered)

    sfm = IncrementalSfM(
        detector="disk",
        max_features=512,
        feature_max_side=640,
        illumination_normalization=True,
    )
    _, views = sfm.extract([paths[0], str(altered_path)])

    assert len(views) == 2
    assert all(v.match_features is not None for v in views)
    assert len(views[0].keypoints) >= 50
    assert len(views[1].keypoints) >= 50

    matches = sfm._learned_matches(views[0], views[1])
    assert matches.ndim == 2 and matches.shape[1] == 2
    assert len(matches) >= 20, f"Only {len(matches)} learned matches survived"
    assert matches.min() >= 0
    assert matches[:, 0].max() < len(views[0].keypoints)
    assert matches[:, 1].max() < len(views[1].keypoints)
