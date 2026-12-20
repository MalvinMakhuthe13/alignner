"""Dark photos (a dim room, a shoe on a stand at night) still give enough features to align."""
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.sfm import IncrementalSfM  # noqa: E402
from tests.synthetic_scene import make_scene  # noqa: E402


def test_dark_photo_keeps_its_features():
    with tempfile.TemporaryDirectory() as d:
        make_scene(d, n=2)
        src = sorted(Path(d).glob("img_*.jpg"))[0]
        img = cv2.imread(str(src))
        dark = Path(d) / "dark.png"
        cv2.imwrite(str(dark), (img.astype(np.float32) * 0.15).astype(np.uint8))
        assert np.median(cv2.imread(str(dark), 0)) < 30
        sfm = IncrementalSfM(max_features=4000, focal_px=1100.0)
        bright, dim = sfm._features_one(str(src)), sfm._features_one(str(dark))
        assert isinstance(bright, dict) and isinstance(dim, dict)
        # without the lift the dark copy gives ~40 features and is skipped; with it, most come back
        assert len(dim["pts"]) >= 0.6 * len(bright["pts"])


def test_bright_photo_is_left_as_it_is():
    with tempfile.TemporaryDirectory() as d:
        make_scene(d, n=2)
        src = str(sorted(Path(d).glob("img_*.jpg"))[0])
        assert np.median(cv2.imread(src, 0)) >= 60
        a = IncrementalSfM(max_features=4000, focal_px=1100.0)._features_one(src)
        img = cv2.imread(src)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kps = cv2.SIFT_create(4000).detect(gray, None)
        # same order of features as plain SIFT on the photo (no contrast lift)
        assert abs(len(a["pts"]) - min(len(kps), 4000)) <= 0.1 * len(kps)
