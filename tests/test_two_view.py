"""Minimum-image-count regression: two overlapping views should initialise SfM."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.sfm import IncrementalSfM  # noqa: E402
from tests.synthetic_scene import make_scene  # noqa: E402


def test_two_overlapping_photos_produce_a_sparse_reconstruction():
    with tempfile.TemporaryDirectory() as td:
        paths, _, _ = make_scene(str(Path(td) / "images"), n=24)
        # Two-view geometry is much better conditioned when EXIF supplies focal length.
        rec = IncrementalSfM(max_features=4000, focal_px=1100.0).run(paths[:2])
        stats = rec.stats()

    assert stats["images"] == 2
    assert stats["registered"] == 2
    assert stats["points"] > 300
    assert stats["mean_reprojection_error_px"] < 1.0
    assert stats["mean_track_length"] >= 2.0
