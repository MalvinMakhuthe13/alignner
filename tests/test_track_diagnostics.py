"""Track diagnostics must remain dataset-neutral and must not dump capture-specific components."""
import json
from pathlib import Path
from types import SimpleNamespace

from src.track_diagnostics import TrackDiagnostics


def test_rejected_merge_diagnostics_do_not_emit_special_case_component_dumps(tmp_path):
    sfm = SimpleNamespace(
        detector_name="sift", max_features=4000, feature_max_side=1600,
        ratio=0.8, min_inliers=30, max_reproj_px=4.0,
        min_tri_angle=0.01, exhaustive_limit=60, sequential_window=12,
        focal_override=None, affine_mode=False, guided=False, complete=False,
    )
    paths = ["/private/capture_a.jpg", "/private/capture_b.jpg"]
    diag = TrackDiagnostics(tmp_path / "diag", paths, sfm)
    diag.rejected_merge(
        pair=SimpleNamespace(inliers=42, h_ratio=0.1),
        pair_index=0, view_i=0, view_j=1, keypoint_i=4, keypoint_j=9,
        root_a=10, root_b=20, size_a=3, size_b=4,
        obs_a={0: 4, 2: 8}, obs_b={1: 9, 3: 7}, conflicts=[],
    )
    diag.finalize([], [], [], [], [])

    row = json.loads((tmp_path / "diag" / "rejected_merges.jsonl").read_text().splitlines()[0])
    assert row["image_i"] == "capture_a.jpg"
    assert row["image_j"] == "capture_b.jpg"
    assert "component_a_observations" not in row
    assert "component_b_observations" not in row
    source = Path(__file__).resolve().parents[1] / "src" / "track_diagnostics.py"
    code = source.read_text(encoding="utf-8")
    assert "20261028_144530" not in code
    assert "20261028_144531" not in code
