import json

import numpy as np

from src.ba_diagnostics import BundleAdjustmentTrace


def test_nonfinite_residuals_are_reported_without_breaking_jsonl(tmp_path):
    trace = BundleAdjustmentTrace(tmp_path / "ba.jsonl")
    trace._counts[9] = {"accepted": 0, "rejected": 0, "last_rms": 0.0}
    trace.iteration(
        9, iteration=0, accepted=False, lam_before=0.001, lam_after=0.005,
        residual=np.array([[np.nan, 0.0], [np.inf, 1.0]]), robust_cost=float("inf"),
        previous_robust_cost=1.0, proposed_pose_step=np.zeros(6),
        proposed_intrinsics_step=np.zeros(0), proposed_point_step=np.zeros((1, 3)),
        current_poses=np.zeros((1, 6)), proposed_poses=np.zeros((1, 6)),
        current_intrinsics=np.zeros((0, 3)), proposed_intrinsics=np.zeros((0, 3)),
        current_points=np.zeros((1, 3)), proposed_points=np.zeros((1, 3)),
        cameras={}, camera_ids=[],
    )
    row = json.loads((tmp_path / "ba.jsonl").read_text().splitlines()[0])
    assert row["finite"]["residuals"] is False
    assert row["residuals_proposed"]["nonfinite_observations"] == 2
    assert row["finite"]["robust_cost"] is False
