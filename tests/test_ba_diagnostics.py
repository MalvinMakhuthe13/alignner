import json

import cv2
import numpy as np

from src.ba_diagnostics import BundleAdjustmentTrace
from src.sfm import Camera, IncrementalSfM, Track, View


def _fixture_views_and_tracks():
    cam = Camera(id=1, width=640, height=480, f=500.0, cx=320.0, cy=240.0)
    points = np.array([
        [-1.0, -0.5, 4.0], [0.5, -0.4, 4.5], [1.0, 0.6, 5.0],
        [-0.7, 0.8, 5.5], [0.2, 0.1, 3.8], [1.2, -0.2, 6.0],
        [-1.1, 0.2, 6.5], [0.4, 0.9, 4.8],
    ], dtype=np.float64)
    true_poses = [(np.zeros(3), np.zeros(3)), (np.zeros(3), np.array([-0.4, 0.0, 0.0]))]
    views = []
    for vid, (rvec, tvec) in enumerate(true_poses):
        px, _ = cv2.projectPoints(points, rvec, tvec,
                                 np.array([[cam.f, 0, cam.cx], [0, cam.f, cam.cy], [0, 0, 1.0]]),
                                 np.zeros(5))
        views.append(View(
            id=vid, path=f"view_{vid}.jpg", camera_id=1,
            keypoints=px.reshape(-1, 2), descriptors=np.zeros((len(points), 128), np.float32),
            colors=np.zeros((len(points), 3), np.uint8),
            rvec=rvec.copy(), tvec=(tvec + (np.array([0.02, 0.0, 0.0]) if vid else 0)).copy(),
        ))
    tracks = [Track(obs={0: i, 1: i}, xyz=p + np.array([0.01, 0.0, 0.0])) for i, p in enumerate(points)]
    return {1: cam}, views, tracks


def _run_ba(with_trace, directory):
    cams, views, tracks = _fixture_views_and_tracks()
    sfm = IncrementalSfM()
    sfm._diagnostics = None
    sfm._ba_stage = "test_stage"
    sfm._ba_trace = BundleAdjustmentTrace(directory / "bundle_adjustment.jsonl") if with_trace else None
    rms = sfm.bundle_adjust(cams, views, tracks, refine_intrinsics=False, max_nfev=12)
    return rms, np.asarray([v.rvec.tolist() + v.tvec.tolist() for v in views]), np.asarray([t.xyz for t in tracks])


def test_bundle_adjustment_trace_records_multiple_invocations_and_4x4_grids(tmp_path):
    trace = BundleAdjustmentTrace(tmp_path / "ba.jsonl")
    cams, views, tracks = _fixture_views_and_tracks()
    for invocation in (1, 2):
        trace.begin(invocation_id=invocation, stage="unit_test", registered_views=views,
                    free_views=views[1:], fixed_view_ids={0}, points=tracks, views=views,
                    cams=cams, max_points=6000, point_cap_applied=False,
                    view_ids=[1], refine_intrinsics=False)
        trace.initial(invocation, np.zeros((4, 2)), 0.0, np.zeros((0, 3)), cams, [])
        trace.finish(invocation, np.zeros((4, 2)), 0.0, np.zeros((0, 3)), cams, [], 0.0, 0.0)
    rows = [json.loads(line) for line in (tmp_path / "ba.jsonl").read_text().splitlines()]
    invocations = [r for r in rows if r["record"] == "invocation"]
    assert len(invocations) == 2
    grid = invocations[0]["spatial_observation_grids"]["0"]["counts_4x4"]
    assert len(grid) == 4 and all(len(row) == 4 for row in grid)


def test_bundle_adjustment_trace_distinguishes_accepted_and_rejected_steps(tmp_path):
    trace = BundleAdjustmentTrace(tmp_path / "ba.jsonl")
    trace._counts[7] = {"accepted": 0, "rejected": 0, "last_rms": 1.0}
    common = dict(
        invocation_id=7, iteration=0, lam_before=0.001, lam_after=0.005,
        residual=np.array([[3.0, 0.0], [0.0, 0.0]]), robust_cost=5.0,
        previous_robust_cost=6.0, proposed_pose_step=np.zeros(6),
        proposed_intrinsics_step=np.zeros(0), proposed_point_step=np.zeros((1, 3)),
        current_poses=np.zeros((1, 6)), proposed_poses=np.zeros((1, 6)),
        current_intrinsics=np.zeros((0, 3)), proposed_intrinsics=np.zeros((0, 3)),
        current_points=np.zeros((1, 3)), proposed_points=np.zeros((1, 3)),
        cameras={}, camera_ids=[],
    )
    trace.iteration(accepted=False, **common)
    trace.iteration(accepted=True, **{**common, "iteration": 1, "lam_after": 0.000333})
    rows = [json.loads(line) for line in (tmp_path / "ba.jsonl").read_text().splitlines()]
    steps = [r for r in rows if r["record"] == "iteration"]
    assert [r["accepted"] for r in steps] == [False, True]
    assert steps[0]["residuals_proposed"]["norm_percentiles_px"]["p50"] == 1.5
    assert set(steps[0]["residuals_proposed"]["counts_over_px"]) == {"2", "4", "8", "16", "32", "100", "1000"}


def test_enabling_ba_trace_does_not_change_optimizer_results(tmp_path):
    plain = _run_ba(False, tmp_path)
    traced = _run_ba(True, tmp_path)
    assert plain[0] == traced[0]
    np.testing.assert_array_equal(plain[1], traced[1])
    np.testing.assert_array_equal(plain[2], traced[2])
    records = [json.loads(line) for line in (tmp_path / "bundle_adjustment.jsonl").read_text().splitlines()]
    assert any(r["record"] == "invocation" for r in records)
    assert any(r["record"] == "initial" for r in records)
    assert any(r["record"] == "summary" for r in records)

    # This fixture has two registered views, eight shared 3D points, and a
    # deliberately perturbed second pose/point set. bundle_adjust() always
    # enters its LM loop for this non-empty, observable problem (at least
    # three iterations unless the optimizer exits early after an accepted
    # step), so requiring an iteration record here is meaningful.
    iteration_records = [
        row for row in records
        if row["record"] == "iteration"
    ]
    summary = next(
        row for row in reversed(records)
        if row["record"] == "summary"
    )
    assert len(iteration_records) > 0
    assert summary["accepted_steps"] == sum(
        row["accepted"] for row in iteration_records
    )
    assert summary["rejected_steps"] == sum(
        not row["accepted"] for row in iteration_records
    )


def test_ba_trace_records_skipped_and_sparse_backend_summaries(tmp_path):
    trace = BundleAdjustmentTrace(tmp_path / "ba.jsonl")
    trace.skip(1, stage="initialization", reason="no_optimizable_points",
               registered_views=2, free_views=1, view_ids=None, refine_intrinsics=False)
    trace.sparse_finish(2, stage="incremental_growth", rms=0.72, points=1200,
                        observations=4600, remaining_points=35)
    rows = [json.loads(line) for line in (tmp_path / "ba.jsonl").read_text().splitlines()]
    skipped, sparse = [row for row in rows if row["record"] == "summary"]
    assert skipped["outcome"] == "skipped"
    assert skipped["reason"] == "no_optimizable_points"
    assert sparse["backend"] == "sparse_bundle_adjust"
    assert sparse["final_ordinary_rms_px"] == 0.72
