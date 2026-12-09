import json
from pathlib import Path

import cv2
import numpy as np

from src.registration_diagnostics import RegistrationTrace
from src.sfm import Camera, IncrementalSfM, Track, View


def _registration_fixture():
    cam = Camera(id=1, width=640, height=480, f=500.0, cx=320.0, cy=240.0)
    points = np.array([
        [-1.1, -0.7, 4.2], [-0.6, 0.8, 4.8], [0.2, -0.9, 5.1],
        [0.8, 0.7, 5.6], [1.2, -0.2, 6.1], [-0.9, 0.1, 6.4],
        [0.4, 1.0, 4.4], [1.0, 0.3, 7.0], [-0.2, 0.4, 5.9],
        [-1.3, 0.5, 7.2], [0.7, -0.6, 3.9], [0.1, 0.9, 6.8],
        [-0.4, -0.3, 5.3], [1.3, 0.9, 7.5], [-1.0, -0.8, 6.0],
        [0.5, 0.2, 4.6], [-0.7, 0.6, 7.8], [0.9, -0.9, 5.0],
        [0.3, -0.1, 6.2], [-1.2, 0.9, 5.5],
    ], dtype=np.float64)
    rvec = np.array([0.01, -0.02, 0.005], dtype=np.float64)
    tvec = np.array([-0.45, 0.02, 0.01], dtype=np.float64)
    K = cam.K()
    first_px, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), K, np.zeros(5))
    second_px, _ = cv2.projectPoints(points, rvec, tvec, K, np.zeros(5))
    first = View(0, "first.jpg", 1, first_px.reshape(-1, 2),
                 np.zeros((len(points), 128), np.float32), np.zeros((len(points), 3), np.uint8),
                 rvec=np.zeros(3), tvec=np.zeros(3))
    second = View(1, "second.jpg", 1, second_px.reshape(-1, 2),
                  np.zeros((len(points), 128), np.float32), np.zeros((len(points), 3), np.uint8))
    tracks = [Track(obs={0: i, 1: i}, xyz=p.copy()) for i, p in enumerate(points)]
    return {1: cam}, [first, second], tracks


def _run_registration(tmp_path, with_trace):
    cams, views, tracks = _registration_fixture()
    sfm = IncrementalSfM(min_inliers=24)
    if with_trace:
        sfm._registration_trace = RegistrationTrace(tmp_path / "registration_attempts.jsonl")
    cv2.setRNGSeed(12345)
    registered_id = sfm.register_next(cams, views, tracks)
    return registered_id, views[1].rvec.copy(), views[1].tvec.copy(), sfm


def test_registration_trace_does_not_change_decision_or_pose(tmp_path):
    plain = _run_registration(tmp_path, False)
    traced = _run_registration(tmp_path, True)
    assert plain[0] == traced[0] == 1
    np.testing.assert_allclose(plain[1], traced[1], rtol=0, atol=1e-10)
    np.testing.assert_allclose(plain[2], traced[2], rtol=0, atol=1e-10)
    rows = [json.loads(line) for line in (tmp_path / "registration_attempts.jsonl").read_text().splitlines()]
    candidate = next(row for row in rows if row["record"] == "candidate")
    assert candidate["reason"] == "accepted"
    assert candidate["pnp_attempted"] is True
    assert candidate["lm_refinement_reached"] is True


def test_pnp_failure_is_recorded_and_other_candidates_are_considered(tmp_path, monkeypatch):
    cams, views, tracks = _registration_fixture()
    # Add a second unregistered view with enough correspondences.
    extra = View(2, "third.jpg", 1, views[1].keypoints.copy(),
                 np.zeros_like(views[1].descriptors), np.zeros_like(views[1].colors))
    views.append(extra)
    for track in tracks:
        track.obs[2] = track.obs[1]
    calls = {"count": 0}

    def fake_pnp(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            return False, None, None, None
        return True, np.zeros((3, 1)), np.array([[-0.45], [0.02], [0.01]]), np.arange(20).reshape(-1, 1)

    monkeypatch.setattr(cv2, "solvePnPRansac", fake_pnp)
    sfm = IncrementalSfM(min_inliers=24)
    sfm._registration_trace = RegistrationTrace(tmp_path / "registration_attempts.jsonl")
    result = sfm.register_next(cams, views, tracks)
    assert result in (1, 2)
    rows = [json.loads(line) for line in (tmp_path / "registration_attempts.jsonl").read_text().splitlines()]
    candidates = [row for row in rows if row["record"] == "candidate"]
    assert any(row["reason"] == "pnp_failed" for row in candidates)
    assert any(row["reason"] == "accepted" for row in candidates)


def test_threshold_stop_records_all_remaining_candidates(tmp_path):
    cams, views, tracks = _registration_fixture()
    views[1].rvec = np.zeros(3)
    views[1].tvec = np.zeros(3)
    for track in tracks:
        track.obs.pop(1, None)
    views.append(View(2, "second_candidate.jpg", 1, np.zeros((10, 2)),
                      np.zeros((10, 128), np.float32), np.zeros((10, 3), np.uint8)))
    views.append(View(3, "third_candidate.jpg", 1, np.zeros((1, 2)),
                      np.zeros((1, 128), np.float32), np.zeros((1, 3), np.uint8)))
    for index, track in enumerate(tracks[:10]):
        track.obs[2] = index
    tracks[0].obs[3] = 0
    sfm = IncrementalSfM(min_inliers=24)
    sfm._registration_trace = RegistrationTrace(tmp_path / "registration_attempts.jsonl")
    assert sfm.register_next(cams, views, tracks) is None
    rows = [json.loads(line) for line in (tmp_path / "registration_attempts.jsonl").read_text().splitlines()]
    candidates = [row for row in rows if row["record"] == "candidate"]
    assert {row["image"] for row in candidates} == {"second_candidate.jpg", "third_candidate.jpg"}
    assert any(row["reason"] == "below_min_correspondences" and not row["skipped_due_to_threshold"]
               for row in candidates)
    assert any(row["skipped_due_to_threshold"] for row in candidates)
    assert any(row.get("termination_reason") == "below_min_correspondence_threshold"
               for row in rows if row["record"] == "invocation_summary")


def test_zero_correspondence_views_are_recorded(tmp_path):
    cams, views, tracks = _registration_fixture()
    views.append(View(2, "zero.jpg", 1, np.zeros((0, 2)),
                      np.zeros((0, 128), np.float32), np.zeros((0, 3), np.uint8)))
    sfm = IncrementalSfM(min_inliers=24)
    sfm._registration_trace = RegistrationTrace(tmp_path / "registration_attempts.jsonl")
    assert sfm.register_next(cams, views, tracks) == 1
    rows = [json.loads(line) for line in (tmp_path / "registration_attempts.jsonl").read_text().splitlines()]
    zero = next(row for row in rows if row.get("image") == "zero.jpg")
    assert zero["correspondence_count"] == 0
    assert zero["skipped_due_to_threshold"] is False
    assert zero["skip_reason"] == "zero_correspondences"


def test_registration_diagnostic_write_failure_is_nonfatal(tmp_path, monkeypatch, caplog):
    cams, views, tracks = _registration_fixture()
    sfm = IncrementalSfM(min_inliers=24)
    trace = RegistrationTrace(tmp_path / "registration_attempts.jsonl")
    def fail_open(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(Path, "open", fail_open)
    sfm._registration_trace = trace
    cv2.setRNGSeed(12345)
    assert sfm.register_next(cams, views, tracks) == 1
    assert "Could not write registration diagnostics" in caplog.text


def test_registration_summary_counts_persisted_records(tmp_path):
    path = tmp_path / "registration_attempts.jsonl"
    trace = RegistrationTrace(path)
    trace.begin_invocation(invocation_id=1, run_pass=1, unregistered_count=2,
                           candidates_with_correspondences=1, zero_correspondence_count=1,
                           minimum_correspondences=12)
    trace.record_candidate({
        "invocation_id": 1, "candidate_order": 0, "view_id": 1, "image": "x.jpg",
        "correspondence_count": 20, "minimum_correspondences": 12,
        "pnp_attempted": True, "solver_success": True, "inlier_count": 18,
        "inlier_ratio": 0.9, "lm_refinement_reached": True, "registration_accepted": True,
        "reason": "accepted", "candidate_evaluated": True, "elapsed_seconds": 0.1,
    })
    trace.end_invocation(1, outcome="camera_registered", termination_reason="camera_registered",
                         registered_view_id=1)
    trace.finalize(views=[], termination_reason="camera_registered")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    summary = next(row for row in rows if row["record"] == "summary")
    candidate_rows = [row for row in rows if row["record"] == "candidate"]
    assert summary["total_registration_invocations"] == 1
    assert summary["total_candidates_recorded"] == len(candidate_rows) == 1
    assert summary["pnp_attempts"] == sum(row["pnp_attempted"] for row in candidate_rows)
    assert summary["accepted_cameras"] == sum(row["registration_accepted"] for row in candidate_rows)


def test_registration_summary_distinguishes_all_cameras_registered(tmp_path):
    cams, views, tracks = _registration_fixture()
    views[1].rvec = np.zeros(3)
    views[1].tvec = np.zeros(3)
    sfm = IncrementalSfM(min_inliers=24)
    sfm._registration_trace = RegistrationTrace(tmp_path / "registration_attempts.jsonl")
    assert sfm.register_next(cams, views, tracks) is None
    assert sfm._registration_last_termination_reason == "all_cameras_registered"
