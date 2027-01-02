"""Registration diagnostics must be observational and resilient to I/O failures."""
import json
from pathlib import Path

import numpy as np

from src.registration_diagnostics import RegistrationTrace
from src.sfm import Camera, IncrementalSfM, View


def _trace_fixture(tmp_path):
    cam = Camera(id=1, width=640, height=480, f=500.0, cx=320.0, cy=240.0)
    first = View(0, "first.jpg", 1, np.zeros((20, 2)), np.zeros((20, 128), np.float32),
                 np.zeros((20, 3), np.uint8), rvec=np.zeros(3), tvec=np.zeros(3))
    second = View(1, "second.jpg", 1, np.zeros((20, 2)), np.zeros((20, 128), np.float32),
                  np.zeros((20, 3), np.uint8))
    return {1: cam}, [first, second], IncrementalSfM(), tmp_path / "registration_attempts.jsonl"


def test_registration_trace_persists_candidate_and_summary_counts(tmp_path):
    path = tmp_path / "registration_attempts.jsonl"
    trace = RegistrationTrace(path)
    trace.begin_invocation(invocation_id=1, run_pass=1, unregistered_count=1,
                           candidates_with_correspondences=1, zero_correspondence_count=0,
                           minimum_correspondences=10)
    trace.record_candidate({
        "invocation_id": 1, "candidate_order": 0, "view_id": 1, "image": "second.jpg",
        "correspondence_count": 20, "minimum_correspondences": 10,
        "pnp_attempted": True, "solver_success": True, "inlier_count": 18,
        "inlier_ratio": 0.9, "registration_accepted": True,
        "reason": "accepted", "candidate_evaluated": True, "elapsed_seconds": 0.1,
    })
    trace.end_invocation(1, outcome="camera_registered", termination_reason="camera_registered",
                         registered_view_id=1)
    trace.finalize(views=[], termination_reason="camera_registered")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    summary = next(row for row in rows if row["record"] == "summary")
    assert summary["total_registration_invocations"] == 1
    assert summary["total_candidates_recorded"] == 1
    assert summary["pnp_attempts"] == 1
    assert summary["accepted_cameras"] == 1


def test_registration_trace_write_failure_is_nonfatal(tmp_path, monkeypatch, caplog):
    trace = RegistrationTrace(tmp_path / "registration_attempts.jsonl")

    def fail_open(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(Path, "open", fail_open)
    trace.begin_invocation(invocation_id=1, run_pass=1, unregistered_count=1,
                           candidates_with_correspondences=0, zero_correspondence_count=1,
                           minimum_correspondences=10)
    trace.record_candidate({"invocation_id": 1, "candidate_order": 0, "view_id": 1,
                            "image": "zero.jpg", "correspondence_count": 0,
                            "reason": "zero_correspondences", "candidate_evaluated": False})
    trace.finalize(views=[], termination_reason="no_candidates")
    assert "Could not write registration diagnostics" in caplog.text


def test_register_next_trace_does_not_change_camera_placement(monkeypatch, tmp_path):
    import importlib
    from types import SimpleNamespace

    sfm_module = importlib.import_module("src.sfm")
    camera = Camera(id=1, width=640, height=480, f=500.0, cx=320.0, cy=240.0)
    points = np.column_stack((np.linspace(-1, 1, 20), np.linspace(-0.5, 0.5, 20),
                              np.full(20, 5.0))).astype(np.float64)
    kps = np.column_stack((np.linspace(100, 500, 20), np.linspace(100, 380, 20))).astype(np.float64)
    rvec = np.array([0.01, -0.02, 0.005], np.float64)
    tvec = np.array([-0.45, 0.02, 0.01], np.float64)

    monkeypatch.setattr(sfm_module, "kps_of", lambda _items: np.arange(20))
    monkeypatch.setattr(sfm_module, "xyz_of", lambda _items: points)
    monkeypatch.setattr(sfm_module, "pose_from_points",
                        lambda *_args: (rvec.copy(), tvec.copy(), np.arange(20), (rvec.copy(), tvec.copy())))
    monkeypatch.setattr(sfm_module, "project", lambda _cam, _r, _t, obj: (kps.copy(), np.ones(len(obj))))
    monkeypatch.setattr(sfm_module, "pose_is_real", lambda *_args: True)
    monkeypatch.setattr(sfm_module, "cells", lambda *_args: 10)

    def run(with_trace):
        first = View(0, "first.jpg", 1, kps.copy(), np.zeros((20, 128), np.float32),
                     np.zeros((20, 3), np.uint8), rvec=np.zeros(3), tvec=np.zeros(3))
        second = View(1, "second.jpg", 1, kps.copy(), np.zeros((20, 128), np.float32),
                      np.zeros((20, 3), np.uint8))
        sfm = IncrementalSfM()
        sfm._correspondences = lambda *_args: {1: list(range(20))}
        sfm._borrow_lens = lambda *_args: None
        sfm.cross_check = lambda *_args: SimpleNamespace(contradicts=lambda *_args: False)
        if with_trace:
            sfm._registration_trace = RegistrationTrace(tmp_path / "registration_attempts.jsonl")
        result = sfm.register_next({1: camera}, [first, second], [])
        return result, second.rvec.copy(), second.tvec.copy()

    plain = run(False)
    traced = run(True)
    assert plain[0] == traced[0] == 1
    np.testing.assert_array_equal(plain[1], traced[1])
    np.testing.assert_array_equal(plain[2], traced[2])
    rows = [json.loads(line) for line in (tmp_path / "registration_attempts.jsonl").read_text().splitlines()]
    candidate = next(row for row in rows if row["record"] == "candidate")
    assert candidate["reason"] == "accepted"
    assert candidate["registration_accepted"] is True
