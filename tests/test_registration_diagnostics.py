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
