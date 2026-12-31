"""Decision-neutral diagnostics for incremental camera registration."""
from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class RegistrationTrace:
    """Append-only registration trace; all I/O failures are non-fatal."""

    def __init__(self, path, *, run_pass=1):
        self.path = Path(path)
        self.run_pass = int(run_pass)
        self._counts = {
            "invocations": 0,
            "candidates_recorded": 0,
            "candidates_evaluated": 0,
            "candidates_below_threshold": 0,
            "candidates_skipped_after_threshold": 0,
            "pnp_attempts": 0,
            "pnp_solver_failures": 0,
            "pnp_successes": 0,
            "missing_inliers": 0,
            "insufficient_inliers": 0,
            "accepted_cameras": 0,
        }
        self._available = True
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except Exception as exc:  # diagnostics must never interrupt SfM
            self._available = False
            logger.warning("Could not prepare registration diagnostics %s: %s", self.path, exc)

    def _write(self, row):
        if not self._available:
            return False
        try:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            return True
        except Exception as exc:  # diagnostics must never interrupt SfM
            logger.warning("Could not write registration diagnostics %s: %s", self.path, exc)
            return False

    def begin_invocation(self, *, invocation_id, run_pass, unregistered_count,
                         candidates_with_correspondences, zero_correspondence_count,
                         minimum_correspondences):
        row = {
            "record": "invocation",
            "run_pass": int(run_pass),
            "invocation_id": int(invocation_id),
            "unregistered_views": int(unregistered_count),
            "candidates_with_correspondences": int(candidates_with_correspondences),
            "zero_correspondence_candidates": int(zero_correspondence_count),
            "minimum_correspondences": int(minimum_correspondences),
        }
        if self._write(row):
            self._counts["invocations"] += 1

    def record_candidate(self, row):
        record = {"record": "candidate", "run_pass": self.run_pass, **row}
        if not self._write(record):
            return
        self._counts["candidates_recorded"] += 1
        if record.get("candidate_evaluated"):
            self._counts["candidates_evaluated"] += 1
        if record.get("reason") == "below_min_correspondences":
            self._counts["candidates_below_threshold"] += 1
            if record.get("skipped_due_to_threshold"):
                self._counts["candidates_skipped_after_threshold"] += 1
        if record.get("pnp_attempted"):
            self._counts["pnp_attempts"] += 1
            if record.get("solver_success"):
                self._counts["pnp_successes"] += 1
            else:
                self._counts["pnp_solver_failures"] += 1
        if record.get("reason") == "missing_inliers":
            self._counts["missing_inliers"] += 1
        if record.get("reason") == "insufficient_inliers":
            self._counts["insufficient_inliers"] += 1
        if record.get("registration_accepted"):
            self._counts["accepted_cameras"] += 1

    def end_invocation(self, invocation_id, *, outcome, termination_reason,
                       registered_view_id=None):
        row = {
            "record": "invocation_summary",
            "run_pass": self.run_pass,
            "invocation_id": int(invocation_id),
            "outcome": str(outcome),
            "termination_reason": str(termination_reason),
        }
        if registered_view_id is not None:
            row["registered_view_id"] = int(registered_view_id)
        self._write(row)

    def finalize(self, *, views, termination_reason):
        summary = {
            "record": "summary",
            "run_pass": self.run_pass,
            "total_registration_invocations": self._counts["invocations"],
            "total_candidates_recorded": self._counts["candidates_recorded"],
            "candidates_evaluated": self._counts["candidates_evaluated"],
            "candidates_below_correspondence_threshold": self._counts["candidates_below_threshold"],
            "candidates_skipped_after_threshold": self._counts["candidates_skipped_after_threshold"],
            "pnp_attempts": self._counts["pnp_attempts"],
            "pnp_solver_failures": self._counts["pnp_solver_failures"],
            "pnp_successes": self._counts["pnp_successes"],
            "missing_inliers": self._counts["missing_inliers"],
            "insufficient_inliers": self._counts["insufficient_inliers"],
            "accepted_cameras": self._counts["accepted_cameras"],
            "final_registered_view_ids": [int(v.id) for v in views if v.registered],
            "final_unregistered_views": [
                {"view_id": int(v.id), "image": Path(v.path).name}
                for v in views if not v.registered
            ],
            "final_unregistered_count": sum(not v.registered for v in views),
            "termination_reason": str(termination_reason),
            "counts_note": "Counts include only diagnostic records successfully appended to this JSONL file.",
        }
        self._write(summary)
