"""Offline replay of the real live-capture path is part of the regression bench."""
from pathlib import Path

import pytest

from src import bench


def test_live_capture_bench_replays_photos_and_reports_coverage(tmp_path, monkeypatch):
    images = tmp_path / "photos"
    images.mkdir()
    for name in ("a.jpg", "b.jpg", "c.jpg", "d.jpg"):
        (images / name).write_bytes(name.encode())
    calls = []
    stopped = []

    class FakeRec:
        def stats(self):
            return {"mean_reprojection_error_px": 0.72, "mean_track_length": 3.4}

    class FakeCapture:
        def __init__(self, folder, **kwargs):
            self.folder = folder
            self.kwargs = kwargs
            self.rec = FakeRec()

        def add(self, data, mode="outside", name=None):
            calls.append((data, mode, name))
            return {"issues": []}

        def solve(self):
            return None

        def stop(self):
            stopped.append(True)

        def status(self):
            return {
                "photos": 4, "placed": 4, "score": 92, "solve_seconds": 1.5,
                "shots": [{"ok": True}, {"ok": True}, {"ok": False}, {"ok": True}],
                "parts": {"coverage": {"value": 0.95}, "outside": {"value": 1.0},
                         "inside": {"value": 0.75}, "underside": {"value": 0.5}},
                "dome": [{"sectors": [1] * 12}], "next": "Coverage complete.",
                "error": None,
            }

    monkeypatch.setattr("src.live.LiveCapture", FakeCapture)
    monkeypatch.setattr("src.reconstruction_advisor.diagnose", lambda rec: {
        "diagnosis": "well_supported", "evidence_gap": "no_obvious_gap", "confidence": 90.0,
        "angular_coverage": 0.9, "pose_outliers": 0, "components": 1,
        "next_photo_direction": None, "recommendations": [],
        "image_quality": {"inspected": 4, "poor": 0, "poor_fraction": 0.0, "poor_images": []},
    })
    work = tmp_path / "run"
    work.mkdir()
    result = bench.run_live_capture(
        {"images": "photos", "modes": {"c.jpg": "under"},
         "capture": {"span": 360, "has_under": True}},
        tmp_path, work, None, lambda *_: None,
    )
    assert len(calls) == 4
    assert calls[2][1:] == ("under", "c.jpg")
    assert result["registration_rate"] == 1.0
    assert result["accepted"] == 3
    assert result["capture_quality_rate"] == 0.75
    assert result["solve_ok"] is True
    assert result["capture_score"] == 92
    assert result["coverage"] == 0.95
    assert result["part_coverage"] == {"outside": 1.0, "inside": 0.75, "underside": 0.5}
    assert result["underside_coverage"] == 0.5
    assert result["reprojection_px"] == 0.72
    assert result["reconstruction"]["photos"] == 4
    assert result["reconstruction"]["mean_track_length"] == 3.4
    assert result["reconstruction"]["poor_images"] == 0
    assert result["advisor"]["diagnosis"] == "well_supported"
    assert stopped == [True]


def test_live_capture_bench_refuses_less_than_three_usable_photos(tmp_path, monkeypatch):
    images = tmp_path / "photos"
    images.mkdir()
    for name in ("a.jpg", "b.jpg"):
        (images / name).write_bytes(b"image")
    work = tmp_path / "run"
    work.mkdir()

    class FakeCapture:
        def __init__(self, *args, **kwargs):
            self.rec = None

        def add(self, data, mode="outside", name=None):
            return {"issues": []}

    monkeypatch.setattr("src.live.LiveCapture", FakeCapture)
    with pytest.raises(ValueError, match="at least 3"):
        bench.run_live_capture({"images": "photos"}, tmp_path, work, None, lambda *_: None)


def test_live_capture_bench_marks_failed_solve_instead_of_reporting_success(tmp_path, monkeypatch):
    images = tmp_path / "photos"
    images.mkdir()
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        (images / name).write_bytes(b"image")
    work = tmp_path / "run"
    work.mkdir()

    class FailedCapture:
        def __init__(self, *args, **kwargs):
            self.rec = None

        def add(self, data, mode="outside", name=None):
            return {"issues": []}

        def solve(self):
            return None

        def status(self):
            return {"photos": 3, "placed": 0, "score": 0, "parts": {},
                    "shots": [{"ok": True}] * 3, "error": "not enough overlapping views"}

    monkeypatch.setattr("src.live.LiveCapture", FailedCapture)
    result = bench.run_live_capture(
        {"images": "photos"}, tmp_path, work, None, lambda *_: None
    )
    assert result["solve_ok"] is False
    assert result["solve_error"] == "not enough overlapping views"
    assert result["registration_rate"] == 0
