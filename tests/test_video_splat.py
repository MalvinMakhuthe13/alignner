"""Video → splat in one go: frames, line-up, Brush-ready folder, Brush (the stand-in), clean."""
import json
import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import brush_job, brush_run, video_splat as VS  # noqa: E402
from tests.synthetic_scene import make_video  # noqa: E402

FAKE = str(Path(__file__).with_name("fake_brush.py"))
ALIGN = dict(detector="sift", max_features=4000, ratio=0.8, min_inliers=25)


@pytest.fixture(autouse=True)
def own_home(tmp_path, monkeypatch):
    monkeypatch.setattr(brush_run, "SETTINGS", tmp_path / "home" / "settings.json")
    monkeypatch.setattr(brush_run, "BRUSH_DIR", tmp_path / "home" / "brush")
    for k in ("FAKE_BRUSH_STYLE", "FAKE_BRUSH_FAIL", "FAKE_BRUSH_SLOW", "FAKE_BRUSH_NO_RESUME"):
        monkeypatch.delenv(k, raising=False)
    yield
    for j in list(VS._JOBS.values()):
        j.stop()
        j.thread.join(30)
    VS._JOBS.clear()


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    vp, _, _ = make_video(str(tmp_path_factory.mktemp("v") / "orbit.mp4"), "orbit")
    return vp


def wait(job, limit=600):
    t0 = time.time()
    while job.running and time.time() - t0 < limit:
        time.sleep(0.2)
    assert not job.running


def test_folder_only_when_brush_is_off(video, tmp_path):
    job = VS.start("t1", video, str(tmp_path / "w"), {"frames": {"how": "smart", "target": 24, "mode": "orbit"},
                                                     "align": ALIGN, "export": {"brush_points": 0}, "brush": None})
    wait(job)
    assert job.error is None, job.error
    assert job.state == {"frames": "done", "align": "done", "export": "done", "brush": "skipped", "clean": "skipped"}
    r = job.result
    out = Path(r["out_dir"])
    assert (out / "sparse" / "0").is_dir() and len(list((out / "images").iterdir())) == r["stats"]["registered"]
    assert r["stats"]["registered"] >= 20
    rep = json.loads((out / "alignner_report.json").read_text())
    assert rep["made_from_video"] == "orbit.mp4" and rep["frames"]["kept"] == len(r["paths"])
    assert job.fraction == 1.0


@pytest.mark.skipif(os.name == "nt", reason="the stand-in Brush is a script with a #! line")
def test_all_the_way_to_a_cleaned_splat(video, tmp_path):
    rec = {"how": "recipe", "recipe": {"pick": "total", "total": 24, "best_of": True}, "parts": [(0.0, 5.0)]}
    job = VS.start("t2", video, str(tmp_path / "w"),
                   {"frames": rec, "align": ALIGN, "export": {"brush_points": 0},
                    "brush": {"exe": FAKE, "steps": 1000, "max_resolution": 960, "clean": True}})
    wait(job)
    assert job.error is None, job.error
    assert all(job.state[k] == "done" for k in ("frames", "align", "export", "brush", "clean")), job.state
    b = job.result["brush"]
    assert Path(b["ply"]).exists() and b["steps"] == 1000 and not b["stopped"]
    assert job.result["frames_info"]["how"] == "recipe" and job.result["frames_info"]["kept"] >= 20


@pytest.mark.skipif(os.name == "nt", reason="the stand-in Brush is a script with a #! line")
def test_stop_keeps_what_was_made_and_only_one_brush_runs(video, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_BRUSH_SLOW", "0.05")
    job = VS.start("t3", video, str(tmp_path / "w"),
                   {"frames": {"how": "smart", "target": 24, "mode": "orbit"}, "align": ALIGN,
                    "export": {"brush_points": 0},
                    "brush": {"exe": FAKE, "steps": 100_000, "max_resolution": 960, "clean": False}})
    t0 = time.time()
    while job.stage != "brush" and job.running and time.time() - t0 < 600:
        time.sleep(0.2)
    time.sleep(1.0)
    assert VS.in_brush()
    with pytest.raises(brush_run.BrushError):           # ⑤'s Build button waits its turn
        brush_job.start("other", str(tmp_path / "w" / "colmap"), str(tmp_path / "run2"), {"exe": FAKE, "steps": 10})
    with pytest.raises(RuntimeError):
        VS.start("t4", video, str(tmp_path / "w2"), {"frames": {}, "align": ALIGN, "brush": None})
    job.stop()
    wait(job, 60)
    assert job.state["brush"] == "done" and job.result["brush"]["stopped"]
    assert Path(job.result["out_dir"]).is_dir()


def test_too_few_frames_is_explained(video, tmp_path):
    job = VS.start("t5", video, str(tmp_path / "w"),
                   {"frames": {"how": "recipe", "recipe": {"pick": "total", "total": 2}, "parts": [(0.0, 5.0)]},
                    "align": ALIGN, "brush": None})
    wait(job)
    assert "at least 3" in job.error and job.state["frames"] == "failed"


def test_interrupted_frame_analysis_is_reported_as_a_clean_stop(video, tmp_path, monkeypatch):
    def interrupted(*args, **kwargs):
        raise InterruptedError("Video processing stopped.")

    monkeypatch.setattr(VS, "extract_video_frames", interrupted)
    job = VS.start("cancel-frames", video, str(tmp_path / "w"),
                   {"frames": {"how": "smart", "target": 24}, "align": ALIGN,
                    "export": {"brush_points": 0}, "brush": None})
    wait(job)
    assert job.error == "Stopped."
    assert job.state["frames"] == "stopped"
    assert job.state["align"] == "waiting"
