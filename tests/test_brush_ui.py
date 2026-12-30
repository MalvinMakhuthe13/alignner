"""The Build button in ⑤: prepares the export, runs Brush and shows the splat it made.

Drives the real app with Streamlit's AppTest and the stand-in Brush (tests/fake_brush.py).
"""
import copy
import os
import sys
from pathlib import Path

import pytest

st_ = pytest.importorskip("streamlit")
pytest.importorskip("cv2")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import brush_run, hw_detect, hw_tier  # noqa: E402
from src.sfm import IncrementalSfM  # noqa: E402
from tests.synthetic_scene import make_scene  # noqa: E402

FAKE = str(Path(__file__).with_name("fake_brush.py"))
pytestmark = pytest.mark.skipif(os.name == "nt", reason="the stand-in Brush is a script with a #! line")


@pytest.fixture(scope="module")
def rec(tmp_path_factory):
    d = tmp_path_factory.mktemp("photos")
    make_scene(str(d), n=12)
    return IncrementalSfM().run(sorted(str(p) for p in d.iterdir() if p.suffix == ".jpg"))


MID_PC = hw_tier.Hardware([hw_tier.adapter("NVIDIA GeForce RTX 3060 Ti", "NVIDIA", 8)], 16, 10, 8, machine="T")
IGPU_PC = hw_tier.Hardware([hw_tier.adapter("Intel(R) HD Graphics 630", "Intel", 0.125)], 15.9, 10, 4, machine="T")


def app(tmp_path, rec, monkeypatch, pc=MID_PC):
    monkeypatch.setattr(hw_tier, "_FOUND", pc)                        # the same made-up computer everywhere
    monkeypatch.setattr(hw_tier, "free_ram_gb", lambda: 10.0)
    monkeypatch.setattr(hw_detect, "memory", lambda: (16.0, 10.0))    # keep adaptive Brush settings off host RAM
    monkeypatch.delenv("ALIGNNER_TIER", raising=False)
    monkeypatch.setenv("ALIGNNER_BRUSH", FAKE)
    monkeypatch.setattr(brush_run, "SETTINGS", tmp_path / "home" / "settings.json")
    monkeypatch.setattr(brush_run, "BRUSH_DIR", tmp_path / "home" / "brush")
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=600)
    at.session_state["rec"] = rec
    at.session_state["rec_aligned"] = copy.deepcopy(rec)
    at.session_state["out_dir"] = str(tmp_path / "work" / "colmap")
    at.session_state["workdir"] = str(tmp_path / "work")
    at.session_state["scene_log"] = []
    (tmp_path / "work").mkdir()
    return at.run()


def button(at, label):
    hits = [b for b in at.button if b.label == label]
    assert hits, f"no button {label!r} in {[b.label for b in at.button]}"
    return hits[0]


def wait_for_splat(at, seconds=300):
    """Brush trains away from the page; the page picks the splat up when it looks again."""
    import time
    t0 = time.time()
    while "brush_out" not in at.session_state and time.time() - t0 < seconds:
        time.sleep(0.5)
        at = at.run()
        assert not at.exception, at.exception
    return at


def test_build_runs_brush_and_shows_the_splat(tmp_path, rec, monkeypatch):
    at = app(tmp_path, rec, monkeypatch)
    assert not at.exception
    assert not button(at, "🖌️ Build the splat").disabled                      # Brush was found on its own
    at = button(at, "🖌️ Build the splat").click().run()
    assert not at.exception, at.exception
    at = wait_for_splat(at)
    assert not at.error, [e.value for e in at.error]
    assert "export_zip" in at.session_state                                    # export made on the way
    out = at.session_state["brush_out"]
    assert Path(out["ply"]).exists() and out["steps"] == 30_000 and out["clean"]
    assert len(out["pictures"]) == 3 and all(Path(p).exists() for p, _ in out["pictures"])
    assert any("Brush made" in s.value for s in at.success)
    assert "⬇️ Brush splat (.ply)" in [d.label for d in at.get("download_button")]
    # the studio's live view got the finished splat and the numbers
    import json
    live = ROOT / "static" / "live" / at.session_state["live_id"]
    status = json.loads((live / "status.json").read_text())
    assert status["state"] == "done" and status["iter"] == 30_000 and (live / status["file"]).exists()
    assert status["shown"] == status["total"] > 0
    # nothing changed: building again doesn't redo the export
    sig = at.session_state["export_sig"]
    marker = Path(at.session_state["out_dir"]) / "still_here.txt"
    marker.write_text("x")
    at = button(at, "🖌️ Build the splat").click().run()
    at = wait_for_splat(at)
    assert not at.exception and at.session_state["export_sig"] == sig
    assert marker.exists()
    import shutil
    shutil.rmtree(live, ignore_errors=True)


def test_prepare_alone_does_not_start_brush(tmp_path, rec, monkeypatch):
    at = app(tmp_path, rec, monkeypatch)
    at = button(at, "Prepare export").click().run()
    assert not at.exception and "export_zip" in at.session_state
    assert "brush_out" not in at.session_state


def test_without_brush_the_button_waits(tmp_path, rec, monkeypatch):
    monkeypatch.setattr(brush_run, "find_brush", lambda: None)
    at = app(tmp_path, rec, monkeypatch)
    assert not at.exception
    assert button(at, "🖌️ Build the splat").disabled
    assert [b for b in at.button if b.label == "⬇️ Get Brush"]


def test_pressing_things_doesnt_stop_brush_and_stop_does(tmp_path, rec, monkeypatch):
    import time
    from src import brush_job
    monkeypatch.setenv("FAKE_BRUSH_SLOW", "0.1")                     # about 15 seconds for 30,000 steps
    at = app(tmp_path, rec, monkeypatch)
    at = button(at, "🖌️ Build the splat").click().run()
    job = brush_job.running()
    assert job is not None
    at = button(at, "Prepare export").click().run()                  # something else on the page
    assert not at.exception
    run = tmp_path / "work" / "brush_run" / "exports"
    t0 = time.time()                                                 # Stop keeps Brush's last save: wait for one
    while not any(brush_run._whole(p) for p in run.glob("export_*.ply")) and job.running and time.time() - t0 < 20:
        time.sleep(0.05)
    assert job.running and button(at, "🖌️ Build the splat").disabled  # still training, one at a time
    at = button(at.run(), "⏸ Pause").click().run()                    # it stands still …
    assert not at.exception and job.paused
    t0 = time.time()
    while not job.message.startswith("Paused by you") and time.time() - t0 < 10:
        time.sleep(0.05)
    assert job.running and job.message.startswith("Paused by you")
    at = button(at.run(), "▶️ Go on").click().run()                   # … and goes on
    assert not job.paused and job.running
    at = at.run()
    at = button(at, "⏹ Stop Brush").click().run()
    job.thread.join(30)
    assert not job.running
    at = at.run()
    assert not at.exception, at.exception
    # Brush's last save is kept as the result, so it can be looked at and carried on from
    out = at.session_state["brush_out"]
    assert 0 < out["stopped_at"] < 30_000 and out["planned"] == 30_000 and Path(out["ply"]).exists()
    assert any("Stopped at step" in w.value for w in at.warning)
    assert not button(at, f"▶️ Continue to {out['steps'] + 5_000:,} steps").disabled


def steps_widgets(at):
    slide = [s for s in at.slider if s.key == "brush_steps_slide"][0]
    box = [n for n in at.number_input if n.key == "brush_steps_in"][0]
    return slide, box


def test_steps_can_be_dragged_typed_or_picked_and_always_show(tmp_path, rec, monkeypatch):
    at = app(tmp_path, rec, monkeypatch)
    assert not at.exception, at.exception
    slide, box = steps_widgets(at)                                    # on the page from the start
    assert slide.value == 30_000 and box.value == 30_000
    at = slide.set_value(12_500).run()                                # drag
    slide, box = steps_widgets(at)
    assert box.value == 12_500 and at.session_state["brush_steps"] == 12_500
    at = box.set_value(2_345).run()                                   # type any number
    slide, box = steps_widgets(at)
    assert at.session_state["brush_steps"] == 2_345 and slide.value == 2_500
    at = box.set_value(250_000).run()                                 # past the slider's end
    slide, box = steps_widgets(at)
    assert at.session_state["brush_steps"] == 250_000 and slide.value == 100_000
    at = button(at, "Quick look · 5,000").click().run()               # quick pick
    slide, box = steps_widgets(at)
    assert slide.value == box.value == at.session_state["brush_steps"] == 5_000
    at = slide.set_value(7_000).run()
    at = button(at, "🖌️ Build the splat").click().run()
    at = wait_for_splat(at)
    assert at.session_state["brush_out"]["steps"] == 7_000             # what Brush was asked for


def test_carry_on_training_from_where_it_stopped(tmp_path, rec, monkeypatch):
    import json
    record = tmp_path / "record.json"
    monkeypatch.setenv("FAKE_BRUSH_RECORD", str(record))
    at = app(tmp_path, rec, monkeypatch)
    at = button(at, "Quick look · 5,000").click().run()
    at = button(at, "🖌️ Build the splat").click().run()
    at = wait_for_splat(at)
    first = at.session_state["brush_out"]
    assert first["steps"] == 5_000
    more = [n for n in at.number_input if n.key == "brush_more"][0]
    at = more.set_value(3_000).run()
    at = button(at, "▶️ Continue to 8,000 steps").click().run()
    assert not at.exception, at.exception
    at = wait_for_splat(at)
    assert not at.exception, at.exception
    out = at.session_state["brush_out"]
    assert out["steps"] == 8_000 and out["before"]["steps"] == 5_000
    assert Path(out["before"]["raw"]).exists() and Path(out["raw"]).exists()
    a = json.loads(record.read_text())["args"]
    assert a[a.index("--start-iter") + 1] == "5000" and a[a.index("--total-train-iters") + 1] == "8000"
    assert [f for f in json.loads(record.read_text())["files"] if f.endswith(".ply")] == ["init.ply"]
    assert any("Carried on from step 5,000 to 8,000" in c.value for c in at.caption)
    labels = [d.label for d in at.get("download_button")]
    assert "⬇️ The earlier splat, step 5,000 (.ply)" in labels
    # before and after pictures, side by side, both still there
    assert all(Path(p).exists() for p, _ in out["before"]["pictures"]) and len(out["pictures"]) == 3
    # and again: it chains
    at = button(at, "▶️ Continue to 13,000 steps").click().run()
    at = wait_for_splat(at)
    assert at.session_state["brush_out"]["steps"] == 13_000
    assert at.session_state["brush_out"]["before"]["steps"] == 8_000
    import shutil
    shutil.rmtree(ROOT / "static" / "live" / at.session_state["live_id"], ignore_errors=True)


def test_settings_fit_built_in_graphics_and_can_be_overridden(tmp_path, rec, monkeypatch):
    import json
    import shutil
    record = tmp_path / "record.json"
    monkeypatch.setenv("FAKE_BRUSH_RECORD", str(record))
    monkeypatch.setenv("FAKE_BRUSH_MORE", "1")
    at = app(tmp_path, rec, monkeypatch, IGPU_PC)
    assert not at.exception, at.exception
    assert any("Auto: Integrated graphics" in c.value and "HD Graphics 630" in c.value for c in at.caption)
    assert steps_widgets(at)[1].value == 8_000
    size = lambda a: [s for s in a.select_slider if s.key == "brush_res"][0]   # noqa: E731
    pick = lambda a, k: [s for s in a.selectbox if s.key == k][0]              # noqa: E731
    assert size(at).value == 1024
    at = pick(at, "fit_tier_in").set_value("mid").run()
    assert steps_widgets(at)[1].value == 30_000 and size(at).value == 1920
    at = pick(at, "fit_tier_in").set_value("cpu").run()
    assert button(at, "🖌️ Build the splat").disabled
    at = pick(at, "fit_tier_in").set_value("auto").run()
    at = size(at).set_value(1280).run()
    assert size(at.run()).value == 1280                                # a change by hand stays
    at = pick(at, "fit_preset_in").set_value("fast").run()
    assert steps_widgets(at)[1].value == 3_000 and size(at).value == 800
    at = [t for t in at.toggle if t.key == "brush_all"][0].set_value(True).run()
    assert not at.exception, at.exception
    at = button(at, "🖌️ Build the splat").click().run()
    at = wait_for_splat(at)
    assert at.session_state["brush_out"]["steps"] == 3_000
    a = json.loads(record.read_text())["args"]
    got = [a[a.index(f) + 1] for f in ("--max-resolution", "--sh-degree", "--max-splats", "--growth-stop-iter")]
    assert got == ["800", "0", "250000", "2250"]
    shutil.rmtree(ROOT / "static" / "live" / at.session_state["live_id"], ignore_errors=True)
