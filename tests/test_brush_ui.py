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
from src import brush_run  # noqa: E402
from src.sfm import IncrementalSfM  # noqa: E402
from tests.synthetic_scene import make_scene  # noqa: E402

FAKE = str(Path(__file__).with_name("fake_brush.py"))
pytestmark = pytest.mark.skipif(os.name == "nt", reason="the stand-in Brush is a script with a #! line")


@pytest.fixture(scope="module")
def rec(tmp_path_factory):
    d = tmp_path_factory.mktemp("photos")
    make_scene(str(d), n=12)
    return IncrementalSfM().run(sorted(str(p) for p in d.iterdir() if p.suffix == ".jpg"))


def app(tmp_path, rec, monkeypatch):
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


def test_build_runs_brush_and_shows_the_splat(tmp_path, rec, monkeypatch):
    at = app(tmp_path, rec, monkeypatch)
    assert not at.exception
    assert not button(at, "🖌️ Build the splat").disabled                      # Brush was found on its own
    at = button(at, "🖌️ Build the splat").click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert "export_zip" in at.session_state                                    # export made on the way
    out = at.session_state["brush_out"]
    assert Path(out["ply"]).exists() and out["steps"] == 30_000 and out["clean"]
    assert len(out["pictures"]) == 3 and all(Path(p).exists() for p, _ in out["pictures"])
    assert any("Brush made" in s.value for s in at.success)
    assert "⬇️ Brush splat (.ply)" in [d.label for d in at.get("download_button")]
    # nothing changed: building again doesn't redo the export
    sig = at.session_state["export_sig"]
    marker = Path(at.session_state["out_dir"]) / "still_here.txt"
    marker.write_text("x")
    at = button(at, "🖌️ Build the splat").click().run()
    assert not at.exception and at.session_state["export_sig"] == sig
    assert marker.exists()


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
