"""After a line-up, a click doesn't redo the per-photo report and the 3D view.

Every click reruns the whole page. With a 714-photo model the per-photo report
(image_quality: every point in every photo) ran four times and the 3D view with
60,000 points was built twice on each one: about 9 s a click. Both are now made
once per version of the model (a new line-up or a scene edit) and reused."""
import copy
import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import scene_tools  # noqa: E402
from src.sfm import IncrementalSfM  # noqa: E402
from tests.synthetic_scene import make_scene  # noqa: E402


@pytest.fixture(scope="module")
def rec(tmp_path_factory):
    d = tmp_path_factory.mktemp("photos")
    paths = make_scene(str(d), n=10, w=640, h=480, f=560.0)[0]
    return IncrementalSfM(max_features=2000).run(paths)


def test_report_and_3d_view_are_made_once_per_model(rec, tmp_path, monkeypatch):
    calls = []
    real = scene_tools.image_quality
    monkeypatch.setattr(scene_tools, "image_quality", lambda r: calls.append(1) or real(r))
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at.session_state["rec"] = rec
    at.session_state["rec_aligned"] = copy.deepcopy(rec)
    at.session_state["out_dir"] = str(tmp_path / "colmap")
    at.session_state["workdir"] = str(tmp_path)
    at.session_state["scene_log"] = []
    at.session_state["inputs"] = [v.path for v in rec.views]
    at.session_state["thumbs"] = {}
    at.run()
    assert not at.exception
    first = len(calls)
    assert first == 1                                          # once for the whole page, not 4 times
    figs = dict(at.session_state["_figure_cache"])
    at.run(); at.run()
    assert len(calls) == first                                 # clicks reuse them
    assert dict(at.session_state["_figure_cache"]).keys() == figs.keys()
    at.session_state["scene_log"] = ["Levelled (y-up)"]        # an edit: a new version of the model
    at.run()
    assert len(calls) == first + 1
    assert not at.exception
