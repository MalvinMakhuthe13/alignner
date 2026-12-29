"""Brush runs with settings fitted to the computer: arguments, retrying lighter, hanging and low memory."""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import brush_run, hw_tier as H, pc_guard as G  # noqa: E402
from test_brush_run import FAKE, make_export, own_home  # noqa: E402,F401
from test_pc_guard import spy  # noqa: E402

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the stand-in Brush is a script with a #! line")


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    monkeypatch.setenv("FAKE_BRUSH_STYLE", "old")
    monkeypatch.setenv("FAKE_BRUSH_MORE", "1")
    monkeypatch.delenv("ALIGNNER_TIERS", raising=False)
    monkeypatch.setattr(G, "read_card", lambda timeout=5.0: None)
    monkeypatch.setattr(H, "free_ram_gb", lambda: 10.0)


def hw(gb=0.0):
    a = H.adapter("NVIDIA Test", "NVIDIA", gb) if gb else H.adapter("Intel(R) HD Graphics 630", "Intel", 0.125)
    return H.Hardware([a], 15.9, 10.0, 4, 100.0, "", "TEST-PC")


def val(cmd, flag):
    assert cmd.count(flag) == 1, (flag, cmd)
    return int(cmd[cmd.index(flag) + 1])


def go(tmp_path, plan, **kw):
    exp = tmp_path / "colmap"
    if not exp.exists():
        make_export(tmp_path)
    kw = {"steps": plan["steps"], "max_resolution": plan["max_resolution"], **kw}
    return brush_run.train(str(exp), str(tmp_path / "run"), exe=FAKE, poll=0.01, plan=plan, **kw)


def test_fitted_args_reach_every_part(tmp_path, monkeypatch):
    runs = spy(monkeypatch)
    r = go(tmp_path, H.plan(hw()), grow=True, live=lambda d: None)
    c = runs()
    assert [val(x, "--total-steps") for x in c] == [1200, 2800, 8000]
    assert [val(x, "--max-resolution") for x in c] == [256, 512, 1024]
    for x in c:
        assert (val(x, "--sh-degree"), val(x, "--max-splats"), val(x, "--growth-stop-iter")) == (1, 350000, 6000)
        assert val(x, "--export-every") >= 200
    assert r.steps == r.planned == 8000 and not r.note
    assert H.remembered(hw().key)["tier"] == "igpu"


def test_a_ceiling_without_nvidia_even_unplanned(tmp_path, monkeypatch):
    runs = spy(monkeypatch)
    brush_run.train(str(make_export(tmp_path)), str(tmp_path / "run"), exe=FAKE, steps=400, poll=0.01)
    assert val(runs()[0], "--max-splats") > 0


def test_too_many_starting_points_are_thinned(tmp_path, monkeypatch):
    runs = spy(monkeypatch)
    go(tmp_path, dict(H.plan(hw()), max_splats=20), steps=400)
    assert val(runs()[0], "--subsample-points") == 3 and val(runs()[0], "--max-splats") == 20


def test_out_of_memory_tries_one_tier_lower_and_remembers(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_BRUSH_OOM_ABOVE", "1500")
    runs = spy(monkeypatch)
    r = go(tmp_path, H.plan(hw(8)))
    assert [val(x, "--max-resolution") for x in runs()] == [1920, 1280]
    assert r.steps == r.planned == 15000 and "lighter" in r.note
    assert H.plan(hw(8))["tier"] == "entry"


def test_when_nothing_works_the_last_save_is_kept(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_BRUSH_OOM_ABOVE", "100")
    runs = spy(monkeypatch)
    with pytest.raises(brush_run.BrushStopped) as e:
        go(tmp_path, H.plan(hw()), live=lambda d: None)
    assert len(runs()) == 2 and e.value.step > 0 and brush_run._whole(Path(e.value.ply))
    assert "⑥" in e.value.note


def test_other_errors_are_not_retried(tmp_path, monkeypatch):
    monkeypatch.setitem(H.config()["safety"], "failure_markers", ["nothing like this"])
    monkeypatch.setenv("FAKE_BRUSH_FAIL", "1")
    runs = spy(monkeypatch)
    with pytest.raises(brush_run.BrushError, match="out of graphics memory"):
        go(tmp_path, H.plan(hw()), steps=1000)
    assert len(runs()) == 1


def test_a_hung_brush_is_ended(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_BRUSH_HANG", "1")
    with pytest.raises(brush_run.BrushError, match="no progress"):
        go(tmp_path, dict(H.plan(hw(), preset="fast"), stall_seconds=0.5))


def test_low_memory_before_and_during(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "free_ram_gb", lambda: 2.5)
    r = go(tmp_path, H.plan(hw()))
    assert r.steps == 3000 and "2.5 GB" in r.note
    assert not H.remembered(hw().key)["lowered"]
    monkeypatch.setattr(H, "free_ram_gb", lambda: 0.5)
    monkeypatch.setenv("FAKE_BRUSH_SLOW", "0.05")
    monkeypatch.setattr(H, "LOOK_EVERY", 0.0)
    with pytest.raises(brush_run.BrushError, match="free memory"):
        go(tmp_path, dict(H.plan(hw(), preset="fast"), critical_seconds=0.0))


def test_priority_and_words():
    p = H.plan(hw())
    assert any("normal priority" in x for x in G.about(None, 85, p))
    assert any("350,000" in x for x in G.about(G.Card(50, 1, 8), 85, p))
    assert any("2,750,000" in x for x in G.about(G.Card(50, 1, 8), 85, H.plan(hw(8))))
