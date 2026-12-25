"""The computer is looked after while Brush trains: heat, memory, priority, pausing; and small photos come first."""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import brush_run, pc_guard as G  # noqa: E402
from test_brush_run import FAKE, make_export, own_home  # noqa: E402,F401

pytestmark = pytest.mark.skipif(os.name == "nt", reason="uses stand-in programs with a #! line")


def sleeper():
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])


def state(pid):
    return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]


def until(what, seconds=5.0):
    t0 = time.time()
    while time.time() - t0 < seconds:
        if what():
            return True
        time.sleep(0.02)
    return False


def test_a_hot_card_pauses_and_a_cool_one_carries_on():
    now = {"t": 70.0}
    p = sleeper()
    g = G.Guard(p, hot=85, read=lambda: G.Card(now["t"], 2, 8), every=0.02)
    try:
        assert until(lambda: g.card is not None) and not g.check()
        now["t"] = 90.0
        assert until(g.check) and "cool down (90 °C)" in g.why
        now["t"] = 80.0                                  # cooler, but not cool enough: no switching on and off
        assert until(lambda: g.card.temp == 80) and g.check()
        if sys.platform == "linux":
            assert until(lambda: state(p.pid) == "T")
        now["t"] = 74.0
        assert until(lambda: not g.check()) and g.why == "" and g.rested > 0 and g.pauses == 1 and g.top == 90
        if sys.platform == "linux":
            assert until(lambda: state(p.pid) != "T")
    finally:
        g.end()
        p.kill()


def test_pause_by_hand_works_without_a_readable_card():
    want = threading.Event()
    p = sleeper()
    g = G.Guard(p, read=lambda: None, asked=want.is_set)
    try:
        assert not g.check()
        want.set()
        assert g.check() and g.why == "Paused by you"
        g.end()                                          # a paused program is let go before it is asked to close
        p.terminate()
        assert p.wait(5) is not None
    finally:
        p.kill()


def test_reads_nvidia_smi(tmp_path, monkeypatch):
    smi = tmp_path / "nvidia-smi"
    smi.write_text("#!/bin/sh\necho '61, 1024, 8192, NVIDIA GeForce RTX 3060'\necho '[N/A], 1, 2, odd'\n")
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    c = G.read_card()
    assert (c.temp, c.used, c.total) == (61, 1, 8) and "3060" in c.name
    assert G.splat_ceiling(c) == 2_750_000 and G.splat_ceiling(None) is None
    assert G.splat_ceiling(G.Card(50, 3.9, 4)) == 300_000 and G.splat_ceiling(G.Card(50, 0, 48)) == 10_000_000
    assert any("61 °C" in x for x in G.about(c))
    # Brush gets the ceiling, unless you set one yourself
    rec = tmp_path / "rec.json"
    monkeypatch.setenv("FAKE_BRUSH_RECORD", str(rec))
    exp = make_export(tmp_path)
    for extra, want in ((None, "2750000"), (["--max-splats", "900"], "900")):
        brush_run.train(str(exp), str(tmp_path / "run"), exe=FAKE, steps=200, poll=0.01, extra=extra)
        a = json.loads(rec.read_text())["args"]
        assert a.count("--max-splats") == 1 and a[a.index("--max-splats") + 1] == want


def test_parts():
    assert brush_run.small_to_large(30_000, 1920) == [(6000, 480), (15000, 960), (30000, 1920)]
    assert brush_run.small_to_large(30_000, 1920, widest=1000) == [(6000, 250), (15000, 500), (30000, 1920)]
    assert brush_run.small_to_large(1000, 500) == [(500, 250), (1000, 500)]     # a tiny first part is left out
    assert brush_run.small_to_large(1000, 200) == [(1000, 200)]


def spy(monkeypatch):
    cmds, real = [], brush_run.subprocess.Popen

    def popen(cmd, *a, **k):
        cmds.append(list(cmd))
        return real(cmd, *a, **k)
    monkeypatch.setattr(brush_run.subprocess, "Popen", popen)
    return lambda: [c for c in cmds if "--export-path" in c]


def test_small_photos_first_is_one_run_to_the_page(tmp_path, monkeypatch):
    runs = spy(monkeypatch)
    exp = make_export(tmp_path)
    seen, live = [], []
    r = brush_run.train(str(exp), str(tmp_path / "run"), exe=FAKE, steps=3000, max_resolution=1920, poll=0.01,
                        grow=True, hold_out=True, progress=lambda f, m: seen.append((f, m)), live=live.append)
    val = lambda c, k: c[c.index(k) + 1]                                       # noqa: E731
    c = runs()
    assert [val(x, "--max-resolution") for x in c] == ["480", "960", "1920"]
    assert [val(x, "--total-train-iters") for x in c] == ["600", "1500", "3000"]
    assert "--start-iter" not in c[0] and [val(x, "--start-iter") for x in c[1:]] == ["600", "1500"]
    # one learning-rate schedule over the whole run: each part starts where the one before ended
    at = 2e-5
    for x, a, b in zip(c, (0, 600, 1500), (600, 1500, 3000)):
        lr, end = float(val(x, "--lr-mean")), float(val(x, "--lr-mean-end"))
        assert lr == pytest.approx(at, rel=1e-3)
        at = lr * (end / lr) ** ((b - a) / b)
        assert at == pytest.approx(2e-5 * (1e-6 / 2e-5) ** (b / 3000), rel=1e-3)
    # scored once, at the very end; the page sees one count and one bar that never goes back
    assert [int(val(x, "--eval-every")) for x in c] == [6000, 15000, 3000]
    assert r.steps == 3000 and r.psnr == 27.5 and Path(r.ply).exists()
    fr = [f for f, _ in seen if f > 0]
    assert all(b >= a - 1e-9 for a, b in zip(fr, fr[1:])) and fr[-1] == 1.0
    assert {d["steps"] for d in live} == {3000}
    its = [d["iter"] for d in live]
    assert its == sorted(its) and sum("finished" in m for _, m in seen) == 1
    assert not (tmp_path / "run" / "brush_splat_so_far.ply").exists()


def test_when_small_first_is_left_out(tmp_path, monkeypatch):
    exp = make_export(tmp_path)
    runs = spy(monkeypatch)
    brush_run.train(str(exp), str(tmp_path / "a"), exe=FAKE, steps=3000, poll=0.01, grow=True,
                    extra=["--lr-mean", "5e-5"])
    assert len(runs()) == 1
    monkeypatch.setenv("FAKE_BRUSH_NO_RESUME", "1")
    brush_run.train(str(exp), str(tmp_path / "b"), exe=FAKE, steps=3000, poll=0.01, grow=True)
    assert len(runs()) == 2


def test_stopping_early_in_a_later_part_keeps_the_part_before(tmp_path, monkeypatch):
    exp = make_export(tmp_path)
    stop, runs, seen = threading.Event(), spy(monkeypatch), []

    def progress(f, m):
        seen.append(m)
        if len(runs()) == 2:
            stop.set()
    with pytest.raises(brush_run.BrushStopped) as e:
        brush_run.train(str(exp), str(tmp_path / "run"), exe=FAKE, steps=20_000, poll=0.01, grow=True,
                        should_stop=stop.is_set, progress=progress)
    assert e.value.step >= 4000 and brush_run._whole(Path(e.value.ply))


def test_paused_brush_stands_still_and_can_be_stopped(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_BRUSH_SLOW", "0.05")
    exp = make_export(tmp_path)
    pause, stop, seen = threading.Event(), threading.Event(), []

    def progress(f, m):
        seen.append(m)
        if "step" in m:
            pause.set()
        if sum(x.startswith("Paused by you") for x in seen) > 20:
            stop.set()
    t0 = time.time()
    with pytest.raises(brush_run.BrushStopped):
        brush_run.train(str(exp), str(tmp_path / "run"), exe=FAKE, steps=100_000, poll=0.02, progress=progress,
                        should_stop=stop.is_set, paused=pause.is_set)
    held = [m.split("step ")[1].split(" of")[0] for m in seen if m.startswith("Paused by you")][3:]
    assert len(set(held)) == 1 and time.time() - t0 < 20
