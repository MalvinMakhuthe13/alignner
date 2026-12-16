"""The Brush studio's live view: Brush's saves turned into the small file the browser draws, and the
numbers it shows, written while Brush trains (with the stand-in Brush)."""
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import brush_run, splat_live  # noqa: E402
from tests.test_brush_run import FAKE, make_export  # noqa: E402


def write_ply(path, n=50, seed=0):
    rng = np.random.default_rng(seed)
    props = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
             "rot_0", "rot_1", "rot_2", "rot_3"]
    head = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {n}\n" + \
        "".join(f"property float {p}\n" for p in props) + "end_header\n"
    rows = np.zeros((n, 14), np.float32)
    rows[:, :3] = rng.normal(size=(n, 3)) + [1, 2, 3]
    rows[:, 3:6] = 0.0                       # grey
    rows[:, 6] = np.linspace(-6, 6, n)       # from nearly clear to solid
    rows[:, 7:10] = np.log(0.05)
    rows[:, 10] = 1.0
    with open(path, "wb") as f:
        f.write(head.encode()); f.write(rows.tobytes())


def test_splat_file_layout(tmp_path):
    write_ply(tmp_path / "a.ply", n=50)
    sp = splat_live.to_splat(str(tmp_path / "a.ply"))
    b = sp["bytes"]
    assert len(b) == 32 * sp["shown"] and sp["total"] == 50 and sp["shown"] < 50     # nearly clear ones dropped
    x, y, z, s0, s1, s2 = struct.unpack_from("<6f", b, 0)
    r, g, bl, a, qw, qx, qy, qz = struct.unpack_from("8B", b, 24)
    assert abs(s0 - 0.05) < 1e-6 and r == g == bl == 127 and a >= 5 and (qw, qx, qy, qz) == (255, 128, 128, 128)
    assert np.allclose(sp["centre"], [1, 2, 3], atol=0.8)


def test_only_the_splats_that_show_most_are_kept(tmp_path):
    write_ply(tmp_path / "a.ply", n=400)
    sp = splat_live.to_splat(str(tmp_path / "a.ply"), limit=100)
    al = np.frombuffer(sp["bytes"], dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("r", "u1", 4)])["c"][:, 3]
    assert sp["shown"] == 100 and al.min() > 200                                   # the most opaque


def test_live_files_follow_training(tmp_path, monkeypatch):
    monkeypatch.setattr(splat_live, "STATIC", tmp_path / "static")
    monkeypatch.setattr(brush_run, "SETTINGS", tmp_path / "home" / "settings.json")
    monkeypatch.setattr(brush_run, "BRUSH_DIR", tmp_path / "home" / "brush")
    for k in ("FAKE_BRUSH_STYLE", "FAKE_BRUSH_FAIL", "FAKE_BRUSH_SLOW"):
        monkeypatch.delenv(k, raising=False)
    exp = make_export(tmp_path)
    live = splat_live.Live("abc", every=0.0)
    live.reset()
    seen = []

    def watch(state):
        live.update(state)
        seen.append(json.loads((live.dir / "status.json").read_text()))

    r = brush_run.train(str(exp), str(tmp_path / "run"), exe=FAKE, steps=3000, poll=0.01, live=watch)
    assert r.steps == 3000
    files = [s for s in seen if s.get("file")]
    assert files and files[-1]["splat_step"] <= 3000 and files[-1]["total"] == 30
    assert seen[-1]["iter"] == 3000 and seen[-1]["steps"] == 3000
    assert len(list(live.dir.glob("splat_*.splat"))) == 1                         # old ones removed
    assert splat_live.url("abc", "status.json") == "/app/static/live/abc/status.json"


def test_cameras_for_the_view():
    class S:
        names = ["a/p1.jpg", "a/p2.jpg"]; size = [(800, 600), (800, 600)]
        K = [np.array([[700, 0, 400], [0, 700, 300], [0, 0, 1.0]])] * 2
        R = [np.eye(3)] * 2; t = [np.zeros(3), np.ones(3)]
    c = splat_live.cameras(S())
    assert [x["name"] for x in c] == ["p1.jpg", "p2.jpg"] and c[1]["t"] == [1.0, 1.0, 1.0] and c[0]["f"] == [700, 700]


def test_spikes_are_trimmed_in_the_view_when_clean_is_on(tmp_path):
    p = tmp_path / "spiky.ply"
    write_ply(p, n=50)
    d = np.fromfile(p, dtype=np.float32, offset=len(open(p, "rb").read()) - 50 * 14 * 4).reshape(50, 14)
    d[:10, 7] = np.log(2.0)                  # 10 spikes: 40× longer than wide
    raw = open(p, "rb").read()
    open(p, "wb").write(raw[:len(raw) - d.nbytes] + d.tobytes())
    plain = splat_live.to_splat(str(p))
    tidy = splat_live.to_splat(str(p), needle_ratio=5.0)
    assert plain["trimmed"] == 0 and tidy["trimmed"] == 10
    longest = np.frombuffer(tidy["bytes"], dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("r", "u1", 4)])["s"].max()
    assert longest <= 5.0 * 0.05 + 1e-6      # no splat in the view is longer than 5× its width
