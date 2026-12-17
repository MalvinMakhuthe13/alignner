"""Angles filled in from the photos that line up: one given angle per group places the rest."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.line_up_groups import Group, fill_angles, turn_round  # noqa: E402
from tests.synthetic_scene import look_at  # noqa: E402


def _rot(axis, deg):
    axis = np.asarray(axis, float); axis /= np.linalg.norm(axis)
    a = np.radians(deg); K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def _cams(angles, scale=1.0, S=np.eye(3), T=np.zeros(3), height=1.5):
    """Cameras round an object at the origin (z up), as a line-up gives them back: in a frame of
    its own (turned, scaled and moved)."""
    R_, t_ = [], []
    for a in angles:
        C = np.array([5 * np.cos(np.radians(a)), 5 * np.sin(np.radians(a)), height])
        R, t = look_at(C, (0, 0, 0.6))
        Cw = scale * S @ C + T                  # the same camera in the line-up's frame
        Rw = R @ S.T
        R_.append(Rw); t_.append(-Rw @ Cw)
    return R_, t_


def test_turn_round_recovers_relative_angles_in_any_frame():
    angles = [30, 75, 110, 160]
    S = _rot([0.3, -1.0, 0.4], 70)
    R, t = _cams(angles, scale=0.37, S=S, T=np.array([4.0, -2.0, 9.0]))
    g = turn_round([f"p{i}" for i in range(4)], R, t)
    rel = [g.yaw[f"p{i}"] for i in range(4)]
    assert np.allclose(rel, [a - 30 for a in angles], atol=1.0), rel     # counterclockwise, as shot angles
    assert all(10 < g.height[f"p{i}"] < 25 for i in range(4))


def test_one_angle_per_group_fills_every_photo():
    front, rear = [350, 10, 45], [140, 180, 215, 260]
    ga = turn_round(["f0", "f1", "f2"], *_cams(front, S=_rot([1, 2, 3], 40)))
    gb = turn_round(["r0", "r1", "r2", "r3"], *_cams(rear, scale=3.0, S=_rot([0, 1, 0], 120)))
    got = fill_angles([ga, gb], {"f1": 10.0, "r1": 180.0})
    want = dict(zip(["f0", "f1", "f2", "r0", "r1", "r2", "r3"], front + rear))
    assert set(got) == set(want)
    for k, a in want.items():
        assert abs((got[k] - a + 180) % 360 - 180) < 1.0, (k, got[k], a)


def test_given_angles_are_kept_and_groups_without_one_are_left_alone():
    g1 = Group(["a", "b", "c"], {"a": 0.0, "b": 40.0, "c": 90.0})
    g2 = Group(["d", "e"], {"d": 0.0, "e": 30.0})
    got = fill_angles([g1, g2], {"a": 100.0, "c": 200.0, "x": 5.0})
    assert got["a"] == 100.0 and got["c"] == 200.0 and got["x"] == 5.0
    assert abs(got["b"] - 145.0) < 1e-6          # the two given angles agree on average: offset 105
    assert "d" not in got and "e" not in got


def _ui(tmp_path, monkeypatch, groups):
    """The shot-angle panel in the real app, with a stand-in for the line-up."""
    import pytest
    pytest.importorskip("streamlit"); pytest.importorskip("plotly")
    import cv2
    from streamlit.testing.v1 import AppTest
    from src import line_up_groups as lug
    root = Path(__file__).resolve().parents[1]
    paths = []
    for k in range(5):
        p_ = tmp_path / f"shot_{k}.png"
        cv2.imwrite(str(p_), np.full((120, 160, 3), 40 * k, np.uint8))
        paths.append(str(p_))
    made = [Group([paths[i] for i in idx], {paths[i]: y for i, y in zip(idx, yaws)}) for idx, yaws in groups]
    monkeypatch.setattr(lug, "line_up_groups", lambda *a, **k: made)
    monkeypatch.chdir(root)
    at = AppTest.from_file(str(root / "app.py"), default_timeout=120)
    at.session_state["inputs"] = paths
    at.session_state["by_angle"] = True
    at.session_state["thumbs"] = {}
    at.session_state["workdir"] = str(tmp_path / "work")
    (tmp_path / "work").mkdir()
    return at.run(), paths


def test_panel_fills_each_group_from_one_angle(tmp_path, monkeypatch):
    at, paths = _ui(tmp_path, monkeypatch, [((0, 1, 2), (0.0, -45.0, -85.0)), ((3, 4), (0.0, 60.0))])
    assert not at.exception, at.exception
    at = [b for b in at.button if b.label == "🔗 Fill in from the line-up"][0].click().run()
    assert not at.exception, at.exception
    assert len(at.session_state["angle_groups"]) == 2
    at.session_state["angle_deg"] = {paths[1]: 0.0, paths[3]: 180.0}     # one photo per group, as typed
    at = at.run()
    assert not at.exception, at.exception
    got = at.session_state["angle_deg"]
    assert got == {paths[0]: 45.0, paths[1]: 0.0, paths[2]: 320.0, paths[3]: 180.0, paths[4]: 240.0}, got
    # a changed angle moves the rest of its group; the other group stays
    at.session_state["angle_deg"] = {**got, paths[1]: 10.0}
    at = at.run()
    got = at.session_state["angle_deg"]
    assert (got[paths[0]], got[paths[2]], got[paths[4]]) == (55.0, 330.0, 240.0), got
    # taking the only given angle away takes its group's filled angles with it
    got = {k: v for k, v in got.items() if k != paths[3]}
    at.session_state["angle_deg"] = got
    at = at.run()
    assert set(at.session_state["angle_deg"]) == {paths[0], paths[1], paths[2]}
