"""Object-first: photos of one object from different setups (days, places, distances)
are cut down to the object before lining up, so they join on the object, not the room."""
import math
from pathlib import Path

import numpy as np
import pytest

from src.object_first import _look_at, object_first, setups_of
from src.sfm import IncrementalSfM, camera_center
from tests.synthetic_scene import make_two_setups


def test_setups_from_names_folders_and_shot_tags(tmp_path):
    names = ["day1_001.jpg", "day1_002.jpg", "day2_001.jpg", "day2_002.jpg"]
    assert len(set(setups_of(names).values())) == 2
    folders = [f"a/IMG_{i}.jpg" for i in range(3)] + [f"b/IMG_{i}.jpg" for i in range(3)]
    s = setups_of(folders)
    assert s[folders[0]] == s[folders[2]] != s[folders[3]]
    shots = ["clip_s01_0001.jpg", "clip_s01_0002.jpg", "clip_s02_0001.jpg", "clip_s02_0002.jpg"]
    s = setups_of(shots)
    assert s[shots[0]] == s[shots[1]] != s[shots[2]]
    assert len(set(setups_of(["a.jpg", "b.jpg"]).values())) == 1


def test_setups_keep_videos_apart():
    # The same shot number in two videos is two setups; a plain video's frames are one more.
    two = ["a_s00_0000.jpg", "a_s00_0001.jpg", "b_s00_0002.jpg", "b_s00_0003.jpg",
           "c_0004.jpg", "c_0005.jpg"]
    s = setups_of(two)
    assert s[two[0]] == s[two[1]] != s[two[2]] == s[two[3]]
    assert s[two[4]] == s[two[5]] not in (s[two[0]], s[two[2]])


def test_look_at_needs_cameras_from_round_the_object():
    ring = [np.array([5 * math.cos(a), 5 * math.sin(a), 2.0]) for a in np.linspace(0, 3, 8)]
    dirs = [(np.array([0, 0, 0.5]) - C) / np.linalg.norm(np.array([0, 0, 0.5]) - C) for C in ring]
    c, spread = _look_at(np.array(ring), np.array(dirs))
    assert c is not None and np.linalg.norm(c - [0, 0, 0.5]) < 1e-6 and spread > 0.2
    track = [np.array([x, -5.0, 1.0]) for x in np.linspace(0, 2, 8)]      # a tracking shot
    c, spread = _look_at(np.array(track), np.array([[0, 1.0, 0]] * 8))
    assert spread < 0.08


def _umeyama_err(est, gt):
    ms, md = est.mean(0), gt.mean(0)
    S, D = est - ms, gt - md
    U, s, Vt = np.linalg.svd(D.T @ S / len(S))
    C = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        C[2, 2] = -1
    R = U @ C @ Vt
    sc = (s * np.diag(C)).sum() / (S ** 2).sum() * len(S)
    return np.linalg.norm(sc * est @ R.T + md - sc * ms @ R.T - gt, axis=1)


def test_same_room_two_setups_join_on_the_object(tmp_path):
    # the box was turned and moved between the setups, the room wasn't: lining up the
    # whole photos joins the room and doubles the box; the cut-outs join the box
    paths, gt, K = make_two_setups(str(tmp_path / "photos"), n_per=10, w=800, h=600, f=680.0)
    res = object_first(paths, str(tmp_path / "cut"))
    assert not res.missing and len(set(res.setups.values())) == 2
    shares = np.array([m.mean() for m in res.masks.values()])
    assert shares.min() > 0.03 and shares.max() < 0.25, shares      # the box, not walls or floor
    rec = IncrementalSfM(focal_px=680.0).run(res.paths)
    reg = [v for v in rec.views if v.registered]
    assert len(reg) >= 18
    truth = {Path(p).stem: g for p, g in zip(paths, gt)}
    err = _umeyama_err(np.array([camera_center(v) for v in reg]), np.array([truth[Path(v.path).stem] for v in reg]))
    assert {Path(v.path).stem[:5] for v in reg} == {"sess0", "sess1"}
    assert np.median(err) < 0.15, err          # camera ring radius is 5 to 6.5


def test_3d_masking_failures_are_reported_when_2d_following_falls_back(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from src import object_first as object_first_module

    paths, _, _ = make_two_setups(str(tmp_path / "photos"), n_per=4, w=640, h=480, f=560.0)
    setups = {p: ("session0" if i < 4 else "session1") for i, p in enumerate(paths)}

    def fake_box_seeds(boxes, feats):
        path = next(iter(boxes))
        mask = np.zeros(feats[path].img.shape[:2], np.uint8)
        mask[80:220, 100:260] = 1
        return {path: mask}

    def failed_3d(*args, **kwargs):
        raise RuntimeError("synthetic triangulation failure")

    def seed_only_follow(paths, seeds, feats, setups, **kwargs):
        return dict(seeds), {}, {}

    monkeypatch.setattr(object_first_module, "box_seeds", fake_box_seeds)
    monkeypatch.setattr(object_first_module, "masks_3d", failed_3d)
    monkeypatch.setattr(object_first_module, "follow", seed_only_follow)

    result = object_first_module.object_first(
        paths, str(tmp_path / "cutouts"), boxes={paths[0]: (100, 80, 260, 220)}, setups=setups
    )

    assert len(result.paths) == 1
    assert len(result.missing) == len(paths) - 1
    assert any("session0: 3D masking failed" in note and "synthetic triangulation failure" in note
               for note in result.diagnostics)
    assert any("session1: 3D masking not run" in note for note in result.diagnostics)
    assert "diagnostics:" in result.summary()


def test_single_setup_wide_orbit_finds_object_without_a_manual_box(tmp_path):
    # A single walk-round has no cross-session motion to seed the object. The
    # per-setup 3D pass must recover conservative masks from camera geometry.
    from tests.synthetic_scene import make_scene

    paths, _, _ = make_scene(str(tmp_path / "single_setup"), n=16, w=800, h=600, f=680.0)
    result = object_first(paths, str(tmp_path / "single_setup_cutouts"))

    assert not result.missing, result.summary()
    assert len(result.paths) == len(paths)
    assert len(result.masks) == len(paths)
    shares = np.array([mask.mean() for mask in result.masks.values()])
    assert np.all(shares > 0.003) and np.all(shares < 0.8), shares
