"""Automatic cut-outs: camera stayed put (subject moves, or a turntable with a photo of the
empty scene) and walking round the subject (from an aligned scene)."""
import math

import cv2
import numpy as np
import pytest

from src import auto_cut
from tests import synthetic_scene as ss


def _iou(a, b):
    a, b = a > 0, b > 0
    return (a & b).sum() / max(1, (a | b).sum())


def _ground(w=640, h=400, seed=5):
    rng = np.random.default_rng(seed)
    g = cv2.resize(rng.integers(40, 90, (h // 8, w // 8, 3)).astype(np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    g[: h // 3] = (150, 120, 90)                       # a wall
    return g


def _car(img, x0, y_ground, w=180, h=70, with_shadow=True):
    out = img.astype(np.float32).copy()
    m = np.zeros(img.shape[:2], np.uint8)
    if with_shadow:
        sh = np.zeros(img.shape[:2], np.float32)
        cv2.ellipse(sh, (x0 + w // 2, y_ground), (int(w * 0.6), 12), 0, 0, 360, 1, -1)
        out *= (1 - 0.45 * cv2.GaussianBlur(sh, (0, 0), 4))[..., None]
    cv2.rectangle(m, (x0, y_ground - h), (x0 + w, y_ground - 18), 1, -1)                 # body
    cv2.rectangle(m, (x0 + 40, y_ground - h - 30), (x0 + w - 50, y_ground - h), 1, -1)  # cabin
    out[m > 0] = (160, 40, 20)
    for cx in (x0 + 35, x0 + w - 35):                                                     # silver wheels
        cv2.circle(m, (cx, y_ground - 18), 18, 1, -1)
        cv2.circle(out, (cx, y_ground - 18), 18, (150, 150, 150), -1)
    return np.clip(out, 0, 255).astype(np.uint8), m


def test_still_camera_finds_what_moves_and_leaves_its_shadow(tmp_path):
    rng = np.random.default_rng(1)
    bg = _ground()
    paths, truth = [], []
    for i in range(8):
        img, m = _car(bg, 20 + 55 * i, 340)
        img = np.clip(img * rng.uniform(0.95, 1.05) + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)
        p = str(tmp_path / f"{i}.jpg"); cv2.imwrite(p, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        paths.append(p); truth.append(m)
    masks = auto_cut.still_camera(paths)
    ious = [_iou(masks[p], t) for p, t in zip(paths, truth)]
    assert min(ious) > 0.85, ious
    assert masks[paths[0]].shape == truth[0].shape


def test_turntable_needs_the_empty_scene(tmp_path):
    bg = _ground(seed=9)
    cv2.imwrite(str(tmp_path / "empty.jpg"), bg)
    paths, truth = [], []
    for i in range(4):
        img, m = _car(bg, 230, 340 + i)        # never moves out of the middle
        p = str(tmp_path / f"t{i}.png"); cv2.imwrite(p, img)
        paths.append(p); truth.append(m)
    masks = auto_cut.still_camera(paths, background=str(tmp_path / "empty.jpg"))
    assert min(_iou(masks[p], t) for p, t in zip(paths, truth)) > 0.85
    with pytest.raises(ValueError):
        auto_cut.still_camera(paths[:2])        # two photos and no empty scene: can't tell


def test_view_centre_is_where_the_cameras_point():
    R, t = [], []
    for k in range(6):
        a = 2 * math.pi * k / 6
        Ri, ti = ss.look_at(np.array([4 * math.cos(a), 4 * math.sin(a), 2.0]), (0.3, -0.2, 0.5))
        R.append(Ri); t.append(ti)
    assert np.allclose(auto_cut.view_centre(R, t), [0.3, -0.2, 0.5], atol=1e-6)


class _Scene:
    def __init__(self):
        self.paths, self.K, self.R, self.t, self.size = [], [], [], [], []


def test_walk_around_cuts_out_what_the_cameras_point_at_without_the_floor(tmp_path):
    w, h, f = 640, 480, 540.0
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    sc = _Scene()
    b, hh = 0.8, 1.2
    corners = np.array([[x, y, z] for x in (-b, b) for y in (-b, b) for z in (0, hh)])
    truth = {}
    for i in range(10):
        a = 2 * math.pi * i / 10
        R, t = ss.look_at(np.array([5 * math.cos(a), 5 * math.sin(a), 2.6]), (0, 0, 0.5))
        p = str(tmp_path / f"o{i}.jpg"); cv2.imwrite(p, ss.render(R, t, K, w, h))
        uv = (corners @ R.T + t) @ K.T; uv = uv[:, :2] / uv[:, 2:]
        m = np.zeros((h, w), np.uint8); cv2.fillConvexPoly(m, cv2.convexHull(uv.astype(np.int32)), 1)
        truth[p] = m
        sc.paths.append(p); sc.K.append(K); sc.R.append(R); sc.t.append(t); sc.size.append((w, h))
    rng = np.random.default_rng(0)
    # the 3D points an alignment would give: the box's faces and the floor round it
    faces = []
    for _ in range(3000):
        axis, side = rng.integers(0, 3), rng.choice([-1, 1])
        q = np.array([rng.uniform(-b, b), rng.uniform(-b, b), rng.uniform(0, hh)])
        q[axis] = (side * b) if axis < 2 else (hh if side > 0 else 0.0)
        if axis == 2 and side < 0:
            continue
        faces.append(q)
    floor = np.c_[rng.uniform(-3, 3, (5000, 2)), np.zeros(5000)]
    floor = floor[np.abs(floor).max(1) > b]
    pts = np.vstack([faces, floor])
    masks = auto_cut.walk_around(sc.paths, scene=sc, points=pts)
    ious = [_iou(masks[p], truth[p]) for p in sc.paths]
    assert min(ious) > 0.85, ious


def test_save_writes_transparent_pngs(tmp_path):
    img = np.full((40, 60, 3), 90, np.uint8)
    p = str(tmp_path / "a.jpg"); cv2.imwrite(p, img)
    m = np.zeros((40, 60), np.uint8); m[10:30, 20:40] = 1
    out = auto_cut.save({p: m, "missing.jpg": None}, str(tmp_path / "cut"))
    assert len(out) == 1
    a = cv2.imread(out[0], cv2.IMREAD_UNCHANGED)
    assert a.shape[2] == 4 and a[20, 30, 3] == 255 and a[0, 0, 3] == 0


def test_finished_cutouts_are_lined_up_exactly_as_they_are(tmp_path):
    from src.object_first import object_first
    paths, fixed = [], {}
    for i in range(3):
        img = _ground(seed=20 + i)
        p = str(tmp_path / f"f{i}.jpg"); cv2.imwrite(p, img); paths.append(p)
        m = np.zeros(img.shape[:2], np.uint8); m[100:300, 100 + 20 * i:400] = 1
        fixed[p] = m
    res = object_first(paths, str(tmp_path / "cut"), fixed=fixed)
    assert len(res.paths) == 3 and "finished by you" in res.how or res.how == "your finished cut-outs"
    for p in paths:
        a = cv2.imread(res.cutout_of[p], cv2.IMREAD_UNCHANGED)[..., 3] > 127
        assert _iou(a, fixed[p]) > 0.97
