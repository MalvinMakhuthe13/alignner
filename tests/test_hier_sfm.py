import math

import numpy as np

from src.hier_sfm import fit_similarity, partition
from src.join_parts import similarity
from src.sfm import IncrementalSfM, camera_center
from tests.synthetic_scene import make_scene


def _grid(r, c):
    e = {}
    for i in range(r):
        for j in range(c):
            a = i * c + j
            if j + 1 < c: e[(a, a + 1)] = 100
            if i + 1 < r: e[(a, a + c)] = 100
    return e


def test_partition_covers_and_overlaps():
    e = _grid(20, 20)
    e[(400, 401)] = 50                      # a separate island
    gs = partition(402, e, size=80, overlap=10)
    assert len(gs) >= 4
    assert set().union(*map(set, gs)) == set(range(402))
    assert [400, 401] in gs
    big = [set(g) for g in gs if len(g) > 2]
    assert all(len(g) <= 80 * 1.3 + 40 for g in big)
    assert all(any(g & h for h in big if h is not g) for g in big)


def test_fit_similarity_with_outliers():
    rng = np.random.default_rng(0)
    P = rng.normal(size=(300, 3))
    a = 0.7
    R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    Q = 2.5 * P @ R.T + [1, 2, 3]
    Q[:60] += rng.normal(0, 3, (60, 3))
    s, R2, t, inl = fit_similarity(P, Q)
    assert abs(s - 2.5) < 1e-6 and np.allclose(R2, R) and inl[60:].all()
    assert fit_similarity(P, rng.normal(size=(300, 3))) is None


def _err(rec, gt):
    reg = rec.registered_views
    A = np.array([camera_center(v) for v in reg]); B = gt[[v.id for v in reg]]
    s, R, t = similarity(A, B)
    return np.linalg.norm(s * A @ R.T + t - B, axis=1).max()


def test_orbit_on_the_scalable_route(tmp_path, monkeypatch):
    paths, gt, _ = make_scene(str(tmp_path), n=30, w=640, h=480, f=560.0)
    kw = dict(max_features=1500, focal_px=560.0, affine=False, scalable=True)
    s = IncrementalSfM(disk_features=True, clusters=False, **kw)
    rec = s.run(paths)
    assert len(rec.registered_views) == 30 and _err(rec, gt) < 0.05
    assert s._scale is None and "index_memory" not in s.__dict__

    s = IncrementalSfM(clusters=True, **kw)
    orig = s._scale_plan

    def small(n):
        p = orig(n); p.cluster_size, p.cluster_overlap = 14, 6
        return p
    monkeypatch.setattr(s, "_scale_plan", small)
    rec = s.run(paths)
    assert any("overlapping parts" in line and "joined" in line for line in rec.log)
    assert len(rec.registered_views) == 30 and _err(rec, gt) < 0.05
