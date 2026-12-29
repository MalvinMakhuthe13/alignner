"""The loop check's limit grows with the drift expected along the way round.

Each pair's rotation carries a little noise, and along the chain of strongest pairs that
noise adds up like a random walk. A fixed 25 degree limit threw out true loop closures of
big orbits (the long way round), yet let a look-alike pair 15 degrees off through between
neighbouring photos. The noise per pair is read from the set's own triangles of pairs."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import loop_drift as LD  # noqa: E402
from src.sfm import IncrementalSfM, TwoViewGeometry  # noqa: E402


class G:
    def __init__(s, i, j, R, n):
        s.i, s.j, s.R, s.inliers, s.R_alt = i, j, R, n, None


def _ring(n, noise_deg, seed, extra=()):
    """Photos all round; each to its 1st, 2nd and 3rd neighbour; extra: (i, j, error)."""
    rng = np.random.default_rng(seed)
    W = [Rot.from_euler("z", 360.0 * k / n, degrees=True).as_matrix() for k in range(n)]
    rot = {}

    def add(i, j, w, err=None):
        a, b = min(i % n, j % n), max(i % n, j % n)
        e = Rot.from_rotvec(np.radians(noise_deg) * rng.normal(size=3) / np.sqrt(3)).as_matrix()
        if err is not None:
            e = err @ e
        rot[(a, b)] = G(a, b, e @ W[b] @ W[a].T, w)
        return (a, b)

    for i in range(n):
        for d in (1, 2, 3):
            add(i, i + d, 400 - 50 * d)
    bad = [add(i, j, 200, err) for i, j, err in extra]
    return rot, bad


def _check(rot, drift):
    info = {}
    bad, _, _ = IncrementalSfM._loop_bad(rot, {k: [g.R] for k, g in rot.items()}, 25.0, drift, info)
    return bad, info


def test_the_noise_per_pair_is_read_from_the_triangles():
    for noise in (0.2, 1.0):
        rot, _ = _ring(120, noise, 1)
        s, ntri = LD.pair_noise({k: g.R for k, g in rot.items()})
        assert ntri >= 100
        assert abs(s * np.sqrt(3) - noise) < 0.15 * noise


def test_tree_hops_match_walking_the_tree():
    rng = np.random.default_rng(2)
    parent, depth = {0: 0}, {0: 0}
    for v in range(1, 300):
        p = int(rng.integers(0, v))
        parent[v], depth[v] = p, depth[p] + 1

    def path(v):
        out = [v]
        while v != 0:
            v = parent[v]
            out.append(v)
        return out

    pairs = [tuple(int(x) for x in rng.integers(0, 300, 2)) for _ in range(500)]
    want = []
    for a, b in pairs:
        pa, pb = path(a), path(b)
        common = len(set(pa) & set(pb))
        want.append(len(pa) + len(pb) - 2 * common)
    assert LD.tree_hops(parent, depth, pairs).tolist() == want


def test_long_loop_closures_of_a_big_orbit_are_kept():
    """300 photos round, 1.2 degrees of noise per pair: the long way round drifts past 25 degrees."""
    rot, _ = _ring(300, 1.2, 2)
    fixed, _ = _check(rot, None)
    drift, info = _check(rot, {})
    assert fixed                                   # the fixed limit drops true closures here
    assert not drift                               # every true pair stays
    longest = max(info["pairs"].values(), key=lambda r: r["cycle"])
    assert longest["cycle"] > 250 and longest["limit"] > 25.0


@pytest.mark.parametrize("n,noise", [(48, 0.3), (300, 1.2)])
def test_mirror_image_and_large_wrong_turns_are_still_left_out(n, noise):
    flip = Rot.from_rotvec([0, np.pi, 0]).as_matrix()          # look-alike from the other side
    flip2 = Rot.from_rotvec(np.pi * np.array([1, 1, 0]) / np.sqrt(2)).as_matrix()
    wild = Rot.from_rotvec(np.radians(100) * np.array([0.3, 0.9, 0.3]) / np.linalg.norm([0.3, 0.9, 0.3])).as_matrix()
    rot, bad = _ring(n, noise, 5, [(3, 3 + n // 2, flip), (10, 14, flip2), (20, 25, wild), (7, 7 + n // 3, wild)])
    drift, info = _check(rot, {})
    assert set(bad) <= drift
    assert max(r["limit"] for r in info["pairs"].values()) <= LD.CAP_DEG


def test_a_look_alike_a_little_off_between_neighbours_is_left_out():
    """15 degrees off between photos two apart: inside the old 25 degrees, far outside the noise."""
    off = Rot.from_rotvec(np.radians(15) * np.array([0.0, 1.0, 0.0])).as_matrix()
    rot, bad = _ring(48, 0.3, 6)
    k = (5, 7)
    rot[k] = G(5, 7, off @ rot[k].R, 120)                       # weakest: outside the tree
    fixed, _ = _check(rot, None)
    drift, info = _check(rot, {})
    assert k not in fixed
    assert drift == {k}
    assert info["pairs"][k]["conf"] < 1e-6
    assert min(r["conf"] for kk, r in info["pairs"].items() if kk != k) > 1e-4


def test_too_few_triangles_falls_back_to_the_fixed_limit():
    W = [Rot.from_euler("z", 30.0 * k, degrees=True).as_matrix() for k in range(12)]
    rot = {(k, k + 1): G(k, k + 1, W[k + 1] @ W[k].T, 400) for k in range(11)}
    off = Rot.from_rotvec(np.radians(20) * np.array([0.0, 0.0, 1.0])).as_matrix()
    rot[(0, 11)] = G(0, 11, off @ W[11] @ W[0].T, 100)
    drift, info = _check(rot, {})
    assert not drift and info["s"] != info["s"]                 # NaN: noise not read
    assert info["pairs"][(0, 11)]["limit"] == 25.0


def _pairs(rot):
    return [TwoViewGeometry(g.i, g.j, np.zeros((g.inliers, 2), int), g.inliers, 0.4, g.R, None)
            for g in rot.values()]


def test_each_pair_gets_a_confidence_in_the_log(monkeypatch):
    off = Rot.from_rotvec(np.radians(15) * np.array([0.0, 1.0, 0.0])).as_matrix()
    rot, _ = _ring(48, 0.3, 6)
    rot[(5, 7)] = G(5, 7, off @ rot[(5, 7)].R, 120)
    s = IncrementalSfM()
    s.log = []
    kept = {(g.i, g.j) for g in s._loop_check(_pairs(rot))}
    assert (5, 7) not in kept and len(kept) == len(rot) - 1
    assert s.loop_confidence[(5, 7)]["conf"] < 1e-6
    assert any(line.startswith("loop check: rotation noise per pair") and "1 short-path pair(s) left out" in line
               for line in s.log)
    monkeypatch.setenv("ALIGNNER_LOOP_DRIFT", "0")               # the old fixed limit
    s2 = IncrementalSfM()
    s2.log = []
    assert len(s2._loop_check(_pairs(rot))) == len(rot)
    assert s2.loop_confidence == {}

def test_bent_turns_from_a_wrong_lens_do_not_loosen_the_limit():
    """Triangles far off (several degrees per pair) mean the turns are bent, not noisy - a lens
    guess that is off does that before the focal search. The limit then stays the old one."""
    L = np.array([2, 5, 50, 400])
    assert LD.limits(L, 3.0, 25.0).max() == 25.0
    noisy = LD.limits(L, 0.8, 25.0)
    assert noisy[0] < 25.0 and noisy[-1] == LD.CAP_DEG
