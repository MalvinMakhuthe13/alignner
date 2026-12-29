"""The growth index, the cached cross-check and the batched loop check give exactly what
the one-by-one loops gave."""
import copy, sys
from pathlib import Path
from typing import Dict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cross_check import CrossCheck  # noqa: E402
from src.sfm import IncrementalSfM, TwoViewGeometry  # noqa: E402
from src.track_index import TrackIndex, kps_of, xyz_of  # noqa: E402
from tests.test_cross_check import CAMS, _camera, _fold, _scan, RING  # noqa: E402


def _loop_bad_one_by_one(rot, cands, max_deg):
    """Pairs that disagree with the spanning tree, how many agree, and how many were checked."""
    import heapq

    def deg(R):
        return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))

    def readings(a, b):                     # rotations from photo a to photo b
        if (a, b) in cands:
            return cands[(a, b)]
        return [R.T for R in cands.get((b, a), [])]

    nbr: Dict[int, set] = {}
    for i, j in cands:
        nbr.setdefault(i, set()).add(j)
        nbr.setdefault(j, set()).add(i)
    choice = {k: 0 for k in cands}
    for (a, b), cs in cands.items():        # flat pairs: the reading the routes via a third photo agree with
        if len(cs) < 2:
            continue
        votes = [0] * len(cs)
        for c in nbr[a] & nbr[b]:
            via = [R2 @ R1 for R1 in readings(a, c) for R2 in readings(c, b)]
            for x, R in enumerate(cs):
                votes[x] += min(deg(R @ V.T) for V in via) <= max_deg
        choice[(a, b)] = max(range(len(cs)), key=lambda x: (votes[x], x == 0))
    adj: Dict[int, list] = {}
    for (i, j) in cands:
        w = rot[(i, j)].inliers
        adj.setdefault(i, []).append((w, i, j))
        adj.setdefault(j, []).append((w, j, i))
    world: Dict[int, np.ndarray] = {}
    comp: Dict[int, int] = {}
    tree = set()
    for root in sorted(adj, key=lambda k: -max(w for w, _, _ in adj[k])):
        if root in comp:
            continue
        comp[root], world[root] = root, np.eye(3)
        heap = [(-w, a, b) for w, a, b in adj[root]]
        heapq.heapify(heap)
        while heap:
            _, a, b = heapq.heappop(heap)
            if b in comp:
                continue
            k = (a, b) if (a, b) in cands else (b, a)
            R = cands[k][choice[k]]
            world[b] = (R if k == (a, b) else R.T) @ world[a]
            comp[b] = root
            tree.add(k)
            for w2, a2, b2 in adj[b]:
                if b2 not in comp:
                    heapq.heappush(heap, (-w2, a2, b2))
    bad, n_ok, n_all = set(), 0, 0
    for k in cands:
        if k in tree or comp[k[0]] != comp[k[1]]:
            continue
        want = world[k[1]] @ world[k[0]].T
        n_all += 1
        if min(deg(R @ want.T) for R in cands[k]) > max_deg:
            bad.add(k)
        else:
            n_ok += 1
    return bad, n_ok, n_all


def _turn(rng, deg):
    from scipy.spatial.transform import Rotation
    ax = rng.normal(size=3); ax /= np.linalg.norm(ax)
    return Rotation.from_rotvec(ax * np.radians(deg)).as_matrix()


def test_batched_loop_check_is_the_same():
    for seed in range(6):
        rng = np.random.default_rng(seed)
        n = 14
        world = [_turn(rng, rng.uniform(0, 180)) for _ in range(n)]
        rot = {}
        for i in range(n):
            for j in range(i + 1, n):
                if rng.random() < 0.45:
                    R = world[j] @ world[i].T
                    if rng.random() < 0.25:
                        R = _turn(rng, rng.choice([25.0, 60.0, 120.0])) @ R
                    alt = [_turn(rng, rng.uniform(0, 90)) @ R for _ in range(3)] if rng.random() < 0.5 else None
                    if alt and rng.random() < 0.5:
                        R, alt[0] = alt[0], R
                    rot[(i, j)] = TwoViewGeometry(i, j, np.zeros((0, 2), int), int(rng.integers(30, 900)), 0.5, R, alt)
        cands = {k: [g.R] + list(g.R_alt or []) for k, g in rot.items()}
        want = _loop_bad_one_by_one(rot, cands, 25.0)
        assert IncrementalSfM._loop_bad(rot, cands, 25.0) == want


def _model():
    views, tracks = _scan(list(range(0, 360, 15)), n=4000)
    rng = np.random.default_rng(1)
    tracks = [tracks[i] for i in rng.permutation(len(tracks))]
    for t in tracks[::7]:
        t.xyz = None
    views[3].base = len(views[3].keypoints) // 2
    return views, tracks


def test_index_gives_the_same_correspondences_and_neighbours():
    views, tracks = _model()
    for v in views[10:]:
        v.rvec = v.tvec = None
    s = IncrementalSfM()
    plain = s._correspondences(views, tracks)
    fast = s._indexed(views, tracks, s._correspondences, views, tracks)
    assert list(plain) == list(fast)
    for v in plain:
        assert len(plain[v]) == len(fast[v])
        assert np.array_equal(kps_of(plain[v]), kps_of(fast[v]))
        assert np.array_equal(xyz_of(plain[v]), xyz_of(fast[v]))
    for v in range(10):
        assert s._near(views, tracks, v, 8) == s._indexed(views, tracks, s._near, views, tracks, v, 8)
    ix = TrackIndex(tracks, len(views))
    free = {2, 5, 9}
    assert [id(t) for t in ix.seen_by(free)] == [id(t) for t in tracks if t.xyz is not None and free & set(t.obs)]
    assert s._scope is None and s._index is None


def test_index_follows_removed_observations():
    views, tracks = _model()
    for t in tracks[1::5]:
        if t.xyz is not None:
            t.xyz = t.xyz + 0.05
    s = IncrementalSfM()

    def run():
        before = s._track_index(views, tracks)
        s.filter_points(CAMS, views, tracks)
        assert s._track_index(views, tracks) is not before
        return [s._near(views, tracks, v, 8) for v in range(len(views))]
    got = s._indexed(views, tracks, run)
    assert got == [s._neighbours(views, tracks, v, 8) for v in range(len(views))]


def test_cached_cross_check_is_the_same():
    views, tracks = _model()
    plain, fast = CrossCheck(CAMS, views, tracks), CrossCheck(CAMS, views, tracks, index=TrackIndex(tracks, len(views)))
    assert list(plain.see) == list(fast.see) and np.array_equal(plain.X, fast.X)
    for v in plain.see:
        assert all(np.array_equal(p, q) for p, q in zip(plain.see[v], fast.see[v]))
        assert plain.points[v] == fast.points[v]
    every = copy.copy(plain)
    every._maybe = lambda C, rows=slice(None): np.ones(len(every._ids), bool)
    skipped = 0
    for deg in range(0, 360, 23):
        for dist in (2.5, 5.0, 7.5, 12.0):
            rvec, tvec = _camera(deg, dist)
            skipped += int((~fast._maybe(fast._centre(rvec, tvec))).sum())
            assert fast.share_seen(0, rvec, tvec) == every.share_seen(0, rvec, tvec)
    assert skipped > 0
    assert fast.table() == every.table()


def test_folded_scan_splits_the_same():
    views, tracks = _scan(RING)
    _fold(views, tracks)
    plain = CrossCheck(CAMS, views, tracks)
    every = copy.copy(plain)
    every._maybe = lambda C, rows=slice(None): np.ones(len(every._ids), bool)
    fast = CrossCheck(CAMS, views, tracks, index=TrackIndex(tracks, len(views)))
    assert fast.false_joins() == every.false_joins()
