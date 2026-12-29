"""
Hierarchical reconstruction: split the match graph into overlapping parts, build the
parts side by side, join them with similarity transforms and refine them together.

Joining uses the same transforms as src/join_parts.py (similarity, move_camera).
Photos no part could place, and parts that don't fit, are left for ordinary growth
on the joined model.
"""
from __future__ import annotations

import copy
from dataclasses import replace
from typing import Dict, List, Tuple

import cv2
import numpy as np
import scipy.sparse as sp

from .cpu_threads import WorkerPool
from .join_parts import move_camera, similarity
from .track_index import TrackIndex


def _bisect(A: sp.csr_matrix) -> np.ndarray:
    """Boolean split of a connected weighted graph along its Fiedler vector (normalised cut)."""
    n = A.shape[0]
    d = np.asarray(A.sum(1)).ravel() + 1e-12
    Dm = sp.diags(1 / np.sqrt(d))
    L = sp.eye(n) - Dm @ A @ Dm
    try:
        from scipy.sparse.linalg import eigsh
        _, vecs = eigsh(L.tocsc(), k=2, sigma=-1e-3, which="LM", v0=np.linspace(-1, 1, n))
        f = vecs[:, 1] / np.sqrt(d)
        order = np.argsort(f, kind="stable")
    except Exception:  # noqa: BLE001 - fall back to breadth-first order
        from scipy.sparse.csgraph import breadth_first_order
        order = breadth_first_order(A, 0, directed=False, return_predecessors=False)
    rank = np.empty(n, int); rank[order] = np.arange(n)
    C = A.tocoo()
    lo, hi = np.minimum(rank[C.row], rank[C.col]), np.maximum(rank[C.row], rank[C.col])
    diff = np.zeros(n + 1)
    np.add.at(diff, lo + 1, C.data / 2); np.add.at(diff, hi + 1, -C.data / 2)
    cut = np.cumsum(diff)[:n]
    vol = np.cumsum(d[order])
    ks = np.arange(max(1, int(0.35 * n)), max(2, int(0.65 * n) + 1))
    ks = ks[ks < n]
    a = vol[ks - 1]; b = vol[-1] - a
    k = ks[np.argmin(cut[ks] * (1 / a + 1 / b))]
    side = np.zeros(n, bool); side[order[:k]] = True
    return side


def partition(n: int, edges: Dict[Tuple[int, int], float], size: int = 120, overlap: int = 12) -> List[List[int]]:
    """Overlapping groups of photos. Every linked photo is in at least one group."""
    from scipy.sparse.csgraph import connected_components
    if not edges:
        return []
    ij = np.array(list(edges), np.int64)
    w = np.array(list(edges.values()), float)
    A = sp.coo_matrix((w, (ij[:, 0], ij[:, 1])), shape=(n, n)).tocsr()
    A = (A + A.T).tocsr()
    _, lab = connected_components(A, directed=False)
    todo = [np.flatnonzero(lab == c) for c in range(lab.max() + 1)]
    cores = []
    while todo:
        g = todo.pop()
        if len(g) < 2:
            continue
        if len(g) <= int(size * 1.3):
            cores.append(g); continue
        side = _bisect(A[g][:, g])
        for part in (g[side], g[~side]):
            _, l2 = connected_components(A[part][:, part], directed=False)
            todo += [part[l2 == c] for c in range(l2.max() + 1)]
    home = np.full(n, -1)
    for c, g in enumerate(cores):
        home[g] = c
    out = []
    for c, g in enumerate(cores):
        pull = np.asarray(A[g].sum(0)).ravel()
        pull[g] = 0
        # share the overlap among the neighbouring groups, strongest links first
        extra, per = [], {}
        others = len({int(home[v]) for v in np.flatnonzero(pull > 0)})
        cap = max(4, overlap // max(1, others)) if others > 1 else overlap
        for v in np.argsort(-pull, kind="stable").tolist():
            if pull[v] <= 0:
                break
            h = int(home[v])
            if per.get(h, 0) < cap:
                per[h] = per.get(h, 0) + 1; extra.append(v)
        out.append(sorted(g.tolist() + extra))
    return sorted(out, key=lambda g: (-len(g), g[0]))


def _subset(views, tracks, pairs, ix, ids):
    from .sfm import Track, TwoViewGeometry
    loc = {g: k for k, g in enumerate(ids)}
    vs = [replace(views[g], id=k, rvec=None, tvec=None) for k, g in enumerate(ids)]
    tids = np.unique(np.concatenate([ix.ti[ix.of(g)] for g in ids]))
    ts, back = [], []
    for t in tids.tolist():
        obs = {loc[v]: kp for v, kp in tracks[t].obs.items() if v in loc}
        if len(obs) >= 2:
            ts.append(Track(obs=obs)); back.append(t)
    ps = [TwoViewGeometry(loc[p.i], loc[p.j], p.matches, p.inliers, p.h_ratio, p.R, p.R_alt)
          for p in pairs if p.i in loc and p.j in loc]
    return vs, ts, back, ps


def _worker(s, seed):
    w = copy.copy(s)
    w._progress, w._diagnostics, w._gauge, w.log = None, None, None, []
    w._pnp_tried, w._bar, w._start_in = {}, None, None
    w._grow_workers = 1
    w._hold_lens = True
    cv2.setRNGSeed(seed)
    return w


def _build(s, cams, views, tracks, pairs, ix, ids, seed):
    w = _worker(s, seed)
    cs = {c: replace(cam) for c, cam in cams.items()}
    vs, ts, back, ps = _subset(views, tracks, pairs, ix, ids)
    try:
        if not ps or not w.initialize(cs, vs, ps, ts):
            return None
        w._grow(cs, vs, ts)
        w.filter_points(cs, vs, ts)
    except (cv2.error, np.linalg.LinAlgError, ValueError):
        return None
    poses = {ids[v.id]: (v.rvec, v.tvec) for v in vs if v.registered}
    pts = {back[k]: t.xyz for k, t in enumerate(ts) if t.xyz is not None}
    return dict(poses=poses, pts=pts, gauge=tuple(ids[g] for g in w._gauge)) if len(poses) >= 3 else None


def fit_similarity(P, Q, rel=0.01, rounds=500, seed=0):
    """Robust s, R, t with Q ~ s R P + t, and the inlier mask; None when it doesn't hold."""
    if len(P) < 20:
        return None
    rng = np.random.default_rng(seed)
    ext = np.linalg.norm(Q - np.median(Q, 0), axis=1)
    thr = rel * max(float(np.median(ext)), 1e-9) * 2
    pick = rng.integers(0, len(P), (rounds, 3))
    sub = np.arange(len(P)) if len(P) <= 400 else rng.choice(len(P), 400, replace=False)
    S, R, T = similarity(P[pick], Q[pick])
    Y = S[:, None, None] * np.einsum("rij,nj->rni", R, P[sub]) + T[:, None, :]
    score = (np.linalg.norm(Y - Q[sub][None], axis=2) < thr).sum(1)
    b = int(np.argmax(score))
    s, r, t = float(S[b]), R[b], T[b]
    for _ in range(4):
        inl = np.linalg.norm(s * P @ r.T + t - Q, axis=1) < thr
        if inl.sum() < 20:
            return None
        s, r, t = similarity(P[inl], Q[inl])
        s = float(s)
    inl = np.linalg.norm(s * P @ r.T + t - Q, axis=1) < thr
    if inl.sum() < max(20, 0.5 * len(P)) or not s > 0:
        return None
    return s, r, t, inl


def _agrees(sfm, cams, views, tracks, poses, pts, ref):
    """Do the moved cameras of a part see the joined model's points where they should?"""
    from .sfm import project
    common = [t for t in pts if t in ref]
    per: Dict[int, list] = {}
    for t in common:
        for v, kp in tracks[t].obs.items():
            if v in poses:
                per.setdefault(v, []).append((t, kp))
    good = tot = 0
    for v, items in per.items():
        if len(items) < 10:
            continue
        X = np.array([ref[t] for t, _ in items])
        px, z = project(cams[views[v].camera_id], *poses[v], X)
        e = np.linalg.norm(px - views[v].keypoints[[k for _, k in items]], axis=1)
        good += int(((z > 0) & (e < 3 * sfm.max_reproj_px)).sum()); tot += len(e)
    return tot >= 30 and good >= 0.6 * tot


def _calibrate(s, cams, views, tracks, pairs, ix, ids):
    """Settle the lens on one part before the others are built with it held fixed."""
    w = _worker(s, 1)
    w._hold_lens = False
    cs = {c: replace(cam) for c, cam in cams.items()}
    vs, ts, _, ps = _subset(views, tracks, pairs, ix, ids)
    if not ps or not w.initialize(cs, vs, ps, ts):
        return
    w._grow(cs, vs, ts)
    w.bundle_adjust(cs, vs, ts, max_nfev=40, tol=1e-4)
    used = {v.camera_id for v in vs if v.registered}
    for c in used:
        cams[c].f, cams[c].k, cams[c].k2 = cs[c].f, cs[c].k, cs[c].k2


def reconstruct(s, cams, views, tracks, pairs, plan) -> bool:
    """Fill in poses and points. False when clustering isn't worthwhile or failed."""
    edges = {(p.i, p.j): float(p.inliers) for p in pairs}
    groups = partition(len(views), edges, plan.cluster_size, plan.cluster_overlap)
    groups = [g for g in groups if len(g) >= 8]
    if len(groups) < 2:
        return False
    ix = TrackIndex(tracks, len(views))
    if not ix.usable:
        return False
    s._p(0.5, f"Building {len(groups)} overlapping parts of the model…")
    if any(c.f_prior is None for c in cams.values()):
        _calibrate(s, cams, views, tracks, pairs, ix, groups[0])
    with WorkerPool(max_workers=max(1, min(plan.cluster_workers, len(groups)))) as ex:
        parts = [p for p in ex.map(lambda a: _build(s, cams, views, tracks, pairs, ix, a[1], 1 + a[0]),
                                   enumerate(groups)) if p is not None]
    if not parts:
        return False
    parts.sort(key=lambda p: -len(p["poses"]))
    root = parts.pop(0)
    poses, pts = dict(root["poses"]), dict(root["pts"])
    joined, dropped = 1, 0
    while parts:
        common = [[t for t in p["pts"] if t in pts] for p in parts]
        b = int(np.argmax([len(c) for c in common]))
        part, com = parts.pop(b), common[b]
        if len(com) < 20:
            dropped += 1 + len(parts); break
        fit = fit_similarity(np.array([part["pts"][t] for t in com]), np.array([pts[t] for t in com]))
        if fit is None:
            dropped += 1; continue
        sc, R, T, _ = fit
        moved = {v: move_camera(r, t, sc, R, T) for v, (r, t) in part["poses"].items()}
        if not _agrees(s, cams, views, tracks, moved, part["pts"], pts):
            dropped += 1; continue
        for v, pose in moved.items():
            poses.setdefault(v, pose)
        for t, X in part["pts"].items():
            if t not in pts:
                pts[t] = sc * R @ X + T
        joined += 1
    if len(poses) < 0.5 * len({v for g in groups for v in g}):
        s._note("parts didn't join well: building the model in one go")
        return False
    for v, (r, t) in poses.items():
        views[v].rvec, views[v].tvec = np.asarray(r, float).copy(), np.asarray(t, float).copy()
    for t, X in pts.items():
        tracks[t].xyz = np.asarray(X, float).copy()
    s._gauge = root["gauge"]
    s._p(0.8, f"Joined {joined} parts; refining them together…")
    s.bundle_adjust(cams, views, tracks, max_nfev=40, refine_intrinsics=False, delta=6.0)
    s._refine_all(cams, views, tracks)
    s._note(f"built in {len(groups)} overlapping parts: {joined} joined"
            + (f", {dropped} left for ordinary growth" if dropped else "") + f", {len(poses)} photos placed")
    return True
