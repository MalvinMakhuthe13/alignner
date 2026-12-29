"""
Joining parts of a scan that only just touch (CPU only, no AI).

A scan often solves as two or three solid parts (from above, from below) with a big jump in
viewing angle between them. No single photo across the jump shares enough with any other to be
placed, so photo-by-photo alignment stops there, and half the scan is lost.

Two ideas get across:

  surface depth    a matched feature doesn't need a 3D point of its own. The solved points round
                   it in the same photo give the depth of the surface there, so nearly every
                   match turns into a 3D position at once
  pooled votes     every weak link between the parts votes together, for one photo placed against
                   many (`place_pooled`), or for the one move, turn and scale that fits a whole
                   part onto the other (`fit_parts`). 15 agreeing matches in each of ten pairs
                   prove nothing apart and settle it together

The result still has to pass the cross-check (src/cross_check.py) before it is kept.
"""
from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.spatial import cKDTree
from . import hw_profile


class Surface:
    """Depth of the solved surface at any spot of a placed photo, from the 3D points round it."""

    def __init__(self, cams, views, tracks):
        self.cams, self.views = cams, views
        raw: Dict[int, Tuple[list, list]] = {}
        for t in tracks:
            if t.xyz is not None:
                for vid, k in t.obs.items():
                    if views[vid].registered:
                        a = raw.setdefault(vid, ([], []))
                        a[0].append(k); a[1].append(t.xyz)
        self.raw, self._made = raw, {}

    def _tree(self, vid):
        if vid not in self._made:
            from .sfm import project
            v = self.views[vid]
            k, X = self.raw.get(vid, ([], []))
            if len(k) < 8:
                self._made[vid] = None
            else:
                _, z = project(self.cams[v.camera_id], v.rvec, v.tvec, np.asarray(X))
                ok = z > 0
                self._made[vid] = (cKDTree(v.keypoints[np.asarray(k)[ok]]), z[ok])
        return self._made[vid]

    def lift(self, vid: int, px: np.ndarray, reach: float = 0.02, rough: float = 0.06):
        """World position of each pixel and whether the surface is known there: enough points
        close by, at about the same depth (not across an edge, where it would be a guess)."""
        from .sfm import undistort_points
        out, ok = np.zeros((len(px), 3)), np.zeros(len(px), bool)
        made = self._tree(vid)
        if made is None or not len(px):
            return out, ok
        tree, z = made
        v = self.views[vid]
        cam = self.cams[v.camera_id]
        r = reach * max(cam.width, cam.height)
        d, nn = tree.query(px, k=min(5, len(z)), distance_upper_bound=r)
        d, nn = d.reshape(len(px), -1), nn.reshape(len(px), -1)
        has = np.isfinite(d)
        zz = np.where(has, z[np.minimum(nn, len(z) - 1)], np.nan)
        near = has[:, 0] & (d[:, 0] < 2.0)                       # right on a solved point: just use it
        ok = near | (has.sum(1) >= 3)
        with np.errstate(all="ignore"):
            mid = np.nanmedian(np.where(ok[:, None], zz, 1.0), axis=1)
            off = np.nanmax(np.abs(np.where(ok[:, None], zz, 1.0) - mid[:, None]), axis=1) / mid
        ok &= near | (off < rough)
        w = np.where(has, 1.0 / (np.where(has, d, 1.0) + 1.0), 0.0)
        depth = np.where(near, zz[:, 0], np.nansum(np.where(has, zz, 0) * w, axis=1) / np.maximum(w.sum(1), 1e-12))
        n = undistort_points(cam, px)
        Xc = np.c_[n, np.ones(len(n))] * np.nan_to_num(depth)[:, None]
        R = cv2.Rodrigues(np.asarray(v.rvec, np.float64))[0]
        out = (Xc - np.asarray(v.tvec).reshape(1, 3)) @ R
        return out, ok


def _spots(px, size) -> np.ndarray:
    """One id per small patch of the photo: ten matches on one spot are one piece of evidence."""
    g = np.floor(px / size).astype(np.int64)
    return g[:, 0] * 100003 + g[:, 1]


def pose_from_points(X: np.ndarray, n: np.ndarray, thr: float, iterations: int = 10000, confidence: float = 0.9999):
    """Camera from 3D points and their (undistorted, unit-focal) image positions, by RANSAC.
    Returns (rvec, tvec, inlier indices, the solver's own position) or None.

    OpenCV finds the right inliers with its P3P solvers, but the position it then hands back is
    worked out again from all of them by another solver, and on flat or box-like objects that one can be
    plain wrong (612 of 665 points agreed, 10 fitted the returned camera). So the position is
    solved here from the inliers, and the one that most points really fit is kept.

    The solver's own position comes back too: where both hold, the points pin the camera down well."""
    ok, rvec, tvec, inl = cv2.solvePnPRansac(X, n, np.eye(3), None, iterationsCount=iterations,
                                             reprojectionError=thr, confidence=confidence, flags=cv2.SOLVEPNP_AP3P)
    if not ok or inl is None or len(inl) < 4:
        return None
    inl = inl.ravel()

    def fits(r, t):
        Y = X @ cv2.Rodrigues(r)[0].T + np.asarray(t).reshape(1, 3)
        z = Y[:, 2]
        if not np.all(np.isfinite(Y)):
            return 0
        return int(((z > 0) & (np.linalg.norm(Y[:, :2] / np.where(z > 0, z, 1.0)[:, None] - n, axis=1) < thr)).sum())
    found = [(rvec, tvec)]
    try:
        good, r, t = cv2.solvePnP(X[inl], n[inl], np.eye(3), None, flags=cv2.SOLVEPNP_SQPNP)
        if good:
            found.append((r, t))
    except cv2.error:
        pass
    own = found[0]
    for k, (r, t) in enumerate(list(found)):
        try:
            found.append(cv2.solvePnPRefineLM(X[inl], n[inl], np.eye(3), None, r.copy(), t.copy()))
            if k == 0:
                own = found[-1]
        except cv2.error:
            pass
    rvec, tvec = max(found, key=lambda q: fits(*q))
    return rvec, tvec, inl, own


def place_pooled(cam, px: np.ndarray, X: np.ndarray, thr: float, seed: int = 1):
    """Camera from 2D-3D matches pooled over many photos. Returns (rvec, tvec, fits) or None."""
    from .rescue import cells, pose_is_real
    from .sfm import project, undistort_points
    if len(px) < 12:
        return None
    n = undistort_points(cam, px)
    cv2.setRNGSeed(seed)
    try:
        got = pose_from_points(X, n, thr / cam.f, 30000, 0.99999)
        if got is None or len(got[2]) < 10:
            return None
        # with few true matches the solver's own position must hold as well: see register_next
        clear = len(got[2]) >= 0.5 * len(px)
        rvec, tvec = got[:2] if clear else got[3]
        for _ in range(3):
            p, z = project(cam, rvec, tvec, X)
            fit = (z > 0) & (np.linalg.norm(p - px, axis=1) < thr)
            if fit.sum() < 10:
                return None
            rvec, tvec = cv2.solvePnPRefineLM(X[fit], n[fit], np.eye(3), None, rvec, tvec)
    except cv2.error:
        return None
    p, z = project(cam, rvec, tvec, X)
    fit = (z > 0) & (np.linalg.norm(p - px, axis=1) < thr)
    spot = _spots(px, thr)
    n_all, n_fit = len(np.unique(spot)), len(np.unique(spot[fit]))
    if not pose_is_real(n_all, n_fit, thr, cam.width, cam.height) or cells(px[fit], cam.width, cam.height) < 6:
        return None
    return rvec.reshape(3), tvec.reshape(3), fit


def similarity(P: np.ndarray, Q: np.ndarray):
    """s, R, t with Q ~ s R P + t (Umeyama). Works on batches: P, Q are (..., n, 3)."""
    mp, mq = P.mean(-2, keepdims=True), Q.mean(-2, keepdims=True)
    A, B = P - mp, Q - mq
    U, S, Vt = np.linalg.svd(np.swapaxes(B, -1, -2) @ A)
    d = np.sign(np.linalg.det(U) * np.linalg.det(Vt))
    D = np.ones(S.shape); D[..., 2] = d
    R = (U * D[..., None, :]) @ Vt
    s = (S * D).sum(-1) / np.maximum((A ** 2).sum((-1, -2)), 1e-18)
    t = mq[..., 0, :] - s[..., None] * (R @ np.swapaxes(mp, -1, -2))[..., 0]
    return s, R, t


def move_camera(rvec, tvec, s, R, t):
    """The same camera after its world moved by X -> s R X + t."""
    Rc = cv2.Rodrigues(np.asarray(rvec, np.float64))[0] @ R.T
    return cv2.Rodrigues(Rc)[0].reshape(3), s * np.asarray(tvec, np.float64).reshape(3) - Rc @ t


def fit_parts(cams, views_a, views_b, links, Xa, Xb, hints=None, thr_rel: float = 0.006, rounds: int = 120000, seed: int = 0,
              refuted=None):
    """The one move, turn and scale that puts part B onto part A.

    links: (photo in A, photo in B, pixels in A, pixels in B) per pair; Xa, Xb: their surface
    positions, NaN where unknown. Every fit is scored by where A's positions land in B's photos
    and the other way round, over all pairs together. Returns (s, R, t, report) or None."""
    from .rescue import log10_nfa
    from .sfm import project
    pa = np.concatenate([l[2] for l in links]); pb = np.concatenate([l[3] for l in links])
    ia = np.concatenate([np.full(len(l[2]), l[0]) for l in links])
    ib = np.concatenate([np.full(len(l[2]), l[1]) for l in links])
    Xa, Xb = np.concatenate(Xa), np.concatenate(Xb)
    both = np.flatnonzero(np.isfinite(Xa).all(1) & np.isfinite(Xb).all(1))
    if len(both) < 12:
        return None
    A, B = Xa[both], Xb[both]
    # matches that agree within their own pair are right far more often: draw most triples from them
    sure = np.flatnonzero(np.concatenate(hints)[both]) if hints is not None else np.zeros(0, np.int64)
    size = np.median(np.linalg.norm(A - np.median(A, 0), axis=1)) + 1e-12
    mid = np.median(A, 0)
    Af, Bf = (A - mid).astype(np.float32), B.astype(np.float32)
    rng = np.random.default_rng(seed)
    best: List[Tuple[int, tuple]] = []

    def tried(pick):
        """The three best positions out of 2,000 triples: [(points that land, (scale, R, t))]."""
        P, Q = B[pick], A[pick]
        # triples that are too small, or whose sides don't scale alike, can't be right: skip early
        dp = np.linalg.norm(P - P[:, [1, 2, 0]], axis=2); dq = np.linalg.norm(Q - Q[:, [1, 2, 0]], axis=2)
        ratio = dq / np.maximum(dp, 1e-12)
        ok = (dq.min(1) > 0.25 * size) & (ratio.max(1) < 1.15 * ratio.min(1))
        if not ok.any():
            return []
        s, R, t = similarity(P[ok], Q[ok])
        n = np.zeros(len(s), np.int64)
        for c in range(0, len(s), 32):                       # a few at a time: all at once takes gigabytes
            e = np.matmul(Bf, np.swapaxes(s[c:c + 32, None, None] * R[c:c + 32], 1, 2).astype(np.float32))
            e += (t[c:c + 32, None] - mid).astype(np.float32)
            e -= Af
            n[c:c + 32] = (np.einsum("kni,kni->kn", e, e) < (0.06 * size) ** 2).sum(1)
        return [(int(n[k]), (float(s[k]), R[k], t[k])) for k in np.argsort(-n)[:3]]
    # drawn one after the other, worked out side by side, kept in the order drawn
    picks = [sure[rng.integers(0, len(sure), (2000, 3))] if turn % 4 and len(sure) >= 12 else
             rng.integers(0, len(A), (2000, 3)) for turn in range(max(1, rounds // 2000))]
    with ThreadPoolExecutor(max_workers=hw_profile.get_settings().aux_workers) as ex:
        for got in ex.map(tried, picks):
            best += got
    if not best:
        return None
    best.sort(key=lambda b: -b[0])

    def score(s, R, t):
        """Which matches agree, judged in pixels in both directions."""
        fit, seen = np.ones(len(pa), bool), np.zeros(len(pa), bool)
        Ri = R.T
        for src, dst_ids, dst_views, dst_px, fwd in ((Xa, ib, views_b, pb, False), (Xb, ia, views_a, pa, True)):
            known = np.isfinite(src).all(1)
            for vid in np.unique(dst_ids):
                sel = np.flatnonzero((dst_ids == vid) & known)
                if not len(sel):
                    continue
                X = s * src[sel] @ R.T + t if fwd else (src[sel] - t) @ Ri.T / s
                v = dst_views[int(vid)]; cam = cams[v.camera_id]
                p, z = project(cam, v.rvec, v.tvec, X)
                e = np.linalg.norm(p - dst_px[sel], axis=1)
                fit[sel] &= (z > 0) & (e < thr_rel * max(cam.width, cam.height))
                seen[sel] = True
        return fit & seen, seen

    def settle(s, R, t, steps):
        """Settle on the matches that agree."""
        for _ in range(steps):
            m = score(s, R, t)[0][both]
            if m.sum() < 8:
                break
            s, R, t = similarity(B[m], A[m])
            s = float(s)
        return s, R, t

    def count(fit):
        return len(np.unique(_spots(pb[fit], 12) + 1000003 * ib[fit])) if fit.any() else 0
    tries, kept = [], []
    for _, (s, R, t) in best:
        # near-copies of a position already looked at add nothing
        if any(np.trace(R @ Q.T) > 1 + 2 * math.cos(math.radians(6)) and 0.9 < s / q < 1.1 for q, Q in kept):
            continue
        kept.append((s, R))
        if len(kept) > 150:
            break
        s, R, t = settle(s, R, t, 2)
        tries.append((count(score(s, R, t)[0]), s, R, t))
    # two steps show which positions lead anywhere; only those are worth settling fully
    tries.sort(key=lambda x: -x[0])
    first, tries = tries[:30], []
    for _, s, R, t in first:
        s, R, t = settle(s, R, t, 4)
        fit, seen = score(s, R, t)
        tries.append((count(fit), s, R, t, fit, seen))
    if not tries:
        return None
    tries.sort(key=lambda x: -x[0])
    if refuted is not None:
        # positions where the photos would stand next to others that see something else are struck
        # out first: look-alike texture (ribs, weave, bricks) often gathers more matches than the truth
        open_, struck = [], 0
        for x in tries:
            if x[0] < 0.5 * (open_[0][0] if open_ else 0) or len(open_) >= 12:
                break
            if refuted(x[1], x[2], x[3]):
                struck += 1
            else:
                open_.append(x)
        if not open_:
            return None
        tries = open_
    k, s, R, t, fit, seen = tries[0]
    # how well does the best position do against the best one that is really different?
    rival = next((x for x in tries[1:] if np.trace(R @ x[2].T) < 1 + 2 * math.cos(math.radians(20))
                   or not 0.7 < s / x[1] < 1.4), None)
    second = rival[0] if rival else 0
    n = len(np.unique(_spots(pb[seen], 12) + 1000003 * ib[seen]))
    cam = cams[views_a[int(ia[0])].camera_id]
    p = math.pi * (thr_rel * max(cam.width, cam.height)) ** 2 / (0.15 * cam.width * cam.height)
    pairs = {}
    for a, b in zip(ia[fit].tolist(), ib[fit].tolist()):
        pairs[(a, b)] = pairs.get((a, b), 0) + 1
    good = [q for q, c in pairs.items() if c >= 4]
    report = dict(struck=struck if refuted is not None else 0, agree=k, second=second, rival=rival[1:4] if rival else None, fit=pairs, of=n, luck=log10_nfa(n, k, p, 3, 2), pairs=len(good),
                  photos=min(len({a for a, _ in good}), len({b for _, b in good})))
    return s, R, t, report
