"""
Bundle adjustment for big models: the same Levenberg-Marquardt with a Cauchy loss and
Schur complement as IncrementalSfM.bundle_adjust, but

  * the reduced camera system is a sparse matrix, solved by sparse factorisation
    (preconditioned conjugate gradients if that fails), not a dense 6N x 6N table;
  * points are chosen per photo, spread over the image, so every camera keeps its share
    under the observation budget;
  * a long track contributes a bounded, evenly spaced subset of its observations, which
    keeps the reduced system sparse.
"""
from __future__ import annotations

from itertools import chain
from typing import Optional

import cv2
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def flatten(tracks, placed: np.ndarray):
    """(track, view, keypoint) arrays of the observations by placed photos."""
    lens = np.fromiter((len(t.obs) for t in tracks), np.int64, len(tracks))
    tot = int(lens.sum())
    ti = np.repeat(np.arange(len(tracks), dtype=np.int64), lens)
    vid = np.fromiter(chain.from_iterable(t.obs for t in tracks), np.int64, tot)
    kp = np.fromiter(chain.from_iterable(t.obs.values() for t in tracks), np.int64, tot)
    ok = placed[vid]
    return ti[ok], vid[ok], kp[ok]


def thin_tracks(ti, limit: int) -> np.ndarray:
    """Mask keeping at most `limit` evenly spaced observations of each track (ti sorted)."""
    if not len(ti):
        return np.zeros(0, bool)
    start = np.flatnonzero(np.r_[True, ti[1:] != ti[:-1]])
    L = np.diff(np.r_[start, len(ti)])
    if L.max() <= limit:
        return np.ones(len(ti), bool)
    pos = np.arange(len(ti)) - np.repeat(start, L)
    Lr = np.repeat(L, L)
    # keep the positions where floor(pos*limit/L) steps up
    return (Lr <= limit) | (pos == 0) | ((pos * limit) // Lr != ((pos - 1) * limit) // Lr)


def choose_points(ti, vid, kp, views, cams, budget: int) -> np.ndarray:
    """Mask over tracks: each photo's quota, taken round-robin over a 6x6 grid, longer
    tracks first."""
    n_t = int(ti.max()) + 1 if len(ti) else 0
    if len(ti) <= budget:
        return np.ones(n_t, bool)
    length = np.bincount(ti, minlength=n_t)
    order = np.argsort(vid, kind="stable")
    sv = vid[order]
    cut = np.flatnonzero(np.r_[True, sv[1:] != sv[:-1], True])
    quota = max(30, int(budget / max(1, len(cut) - 1)))
    keep = np.zeros(n_t, bool)
    for a, b in zip(cut[:-1], cut[1:]):
        o = order[a:b]
        v = views[int(sv[a])]
        cam = cams[v.camera_id]
        t = ti[o]
        if len(t) <= quota:
            keep[t] = True
            continue
        px = v.keypoints[kp[o]]
        cell = (np.clip((px[:, 0] * 6 / cam.width).astype(int), 0, 5) * 6
                + np.clip((px[:, 1] * 6 / cam.height).astype(int), 0, 5))
        srt = np.lexsort((t, -length[t], cell))
        c = cell[srt]
        first = np.flatnonzero(np.r_[True, c[1:] != c[:-1]])
        rank = np.arange(len(c)) - np.repeat(first, np.diff(np.r_[first, len(c)]))
        keep[t[srt[np.lexsort((-length[t[srt]], rank))[:quota]]]] = True
    return keep


def _rot(rvecs: np.ndarray) -> np.ndarray:
    return np.array([cv2.Rodrigues(r)[0] for r in rvecs]).reshape(-1, 3, 3)


def _solve(S, rhs):
    S = S.tocsc()
    try:
        x = spla.splu(S, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                      options=dict(SymmetricMode=True)).solve(rhs)
        if np.all(np.isfinite(x)):
            return x
    except RuntimeError:
        pass
    d = S.diagonal()
    M = spla.LinearOperator(S.shape, matvec=lambda r: r / np.where(d > 0, d, 1.0))
    x, _ = spla.cg(S, rhs, M=M, maxiter=500)
    return x


def sparse_bundle_adjust(cams, views, tracks, *, free_ids, fixed_ids=(), scale_view: Optional[int] = None,
                         refine_intrinsics=True, iters=20, tol=1e-3, delta=3.0, budget=300_000,
                         track_limit=10, family=None):
    """Refine in place. Returns (rms after, tracks left out of the refinement)."""
    placed = np.fromiter((v.rvec is not None for v in views), bool, len(views))
    pts = [t for t in tracks if t.xyz is not None]
    if not pts:
        return 0.0, []
    ti, vid, kp = flatten(pts, placed)
    cnt = np.bincount(ti, minlength=len(pts))
    ok = cnt[ti] >= 2
    ti, vid, kp = ti[ok], vid[ok], kp[ok]
    if not len(ti):
        return 0.0, []
    m_ = thin_tracks(ti, track_limit)
    ti, vid, kp = ti[m_], vid[m_], kp[m_]
    chosen = choose_points(ti, vid, kp, views, cams, budget)
    rest = []
    if not chosen.all():
        rest = [t for k, t in enumerate(pts) if cnt[k] >= 2 and not chosen[k]]
        m_ = chosen[ti]
        ti, vid, kp = ti[m_], vid[m_], kp[m_]

    # sort by photo
    o = np.argsort(vid, kind="stable")
    ti, vid, kp = ti[o], vid[o], kp[o]
    used_t, P_i = np.unique(ti, return_inverse=True)
    used_v, V_i = np.unique(vid, return_inverse=True)
    npt, nvw, m = len(used_t), len(used_v), len(ti)
    bounds = np.r_[np.flatnonzero(np.r_[True, V_i[1:] != V_i[:-1]]), m]
    obs = np.concatenate([views[int(v)].keypoints[kp[a:b]] for v, a, b in zip(used_v, bounds[:-1], bounds[1:])]).astype(np.float64)

    free_set = set(free_ids) - set(fixed_ids)
    is_free = np.array([int(v) in free_set for v in used_v])
    fcol = np.where(is_free, np.cumsum(is_free) - 1, -1)
    nf = int(is_free.sum())

    pose = np.array([np.r_[views[int(v)].rvec, views[int(v)].tvec] for v in used_v], np.float64)
    X = np.array([pts[int(k)].xyz for k in used_t], np.float64)

    cam_of = [views[int(v)].camera_id for v in used_v]
    cids = sorted(set(cam_of))
    cnum = {c: k for k, c in enumerate(cids)}
    C_v = np.array([cnum[c] for c in cam_of])
    intr = np.array([[cams[c].f, cams[c].k, cams[c].k2] for c in cids], np.float64)
    cxy = np.array([[cams[c].cx, cams[c].cy] for c in cids], np.float64)
    nc = len(cids) if refine_intrinsics else 0
    n_cam = 6 * nf + 3 * nc

    freeze_k2 = True
    if nc and npt > 3:
        Q = X[::max(1, npt // 20000)]
        ev = np.sort(np.linalg.eigvalsh(np.cov((Q - Q.mean(0)).T)))[::-1]
        freeze_k2 = bool(ev[2] < (0.25 ** 2) * ev[1])
        if all(abs(cams[c].k) < 0.03 and abs(cams[c].k2) < 1e-6 for c in cids):
            freeze_k2 = True

    C_o = C_v[V_i]
    nobs_c = np.bincount(C_o, minlength=len(cids))
    pri = []
    for k, c in enumerate(cids if nc else []):
        col, cam = 6 * nf + 3 * k, cams[c]
        if cam.f_prior:
            pri.append((col, cam.f_prior, np.sqrt(max(nobs_c[k], 1)) / (0.2 * cam.f_prior)))
        elif nc >= 3 and family is not None:
            f0, soft = family[0] * max(cam.width, cam.height), np.sqrt(nobs_c[k] + 100.0)
            pri += [(col, f0, soft / (0.15 * f0)), (col + 1, family[1], soft / 0.15), (col + 2, family[2], soft / 0.15)]
    pri_c = np.array([p[0] for p in pri], np.int64)
    pri_0 = np.array([p[1] for p in pri]); pri_w = np.array([p[2] for p in pri])

    s_row = None
    if scale_view is not None and scale_view in free_set:
        hit = np.flatnonzero(used_v == scale_view)
        if len(hit):
            s_row, s0 = int(hit[0]), float(np.linalg.norm(pose[hit[0], 3:]))

    def residual(pose, intr, X):
        R = _rot(pose[:, :3])
        Xc = np.einsum("nij,nj->ni", R[V_i], X[P_i]) + pose[V_i, 3:]
        z = np.where(np.abs(Xc[:, 2]) < 1e-12, 1e-12, Xc[:, 2])
        u, w = Xc[:, 0] / z, Xc[:, 1] / z
        r2 = u * u + w * w
        f, k1, k2 = intr[C_o, 0], intr[C_o, 1], intr[C_o, 2]
        d = 1 + k1 * r2 + k2 * r2 * r2
        return np.c_[f * u * d + cxy[C_o, 0], f * w * d + cxy[C_o, 1]] - obs

    def cost_of(res, pose, intr):
        q = (res * res).sum(1) / (delta * delta)
        c = float(delta * delta * np.log1p(q).sum())
        if len(pri_c):
            c += float(((pri_w * (intr.ravel()[pri_c - 6 * nf] - pri_0)) ** 2).sum())
        if s_row is not None:
            c += (100.0 * (np.linalg.norm(pose[s_row, 3:]) - s0)) ** 2
        return 1.0 / (1.0 + q), c

    def jacobians(pose, intr, X):
        Jv = np.zeros((m, 2, 6)); Jc = np.zeros((m, 2, 3)) if nc else None; Jp = np.zeros((m, 2, 3))
        for r in range(nvw):
            a, b = bounds[r], bounds[r + 1]
            f, k1, k2 = intr[C_v[r]]
            K = np.array([[f, 0, cxy[C_v[r], 0]], [0, f, cxy[C_v[r], 1]], [0, 0, 1]])
            _, J = cv2.projectPoints(X[P_i[a:b]], pose[r, :3], pose[r, 3:], K, np.array([k1, k2, 0, 0, 0.0]))
            J = J.reshape(b - a, 2, -1)
            if is_free[r]:
                Jv[a:b] = J[:, :, :6]
            if nc:
                Jc[a:b, :, 0] = J[:, :, 6] + J[:, :, 7]
                Jc[a:b, :, 1] = J[:, :, 10]
                if not freeze_k2:
                    Jc[a:b, :, 2] = J[:, :, 11]
            Jp[a:b] = J[:, :, 3:6] @ cv2.Rodrigues(pose[r, :3])[0]
        return Jv, Jc, Jp

    # sparsity pattern of E (camera params x point params)
    fo = np.flatnonzero(is_free[V_i])
    rows_f = (6 * fcol[V_i[fo]])[:, None, None] + np.arange(6)[None, :, None]
    cols_f = (3 * P_i[fo])[:, None, None] + np.arange(3)[None, None, :]
    E_r = [np.broadcast_to(rows_f, (len(fo), 6, 3)).ravel()]
    E_c = [np.broadcast_to(cols_f, (len(fo), 6, 3)).ravel()]
    if nc:
        E_r.append(np.broadcast_to((6 * nf + 3 * C_o)[:, None, None] + np.arange(3)[None, :, None], (m, 3, 3)).ravel())
        E_c.append(np.broadcast_to((3 * P_i)[:, None, None] + np.arange(3)[None, None, :], (m, 3, 3)).ravel())
    E_r, E_c = np.concatenate(E_r), np.concatenate(E_c)
    p9 = (P_i[:, None] * 9 + np.arange(9)).ravel()
    p3 = (P_i[:, None] * 3 + np.arange(3)).ravel()
    eye = np.eye(3)
    V_c = (np.arange(npt)[:, None, None] * 3 + np.arange(3)[None, None, :] + np.zeros((1, 3, 1), np.int64)).ravel()
    free_rows = np.flatnonzero(is_free)

    res = residual(pose, intr, X)
    w, cost = cost_of(res, pose, intr)
    lam, fresh = 1e-3, True
    for _ in range(max(3, iters)):
        if fresh:
            Jv, Jc, Jp = jacobians(pose, intr, X)
            wJpT = (Jp * w[:, None, None]).transpose(0, 2, 1)
            V = np.bincount(p9, (wJpT @ Jp).ravel(), npt * 9).reshape(npt, 3, 3)
            gp = np.bincount(p3, (wJpT @ res[:, :, None]).ravel(), npt * 3).reshape(npt, 3)
            gc = np.zeros(n_cam)
            Ur, Uc, Ud, Ed = [], [], [], []
            wJvT = (Jv * w[:, None, None]).transpose(0, 2, 1)
            for r in free_rows:
                a, b = bounds[r], bounds[r + 1]
                A = wJvT[a:b].transpose(1, 0, 2).reshape(6, -1)
                blk = A @ Jv[a:b].transpose(2, 0, 1).reshape(6, -1).T
                c0 = 6 * fcol[r]
                gc[c0:c0 + 6] = A @ res[a:b].ravel()
                ii = c0 + np.arange(6)
                Ur.append(np.repeat(ii, 6)); Uc.append(np.tile(ii, 6)); Ud.append(blk.ravel())
                if nc:
                    cc = 6 * nf + 3 * C_v[r] + np.arange(3)
                    x = (A @ Jc[a:b].transpose(2, 0, 1).reshape(3, -1).T)
                    Ur += [np.repeat(ii, 3), np.tile(cc, 6)]; Uc += [np.tile(cc, 6), np.repeat(ii, 3)]
                    Ud += [x.ravel(), x.ravel()]
            Ed.append((wJvT[fo] @ Jp[fo]).ravel())
            if nc:
                wJcT = (Jc * w[:, None, None]).transpose(0, 2, 1)
                Ed.append((wJcT @ Jp).ravel())
                for k in range(nc):
                    sel = np.flatnonzero(C_o == k)
                    A = wJcT[sel].transpose(1, 0, 2).reshape(3, -1)
                    cc = 6 * nf + 3 * k + np.arange(3)
                    gc[cc] = A @ res[sel].ravel()
                    Ur.append(np.repeat(cc, 3)); Uc.append(np.tile(cc, 3))
                    Ud.append((A @ Jc[sel].transpose(2, 0, 1).reshape(3, -1).T).ravel())
                if len(pri_c):
                    gc[pri_c] += pri_w ** 2 * (intr.ravel()[pri_c - 6 * nf] - pri_0)
                    Ur.append(pri_c); Uc.append(pri_c); Ud.append(pri_w ** 2)
            if s_row is not None:
                tv = pose[s_row, 3:]; nrm = np.linalg.norm(tv) + 1e-12
                j = 100.0 * tv / nrm
                cc = 6 * fcol[s_row] + 3 + np.arange(3)
                gc[cc] += j * 100.0 * (nrm - s0)
                Ur.append(np.repeat(cc, 3)); Uc.append(np.tile(cc, 3)); Ud.append(np.outer(j, j).ravel())
            if n_cam:
                cat = lambda L, dt: np.concatenate(L) if L else np.zeros(0, dt)
                U = sp.csr_matrix((cat(Ud, float), (cat(Ur, np.int64), cat(Uc, np.int64))), shape=(n_cam, n_cam))
                E = sp.csr_matrix((np.concatenate(Ed), (E_r, E_c)), shape=(n_cam, 3 * npt))
                ET = E.T.tocsr()
            fresh = False
        Vinv = np.linalg.inv(V + lam * (np.einsum("pii->pi", V)[:, :, None] * eye + 1e-9 * eye))
        if n_cam:
            Vs = sp.csr_matrix((Vinv.ravel(), V_c, np.arange(0, 9 * npt + 1, 3)), shape=(3 * npt, 3 * npt))
            Y = (E @ Vs).tocsr()
            dg = U.diagonal()
            damp = lam * (dg + 1e-9) + 1e-12
            if nc and freeze_k2:
                damp[6 * nf + 3 * np.arange(nc) + 2] += 1.0
            S = U + sp.diags(damp) - Y @ ET
            dc = _solve(S, -gc + Y @ gp.ravel())
            dp = -(Vinv @ (gp + (ET @ dc).reshape(npt, 3))[:, :, None])[:, :, 0]
        else:
            dc = np.zeros(0)
            dp = -(Vinv @ gp[:, :, None])[:, :, 0]
        pose2 = pose.copy(); pose2[free_rows] += dc[:6 * nf].reshape(nf, 6)
        intr2 = intr + dc[6 * nf:].reshape(nc, 3) if nc else intr
        X2 = X + dp
        res2 = residual(pose2, intr2, X2)
        w2, cost2 = cost_of(res2, pose2, intr2)
        if np.isfinite(cost2) and cost2 < cost:
            rel = (cost - cost2) / max(cost, 1e-12)
            pose, intr, X, res, w, cost = pose2, intr2, X2, res2, w2, cost2
            lam, fresh = max(lam / 3, 1e-9), True
            if rel < tol:
                break
        else:
            lam *= 5
            if lam > 1e8:
                break

    for r in free_rows:
        v = views[int(used_v[r])]
        v.rvec, v.tvec = pose[r, :3].copy(), pose[r, 3:].copy()
    for k, c in enumerate(cids if nc else []):
        f, k1, k2 = intr[k]
        if 0.3 * cams[c].f < f < 3 * cams[c].f and abs(k1) < 0.5 and abs(k2) < 0.5:
            cams[c].f, cams[c].k, cams[c].k2 = float(f), float(k1), float(k2)
    for k, t in enumerate(used_t.tolist()):
        pts[t].xyz = X[k].copy()
    return float(np.sqrt(np.mean(res ** 2))), rest
