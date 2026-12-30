"""
Dense cloud: turn an aligned capture into a point cloud that already looks
like the object (OpenMVS / RealityScan "dense point cloud" style), on the CPU
with no AI.

For every placed photo we pick its best stereo partner (shares many points,
5–25° apart), rectify the pair, run semi-global matching (OpenCV SGBM) with a
disparity range taken from the sparse points, and lift the depth to 3D. All
pairs are fused in a voxel grid that keeps only surfaces seen consistently
by at least two pairs, averaging position and colour — noise and floaters
drop out, the object stays.

The result can be exported as a PLY to look at, and added to the COLMAP
points3D so Brush starts training from a much richer, object-shaped cloud.
"""
from __future__ import annotations

import os
import shutil
import sys
import threading

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from . import ignore
from .sfm import Reconstruction, View, camera_center


@dataclass
class DenseCloud:
    points: np.ndarray        # (N, 3) float32
    colors: np.ndarray        # (N, 3) uint8
    support: np.ndarray       # (N,) how many stereo pairs saw it
    pairs_used: int
    normals: Optional[np.ndarray] = None   # (N, 3) float32 surface normals, when known

    def __len__(self):
        return len(self.points)


def _pose(v: View) -> Tuple[np.ndarray, np.ndarray]:
    R, _ = cv2.Rodrigues(v.rvec)
    return R, v.tvec.reshape(3).astype(np.float64)


def _shared_points(rec: Reconstruction) -> Dict[Tuple[int, int], List[np.ndarray]]:
    shared: Dict[Tuple[int, int], List[np.ndarray]] = {}
    for t in rec.points:
        regs = [v for v in t.obs if rec.views[v].registered]
        for a in range(len(regs)):
            for b in range(a + 1, len(regs)):
                key = (min(regs[a], regs[b]), max(regs[a], regs[b]))
                shared.setdefault(key, []).append(t.xyz)
    return shared


def choose_pairs(rec: Reconstruction, per_image: int = 3, min_angle: float = 4.0, max_angle: float = 32.0,
                 min_shared: int = 40) -> List[Tuple[int, int]]:
    """Best stereo partners per image: many shared points and a useful baseline angle."""
    shared = _shared_points(rec)
    centers = {v.id: camera_center(v) for v in rec.registered_views}
    scored: Dict[int, List[Tuple[float, int]]] = {}
    for (a, b), pts in shared.items():
        if len(pts) < min_shared:
            continue
        P = np.array(pts)
        ra, rb = P - centers[a], P - centers[b]
        cos = np.sum(ra * rb, 1) / (np.linalg.norm(ra, axis=1) * np.linalg.norm(rb, axis=1) + 1e-12)
        ang = math.degrees(float(np.median(np.arccos(np.clip(cos, -1, 1)))))
        if not (min_angle <= ang <= max_angle):
            continue
        # prefer ~12° and many shared points
        score = len(pts) * math.exp(-((ang - 12.0) / 10.0) ** 2)
        scored.setdefault(a, []).append((score, b))
        scored.setdefault(b, []).append((score, a))
    pairs = set()
    for a, lst in scored.items():
        for _, b in sorted(lst, reverse=True)[:per_image]:
            pairs.add((min(a, b), max(a, b)))
    return sorted(pairs)


def _stereo_pair(rec: Reconstruction, ia: int, ib: int, max_side: int, step: int):
    """Rectify + SGBM one pair. Returns world points, colours (or None)."""
    va, vb = rec.views[ia], rec.views[ib]
    ca, cb = rec.cameras[va.camera_id], rec.cameras[vb.camera_id]
    if (ca.width, ca.height) != (cb.width, cb.height):
        return None
    w, h = ca.width, ca.height
    s = min(1.0, max_side / max(w, h))
    size = (int(round(w * s)), int(round(h * s)))

    def K(c):
        return np.array([[c.f * s, 0, c.cx * s], [0, c.f * s, c.cy * s], [0, 0, 1]], np.float64)
    Ka, Kb = K(ca), K(cb)
    Da, Db = np.array([ca.k, ca.k2, 0, 0, 0.0]), np.array([cb.k, cb.k2, 0, 0, 0.0])
    Ra, ta = _pose(va)
    Rb, tb = _pose(vb)
    R = Rb @ Ra.T
    T = (tb - R @ ta).reshape(3, 1)
    # alpha=1 keeps the whole frame: alpha=0 cropped converging pairs to their
    # centre and lost the outer parts of the scene (black borders are masked below)
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(Ka, Da, Kb, Db, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=1)
    if abs(P2[1, 3]) > abs(P2[0, 3]):
        return "vertical"                          # vertical stereo: let the caller try another order/partner
    if P2[0, 3] > 0:
        return "swap"                              # partner is on the left — run the pair the other way round
    ia_img = cv2.imread(va.path, cv2.IMREAD_COLOR)
    ib_img = cv2.imread(vb.path, cv2.IMREAD_COLOR)
    if ia_img is None or ib_img is None:
        return None
    if s < 1:
        ia_img = cv2.resize(ia_img, size, interpolation=cv2.INTER_AREA)
        ib_img = cv2.resize(ib_img, size, interpolation=cv2.INTER_AREA)
    m1 = cv2.initUndistortRectifyMap(Ka, Da, R1, P1, size, cv2.CV_32FC1)
    m2 = cv2.initUndistortRectifyMap(Kb, Db, R2, P2, size, cv2.CV_32FC1)
    L = cv2.remap(ia_img, m1[0], m1[1], cv2.INTER_LINEAR)
    Rimg = cv2.remap(ib_img, m2[0], m2[1], cv2.INTER_LINEAR)

    # disparity range from the sparse points this view sees
    f, B = P1[0, 0], abs(P2[0, 3] / P2[0, 0])
    pts = np.array([t.xyz for t in rec.points if ia in t.obs])
    if len(pts) < 20:
        return None
    Xc = (pts @ Ra.T + ta) @ R1.T                 # rectified camera-1 frame
    z = Xc[:, 2]
    z = z[z > 1e-6]
    if len(z) < 20:
        return None
    zlo, zhi = np.percentile(z, 2) / 1.35, np.percentile(z, 98) * 1.35
    dmin, dmax = f * B / zhi, f * B / zlo
    W = size[0]
    # Strongly converging pairs (close orbits) can need a disparity range
    # wider than the photo itself after rectification: SGBM can't do that
    # (OpenCV computes a nonsense buffer size and fails) — skip such a pair.
    if not (np.isfinite(dmin) and np.isfinite(dmax)) or dmin > 0.8 * W or dmax < -0.8 * W:
        return None
    min_disp = int(math.floor(dmin)) - 2
    num = int(math.ceil((dmax - min_disp + 2) / 16.0)) * 16
    num = max(16, min(num, 16 * 40))
    min_disp = max(min_disp, -W // 2)
    while num > 16 and min_disp + num > 0.9 * W:
        num -= 16
    if min_disp + num > 0.9 * W:
        return None
    bs = 5
    sgbm = cv2.StereoSGBM_create(minDisparity=min_disp, numDisparities=num, blockSize=bs,
                                 P1=8 * 3 * bs * bs, P2=32 * 3 * bs * bs, disp12MaxDiff=1,
                                 uniquenessRatio=12, speckleWindowSize=80, speckleRange=2,
                                 mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    gl, gr = cv2.cvtColor(L, cv2.COLOR_BGR2GRAY), cv2.cvtColor(Rimg, cv2.COLOR_BGR2GRAY)
    disp = sgbm.compute(gl, gr).astype(np.float32) / 16.0
    valid = disp > (min_disp + 0.5)
    # rectification leaves black borders: ignore them
    valid &= (gl > 0) & (cv2.erode((gl > 0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    # low texture gives unreliable matches
    tex = cv2.Laplacian(gl, cv2.CV_32F, ksize=3)
    valid &= cv2.blur(np.abs(tex), (5, 5)) > 2.0
    xyz = cv2.reprojectImageTo3D(disp, Q)
    sub = np.zeros_like(valid); sub[::step, ::step] = True
    valid &= sub
    P = xyz[valid]
    C = L[valid][:, ::-1]                           # BGR → RGB
    zc = P[:, 2]
    keep = np.isfinite(P).all(1) & (zc > zlo) & (zc < zhi)
    P, C = P[keep], C[keep]
    # rectified cam1 → cam1 → world
    Xcam = P @ R1                                  # R1ᵀ applied to row vectors
    Xw = (Xcam - ta) @ Ra                          # Raᵀ (X − t)
    return Xw.astype(np.float32), C.astype(np.uint8)


# ───────────────────────────────────────────── plane-sweep multi-view stereo
def view_neighbours(rec: Reconstruction, per_image: int = 4, min_angle: float = 3.0, max_angle: float = 40.0,
                    min_shared: int = 25) -> Dict[int, List[int]]:
    """For every photo, the photos that best see the same surface from a
    useful angle (many shared points, ~5–40° apart)."""
    shared = _shared_points(rec)
    centers = {v.id: camera_center(v) for v in rec.registered_views}
    scored: Dict[int, List[Tuple[float, int]]] = {}
    for (a, b), pts in shared.items():
        if len(pts) < min_shared:
            continue
        P = np.array(pts)
        ra, rb = P - centers[a], P - centers[b]
        cos = np.sum(ra * rb, 1) / (np.linalg.norm(ra, axis=1) * np.linalg.norm(rb, axis=1) + 1e-12)
        ang = math.degrees(float(np.median(np.arccos(np.clip(cos, -1, 1)))))
        if not (min_angle <= ang <= max_angle):
            continue
        score = len(pts) * math.exp(-((ang - 12.0) / 12.0) ** 2)
        scored.setdefault(a, []).append((score, b))
        scored.setdefault(b, []).append((score, a))
    return {a: [b for _, b in sorted(lst, reverse=True)[:per_image]] for a, lst in scored.items()}


def _pinhole_gray(rec: Reconstruction, vid: int, s: float):
    """The photo undistorted to a pinhole camera at scale s: (gray float32, BGR, K)."""
    v = rec.views[vid]; c = rec.cameras[v.camera_id]
    img = cv2.imread(v.path, cv2.IMREAD_COLOR)
    if img is None:
        return None
    w, h = int(round(c.width * s)), int(round(c.height * s))
    K0 = np.array([[c.f, 0, c.cx], [0, c.f, c.cy], [0, 0, 1.0]])
    K = np.array([[c.f * s, 0, c.cx * s], [0, c.f * s, c.cy * s], [0, 0, 1.0]])
    mx, my = cv2.initUndistortRectifyMap(K0, np.array([c.k, c.k2, 0, 0, 0.0]), None, K, (w, h), cv2.CV_32FC1)
    und = cv2.remap(img, mx, my, cv2.INTER_AREA if s < 0.6 else cv2.INTER_LINEAR)
    return cv2.cvtColor(und, cv2.COLOR_BGR2GRAY).astype(np.float32), und, K


_KEEP_CACHE: dict = {}


def _keep_und(rec: Reconstruction, vid: int, s: float):
    """What you marked to leave out of this photo (a person walking past, a logo), undistorted
    like _pinhole_gray: float32 1 = use, 0 = ignore; None when nothing is left out."""
    v = rec.views[vid]; c = rec.cameras[v.camera_id]
    key = (v.path, c.width, c.height, round(c.f, 3), round(c.k, 6), round(c.k2, 6), round(s, 5))
    if key in _KEEP_CACHE:
        return _KEEP_CACHE[key]
    keep = ignore.load_keep(v.path, (c.width, c.height))
    out = None
    if keep is not None:
        w, h = int(round(c.width * s)), int(round(c.height * s))
        K0 = np.array([[c.f, 0, c.cx], [0, c.f, c.cy], [0, 0, 1.0]])
        K = np.array([[c.f * s, 0, c.cx * s], [0, c.f * s, c.cy * s], [0, 0, 1.0]])
        mx, my = cv2.initUndistortRectifyMap(K0, np.array([c.k, c.k2, 0, 0, 0.0]), None, K, (w, h), cv2.CV_32FC1)
        out = (cv2.remap(keep.astype(np.float32), mx, my, cv2.INTER_NEAREST) > 0.5).astype(np.float32)
    if len(_KEEP_CACHE) > 2000:
        _KEEP_CACHE.clear()
    _KEEP_CACHE[key] = out
    return out


def _plane_sweep(rec: Reconstruction, ref: int, srcs: List[int], max_side: int, step: int,
                 planes: int = 96, win: int = 7, min_ncc: float = 0.45, cache=None, fill: bool = True):
    """Depth for the reference photo by sweeping fronto-parallel planes and
    warping its neighbours onto it (no rectification, so any camera motion
    works — sideways, forward, rolled). Cost: windowed NCC, averaged over the
    best half of the neighbours (robust to occlusion). Returns world points
    and colours for confident pixels."""
    v = rec.views[ref]; c = rec.cameras[v.camera_id]
    s = min(1.0, max_side / max(c.width, c.height))
    get = (lambda i: cache[i]) if cache is not None else (lambda i: _pinhole_gray(rec, i, s))
    r = get(ref)
    if r is None:
        return None
    G, BGR, K = r
    h, w = G.shape
    Rr, tr = _pose(v)
    pts = np.array([t.xyz for t in rec.points if ref in t.obs])
    if len(pts) < 20:
        return None
    z = (pts @ Rr.T + tr)[:, 2]
    z = z[z > 1e-6]
    if len(z) < 20:
        return None
    zmin, zmax = np.percentile(z, 2) / 1.25, np.percentile(z, 98) * 1.25
    inv = np.linspace(1.0 / zmax, 1.0 / zmin, planes)                  # uniform in inverse depth
    box = lambda a: cv2.boxFilter(a, -1, (win, win), normalize=True, borderType=cv2.BORDER_REFLECT)
    mr = box(G); vr = box(G * G) - mr * mr
    texture = vr > 4.0                                                  # flat areas can't be matched
    Kinv = np.linalg.inv(K)
    S = []
    for sid in srcs:
        rs = get(sid)
        if rs is None:
            continue
        Rs, ts = _pose(rec.views[sid])
        R = Rs @ Rr.T; t = ts - R @ tr                                  # ref cam -> src cam
        S.append((rs[0], rs[2], R, t, _keep_und(rec, sid, rs[0].shape[1] / rec.cameras[rec.views[sid].camera_id].width)))
    if not S:
        return None
    cost = np.full((planes, h, w), -1.0, np.float32)
    n_rx = np.array([0.0, 0.0, 1.0])
    ones = np.ones((h, w), np.float32)
    for k, d_inv in enumerate(inv):
        d = 1.0 / d_inv
        nccs = []
        for Gs, Ks, R, t, Ms in S:
            H = Ks @ (R + np.outer(t, n_rx) / d) @ Kinv               # ref pixel -> src pixel (plane z = d)
            ws = cv2.warpPerspective(Gs, H, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            valid = cv2.warpPerspective(ones if Ms is None or Ms.shape != Gs.shape else Ms, H, (w, h),
                                        flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST,
                                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            ms = box(ws); vs = box(ws * ws) - ms * ms
            cov = box(G * ws) - mr * ms
            ncc = cov / np.sqrt(np.maximum(vr * vs, 1e-6))
            ncc[(valid < 0.5) | (vs < 1.0)] = -1.0
            nccs.append(ncc)
        A = np.stack(nccs)
        if len(A) > 2:                                                 # best half: occlusion-robust
            A = -np.sort(-A, axis=0)[: max(2, (len(A) + 1) // 2)]
        cost[k] = A.mean(0)
    best = np.argmax(cost, axis=0)
    yy, xx = np.mgrid[0:h, 0:w]
    cb = cost[best, yy, xx]
    bi = np.clip(best, 1, planes - 2)
    c0, c1, c2 = cost[bi - 1, yy, xx], cost[bi, yy, xx], cost[bi + 1, yy, xx]
    den = c0 - 2 * c1 + c2
    sub = np.divide(0.5 * (c0 - c2), den, out=np.zeros_like(den), where=np.abs(den) > 1e-6)
    sub = np.where(best == bi, np.clip(sub, -0.5, 0.5), 0.0)
    dstep = inv[1] - inv[0]
    dinv = inv[best] + sub * dstep
    ok = (cb > min_ncc) & texture & (best > 0) & (best < planes - 1)
    # a confident minimum is a peak, not a plateau
    ok &= (c1 - 0.5 * (c0 + c2)) > 0.01
    filled = np.zeros_like(ok)
    if fill:
        dinv, filled = _fill_plain(dinv, ok, G, texture, S, K, Kinv, inv[0], inv[-1])
        ok = ok | filled
    keep_ref = _keep_und(rec, ref, w / c.width)
    if keep_ref is not None and keep_ref.shape == ok.shape:
        ok &= keep_ref > 0.5                                           # left out: no depth there
    sel = np.zeros_like(ok); sel[::step, ::step] = True
    ok &= sel
    if ok.sum() < 50:
        return None
    zz = 1.0 / dinv[ok]
    pix = np.stack([xx[ok], yy[ok], np.ones(int(ok.sum()))], 1).astype(np.float64)
    Xc = (pix @ Kinv.T) * zz[:, None]
    Xw = (Xc - tr) @ Rr
    C = BGR[ok][:, ::-1]
    return Xw.astype(np.float32), C.astype(np.uint8), filled[ok]


def _sample(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Bilinear samples at many points (OpenCV maps must stay under 32767 per side)."""
    n = len(u)
    if not n:
        return np.zeros(0, np.float32)
    W = 4096; H = (n + W - 1) // W
    mu = np.full(H * W, -1, np.float32); mv = np.full(H * W, -1, np.float32)
    mu[:n] = u; mv[:n] = v
    return cv2.remap(img, mu.reshape(H, W), mv.reshape(H, W), cv2.INTER_LINEAR).ravel()[:n]


def _fill_plain(dinv: np.ndarray, ok: np.ndarray, G: np.ndarray, texture: np.ndarray, S, K: np.ndarray,
                Kinv: np.ndarray, dmin: float, dmax: float, max_area: float = 0.15, iters: int = 250,
                sigma: float = 6.0, max_diff: float = 10.0):
    """Fill plain, featureless holes in a depth map (black fabric, painted
    walls, flat colour) — places where no window can be matched.

    Only holes that are enclosed (don't touch the photo border), not too big
    and featureless are filled. Inverse depth is spread from the confident
    pixels around the hole by colour-aware diffusion: across a flat surface
    1/depth changes linearly in the image, and diffusion reproduces exactly
    that, while a colour edge (object outline) stops it. Every filled pixel
    must then look the same (local mean brightness) in at least two
    neighbouring photos at that depth; multi-view fusion checks it again."""
    h, w = ok.shape
    hole = (~ok) & (~texture)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(hole.astype(np.uint8), connectivity=4)
    if n <= 1:
        return dinv, np.zeros_like(ok)
    x0, y0, ww, hh, area = stats[:, 0], stats[:, 1], stats[:, 2], stats[:, 3], stats[:, 4]
    inner = (x0 > 0) & (y0 > 0) & (x0 + ww < w) & (y0 + hh < h) & (area <= max_area * h * w) & (area >= 9)
    inner[0] = False
    fillable = inner[lab]
    if not fillable.any():
        return dinv, np.zeros_like(ok)
    # start from a smooth guess, then colour-aware Jacobi diffusion with the good pixels held fixed
    D = np.where(ok, dinv, 0).astype(np.float32)
    init = cv2.inpaint(D, (~ok).astype(np.uint8), 5, cv2.INPAINT_NS)
    D = np.where(ok, dinv, init).astype(np.float32)
    Gs = cv2.GaussianBlur(G, (5, 5), 0)
    def wgt(a, b):
        return np.exp(-((a - b) / sigma) ** 2).astype(np.float32)
    wl = np.zeros((h, w), np.float32); wr = np.zeros_like(wl); wu = np.zeros_like(wl); wd = np.zeros_like(wl)
    wl[:, 1:] = wgt(Gs[:, 1:], Gs[:, :-1]); wr[:, :-1] = wgt(Gs[:, :-1], Gs[:, 1:])
    wu[1:, :] = wgt(Gs[1:, :], Gs[:-1, :]); wd[:-1, :] = wgt(Gs[:-1, :], Gs[1:, :])
    wsum = wl + wr + wu + wd + 1e-6
    upd = fillable
    for _ in range(iters):
        acc = np.zeros_like(D)
        acc[:, 1:] += wl[:, 1:] * D[:, :-1]; acc[:, :-1] += wr[:, :-1] * D[:, 1:]
        acc[1:, :] += wu[1:, :] * D[:-1, :]; acc[:-1, :] += wd[:-1, :] * D[1:, :]
        D = np.where(upd, acc / wsum, D)
    cand = fillable & (D >= dmin) & (D <= dmax)
    if not cand.any():
        return dinv, np.zeros_like(ok)
    # photometric check in the neighbouring photos (local mean brightness)
    ys, xs = np.nonzero(cand)
    z = 1.0 / D[ys, xs].astype(np.float64)
    Xr = (np.stack([xs, ys, np.ones_like(xs)], 1).astype(np.float64) @ Kinv.T) * z[:, None]
    box = lambda a: cv2.boxFilter(a, -1, (7, 7), normalize=True, borderType=cv2.BORDER_REFLECT)
    mref = box(G)[ys, xs]
    agree = np.zeros(len(ys), np.int32); seen = np.zeros(len(ys), np.int32)
    for Gs_, Ks, R, t, _ms in S:
        Xs = Xr @ R.T + t
        zs = Xs[:, 2]
        u = Ks[0, 0] * Xs[:, 0] / np.maximum(zs, 1e-6) + Ks[0, 2]
        v = Ks[1, 1] * Xs[:, 1] / np.maximum(zs, 1e-6) + Ks[1, 2]
        hs, ws = Gs_.shape
        inside = (zs > 1e-6) & (u >= 3) & (u < ws - 4) & (v >= 3) & (v < hs - 4)
        ms = box(Gs_)
        vals = _sample(ms, u, v)
        seen += inside
        agree += inside & (np.abs(vals - mref) < max_diff)
    good = (agree >= 2) & (agree >= 0.6 * np.maximum(seen, 1))
    filled = np.zeros_like(ok)
    filled[ys[good], xs[good]] = True
    out = dinv.copy()
    out[filled] = D[filled]
    return out, filled


# ───────────────────────────────────────────── multi-view depth fusion
@dataclass
class _DepthMap:
    view: int
    K: np.ndarray            # intrinsics at map resolution
    D: np.ndarray            # distortion
    R: np.ndarray
    t: np.ndarray
    depth: np.ndarray        # (h, w) float32, inf = empty
    xyz: np.ndarray          # (h, w, 3) float32 world point behind each pixel


_PROJ_FINISH = None          # compiled helper, False = unavailable, None = not tried yet
_PROJ_LOCK = threading.Lock()
_PROJ_MIN = 4096             # below this the ctypes call costs more than it saves


def _proj_cache_dirs() -> List[str]:
    """User-writable places for the compiled helper, best first."""
    dirs = []
    env = os.environ.get("ALIGNNER_CACHE_DIR", "").strip()
    if env:
        dirs.append(env)
    home = os.path.expanduser("~")
    if sys.platform.startswith("win"):
        base = os.environ.get("LOCALAPPDATA") or os.path.join(home, "AppData", "Local")
        dirs.append(os.path.join(base, "Alignner", "Cache"))
    elif sys.platform == "darwin":
        dirs.append(os.path.join(home, "Library", "Caches", "Alignner"))
    else:
        dirs.append(os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.join(home, ".cache"), "alignner"))
    try:
        import tempfile
        dirs.append(os.path.join(tempfile.gettempdir(), "alignner_native"))
    except Exception:
        pass
    return dirs


def _proj_compiler():
    """A GCC-style C compiler (gcc, clang, MinGW), or None. MSVC's cl uses other
    options and is not tried; without a usable compiler numpy does the work."""
    cands = [os.environ.get("CC", "").strip()] if os.environ.get("CC", "").strip() else []
    cands += ["cc", "gcc", "clang"]
    for c in cands:
        path = c if os.path.isabs(c) and os.path.exists(c) else shutil.which(c)
        if path and os.path.splitext(os.path.basename(path))[0].lower() not in ("cl", "clang-cl"):
            return path
    return None


def _proj_finish_lib():
    """Load (compiling once into a user cache folder if needed) the small C helper
    for the per-point part of _project. Returns None when it cannot be used;
    every failure (no compiler, compile error, read-only folders, unloadable
    library) silently falls back to the numpy projection."""
    global _PROJ_FINISH
    if _PROJ_FINISH is not None:
        return _PROJ_FINISH or None
    with _PROJ_LOCK:
        if _PROJ_FINISH is not None:
            return _PROJ_FINISH or None
        lib = None
        try:
            if os.environ.get("ALIGNNER_NO_NATIVE_PROJ", "").strip() not in ("", "0"):
                raise RuntimeError("disabled")
            import ctypes
            import hashlib
            import platform
            import subprocess
            src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_proj_finish.c")
            with open(src, "rb") as fh:
                digest = hashlib.sha1(fh.read() + platform.machine().encode() + sys.version.encode()).hexdigest()[:12]
            ext = ".dll" if sys.platform.startswith("win") else (".dylib" if sys.platform == "darwin" else ".so")
            name = f"proj_finish_{digest}{ext}"
            dirs = []
            for d in _proj_cache_dirs():
                try:
                    os.makedirs(d, exist_ok=True)
                    if os.access(d, os.W_OK):
                        dirs.append(d)
                except Exception:
                    pass
            cached = next((os.path.join(d, name) for d in dirs if os.path.exists(os.path.join(d, name))), None)
            if cached is None and dirs:
                cc = _proj_compiler()
                if cc:
                    out = os.path.join(dirs[0], name)
                    tmp = out + f".{os.getpid()}.tmp"
                    flags = ["-O2", "-shared", "-ffp-contract=off"]   # no fused multiply-add: keep numpy's rounding
                    if not sys.platform.startswith("win"):
                        flags.append("-fPIC")
                    kw = {}
                    if sys.platform.startswith("win"):
                        kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                    try:
                        r = subprocess.run([cc, *flags, "-o", tmp, src], timeout=120, stdin=subprocess.DEVNULL,
                                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw)
                        if r.returncode == 0 and os.path.exists(tmp):
                            os.replace(tmp, out)
                            cached = out
                    finally:
                        if os.path.exists(tmp):
                            try:
                                os.remove(tmp)
                            except Exception:
                                pass
            if cached is not None:
                try:
                    loaded = ctypes.CDLL(cached)
                    P = ctypes.POINTER(ctypes.c_double)
                    loaded.alignner_proj_finish.argtypes = [ctypes.c_longlong, P] + [ctypes.c_double] * 6 + [P, P]
                    loaded.alignner_proj_finish.restype = None
                    getattr(loaded, "alignner_proj_finish")
                    lib = loaded
                except Exception:
                    try:
                        os.remove(cached)          # broken cache entry: rebuild next time
                    except Exception:
                        pass
        except Exception:
            lib = None
        _PROJ_FINISH = lib if lib is not None else False
        return lib


def _project_numpy(X, R, t, K, D, Xc=None):
    if Xc is None:
        Xc = X @ R.T + t
    z = Xc[:, 2]
    zs = np.where(z > 1e-9, z, 1e-9)
    x, y = Xc[:, 0] / zs, Xc[:, 1] / zs
    r2 = x * x + y * y
    d = 1 + D[0] * r2 + D[1] * r2 * r2
    u = K[0, 0] * x * d + K[0, 2]
    v = K[1, 1] * y * d + K[1, 2]
    return u, v, z


def _project(X: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray, D: np.ndarray):
    Xc = X @ R.T + t
    n = len(Xc)
    if n >= _PROJ_MIN and Xc.dtype == np.float64 and Xc.ndim == 2 and Xc.shape[1] == 3:
        lib = _proj_finish_lib()
        if lib is not None:
            try:
                import ctypes
                Xc = np.ascontiguousarray(Xc)
                u = np.empty(n); v = np.empty(n)
                P = ctypes.POINTER(ctypes.c_double)
                lib.alignner_proj_finish(n, Xc.ctypes.data_as(P), float(K[0, 0]), float(K[1, 1]),
                                         float(K[0, 2]), float(K[1, 2]), float(D[0]), float(D[1]),
                                         u.ctypes.data_as(P), v.ctypes.data_as(P))
                return u, v, Xc[:, 2]
            except Exception:
                pass
    return _project_numpy(X, R, t, K, D, Xc)


def _depth_map(rec: Reconstruction, vid: int, P: np.ndarray, map_side: int) -> _DepthMap:
    v = rec.views[vid]; c = rec.cameras[v.camera_id]
    s = min(1.0, map_side / max(c.width, c.height))
    w, h = int(round(c.width * s)), int(round(c.height * s))
    K = np.array([[c.f * s, 0, c.cx * s], [0, c.f * s, c.cy * s], [0, 0, 1]])
    D = np.array([c.k, c.k2])
    R, t = _pose(v)
    u, vv, z = _project(P.astype(np.float64), R, t, K, D)
    ui = np.round(np.clip(np.nan_to_num(u, nan=-1.0), -1, w)).astype(np.int64)
    vi = np.round(np.clip(np.nan_to_num(vv, nan=-1.0), -1, h)).astype(np.int64)
    ok = (z > 1e-6) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    cell = vi[ok] * w + ui[ok]
    zo, Po = z[ok], P[ok]
    order = np.lexsort((zo, cell))                 # nearest point per pixel
    cs = cell[order]
    depth = np.full(h * w, np.inf, np.float32); xyz = np.zeros((h * w, 3), np.float32)
    if len(cs):                                    # a view may see none of these points
        first = np.r_[True, cs[1:] != cs[:-1]]
        depth[cs[first]] = zo[order][first]; xyz[cs[first]] = Po[order][first]
    return _DepthMap(vid, K, D, R, t, depth.reshape(h, w), xyz.reshape(h, w, 3))


def _lands_in_view(rec: Reconstruction, vid: int, P: np.ndarray, min_share: float = 0.5) -> bool:
    """A stereo pair's points must project into its own reference photo, in
    front of the camera; otherwise the pair's geometry went wrong."""
    v = rec.views[vid]; c = rec.cameras[v.camera_id]
    R, t = _pose(v)
    K = np.array([[c.f, 0, c.cx], [0, c.f, c.cy], [0, 0, 1.0]])
    sub = P[:: max(1, len(P) // 5000)].astype(np.float64)
    u, vv, z = _project(sub, R, t, K, np.array([c.k, c.k2]))
    ok = (z > 1e-6) & np.isfinite(u) & np.isfinite(vv) & (u >= 0) & (u < c.width) & (vv >= 0) & (vv < c.height)
    return float(ok.mean()) >= min_share


def fuse_depth_maps(rec: Reconstruction, clouds: List[Tuple[int, np.ndarray, np.ndarray]], *,
                    rel_tol: float = 0.01, min_views: int = 2, map_side: int = 500,
                    max_free_space: int = 1
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Geometric multi-view check + averaging (COLMAP-style fusion).

    Every stereo pair gives a depth map for its reference photo. A point is
    kept only when the depth maps of at least `min_views` *other* pairs see
    the same surface at the same depth (within rel_tol); its position becomes
    the average of all agreeing measurements. Independent errors average out,
    one-off mismatches (no agreement) are dropped."""
    # Matched depth and filled depth (plain areas) get separate maps, so a
    # filled surface can never hide or out-vote a matched one.
    norm = [(c[0], c[1], c[2], c[3] if len(c) > 3 else np.zeros(len(c[1]), bool)) for c in clouds]
    maps = [_depth_map(rec, vid, P[~F], map_side) for vid, P, _, F in norm]
    # nearest surface around each pixel: a point is only "in front" of a
    # surface if it is in front of everything nearby (keeps object edges)
    near = [cv2.erode(np.where(np.isfinite(m.depth), m.depth, 1e30).astype(np.float32),
                      np.ones((5, 5), np.uint8)) for m in maps]
    fmaps = [_depth_map(rec, vid, P[F], map_side) if F.any() else None for vid, P, _, F in norm]
    out_P, out_C, out_n = [], [], []
    for i, (vid, P, C, F) in enumerate(norm):
        X = P.astype(np.float64)
        acc = X.copy(); n = np.ones(len(X), np.int32)
        free = np.zeros(len(X), np.int32)
        for j in range(len(norm)):
            if j == i:
                continue
            # free-space: another photo clearly sees a surface *behind* this point
            # along the same ray, so nothing can be here (floaters, flakes)
            m = maps[j]
            u, v, z = _project(X, m.R, m.t, m.K, m.D)
            h, w = m.depth.shape
            ui = np.round(np.clip(np.nan_to_num(u, nan=-1.0), -1, w)).astype(np.int64)
            vi = np.round(np.clip(np.nan_to_num(v, nan=-1.0), -1, h)).astype(np.int64)
            okf = (z > 1e-6) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
            idf = np.nonzero(okf)[0]
            zn = near[j][vi[idf], ui[idf]]
            free[idf[(zn < 1e29) & (z[idf] < zn * (1 - 3 * rel_tol))]] += 1
            hit = np.zeros(len(X), bool)
            for m in (maps[j], fmaps[j]):
                if m is None:
                    continue
                u, v, z = _project(X, m.R, m.t, m.K, m.D)
                h, w = m.depth.shape
                ui = np.round(np.clip(np.nan_to_num(u, nan=-1.0), -1, w)).astype(np.int64)
                vi = np.round(np.clip(np.nan_to_num(v, nan=-1.0), -1, h)).astype(np.int64)
                ok = (z > 1e-6) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h) & ~hit
                idx = np.nonzero(ok)[0]
                zj = m.depth[vi[idx], ui[idx]]
                idx = idx[np.abs(zj - z[idx]) < rel_tol * z[idx]]
                acc[idx] += m.xyz[vi[idx], ui[idx]]
                n[idx] += 1; hit[idx] = True
        keep = (n >= 1 + min_views) & (free <= max_free_space)
        out_P.append((acc[keep] / n[keep, None]).astype(np.float32)); out_C.append(C[keep]); out_n.append(n[keep])
    return np.concatenate(out_P), np.concatenate(out_C), np.concatenate(out_n)


def densify(rec: Reconstruction, *, max_side: int = 1000, per_image: int = 3, step: int = 1,
            voxel: Optional[float] = None, min_views: int = 2, refine: bool = True, min_ncc: float = 0.45,
            voxels_across: int = 1000, fill_plain: bool = False,
            progress: Optional[Callable[[float, str], None]] = None) -> DenseCloud:
    """Stereo depth for every photo → multi-view fusion → photometric refinement.

    1. Each photo gets a depth map by plane-sweep stereo against its best
       neighbouring photos (works for any camera motion and real lenses).
    2. Depth maps are fused: a point survives only if ≥ `min_views` other
       pairs measured the same surface, and is averaged with them.
    3. Points are thinned to one per small voxel, stragglers removed.
    4. Every point slides along its normal to where a tilted patch looks the
       same in all photos that see it (removes stereo's slant/edge bias)."""
    pr = progress or (lambda f, m: None)
    neigh = view_neighbours(rec, per_image=per_image + 1)
    refs = [v for v in sorted(neigh) if rec.views[v].registered and neigh[v]]
    if not refs:
        raise ValueError("No photo pairs with enough overlap and parallax for a dense cloud.")
    # working size and depth steps per detail level (Preview / Normal / High)
    sweep_side = int(min(max_side, 1100) * 0.72)
    planes = 48 if max_side <= 700 else (64 if max_side <= 1000 else 96)
    clouds: List[Tuple[int, np.ndarray, np.ndarray]] = []
    cache: Dict[int, tuple] = {}
    c0 = rec.cameras[rec.views[refs[0]].camera_id]
    sc = min(1.0, sweep_side / max(c0.width, c0.height))
    for n, ref in enumerate(refs):
        try:
            for i in [ref] + neigh[ref]:
                if i not in cache:
                    cache[i] = _pinhole_gray(rec, i, sc)
            out = _plane_sweep(rec, ref, neigh[ref], sweep_side, step, planes=planes, min_ncc=min_ncc, cache=cache,
                               fill=fill_plain)
        except (cv2.error, MemoryError, ValueError):
            out = None                                 # one awkward photo must not stop the cloud
        if out is not None and len(out[0]):
            clouds.append((ref, out[0], out[1], out[2]))
        # keep memory bounded: drop images no later photo needs
        later = set(r for r in refs[n + 1:]) | set(j for r in refs[n + 1:] for j in neigh[r])
        for i in list(cache):
            if i not in later:
                del cache[i]
        pr(0.55 * (n + 1) / len(refs), f"Dense matching {n + 1}/{len(refs)} photos")
    if not clouds:
        raise ValueError("Dense matching found no reliable surfaces (try more texture / overlap).")
    used = len(clouds)
    pr(0.55, "Fusing depth maps across photos")
    if used >= 1 + min_views:
        P, C, sup = fuse_depth_maps(rec, clouds, min_views=min_views)
    else:                                            # too few pairs to cross-check
        P = np.concatenate([c[1] for c in clouds]); C = np.concatenate([c[2] for c in clouds])
        sup = np.ones(len(P), np.int32)
    if not len(P):
        raise ValueError("No surface was confirmed by several photos (try more overlap).")

    # thin to one point per voxel (inside the sparse model's extent)
    sparse = np.array([t.xyz for t in rec.points])
    lo, hi = np.percentile(sparse, 2, axis=0), np.percentile(sparse, 98, axis=0)
    ext = float(np.max(hi - lo)) or 1.0
    vox = voxel or ext / float(voxels_across)
    pad = (hi - lo) * 0.3
    inside = np.all((P > lo - pad) & (P < hi + pad), axis=1)
    P, C, sup = P[inside], C[inside], sup[inside]
    del inside
    # Many photos can fuse to tens of millions of points: average per voxel one
    # axis at a time (same sums, in float64) instead of copying every point to
    # float64 — that copy ran a 100-photo 4K set out of memory.
    keys = _voxel_keys(P, lo - pad, vox)
    uniq, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    del keys
    nv = len(uniq)
    sp = np.stack([np.bincount(inv, weights=P[:, k], minlength=nv) for k in range(3)], axis=1)
    sc = np.stack([np.bincount(inv, weights=C[:, k], minlength=nv) for k in range(3)], axis=1)
    del P, C
    ssup = np.zeros(nv, np.int64); np.maximum.at(ssup, inv, sup)
    pts = (sp / counts[:, None]).astype(np.float32)
    cols = np.clip(sc / counts[:, None], 0, 255).astype(np.uint8)
    sup = ssup.astype(np.int32)
    if len(pts) > 50:
        good = remove_outliers(pts, k=10, std=2.0)
        pts, cols, sup = pts[good], cols[good], sup[good]
    if refine and len(pts) > 50:
        refined, keep, _ = refine_points(rec, pts, progress=lambda f, m: pr(0.6 + 0.4 * f, m))
        # move the points the photos agree on; keep the rest where the
        # (already multi-view checked) depth maps put them. Dropping every
        # unsure point emptied dark, smooth surfaces on real photos.
        pts = np.where(keep[:, None], refined, pts).astype(np.float32)
    pr(1.0, f"Dense cloud: {len(pts):,} points")
    return DenseCloud(points=pts, colors=cols, support=sup, pairs_used=used)


def remove_outliers(points: np.ndarray, k: int = 10, std: float = 2.0) -> np.ndarray:
    """Statistical outlier removal: keep points whose mean distance to their k
    nearest neighbours is within mean + std·σ. Returns a boolean mask."""
    from scipy.spatial import cKDTree
    tree = cKDTree(points)
    d, _ = tree.query(points, k=k + 1, workers=-1)
    m = d[:, 1:].mean(1)
    mu, sd = float(np.mean(m)), float(np.std(m))
    return m <= mu + std * sd


def cloud_normals(points: np.ndarray, rec: Optional[Reconstruction] = None,
                  source: Optional[DenseCloud] = None, k: int = 16) -> Optional[np.ndarray]:
    """Unit surface normals for a cloud, facing the nearest camera when rec is given.

    source: a denser cloud of the same surface (for a thinned Brush-ready cloud). Points on that surface
    take its normals, which come from finer detail than the thinned cloud has left. None when there are
    too few points to tell."""
    from scipy.spatial import cKDTree
    P = np.asarray(points, np.float32)
    if len(P) < max(k, 3) or not np.isfinite(P).all():
        return None
    N = None
    if source is not None and len(source) > len(P) and len(source) >= k:
        SN = getattr(source, "normals", None)
        if SN is None or len(SN) != len(source):
            SN = source.normals = cloud_normals(source.points, rec, k=k)
        if SN is not None:
            SP = np.asarray(source.points, np.float32)
            gap = float(np.median(cKDTree(P).query(P[:: max(1, len(P) // 20000)], k=2)[0][:, 1]))
            d, j = cKDTree(SP).query(P, k=1, workers=-1)
            N = np.asarray(SN, np.float32)[j].copy()
            far = d > 2.0 * gap
            if far.any():
                N[far] = estimate_normals(P, k=k)[far]
    if N is None:
        N = estimate_normals(P, k=k).astype(np.float32)
    N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    if rec is not None:
        try:
            cams = np.array([camera_center(v) for v in rec.registered_views], np.float64).reshape(-1, 3)
            if len(cams):
                near = cams[cKDTree(cams).query(P, workers=-1)[1]]
                N[np.einsum("ni,ni->n", near - P, N) < 0] *= -1
        except Exception:  # noqa: BLE001 — the facing side is a nicety; discs work either way
            pass
    return N.astype(np.float32)


def write_ply(path: str, cloud: DenseCloud, *, normals: bool = True, rec: Optional[Reconstruction] = None,
              source: Optional[DenseCloud] = None) -> None:
    """Binary PLY: x y z, nx ny nz, red green blue. Normals are worked out here when the cloud has none
    (and kept on the cloud). normals=False, or too few points, writes the older layout without them."""
    n = len(cloud)
    N = getattr(cloud, "normals", None) if normals else None
    if normals and (N is None or len(N) != n):
        try:
            N = cloud_normals(cloud.points, rec, source)
        except (MemoryError, ValueError):
            N = None                                   # the cloud itself still gets saved
        if N is not None:
            cloud.normals = N
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n"
              "property float x\nproperty float y\nproperty float z\n"
              + ("property float nx\nproperty float ny\nproperty float nz\n" if N is not None else "")
              + "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode()
    if N is None:
        arr = np.zeros(n, dtype=[("p", "<f4", 3), ("c", "u1", 3)])
    else:
        arr = np.zeros(n, dtype=[("p", "<f4", 3), ("n", "<f4", 3), ("c", "u1", 3)])
        arr["n"] = N
    arr["p"] = cloud.points; arr["c"] = cloud.colors
    with open(path, "wb") as f:
        f.write(header); f.write(arr.tobytes())


# ───────────────────────────────────────────────────── Brush-ready cloud
def _voxel_keys(P: np.ndarray, origin: np.ndarray, vox: float) -> np.ndarray:
    k = np.floor((P - origin) / vox).astype(np.int64) + 1
    return (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]


def even_cloud(points: np.ndarray, colors: np.ndarray, target: int) -> Tuple[np.ndarray, np.ndarray, float]:
    """One point per voxel (positions and colours averaged), with the voxel
    size chosen so about `target` points remain: an evenly spaced cloud."""
    P = points.astype(np.float64)
    if len(P) <= target:
        return points.astype(np.float32), colors, 0.0
    lo = P.min(0)
    # spacing range from the bulk of the cloud: a few stray far-away points must not make
    # every voxel huge (footage filmed in several places, stray depth)
    rlo, rhi = np.percentile(P, 1, axis=0), np.percentile(P, 99, axis=0)
    ext = float(np.max(rhi - rlo)) or 1.0
    a, b = ext / 20000.0, ext / 20.0
    for _ in range(24):                       # geometric bisection on the voxel size
        mid = math.sqrt(a * b)
        n = len(np.unique(_voxel_keys(P, lo, mid)))
        if n > target: a = mid
        else: b = mid
    vox = b
    keys = _voxel_keys(P, lo, vox)
    uniq, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    sp = np.zeros((len(uniq), 3)); sc = np.zeros((len(uniq), 3))
    np.add.at(sp, inv, P); np.add.at(sc, inv, colors.astype(np.float64))
    return (sp / cnt[:, None]).astype(np.float32), np.clip(sc / cnt[:, None], 0, 255).astype(np.uint8), vox


def fill_small_gaps(points: np.ndarray, colors: np.ndarray, vox: float, passes: int = 2) -> Tuple[np.ndarray, np.ndarray, int]:
    """Fill pin-holes in a surface: an empty voxel with filled voxels on both
    sides of it (along any of the 13 directions) gets a point, coloured from
    its neighbours. Only bridges gaps of one voxel per pass — it closes holes,
    it doesn't invent new surfaces."""
    if vox <= 0 or len(points) < 10:
        return points, colors, 0
    P, C = points.astype(np.float64), colors.astype(np.float64)
    origin = P.min(0) - 4 * vox
    added = 0
    dirs = np.array([(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1),
                     (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1)], np.int64)
    for _ in range(passes):
        k = np.floor((P - origin) / vox).astype(np.int64)
        enc = lambda q: (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]
        occ = np.unique(enc(k))
        has = lambda q: np.isin(enc(q), occ, assume_unique=False)
        new_keys, new_pts, new_cols = [], [], []
        for d in dirs:
            mid, far = k + d, k + 2 * d
            m = (~has(mid)) & has(far)
            if not m.any():
                continue
            # the point on the other side: average of the two neighbours
            fk = enc(far[m]); order = np.argsort(occ)
            src = np.searchsorted(occ, fk)
            # representative point of each far voxel: nearest original with that key
            keyP = enc(k); sidx = np.argsort(keyP); sk = keyP[sidx]
            j = sidx[np.clip(np.searchsorted(sk, fk), 0, len(sk) - 1)]
            new_pts.append((P[m] + P[j]) / 2); new_cols.append((C[m] + C[j]) / 2); new_keys.append(enc(mid[m]))
            del order, src
        if not new_pts:
            break
        NP, NC, NK = np.concatenate(new_pts), np.concatenate(new_cols), np.concatenate(new_keys)
        _, first = np.unique(NK, return_index=True)          # one per gap voxel
        P = np.concatenate([P, NP[first]]); C = np.concatenate([C, NC[first]]); added += len(first)
    return P.astype(np.float32), np.clip(C, 0, 255).astype(np.uint8), added


def brush_cloud(rec: Reconstruction, dense: Optional[DenseCloud] = None, target: int = 300_000,
                fill_gaps: bool = True) -> Tuple[np.ndarray, np.ndarray, dict]:
    """The starting cloud for Brush: dense surface where stereo found it,
    reliable sparse points (seen 3+ times) where it didn't, cleaned, evenly
    spaced and with small holes closed."""
    sp = [t for t in rec.points if len(t.obs) >= 3]
    S = np.array([t.xyz for t in sp], np.float32) if sp else np.zeros((0, 3), np.float32)
    SC = np.array([t.color for t in sp], np.uint8) if sp else np.zeros((0, 3), np.uint8)
    info = {"sparse_used": 0, "dense_used": 0}
    verified = 0                                   # leading points already cross-checked by the dense step
    if dense is not None and len(dense):
        P, C = dense.points, dense.colors
        info["dense_used"] = len(P); verified = len(P)
        if len(S):
            # sparse points only where the dense surface has nothing nearby
            from scipy.spatial import cKDTree
            ext = float(np.max(np.percentile(P, 99, axis=0) - np.percentile(P, 1, axis=0))) or 1.0
            d, _ = cKDTree(P).query(S, k=1, distance_upper_bound=ext / 150)
            gap = ~np.isfinite(d)
            P = np.concatenate([P, S[gap]]); C = np.concatenate([C, SC[gap]]); info["sparse_used"] = int(gap.sum())
    else:
        P, C = S, SC
        info["sparse_used"] = len(S)
    if len(P) < 10:
        raise ValueError("Not enough points for a Brush cloud — align first.")
    # Dense points were already confirmed by several photos and a photo-
    # consistency test; outlier removal there only ate thin, sparsely sampled
    # surfaces (box sides). It still screens the sparse fill-ins.
    good = remove_outliers(P, k=10, std=2.2)
    good[:verified] = True
    P, C = P[good], C[good]
    P, C, vox = even_cloud(P, C, target)
    added = 0
    if vox == 0 and len(P) > 20:
        # already under the target: fill gaps at the cloud's own spacing
        from scipy.spatial import cKDTree
        d, _ = cKDTree(P).query(P[:: max(1, len(P) // 20000)], k=2)
        vox = float(np.median(d[:, 1]))
    if fill_gaps and vox > 0:
        # holes are judged on a grid ~2× the spacing, where a surface is solid
        # and only real holes are empty (finer grids see every gap between points)
        P, C, added = fill_small_gaps(P, C, vox * 2.0, passes=1)
        if len(P) > target * 1.15:                     # stay near the requested size
            P, C, vox = even_cloud(P, C, target)
    info.update(points=len(P), voxel=vox, gaps_filled=added)
    return P, C, info


# ───────────────────────────────────────────── photometric refinement
def estimate_normals(P: np.ndarray, k: int = 16, workers: int = -1) -> np.ndarray:
    """PCA normals in bounded chunks, preserving float32 inputs to save RAM."""
    from scipy.spatial import cKDTree
    P = np.asarray(P, dtype=np.float32 if np.asarray(P).dtype == np.float32 else np.float64)
    tree = cKDTree(P)
    normals = np.empty((len(P), 3), dtype=P.dtype)
    # A million-point cloud no longer needs full N×k neighbour-index and
    # N×k×3 coordinate tensors alive at once.
    chunk = 100_000
    for start in range(0, len(P), chunk):
        stop = min(len(P), start + chunk)
        _, nb = tree.query(P[start:stop], k=k, workers=workers)
        Q = P[nb].copy()
        Q -= Q.mean(1, keepdims=True)
        cov = np.einsum("nki,nkj->nij", Q, Q)
        _, vec = np.linalg.eigh(cov)
        normals[start:stop] = vec[:, :, 0]
    return normals                               # smallest eigenvector


def refine_points(rec: Reconstruction, P: np.ndarray, *, patch: int = 5, hyps: int = 11, search_px: float = 4.0,
                  max_views: int = 5, min_ncc: float = 0.4, chunk: int = 20000, map_side: int = 600,
                  progress: Optional[Callable[[float, str], None]] = None
                  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slide every point along its surface normal to where a small tilted
    patch looks the same in all the photos that see it (multi-view NCC,
    PatchMatch-style plane test). Removes the bias block-matching stereo has
    on slanted surfaces and object edges. Returns (points, keep mask, score)."""
    P = P.astype(np.float64)
    N = estimate_normals(P)
    views = rec.registered_views
    vids = [v.id for v in views]
    cam = {}
    for v in views:
        c = rec.cameras[v.camera_id]; R, t = _pose(v)
        K = np.array([[c.f, 0, c.cx], [0, c.f, c.cy], [0, 0, 1.0]])
        cam[v.id] = (R, t, K, np.array([c.k, c.k2]), -R.T @ t)
    # visibility from a z-buffer of the cloud itself in every photo
    vis = np.zeros((len(P), len(vids)), bool)
    cosv = np.full((len(P), len(vids)), -1.0)
    for j, vid in enumerate(vids):
        dm = _depth_map(rec, vid, P.astype(np.float32), map_side)
        u, v, z = _project(P, dm.R, dm.t, dm.K, dm.D)
        h, w = dm.depth.shape
        ui = np.clip(np.round(np.nan_to_num(u, nan=-1)), -1, w).astype(np.int64)
        vi = np.clip(np.round(np.nan_to_num(v, nan=-1)), -1, h).astype(np.int64)
        ok = (z > 1e-6) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
        idx = np.nonzero(ok)[0]
        ok2 = np.abs(dm.depth[vi[idx], ui[idx]] - z[idx]) < 0.01 * z[idx]
        idx = idx[ok2]
        ray = cam[vid][4][None, :] - P[idx]
        ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        cs = np.einsum("ni,ni->n", ray, N[idx])
        vis[idx, j] = True; cosv[idx, j] = np.abs(cs)
    cosv[~vis] = -1.0
    cosv[cosv < 0.26] = -1.0                       # >75° grazing views don't help
    order = np.argsort(-cosv, axis=1)[:, :max_views]
    nviews = np.minimum((cosv > 0).sum(1), max_views)
    # orient normals toward the reference (most frontal) view
    ref_c = np.array([cam[vids[j]][4] for j in range(len(vids))])[order[:, 0]]
    flip = np.einsum("ni,ni->n", ref_c - P, N) < 0
    N[flip] *= -1
    # tangent frame
    a = np.where(np.abs(N[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    T1 = np.cross(N, a); T1 /= np.linalg.norm(T1, axis=1, keepdims=True)
    T2 = np.cross(N, T1)
    # pixel footprint in the reference view
    R0 = np.array([cam[v][0] for v in vids]); t0 = np.array([cam[v][1] for v in vids]); f0 = np.array([cam[v][2][0, 0] for v in vids])
    rj = order[:, 0]
    zref = np.einsum("nij,nj->ni", R0[rj], P)[:, 2] + t0[rj][:, 2]
    foot = np.maximum(zref, 1e-6) / f0[rj]
    imgs = {v.id: cv2.imread(v.path, cv2.IMREAD_GRAYSCALE).astype(np.float32) for v in views}
    g = (np.arange(patch) - patch // 2).astype(np.float64)
    gu, gv = np.meshgrid(g, g); gu, gv = gu.ravel(), gv.ravel()            # (S,)
    offs = np.linspace(-1, 1, hyps)                                         # × search_px footprints
    out = P.copy(); score = np.full(len(P), -1.0)
    for c0 in range(0, len(P), chunk):
        sl = slice(c0, min(len(P), c0 + chunk)); n = sl.stop - sl.start
        Pc, Nc, fc = P[sl], N[sl], foot[sl]
        spacing = 1.5 * fc
        base = (Pc[:, None, :] + gu[None, :, None] * spacing[:, None, None] * T1[sl][:, None, :]
                + gv[None, :, None] * spacing[:, None, None] * T2[sl][:, None, :])            # (n,S,3)
        dz = offs[None, :] * search_px * fc[:, None]                                         # (n,H)
        X = base[:, None, :, :] + dz[:, :, None, None] * Nc[:, None, None, :]                # (n,H,S,3)
        samples = np.full((max_views, n, hyps, patch * patch), np.nan, np.float32)
        oc = order[sl]
        for k in range(max_views):
            for j in np.unique(oc[:, k]):
                m = np.nonzero((oc[:, k] == j) & (nviews[sl] > k))[0]
                if not len(m):
                    continue
                R, t, K, D, _ = cam[vids[j]]
                u, v, z = _project(X[m].reshape(-1, 3), R, t, K, D)
                img = imgs[vids[j]]
                ok = (z > 1e-6) & (u >= 0) & (u < img.shape[1] - 1) & (v >= 0) & (v < img.shape[0] - 1)
                u = np.where(ok, u, -10).astype(np.float32); v = np.where(ok, v, -10).astype(np.float32)
                L = len(u); W = 4096; Hh = (L + W - 1) // W
                mu = np.full(Hh * W, -10, np.float32); mv = np.full(Hh * W, -10, np.float32)
                mu[:L] = u; mv[:L] = v
                val = cv2.remap(img, mu.reshape(Hh, W), mv.reshape(Hh, W), cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan).ravel()[:L]
                val[~ok] = np.nan
                samples[k, m] = val.reshape(len(m), hyps, patch * patch)
        # NCC of every other view against the reference view
        s0 = samples[0]
        z0 = s0 - s0.mean(-1, keepdims=True)
        n0 = np.sqrt((z0 * z0).sum(-1)) + 1e-6
        tot = np.zeros((n, hyps)); cnt = np.zeros((n, hyps))
        for k in range(1, max_views):
            sk = samples[k]
            zk = sk - sk.mean(-1, keepdims=True)
            ncc = (z0 * zk).sum(-1) / (n0 * (np.sqrt((zk * zk).sum(-1)) + 1e-6))
            good = np.isfinite(ncc)
            tot += np.where(good, ncc, 0); cnt += good
        avg = np.where(cnt > 0, tot / np.maximum(cnt, 1), -1.0)
        best = np.argmax(avg, axis=1)
        bi = np.clip(best, 1, hyps - 2)
        y0, y1, y2 = avg[np.arange(n), bi - 1], avg[np.arange(n), bi], avg[np.arange(n), bi + 1]
        den = y0 - 2 * y1 + y2
        sub = np.divide(0.5 * (y0 - y2), den, out=np.zeros(n), where=np.abs(den) > 1e-9)
        sub = np.where((best == bi), np.clip(sub, -0.5, 0.5), 0.0)
        step = offs[1] - offs[0]
        d = (offs[best] + sub * step) * search_px * fc
        out[sl] = Pc + d[:, None] * Nc
        score[sl] = avg[np.arange(n), best]
        if progress:
            progress(sl.stop / len(P), f"Refining points {sl.stop:,}/{len(P):,}")
    keep = (score >= min_ncc) & (nviews >= 2)
    return out.astype(np.float32), keep, score
