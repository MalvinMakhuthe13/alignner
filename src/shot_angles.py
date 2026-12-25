"""
Place photos by their shot angle, for sets that features can't line up (CPU, no AI).

Studio and turntable shots of a glossy car, a few photos 45° apart, the same
number plate front and back: feature matching finds too little to trust, or
folds the front onto the back. But the person knows where each photo was
taken from (front, front-left, side, …). Given the cut-out of the object in
each photo and its shot angle, this

1. puts a long-lens camera at each angle and fits it to the object's outline
   (camera height for the set, then each angle within a few degrees, scored by
   how well the outlines of the carved shape match every cut-out);
2. carves the object's shape from the outlines (visual hull), with each photo
   also mirrored across the object's middle so the side nobody shot gets the
   same outline as the side that was shot;
3. writes a COLMAP model (cut-out photos + surface points) and fills the
   hidden side with mirrored cameras (complete.fill_hidden_side, mirror plane
   known: the object's middle), ready for ⑥ Make splats or Brush.

Angles: 0 = front, 90 = the side you shot, 180 = rear, in between as shot.
Only one side needs shooting; the mirror gives the other.
"""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import cv2
import numpy as np

# IoU given up per degree a photo's angle moves from the one the user gave (outlines alone can't be
# trusted to pick the angle: a box-like shape looks much the same 10-15° round)
ANGLE_COST = 0.003
# A photo may use another lens than the rest of the set only within these steps of the set's lens, and
# only when its outline match gains this much (a real zoom shows; noise doesn't).
LENS_STEPS = (0.7, 1.4)
LENS_EVIDENCE = 0.03


def clean_mask(alpha, min_share=0.02):
    m = (alpha > 127).astype(np.uint8)
    k = max(3, int(round(min(m.shape) * 0.02)) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1: return m.astype(bool)
    keep = np.zeros(n, bool); big = st[1:, 4].max()
    keep[1:] = st[1:, 4] >= big * 0.25
    m = keep[lab].astype(np.uint8)
    ff = m.copy(); h, w = m.shape; pad = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, pad, (0, 0), 1)       # fill holes
    return (m | (1 - ff)).astype(bool) if ff[0, 0] == 1 else m.astype(bool)

@dataclass
class Cam:
    th: float; el: float; D: float; a: float; b: float; f: float; w: int; h: int; roll: float = 0.0
    def basis(self):
        t, e = np.radians(self.th), np.radians(self.el)
        d = np.array([np.cos(t) * np.cos(e), np.sin(t) * np.cos(e), np.sin(e)])
        r = np.cross([0, 0, 1.0], d); r /= np.linalg.norm(r); u = np.cross(d, r)
        if self.roll:                      # camera tilted sideways (handheld, a car on a slope)
            c_, s_ = np.cos(np.radians(self.roll)), np.sin(np.radians(self.roll))
            r, u = c_ * r + s_ * u, -s_ * r + c_ * u
        return d, r, u
    def Rt(self):
        d, r, u = self.basis()
        R = np.stack([r, -u, -d]); C = self.D * d + self.a * r + self.b * u
        return R, -R @ C
    def K(self):
        return np.array([[self.f, 0, self.w / 2], [0, self.f, self.h / 2], [0, 0, 1.0]])
    def project(self, X):
        R, t = self.Rt(); Y = X @ R.T + t
        return self.f * Y[:, 0] / Y[:, 2] + self.w / 2, self.f * Y[:, 1] / Y[:, 2] + self.h / 2, Y[:, 2]

def _fit_to_bbox(cam, X, box):
    """Choose D, a, b so X's projected bbox matches box (x0,y0,x1,y1); long lens ≈ scale."""
    d, r, u = cam.basis()
    pr, pu = X @ r, X @ u
    s = np.sqrt(((box[2] - box[0]) / max(np.ptp(pr), 1e-6)) * ((box[3] - box[1]) / max(np.ptp(pu), 1e-6)))
    cam.D = cam.f / s
    cx = (box[0] + box[2]) / 2 - cam.w / 2; cy = (box[1] + box[3]) / 2 - cam.h / 2
    cam.a = (pr.max() + pr.min()) / 2 - cx / s
    cam.b = (pu.max() + pu.min()) / 2 + cy / s
    for _ in range(3):                     # a short lens isn't a plain scale: correct on the real projection
        u, v, z = cam.project(X)
        if (z <= 0).any(): break
        k = np.sqrt((box[2] - box[0]) / max(np.ptp(u), 1e-6) * (box[3] - box[1]) / max(np.ptp(v), 1e-6))
        cam.D /= k
        u, v, z = cam.project(X)
        if (z <= 0).any(): break
        sc = cam.f / cam.D
        cam.a += ((u.max() + u.min()) / 2 - (box[0] + box[2]) / 2) / sc
        cam.b -= ((v.max() + v.min()) / 2 - (box[1] + box[3]) / 2) / sc
    return cam

def _bbox(m):
    ys, xs = np.nonzero(m); return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], float)

def _footprint(cam, X, rad):
    u, v, z = cam.project(X); img = np.zeros((cam.h, cam.w), np.uint8)
    ok = (z > 0) & (u >= 0) & (u < cam.w) & (v >= 0) & (v < cam.h)
    img[v[ok].astype(int), u[ok].astype(int)] = 1
    r = max(1, int(np.ceil(rad))); return cv2.dilate(img, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0

def _shell(occ, ax):
    """The carved shape's outer voxels only. Its outline in any photo is the same as the solid's
    (every ray through the outline crosses the surface), at a tenth of the points to project."""
    from scipy.ndimage import binary_erosion
    idx = np.nonzero(occ & ~binary_erosion(occ, border_value=0))
    return np.stack([ax[k][idx[k]] for k in range(3)], -1)

def carve(cams, masks, lo, hi, n, miss=0):
    """Visual hull on an n-voxel grid. miss: how many outlines a voxel may fall outside of
    (1 forgives one cut-out that lost a part, e.g. a dark roof against a dark wall)."""
    st = (hi - lo).max() / n
    ax = [np.arange(lo[i] + st / 2, hi[i], st) for i in range(3)]
    G = np.stack(np.meshgrid(*ax, indexing="ij"), -1)
    out = np.zeros(G.shape[:3], np.int16); X = G.reshape(-1, 3)
    for c, m in zip(cams, masks):
        u, v, z = c.project(X); ok = (u >= 0) & (u < c.w) & (v >= 0) & (v < c.h) & (z > 0)
        ins = np.zeros(len(X), bool); ins[ok] = m[v[ok].astype(int), u[ok].astype(int)]
        out += ~ins.reshape(out.shape)
    return out <= miss, ax, st

def mirrored(cams, masks, angles, min_gap=20.0):
    """Mirror image of each camera across the object's middle (y = 0), with its outline flipped:
    the side nobody filmed gets the same outline as the side that was filmed."""
    mc, mm = [], []
    for c, m, a in zip(cams, masks, angles):
        if min(abs((-a - b + 180) % 360 - 180) for b in angles) < min_gap:
            continue
        mc.append(Cam(-c.th, c.el, c.D, -c.a, c.b, c.f, c.w, c.h, -c.roll)); mm.append(m[:, ::-1])
    return mc, mm

def place(masks, angles, *, rounds=3, el0=6.0, symmetric=True, miss=0, lens=3.0, fixed_camera=False,
          progress=None):
    progress = progress or (lambda m: None)
    boxes = [_bbox(m) for m in masks]
    # rough proportions from the views nearest front/back and side (height = 1)
    asp = [(b[2] - b[0]) / (b[3] - b[1]) for b in boxes]
    def near(a0): 
        dd = [min(abs((a - a0 + 180) % 360 - 180), abs((a - a0 - 180 + 180) % 360 - 180)) for a in angles]
        i = int(np.argmin(dd)); return asp[i] if dd[i] < 30 else None
    W = near(0) or 1.0; L = near(90) or 2.5 * W
    H = 1.0; L = max(L, W)
    lo = np.array([-L / 2, -W / 2, 0]) * 1.25 - [0, 0, 0.05]; hi = np.array([L / 2, W / 2, H]) * 1.25
    box = np.array([[x, y, z] for x in (-L/2, L/2) for y in (-W/2, W/2) for z in (0, H)])
    cams = []
    for m, a in zip(masks, angles):
        c = Cam(a, el0, 10, 0, 0, lens * max(m.shape), m.shape[1], m.shape[0])
        cams.append(_fit_to_bbox(c, box, _bbox(m)))
    # one camera height for the set first (studio / turntable sets share it)
    bestE = (-1, el0)
    for e in np.arange(0, 21, 2.0):
        cs = [_fit_to_bbox(Cam(a, e, 10, 0, 0, c.f, c.w, c.h), box, _bbox(m)) for c, m, a in zip(cams, masks, angles)]
        mc, mm = mirrored(cs, masks, angles) if symmetric else ([], [])
        occ, ax, st = carve(cs + mc, masks + mm, lo, hi, 70, miss)
        X = _shell(occ, ax)
        if len(X) < 50: continue
        sc = []
        for c, m in zip(cs, masks):
            _fit_to_bbox(c, X, _bbox(m)); fp = _footprint(c, X, st * c.f / c.D * 0.7)
            sc.append((fp & m).sum() / max((fp | m).sum(), 1))
        if np.mean(sc) > bestE[0]: bestE = (np.mean(sc), e)
    progress(f"camera height: {bestE[1]:.0f}° above (outline match {bestE[0]:.2f})")
    cams = [_fit_to_bbox(Cam(a, bestE[1], 10, 0, 0, c.f, c.w, c.h), box, _bbox(m)) for c, m, a in zip(cams, masks, angles)]
    for rd in range(rounds):
        mc, mm = mirrored(cams, masks, angles) if symmetric else ([], [])
        occ, ax, st = carve(cams + mc, masks + mm, lo, hi, 90, miss)
        X = _shell(occ, ax)
        if len(X) < 50: X = box
        lo = X.min(0) - 3 * st; hi = X.max(0) + 3 * st
        tot = []
        for i, (c, m) in enumerate(zip(cams, masks)):
            best = (-1, c)
            for de in (np.arange(-3, 3.1, 1.5) if rd else [0.0]):
                for dt in (np.arange(-12, 13, 3.0) if rd == 0 else np.arange(-2, 3, 1.0)):
                    cc = Cam(angles[i] + dt if rd == 0 else c.th + dt, float(np.clip(c.el + de, -5, 35)), c.D, 0, 0, c.f, c.w, c.h)
                    _fit_to_bbox(cc, X, _bbox(m))
                    fp = _footprint(cc, X, st * cc.f / cc.D * 0.7)
                    iou = (fp & m).sum() / max((fp | m).sum(), 1) - 0.002 * abs((cc.th - angles[i] + 180) % 360 - 180)
                    if iou > best[0]: best = (iou, cc)
            cams[i] = best[1]; tot.append(best[0])
        progress(f"round {rd + 1}: outline match " + " ".join(f"{t:.2f}" for t in tot) +
                 " | angles " + " ".join(f"{c.th:.0f}/{c.el:.0f}" for c in cams))
    if fixed_camera:
        cams = shared_camera(cams, masks, angles, lo, hi, symmetric=symmetric, miss=miss, progress=progress)
        set_lens = None
    else:
        cams, set_lens = one_lens(cams, masks, angles, lo, hi, symmetric=symmetric, miss=miss, progress=progress)
    cams = refine_each(cams, masks, angles, lo, hi, symmetric=symmetric, miss=miss, shared=fixed_camera,
                       set_lens=set_lens, progress=progress)
    return cams, lo, hi


# Lenses to start from (focal length / longest image side). A showroom shot with the whole room in it is
# taken with a wide lens from close by, where the near end of a car comes out a lot bigger than the far
# end; placed with a long lens, the shape is stretched and every photo's colours land in the wrong spot.
LENS_STARTS = (3.0, 1.5, 0.7)
LENS_GAIN = 0.005         # a wider lens must explain the outlines this much better


def place_any_lens(masks, angles, *, symmetric=True, miss=0, progress=None, **kw):
    """place() from a long, a middle and a wide lens; keeps the one whose photos best predict each
    other's outlines (each photo against the shape carved from all the others)."""
    progress = progress or (lambda m: None); best = None
    for lens in LENS_STARTS:
        cams, lo, hi = place(masks, angles, symmetric=symmetric, miss=miss, lens=lens, progress=progress, **kw)
        s = _loo_match(cams, masks, [c.th for c in cams], lo, hi, symmetric, miss, 110)
        progress(f"lens {lens}: photos predict each other's outline {s:.3f}")
        if best is None or s > best[0] + LENS_GAIN:
            best = (s, cams, lo, hi)
    return best[1:]


def one_lens(cams, masks, angles, lo, hi, *, symmetric=True, miss=0, n=80, progress=None):
    """One lens for the whole set (lens = focal length / longest image side). Photos of one shoot
    are taken with much the same lens; fitting it once for the set, from how well every photo's
    outline matches the shape carved from the others, is far steadier than per photo."""
    progress = progress or (lambda m: None)
    f0 = float(np.median([c.f / max(c.w, c.h) for c in cams]))
    def with_(lens):
        return [Cam(c.th, c.el, c.D, c.a, c.b, lens * max(c.w, c.h), c.w, c.h, c.roll) for c in cams]
    best = (_loo_match(with_(f0), masks, angles, lo, hi, symmetric, miss, n), f0)
    for lens in (f0 * 0.5, f0 * 0.7, f0 * 1.4, f0 * 2.0):
        sc_ = _loo_match(with_(lens), masks, angles, lo, hi, symmetric, miss, n)
        if sc_ > best[0] + 0.005: best = (sc_, lens)
    progress(f"one lens for the set: {best[1]:.1f}× the photo's longest side (outline match {best[0]:.2f})")
    return with_(best[1]), best[1]


def trim_to_others(cams, masks, angles, lo, hi, *, symmetric=True, n=110, grow=0.03, keep_at_least=0.6,
                   progress=None):
    """Cut-outs often keep a bit of background: a building above the car, the floor or its shadow.
    Each outline counts as the object, so that background pulls the cameras off and gets painted on.
    Trim each cut-out to the shape carved from all the *other* photos (with some room to spare):
    what none of them sees can't be the object. Needs 4 photos or more; a trim that would take
    away more than 40% of a cut-out is left alone (more likely a camera off than a bad cut-out)."""
    progress = progress or (lambda m: None)
    if len(masks) < 4:
        return list(masks), [0.0] * len(masks)
    out, cut = [], []
    for i, m in enumerate(masks):
        oc = [c for j, c in enumerate(cams) if j != i]; om = [mm for j, mm in enumerate(masks) if j != i]
        oa = [a for j, a in enumerate(angles) if j != i]
        mc, mm = mirrored(oc, om, oa) if symmetric else ([], [])
        occ, ax, st = carve(oc + mc, om + mm, lo, hi, n)
        X = _shell(occ, ax)
        if len(X) < 50:
            out.append(m); cut.append(0.0); continue
        c = cams[i]
        fp = _footprint(c, X, st * c.f / c.D * 0.7)
        r = max(2, int(grow * np.hypot(*m.shape)))
        fp = cv2.dilate(fp.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0
        t = clean_mask(((m & fp) * 255).astype(np.uint8))
        share = 1.0 - t.sum() / max(m.sum(), 1)
        if t.sum() < keep_at_least * m.sum():
            out.append(m); cut.append(0.0); continue
        out.append(t); cut.append(float(share))
    progress("trimmed background off the cut-outs: " + " ".join(f"{100 * x:.0f}%" for x in cut))
    return out, cut


def _loo_match(cams, masks, angles, lo, hi, symmetric, miss, n):
    """Mean outline match of each photo against the shape carved from all the others."""
    tot = []
    for i, m in enumerate(masks):
        oc = [c for j, c in enumerate(cams) if j != i]; om = [mm for j, mm in enumerate(masks) if j != i]
        oa = [a for j, a in enumerate(angles) if j != i]
        mc, mm = mirrored(oc, om, oa) if symmetric else ([], [])
        occ, ax, st = carve(oc + mc, om + mm, lo, hi, n, miss if len(oc) >= 6 else 0)
        X = _shell(occ, ax)
        if len(X) < 50:
            return 0.0
        c = _fit_to_bbox(cams[i], X, _bbox(m))
        fp = _footprint(c, X, st * c.f / c.D * 0.7)
        tot.append((fp & m).sum() / max((fp | m).sum(), 1))
    return float(np.mean(tot))


def shared_camera(cams, masks, angles, lo, hi, *, symmetric=True, miss=0, n=80, progress=None):
    """One camera that stays put while the object turns: every photo has the same height, lens and
    tilt. Fitting those once for the whole set is far steadier than per photo."""
    progress = progress or (lambda m: None)
    el0 = float(np.median([c.el for c in cams])); f0 = float(np.median([c.f / max(c.w, c.h) for c in cams]))
    def with_(el, roll, lens):
        return [Cam(c.th, el, c.D, c.a, c.b, lens * max(c.w, c.h), c.w, c.h, roll) for c in cams]
    best = (_loo_match(with_(el0, 0.0, f0), masks, angles, lo, hi, symmetric, miss, n), el0, 0.0, f0)
    for el in np.arange(max(-5.0, el0 - 8), el0 + 8.1, 2.0):
        for lens in (f0 * 0.6, f0, f0 * 1.6, 8.0):
            sc_ = _loo_match(with_(el, 0.0, lens), masks, angles, lo, hi, symmetric, miss, n)
            if sc_ > best[0]: best = (sc_, el, 0.0, lens)
    for roll in (-3.0, -1.5, 1.5, 3.0):
        sc_ = _loo_match(with_(best[1], roll, best[3]), masks, angles, lo, hi, symmetric, miss, n)
        if sc_ > best[0]: best = (sc_, best[1], roll, best[3])
    progress(f"one fixed camera: {best[1]:.0f}° above, tilt {best[2]:.1f}°, lens {best[3]:.1f} "
             f"(outline match {best[0]:.2f})")
    return with_(best[1], best[2], best[3])


def refine_each(cams, masks, angles, lo, hi, *, symmetric=True, miss=0, n=110, passes=2, shared=False,
                set_lens=None, progress=None):
    """Fit each camera to the shape carved from all the *other* photos (leave one out). A camera
    that is a little off cuts a slice off the shape in every other view (a roof, a bumper) and the
    textures then land in the wrong place; fitted against the rest, it can't hide its own error.
    Searches angle, height and a small sideways tilt."""
    progress = progress or (lambda m: None)
    cams = list(cams)
    for ps in range(passes):
        tot = []
        for i, m in enumerate(masks):
            oc = [c for j, c in enumerate(cams) if j != i]; om = [mm for j, mm in enumerate(masks) if j != i]
            oa = [a for j, a in enumerate(angles) if j != i]
            mc, mm = mirrored(oc, om, oa) if symmetric else ([], [])
            if symmetric:                              # its own mirror image constrains the far side too
                mc2, mm2 = mirrored([cams[i]], [m], [angles[i]], min_gap=0.0)
                if min(abs((-angles[i] - b + 180) % 360 - 180) for b in oa) >= 20:
                    mc, mm = mc + mc2, mm + mm2
            occ, ax, st = carve(oc + mc, om + mm, lo, hi, n, miss if len(oc) >= 6 else 0)
            X = _shell(occ, ax)
            if len(X) < 50:
                tot.append(float("nan")); continue
            c0 = cams[i]; best = (-1.0, c0)
            def score(cc):
                _fit_to_bbox(cc, X, _bbox(m))
                fp = _footprint(cc, X, st * cc.f / cc.D * 0.7)
                return (fp & m).sum() / max((fp | m).sum(), 1) - ANGLE_COST * abs((cc.th - angles[i] + 180) % 360 - 180)
            for span, stp, rs in ((15.0, 3.0, 3.0), (2.0, 1.0, 1.0)):
                base = best[1]
                for dt in np.arange(-span, span + 0.1, stp):
                    for de in [0.0] if shared else (np.arange(-6, 6.1, 3.0) if span > 3 else np.arange(-2, 2.1, 1.0)):
                        for dr in [0.0] if shared else (-rs, 0.0, rs):
                            cc = Cam(base.th + dt, float(np.clip(base.el + de, -5, 40)), base.D, 0, 0, base.f,
                                     base.w, base.h, float(np.clip(base.roll + dr, -8, 8)))
                            sc_ = score(cc)
                            if sc_ > best[0]: best = (sc_, cc)
            # A photo from another lens (zoomed in, or wide and close) — but only on clear evidence:
            # outlines barely tell lenses apart, and a camera that wanders to its own lens paints the
            # object's colours somewhere else than the others do (smeared, spiky splats).
            for lf in () if shared or set_lens is None else LENS_STEPS:
                b_ = best[1]
                cc = Cam(b_.th, b_.el, b_.D, 0, 0, set_lens * max(b_.w, b_.h) * lf, b_.w, b_.h, b_.roll)
                sc_ = score(cc)
                if sc_ > best[0] + LENS_EVIDENCE: best = (sc_, cc)
            cams[i] = best[1]; tot.append(best[0])
        progress(f"fitted against the others {ps + 1}: outline match " + " ".join(f"{t:.2f}" for t in tot) +
                 " | angles " + " ".join(f"{c.th:.0f}/{c.el:.0f}/{c.roll:.0f}" for c in cams))
    return cams

def surface(cams, masks, lo, hi, n=320, keep=200_000, miss=0):
    from scipy.ndimage import gaussian_filter, map_coordinates
    from skimage.measure import marching_cubes
    occ, ax, st = carve(cams, masks, lo, hi, n, miss)
    # smooth enough that the voxel steps are gone: stepped surfaces give stepped normals, and the
    # colours then flip between photos step by step (a lattice over the paint)
    f = gaussian_filter(np.pad(occ, 4).astype(np.float32), 2.0)
    V, F, Nn, _ = marching_cubes(f, 0.5)
    V = lo + (V - 4 + 0.5) * st
    Nn = Nn / (np.linalg.norm(Nn, axis=1, keepdims=True) + 1e-9)
    # outward: scikit-image has changed which way its normals point between versions, so look which
    # side of the surface is empty (pointing inward, every photo's colours land on the wrong side)
    Vv = (V - lo) / st + 4 - 0.5
    if map_coordinates(f, (Vv + Nn).T, order=1).mean() > map_coordinates(f, (Vv - Nn).T, order=1).mean():
        Nn = -Nn
    # points spread evenly over the surface itself: marching-cubes corners sit in rows one voxel
    # apart, and discs sized to the spacing along a row leave see-through gaps between rows
    rng = np.random.default_rng(0)
    A = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    m = 4 * keep
    tri = rng.choice(len(F), m, p=A / A.sum())
    r1, r2 = rng.random(m), rng.random(m)
    flip = r1 + r2 > 1; r1[flip], r2[flip] = 1 - r1[flip], 1 - r2[flip]
    w = np.stack([1 - r1 - r2, r1, r2], 1)
    P = np.einsum("nk,nkd->nd", w, V[F[tri]]); NP = np.einsum("nk,nkd->nd", w, Nn[F[tri]])
    NP /= np.linalg.norm(NP, axis=1, keepdims=True) + 1e-9
    cell = np.sqrt(A.sum() / keep)                           # about one point per cell of the surface
    key = np.floor((P - P.min(0)) / (cell * 0.75)).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    V, Nn = P[idx], NP[idx]
    return V, Nn, st

def colour(V, N, cams, imgs, masks):
    col = np.zeros((len(V), 3), np.uint8); best = np.full(len(V), -1.0)
    for c, im, m in zip(cams, imgs, masks):
        u, v, z = c.project(V); ok = (u >= 0) & (u < c.w - 1) & (v >= 0) & (v < c.h - 1) & (z > 0)
        ui, vi = u.astype(int), v.astype(int)
        zb = np.full((c.h, c.w), np.inf)
        np.minimum.at(zb, (vi[ok], ui[ok]), z[ok])
        R, t = c.Rt(); C = -R.T @ t
        dirc = C - V; dirc /= np.linalg.norm(dirc, axis=1, keepdims=True)
        sc = (N * dirc).sum(1)
        vis = np.zeros(len(V), bool)
        tol = 0.02 * np.ptp(V, 0).max()
        vis[ok] = (z[ok] <= zb[vi[ok], ui[ok]] + tol) & m[vi[ok], ui[ok]]
        up = vis & (sc > best)
        col[up] = im[vi[up], ui[up], :3][:, ::-1]; best[up] = sc[up]
    return col, best


def colours_agree(cams, imgs, masks, V, N, *, blur=0.03, shift=0.04, apart=100.0, facing=0.2) -> float:
    """How well the photos agree on what is where on the shape: the summed match of the colours that
    two neighbouring photos give the same surface points, weighted by how much surface they share.

    Outlines can't tell front from back (a car's outline from the front-left is nearly its outline
    from the rear-left), but the colours can: with the cameras put round the wrong way, headlights
    land on tail-lights. Each photo is blurred and centred first, so a slightly fat shape, shadows
    and different light don't matter."""
    tol = 0.02 * np.ptp(V, 0).max(); seen = []
    for c, im, m in zip(cams, imgs, masks):
        b = _bbox(m); size = max(b[2] - b[0], b[3] - b[1]); r = max(1.0, blur * size)
        w = cv2.GaussianBlur(m.astype(np.float32), (0, 0), r) + 1e-6
        lab = cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2LAB).astype(np.float32)
        lab = np.stack([cv2.GaussianBlur(lab[..., k] * m, (0, 0), r) / w for k in range(3)], -1)
        u, v, z = c.project(V)
        ok = (u >= 0) & (u < c.w - 1) & (v >= 0) & (v < c.h - 1) & (z > 0)
        ui, vi = u.astype(int), v.astype(int); q = max(1, int(size / 200))
        zb = np.full((c.h // q + 2, c.w // q + 2), np.inf)
        np.minimum.at(zb, (vi[ok] // q, ui[ok] // q), z[ok])
        R, t = c.Rt(); d = -R.T @ t - V; d /= np.linalg.norm(d, axis=1, keepdims=True); f = (N * d).sum(1)
        vis = np.zeros(len(V), bool)
        vis[ok] = z[ok] <= zb[vi[ok] // q, ui[ok] // q] + tol
        seen.append((lab, ui, vi, vis & (f > facing), f, size, m))

    def pick(s, k, dx, dy):
        x = np.clip(s[1][k] + int(dx * s[5]), 0, s[6].shape[1] - 1)
        y = np.clip(s[2][k] + int(dy * s[5]), 0, s[6].shape[0] - 1)
        return s[0][y, x], s[6][y, x]
    total = 0.0
    for i in range(len(cams)):
        for j in range(i + 1, len(cams)):
            if abs((cams[i].th - cams[j].th + 180) % 360 - 180) > apart:
                continue
            a, b = seen[i], seen[j]; k = np.flatnonzero(a[3] & b[3])
            if len(k) < 0.0015 * len(V):
                continue
            w0 = np.minimum(a[4], b[4])[k]; x0, ma = pick(a, k, 0, 0); best = -1.0
            for dx in np.linspace(-shift, shift, 5):
                for dy in np.linspace(-shift / 2, shift / 2, 3):
                    y0, mb = pick(b, k, dx, dy); w = w0 * ma * mb
                    if w.sum() < 0.6 * w0.sum():
                        continue
                    w = w / w.sum(); x = x0 - w @ x0; y = y0 - w @ y0
                    best = max(best, float((w @ (x * y)).sum() / np.sqrt((w @ (x * x)).sum() * (w @ (y * y)).sum() + 1e-9)))
            total += best * np.sqrt(len(k) / len(V))
    return total


# ───────────────────────────────────────────── whole build
@dataclass
class AngleBuild:
    out: str                  # COLMAP folder, hidden side filled
    angles: List[float]       # fitted shot angles
    heights: List[float]      # fitted camera heights (degrees above)
    match: List[float]        # outline match (IoU) per photo
    points: int
    mirrored: int


def _rgba(path: str, shape=None) -> Optional[np.ndarray]:
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        return None
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGRA)
    elif im.shape[2] == 3:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2BGRA)
    return im


def outline_match(cams, masks, X, st) -> List[float]:
    out = []
    for c, m in zip(cams, masks):
        fp = _footprint(c, X, st * c.f / c.D * 0.7)
        out.append(float((fp & m).sum() / max((fp | m).sum(), 1)))
    return out


def refine_depth(V, N, cams, imgs, masks, *, depth=0.2, steps=17, lam=0.3, margin=6.0, k=24, progress=None):
    """Pull the carved surface in where the photos say it is too fat.

    An outline-carved shape is the largest shape the outlines allow: between two photos it bulges
    (the corners of a rear bumper, the hollow under a sill). A point on a bulge is seen at different
    spots of the car in each photo, so the colours disagree. For each point, try depths inward
    along its normal and keep the one where the photos that face it agree best; then smooth the
    depths over neighbours so the surface stays whole. Only ever moves inward: the outlines still
    hold. Returns the moved points and how far each moved."""
    from scipy.spatial import cKDTree
    pr = progress or (lambda m: None)
    labs = [cv2.GaussianBlur(cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2LAB).astype(np.float32), (0, 0), 1.2)
            for im in imgs]
    ds = np.linspace(0.0, depth, steps)
    best_cost = np.full(len(V), np.inf); best_d = np.zeros(len(V))
    centres = [c.D * c.basis()[0] + c.a * c.basis()[1] + c.b * c.basis()[2] for c in cams]
    facing = []
    for C in centres:
        ray = C[None, :] - V; ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        facing.append(np.einsum("ni,ni->n", ray, N))
    facing = np.stack(facing, 1)                                   # (n, views)
    for d in ds:
        X = V - d * N
        S = np.zeros((len(V), 3)); S2 = np.zeros(len(V)); W = np.zeros(len(V))
        for j, (c, lab, m) in enumerate(zip(cams, labs, masks)):
            u, v, z = c.project(X)
            ok = (facing[:, j] > 0.3) & (z > 0) & (u >= 0) & (u < c.w - 1) & (v >= 0) & (v < c.h - 1)
            ui, vi = np.round(u[ok]).astype(int), np.round(v[ok]).astype(int)
            inm = m[vi, ui]
            idx = np.nonzero(ok)[0][inm]
            col = lab[vi[inm], ui[inm]]
            w = facing[idx, j]
            S[idx] += w[:, None] * col; S2[idx] += w * (col ** 2).sum(1); W[idx] += w
        cnt = np.zeros(len(V))
        for j in range(len(cams)):
            cnt += facing[:, j] > 0.3
        ok = W > 0
        var = np.full(len(V), np.inf)
        var[ok] = S2[ok] / W[ok] - ((S[ok] / W[ok, None]) ** 2).sum(1)
        cost = np.sqrt(np.maximum(var, 0)) + lam * 100 * d       # Lab units; a small pull to stay put
        cost[cnt < 2] = np.inf
        if d == 0:
            cost0 = cost.copy()
        better = cost < best_cost
        best_cost[better] = cost[better]; best_d[better] = d
    # move only where the photos clearly agree better further in (plain paint agrees everywhere)
    best_d[~np.isfinite(best_cost) | ~(best_cost < cost0 - margin)] = 0.0
    # points on any photo's outline are held by that outline: they stay
    for j, (c, m) in enumerate(zip(cams, masks)):
        edge = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3) < 3
        u, v, z = c.project(V)
        ok = (np.abs(facing[:, j]) < 0.35) & (u >= 0) & (u < c.w) & (v >= 0) & (v < c.h)
        rim = np.zeros(len(V), bool); rim[ok] = edge[v[ok].astype(int), u[ok].astype(int)]
        best_d[rim] = 0.0
    tree = cKDTree(V)
    _, nb = tree.query(V, k=k, workers=-1)
    for _ in range(3):                                             # smooth: a whole surface, not speckle
        best_d = np.median(best_d[nb], axis=1)
    pr(f"pulled in {np.mean(best_d > 0.02) * 100:.0f}% of the surface (up to {best_d.max():.2f})")
    return V - best_d[:, None] * N, best_d


def build_from_angles(cutouts: Sequence[str], angles: Sequence[float], out_dir: str, *,
                      symmetric: bool = True, detail: int = 320, refine: bool = True,
                      fixed_camera: bool = False, leave_out: Optional[Sequence[Optional[np.ndarray]]] = None,
                      trim: bool = True,
                      progress: Optional[Callable[[float, str], None]] = None) -> AngleBuild:
    """Cut-out photos (PNG with transparency, object kept) + their shot angles → COLMAP folder.

    leave_out: per photo, None or a mask (True = leave out) of something in front of the object,
    such as a reviewer. It still counts as the object's outline, but its colour is never used:
    the export gets masks/ (white = use) for it and for its mirrored copy.

    Raises ValueError when there are too few photos or a cut-out is empty."""
    from .complete import View, write_model, fill_hidden_side
    pr = progress or (lambda f, m: None)
    if len(cutouts) < 2:
        raise ValueError("Give at least 2 photos with their shot angles (3 or more is much better).")
    imgs, masks = [], []
    for p in cutouts:
        im = _rgba(p)
        if im is None:
            raise ValueError(f"Couldn't open {Path(p).name}.")
        m = clean_mask(im[..., 3])
        if m.sum() < 200 or m.all():
            raise ValueError(f"{Path(p).name} has no cut-out: cut the object out of it first.")
        imgs.append(im); masks.append(m)
    miss = 0      # every outline counts: forgiving one fattens the shape between photos (wedges)
    angles = [float(a) % 360 for a in angles]
    sides = np.sin(np.radians(angles))
    tries = [angles]
    if (sides > 0.3).any() and (sides < -0.3).any():
        tries.append([(-a) % 360 for a in angles])   # both sides shot: check which way it turned
    found = []
    for k, ang in enumerate(tries):
        pr(0.05 + 0.3 * k / len(tries), "Placing the cameras at your shot angles"
           + (" (checking which way it turned)" if len(tries) > 1 else ""))
        cams, lo, hi = place_any_lens(masks, ang, symmetric=symmetric, miss=miss, fixed_camera=fixed_camera,
                             progress=lambda m: pr(0.05 + 0.3 * (k + 0.5) / len(tries), "Placing the cameras: " + m))
        mc, mm = mirrored(cams, masks, [c.th for c in cams]) if symmetric else ([], [])
        occ, ax, st0 = carve(cams + mc, masks + mm, lo, hi, 90, miss)
        X = _shell(occ, ax)
        sc = float(np.mean(outline_match(cams, masks, X, st0))) if len(X) else 0.0
        col = 0.0
        if len(tries) > 1 and len(X) >= 50:
            V, N, _ = surface(cams + mc, masks + mm, lo, hi, n=160, keep=40_000, miss=miss)
            col = colours_agree(cams, imgs, masks, V, N)
        found.append((sc, col, cams, lo, hi, k))
    best = max(found, key=lambda x: x[0])
    if len(found) > 1:
        by_colour = max(found, key=lambda x: x[1])
        other = min(x[1] for x in found)
        if by_colour[1] > 0 and by_colour[1] >= 1.2 * max(other, 0.0) and by_colour[0] >= best[0] - 0.05:
            best = by_colour                         # the colours say it clearly; outlines barely differ
    _, _, cams, lo, hi, flipped = best
    if trim:
        pr(0.4, "Trimming background off the cut-outs")
        masks, trimmed = trim_to_others(cams, masks, [c.th for c in cams], lo, hi, symmetric=symmetric,
                                        progress=lambda m: pr(0.4, m))
        if max(trimmed) > 0.01:                    # the cameras were fitted to the untrimmed outlines
            cams = refine_each(cams, masks, [c.th for c in cams], lo, hi, symmetric=symmetric, miss=miss,
                               passes=1, set_lens=float(np.median([c.f / max(c.w, c.h) for c in cams])),
                               progress=lambda m: pr(0.42, "Placing the cameras again: " + m))
            for im, m in zip(imgs, masks):         # trimmed parts become see-through in the export
                im[..., 3] = np.where(cv2.resize(m.astype(np.uint8), (im.shape[1], im.shape[0]),
                                                 interpolation=cv2.INTER_NEAREST) > 0, im[..., 3], 0)
    else:
        trimmed = [0.0] * len(masks)
    pr(0.45, "Carving the shape from the outlines")
    mc, mm = mirrored(cams, masks, [c.th for c in cams]) if symmetric else ([], [])
    V, N, st = surface(cams + mc, masks + mm, lo, hi, n=detail, miss=miss)
    if refine:
        pr(0.6, "Pulling the shape in where the photos disagree")
        th = [c.th for c in cams]
        mi = [i for i, a in enumerate(th) if min(abs((-a - b + 180) % 360 - 180) for b in th) >= 20.0]
        V, _ = refine_depth(V, N, cams + mc, imgs + [imgs[i][:, ::-1] for i in mi], masks + mm,
                            progress=lambda m: pr(0.65, m))
    score = outline_match(cams, masks, V, st)
    lo_ = [None] * len(imgs) if leave_out is None else list(leave_out) + [None] * (len(imgs) - len(leave_out))
    lo_ = [None if L is None or not np.any(L) else
           cv2.resize(np.asarray(L).astype(np.uint8), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
           for L, im in zip(lo_, imgs)]
    col, best = colour(V, N, cams, imgs, [m & ~L if L is not None else m for m, L in zip(masks, lo_)])
    out = Path(out_dir)
    raw = out.parent / (out.name + "_angles")
    shutil.rmtree(raw, ignore_errors=True); (raw / "images").mkdir(parents=True)
    views = []
    for i, (p, c, im) in enumerate(zip(cutouts, cams, imgs)):
        name = f"{i:02d}_{Path(p).stem}.png"
        cv2.imwrite(str(raw / "images" / name), im)
        R, t = c.Rt(); views.append(View(name, c.K(), R, t, c.w, c.h, i + 1))
    write_model(raw, views, V, col)
    pr(0.8, "Filling the side nobody shot (mirror)")
    shutil.rmtree(out, ignore_errors=True)
    if symmetric:
        fr = fill_hidden_side(str(raw), str(out), plane=(np.array([0, 1.0, 0]), 0.0), add_points=False)
        n_m = int(fr.mirrored or 0) if fr.out else 0
        if not fr.out:
            shutil.copytree(raw, out)
    else:
        shutil.copytree(raw, out); n_m = 0
    shutil.rmtree(raw, ignore_errors=True)
    n_left = 0
    for i, (p, L) in enumerate(zip(cutouts, lo_)):
        if L is None:
            continue
        name = f"{i:02d}_{Path(p).stem}.png"
        keep = np.where(L, 0, 255).astype(np.uint8)
        (out / "masks").mkdir(exist_ok=True)
        cv2.imwrite(str(out / "masks" / name), keep)
        if (out / "images" / ("mirror_" + name)).exists():
            cv2.imwrite(str(out / "masks" / ("mirror_" + name)), keep[:, ::-1])
        n_left += 1
    (out / "shot_angles.json").write_text(json.dumps({
        "photos": [Path(p).name for p in cutouts], "angles_given": [float(a) for a in angles],
        "angles": [round(c.th, 1) for c in cams], "heights": [round(c.el, 1) for c in cams],
        "outline_match": [round(s, 3) for s in score], "points": int(len(V)), "mirrored": n_m,
        "turned_the_other_way": bool(flipped), "photos_with_parts_left_out": n_left,
        "lens": [round(c.f / max(c.w, c.h), 2) for c in cams],
        "background_trimmed": [round(x, 3) for x in trimmed]}, indent=2))
    pr(1.0, "Done")
    return AngleBuild(str(out), [c.th for c in cams], [c.el for c in cams], score, int(len(V)), n_m)


def keep_whole_photos(out_dir: str, photos: Sequence[str]) -> int:
    """Swap the cut-outs in a shot-angle export for the whole photos they came from.

    The cameras were placed from the object's outline; this keeps every photo whole in
    images/ (and its mirrored copy flipped), and writes masks/ (white = the object, as you
    selected it, black = the rest) so splats and Brush still use only the object. Anything
    you marked to leave out stays black. `photos` are the whole photos in the order they
    were given to build_from_angles. Returns how many photos were swapped."""
    out = Path(out_dir)
    info = out / "shot_angles.json"
    given = json.loads(info.read_text()).get("photos") if info.exists() else None
    if given is not None and len(given) != len(photos):
        raise ValueError("Give one whole photo for every photo that was placed.")
    n = 0
    for i, p in enumerate(photos):
        name = f"{i:02d}_{Path(given[i] if given else p).stem}.png"   # named after the cut-out it replaces
        cut = cv2.imread(str(out / "images" / name), cv2.IMREAD_UNCHANGED)
        whole = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if cut is None or whole is None or cut.ndim != 3 or cut.shape[2] != 4:
            continue
        h, w = cut.shape[:2]
        if whole.shape[:2] != (h, w):               # the cameras belong to the cut-out's size
            whole = cv2.resize(whole, (w, h), interpolation=cv2.INTER_AREA)
        keep = cut[..., 3] > 127
        old = out / "masks" / name
        if old.exists():                             # parts you marked to leave out stay out
            k_ = cv2.imread(str(old), cv2.IMREAD_GRAYSCALE)
            if k_ is not None and k_.shape == keep.shape:
                keep &= k_ > 127
        (out / "masks").mkdir(exist_ok=True)
        km = np.where(keep, 255, 0).astype(np.uint8)
        cv2.imwrite(str(out / "masks" / name), km)
        cv2.imwrite(str(out / "images" / name), whole)
        mir = out / "images" / ("mirror_" + name)
        if mir.exists():
            cv2.imwrite(str(mir), whole[:, ::-1])
            cv2.imwrite(str(out / "masks" / ("mirror_" + name)), km[:, ::-1])
        n += 1
    if info.exists() and n:
        d = json.loads(info.read_text())
        d["whole_photos"] = n
        info.write_text(json.dumps(d, indent=2))
    return n


def preview(out_dir: str, path: str, side: int = 700) -> str:
    """From above: the shape's points, real cameras (green) and mirrored ones (magenta), with their angles."""
    from .complete import load_model
    _, views, P, _ = load_model(out_dir)
    img = np.full((side, side, 3), 255, np.uint8)
    C = np.array([v.C for v in views])
    allp = np.vstack([P[:, :2], C[:, :2]])
    c0 = (allp.max(0) + allp.min(0)) / 2; ext = np.ptp(allp, 0).max() * 1.1 + 1e-9
    to = lambda q: (((q[:, :2] - c0) / ext + 0.5) * side).astype(int)
    for (x, y) in to(P[::max(1, len(P) // 30000)]):
        img[np.clip(side - 1 - y, 0, side - 1), np.clip(x, 0, side - 1)] = (150, 150, 150)
    ctr = to(np.zeros((1, 3)))[0]
    for v, (x, y) in zip(views, to(C)):
        col = (200, 0, 200) if v.name.startswith("mirror") else (0, 150, 0)
        cv2.line(img, (x, side - 1 - y), (ctr[0], side - 1 - ctr[1]), col, 1)
        cv2.circle(img, (x, side - 1 - y), 7, col, -1)
    return path if cv2.imwrite(path, img) else ""

