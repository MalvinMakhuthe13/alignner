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
    th: float; el: float; D: float; a: float; b: float; f: float; w: int; h: int
    def basis(self):
        t, e = np.radians(self.th), np.radians(self.el)
        d = np.array([np.cos(t) * np.cos(e), np.sin(t) * np.cos(e), np.sin(e)])
        r = np.cross([0, 0, 1.0], d); r /= np.linalg.norm(r); u = np.cross(d, r)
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
    return cam

def _bbox(m):
    ys, xs = np.nonzero(m); return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], float)

def _footprint(cam, X, rad):
    u, v, z = cam.project(X); img = np.zeros((cam.h, cam.w), np.uint8)
    ok = (z > 0) & (u >= 0) & (u < cam.w) & (v >= 0) & (v < cam.h)
    img[v[ok].astype(int), u[ok].astype(int)] = 1
    r = max(1, int(np.ceil(rad))); return cv2.dilate(img, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0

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
        mc.append(Cam(-c.th, c.el, c.D, -c.a, c.b, c.f, c.w, c.h)); mm.append(m[:, ::-1])
    return mc, mm

def place(masks, angles, *, rounds=3, el0=6.0, symmetric=True, miss=0, progress=None):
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
        c = Cam(a, el0, 10, 0, 0, 8.0 * max(m.shape), m.shape[1], m.shape[0])
        cams.append(_fit_to_bbox(c, box, _bbox(m)))
    # one camera height for the set first (studio / turntable sets share it)
    bestE = (-1, el0)
    for e in np.arange(0, 21, 2.0):
        cs = [_fit_to_bbox(Cam(a, e, 10, 0, 0, c.f, c.w, c.h), box, _bbox(m)) for c, m, a in zip(cams, masks, angles)]
        mc, mm = mirrored(cs, masks, angles) if symmetric else ([], [])
        occ, ax, st = carve(cs + mc, masks + mm, lo, hi, 70, miss)
        X = np.stack(np.meshgrid(*ax, indexing="ij"), -1)[occ]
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
        X = np.stack(np.meshgrid(*ax, indexing="ij"), -1)[occ]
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
    return cams, lo, hi

def surface(cams, masks, lo, hi, n=320, keep=200_000, miss=0):
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes
    occ, ax, st = carve(cams, masks, lo, hi, n, miss)
    f = gaussian_filter(np.pad(occ, 2).astype(np.float32), 1.2)
    V, F, Nn, _ = marching_cubes(f, 0.5)
    V = lo + (V - 2 + 0.5) * st
    Nn = -Nn / (np.linalg.norm(Nn, axis=1, keepdims=True) + 1e-9)   # outward
    if len(V) > keep:
        idx = np.random.default_rng(0).choice(len(V), keep, replace=False); V, Nn = V[idx], Nn[idx]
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


def build_from_angles(cutouts: Sequence[str], angles: Sequence[float], out_dir: str, *,
                      symmetric: bool = True, detail: int = 320,
                      progress: Optional[Callable[[float, str], None]] = None) -> AngleBuild:
    """Cut-out photos (PNG with transparency, object kept) + their shot angles → COLMAP folder.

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
    miss = 1 if len(cutouts) >= 6 else 0          # enough photos to forgive one cut-out that lost a part
    angles = [float(a) % 360 for a in angles]
    sides = np.sin(np.radians(angles))
    tries = [angles]
    if (sides > 0.3).any() and (sides < -0.3).any():
        tries.append([(-a) % 360 for a in angles])   # both sides shot: check which way it turned
    best = None
    for k, ang in enumerate(tries):
        pr(0.05 + 0.3 * k / len(tries), "Placing the cameras at your shot angles"
           + (" (checking which way it turned)" if len(tries) > 1 else ""))
        cams, lo, hi = place(masks, ang, symmetric=symmetric, miss=miss,
                             progress=lambda m: pr(0.05 + 0.3 * (k + 0.5) / len(tries), "Placing the cameras: " + m))
        mc, mm = mirrored(cams, masks, [c.th for c in cams]) if symmetric else ([], [])
        occ, ax, st0 = carve(cams + mc, masks + mm, lo, hi, 90, miss)
        X = np.stack(np.meshgrid(*ax, indexing="ij"), -1)[occ]
        sc = float(np.mean(outline_match(cams, masks, X, st0))) if len(X) else 0.0
        if best is None or sc > best[0]:
            best = (sc, cams, lo, hi, k)
    _, cams, lo, hi, flipped = best
    pr(0.45, "Carving the shape from the outlines")
    mc, mm = mirrored(cams, masks, [c.th for c in cams]) if symmetric else ([], [])
    V, N, st = surface(cams + mc, masks + mm, lo, hi, n=detail, miss=miss)
    score = outline_match(cams, masks, V, st)
    col, best = colour(V, N, cams, imgs, masks)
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
    (out / "shot_angles.json").write_text(json.dumps({
        "photos": [Path(p).name for p in cutouts], "angles_given": [float(a) for a in angles],
        "angles": [round(c.th, 1) for c in cams], "heights": [round(c.el, 1) for c in cams],
        "outline_match": [round(s, 3) for s in score], "points": int(len(V)), "mirrored": n_m,
        "turned_the_other_way": bool(flipped)}, indent=2))
    pr(1.0, "Done")
    return AngleBuild(str(out), [c.th for c in cams], [c.el for c in cams], score, int(len(V)), n_m)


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

