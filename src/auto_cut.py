"""
Cut the subject out of every photo by itself, for two kinds of footage (CPU only, no AI):

still_camera: the camera stays put and the subject moves (a car driving past, a turntable,
    a person walking through). What every frame shares is the background; what differs
    from it is the subject. Its shadow can be left out. With a turntable the middle of the
    picture is never empty, so give a photo of the empty scene (background=...).

walk_around: the camera walks round the subject (a 360 of a car). The photos are aligned
    first; the subject is what every camera is pointed at. Its 3D points are found round
    the spot where the cameras' view lines meet, the floor under it is taken away, and its
    outline in each photo is sharpened on the photo's own edges.

Both return {path: mask} with 1 = subject, at each photo's own size. The masks can be
fixed by hand afterwards with the brush, and written as transparent PNGs like any cut-out.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import cv2
import numpy as np

from .masking import WORK_SIDE, _clean

Progress = Optional[Callable[[float, str], None]]


def _read(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"can't read {path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return np.ascontiguousarray(img[:, :, :3])


def _fill_holes(m: np.ndarray) -> np.ndarray:
    h, w = m.shape
    ff = m.copy() * 255
    pad = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, pad, (0, 0), 255) if ff[0, 0] == 0 else None
    holes = (ff == 0)
    return (m.astype(bool) | holes).astype(np.uint8)


# ─────────────────────────────────────────────── still camera


def _gains(frames: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Each frame's brightness against the background (auto exposure flickers), from
    the pixels that look like background."""
    out = np.ones((len(frames), 3))
    for i, f in enumerate(frames):
        r = f.reshape(-1, 3) / np.maximum(bg.reshape(-1, 3), 4.0)
        out[i] = np.median(r, 0)
    return out


def _ncc(a: np.ndarray, b: np.ndarray, k: int = 7) -> np.ndarray:
    """Local match of two grey pictures' texture (1 = same pattern, whatever the brightness)."""
    box = lambda x: cv2.boxFilter(x, -1, (k, k))
    ma, mb = box(a), box(b)
    va, vb = box(a * a) - ma * ma, box(b * b) - mb * mb
    cov = box(a * b) - ma * mb
    return cov / np.sqrt(np.maximum(va, 1e-3) * np.maximum(vb, 1e-3))


def _flat(x: np.ndarray, k: int = 7) -> np.ndarray:
    m = cv2.boxFilter(x, -1, (k, k))
    return (cv2.boxFilter(x * x, -1, (k, k)) - m * m) < 4.0


def still_camera(paths: Sequence[str], progress: Progress = None, *, background: Optional[str] = None,
                 keep_shadow: bool = False, strength: float = 1.0, side: int = 640) -> Dict[str, np.ndarray]:
    """Subject masks for photos taken from one fixed spot. background: a photo of the
    empty scene (needed when the subject never leaves the middle, like a turntable).
    strength: higher cuts more tightly (less background left in), lower keeps more."""
    pr = progress or (lambda f, m: None)
    paths = list(paths)
    if not paths:
        return {}
    if background is None and len(paths) < 3:
        raise ValueError("A still camera needs at least 3 photos, or a photo of the empty scene (background).")
    full = [_read(p) for p in paths]
    H0, W0 = full[0].shape[:2]
    s = min(1.0, side / max(H0, W0))
    w, h = max(8, round(W0 * s)), max(8, round(H0 * s))
    small = np.stack([cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) for f in full]).astype(np.float32)
    pr(0.1, "Finding the background")
    if background is not None:
        bg = cv2.resize(_read(background), (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    else:
        bg = np.median(small, 0)
    g = _gains(small, bg)
    small = np.clip(small / g[:, None, None, :], 0, 255)
    if background is None:
        bg = np.median(small, 0)                    # again, now the frames agree on brightness
    bg_b = cv2.GaussianBlur(bg, (0, 0), 1.2)
    bg_lab = cv2.cvtColor(bg_b.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    diffs = []
    for f in small:
        lab = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), 1.2).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
        diffs.append(lab - bg_lab)
    D = np.stack(diffs)                                       # n, h, w, 3 (L, a, b differences)
    dist = np.sqrt(D[..., 0] ** 2 + D[..., 1] ** 2 + D[..., 2] ** 2)
    # how much each pixel moves about in the frames where it's background (noise, leaves, water)
    noise = np.median(np.abs(dist - np.median(dist, 0)), 0)
    noise = cv2.GaussianBlur(noise, (0, 0), 3)
    # where the subject stands in every frame (a turntable) its own changes look like noise: cap it
    noise = np.minimum(noise, 3.0 * float(np.median(noise)) + 1.0)
    lo = np.maximum(9.0, 2.5 * noise) * strength
    hi = np.maximum(24.0, 5.0 * noise) * strength
    out: Dict[str, np.ndarray] = {}
    r = max(2, round(0.012 * max(w, h)))
    for i, p in enumerate(paths):
        d = dist[i]
        f8 = small[i].astype(np.uint8)
        L_bg = bg_lab[..., 0]; L_f = L_bg + D[i, ..., 0]
        ratio = (L_f + 1) / (L_bg + 1)
        chroma = np.sqrt(D[i, ..., 1] ** 2 + D[i, ..., 2] ** 2)
        if keep_shadow:
            shadow = np.zeros_like(d, bool)
        else:
            # a shadow darkens the ground but keeps its colour and its pattern; a dark car over it doesn't
            same_pattern = _ncc(L_f, L_bg) > 0.55
            same_pattern |= _flat(L_bg) & _flat(L_f)          # plain ground: nothing to compare
            shadow = (ratio > 0.3) & (ratio < 0.93) & (chroma < 7) & same_pattern
        # where the ground's pattern is gone (a plain dark tyre over textured tarmac), even a small change counts
        lost = (_ncc(L_f, L_bg) < 0.2) & ~_flat(L_bg) & (d > 0.5 * lo)
        cand = ((d > lo) | lost) & ~shadow
        strong = (d > hi) & ~shadow
        cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        if cand.sum() < 0.002 * w * h:
            out[p] = np.zeros((H0, W0), np.uint8)
            pr(0.1 + 0.9 * (i + 1) / len(paths), f"Cut-out {i + 1}/{len(paths)}: nothing moved")
            continue
        cand = _clean(cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((2 * r + 1, 2 * r + 1), np.uint8)))
        gc = np.full((h, w), cv2.GC_BGD, np.uint8)
        band = cv2.dilate(cand, np.ones((4 * r + 1, 4 * r + 1), np.uint8))
        gc[band > 0] = cv2.GC_PR_BGD
        gc[cand > 0] = cv2.GC_PR_FGD
        # GrabCut only settles the edges: deep inside the change is the subject, whatever its colour
        # (a silver wheel stays even though the ground is grey too)
        sure = cv2.erode((strong & (cand > 0)).astype(np.uint8), np.ones((r + 1, r + 1), np.uint8))
        gc[sure > 0] = cv2.GC_FGD
        gc[shadow & (band > 0) & (sure == 0)] = cv2.GC_PR_BGD
        m = cand
        if (gc == cv2.GC_FGD).any() and (gc == cv2.GC_BGD).any():
            bgm, fgm = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
            try:
                cv2.grabCut(f8, gc, None, bgm, fgm, 4, cv2.GC_INIT_WITH_MASK)
                m = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
            except cv2.error:
                pass
            # GrabCut goes by colour, so it drops a silver wheel when the ground is grey too. Put back what
            # it dropped that's clearly different from the empty scene and not just darker (a shadow is)
            darker = (ratio < 0.97) & (chroma < 9)
            back = ((m == 0) & (cand > 0) & (d > lo) & ~darker).astype(np.uint8)
            back = cv2.morphologyEx(back, cv2.MORPH_CLOSE, np.ones((2 * r + 1, 2 * r + 1), np.uint8)) & cand & (m == 0)
            n, lab, st, _ = cv2.connectedComponentsWithStats(back, 8)
            near = cv2.dilate(m, np.ones((3, 3), np.uint8))
            # only inside the subject's own outline (wheels, dark trim): a patch off to the side is ground
            # that looks changed because the subject stood there in other frames
            hull = np.zeros_like(m)
            pts = cv2.findNonZero(m)
            if pts is not None:
                cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
                hull = cv2.dilate(hull, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
            for k in range(1, n):
                blob = lab == k
                if (st[k, cv2.CC_STAT_AREA] >= 0.0005 * w * h and (near[blob] > 0).any()
                        and hull[blob].mean() > 0.7):
                    m[blob] = 1
        m = _fill_holes(_clean(m))
        out[p] = (cv2.resize(m * 255, (W0, H0), interpolation=cv2.INTER_LINEAR) > 127).astype(np.uint8)
        pr(0.1 + 0.9 * (i + 1) / len(paths), f"Cut-out {i + 1}/{len(paths)}")
    return out


# ─────────────────────────────────────────────── walking round


def view_centre(R: Sequence[np.ndarray], t: Sequence[np.ndarray]) -> np.ndarray:
    """The point nearest to every camera's line of sight (where they're all pointed)."""
    A = np.zeros((3, 3)); b = np.zeros(3)
    for Ri, ti in zip(R, t):
        Ri = np.asarray(Ri, float)
        C = -Ri.T @ np.asarray(ti, float).ravel()
        d = Ri[2] / np.linalg.norm(Ri[2])
        P = np.eye(3) - np.outer(d, d)
        A += P; b += P @ C
    return np.linalg.lstsq(A, b, rcond=None)[0]


def subject_points(points: np.ndarray, centre: np.ndarray, up: np.ndarray, rad: float, dist: float) -> np.ndarray:
    """The 3D points of what the cameras point at: near the centre, above the floor it stands on."""
    rel = points - centre
    h = rel @ up
    flat = np.linalg.norm(rel - np.outer(h, up), axis=1)
    near = flat < rad
    if near.sum() < 30:
        return points[:0]
    # the floor: the most crowded height in the lower part of what's near (a road, a table, a turntable)
    hn = h[near]
    lo_, hi_ = np.percentile(hn, [1, 99])
    bins = np.linspace(lo_, hi_, 81)
    cnt, _ = np.histogram(hn, bins)
    low = (bins[:-1] + bins[1:]) / 2 <= np.median(hn)
    floor = float(((bins[:-1] + bins[1:]) / 2)[low][np.argmax(cnt[low])]) if low.any() else lo_
    keep = near & (h > floor + 0.02 * dist) & (h < floor + 1.5 * rad)
    P = points[keep]
    if len(P) > 40:
        # stray points (a bad match far off) would stretch the outline: keep those with neighbours close by
        from scipy.spatial import cKDTree
        dk, _ = cKDTree(P).query(P, k=min(9, len(P)))
        d8 = dk[:, -1]
        P = P[d8 < np.median(d8) * 3.0]
    return P


def outline(obj: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray, img: np.ndarray) -> np.ndarray:
    """The subject's outline in one photo: the hull of its 3D points there (fills the dark,
    plain parts that have few points, like bumpers and tyres), its edges settled on the photo."""
    h, w = img.shape[:2]
    X = obj @ R.T + t
    X = X[X[:, 2] > 1e-6]
    m = np.zeros((h, w), np.uint8)
    if len(X) < 10:
        return m
    uv = X @ K.T
    uv = (uv[:, :2] / uv[:, 2:3]).astype(np.float32)
    cv2.fillConvexPoly(m, cv2.convexHull(uv).astype(np.int32), 1)
    if not m.any():
        return m
    e = max(3, int(0.03 * np.sqrt(m.sum())))           # band width from the subject's size here
    sure = cv2.erode(m, np.ones((2 * e + 1, 2 * e + 1), np.uint8))
    grown = cv2.dilate(m, np.ones((2 * e + 1, 2 * e + 1), np.uint8))
    gc = np.full((h, w), cv2.GC_BGD, np.uint8)
    gc[grown > 0] = cv2.GC_PR_BGD; gc[m > 0] = cv2.GC_PR_FGD; gc[sure > 0] = cv2.GC_FGD
    # the projected points themselves are the subject
    for x, y in uv.astype(int):
        if 0 <= x < w and 0 <= y < h:
            gc[y, x] = cv2.GC_FGD
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(img, gc, None, bg, fg, 3, cv2.GC_INIT_WITH_MASK)
        m = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    except cv2.error:
        pass
    return _clean(m)


def walk_around(paths: Sequence[str], progress: Progress = None, *, scene=None, points: Optional[np.ndarray] = None,
                size: float = 0.45) -> Dict[str, np.ndarray]:
    """Subject masks for photos taken walking round it. Aligns the photos unless an aligned
    scene (anything with paths, K, R, t, size, e.g. masking.views_of(rec)) and its 3D
    points are given. size: how big the subject is, as a share of the cameras' distance
    to it (0.45 suits a car filling about half the picture)."""
    from .masking import views_of
    pr = progress or (lambda f, m: None)
    paths = list(paths)
    if scene is None or points is None:
        from .sfm import IncrementalSfM
        pr(0.0, "Lining the photos up")
        rec = IncrementalSfM(progress=lambda f, m: pr(0.6 * f, m)).run(paths)
        scene = views_of(rec)
        points = np.array([t.xyz for t in rec.points], float).reshape(-1, 3)
    if len(scene.paths) < 3 or points is None or len(points) < 50:
        raise ValueError("Too few photos lined up to find the subject from all sides.")
    c = view_centre(scene.R, scene.t)
    cams = np.array([-np.asarray(R).T @ np.asarray(t).ravel() for R, t in zip(scene.R, scene.t)])
    dist = float(np.median(np.linalg.norm(cams - c, axis=1)))
    rad = size * dist
    ups = [-np.asarray(R)[1] for R in scene.R]
    up = np.mean(ups, 0); up /= np.linalg.norm(up) + 1e-12
    obj = subject_points(points, c, up, rad, dist)
    if len(obj) < 30:
        raise ValueError("Couldn't find the subject the cameras point at.")
    pr(0.65, "Finding the subject's outline in every photo")
    from .masking import _load
    masks = {}
    for i, p in enumerate(scene.paths):
        img, s = _load(p)
        K = np.asarray(scene.K[i], float).copy(); K[:2] *= s
        masks[p] = outline(obj, K, np.asarray(scene.R[i]), np.asarray(scene.t[i]).ravel(), img)
        pr(0.65 + 0.35 * (i + 1) / len(scene.paths), f"Subject outline {i + 1}/{len(scene.paths)}")
    out: Dict[str, np.ndarray] = {}
    for p, m in masks.items():
        H0, W0 = cv2.imread(p, cv2.IMREAD_UNCHANGED).shape[:2]
        m = _fill_holes(m.astype(np.uint8))
        out[p] = (cv2.resize(m * 255, (W0, H0), interpolation=cv2.INTER_LINEAR) > 127).astype(np.uint8)
    for p in paths:                     # photos that didn't line up get nothing (fix them with the brush)
        out.setdefault(p, None)
    return out


def save(masks: Dict[str, Optional[np.ndarray]], out_dir: str) -> List[str]:
    """Write each photo with its mask as a transparent PNG (what the rest of Alignner reads)."""
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    written = []
    for p, m in masks.items():
        if m is None:
            continue
        img = _read(p)
        q = out / (Path(p).stem + ".png")
        cv2.imwrite(str(q), np.dstack([img, (m > 0).astype(np.uint8) * 255]))
        written.append(str(q))
    return written
