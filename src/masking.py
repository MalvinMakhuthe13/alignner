"""
Mask the main object (the product) once, and find it in every other photo.

1. You draw a box round the object in one photo (or a few). GrabCut cuts it out inside
   the box (colour + edges, CPU only).
2. Its features are matched into every other photo; where the verified matches land
   outlines the object there, and GrabCut cuts it out inside that outline. Every photo
   that gets a good mask becomes a new reference, so the object is followed round the
   whole set (other shots, other locations).
3. Masked photos are written as transparent PNGs (lens data kept), which the rest of
   Alignner already understands: features, dense cloud, splats and the Brush export only
   use the object.

Auto mode (edited footage of one object in several places): the parts of the photos that
match across many different shots are the object, so the seeds come from those.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from . import ignore

WORK_SIDE = 1024           # masks are computed at this size, then scaled up


@dataclass
class _Feat:
    pts: np.ndarray        # keypoints at work size
    desc: np.ndarray
    scale: float           # work size / original
    img: np.ndarray        # work-size BGR


def _load(path: str) -> Tuple[np.ndarray, float]:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"can't read {path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img = img[:, :, :3]
    s = min(1.0, WORK_SIDE / max(img.shape[:2]))
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(img), s


def _features(path: str, n: int = 6000) -> _Feat:
    img, s = _load(path)
    sift = cv2.SIFT_create(n)
    keep = ignore.load_keep(path, (img.shape[1], img.shape[0]))        # what you marked to leave out
    kps, desc = sift.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                                      None if keep is None else keep.astype(np.uint8) * 255)
    pts = np.array([k.pt for k in kps], np.float32) if kps else np.zeros((0, 2), np.float32)
    if desc is not None:
        desc = np.sqrt(desc / (np.abs(desc).sum(1, keepdims=True) + 1e-7)).astype(np.float32)
    return _Feat(pts, desc if desc is not None else np.zeros((0, 128), np.float32), s, img)


# ─────────────────────────────────────────────── cutting out


def grabcut_box(img: np.ndarray, box: Tuple[int, int, int, int], iters: int = 5) -> np.ndarray:
    """Object mask (uint8 0/1) inside box (x0, y0, x1, y1), work-size image."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, x1 = sorted((max(0, x0), min(w - 1, x1))); y0, y1 = sorted((max(0, y0), min(h - 1, y1)))
    if x1 - x0 < 8 or y1 - y0 < 8:
        raise ValueError("box too small")
    m = np.zeros((h, w), np.uint8)
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(img, m, (x0, y0, x1 - x0, y1 - y0), bg, fg, iters, cv2.GC_INIT_WITH_RECT)
    return _clean(np.isin(m, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8))


def grabcut_poly(img: np.ndarray, poly, iters: int = 5) -> np.ndarray:
    """Object mask (uint8 0/1) inside a lasso drawn round it (points in work-size pixels):
    outside the lasso is background, inside is probably the object, so the cut follows the
    object's own edge and never spills out of what you drew."""
    h, w = img.shape[:2]
    pts = np.round(np.asarray(poly, np.float64)).astype(np.int32).reshape(-1, 2)
    if len(pts) < 3:
        raise ValueError("lasso needs at least three points")
    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1); pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
    inside = np.zeros((h, w), np.uint8)
    cv2.fillPoly(inside, [pts], 1)
    if inside.sum() < 64:
        raise ValueError("lasso too small")
    m = np.where(inside > 0, cv2.GC_PR_FGD, cv2.GC_BGD).astype(np.uint8)
    # a lasso is drawn close round the object: only a band along it is in doubt. Deep inside is
    # the object even where it looks like the background (a black roof against a dark wall)
    band = max(6.0, 0.08 * np.sqrt(float(inside.sum())))
    deep = cv2.distanceTransform(inside, cv2.DIST_L2, 5) > band
    m[deep] = cv2.GC_FGD
    if not (m == cv2.GC_BGD).any():                 # lasso round the whole photo: a thin frame is background
        m[[0, -1], :] = cv2.GC_BGD; m[:, [0, -1]] = cv2.GC_BGD
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(img, m, None, bg, fg, iters, cv2.GC_INIT_WITH_MASK)
    out = np.isin(m, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8) & inside
    return _clean(out)


def grabcut_shape(img: np.ndarray, shape, scale: float = 1.0) -> np.ndarray:
    """A box (x0, y0, x1, y1) or a lasso [(x, y), …] in the photo's own pixels, cut out of the
    work-size image (`scale` work pixels per photo pixel)."""
    if is_lasso(shape):
        return grabcut_poly(img, [(x * scale, y * scale) for x, y in shape])
    return grabcut_box(img, tuple(v * scale for v in shape))


def is_lasso(shape) -> bool:
    """A lasso is a list of points; a box is four numbers."""
    try:
        return len(shape) >= 3 and all(len(q) == 2 for q in shape)
    except TypeError:
        return False


def grabcut_seeds(img: np.ndarray, fg_pts: np.ndarray, bg_pts: Optional[np.ndarray] = None,
                  iters: int = 4) -> Optional[np.ndarray]:
    """Object mask from object points found by matching: inside their outline is
    'probably object', near each point is 'object', well outside is background."""
    h, w = img.shape[:2]
    if len(fg_pts) < 12:
        return None
    hull = cv2.convexHull(fg_pts.astype(np.float32)).astype(np.int32)
    x, y, bw, bh = cv2.boundingRect(hull)
    if bw < 12 or bh < 12:
        return None
    pad = int(0.12 * max(bw, bh)) + 6
    m = np.full((h, w), cv2.GC_BGD, np.uint8)
    region = np.zeros((h, w), np.uint8)
    cv2.rectangle(region, (x - pad, y - pad), (x + bw + pad, y + bh + pad), 1, -1)
    m[region > 0] = cv2.GC_PR_BGD
    inner = np.zeros((h, w), np.uint8); cv2.fillConvexPoly(inner, hull, 1)
    m[inner > 0] = cv2.GC_PR_FGD
    r = max(3, int(0.012 * max(h, w)))
    for px, py in fg_pts.astype(int):
        cv2.circle(m, (int(px), int(py)), r, cv2.GC_FGD, -1)
    if bg_pts is not None:
        for px, py in bg_pts.astype(int):
            if 0 <= px < w and 0 <= py < h and inner[py, px] == 0:
                cv2.circle(m, (int(px), int(py)), r, cv2.GC_BGD, -1)
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(img, m, None, bg, fg, iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None
    return _clean(np.isin(m, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8))


def _clean(m: np.ndarray) -> np.ndarray:
    """Biggest piece plus pieces close to it, holes filled."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return m
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    keep = stats[:, cv2.CC_STAT_AREA] >= 0.08 * stats[big, cv2.CC_STAT_AREA]
    keep[0] = False
    out = keep[lab].astype(np.uint8)
    # fill holes
    ff = out.copy(); h, w = ff.shape
    canvas = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, canvas, (0, 0), 1)
    return out | (1 - ff)


# ─────────────────────────────────────────────── following the object


def _match(a: _Feat, b: _Feat, ratio: float = 0.8):
    """Verified matches a→b: (pts in a, pts in b)."""
    if len(a.desc) < 8 or len(b.desc) < 8:
        return np.zeros((0, 2)), np.zeros((0, 2))
    fl = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=48))
    mm = fl.knnMatch(a.desc, b.desc, k=2)
    good = [m[0] for m in mm if len(m) == 2 and m[0].distance < ratio * m[1].distance]
    if len(good) < 12:
        return np.zeros((0, 2)), np.zeros((0, 2))
    pa = a.pts[[g.queryIdx for g in good]]; pb = b.pts[[g.trainIdx for g in good]]
    try:
        F, inl = cv2.findFundamentalMat(pa, pb, cv2.USAC_MAGSAC, 2.0, 0.999, 5000)
    except cv2.error:                            # degenerate matches: treat as no match
        F, inl = None, None
    if F is None or inl is None:
        return np.zeros((0, 2)), np.zeros((0, 2))
    inl = inl.ravel().astype(bool)
    return pa[inl], pb[inl]


@dataclass
class MaskResult:
    masks: Dict[str, np.ndarray] = field(default_factory=dict)   # path → 0/1 mask at work size
    found: Dict[str, int] = field(default_factory=dict)          # path → object matches used
    seeds: List[str] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)


def propagate(paths: List[str], seeds: Dict[str, np.ndarray], *, min_matches: int = 18,
              progress: Optional[Callable[[float, str], None]] = None,
              feats: Optional[Dict[str, _Feat]] = None) -> MaskResult:
    """Follow the object from the seed masks into every photo."""
    pr = progress or (lambda f, m: None)
    F = feats if feats is not None else {}
    for k, p in enumerate(paths):
        if p not in F:
            F[p] = _features(p)
            pr(0.35 * (k + 1) / len(paths), f"Features {k + 1}/{len(paths)}")
    res = MaskResult(seeds=list(seeds))
    for p, m in seeds.items():
        res.masks[p] = m; res.found[p] = -1
    # object features of every masked photo (the references)
    def obj_idx(p):
        f, m = F[p], res.masks[p]
        h, w = m.shape
        ix = np.clip(f.pts[:, 0].astype(int), 0, w - 1); iy = np.clip(f.pts[:, 1].astype(int), 0, h - 1)
        return m[iy, ix] > 0
    todo = [p for p in paths if p not in res.masks]
    rounds = 0
    while todo and rounds < 6:
        rounds += 1
        refs = list(res.masks)
        scored = []
        for p in todo:
            best_fg, best_bg, best = None, None, 0
            for r in refs[-12:] if len(refs) > 12 else refs:
                pa, pb = _match(F[r], F[p])
                if not len(pa):
                    continue
                h, w = res.masks[r].shape
                ix = np.clip(pa[:, 0].astype(int), 0, w - 1); iy = np.clip(pa[:, 1].astype(int), 0, h - 1)
                on = res.masks[r][iy, ix] > 0
                if on.sum() > best:
                    best, best_fg, best_bg = int(on.sum()), pb[on], pb[~on]
            scored.append((best, p, best_fg, best_bg))
        scored.sort(key=lambda t: -t[0])
        progressed = False
        for best, p, fg, bg in scored:
            if best < min_matches:
                continue
            m = grabcut_seeds(F[p].img, fg, bg)
            if m is None or m.mean() < 0.005:
                continue
            res.masks[p] = m; res.found[p] = best; progressed = True
            pr(0.35 + 0.65 * len(res.masks) / len(paths), f"Found the object in {len(res.masks)}/{len(paths)}")
        todo = [p for p in paths if p not in res.masks]
        if not progressed:
            break
    res.missing = todo
    return res


def auto_seeds(paths: List[str], *, feats: Optional[Dict[str, _Feat]] = None, min_views: int = 4,
               progress: Optional[Callable[[float, str], None]] = None) -> Dict[str, np.ndarray]:
    """No box: the object is what matches across many photos *from different shots*
    (edited footage of one object in several places). Returns seed masks for the
    photos where that is clear."""
    from .sfm import IncrementalSfM
    pr = progress or (lambda f, m: None)
    F = feats if feats is not None else {}
    for k, p in enumerate(paths):
        if p not in F:
            F[p] = _features(p)
            pr(0.5 * (k + 1) / len(paths), f"Features {k + 1}/{len(paths)}")
    shot = {p: (IncrementalSfM._shot_of(p) or p) for p in paths}
    # how many *other shots* each feature matches into
    hits = {p: np.zeros(len(F[p].pts), np.int32) for p in paths}
    order = list(paths)
    for i, a in enumerate(order):
        for b in order[i + 1:]:
            if shot[a] == shot[b]:
                continue
            pa, pb = _match(F[a], F[b])
            if len(pa) < 15:
                continue
            for p, pts in ((a, pa), (b, pb)):
                d = np.linalg.norm(F[p].pts[:, None, :2] - pts[None, :, :2], axis=2) if len(pts) < 2000 else None
                if d is not None:
                    hits[p][np.min(d, axis=1) < 1.5] += 1
        pr(0.5 + 0.4 * (i + 1) / len(order), f"Cross-shot matching {i + 1}/{len(order)}")
    seeds = {}
    for p in paths:
        fg = F[p].pts[hits[p] >= min_views]
        if len(fg) >= 25:
            m = grabcut_seeds(F[p].img, fg, F[p].pts[hits[p] == 0])
            if m is not None and 0.01 < m.mean() < 0.8:
                seeds[p] = m
    return seeds


# ─────────────────────────────────────────────── writing cut-outs


def write_cutouts(masks: Dict[str, np.ndarray], out_dir: str, *, feather: int = 2) -> Dict[str, str]:
    """Transparent PNGs (alpha = object) at full resolution, lens data (EXIF) kept."""
    from PIL import Image
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    done = {}
    stems = [Path(p).stem for p in masks]
    for p, m in masks.items():
        img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        a = cv2.resize(m.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_LINEAR)
        if feather:
            a = cv2.GaussianBlur(a, (0, 0), feather)
        if img.shape[2] == 4:                       # already a cut-out: keep both
            a = np.minimum(a, img[:, :, 3])
        keep = ignore.load_keep(p, (w, h))          # what you marked to leave out stays out
        if keep is not None:
            a[~keep] = 0
        rgb = img[:, :, :3].copy(); rgb[a < 8] = 0
        stem = Path(p).stem
        if stems.count(stem) > 1:                   # same name in two folders (one per setup)
            stem = f"{Path(p).parent.name}_{stem}"
        dst = out / (stem + ".png")
        im = Image.fromarray(np.dstack([rgb[:, :, ::-1], a]))
        exif = None
        try:
            with Image.open(p) as src:
                exif = src.getexif()
        except Exception:  # noqa: BLE001
            exif = None
        im.save(dst, exif=exif.tobytes() if exif else b"")
        done[p] = str(dst)
    return done


def overlay(img_path: str, mask: Optional[np.ndarray], side: int = 360) -> np.ndarray:
    """Thumbnail with the object highlighted (RGB, for display)."""
    img, _ = _load(img_path)
    if mask is not None:
        dim = (img * 0.35).astype(np.uint8)
        img = np.where(mask[:, :, None] > 0, img, dim)
        cnt, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cnt, -1, (0, 255, 200), max(2, img.shape[1] // 300))
    s = side / max(img.shape[:2])
    return cv2.cvtColor(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


# ─────────────────────────────────────────────── from the 3D model (best)


def _plane_ransac(P: np.ndarray, tol: float, iters: int = 400, seed: int = 0,
                  up: Optional[np.ndarray] = None, max_tilt_deg: float = 30.0):
    rng = np.random.default_rng(seed)
    best, best_n = None, 0
    cos_min = np.cos(np.radians(max_tilt_deg))
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a); nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n /= nn; d = -n @ a
        if up is not None and abs(n @ up) < cos_min:       # supporting surfaces are level
            continue
        cnt = int((np.abs(P @ n + d) < tol).sum())
        if cnt > best_n:
            best, best_n = (n, d), cnt
    return best, best_n


def object_points(points: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray,
                  box: Tuple[float, float, float, float], up: Optional[np.ndarray] = None) -> np.ndarray:
    """(up: the scene's up direction, e.g. the cameras' average up; the surface the
    object stands on is taken to be level)"""
    """Indices of the 3D points that make up the object inside `box` (pixels of that
    photo): the points seen inside the box, minus the surface it stands on (table,
    floor, road) and anything under it, minus far background."""
    X = points @ R.T + t
    z = X[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0, 0] * X[:, 0] / z + K[0, 2]; v = K[1, 1] * X[:, 1] / z + K[1, 2]
    x0, y0, x1, y1 = box
    # only what this photo actually sees: the nearest surface in each small cell (the 3D
    # cloud also holds the floor hidden behind the object)
    bw, bh = x1 - x0, y1 - y0
    roi = (z > 0) & (u >= x0 - bw) & (u <= x1 + bw) & (v >= y0 - bh) & (v <= y1 + bh)
    ridx = np.nonzero(roi)[0]
    cell = max(2.0, max(bw, bh) / 120.0)
    cu = ((u[ridx] - (x0 - bw)) / cell).astype(np.int64); cv_ = ((v[ridx] - (y0 - bh)) / cell).astype(np.int64)
    key = cu * 100000 + cv_
    order = np.lexsort((z[ridx], key))
    k_sorted = key[order]
    first = np.r_[True, k_sorted[1:] != k_sorted[:-1]]
    zmin_of = dict(zip(k_sorted[first], z[ridx][order][first]))
    zmin = np.array([zmin_of[k] for k in key])
    visible = np.zeros(len(points), bool)
    visible[ridx[z[ridx] <= zmin * 1.04]] = True
    inside = visible & (u >= x0) & (u <= x1) & (v >= y0) & (v <= y1)
    idx = np.nonzero(inside)[0]
    if len(idx) < 30:
        return idx
    # the object's depth: what the middle of the box sees; keep a band round it (drops the
    # far floor/background seen around and through the object)
    cx0, cx1 = x0 + 0.35 * (x1 - x0), x0 + 0.65 * (x1 - x0)
    cy0, cy1 = y0 + 0.3 * (y1 - y0), y0 + 0.7 * (y1 - y0)
    mid = idx[(u[idx] >= cx0) & (u[idx] <= cx1) & (v[idx] >= cy0) & (v[idx] <= cy1)]
    zc = float(np.median(z[mid])) if len(mid) > 20 else float(np.percentile(z[idx], 25))
    band = (z > 0.55 * zc) & (z < 1.45 * zc)
    idx = idx[band[idx]]
    if len(idx) < 30:
        return idx
    P = points[idx]
    ext = float(np.max(np.percentile(P, 95, 0) - np.percentile(P, 5, 0))) or 1.0
    # the surface it stands on (table, floor, road): fitted on a wider area round the box
    # at the object's depth, where that surface is most of what is seen; everything on or
    # under it is dropped
    wide = band & visible & (z > 0) & (u >= x0 - bw) & (u <= x1 + bw) & (v >= y0 - 0.2 * bh) & (v <= y1 + bh)
    W = points[np.nonzero(wide)[0]]
    if len(W) > 200:
        W = W[np.random.default_rng(0).choice(len(W), min(len(W), 60000), replace=False)]
        pl, n_in = _plane_ransac(W, 0.015 * ext, iters=800, up=up)
        if pl is not None and n_in > 0.15 * len(W):
            n, d = pl
            if up is not None:
                if n @ up < 0:                     # "above" = up
                    n, d = -n, -d
            else:
                cam = -R.T @ t
                if n @ cam + d < 0:               # normal pointing to the camera's side
                    n, d = -n, -d
            hgt = points[idx] @ n + d
            idx = idx[hgt > 0.03 * ext]          # keep what stands clearly above the surface
    surface = locals().get("n"), locals().get("d")
    # keep the connected lump at the middle of the box, then grow it through the whole cloud
    # (the photo you marked never sees the object's back): everything above the surface
    # that touches it, within a sensible size
    if len(idx) > 30:
        from scipy import ndimage
        P = points[idx]
        size = float(np.max(np.percentile(P, 97, 0) - np.percentile(P, 3, 0))) or 1.0
        vox = 0.025 * size
        X2 = P @ R.T + t
        uu = K[0, 0] * X2[:, 0] / X2[:, 2] + K[0, 2]; vv = K[1, 1] * X2[:, 1] / X2[:, 2] + K[1, 2]
        inmid = (uu >= cx0) & (uu <= cx1) & (vv >= cy0) & (vv <= cy1)
        centre = np.median(P[inmid] if inmid.sum() > 10 else P, axis=0)
        # candidates: all points near the object, above the surface
        cand = np.nonzero(np.linalg.norm(points - centre, axis=1) < 1.2 * size)[0]
        if surface[0] is not None:
            nn_, dd_ = surface
            cand = cand[points[cand] @ nn_ + dd_ > 0.03 * ext]
        Q = points[cand]
        lo = Q.min(0)
        key = np.floor((Q - lo) / vox).astype(np.int64)
        dims = key.max(0) + 1
        if len(Q) and np.prod(dims) < 80_000_000:
            grid = np.zeros(dims, np.uint16)
            np.add.at(grid, tuple(key.T), 1)
            occ = grid >= 2                                   # ignore lone stray points
            lab, nlab = ndimage.label(ndimage.binary_closing(occ, iterations=1))
            seedk = np.floor((P[inmid if inmid.sum() > 10 else slice(None)] - lo) / vox).astype(np.int64)
            ok = np.all((seedk >= 0) & (seedk < dims), axis=1)
            seed_labs = lab[tuple(seedk[ok].T)]
            seed_labs = seed_labs[seed_labs > 0]
            if len(seed_labs):
                main = np.bincount(seed_labs).argmax()
                idx = cand[lab[tuple(key.T)] == main]
    return idx


def silhouette(points: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray, w: int, h: int,
               img: Optional[np.ndarray] = None, all_points: Optional[np.ndarray] = None) -> np.ndarray:
    """The object's outline in one photo from its 3D points (0/1, size w×h), sharpened on
    the photo's edges with GrabCut when the photo is given. Parts hidden behind other
    things (points of the rest of the scene that are nearer) are left out."""
    X = points @ R.T + t
    ok = X[:, 2] > 1e-6
    X = X[ok]
    uv = X @ K.T; u = uv[:, 0] / uv[:, 2]; v = uv[:, 1] / uv[:, 2]
    inb = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v = u[inb], v[inb]
    m = np.zeros((h, w), np.uint8)
    if len(u) < 10:
        return m
    # point footprint from the points' own spacing on screen
    r = max(2, int(round(0.006 * max(w, h))))
    for x, y in zip(u.astype(int), v.astype(int)):
        m[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1] = 1
    k = max(3, int(0.02 * max(w, h))) | 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m = _clean(m)
    if img is None:
        return m
    # sharpen on the photo: inside the eroded outline = object, outside the grown one = background
    e = max(3, int(0.012 * max(w, h)))
    sure = cv2.erode(m, np.ones((e, e), np.uint8)); grown = cv2.dilate(m, np.ones((3 * e, 3 * e), np.uint8))
    gc = np.full((h, w), cv2.GC_BGD, np.uint8)
    gc[grown > 0] = cv2.GC_PR_BGD; gc[m > 0] = cv2.GC_PR_FGD; gc[sure > 0] = cv2.GC_FGD
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(img, gc, None, bg, fg, 3, cv2.GC_INIT_WITH_MASK)
        out = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
        if out.sum() > 0.5 * m.sum():
            return _clean(out)
    except cv2.error:
        pass
    return m


def masks_from_3d(scene, points: np.ndarray, seed_index, box_px=None,
                  progress: Optional[Callable[[float, str], None]] = None, sharpen: bool = True,
                  return_points: bool = False):
    """Masks for every photo of an aligned scene (splat_make.Scene or ViewSet) from boxes
    drawn round the object: either one (seed_index, box_px) or a list of
    (photo index, box) pairs in seed_index. Each box adds what its photo sees of the
    object, so boxes on a few sides make the object complete. Masks at work size."""
    pr = progress or (lambda f, m: None)
    boxes = list(seed_index) if box_px is None else [(seed_index, box_px)]
    ups = [-np.asarray(R)[1] for R in scene.R]
    up = np.mean(ups, axis=0); up /= np.linalg.norm(up) + 1e-12
    parts = []
    for k, (i, b) in enumerate(boxes):
        parts.append(object_points(points, scene.K[i], scene.R[i], scene.t[i], b, up=up))
        pr(0.1 * (k + 1) / len(boxes), f"Object from box {k + 1}/{len(boxes)}")
    obj = np.unique(np.concatenate(parts)) if parts else np.zeros(0, int)
    pts = points[obj]
    out = {}
    for i, p in enumerate(scene.paths):
        img, s = _load(p)
        h, w = img.shape[:2]
        K = scene.K[i].copy(); K[:2] *= s
        out[p] = silhouette(pts, K, scene.R[i], scene.t[i], w, h, img if sharpen else None)
        pr(0.1 + 0.9 * (i + 1) / len(scene.paths), f"Object outline {i + 1}/{len(scene.paths)}")
    return (out, pts) if return_points else out


# ─────────────────────────────────────────────── app helpers


@dataclass
class ViewSet:
    """Cameras of an aligned reconstruction, in the form masks_from_3d needs."""
    paths: List[str]
    K: List[np.ndarray]
    R: List[np.ndarray]
    t: List[np.ndarray]
    size: List[Tuple[int, int]]


def views_of(rec) -> ViewSet:
    vs = ViewSet([], [], [], [], [])
    for v in rec.registered_views:
        c = rec.cameras[v.camera_id]
        vs.paths.append(v.path)
        vs.K.append(np.array([[c.f, 0, c.cx], [0, c.f, c.cy], [0, 0, 1.0]]))
        vs.R.append(cv2.Rodrigues(v.rvec)[0]); vs.t.append(np.asarray(v.tvec, float).ravel())
        vs.size.append((c.width, c.height))
    return vs


def keep_near(points: np.ndarray, obj_points: np.ndarray, radius: float) -> np.ndarray:
    """Boolean: which points lie within radius of the object's points."""
    from scipy.spatial import cKDTree
    if not len(obj_points) or not len(points):
        return np.zeros(len(points), bool)
    d, _ = cKDTree(obj_points).query(points, k=1, distance_upper_bound=radius)
    return np.isfinite(d)


def object_spacing(obj_points: np.ndarray) -> float:
    from scipy.spatial import cKDTree
    if len(obj_points) < 3:
        return 0.0
    sub = obj_points[:: max(1, len(obj_points) // 5000)]
    d, _ = cKDTree(obj_points).query(sub, k=2)
    return float(np.median(d[:, 1]))
