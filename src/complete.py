"""
Fill the side nobody filmed (CPU, no AI).

A review video, a walk round half a car, a product shot from the front only:
the aligned model is right, but one side was never seen, so Brush invents
mush there. Most things people scan are mirror-symmetric (cars, bottles,
furniture, many products). This finds the object's mirror plane from its own
3D points and adds *mirrored cameras*: each real camera reflected across the
plane, looking at the hidden side, with its photo flipped left↔right.

Why the flip is exact: reflecting the world by S (a mirror, det −1) and the
camera by the same S gives a camera that sees the reflected object exactly as
the real one saw the real object, but left↔right swapped. With R' = F·R·S
(F = diag(−1, 1, 1)) the camera-space point is F·x, i.e. u' = W − u: the
flipped photo, a proper rotation (det = +1), principal point cx' = W − cx.

Only directions no real camera covers get a mirrored view (real pixels win),
and only the object goes in: the cut-outs (transparent background) and the
object's points plus their mirror image, so the background — which is not
symmetric — can't fight the fill. Works on a COLMAP folder (what Brush opens),
so it runs after the app's export, from the command line, or on any model.

  python3 -m src.complete <colmap folder> <out folder>
"""
from __future__ import annotations

import shutil
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .sfm import read_colmap_bin, read_colmap_text

F_FLIP = np.diag([-1.0, 1.0, 1.0])


# ─────────────────────────────────────────────── model I/O


@dataclass
class View:
    name: str
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray
    w: int
    h: int
    cam_id: int

    @property
    def C(self) -> np.ndarray:
        return -self.R.T @ self.t


def _q2R(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _R2q(R):
    tr = np.trace(R)
    if tr > 0:
        s = 0.5 / np.sqrt(tr + 1.0)
        q = [0.25 / s, (R[2, 1] - R[1, 2]) * s, (R[0, 2] - R[2, 0]) * s, (R[1, 0] - R[0, 1]) * s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[i + 1] = 0.25 * s
        q[j + 1] = (R[j, i] + R[i, j]) / s
        q[k + 1] = (R[k, i] + R[i, k]) / s
    q = np.array(q)
    return q if q[0] >= 0 else -q


def load_model(colmap_dir: str):
    root = Path(colmap_dir)
    sp = root / "sparse" / "0"
    if not sp.exists():
        sp = root / "sparse"
    m = read_colmap_bin(str(sp)) if (sp / "images.bin").exists() else read_colmap_text(str(sp))
    views = []
    for iid in sorted(m["images"]):
        q, t, cid, name, _ = m["images"][iid]
        model, w, h, prm = m["cameras"][cid]
        if model == 0:
            fx = fy = prm[0]; cx, cy = prm[1], prm[2]
        else:
            fx, fy, cx, cy = prm[0], prm[1], prm[2], prm[3]
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        views.append(View(name, K, _q2R(np.asarray(q, float)), np.asarray(t, float), int(w), int(h), cid))
    P = np.array([v[0] for v in m["points"].values()]) if m["points"] else np.zeros((0, 3))
    Ccol = np.array([v[1] for v in m["points"].values()], np.uint8) if m["points"] else np.zeros((0, 3), np.uint8)
    return root, views, P, Ccol


def _image_path(root: Path, name: str) -> Path:
    for d in (root / "images", root):
        if (d / name).exists():
            return d / name
    raise FileNotFoundError(name)


def write_model(out: Path, views: List[View], P: np.ndarray, col: np.ndarray):
    """PINHOLE cameras, images without 2D points, points without tracks (all a splat
    trainer reads): text and binary."""
    sp = out / "sparse" / "0"
    sp.mkdir(parents=True, exist_ok=True)
    cams: Dict[Tuple, int] = {}
    cam_of = []
    for v in views:
        key = (v.w, v.h, round(v.K[0, 0], 6), round(v.K[1, 1], 6), round(v.K[0, 2], 6), round(v.K[1, 2], 6))
        cams.setdefault(key, len(cams) + 1)
        cam_of.append(cams[key])
    with open(sp / "cameras.txt", "w") as f:
        f.write(f"# Camera list\n# Number of cameras: {len(cams)}\n")
        for (w, h, fx, fy, cx, cy), cid in cams.items():
            f.write(f"{cid} PINHOLE {w} {h} {fx:.17g} {fy:.17g} {cx:.17g} {cy:.17g}\n")
    with open(sp / "cameras.bin", "wb") as f:
        f.write(struct.pack("<Q", len(cams)))
        for (w, h, fx, fy, cx, cy), cid in cams.items():
            f.write(struct.pack("<iiQQ", cid, 1, w, h)); f.write(struct.pack("<4d", fx, fy, cx, cy))
    with open(sp / "images.txt", "w") as f, open(sp / "images.bin", "wb") as fb:
        f.write(f"# Image list\n# Number of images: {len(views)}\n")
        fb.write(struct.pack("<Q", len(views)))
        for k, (v, cid) in enumerate(zip(views, cam_of)):
            q = _R2q(v.R)
            f.write(f"{k + 1} {q[0]:.17g} {q[1]:.17g} {q[2]:.17g} {q[3]:.17g} {v.t[0]:.17g} {v.t[1]:.17g} {v.t[2]:.17g} {cid} {v.name}\n\n")
            fb.write(struct.pack("<i4d3di", k + 1, *q, *v.t, cid)); fb.write(v.name.encode() + b"\x00"); fb.write(struct.pack("<Q", 0))
    with open(sp / "points3D.txt", "w") as f, open(sp / "points3D.bin", "wb") as fb:
        f.write(f"# 3D point list\n# Number of points: {len(P)}\n")
        fb.write(struct.pack("<Q", len(P)))
        for k, (x, c) in enumerate(zip(P, col)):
            f.write(f"{k + 1} {x[0]:.17g} {x[1]:.17g} {x[2]:.17g} {int(c[0])} {int(c[1])} {int(c[2])} 1.0\n")
            fb.write(struct.pack("<Q3d3Bd", k + 1, *map(float, x), int(c[0]), int(c[1]), int(c[2]), 1.0)); fb.write(struct.pack("<Q", 0))
    with open(out / "sparse_points.ply", "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for x, c in zip(P, col):
            f.write(f"{x[0]:.6f} {x[1]:.6f} {x[2]:.6f} {int(c[0])} {int(c[1])} {int(c[2])}\n")


# ─────────────────────────────────────────────── geometry


def scene_up(views: List[View]) -> np.ndarray:
    """Average 'up' of the cameras (image y points down)."""
    u = np.mean([-v.R[1] for v in views], axis=0)
    return u / (np.linalg.norm(u) + 1e-12)


def look_at_centre(views: List[View]) -> np.ndarray:
    """The point closest to every camera's line of sight: what they all look at."""
    A = np.zeros((3, 3)); b = np.zeros(3)
    for v in views:
        d = v.R[2]; Pm = np.eye(3) - np.outer(d, d)
        A += Pm; b += Pm @ v.C
    return np.linalg.lstsq(A, b, rcond=None)[0]


def reflect_points(P: np.ndarray, n: np.ndarray, d: float) -> np.ndarray:
    """Mirror across the plane n·X = d."""
    return P - 2.0 * ((P @ n) - d)[:, None] * n[None, :]


def mirror_view(v: View, n: np.ndarray, d: float, name: str) -> View:
    S = np.eye(3) - 2.0 * np.outer(n, n)
    C2 = reflect_points(v.C[None], n, d)[0]
    R2 = F_FLIP @ v.R @ S
    K2 = v.K.copy(); K2[0, 2] = (v.w - 1.0) - v.K[0, 2]
    return View(name, K2, R2, -R2 @ C2, v.w, v.h, v.cam_id)


def _spacing(P: np.ndarray) -> float:
    from scipy.spatial import cKDTree
    if len(P) < 3:
        return 0.0
    sub = P[:: max(1, len(P) // 3000)]
    dd, _ = cKDTree(P).query(sub, k=2)
    return float(np.median(dd[:, 1]))


def object_core(P: np.ndarray, k: int = 8) -> np.ndarray:
    """Indices of the object's dense core: drops strays far from the rest (they wreck the
    shape estimate) — far from the middle, or with no close neighbours."""
    from scipy.spatial import cKDTree
    if len(P) < 30:
        return np.arange(len(P))
    med = np.median(P, axis=0)
    r = np.linalg.norm(P - med, axis=1)
    keep = r < 3.0 * np.median(r)
    idx = np.nonzero(keep)[0]
    if len(idx) > k + 1:
        dd, _ = cKDTree(P[idx]).query(P[idx], k=k + 1)
        mk = dd[:, -1]
        idx = idx[mk < 3.0 * np.median(mk)]
    return idx


@dataclass
class Mirror:
    n: np.ndarray
    d: float
    score: float          # share of off-plane points whose mirror image lands on the object
    matched: int
    contrast: float = 0.0 # best plane vs a typical candidate: a real mirror stands out


def _wall_points(Q: np.ndarray, up: np.ndarray, k: int = 12) -> np.ndarray:
    """Points on upright surfaces (sides, front, back). Flat parts — roof, bonnet, a
    table top — match their own mirror image across almost any line, so they can't
    tell where the mirror line is."""
    from scipy.spatial import cKDTree
    _, nb = cKDTree(Q).query(Q, k=min(k, len(Q)))
    X = Q[nb] - Q[nb].mean(1, keepdims=True)
    C = np.einsum("nki,nkj->nij", X, X)
    _, V = np.linalg.eigh(C)
    normal = V[:, :, 0]
    return np.abs(normal @ up) < 0.55


def find_mirror_plane(P: np.ndarray, up: np.ndarray, *, progress=None) -> Optional[Mirror]:
    """The object's upright mirror plane.

    Direction: the object's footprint seen from above (the tightest rectangle round it)
    gives its long axis even when only one side was filmed (roof, bonnet and the ends
    still span the width); the plane is searched within ±12° of it.
    Position and fine angle: the plane where the most points on upright surfaces land on
    other points when mirrored — ignoring a band round the plane (a panel is trivially
    its own mirror) and the half never seen (mirrors into empty space cost nothing)."""
    from scipy.spatial import cKDTree
    P = P[object_core(P)]
    if len(P) < 60:
        return None
    rng = np.random.default_rng(0)
    Q = P[rng.choice(len(P), min(len(P), 6000), replace=False)]
    a = np.cross(up, [1.0, 0, 0]) if abs(up[0]) < 0.9 else np.cross(up, [0, 1.0, 0])
    a /= np.linalg.norm(a); b = np.cross(up, a)
    xy = np.c_[Q @ a, Q @ b].astype(np.float32)
    (_, _), (rw, rh), ang = cv2.minAreaRect(xy)
    th = np.radians(ang) + (0.0 if rw >= rh else np.pi / 2)        # along the long side
    if max(rw, rh) < 1.25 * max(min(rw, rh), 1e-9):
        # the tightest rectangle came out square: a few stray points (ground round the
        # wheels, a corner of the background in a cut-out) set its corners. The spread of
        # the points themselves still runs along the object's length.
        c_ = xy - xy.mean(0)
        _, V_ = np.linalg.eigh(c_.T @ c_)
        th = float(np.arctan2(V_[1, 1], V_[0, 1]))
    major = a * np.cos(th) + b * np.sin(th)
    n0 = np.cross(up, major); n0 /= np.linalg.norm(n0)
    wall = _wall_points(Q, up)
    W = Q[wall] if wall.sum() > 60 else Q
    tree = cKDTree(Q)
    eps = 3.0 * _spacing(Q)
    width = float(max(min(rw, rh), 1e-6))
    band = max(4 * eps, 0.12 * width)

    def score(n, d):
        s = W @ n - d
        far = np.abs(s) > band
        if far.sum() < 30:
            return 0.0, 0
        dist, _ = tree.query(reflect_points(W[far], n, d), k=1, distance_upper_bound=eps)
        hit = int(np.isfinite(dist).sum())
        return hit / far.sum(), hit

    def rot(a_):
        return n0 * np.cos(a_) + np.cross(up, n0) * np.sin(a_)

    best = (-1.0, 0, n0, 0.0)
    all_hits = []
    angles = np.radians(np.arange(-12, 12.01, 1.5))
    for k, a_ in enumerate(angles):
        n = rot(a_)
        s = Q @ n
        lo, hi = np.percentile(s, 2), np.percentile(s, 98)
        # mostly one side filmed: the middle can lie past the points seen
        lo, hi = lo - 0.3 * (hi - lo), hi + 0.3 * (hi - lo)
        for d in np.arange(lo, hi, max(eps * 0.5, (hi - lo) / 260)):
            r, hit = score(n, d)
            all_hits.append(hit)
            if hit > best[1] or (hit == best[1] and r > best[0]):
                best = (r, hit, n, d)
        if progress:
            progress((k + 1) / len(angles) * 0.8, "Looking for the mirror line")
    _, _, nb, db = best
    ab = np.arctan2(nb @ np.cross(up, n0), nb @ n0)
    for a_ in ab + np.radians(np.arange(-1.5, 1.51, 0.25)):
        n = rot(a_)
        for d in db + np.arange(-2 * eps, 2 * eps + 1e-12, eps / 4):
            r, hit = score(n, d)
            if hit > best[1]:
                best = (r, hit, n, d)
    r, hit, n, d = best
    if progress:
        progress(1.0, "Mirror line found")
    typical = float(np.percentile(all_hits, 90)) if all_hits else 0.0     # the strong runners-up
    return Mirror(n=n, d=float(d), score=float(r), matched=int(hit), contrast=float(hit / max(typical, 1.0)))


def _dirs(views: List[View], c: np.ndarray) -> np.ndarray:
    D = np.array([v.C - c for v in views])
    return D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-12)


def azimuth_coverage(views: List[View], c: np.ndarray, up: np.ndarray, bins: int = 36) -> float:
    """Share of the circle round the object seen by some camera (10° bins)."""
    a = np.cross(up, [1.0, 0, 0]) if abs(up[0]) < 0.9 else np.cross(up, [0, 1.0, 0])
    a /= np.linalg.norm(a); b = np.cross(up, a)
    D = _dirs(views, c)
    az = np.degrees(np.arctan2(D @ b, D @ a)) % 360
    return len(set((az // (360 / bins)).astype(int))) / bins


# ─────────────────────────────────────────────── the object


def _alpha_masks(root: Path, views: List[View]) -> Optional[Dict[str, np.ndarray]]:
    out = {}
    for v in views:
        ip = _image_path(root, v.name)
        img = cv2.imread(str(ip), cv2.IMREAD_UNCHANGED)
        if img is not None and img.ndim == 3 and img.shape[2] == 4:
            out[v.name] = (img[:, :, 3] > 127).astype(np.uint8)
            continue
        # a whole photo with its selection in masks/ (white = the object) counts the same
        mp = root / "masks" / (Path(v.name).stem + ".png")
        m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) if mp.exists() else None
        if img is None or m is None:
            return None
        if m.shape != img.shape[:2]:
            m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        out[v.name] = (m > 127).astype(np.uint8)
    # PNG screenshots often carry an alpha channel that is solid everywhere: that is a
    # photo, not a cut-out, and taking it as one makes the whole scene "the object"
    if not any(m.mean() < 0.99 for m in out.values()):
        return None
    return out


def _points_in_masks(P: np.ndarray, views: List[View], masks: Dict[str, np.ndarray], need: float = 0.6) -> np.ndarray:
    inside = np.zeros(len(P)); seen = np.zeros(len(P))
    for v in views:
        m = masks.get(v.name)
        if m is None:
            continue
        X = P @ v.R.T + v.t
        ok = X[:, 2] > 1e-6
        u = np.full(len(P), -1); vv = np.full(len(P), -1)
        u[ok] = np.round(v.K[0, 0] * X[ok, 0] / X[ok, 2] + v.K[0, 2]).astype(int)
        vv[ok] = np.round(v.K[1, 1] * X[ok, 1] / X[ok, 2] + v.K[1, 2]).astype(int)
        hh, ww = m.shape
        inb = ok & (u >= 0) & (u < ww) & (vv >= 0) & (vv < hh)
        seen[inb] += 1
        inside[inb] += m[vv[inb], u[inb]]
    return np.nonzero((seen >= 2) & (inside >= need * seen))[0]


def auto_object(root: Path, views: List[View], P: np.ndarray, *, progress=None):
    """No box: the object is what the cameras look at. Boxes are made automatically on a
    few photos spread round it, then Alignner's own object finder (surface removed,
    grown round the back) and outline cutting do the rest."""
    from .masking import ViewSet, object_points, silhouette, _load
    pr = progress or (lambda f, m: None)
    c = look_at_centre(views)
    dist = np.median([np.linalg.norm(v.C - c) for v in views])
    near = P[np.linalg.norm(P - c, axis=1) < 0.55 * dist]
    if len(near) < 50:
        near = P[np.argsort(np.linalg.norm(P - c, axis=1))[: max(50, len(P) // 4)]]
    up = scene_up(views)
    a = np.cross(up, [1.0, 0, 0]) if abs(up[0]) < 0.9 else np.cross(up, [0, 1.0, 0])
    a /= np.linalg.norm(a); b = np.cross(up, a)
    D = _dirs(views, c)
    az = np.arctan2(D @ b, D @ a)
    order = np.argsort(az)
    picks = order[np.linspace(0, len(order) - 1, min(5, len(order))).round().astype(int)]
    parts = []
    for k, i in enumerate(picks):
        v = views[i]
        X = near @ v.R.T + v.t
        X = X[X[:, 2] > 1e-6]
        u = v.K[0, 0] * X[:, 0] / X[:, 2] + v.K[0, 2]; y = v.K[1, 1] * X[:, 1] / X[:, 2] + v.K[1, 2]
        if len(u) < 20:
            continue
        box = (max(0, np.percentile(u, 4)), max(0, np.percentile(y, 4)),
               min(v.w - 1, np.percentile(u, 96)), min(v.h - 1, np.percentile(y, 96)))
        parts.append(object_points(P, v.K, v.R, v.t, box, up=up))
        pr(0.25 * (k + 1) / len(picks), f"Finding the object {k + 1}/{len(picks)}")
    obj = np.unique(np.concatenate(parts)) if parts else np.zeros(0, int)
    pts = P[obj]
    masks = {}
    for k, v in enumerate(views):
        img, s = _load(str(_image_path(root, v.name)))
        h, w = img.shape[:2]
        K = v.K.copy(); K[:2] *= s
        m = silhouette(pts, K, v.R, v.t, w, h, img)
        masks[v.name] = cv2.resize(m, (v.w, v.h), interpolation=cv2.INTER_NEAREST)
        pr(0.25 + 0.75 * (k + 1) / len(views), f"Cutting out the object {k + 1}/{len(views)}")
    return obj, masks


def _write_rgba(src: Path, mask: np.ndarray, dst: Path, flip: bool = False, feather: float = 1.5):
    img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    a = cv2.resize(mask.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_LINEAR)
    if feather:
        a = cv2.GaussianBlur(a, (0, 0), feather)
    if img.shape[2] == 4:
        a = np.minimum(a, img[:, :, 3])
    rgb = img[:, :, :3].copy(); rgb[a < 8] = 0
    out = np.dstack([rgb, a])
    if flip:
        out = cv2.flip(out, 1)
    cv2.imwrite(str(dst), out)


# ─────────────────────────────────────────────── the whole step


@dataclass
class FillResult:
    out: str
    mirrored: int
    real: int
    coverage_before: float
    coverage_after: float
    mirror_score: float
    object_points: int
    plane: Tuple[List[float], float] = ((0.0, 0.0, 0.0), 0.0)
    skipped: str = ""
    info: dict = field(default_factory=dict)


def _clear(mir: Mirror, min_score: float, min_contrast: float) -> bool:
    """Is this a real mirror line? Filmed all round, most points land on their mirror image
    (score). Filmed from one side (the usual case for filling), the side's points mirror into
    the unseen half and find nothing, so the share stays small even on the right line; there
    the line must instead stand far above every other one tried (contrast), on enough points
    from the front and back, which are seen on both halves."""
    if mir.contrast < min_contrast:
        return False
    return mir.score >= min_score or (mir.matched >= 15 and mir.contrast >= 8.0)


def fill_hidden_side(colmap_dir: str, out_dir: str, *, min_gap_deg: float = 20.0, min_score: float = 0.12,
                     min_contrast: float = 1.6, max_coverage: float = 0.85,
                     plane: Optional[Tuple[np.ndarray, float]] = None, add_points: bool = True,
                     progress: Optional[Callable[[float, str], None]] = None) -> FillResult:
    """Read a COLMAP folder, write a new one with the object cut out and the unseen side
    filled by mirrored cameras (+ mirrored points). The input is left untouched.

    plane=(n, d) uses that mirror plane (n·X = d) instead of looking for one, e.g. when
    the photos were placed from their shot angles and the object's middle is known;
    add_points=False keeps the points as they are (the model already covers both sides)."""
    pr = progress or (lambda f, m: None)
    root, views, P, col = load_model(colmap_dir)
    if len(views) < 2 or len(P) < 60:
        raise ValueError("Need an aligned model with at least 2 photos and some 3D points.")
    out = Path(out_dir).expanduser()
    root_resolved = root.resolve()
    out_resolved = out.resolve()
    if (out_resolved == root_resolved or out_resolved.is_relative_to(root_resolved)
            or root_resolved.is_relative_to(out_resolved)):
        raise ValueError("Output folder must be separate from, and must not contain or sit inside, the input COLMAP folder.")
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = out.with_name(f".{out.name}.staging")
    backup = out.with_name(f".{out.name}.backup")
    # Never overwrite, delete or auto-restore an unmarked staging/backup folder:
    # it may contain user data from another process or an interrupted transaction.
    if backup.exists():
        raise FileExistsError(f"Existing completion backup needs inspection: {backup}")
    if stage.exists():
        raise FileExistsError(f"Existing completion staging folder needs inspection: {stage}")
    (stage / "images").mkdir(parents=True)
    try:
        up = scene_up(views)
        pr(0.02, "Finding the object")
        masks = _alpha_masks(root, views)
        if masks is not None:
            obj = _points_in_masks(P, views, masks)
            how = "your cut-outs"
        else:
            obj, masks = auto_object(root, views, P, progress=lambda f, m: pr(0.02 + 0.55 * f, m))
            how = "found automatically"
        if len(obj) < 60:
            raise ValueError("Couldn't find the object in 3D — mask it in the app (draw a box) and try again.")
        obj = obj[object_core(P[obj])]
        O, Ocol = P[obj], col[obj]
        centre = np.median(O, axis=0)
        if plane is not None:
            n_ = np.asarray(plane[0], float); n_ = n_ / np.linalg.norm(n_)
            mir = Mirror(n=n_, d=float(plane[1]), score=1.0, matched=len(O), contrast=99.0)
        else:
            mir = find_mirror_plane(O, up, progress=lambda f, m: pr(0.6 + 0.2 * f, m))
        cov0 = azimuth_coverage(views, centre, up)
        new_views: List[View] = []
        for v in views:
            name = Path(v.name).stem + ".png"
            _write_rgba(_image_path(root, v.name), masks[v.name], stage / "images" / name)
            new_views.append(View(name, v.K, v.R, v.t, v.w, v.h, v.cam_id))
        Pout, Cout = O, Ocol
        added: List[View] = []
        skipped = ""
        if cov0 >= max_coverage:
            skipped = (f"Every side was already filmed ({cov0 * 100:.0f}% of the way round) — nothing to fill, "
                       "and mirroring would only blur real detail.")
        elif mir is None or not _clear(mir, min_score, min_contrast):
            skipped = ("No clear mirror line on this object (it may not be symmetric) — left as it was."
                       if mir is not None else "Too few object points to look for a mirror line.")
        else:
            real_dirs = _dirs(views, centre)
            cos_gap = np.cos(np.radians(min_gap_deg))
            for k, v in enumerate(views):
                mv = mirror_view(v, mir.n, mir.d, "mirror_" + Path(v.name).stem + ".png")
                dvec = mv.C - centre; dvec /= np.linalg.norm(dvec) + 1e-12
                if np.max(real_dirs @ dvec) > cos_gap:
                    continue                        # a real camera already sees this side: real pixels win
                _write_rgba(_image_path(root, v.name), masks[v.name], stage / "images" / mv.name, flip=True)
                added.append(mv)
                pr(0.8 + 0.18 * (k + 1) / len(views), f"Mirrored view {len(added)}")
            if added and add_points:
                M = reflect_points(O, mir.n, mir.d)
                Pout = np.vstack([O, M]); Cout = np.vstack([Ocol, Ocol])
        if not added:
            shutil.rmtree(stage, ignore_errors=True)
            pr(1.0, "Nothing filled")
            return FillResult(out="", mirrored=0, real=len(views), coverage_before=cov0, coverage_after=cov0,
                              mirror_score=float(mir.score) if mir else 0.0, object_points=int(len(obj)),
                              skipped=skipped or "No mirrored view was needed.",
                              info={"object_from": how, "mirror_contrast": float(mir.contrast) if mir else 0.0})
        allv = new_views + added
        write_model(stage, allv, Pout, Cout)
    except BaseException:  # any failure or Stop: our own half-made folder must not block the next run
        shutil.rmtree(stage, ignore_errors=True)
        raise
    # Keep the previous good result until the replacement is complete, then
    # publish with same-filesystem renames and restore the old result on failure.
    moved_old = False
    try:
        if out.exists():
            out.replace(backup)
            moved_old = True
        stage.replace(out)
    except Exception:
        if moved_old and backup.exists() and not out.exists():
            backup.replace(out)
        raise
    else:
        if backup.exists():
            shutil.rmtree(backup) if backup.is_dir() else backup.unlink()
    cov1 = azimuth_coverage(allv, centre, up)
    pr(1.0, "Done")
    return FillResult(out=str(out), mirrored=len(added), real=len(views), coverage_before=cov0, coverage_after=cov1,
                      mirror_score=float(mir.score) if mir else 0.0, object_points=int(len(obj)),
                      plane=(list(map(float, mir.n)), float(mir.d)) if mir else ((0.0, 0.0, 0.0), 0.0),
                      skipped=skipped, info={"object_from": how, "centre": list(map(float, centre)),
                                                       "mirror_contrast": float(mir.contrast) if mir else 0.0})


def preview(colmap_dir: str, path: str, side: int = 800) -> str:
    """Top-down picture: object points, real cameras (green), mirrored cameras (magenta)."""
    root, views, P, col = load_model(colmap_dir)
    up = scene_up(views)
    a = np.cross(up, [1.0, 0, 0]) if abs(up[0]) < 0.9 else np.cross(up, [0, 1.0, 0])
    a /= np.linalg.norm(a); b = np.cross(up, a)
    C = np.array([v.C for v in views])
    allp = np.vstack([P, C]) if len(P) else C
    xy = np.c_[allp @ a, allp @ b]
    c0 = np.median(xy, 0); r = np.max(np.abs(xy - c0)) * 1.08 + 1e-9
    m = lambda p: (int(side / 2 + (p @ a - c0[0]) / r * side / 2), int(side / 2 + (p @ b - c0[1]) / r * side / 2))
    img = np.full((side, side, 3), 18, np.uint8)
    for p, c in zip(P, col):
        u, v = m(p)
        if 0 <= u < side and 0 <= v < side:
            cv2.circle(img, (u, v), 1, (int(c[2]), int(c[1]), int(c[0])), -1)
    for vw in views:
        u, v = m(vw.C)
        colr = (255, 0, 255) if vw.name.startswith("mirror_") else (60, 230, 120)
        tip = m(vw.C + vw.R[2] * r * 0.08)
        cv2.circle(img, (u, v), 5, colr, -1); cv2.line(img, (u, v), tip, colr, 1)
    cv2.imwrite(path, img)
    return path


if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser(description="Fill the side nobody filmed with mirrored cameras (symmetric objects).")
    ap.add_argument("colmap"); ap.add_argument("out")
    ap.add_argument("--min-gap", type=float, default=20.0, help="degrees: mirror only where no real camera is this close")
    ap.add_argument("--preview", help="save a top-down picture here")
    a = ap.parse_args()
    r = fill_hidden_side(a.colmap, a.out, min_gap_deg=a.min_gap, progress=lambda f, m: print(f"{f * 100:5.1f}% {m}", flush=True))
    if a.preview:
        preview(r.out, a.preview)
    print(json.dumps(r.__dict__, indent=1, default=float))
