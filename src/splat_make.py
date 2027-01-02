"""
Make Gaussian splats straight from a COLMAP folder — no GPU, no training loop.

Input is the same COLMAP folder Brush / gsplat / Postshot train on
(images/ + sparse/0/), so results can be scored side by side with
src/splat_eval.py on held-out photos.

Every 3D point (use an export that includes the dense cloud) becomes one
splat:

* position   – the point itself
* shape      – a flat disc lying on the surface: the normal comes from the
               neighbouring points, the disc radius from their spacing, so
               neighbouring discs just overlap (no gaps, no blobs, no spikes)
* colour     – solved from the training photos that see the point (depth-
               tested visibility, frontal views weigh most, outliers such as
               highlights and occluders trimmed)
* opacity    – solid

The result is a standard 3DGS .ply (degree-0 colour) that opens in Fumoca,
SuperSplat, Brush, …
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

SH_C0 = 0.28209479177387814


# ───────────────────────────────────────────── COLMAP folder
@dataclass
class Scene:
    names: List[str]
    paths: List[str]
    K: List[np.ndarray]          # 3×3 pinhole per image
    R: List[np.ndarray]          # world → camera
    t: List[np.ndarray]
    size: List[Tuple[int, int]]  # (w, h)
    xyz: np.ndarray              # (N,3) points3D
    rgb: np.ndarray              # (N,3) uint8
    normals: Optional[np.ndarray] = None   # (N,3) saved surface normals; zero rows are unknown

    def centre(self, i: int) -> np.ndarray:
        return -self.R[i].T @ self.t[i]


def _qvec_to_R(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def read_points3d_fast(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """points3D.bin → (xyz, rgb), vectorised over the fixed-size part of each record."""
    data = path.read_bytes()
    n = int(np.frombuffer(data, "<u8", 1, 0)[0])
    xyz = np.empty((n, 3)); rgb = np.empty((n, 3), np.uint8)
    off = 8
    head = np.dtype([("id", "<u8"), ("xyz", "<f8", 3), ("rgb", "u1", 3), ("err", "<f8"), ("nt", "<u8")])
    for i in range(n):
        r = np.frombuffer(data, head, 1, off)[0]
        xyz[i] = r["xyz"]; rgb[i] = r["rgb"]
        off += head.itemsize + 8 * int(r["nt"])
    return xyz, rgb


def export_keep(image_path: str, size=None):
    """The export's mask for this photo (masks/<name>.png next to images/, white = use, black =
    something you marked to leave out), resized to size=(w, h); None when there is none."""
    p = Path(image_path)
    m = p.parent.parent / "masks" / (p.stem + ".png")
    if not m.exists():
        return None
    k = cv2.imread(str(m), cv2.IMREAD_GRAYSCALE)
    if k is None:
        return None
    if size is not None and (k.shape[1], k.shape[0]) != tuple(size):
        k = cv2.resize(k, tuple(size), interpolation=cv2.INTER_NEAREST)
    return k > 127


def load_colmap(folder: str) -> Scene:
    from .sfm import read_colmap_bin
    root = Path(folder)
    sp = root / "sparse" / "0"
    if not sp.exists():
        sp = root / "sparse"
    if not (sp / "cameras.bin").exists():
        if (sp / "cameras.txt").exists():                 # text export (RealityScan, Metashape, …)
            from .sfm import read_colmap_text
            m = read_colmap_text(str(sp))
        else:
            raise ValueError(f"No COLMAP model (sparse/0/cameras.bin or cameras.txt) in {folder}")
    else:
        m = None
    if m is not None:
        pass
    elif (sp / "points3D.bin").stat().st_size < 50_000_000:
        m = read_colmap_bin(str(sp))
    else:
        m = None
    if m is None:                                     # big dense export: read points fast, rest normally
        import struct
        m = {"cameras": {}, "images": {}}
        with open(sp / "cameras.bin", "rb") as f:
            for _ in range(struct.unpack("<Q", f.read(8))[0]):
                cid, model, w, h = struct.unpack("<iiQQ", f.read(24))
                npar = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8}[model]
                m["cameras"][cid] = (model, w, h, struct.unpack(f"<{npar}d", f.read(8 * npar)))
        with open(sp / "images.bin", "rb") as f:
            for _ in range(struct.unpack("<Q", f.read(8))[0]):
                vals = struct.unpack("<i4d3di", f.read(64))
                name = b""
                while (ch := f.read(1)) != b"\x00":
                    name += ch
                n2 = struct.unpack("<Q", f.read(8))[0]
                f.seek(24 * n2, 1)
                m["images"][vals[0]] = (np.array(vals[1:5]), np.array(vals[5:8]), vals[8], name.decode(), [])
        xyz, rgb = read_points3d_fast(sp / "points3D.bin")
    else:
        pts = m["points"]
        xyz = np.array([p[0] for p in pts.values()]) if pts else np.zeros((0, 3))
        rgb = np.array([p[1] for p in pts.values()], np.uint8) if pts else np.zeros((0, 3), np.uint8)
    names, paths, Ks, Rs, ts, sizes = [], [], [], [], [], []
    for iid in sorted(m["images"], key=lambda i: m["images"][i][3]):
        q, tv, cid, name, _ = m["images"][iid]
        model, w, h, prm = m["cameras"][cid]
        if model == 0:                                    # SIMPLE_PINHOLE f cx cy
            fx = fy = prm[0]; cx, cy = prm[1], prm[2]
        elif model == 1:                                  # PINHOLE fx fy cx cy
            fx, fy, cx, cy = prm[:4]
        else:
            raise ValueError("Only PINHOLE / SIMPLE_PINHOLE COLMAP cameras are supported "
                             "(Alignner exports PINHOLE; undistort other exports first).")
        names.append(name); paths.append(str(root / "images" / name))
        Ks.append(np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]))
        Rs.append(_qvec_to_R(q)); ts.append(np.asarray(tv, float)); sizes.append((int(w), int(h)))
    return Scene(names, paths, Ks, Rs, ts, sizes, xyz.astype(np.float64), rgb.astype(np.uint8))


def split_views(n: int, every: int = 8) -> Tuple[List[int], List[int]]:
    """Hold out every Nth photo when possible, always retaining training data."""
    if n <= 0:
        return [], []
    test = [i for i in range(n) if every and i % every == 0]
    test_set = set(test)
    train = [i for i in range(n) if i not in test_set]
    if not train:
        train, test = list(range(n)), []
    return train, test


# ───────────────────────────────────────────── geometry helpers
def _quat_from_basis(a1: np.ndarray, a2: np.ndarray, a3: np.ndarray) -> np.ndarray:
    """Rotation whose columns are a1, a2, a3 → quaternion (w, x, y, z), vectorised."""
    M = np.stack([a1, a2, a3], axis=2)                  # (n,3,3) columns
    tr = M[:, 0, 0] + M[:, 1, 1] + M[:, 2, 2]
    q = np.zeros((len(M), 4))
    s = np.sqrt(np.maximum(1 + tr, 1e-12)) * 2
    q[:, 0] = 0.25 * s
    q[:, 1] = (M[:, 2, 1] - M[:, 1, 2]) / s
    q[:, 2] = (M[:, 0, 2] - M[:, 2, 0]) / s
    q[:, 3] = (M[:, 1, 0] - M[:, 0, 1]) / s
    bad = tr <= 0                                        # numerically safer branch
    if bad.any():
        from scipy.spatial.transform import Rotation
        xyzw = Rotation.from_matrix(M[bad]).as_quat()
        q[bad] = xyzw[:, [3, 0, 1, 2]]
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _zbuffer(P: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray, w: int, h: int):
    Xc = P @ R.T + t
    z = Xc[:, 2]
    zs = np.where(z > 1e-6, z, 1e-6)
    u = K[0, 0] * Xc[:, 0] / zs + K[0, 2]
    v = K[1, 1] * Xc[:, 1] / zs + K[1, 2]
    ui, vi = np.round(u).astype(np.int64), np.round(v).astype(np.int64)
    ok = (z > 1e-6) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    depth = np.full(h * w, np.inf)
    cell = vi[ok] * w + ui[ok]
    np.minimum.at(depth, cell, z[ok])
    return u, v, z, ok, depth.reshape(h, w)


def _bilinear(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    u = np.clip(u, 0, w - 1.001); v = np.clip(v, 0, h - 1.001)
    x0, y0 = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    fx, fy = (u - x0)[:, None], (v - y0)[:, None]
    a, b = img[y0, x0], img[y0, x0 + 1]
    c, d = img[y0 + 1, x0], img[y0 + 1, x0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


# ───────────────────────────────────────────── splats
def snap_to_surface(P: np.ndarray, N: np.ndarray, spacing: np.ndarray, k: int = 16,
                    max_move: float = 1.0, workers: int = -1) -> np.ndarray:
    """Move points along their normal onto the plane through their k neighbours.

    Only the off-surface offset is removed (points never slide sideways), and the
    move is capped at max_move x the local spacing so real edges and corners survive."""
    from scipy.spatial import cKDTree
    _, nb = cKDTree(P).query(P, k=k, workers=workers)
    out = P.copy()
    for a in range(0, len(P), 200_000):
        b = min(len(P), a + 200_000)
        c = P[nb[a:b]].mean(1)
        off = np.einsum("ni,ni->n", P[a:b] - c, N[a:b])
        off = np.clip(off, -max_move * spacing[a:b], max_move * spacing[a:b])
        out[a:b] = P[a:b] - off[:, None] * N[a:b]
    return out


def _sh2_basis(d: np.ndarray, degree: int = 2) -> np.ndarray:
    """Real SH basis without the constant, 3DGS sign convention: degree 1/2/3 → 3/8/15 terms."""
    from .splat_eval import _SH1, _SH2, _SH3
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    out = [-_SH1 * y, _SH1 * z, -_SH1 * x]
    if degree >= 2:
        xx, yy, zz = x * x, y * y, z * z
        out += [_SH2[0] * x * y, _SH2[1] * y * z, _SH2[2] * (2 * zz - xx - yy), _SH2[3] * x * z, _SH2[4] * (xx - yy)]
    if degree >= 3:
        out += [_SH3[0] * y * (3 * xx - yy), _SH3[1] * x * y * z, _SH3[2] * y * (4 * zz - xx - yy),
                _SH3[3] * z * (2 * zz - 3 * xx - 3 * yy), _SH3[4] * x * (4 * zz - xx - yy), _SH3[5] * z * (xx - yy),
                _SH3[6] * x * (xx - 3 * yy)]
    return np.stack(out, 1)


def _fit_view_colour(P, samples, colour, reg1: float = 0.001, reg2: float = 0.004, power: float = 1.0,
                     degree: int = 2, reg3: float = 0.01):
    """Per point: colour as seen from each photo's direction → DC + degree-2 SH (ridge fit, so
    directions no photo saw stay close to the average). Returns (colour 0-255, f_rest (n, 24))."""
    n = len(P)
    nb = {1: 4, 2: 9, 3: 16}[degree]
    ATA = np.zeros((n, nb, nb), np.float32); ATb = np.zeros((n, nb, 3), np.float32); wt = np.zeros(n, np.float32)
    for idx, col, _, C, cosv in samples:
        wgt = np.maximum(cosv, 0.1) ** power      # every photo that sees the point gets its say from its side
        d = P[idx] - C[None, :]
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
        A = np.concatenate([np.full((len(idx), 1), SH_C0), _sh2_basis(d, degree)], 1).astype(np.float32)
        b = (col / 255.0 - 0.5).astype(np.float32)
        w = wgt.astype(np.float32)[:, None]
        np.add.at(ATA, idx, (A[:, :, None] * A[:, None, :]) * w[:, :, None])
        np.add.at(ATb, idx, (A[:, :, None] * b[:, None, :]) * w[:, :, None])
        np.add.at(wt, idx, w[:, 0])
    seen = wt > 0
    reg = np.array(([1e-4] + [reg1] * 3 + [reg2] * 5 + [reg3] * 7)[:nb], np.float32)
    M = ATA[seen] + reg[None, :, None] * np.eye(nb, dtype=np.float32)[None] * wt[seen, None, None]
    # the constant term leans to the plain colour (directions nobody saw)
    base = ((colour[seen] / 255.0 - 0.5) / SH_C0).astype(np.float32)
    rhs = ATb[seen].copy(); rhs[:, 0] += 1e-4 * wt[seen, None] * base
    X = np.linalg.solve(M, rhs)                                   # (m, nb, 3)
    dc = np.where(seen[:, None], 0.0, (colour / 255.0 - 0.5) / SH_C0)
    dc[seen] = X[:, 0]
    rest = np.zeros((n, 3, nb - 1), np.float32)                    # INRIA layout: channel-major
    rest[seen] = np.transpose(X[:, 1:], (0, 2, 1))
    return (dc * SH_C0 + 0.5) * 255.0, rest.reshape(n, 3 * (nb - 1))


def _given_normals(P: np.ndarray, given: Optional[np.ndarray], workers: int = -1) -> np.ndarray:
    from .dense import estimate_normals
    if given is None or np.shape(given) != (len(P), 3):
        return estimate_normals(P.astype(np.float32), k=16, workers=workers).astype(np.float64)
    N = np.nan_to_num(np.array(given, np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    ln = np.linalg.norm(N, axis=1)
    ok = ln > 1e-6
    if not ok.any():
        return estimate_normals(P.astype(np.float32), k=16, workers=workers).astype(np.float64)
    N[ok] /= ln[ok, None]
    if not ok.all():
        N[~ok] = estimate_normals(P.astype(np.float32), k=16, workers=workers)[~ok]
    return N


def _carry_normals(src_P: np.ndarray, src_N: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Normals of the nearest saved point for each of P (zero where none is close)."""
    from scipy.spatial import cKDTree
    out = np.zeros((len(P), 3))
    if len(src_P) < 2 or not len(P):
        return out
    tree = cKDTree(src_P)
    gap = float(np.median(tree.query(src_P[:: max(1, len(src_P) // 20000)], k=2)[0][:, 1]))
    d, j = tree.query(P, k=1, workers=-1, distance_upper_bound=max(2.0 * gap, 1e-9))
    ok = np.isfinite(d)
    out[ok] = src_N[j[ok]]
    return out



def _surface_frames(P: np.ndarray, N: np.ndarray, neighbours: np.ndarray, spacing: np.ndarray,
                    overlap: float, flat: float, chunk: int = 25000):
    """Build locally oriented, gently anisotropic surface discs.

    The dominant tangent direction follows the local point distribution. Stretch is
    capped so sparse or irregular neighbourhoods cannot create giant needle splats.
    """
    T1 = np.empty_like(N)
    scales = np.empty((len(P), 3), dtype=np.float64)
    for start in range(0, len(P), chunk):
        end = min(len(P), start + chunk)
        ids = neighbours[start:end]
        delta = P[ids] - P[start:end, None, :]
        normal = N[start:end]
        height = np.einsum("nki,ni->nk", delta, normal)
        tangent = delta - height[:, :, None] * normal[:, None, :]
        cov = np.einsum("nki,nkj->nij", tangent, tangent) / max(1, tangent.shape[1])
        values, vectors = np.linalg.eigh(cov)
        major = vectors[:, :, -1]
        major -= np.einsum("ni,ni->n", major, normal)[:, None] * normal
        length = np.linalg.norm(major, axis=1)
        bad = length < 1e-8
        if bad.any():
            ref = np.tile(np.array([1.0, 0.0, 0.0]), (end - start, 1))
            ref[np.abs(normal[:, 0]) > 0.9] = np.array([0.0, 1.0, 0.0])
            fallback = np.cross(normal, ref)
            major[bad] = fallback[bad]
            length[bad] = np.linalg.norm(major[bad], axis=1)
        major /= np.maximum(length[:, None], 1e-12)
        ratio = values[:, -1] / np.maximum(values[:, -2], 1e-12)
        stretch = np.clip(np.sqrt(np.maximum(ratio, 1.0)), 1.0, 1.45)
        local = spacing[start:end]
        s1 = np.clip(overlap * local * stretch, 0.55 * local, 1.5 * local)
        s2 = np.clip(overlap * local / stretch, 0.45 * local, 1.0 * local)
        T1[start:end] = major
        scales[start:end, 0] = s1
        scales[start:end, 1] = s2
        scales[start:end, 2] = np.maximum(flat * np.sqrt(s1 * s2), 1e-6)
    T2 = np.cross(N, T1)
    T2 /= np.maximum(np.linalg.norm(T2, axis=1, keepdims=True), 1e-12)
    # Re-orthogonalise the first tangent to remove round-off from the normal projection.
    T1 = np.cross(T2, N)
    T1 /= np.maximum(np.linalg.norm(T1, axis=1, keepdims=True), 1e-12)
    return T1, T2, scales


def _iter_visible_colour_samples(scene: Scene, P: np.ndarray, N: np.ndarray, spacing: np.ndarray,
                                  train: List[int], *, max_side: int, map_side: int, sharpness: float):
    """Yield one training view's visible point colours without retaining all views."""
    for i in train:
        w0, h0 = scene.size[i]
        scale = min(1.0, max_side / max(w0, h0))
        img = cv2.imread(scene.paths[i], cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if scale < 1.0:
            img = cv2.resize(img, (round(w0 * scale), round(h0 * scale)), interpolation=cv2.INTER_AREA)
        cut = None
        if img.shape[2] == 4:
            cut = cv2.erode((img[:, :, 3] > 127).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            img = img[:, :, :3]
        h, w = img.shape[:2]
        K = scene.K[i].copy()
        K[:2] *= scale
        zscale = min(1.0, map_side / max(w0, h0)) * 0.5
        Km = scene.K[i].copy()
        Km[:2] *= zscale
        wm, hm = max(1, round(w0 * zscale)), max(1, round(h0 * zscale))
        um, vm, z, ok, depth = _zbuffer(P, Km, scene.R[i], scene.t[i], wm, hm)
        idx = np.nonzero(ok)[0]
        if not len(idx):
            continue
        zi = depth[np.clip(np.round(vm[idx]).astype(int), 0, hm - 1),
                   np.clip(np.round(um[idx]).astype(int), 0, wm - 1)]
        idx = idx[z[idx] <= zi * 1.01 + 3 * spacing[idx]]
        if not len(idx):
            continue
        Xc = P[idx] @ scene.R[i].T + scene.t[i]
        u = K[0, 0] * Xc[:, 0] / Xc[:, 2] + K[0, 2]
        v = K[1, 1] * Xc[:, 1] / Xc[:, 2] + K[1, 2]
        keep = export_keep(scene.paths[i], (w, h))
        if keep is not None:
            ok_k = keep[np.clip(np.round(v).astype(int), 0, h - 1),
                        np.clip(np.round(u).astype(int), 0, w - 1)]
            idx, u, v = idx[ok_k], u[ok_k], v[ok_k]
            if not len(idx):
                continue
        if cut is not None:
            ok_c = cut[np.clip(np.round(v).astype(int), 0, h - 1),
                       np.clip(np.round(u).astype(int), 0, w - 1)]
            idx, u, v = idx[ok_c], u[ok_c], v[ok_c]
            if not len(idx):
                continue
        col = _bilinear(img.astype(np.float32), u, v)[:, ::-1]
        centre = scene.centre(i)
        ray = centre[None, :] - P[idx]
        length = np.linalg.norm(ray, axis=1)
        valid = length > 1e-12
        if not valid.any():
            continue
        idx, col, ray, length = idx[valid], col[valid], ray[valid], length[valid]
        ray /= length[:, None]
        cosv = np.abs(np.einsum("ni,ni->n", ray, N[idx]))
        weight = np.maximum(cosv, 0.05) ** sharpness
        yield idx, col, weight, centre, cosv


def _balance_exposure(colour: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Robust per-channel exposure/white-balance correction from shared visible points."""
    col = np.asarray(colour, dtype=np.float32)
    ref = np.asarray(reference, dtype=np.float32)
    if col.shape != ref.shape or col.ndim != 2 or col.shape[1] != 3:
        raise ValueError("Exposure samples and reference must be matching N×3 arrays.")
    valid = ((col > 16) & (col < 245) & (ref > 16) & (ref < 245))
    gain = np.ones(3, dtype=np.float32)
    for channel in range(3):
        mask = valid[:, channel]
        if int(mask.sum()) >= 64:
            ratios = ref[mask, channel] / np.maximum(col[mask, channel], 1.0)
            gain[channel] = np.clip(np.median(ratios), 0.5, 2.0)
    return np.clip(col * gain[None, :], 0, 255)


def make_splats(scene: Scene, train: List[int], *, k: int = 8, overlap: float = 0.65, flat: float = 0.2,
                opacity: float = 0.97, max_side: int = 1000, map_side: int = 900, snap: bool = True,
                sharpness: float = 2.0, view_colour: bool = False,
                normals: Optional[np.ndarray] = None, threads: Optional[int] = None,
                progress: Optional[Callable[[float, str], None]] = None,
                exposure_balance: bool = True) -> Dict[str, np.ndarray]:
    """Points → surface discs with colours solved from the training photos.

    view_colour: each disc keeps how it looks from each photo's direction (degree-2 spherical
    harmonics fitted to the photos that see it), instead of one colour for all directions. For a
    few photos far apart on an approximate shape: seen from a photo's own direction, the splat
    then looks like that photo, and in between it blends.
    normals (or scene.normals): saved surface normals that orient the discs. Missing or zero normals
    are worked out from the neighbouring points."""
    from scipy.spatial import cKDTree
    from .dense import estimate_normals
    pr = progress or (lambda f, m: None)
    P = np.asarray(scene.xyz)
    if P.ndim != 2 or P.shape[1] != 3:
        raise ValueError("The exported point cloud must be an N×3 XYZ array.")
    if len(P) < 100:
        raise ValueError("Too few points — export with the dense cloud (Everything / Brush-ready).")
    if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)) or k < 2:
        raise ValueError("Neighbour count k must be an integer of at least 2.")
    if k >= len(P):
        raise ValueError(f"Neighbour count k={k} must be smaller than the point count ({len(P)}).")
    if not np.isfinite(P).all():
        raise ValueError("The point cloud contains non-finite coordinates; rebuild or validate the dense export.")
    if max_side < 1 or map_side < 1:
        raise ValueError("Splat image and visibility-map sizes must be positive integers.")
    if train is None or len(train) == 0:
        raise ValueError("No training views are available for splat creation. Include at least one registered photo.")
    train_ids = []
    for value in train:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError("Training view indices must be integers.")
        index = int(value)
        if index < 0 or index >= len(scene.names):
            raise ValueError(f"Training view index {index} is outside the exported image range.")
        if index not in train_ids:
            train_ids.append(index)
    if not train_ids:
        raise ValueError("No usable training views are available for splat creation.")
    view_count = len(scene.names)
    for field in ("paths", "size", "R", "t", "K"):
        values = getattr(scene, field, None)
        if values is None or len(values) != view_count:
            raise ValueError(f"Exported camera field {field!r} does not match the image count.")
    for index in train_ids:
        R_i, t_i, K_i = np.asarray(scene.R[index]), np.asarray(scene.t[index]), np.asarray(scene.K[index])
        size_i = np.asarray(scene.size[index])
        if R_i.shape != (3, 3) or t_i.shape != (3,) or K_i.shape != (3, 3):
            raise ValueError(f"Training view {index} has an invalid camera pose or calibration shape.")
        if not (np.isfinite(R_i).all() and np.isfinite(t_i).all() and np.isfinite(K_i).all()):
            raise ValueError(f"Training view {index} has non-finite camera parameters.")
        if K_i[0, 0] <= 0 or K_i[1, 1] <= 0:
            raise ValueError(f"Training view {index} has invalid focal lengths.")
        if size_i.shape != (2,) or not np.isfinite(size_i).all() or np.any(size_i <= 0):
            raise ValueError(f"Training view {index} has invalid image dimensions.")
    train = train_ids
    pr(0.02, "Surface normals")
    workers = int(threads) if threads else -1
    N = _given_normals(P, normals if normals is not None else getattr(scene, "normals", None), workers)
    neighbour_tree = cKDTree(P)
    spacing = np.empty(len(P), dtype=np.float64)
    neighbours = np.empty((len(P), k + 1), dtype=np.int64)
    # Bound the temporary distance matrix independently of point-cloud size.
    for start in range(0, len(P), 200_000):
        stop = min(len(P), start + 200_000)
        dist, ids = neighbour_tree.query(P[start:stop], k=k + 1, workers=workers)
        spacing[start:stop] = np.median(dist[:, 1:], axis=1)
        neighbours[start:stop] = ids
        del dist, ids
    typical = float(np.median(spacing))
    if not np.isfinite(typical) or typical <= 1e-9:
        raise ValueError("The point cloud has no reliable positive neighbour spacing; remove duplicates or rebuild the dense cloud.")
    if not np.isfinite(spacing).all():
        raise ValueError("The point cloud contains invalid neighbour spacing.")
    if snap:
        # pull each point onto the local surface of its neighbours (depth noise → a thin, crisp surface)
        P = snap_to_surface(P, N, spacing, workers=workers)
    lonely = spacing > 3.0 * typical                               # strays in the air: no splat at all
    spacing = np.minimum(spacing, 1.5 * typical)                   # sparse areas don't get huge discs

    # Stream colour observations twice: one consensus pass and one robust pass.
    # Optional view-colour mode uses a third streamed pass for its spherical-harmonic fit.
    acc = np.zeros((len(P), 3), dtype=np.float32)
    wsum = np.zeros(len(P), dtype=np.float32)
    cams = np.array([scene.centre(i) for i in train])
    if cams.shape != (len(train), 3) or not np.isfinite(cams).all():
        raise ValueError("Training camera centres are missing or non-finite.")
    usable = 0
    for n, (idx, col, weight, centre, cosv) in enumerate(
            _iter_visible_colour_samples(scene, P, N, spacing, train, max_side=max_side,
                                         map_side=map_side, sharpness=sharpness)):
        acc[idx] += col * weight[:, None]
        wsum[idx] += weight
        usable += len(idx)
        pr(0.05 + 0.35 * (n + 1) / max(1, len(train)), f"Initial colours · photo {n + 1}/{len(train)}")
    seen = wsum > 0
    if not usable or not np.any(seen):
        raise ValueError("No usable pixels from the training views reached the point cloud. Check image files, camera poses, calibration and object masks.")
    mean = np.zeros((len(P), 3), dtype=np.float32)
    np.divide(acc, np.maximum(wsum, 1e-9)[:, None], out=mean, where=seen[:, None])

    acc.fill(0)
    wsum2 = np.zeros(len(P), dtype=np.float32)
    for n, (idx, col, weight, centre, cosv) in enumerate(
            _iter_visible_colour_samples(scene, P, N, spacing, train, max_side=max_side,
                                         map_side=map_side, sharpness=sharpness)):
        reference = mean[idx]
        if exposure_balance:
            col = _balance_exposure(col, reference)
        keep_colour = np.abs(col - reference).sum(axis=1) < 60
        good_idx = idx[keep_colour]
        if len(good_idx):
            good_colour = col[keep_colour]
            good_weight = weight[keep_colour]
            acc[good_idx] += good_colour * good_weight[:, None]
            wsum2[good_idx] += good_weight
        pr(0.40 + 0.40 * (n + 1) / max(1, len(train)), f"Robust colour pass · photo {n + 1}/{len(train)}")
    good = wsum2 > 0
    colour = mean.copy()
    np.divide(acc, np.maximum(wsum2, 1e-9)[:, None], out=colour, where=good[:, None])
    rest = None
    if view_colour:
        pr(0.82, "Fitting directional colour from streamed photo samples")
        def consistent_samples():
            for idx, col, weight, centre, cosv in _iter_visible_colour_samples(
                    scene, P, N, spacing, train, max_side=max_side,
                    map_side=map_side, sharpness=sharpness):
                reference = mean[idx]
                if exposure_balance:
                    col = _balance_exposure(col, reference)
                keep_colour = np.abs(col - reference).sum(axis=1) < 60
                if keep_colour.any():
                    yield (idx[keep_colour], col[keep_colour], weight[keep_colour],
                           centre, cosv[keep_colour])
        colour, rest = _fit_view_colour(P, consistent_samples(), colour)

    # orient normals towards the cameras that see them, build disc frames
    near = cams[cKDTree(cams).query(P)[1]]
    flip = np.einsum("ni,ni->n", near - P, N) < 0
    N[flip] *= -1
    T1, T2, scale = _surface_frames(P, N, neighbours[:, 1:], spacing, overlap, flat)
    rot = _quat_from_basis(T1, T2, N)
    keep = seen & ~lonely
    pr(0.95, "Writing splats")
    f_dc = (np.clip(colour, 0, 255) / 255.0 - 0.5) / SH_C0
    a_ = np.clip(opacity, 1e-4, 1 - 1e-4)
    out_rest = {} if rest is None else {"f_rest": rest[keep].astype(np.float32)}
    return {**out_rest, "xyz": P[keep].astype(np.float32), "normal": N[keep].astype(np.float32),
            "f_dc": f_dc[keep].astype(np.float32),
            "opacity": np.full(int(keep.sum()), math.log(a_ / (1 - a_)), np.float32),
            "scale": np.log(scale[keep]).astype(np.float32), "rot": rot[keep].astype(np.float32)}


def write_splat_ply(path: str, s: Dict[str, np.ndarray]) -> None:
    """Validate and write a standard 3DGS PLY; never publish corrupt Gaussian records."""
    required = {
        "xyz": (3,), "normal": (3,), "f_dc": (3,),
        "opacity": (), "scale": (3,), "rot": (4,),
    }
    arrays = {}
    n = None
    for name, tail in required.items():
        if name not in s:
            raise ValueError(f"Cannot write splat PLY: required array {name!r} is missing.")
        value = np.asarray(s[name], dtype=np.float32)
        if value.ndim != len(tail) + 1 or value.shape[1:] != tail:
            raise ValueError(f"Cannot write splat PLY: {name} must have shape (N, {', '.join(map(str, tail))})" if tail
                             else f"Cannot write splat PLY: {name} must have shape (N,).")
        if n is None:
            n = len(value)
        elif len(value) != n:
            raise ValueError(f"Cannot write splat PLY: {name} has {len(value)} rows, expected {n}.")
        if not np.isfinite(value).all():
            raise ValueError(f"Cannot write splat PLY: {name} contains non-finite values.")
        arrays[name] = value.copy()
    if not n:
        raise ValueError("Cannot write an empty Gaussian-splat PLY.")
    if "f_rest" in s:
        rest = np.asarray(s["f_rest"], dtype=np.float32)
        if rest.ndim != 2 or len(rest) != n or rest.shape[1] % 3:
            raise ValueError("Cannot write splat PLY: f_rest must be an N×(3·SH-coefficients) array.")
        if not np.isfinite(rest).all():
            raise ValueError("Cannot write splat PLY: f_rest contains non-finite values.")
        arrays["f_rest"] = rest
    qnorm = np.linalg.norm(arrays["rot"], axis=1)
    if np.any(~np.isfinite(qnorm)) or np.any(qnorm < 1e-8):
        raise ValueError("Cannot write splat PLY: rotation quaternions must have non-zero finite length.")
    arrays["rot"] /= qnorm[:, None]
    arr = _as_struct(arrays)
    names = list(arr.dtype.names)
    head = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {n}\n" + \
           "".join(f"property float {k}\n" for k in names) + "end_header\n"
    with open(path, "wb") as f:
        f.write(head.encode("ascii")); f.write(arr.tobytes())


# ───────────────────────────────────────────── whole pipeline (app + command line)
_PLY_TYPES = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8", "uchar": "u1", "uint8": "u1",
              "char": "i1", "int8": "i1", "short": "<i2", "int16": "<i2", "ushort": "<u2", "uint16": "<u2",
              "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4"}


def read_point_ply_full(path: str) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """(xyz, rgb, normals or None) from a binary point PLY: Alignner's dense / Brush-ready clouds,
    with or without nx ny nz."""
    data = Path(path).read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    fields, count, in_vertex = [], None, False
    for line in data[:end].decode("ascii", "replace").splitlines():
        w = line.split()
        if w[:1] == ["element"] and len(w) == 3:
            in_vertex = w[1] == "vertex"
            if in_vertex:
                count = int(w[2])
        elif w[:1] == ["property"] and in_vertex:
            if len(w) != 3 or w[1] not in _PLY_TYPES:
                raise ValueError(f"Unsupported PLY property: {line}")
            fields.append((w[2], _PLY_TYPES[w[1]]))
    names = [f for f, _ in fields]
    if not all(a in names for a in "xyz"):
        raise ValueError("The PLY has no x y z points.")
    rec = np.frombuffer(data, dtype=fields, count=count, offset=end)
    P = np.stack([rec[a] for a in "xyz"], 1).astype(np.float64)
    if all(a in names for a in ("red", "green", "blue")):
        C = np.stack([rec[a] for a in ("red", "green", "blue")], 1).astype(np.uint8)
    else:
        C = np.full((len(P), 3), 128, np.uint8)
    N = None
    if all(a in names for a in ("nx", "ny", "nz")):
        N = np.stack([rec[a] for a in ("nx", "ny", "nz")], 1).astype(np.float64)
        if not np.any(np.isfinite(N) & (N != 0)):
            N = None
    return P, C, N


def read_point_ply(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """x y z red green blue binary PLY (Alignner's dense / Brush-ready clouds)."""
    P, C, _ = read_point_ply_full(path)
    return P, C


MIN_POINTS = 50_000


def splats_from_export(folder: str, *, polish_steps: int = 0, hold_out: bool = True, clean: bool = True,
                       surroundings: bool = True, polish_width: int = 480, polish_crop: int = 200,
                       max_growth: float = 1.6, structure: float = 0.2, sharpness: float = 2.0,
                       progress: Optional[Callable[[float, str], None]] = None,
                       splat_budget: Optional[int] = None, sh_degree: Optional[int] = None,
                       threads: Optional[int] = None, seed_share: float = 0.8, use_normals: bool = True,
                       view_colour: Optional[bool] = None,
                       guard: Optional[Callable[..., Optional[str]]] = None,
                       polish_backend: str = "cpu",
                       exposure_balance: Optional[bool] = None) -> Tuple[Dict[str, np.ndarray], dict]:
    """COLMAP export folder → finished splats. Uses the export's dense cloud
    (dense_points.ply) when it has one, otherwise points3D. Returns
    (splats, info); info["warning"] says when there are too few points to
    expect good splats.

    splat_budget: thin the seed cloud evenly and keep the result (surroundings and growth included)
    within this many splats. seed_share: the part of it given to the seed when surroundings or growth
    will follow. sh_degree: 0 keeps one colour per splat, 1 or more lets polish learn view colour.
    view_colour: optionally fit degree-2 view-dependent colour from the training photos; None
    preserves the existing shot-angle-only default. Validate this experiment on held-out views.
    threads: limit on worker threads. guard: see splat_polish.polish."""
    if threads:
        from .cpu_threads import thread_limit
        with thread_limit(threads):
            return _splats_from_export(folder, polish_steps, hold_out, clean, surroundings, polish_width,
                                       polish_crop, max_growth, structure, sharpness, progress, splat_budget,
                                       sh_degree, threads, seed_share, use_normals, view_colour, guard, exposure_balance, polish_backend)
    return _splats_from_export(folder, polish_steps, hold_out, clean, surroundings, polish_width, polish_crop,
                               max_growth, structure, sharpness, progress, splat_budget, sh_degree, threads,
                               seed_share, use_normals, view_colour, guard, exposure_balance, polish_backend)


def _splats_from_export(folder, polish_steps, hold_out, clean, surroundings, polish_width, polish_crop,
                        max_growth, structure, sharpness, progress, splat_budget, sh_degree, threads,
                        seed_share, use_normals, view_colour, guard, exposure_balance, polish_backend):
    pr = progress or (lambda f, m: None)
    scene = load_colmap(folder)
    info: dict = {"source": "points3D", "polish_steps": int(polish_steps),
                  "polish_status": "photo-trained" if polish_steps > 0 else "untrained geometry preview"}
    sparse_count = int(len(scene.xyz))
    info["sparse_points"] = sparse_count
    dense = Path(folder) / "dense_points.ply"
    saved = None
    if dense.exists():
        P, C, N = read_point_ply_full(str(dense))
        if len(P) < 100:
            raise ValueError(
                f"dense_points.ply exists but contains only {len(P):,} usable points. "
                "Refusing to silently fall back to the sparse COLMAP cloud; rebuild or re-export the dense cloud."
            )
        # The dense export is authoritative even when it contains fewer points
        # than COLMAP points3D. Dense filtering/cleanup can intentionally remove
        # sparse outliers; comparing counts silently selected the wrong cloud.
        scene.xyz, scene.rgb = P, C
        info["source"] = "dense cloud"
        info["dense_points"] = int(len(P))
        if use_normals:
            scene.normals = N
    else:
        info["dense_points"] = 0
    brush = Path(folder) / "brush_points.ply"
    if use_normals and info["source"] == "points3D":
        if saved is None and brush.exists():
            try:
                P, _, N = read_point_ply_full(str(brush))
                saved = (P, N) if N is not None else None
            except (ValueError, OSError):
                saved = None
        if saved is not None:
            scene.normals = _carry_normals(saved[0], saved[1], scene.xyz)
    if scene.normals is not None:
        info["normals"] = "saved"
    info["points"] = len(scene.xyz)
    if len(scene.xyz) < MIN_POINTS:
        if info["source"] == "dense cloud":
            info["warning"] = (
                f"The detected dense cloud contains {len(scene.xyz):,} points, below the "
                f"{MIN_POINTS:,}-point heuristic. Point count alone does not prove that the cloud has gaps: "
                "inspect its spatial coverage and the held-out render before deciding whether densification is needed. "
                "The existing dense cloud was detected and used."
            )
        else:
            info["warning"] = (
                f"Only {len(scene.xyz):,} sparse points were found. Build the dense cloud in ④ Scene "
                "and export again before judging final splat quality."
            )
    if (Path(folder) / "shot_angles.json").exists():
        # placed by shot angle: few photos far apart on an outline-carved shape, so the most face-on
        # photo should win each point (blending them smears), and there's no room around the object
        sharpness, surroundings = max(sharpness, 10.0), False
        info["shot_angles"] = True
        # every photo is a whole side here: holding one out for scoring would leave that side unpainted
        hold_out = False
    train, test = split_views(len(scene.names), 8 if hold_out else 0)
    # close-ups with a camera of their own are for Brush; here they're added below, onto the part they show
    train = [i for i in train if not scene.names[i].startswith("closeup_")]
    test = [i for i in test if not scene.names[i].startswith("closeup_")]
    info["train"], info["test"] = len(train), len(test)
    more = {"threads": threads} if threads else {}
    if splat_budget:
        from .splat_seed import cap_with_background, thin_cloud, thin_splats
        splat_budget = max(100, int(splat_budget))
        grows = surroundings or (polish_steps and max_growth > 1)
        seed = max(100, int(splat_budget * (seed_share if grows else 1.0)))
        if len(scene.xyz) > seed:
            pr(0.01, f"Thinning {len(scene.xyz):,} points to {seed:,}")
            scene.xyz, scene.rgb, scene.normals = thin_cloud(scene.xyz, scene.rgb, scene.normals, seed)
        info["seed_points"], info["splat_budget"] = len(scene.xyz), splat_budget
    use_view_colour = bool(info.get("shot_angles")) if view_colour is None else bool(view_colour)
    use_exposure_balance = (not use_view_colour) if exposure_balance is None else bool(exposure_balance)
    sp = make_splats(scene, train, sharpness=sharpness, exposure_balance=use_exposure_balance,
                     view_colour=use_view_colour, progress=lambda f, m: pr(0.25 * f, m), **more)
    surface_count = len(sp["xyz"])
    info["surface_splats"] = surface_count
    info["view_colour"] = use_view_colour
    info["exposure_balance"] = use_exposure_balance
    if splat_budget and not surroundings and len(sp["xyz"]) > splat_budget:
        sp = thin_splats(sp, splat_budget)
        surface_count = len(sp["xyz"])
        info["surface_splats"] = surface_count
    if surroundings:
        sp, binfo = add_background(scene, sp, train, progress=lambda f, m: pr(0.25 + 0.05 * f, m))
        surface_count = max(0, len(sp["xyz"]) - int(binfo["added"]))  # floor splats may have been replaced
        info["surface_splats"] = surface_count
        info["surroundings"] = binfo["added"]
        info["floor_replaced"] = binfo.get("floor_splats_replaced", 0)
        if splat_budget and len(sp["xyz"]) > splat_budget:
            before_cap = len(sp["xyz"])
            n_bg = int(binfo["added"])
            n_surface = before_cap - n_bg
            if n_bg > 0 and n_surface > 0:
                keep_bg = max(1, min(n_bg, int(round(splat_budget * n_bg / before_cap))))
                surface_count = max(1, splat_budget - keep_bg)
            else:
                surface_count = min(n_surface, splat_budget)
            sp = cap_with_background(sp, n_surface, splat_budget)
            info["surface_splats"] = surface_count
    if polish_steps:
        if polish_backend == "gpu":
            from .splat_polish_gpu import polish_gpu
            sp, gpu_stats = polish_gpu(scene, sp, train, steps=polish_steps, width=polish_width,
                                       structure=structure, geometry_count=surface_count,
                                       return_stats=True,
                                       progress=lambda f, m: pr(0.3 + 0.65 * f, m))
            info["polish_backend"] = "GPU · gsplat 2DGS (experimental)"
            info["gpu_refinement"] = gpu_stats
        elif polish_backend == "cpu":
            from .splat_polish import polish
            extra = {}
            if splat_budget:
                max_growth = min(max_growth, max(1.0, splat_budget / max(1, len(sp["xyz"]))))
            if sh_degree is not None and sh_degree <= 0 and "f_rest" not in sp:
                extra["lr_sh"] = 0.0
            if guard is not None:
                extra["guard"] = guard
            sp = polish(scene, sp, train, steps=polish_steps, width=polish_width, crop=polish_crop, max_growth=max_growth,
                        structure=structure,
                        progress=lambda f, m: pr(0.3 + 0.65 * f, m), **extra)
            info["polish_backend"] = "CPU · Alignner"
            if "lr_sh" in extra:
                sp.pop("f_rest", None)
        else:
            raise ValueError(f"Unknown splat polish backend: {polish_backend}")
    if clean:
        from .splat_clean import clean_splats
        arr = _as_struct(sp)
        # spikes only: floater removal deleted splats that help (−0.8 dB on the real cap set)
        cl, rep = clean_splats(arr, strength=60, remove_floaters=False)
        sp = _from_struct(cl)
        info["clean"] = rep.as_text()
    if (Path(folder) / "closeups.json").exists():
        from .closeup_place import add_closeups
        sp, parts = add_closeups(folder, scene, sp, progress=lambda f, m: pr(0.96 + 0.03 * f, m))
        info["closeups"] = [p.__dict__ for p in parts]
    if splat_budget and len(sp["xyz"]) > splat_budget:
        sp = thin_splats(sp, splat_budget)
    info["splats"] = len(sp["xyz"])
    pr(1.0, f"{len(sp['xyz']):,} splats")
    return sp, info


_NAMES = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
          "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]


def _as_struct(s: Dict[str, np.ndarray]) -> np.ndarray:
    n_rest = s["f_rest"].shape[1] if "f_rest" in s else 0
    names = _NAMES[:9] + [f"f_rest_{i}" for i in range(n_rest)] + _NAMES[9:]
    arr = np.zeros(len(s["xyz"]), dtype=[(k, "<f4") for k in names])
    for i in range(n_rest):
        arr[f"f_rest_{i}"] = s["f_rest"][:, i]
    arr["x"], arr["y"], arr["z"] = s["xyz"].T
    arr["nx"], arr["ny"], arr["nz"] = s["normal"].T
    arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"] = s["f_dc"].T
    arr["opacity"] = s["opacity"]
    arr["scale_0"], arr["scale_1"], arr["scale_2"] = s["scale"].T
    arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"] = s["rot"].T
    return arr


def _from_struct(a: np.ndarray) -> Dict[str, np.ndarray]:
    st = lambda *k: np.stack([a[x] for x in k], 1)
    out = {"xyz": st("x", "y", "z"), "normal": st("nx", "ny", "nz"), "f_dc": st("f_dc_0", "f_dc_1", "f_dc_2"),
           "opacity": a["opacity"].copy(), "scale": st("scale_0", "scale_1", "scale_2"),
           "rot": st("rot_0", "rot_1", "rot_2", "rot_3")}
    rest = sorted([k for k in a.dtype.names if k.startswith("f_rest_")], key=lambda k: int(k.split("_")[-1]))
    if rest:
        out["f_rest"] = st(*rest)
    return out


# ───────────────────────────────────────────── the rest of the scene
def _floor_plane(scene: Scene, train: List[int]) -> Optional[Tuple[np.ndarray, float]]:
    """The lowest big horizontal plane under the cameras (the floor), as (n, d)
    with n·x + d = 0 and n pointing up. RANSAC over the points."""
    up = -np.mean([scene.R[i][1] for i in train], axis=0)            # image "up" in the world
    up /= np.linalg.norm(up)
    P = scene.xyz[:: max(1, len(scene.xyz) // 200_000)]
    if len(P) < 500:
        return None
    ext = float(np.ptp(np.percentile(P, [5, 95], axis=0), axis=0).max())
    rng = np.random.default_rng(0)
    best = None
    h = P @ up
    for _ in range(400):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n /= nn
        if n @ up < 0:
            n = -n
        if n @ up < np.cos(np.radians(25)):
            continue
        d = -n @ a
        inl = np.abs(P @ n + d) < 0.01 * ext
        cnt = int(inl.sum())
        if cnt < 0.03 * len(P):
            continue
        height = float(np.median(h[inl]))
        # lowest plane wins among the well-supported ones (floor below the table)
        key = (-height, cnt)
        if best is None or key > best[0]:
            best = (key, n, d, inl)
    if best is None:
        return None
    _, n, d, inl = best
    Q = P[inl]
    c = Q.mean(0)
    _, _, vt = np.linalg.svd(Q - c, full_matrices=False)               # refine on the inliers
    n2 = vt[2] * (1 if vt[2] @ up > 0 else -1)
    return n2, float(-n2 @ c)


def add_background(scene: Scene, sp: Dict[str, np.ndarray], train: List[int], *, width: int = 320, grid: int = 3,
                   cover: float = 0.9, floor_carpet: bool = True, carpet_width: int = 480, carpet_grid: int = 2,
                   progress: Optional[Callable[[float, str], None]] = None) -> Tuple[Dict[str, np.ndarray], dict]:
    """Splats for everything the photos show but the surface splats don't
    cover: the floor (continued as a plane) and the surroundings (a distant
    backdrop around the scene), coloured from the photos. Polishing then
    trains them with the rest."""
    from scipy.spatial import cKDTree
    from .splat_eval import load_splats, render
    pr = progress or (lambda f, m: None)
    import tempfile, os
    fd, path = tempfile.mkstemp(suffix=".ply"); os.close(fd)
    write_splat_ply(path, sp)
    view = load_splats(path); os.unlink(path)
    centre = np.median(scene.xyz, axis=0)
    cams = np.array([scene.centre(i) for i in train])
    r_back = 2.5 * float(np.max(np.linalg.norm(cams - centre, axis=1)))
    floor = _floor_plane(scene, train)
    replaced = 0
    if floor is not None and floor_carpet:
        # The dense step only finds points on the floor's texture (tile grout, cracks), so floor
        # splats end up as stripes and smears. Drop them and lay an even carpet of splats over the
        # whole visible floor instead, finer than the rest of the backdrop, coloured from the photos.
        n_, d_ = floor
        ext = float(np.ptp(np.percentile(scene.xyz, [5, 95], axis=0), axis=0).max())
        on_floor = np.abs(sp["xyz"].astype(np.float64) @ n_ + d_) < 0.006 * ext
        replaced = int(on_floor.sum())
        if replaced:
            sp = {k: v[~on_floor] for k, v in sp.items()}
            fd, path = tempfile.mkstemp(suffix=".ply"); os.close(fd)
            write_splat_ply(path, sp)
            view = load_splats(path); os.unlink(path)
        width, grid = carpet_width, carpet_grid
    pts, cols, nrm, size = [], [], [], []
    for k, i in enumerate(train):
        w0, h0 = scene.size[i]
        s = width / w0
        w, h = width, round(h0 * s)
        K = scene.K[i].copy(); K[:2] *= s
        _, alpha = render(view, K, scene.R[i], scene.t[i], w, h, with_alpha=True)
        img = cv2.resize(cv2.imread(scene.paths[i]), (w, h), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        ys, xs = np.mgrid[grid // 2:h:grid, grid // 2:w:grid]
        ys, xs = ys.ravel(), xs.ravel()
        hole = alpha[ys, xs] < cover
        keep = export_keep(scene.paths[i], (w, h))
        if keep is not None:
            hole &= keep[ys, xs]                                           # not from what you left out
        ys, xs = ys[hole], xs[hole]
        if not len(ys):
            continue
        rays_c = np.stack([(xs - K[0, 2]) / K[0, 0], (ys - K[1, 2]) / K[1, 1], np.ones(len(xs))], 1)
        rays = rays_c @ scene.R[i]                                         # world directions
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        o = scene.centre(i)
        hit = np.full(len(rays), np.inf); nn = np.zeros((len(rays), 3))
        if floor is not None:
            n, d = floor
            den = rays @ n
            tf = -(o @ n + d) / np.where(np.abs(den) > 1e-9, den, np.nan)
            okf = np.isfinite(tf) & (tf > 0) & (tf < r_back)
            hit[okf] = tf[okf]; nn[okf] = n
        # backdrop: sphere around the scene
        oc = o - centre
        b = rays @ oc
        disc = b * b - (oc @ oc - r_back ** 2)
        ts = -b + np.sqrt(np.maximum(disc, 0))
        back = ~np.isfinite(hit) | (hit > ts)
        hit[back] = ts[back]
        X = o + rays * hit[:, None]
        nn[back] = -(X[back] - centre) / np.linalg.norm(X[back] - centre, axis=1, keepdims=True)
        # splat size: the footprint of one grid cell at that distance, seen face-on
        foot = grid * hit / K[0, 0] / np.maximum(np.abs(np.einsum("ij,ij->i", rays, nn)), 0.25)
        pts.append(X); cols.append(img[ys, xs].astype(np.float64)); nrm.append(nn); size.append(foot)
        pr((k + 1) / len(train), f"Surroundings from photo {k + 1}/{len(train)}")
    info = {"floor": floor is not None, "floor_splats_replaced": replaced}
    if not pts:
        return sp, {**info, "added": 0}
    X = np.concatenate(pts); C = np.concatenate(cols); N = np.concatenate(nrm); F = np.concatenate(size)
    # merge splats several photos put in the same place (cells about one footprint wide)
    cell = np.floor(X / np.maximum(F, 1e-9)[:, None]).astype(np.int64)
    _, first, inv = np.unique(cell, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    cnt = np.bincount(inv)
    Cm = np.stack([np.bincount(inv, weights=C[:, c]) for c in range(3)], 1) / cnt[:, None]
    X, N, F = X[first], N[first], F[first]
    # don't put background where real surface splats already are
    near_surface = cKDTree(sp["xyz"]).query(X, k=1)[0] < 0.2 * F
    keep = ~near_surface
    X, N, F, Cm = X[keep], N[keep], F[keep], Cm[keep]
    a = np.where(np.abs(N[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    T1 = np.cross(N, a); T1 /= np.linalg.norm(T1, axis=1, keepdims=True)
    T2 = np.cross(N, T1)
    sig = 0.6 * F
    bg = {"xyz": X.astype(np.float32), "normal": N.astype(np.float32),
          "f_dc": ((Cm / 255.0 - 0.5) / SH_C0).astype(np.float32),
          "opacity": np.full(len(X), np.log(0.97 / 0.03), np.float32),
          "scale": np.log(np.stack([sig, sig, 0.15 * sig], 1)).astype(np.float32),
          "rot": _quat_from_basis(T1, T2, N).astype(np.float32)}
    out = {k: np.concatenate([sp[k], bg[k]]) for k in ("xyz", "normal", "f_dc", "opacity", "scale", "rot")}
    if "f_rest" in sp:
        out["f_rest"] = np.concatenate([sp["f_rest"], np.zeros((len(X), sp["f_rest"].shape[1]), np.float32)])
    return out, {**info, "added": int(len(X))}
