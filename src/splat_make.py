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


def load_colmap(folder: str) -> Scene:
    from .sfm import read_colmap_bin
    root = Path(folder)
    sp = root / "sparse" / "0"
    if not sp.exists():
        sp = root / "sparse"
    if not (sp / "cameras.bin").exists():
        raise ValueError(f"No COLMAP model (sparse/0/cameras.bin) in {folder}")
    m = read_colmap_bin(str(sp)) if (sp / "points3D.bin").stat().st_size < 50_000_000 else None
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
    """Standard protocol: every 8th photo is held out for scoring."""
    test = [i for i in range(n) if every and i % every == 0]
    train = [i for i in range(n) if i not in set(test)]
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
def make_splats(scene: Scene, train: List[int], *, k: int = 8, overlap: float = 0.65, flat: float = 0.35,
                opacity: float = 0.97, max_side: int = 1000, map_side: int = 900,
                progress: Optional[Callable[[float, str], None]] = None) -> Dict[str, np.ndarray]:
    """Points → surface discs with colours solved from the training photos."""
    from scipy.spatial import cKDTree
    from .dense import estimate_normals
    pr = progress or (lambda f, m: None)
    P = scene.xyz
    if len(P) < 100:
        raise ValueError("Too few points — export with the dense cloud (Everything / Brush-ready).")
    pr(0.02, "Surface normals")
    N = estimate_normals(P.astype(np.float32), k=16).astype(np.float64)
    dist, _ = cKDTree(P).query(P, k=k + 1, workers=-1)
    spacing = np.median(dist[:, 1:], axis=1)
    typical = float(np.median(spacing))
    lonely = spacing > 3.0 * typical                               # strays in the air: no splat at all
    spacing = np.minimum(spacing, 1.5 * typical)                   # sparse areas don't get huge discs

    # colours from the training photos
    acc = np.zeros((len(P), 3)); wsum = np.zeros(len(P))
    samples: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    cams = np.array([scene.centre(i) for i in train])
    for n, i in enumerate(train):
        w0, h0 = scene.size[i]
        s = min(1.0, max_side / max(w0, h0))
        img = cv2.imread(scene.paths[i], cv2.IMREAD_COLOR)
        if img is None:
            continue
        if s < 1:
            img = cv2.resize(img, (round(w0 * s), round(h0 * s)), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        K = scene.K[i].copy(); K[:2] *= s
        # visibility at a coarser z-buffer (holes between points would leak)
        sm = min(1.0, map_side / max(w0, h0)) * 0.5
        Km = scene.K[i].copy(); Km[:2] *= sm
        wm, hm = round(w0 * sm), round(h0 * sm)
        um, vm, z, ok, depth = _zbuffer(P, Km, scene.R[i], scene.t[i], wm, hm)
        idx = np.nonzero(ok)[0]
        zi = depth[np.round(vm[idx]).astype(int), np.round(um[idx]).astype(int)]
        idx = idx[z[idx] <= zi * 1.01 + 3 * spacing[idx]]
        if not len(idx):
            continue
        Xc = P[idx] @ scene.R[i].T + scene.t[i]
        u = K[0, 0] * Xc[:, 0] / Xc[:, 2] + K[0, 2]
        v = K[1, 1] * Xc[:, 1] / Xc[:, 2] + K[1, 2]
        col = _bilinear(img.astype(np.float32), u, v)[:, ::-1]          # → RGB
        ray = scene.centre(i)[None, :] - P[idx]
        ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        cosv = np.abs(np.einsum("ni,ni->n", ray, N[idx]))
        wgt = np.maximum(cosv, 0.05) ** 2
        samples.append((idx, col, wgt))
        acc[idx] += col * wgt[:, None]; wsum[idx] += wgt
        pr(0.05 + 0.75 * (n + 1) / len(train), f"Colours from photo {n + 1}/{len(train)}")
    seen = wsum > 0
    mean = np.where(seen[:, None], acc / np.maximum(wsum, 1e-9)[:, None], 0)
    # second pass: drop samples far from the first estimate (highlights, occluders)
    acc[:] = 0; wsum2 = np.zeros(len(P))
    for idx, col, wgt in samples:
        d = np.abs(col - mean[idx]).sum(1)
        keep = d < 60
        acc[idx[keep]] += col[keep] * wgt[keep, None]; wsum2[idx[keep]] += wgt[keep]
    good = wsum2 > 0
    colour = np.where(good[:, None], acc / np.maximum(wsum2, 1e-9)[:, None], mean)

    # orient normals towards the cameras that see them, build disc frames
    near = cams[cKDTree(cams).query(P)[1]]
    flip = np.einsum("ni,ni->n", near - P, N) < 0
    N[flip] *= -1
    a = np.where(np.abs(N[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    T1 = np.cross(N, a); T1 /= np.linalg.norm(T1, axis=1, keepdims=True)
    T2 = np.cross(N, T1)
    sig = overlap * spacing
    scale = np.stack([sig, sig, np.maximum(flat * sig, 1e-6)], 1)
    rot = _quat_from_basis(T1, T2, N)
    keep = seen & ~lonely
    pr(0.95, "Writing splats")
    f_dc = (np.clip(colour, 0, 255) / 255.0 - 0.5) / SH_C0
    a_ = np.clip(opacity, 1e-4, 1 - 1e-4)
    return {"xyz": P[keep].astype(np.float32), "normal": N[keep].astype(np.float32),
            "f_dc": f_dc[keep].astype(np.float32),
            "opacity": np.full(int(keep.sum()), math.log(a_ / (1 - a_)), np.float32),
            "scale": np.log(scale[keep]).astype(np.float32), "rot": rot[keep].astype(np.float32)}


def write_splat_ply(path: str, s: Dict[str, np.ndarray]) -> None:
    n = len(s["xyz"])
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
             "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    arr = np.zeros(n, dtype=[(k, "<f4") for k in names])
    arr["x"], arr["y"], arr["z"] = s["xyz"].T
    arr["nx"], arr["ny"], arr["nz"] = s["normal"].T
    arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"] = s["f_dc"].T
    arr["opacity"] = s["opacity"]
    arr["scale_0"], arr["scale_1"], arr["scale_2"] = s["scale"].T
    arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"] = s["rot"].T
    head = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {n}\n" + \
           "".join(f"property float {k}\n" for k in names) + "end_header\n"
    with open(path, "wb") as f:
        f.write(head.encode("ascii")); f.write(arr.tobytes())


# ───────────────────────────────────────────── whole pipeline (app + command line)
def read_point_ply(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """x y z red green blue binary PLY (Alignner's dense / Brush-ready clouds)."""
    data = Path(path).read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    rec = np.frombuffer(data[end:], dtype=[("p", "<f4", 3), ("c", "u1", 3)])
    return rec["p"].astype(np.float64), rec["c"].copy()


MIN_POINTS = 50_000


def splats_from_export(folder: str, *, polish_steps: int = 0, hold_out: bool = True, clean: bool = True,
                       progress: Optional[Callable[[float, str], None]] = None) -> Tuple[Dict[str, np.ndarray], dict]:
    """COLMAP export folder → finished splats. Uses the export's dense cloud
    (dense_points.ply) when it has one, otherwise points3D. Returns
    (splats, info); info["warning"] says when there are too few points to
    expect good splats."""
    pr = progress or (lambda f, m: None)
    scene = load_colmap(folder)
    info: dict = {"source": "points3D"}
    dense = Path(folder) / "dense_points.ply"
    if dense.exists():
        P, C = read_point_ply(str(dense))
        if len(P) > len(scene.xyz):
            scene.xyz, scene.rgb = P, C
            info["source"] = "dense cloud"
    info["points"] = len(scene.xyz)
    if len(scene.xyz) < MIN_POINTS:
        info["warning"] = (f"Only {len(scene.xyz):,} points: splats will have gaps. Build the dense cloud in "
                           "④ Scene and export again for solid splats.")
    train, test = split_views(len(scene.names), 8 if hold_out else 0)
    info["train"], info["test"] = len(train), len(test)
    sp = make_splats(scene, train, progress=lambda f, m: pr(0.3 * f, m))
    if polish_steps:
        from .splat_polish import polish
        sp = polish(scene, sp, train, steps=polish_steps, width=480, crop=200,
                    progress=lambda f, m: pr(0.3 + 0.65 * f, m))
    if clean:
        from .splat_clean import clean_splats
        arr = _as_struct(sp)
        # spikes only: floater removal deleted splats that help (−0.8 dB on the real cap set)
        cl, rep = clean_splats(arr, strength=60, remove_floaters=False)
        sp = _from_struct(cl)
        info["clean"] = rep.as_text()
    info["splats"] = len(sp["xyz"])
    pr(1.0, f"{len(sp['xyz']):,} splats")
    return sp, info


_NAMES = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
          "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]


def _as_struct(s: Dict[str, np.ndarray]) -> np.ndarray:
    arr = np.zeros(len(s["xyz"]), dtype=[(k, "<f4") for k in _NAMES])
    arr["x"], arr["y"], arr["z"] = s["xyz"].T
    arr["nx"], arr["ny"], arr["nz"] = s["normal"].T
    arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"] = s["f_dc"].T
    arr["opacity"] = s["opacity"]
    arr["scale_0"], arr["scale_1"], arr["scale_2"] = s["scale"].T
    arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"] = s["rot"].T
    return arr


def _from_struct(a: np.ndarray) -> Dict[str, np.ndarray]:
    st = lambda *k: np.stack([a[x] for x in k], 1)
    return {"xyz": st("x", "y", "z"), "normal": st("nx", "ny", "nz"), "f_dc": st("f_dc_0", "f_dc_1", "f_dc_2"),
            "opacity": a["opacity"].copy(), "scale": st("scale_0", "scale_1", "scale_2"),
            "rot": st("rot_0", "rot_1", "rot_2", "rot_3")}
