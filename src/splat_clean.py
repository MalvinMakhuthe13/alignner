"""
Clean a trained Gaussian splat (Brush / gsplat / INRIA .ply) — CPU, no AI.

What makes a splat look dirty, and what is done about it:

* **Needles / spikes** – one axis much longer than the other two. The long
  axis is cut back to `needle_ratio` × the middle axis (the splat keeps its
  place, colour and orientation, it just stops being a spike). Flat discs
  (two long axes, one thin) are how real surfaces are drawn and are kept.
* **Oversized streaks and halos** – a splat far bigger than its neighbours.
  It is scaled down to `oversize` × the neighbourhood's typical size.
* **Invisible haze** – splats so transparent they only add noise and file size.
* **Floaters** – small clouds of splats hanging in the air, away from the
  object: points with few neighbours, and small disconnected clusters.

The .ply is read and written with every property kept as it was (spherical
harmonics included), only scales change and rows are removed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

_PLY_TYPES = {"char": "i1", "uchar": "u1", "short": "<i2", "ushort": "<u2", "int": "<i4", "uint": "<u4",
              "float": "<f4", "double": "<f8", "int8": "i1", "uint8": "u1", "int16": "<i2", "uint16": "<u2",
              "int32": "<i4", "uint32": "<u4", "float32": "<f4", "float64": "<f8"}


def read_splat_ply(path: str) -> Tuple[np.ndarray, list]:
    """Binary little-endian PLY with one 'vertex' element. Returns (structured
    array, header lines kept for writing)."""
    with open(path, "rb") as f:
        head = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError("Not a PLY file (no end_header).")
            s = line.decode("ascii", "replace").strip()
            head.append(s)
            if s == "end_header":
                break
        body = f.read()
    if head[0] != "ply":
        raise ValueError("Not a PLY file.")
    if not any(h.startswith("format binary_little_endian") for h in head):
        raise ValueError("Only binary little-endian splat .ply files are supported.")
    elements, cur = [], None
    for h in head:
        p = h.split()
        if p and p[0] == "element":
            cur = [p[1], int(p[2]), []]; elements.append(cur)
        elif p and p[0] == "property" and cur is not None:
            if p[1] == "list":
                raise ValueError("List properties are not supported in a splat .ply.")
            cur[2].append((p[2], _PLY_TYPES[p[1]]))
    if not elements or elements[0][0] != "vertex":
        raise ValueError("The .ply has no vertex element.")
    name, n, props = elements[0]
    dt = np.dtype(props)
    data = np.frombuffer(body[: n * dt.itemsize], dtype=dt, count=n).copy()
    needed = {"x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"}
    missing = needed - set(dt.names)
    if missing:
        raise ValueError("This .ply is a point cloud, not a trained Gaussian splat "
                         f"(missing {', '.join(sorted(missing))}). Compressed .ply exports aren't supported yet — "
                         "export the standard .ply from Brush.")
    return data, head


def write_splat_ply(path: str, data: np.ndarray, head: list) -> None:
    out = []
    for h in head:
        if h.startswith("element vertex"):
            h = f"element vertex {len(data)}"
        out.append(h)
    with open(path, "wb") as f:
        f.write(("\n".join(out) + "\n").encode("ascii"))
        f.write(data.tobytes())


@dataclass
class CleanReport:
    total: int
    needles_fixed: int
    oversized_fixed: int
    faint_removed: int
    floaters_removed: int
    kept: int

    def as_text(self) -> str:
        return (f"{self.total:,} splats → {self.kept:,}: {self.needles_fixed:,} spikes trimmed, "
                f"{self.oversized_fixed:,} oversized shrunk, {self.faint_removed:,} invisible and "
                f"{self.floaters_removed:,} floaters removed")


def _settings(strength: float) -> dict:
    s = float(np.clip(strength, 0, 100)) / 100.0
    lerp = lambda a, b: a + (b - a) * s
    return dict(needle_ratio=lerp(12.0, 3.0), oversize=lerp(8.0, 2.5), min_alpha=lerp(0.004, 0.03),
                floater_std=lerp(5.0, 3.5), min_cluster=lerp(0.002, 0.01))


def clean_splats(data: np.ndarray, *, strength: float = 60, remove_floaters: bool = True,
                 needle_ratio: Optional[float] = None, oversize: Optional[float] = None,
                 min_alpha: Optional[float] = None) -> Tuple[np.ndarray, CleanReport]:
    """Returns (cleaned structured array, report). `strength` 0–100 sets all
    thresholds at once; the explicit arguments override single ones."""
    from scipy.spatial import cKDTree
    st = _settings(strength)
    needle_ratio = needle_ratio or st["needle_ratio"]
    oversize = oversize or st["oversize"]
    min_alpha = st["min_alpha"] if min_alpha is None else min_alpha
    d = data.copy()
    n0 = len(d)
    P = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64)
    logS = np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], 1).astype(np.float64)
    S = np.exp(logS)
    alpha = 1.0 / (1.0 + np.exp(-d["opacity"].astype(np.float64)))
    ok = np.isfinite(P).all(1) & np.isfinite(S).all(1) & np.isfinite(alpha)

    # 1. invisible haze
    faint = ok & (alpha < min_alpha)
    keep = ok & ~faint

    # 2. needles: long axis vs middle axis
    order = np.argsort(S, axis=1)                      # short, mid, long
    rows = np.arange(n0)
    mid, lng = S[rows, order[:, 1]], S[rows, order[:, 2]]
    needle = keep & (lng > needle_ratio * mid)
    S[rows[needle], order[needle, 2]] = needle_ratio * mid[needle]

    # 3. oversized vs neighbourhood (typical size = median largest axis of k neighbours)
    idx = np.nonzero(keep)[0]
    over = np.zeros(n0, bool)
    fl = np.zeros(n0, bool)
    if len(idx) > 20:
        tree = cKDTree(P[idx])
        k = min(16, len(idx) - 1)
        dist, nb = tree.query(P[idx], k=k + 1, workers=-1)
        big = S[idx].max(1)
        local = np.median(big[nb[:, 1:]], axis=1)
        spacing = np.median(dist[:, 1:], axis=1)
        ref = local
        o = big > oversize * ref
        f = np.where(o, oversize * ref / np.maximum(big, 1e-12), 1.0)
        S[idx[o]] *= f[o, None]
        over[idx[o]] = True

        if remove_floaters:
            # isolated splats: neighbour distance far above the cloud's norm
            m = dist[:, 1:].mean(1)
            lm = np.log(m + 1e-12)
            med = np.median(lm); mad = np.median(np.abs(lm - med)) * 1.4826 + 1e-9
            lonely = lm > med + st["floater_std"] * mad
            fl[idx[lonely]] = True
            # small disconnected clusters (on a grid ~4× the typical spacing)
            vox = 4.0 * float(np.median(spacing))
            if vox > 0:
                live = idx[~lonely]
                lab = _voxel_components(P[live], vox)
                sizes = np.bincount(lab)
                small = sizes[lab] < max(20, st["min_cluster"] * len(live))
                fl[live[small]] = True
    keep &= ~fl
    d["scale_0"], d["scale_1"], d["scale_2"] = [np.log(np.maximum(S[:, i], 1e-12)).astype(d["scale_0"].dtype) for i in range(3)]
    out = d[keep]
    rep = CleanReport(total=n0, needles_fixed=int((needle & keep).sum()), oversized_fixed=int((over & keep).sum()),
                      faint_removed=int(faint.sum()), floaters_removed=int((fl & ~faint).sum()), kept=len(out))
    return out, rep


def _voxel_components(P: np.ndarray, vox: float) -> np.ndarray:
    """Label 26-connected components of occupied voxels; returns a label per point."""
    from scipy import ndimage
    k = np.floor((P - P.min(0)) / vox).astype(np.int64)
    dims = k.max(0) + 1
    if np.prod(dims.astype(np.float64)) > 3e8:          # very sparse / huge: coarser grid
        f = (np.prod(dims.astype(np.float64)) / 3e8) ** (1 / 3)
        return _voxel_components(P, vox * f * 1.05)
    grid = np.zeros(tuple(dims), bool)
    grid[k[:, 0], k[:, 1], k[:, 2]] = True
    lab, _ = ndimage.label(grid, structure=np.ones((3, 3, 3)))
    return lab[k[:, 0], k[:, 1], k[:, 2]]


def clean_file(src: str, dst: str, **kw) -> CleanReport:
    data, head = read_splat_ply(src)
    out, rep = clean_splats(data, **kw)
    write_splat_ply(dst, out, head)
    return rep
