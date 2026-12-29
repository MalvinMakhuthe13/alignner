"""
Dense-cloud seeding: thin a point cloud to a splat budget while covering the surface evenly, and
turn an export's dense cloud into starting discs for Brush.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np


def _keys(Q: np.ndarray, vox: float) -> np.ndarray:
    k = np.floor(Q / vox).astype(np.int64)
    k = np.clip(k, 0, (1 << 21) - 1)
    return (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]


def even_indices(points: np.ndarray, budget: int) -> np.ndarray:
    """Indices of at most 'budget' points spread evenly over the surface.

    One point per voxel, with the voxel size searched so that just under 'budget' voxels are filled;
    the few places left go to a second point in the fullest voxels. Crowded areas lose the most and
    thinly sampled areas keep theirs, so coverage stays even. Returns sorted indices."""
    n = len(points)
    budget = int(budget)
    if budget <= 0:
        return np.zeros(0, np.int64)
    if n <= budget:
        return np.arange(n)
    P = np.asarray(points, np.float64)
    sample = P[:: max(1, n // 100_000)]
    lo, hi = np.percentile(sample, 1, axis=0), np.percentile(sample, 99, axis=0)
    ext = float(np.max(hi - lo)) or float(np.max(np.ptp(P, axis=0))) or 1.0
    # stray far points are pulled to a box around the bulk, so they can't stretch the grid
    Q = np.clip(P, lo - ext, hi + ext) - (lo - ext)

    # a surface's voxel count falls roughly with 1/size²; bracket, then bisect
    size = ext / math.sqrt(budget)
    count = lambda s: len(np.unique(_keys(Q, s)))  # noqa: E731
    c = count(size)
    if c > budget:
        small, big = size, size * 2
        while count(big) > budget and big < 8 * ext:
            small, big = big, big * 2
    else:
        small, big = size / 2, size
        while count(small) <= budget and small > ext / 1e5:
            small, big = small / 2, small
    for _ in range(14):
        mid = math.sqrt(small * big)
        m = count(mid)
        if m > budget:
            small = mid
        else:
            big = mid
            if m >= 0.97 * budget:
                break
    keys = _keys(Q, big)
    centre = (np.floor(Q / big) + 0.5) * big
    off = ((Q - centre) ** 2).sum(1)
    order = np.lexsort((off, keys))                      # per voxel, the most central point first
    ks = keys[order]
    first = np.r_[True, ks[1:] != ks[:-1]]
    starts = np.nonzero(first)[0]
    chosen = order[starts]
    if len(chosen) > budget:                             # only with a degenerate cloud
        chosen = chosen[np.linspace(0, len(chosen) - 1, budget).astype(np.int64)]
    room = budget - len(chosen)
    if room > 0:
        cnt = np.diff(np.r_[starts, n])
        rank = np.argsort(-cnt, kind="stable")
        extra = []
        depth = 1
        while room > 0 and depth <= cnt.max():
            have = rank[cnt[rank] > depth][:room]
            if not len(have):
                break
            # the point farthest from the centre on this round spreads the pair out
            extra.append(order[starts[have] + cnt[have] - depth])
            room -= len(have)
            depth += 1
        if extra:
            chosen = np.concatenate([chosen] + extra)
    return np.sort(chosen)


def thin_cloud(points, colors, normals=None, budget: int = 0) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    if not budget or len(points) <= budget:
        return points, colors, normals
    i = even_indices(points, budget)
    return points[i], colors[i], None if normals is None else normals[i]


def thin_splats(sp: Dict[str, np.ndarray], budget: int) -> Dict[str, np.ndarray]:
    """Keep at most 'budget' splats, evenly spread, grown to cover the same surface."""
    n = len(sp["xyz"])
    if not budget or n <= budget:
        return sp
    i = even_indices(sp["xyz"], budget)
    out = {k: v[i] for k, v in sp.items()}
    out["scale"] = (out["scale"] + 0.5 * math.log(n / len(i))).astype(sp["scale"].dtype)
    return out


def cap_with_background(sp: Dict[str, np.ndarray], n_surface: int, budget: int) -> Dict[str, np.ndarray]:
    """Fit surface splats (first n_surface) plus surroundings (the rest) into 'budget'.
    Each part is thinned on its own, because the far backdrop has a very different spacing."""
    n = len(sp["xyz"])
    if not budget or n <= budget:
        return sp
    n_bg = n - n_surface
    if n_bg <= 0 or n_surface <= 0:
        return thin_splats(sp, budget)
    keep_bg = max(1, min(n_bg, int(round(budget * n_bg / n))))
    keep_fg = max(1, budget - keep_bg)
    a = thin_splats({k: v[:n_surface] for k, v in sp.items()}, keep_fg)
    b = thin_splats({k: v[n_surface:] for k, v in sp.items()}, keep_bg)
    return {k: np.concatenate([a[k], b[k]]) for k in sp}


def has_seed_cloud(folder) -> bool:
    return any((Path(folder) / f).exists() for f in ("dense_points.ply", "brush_points.ply"))


def seed_discs(folder: str, out_ply: str, budget: int = 80_000, *, hold_out: bool = False,
               progress: Optional[Callable[[float, str], None]] = None) -> int:
    """Surface discs from the export's dense (or Brush-ready) cloud, thinned evenly to 'budget' and
    oriented by the saved normals. Written as a standard 3DGS PLY for Brush to start from."""
    from .splat_make import load_colmap, make_splats, read_point_ply_full, split_views, write_splat_ply
    scene = load_colmap(folder)
    for f in ("dense_points.ply", "brush_points.ply"):
        p = Path(folder) / f
        if p.exists():
            scene.xyz, scene.rgb, scene.normals = read_point_ply_full(str(p))
            break
    train, _ = split_views(len(scene.names), 8 if hold_out else 0)
    train = [i for i in train if not scene.names[i].startswith("closeup_")]
    scene.xyz, scene.rgb, scene.normals = thin_cloud(scene.xyz, scene.rgb, scene.normals, budget)
    sp = make_splats(scene, train, progress=progress)
    if not len(sp["xyz"]):
        raise ValueError("No seed discs could be made from this cloud.")
    Path(out_ply).parent.mkdir(parents=True, exist_ok=True)
    write_splat_ply(str(out_ply), sp)
    return len(sp["xyz"])
