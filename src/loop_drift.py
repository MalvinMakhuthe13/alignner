"""Drift-scaled loop-closure limit: how far a pair may disagree with the way round.

The loop check chains the strongest pairs into a spanning tree and compares every other
pair's rotation with the rotation the tree gives between the same two photos. Each pair's
rotation carries a little noise, and along a chain of L pairs that noise adds up like a
random walk: the expected disagreement grows with sqrt(L). A single fixed limit is wrong
both ways - too tight for the long way round a big orbit (true loop closures were dropped)
and too loose between neighbouring photos (a look-alike pair 15 degrees off slipped through).

Here the noise per pair is read from the set itself: in every triangle of pairs the three
rotations should chain back to no turn at all, so the leftover turn of a triangle is pure
noise from three pairs. Its median gives the per-pair noise (robust: a few look-alike
pairs in some triangles don't move the median). Each checked pair then gets

    limit(L) = min(cap, max(floor(L), k * s * sqrt(L)))      L = tree hops + 1 (the cycle)
    floor(L) = min(legacy, f0 * sqrt(L))

The floor covers what the noise model misses: a lens guess that is off bends every turn the
same way, which adds up linearly and not like a random walk, so for long cycles the limit
never drops below the old fixed one. When the triangles themselves disagree a lot (more than
SIGMA_TRUST per axis), the turns are bent rather than noisy - before the focal search a wrong
lens guess does that - so the limit is not loosened past the old one and the lens retries in
the loop check still see the same counts as before. The cap keeps mirror-image and look-alike turns
(near 180 degrees, or any large wrong rotation) out however long the cycle is.

Each pair also gets a confidence: the chance that pure noise along its cycle would disagree
at least this much (the tail of the Maxwell distribution of a 3-D Gaussian turn)."""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np

K_SIGMA = 5.0        # a true pair is left out by noise alone about 1 time in 10^5
F0_DEG = 6.0         # floor per sqrt(cycle length): 8.5 deg for a triangle, 12 deg for 4 pairs
CAP_DEG = 45.0       # never accept more than this, however long the way round
SIGMA_TRUST = 1.0    # per-axis deg; above this the turns are bent (a lens guess that is off), not noisy
MIN_TRIANGLES = 8    # fewer triangles than this: the noise can't be read, use the fixed limit
MAX_TRIANGLES = 4000
MAXWELL_MEDIAN = 1.5382   # median of the length of a 3-D standard normal vector


def _angles(R: np.ndarray) -> np.ndarray:
    tr = np.einsum("nii->n", R)
    return np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))


def pair_noise(chosen: Dict[Tuple[int, int], np.ndarray]) -> Tuple[float, int]:
    """Per-axis rotation noise of one pair in degrees, from the triangles of pairs, and how
    many triangles it came from. chosen[(i, j)] (i < j or not) maps photo i to photo j."""
    nbr: Dict[int, set] = {}
    for i, j in chosen:
        nbr.setdefault(i, set()).add(j)
        nbr.setdefault(j, set()).add(i)

    def get(a, b):
        R = chosen.get((a, b))
        return R if R is not None else chosen[(b, a)].T

    A, B, C = [], [], []
    for a, b in sorted(chosen):
        lo, hi = min(a, b), max(a, b)
        for c in sorted(nbr[lo] & nbr[hi]):
            if c > hi:
                A.append(get(lo, hi)); B.append(get(hi, c)); C.append(get(c, lo))
                if len(A) >= MAX_TRIANGLES:
                    break
        if len(A) >= MAX_TRIANGLES:
            break
    if len(A) < MIN_TRIANGLES:
        return float("nan"), len(A)
    loop = np.asarray(C) @ np.asarray(B) @ np.asarray(A)      # lo -> hi -> c -> lo
    med = float(np.median(_angles(loop)))
    return med / (MAXWELL_MEDIAN * math.sqrt(3.0)), len(A)


def limits(cycle_len: np.ndarray, s: float, legacy: float) -> np.ndarray:
    """Allowed disagreement in degrees for cycles of cycle_len pairs."""
    L = np.maximum(np.asarray(cycle_len, np.float64), 2.0)
    floor = np.minimum(legacy, F0_DEG * np.sqrt(L))
    cap = max(CAP_DEG, legacy) if s <= SIGMA_TRUST else legacy
    return np.minimum(cap, np.maximum(floor, K_SIGMA * s * np.sqrt(L)))


def confidence(d_deg: np.ndarray, cycle_len: np.ndarray, s: float) -> np.ndarray:
    """Chance that noise alone along the cycle disagrees at least d_deg (1 = fits perfectly)."""
    L = np.maximum(np.asarray(cycle_len, np.float64), 2.0)
    z = np.asarray(d_deg, np.float64) / (max(s, 1e-9) * np.sqrt(L))
    z = np.nan_to_num(z, nan=np.inf)
    erfc = np.vectorize(math.erfc, otypes=[float])
    return np.clip(erfc(z / math.sqrt(2)) + math.sqrt(2 / math.pi) * z * np.exp(-0.5 * z * z), 0.0, 1.0)


def tree_hops(parent: Dict[int, int], depth: Dict[int, int], pairs) -> np.ndarray:
    """Tree hops between the two photos of each pair (both in the same tree), by binary lifting."""
    nodes = sorted(depth)
    idx = {v: n for n, v in enumerate(nodes)}
    up0 = np.array([idx[parent.get(v, v)] for v in nodes], np.int64)
    dep = np.array([depth[v] for v in nodes], np.int64)
    ups = [up0]
    while (1 << len(ups)) <= max(1, int(dep.max(initial=0))):
        ups.append(ups[-1][ups[-1]])
    a = np.array([idx[p[0]] for p in pairs], np.int64)
    b = np.array([idx[p[1]] for p in pairs], np.int64)
    if not len(a):
        return np.zeros(0, np.int64)
    da, db = dep[a], dep[b]
    swap = da < db
    a, b = np.where(swap, b, a), np.where(swap, a, b)
    diff = np.abs(da - db)
    for k, up in enumerate(ups):
        sel = (diff >> k) & 1 == 1
        a = np.where(sel, up[a], a)
    for up in reversed(ups):
        na, nb = up[a], up[b]
        move = na != nb
        a, b = np.where(move, na, a), np.where(move, nb, b)
    lca = np.where(a == b, a, ups[0][a])
    return da + db - 2 * dep[lca]
