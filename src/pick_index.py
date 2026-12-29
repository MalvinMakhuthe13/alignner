"""
Spatial index for accurate picking on the dense cloud (or splat centres).

The index is built once and cached. Its size comes from the hw_tier graphics
tier so an iGPU / mid-range CPU machine never holds a million-point tree in
the viewer. Picks snap to a real point, then onto that point's tangent plane,
so a click lands on the surface rather than on a fuzzy splat edge.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

from .splat_seed import even_indices

# Pick budgets mapped from the old hw_adapt table onto hw_tier names.
# hw_tier has one CPU bucket; RAM and thread count split it the same way
# hw_adapt split cpu_low / cpu_mid / cpu_high. Integrated graphics (the
# i5-7500 + HD 630 class) keep the 80 000-point / 14 px mid-range budget.
DEFAULT_PICK = {
    "cpu_low": 40_000,
    "cpu": 80_000,
    "cpu_high": 150_000,
    "igpu": 80_000,
    "entry": 120_000,
    "mid": 200_000,
    "high": 300_000,
}
DEFAULT_SNAP = {
    "cpu_low": 16,
    "cpu": 14,
    "cpu_high": 12,
    "igpu": 14,
    "entry": 12,
    "mid": 12,
    "high": 10,
}
DEFAULT_SNAP_PX = 14
FALLBACK_CFG = {"tier": "igpu", "hw_tier": "igpu", "pick_points": 80_000, "pick_snap_px": 14}
_CACHE: Dict[tuple, "PickIndex"] = {}


def _cpu_pick_tier(hw) -> str:
    """Split hw_tier's single CPU bucket by the same RAM/thread cuts hw_adapt used."""
    threads = int(getattr(hw, "threads", 0) or 0)
    ram = float(getattr(hw, "ram_gb", 0) or 0)
    if threads >= 12 and ram >= 24:
        return "cpu_high"
    if threads >= 4 and ram >= 12:
        return "cpu"
    return "cpu_low"


def pick_settings(hw=None, tier: Optional[str] = None) -> dict:
    """Pick-index size and snap radius for this computer, from hw_tier."""
    try:
        from . import hw_tier
        hw = hw if hw is not None else hw_tier.detect()
        order = hw_tier.config()["order"]
        chosen = tier if tier in order else hw_tier.default_choice()
        if chosen not in order:
            chosen = hw_tier.choose_tier(hw)
        pick_tier = _cpu_pick_tier(hw) if chosen == "cpu" else chosen
        return {
            "tier": pick_tier,
            "hw_tier": chosen,
            "pick_points": int(DEFAULT_PICK.get(pick_tier, FALLBACK_CFG["pick_points"])),
            "pick_snap_px": int(DEFAULT_SNAP.get(pick_tier, DEFAULT_SNAP_PX)),
        }
    except Exception:  # noqa: BLE001 — picking still works with the mid-range budget
        return dict(FALLBACK_CFG)


def pick_budget(tier: Optional[str] = None, cfg: Optional[dict] = None) -> int:
    """How many points the pick index may keep on this computer."""
    if cfg and cfg.get("pick_points"):
        return int(cfg["pick_points"])
    if tier and tier in DEFAULT_PICK:
        return DEFAULT_PICK[tier]
    return int(pick_settings(tier=tier)["pick_points"])


def snap_px(cfg: Optional[dict] = None) -> float:
    if cfg and cfg.get("pick_snap_px"):
        return float(cfg["pick_snap_px"])
    return float(pick_settings()["pick_snap_px"])


@dataclass
class PickHit:
    xyz: np.ndarray                 # snapped position, model units
    index: int                      # point in the index
    distance: float                 # how far the raw hit was from the snapped point
    spread: float                   # local RMS plane residual, model units
    spacing: float                  # local neighbour spacing
    source: str                     # dense | splat | sparse
    snapped: bool

    def uncertainty(self) -> float:
        """One-sigma pick error: local roughness plus a share of the snap move."""
        return float(np.sqrt(self.spread ** 2 + (0.5 * self.spacing) ** 2 + (0.25 * self.distance) ** 2))


class PickIndex:
    """Thinned points + optional normals, with a KD-tree built once."""

    def __init__(self, points: np.ndarray, normals: Optional[np.ndarray] = None,
                 weights: Optional[np.ndarray] = None, source: str = "dense",
                 budget: int = 80_000):
        P = np.asarray(points, np.float64).reshape(-1, 3)
        if len(P) == 0:
            raise ValueError("Nothing to pick on: the cloud is empty.")
        n0 = len(P)
        finite = np.isfinite(P).all(1)
        P = P[finite]
        N = None if normals is None else np.asarray(normals, np.float64).reshape(-1, 3)
        if N is not None:
            N = N[finite] if len(N) == n0 else None
        W = None if weights is None else np.asarray(weights, np.float64).reshape(-1)
        if W is not None:
            W = W[finite] if len(W) == n0 else None
        if budget and len(P) > budget:
            keep = even_indices(P, int(budget))
            P = P[keep]
            if N is not None:
                N = N[keep]
            if W is not None:
                W = W[keep]
        self.points = P
        self.normals = None
        if N is not None and len(N) == len(P):
            nlen = np.linalg.norm(N, axis=1, keepdims=True)
            self.normals = N / np.maximum(nlen, 1e-12)
        self.weights = W if W is not None and len(W) == len(P) else np.ones(len(P))
        self.source = source
        self.tree = cKDTree(self.points)
        self.spacing = _median_spacing(self.tree, self.points)
        self.budget = int(budget or len(P))

    def __len__(self) -> int:
        return len(self.points)

    def local_spread(self, xyz: np.ndarray, k: int = 12) -> Tuple[float, float]:
        """RMS distance of neighbours to their best-fit plane, and median spacing."""
        k = int(min(max(4, k), len(self.points)))
        d, idx = self.tree.query(np.asarray(xyz, np.float64), k=k)
        idx = np.atleast_1d(idx)
        Q = self.points[idx]
        if len(Q) < 3:
            return float(self.spacing), float(self.spacing)
        C = Q - Q.mean(0)
        _, _, vt = np.linalg.svd(C, full_matrices=False)
        n = vt[-1]
        rms = float(np.sqrt(np.mean((C @ n) ** 2)))
        spacing = float(np.median(np.atleast_1d(d)[1:])) if np.size(d) > 1 else float(self.spacing)
        return rms, spacing

    def snap_point(self, xyz: np.ndarray, radius: Optional[float] = None) -> Optional[PickHit]:
        """Nearest indexed point, optionally rejected when it is farther than `radius`."""
        xyz = np.asarray(xyz, np.float64).reshape(3)
        dist, i = self.tree.query(xyz, k=1)
        dist, i = float(dist), int(i)
        rad = float(radius) if radius is not None else max(3.0 * self.spacing, 1e-9)
        if dist > rad:
            return None
        return self._hit(i, xyz, dist)

    def snap_ray(self, origin: np.ndarray, direction: np.ndarray, *,
                 snap_px: float = DEFAULT_SNAP_PX, focal: float = 800.0,
                 snap_world: Optional[float] = None) -> Optional[PickHit]:
        """Front-most surface point near the ray, then snap onto its tangent plane."""
        o = np.asarray(origin, np.float64).reshape(3)
        d = np.asarray(direction, np.float64).reshape(3)
        nrm = float(np.linalg.norm(d))
        if nrm < 1e-12:
            return None
        d = d / nrm
        V = self.points - o
        t = V @ d
        front = t > 1e-6
        if not np.any(front):
            return None
        closest = o + t[:, None] * d
        perp = np.linalg.norm(self.points - closest, axis=1)
        radius = np.maximum(2.5 * self.spacing, snap_px * np.maximum(t, 0) / max(focal, 1.0))
        if snap_world:
            radius = np.maximum(radius, float(snap_world))
        cand = np.flatnonzero(front & (perp <= radius))
        if not len(cand):
            # nothing inside the snap cone: take the nearest point to the ray in front
            score = np.where(front, perp + 0.02 * t, np.inf)
            i = int(np.argmin(score))
            if not np.isfinite(score[i]) or perp[i] > 12 * self.spacing:
                return None
            cand = np.array([i])
        # front-most, then closest to the ray, then heavier (opacity / support)
        order = np.lexsort((-self.weights[cand], perp[cand], t[cand]))
        i = int(cand[order[0]])
        hit = closest[i]
        snapped = self.points[i]
        if self.normals is not None:
            n = self.normals[i]
            denom = float(n @ d)
            if abs(denom) > 0.12:
                tp = float(n @ (self.points[i] - o) / denom)
                if tp > 1e-6:
                    plane = o + tp * d
                    if float(np.linalg.norm(plane - self.points[i])) <= float(radius[i]) * 1.5:
                        snapped = plane
                        hit = plane
        dist = float(np.linalg.norm(snapped - hit))
        return self._hit(i, snapped, dist)

    def _hit(self, i: int, xyz: np.ndarray, distance: float) -> PickHit:
        spread, spacing = self.local_spread(xyz)
        return PickHit(xyz=np.asarray(xyz, np.float64).reshape(3), index=int(i),
                       distance=float(distance), spread=spread, spacing=spacing,
                       source=self.source, snapped=True)

    def pack(self) -> dict:
        """Compact arrays for the browser viewer (float32 xyz + optional normals)."""
        out = {"n": int(len(self.points)), "source": self.source, "spacing": float(self.spacing),
               "xyz": self.points.astype(np.float32).tobytes()}
        if self.normals is not None:
            out["normals"] = self.normals.astype(np.float32).tobytes()
        return out


def _median_spacing(tree: cKDTree, points: np.ndarray) -> float:
    n = len(points)
    sample = points[:: max(1, n // 4000)]
    if len(sample) < 2:
        return 1e-3
    d, _ = tree.query(sample, k=2)
    med = float(np.median(d[:, 1]))
    return med if med > 0 else 1e-3


def cache_key(points: np.ndarray, budget: int, source: str) -> tuple:
    P = np.asarray(points)
    n = len(P)
    head = tuple(np.round(P[0], 5)) if n else ()
    tail = tuple(np.round(P[-1], 5)) if n else ()
    mid = tuple(np.round(P[n // 2], 5)) if n else ()
    return (source, int(budget), n, head, mid, tail)


def build_index(points: np.ndarray, normals: Optional[np.ndarray] = None,
                weights: Optional[np.ndarray] = None, *, source: str = "dense",
                budget: int = 80_000, cache: bool = True) -> PickIndex:
    """Build or reuse a pick index. Cache key is the cloud identity + budget."""
    key = cache_key(points, budget, source)
    if cache and key in _CACHE:
        return _CACHE[key]
    idx = PickIndex(points, normals, weights, source=source, budget=budget)
    if cache:
        if len(_CACHE) > 8:
            _CACHE.clear()
        _CACHE[key] = idx
    return idx


def clear_cache() -> None:
    _CACHE.clear()


def index_from_dense(cloud, budget: int = 80_000) -> PickIndex:
    normals = getattr(cloud, "normals", None)
    weights = getattr(cloud, "support", None)
    return build_index(cloud.points, normals, weights, source="dense", budget=budget)


def index_from_splats(xyz: np.ndarray, opacity: Optional[np.ndarray] = None,
                      normals: Optional[np.ndarray] = None, budget: int = 80_000) -> PickIndex:
    """Opacity-weighted splat centres: used only when no dense cloud exists."""
    w = None
    if opacity is not None:
        a = np.asarray(opacity, np.float64)
        if a.min() < 0 or a.max() > 1.5:          # stored as a logit
            a = 1.0 / (1.0 + np.exp(-a))
        w = a
    return build_index(xyz, normals, w, source="splat", budget=budget)
