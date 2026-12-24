"""
Even out exposure and white balance between photos (CPU, no AI).

Phones change exposure and white balance from shot to shot (and constantly
in video). A splat trainer then sees the same surface in different colours
and "explains" it with view-dependent colour, haze and floaters.

Every sparse 3D point is a colour sample seen in several photos. Each photo
gets a per-channel gain and offset (out = gain · in + offset) so that the
same point has the same colour in every photo, solved robustly by
alternating least squares with Huber weights. The gauge is fixed so the
median photo is unchanged — only the odd ones out move.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from .sfm import Reconstruction


MAX_OFFSET = 15.0       # exposure and white balance scale light, so black stays (nearly) black


def estimate_color_correction(rec: Reconstruction, *, iters: int = 12, min_obs: int = 3,
                              max_samples: int = 200_000) -> Tuple[Dict[int, np.ndarray], dict]:
    """Returns ({view id: (2,3) [gain; offset] for RGB in 0–255}, info)."""
    reg = {v.id for v in rec.registered_views}
    obs_v, obs_t, obs_c = [], [], []
    tid = 0
    for t in rec.points:
        o = [(v, k) for v, k in t.obs.items() if v in reg]
        if len(o) < min_obs:
            continue
        for v, k in o:
            obs_v.append(v); obs_t.append(tid); obs_c.append(rec.views[v].colors[k])
        tid += 1
        if len(obs_v) > max_samples:
            break
    if tid < 50:
        return {}, {"applied": False, "reason": "too few shared points"}
    V = np.array(obs_v); T = np.array(obs_t); C = np.array(obs_c, np.float64)          # (m,3) RGB
    vids = np.unique(V); vi = np.searchsorted(vids, V)
    nv = len(vids)
    gain = np.ones((nv, 3)); off = np.zeros((nv, 3))
    # ignore clipped samples (blown highlights / crushed shadows carry no exposure info)
    valid = np.all((C > 4) & (C < 251), axis=1)
    w = valid.astype(np.float64)
    for _ in range(iters):
        Y = C * gain[vi] + off[vi]
        # track colour: weighted mean of corrected observations
        sw = np.bincount(T, weights=w, minlength=tid) + 1e-9
        X = np.stack([np.bincount(T, weights=w * Y[:, c], minlength=tid) for c in range(3)], 1) / sw[:, None]
        r = np.abs(Y - X[T]).sum(1)
        delta = 12.0
        w = valid * np.where(r <= delta, 1.0, delta / np.maximum(r, 1e-9))
        # per photo, per channel: weighted fit X ≈ g·C + b
        for c in range(3):
            sw_v = np.bincount(vi, weights=w, minlength=nv) + 1e-9
            mx = np.bincount(vi, weights=w * C[:, c], minlength=nv) / sw_v
            my = np.bincount(vi, weights=w * X[T, c], minlength=nv) / sw_v
            sxx = np.bincount(vi, weights=w * (C[:, c] - mx[vi]) ** 2, minlength=nv)
            syy = np.bincount(vi, weights=w * (X[T, c] - my[vi]) ** 2, minlength=nv)
            sxy = np.bincount(vi, weights=w * (C[:, c] - mx[vi]) * (X[T, c] - my[vi]), minlength=nv)
            # Contrast against contrast, not a plain line fit: the colours read off a photo are noisy,
            # and a plain fit answers noise with a gain that is too small and an offset that is too big.
            # That turned the blacks of dark photos grey (a fog Brush then learns as haze).
            g = np.sqrt(syy / np.maximum(sxx, 1e-6))
            # How far the photo's colours really follow the points' colours; where they barely do (one
            # plain colour), the offset can't be known and the photo only gets brighter or darker.
            follow = np.clip(sxy, 0, None) ** 2 / np.maximum(sxx * syy, 1e-6)
            b = np.clip(follow * (my - g * mx), -MAX_OFFSET, MAX_OFFSET)
            gain[:, c] = np.clip((my - b) / np.maximum(mx, 1.0), 0.4, 2.5)      # the average colour still matches
            off[:, c] = b
        # gauge: the median photo stays as it is
        gm, om = np.median(gain, 0), np.median(off, 0)
        off = (off - om) / gm
        gain = gain / gm
        off = np.clip(off, -MAX_OFFSET, MAX_OFFSET)
    spread = float(np.percentile(np.abs(gain - 1).max(1), 90))
    res = np.abs(C * gain[vi] + off[vi] - X[T]).mean(1)
    before = np.abs(C - np.stack([np.bincount(T, weights=C[:, c], minlength=tid) /
                                  np.bincount(T, minlength=tid) for c in range(3)], 1)[T]).mean(1)
    corr = {int(v): np.stack([gain[k], off[k]]) for k, v in enumerate(vids)}
    info = {"applied": True, "photos": nv, "points": tid, "gain_spread_p90": spread,
            "colour_error_before": float(np.median(before)), "colour_error_after": float(np.median(res))}
    return corr, info


def apply_correction(img_bgr: np.ndarray, gb: np.ndarray) -> np.ndarray:
    """Apply an RGB (2,3) [gain; offset] to a BGR or BGRA uint8 image."""
    out = img_bgr.copy()
    for c_rgb, c_bgr in ((0, 2), (1, 1), (2, 0)):
        ch = img_bgr[:, :, c_bgr].astype(np.float32) * gb[0, c_rgb] + gb[1, c_rgb]
        out[:, :, c_bgr] = np.clip(np.round(ch), 0, 255).astype(np.uint8)
    return out


def recolor_points(rec: Reconstruction, corr: Dict[int, np.ndarray]) -> None:
    """Point colours from the corrected photos (median over the views)."""
    for t in rec.points:
        cols = []
        for v, k in t.obs.items():
            gb = corr.get(v)
            if gb is not None and rec.views[v].registered:
                cols.append(rec.views[v].colors[k] * gb[0] + gb[1])
        if cols:
            t.color = np.clip(np.median(np.array(cols), 0), 0, 255).astype(np.uint8)
