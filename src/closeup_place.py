"""
Put close-ups onto the object, for sharp detail when zoomed in (CPU, no AI).

A close-up of a number plate, a badge or a headlight sees far more detail than
the full shots, but it is usually shot from somewhere else, at another
distance, often in other light. The person marks which full shot shows that
part and draws a box round it there. Alignner then

1. matches the close-up against that part of the full shot (SIFT on both, with
   contrast evened out, RANSAC homography). Only a match that holds (enough
   agreeing features, a sensible shape) is used; otherwise, if asked, the box
   itself is used and only the parts that agree in colour are kept;
2. evens the close-up's colour out to the full shot (it was lit differently);
3. sends every close-up pixel through the full shot's camera onto the object's
   surface and makes small splats there from the close-up, replacing the
   coarse splats it covers.

Spec (closeups.json in the export folder):
  [{"file": "closeups/plate.png", "on": "<image name in the export>",
    "box": [x0, y0, x1, y1]}]   # the box on that full shot, in its pixels
A close-up PNG with transparency keeps only what is not transparent (the
person's lasso).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .splat_make import SH_C0, Scene, _quat_from_basis


@dataclass
class CloseupResult:
    file: str
    on: str
    placed: str = ""            # "matched" | "box" | "" (not used)
    features: int = 0
    splats: int = 0
    replaced: int = 0
    note: str = ""


def box_H(box, w, h) -> np.ndarray:
    x0, y0, x1, y1 = box
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    return cv2.getPerspectiveTransform(src, dst).astype(np.float64)      # close-up px → full-shot px


def _sane(H, H0, w, h) -> bool:
    c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    a = cv2.perspectiveTransform(c, H0).reshape(4, 2); b = cv2.perspectiveTransform(c, H).reshape(4, 2)
    if not cv2.isContourConvex(b.astype(np.float32)):
        return False
    area = cv2.contourArea(b) / max(cv2.contourArea(a), 1e-6)
    if not 0.15 < area < 4.0:
        return False
    ca, cb = a.mean(0), b.mean(0)
    return float(np.linalg.norm(ca - cb)) < 0.75 * float(np.ptp(a, 0).max())


def match(close: np.ndarray, full: np.ndarray, full_mask: Optional[np.ndarray], box,
          min_features: int = 25) -> Tuple[Optional[np.ndarray], int]:
    """Homography close-up px → full-shot px from features, searched round the box; (None, n) if it doesn't hold."""
    h, w = close.shape[:2]
    x0, y0, x1, y1 = box; mx, my = (x1 - x0) * .5, (y1 - y0) * .5
    Hw = box_H((x0 - mx, y0 - my, x1 + mx, y1 + my), w * 2, h * 2)    # search window (2× close-up px) → full px
    fw = cv2.warpPerspective(full, Hw, (w * 2, h * 2), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
    mw = None
    if full_mask is not None:
        mw = cv2.warpPerspective(full_mask.astype(np.uint8) * 255, Hw, (w * 2, h * 2),
                                 flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    cl = cv2.createCLAHE(3.0, (8, 8))
    a = cl.apply(cv2.cvtColor(close, cv2.COLOR_BGR2GRAY)); b = cl.apply(cv2.cvtColor(fw, cv2.COLOR_BGR2GRAY))
    sift = cv2.SIFT_create(4000)
    ka, da = sift.detectAndCompute(a, None); kb, db = sift.detectAndCompute(b, mw)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return None, 0
    good = [m for m, n in (p for p in cv2.BFMatcher().knnMatch(da, db, k=2) if len(p) == 2)
            if m.distance < 0.8 * n.distance]
    if len(good) < 8:
        return None, 0
    A = np.float32([ka[m.queryIdx].pt for m in good]); B = np.float32([kb[m.trainIdx].pt for m in good])
    Hm, inl = cv2.findHomography(A, B, cv2.RANSAC, 6.0)
    n = int(inl.sum()) if inl is not None else 0
    if Hm is None or n < min_features:
        return None, n
    H = Hw @ Hm
    return (H, n) if _sane(H, box_H(box, w, h), w, h) else (None, n)


def even_colour(src: np.ndarray, ref: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Close-up → the full shot's colour (Lab mean, and the lightness spread within limits)."""
    if mask.sum() < 50:
        return src
    a = cv2.cvtColor(src, cv2.COLOR_BGR2LAB).astype(np.float32)
    b = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB).astype(np.float32)
    for ch in range(3):
        ma, sa = a[..., ch][mask].mean(), a[..., ch][mask].std() + 1e-3
        mb, sb = b[..., ch][mask].mean(), b[..., ch][mask].std() + 1e-3
        k = float(np.clip(sb / sa, 0.6, 1.6)) if ch == 0 else 1.0
        a[..., ch] = (a[..., ch] - ma) * k + mb
    return cv2.cvtColor(np.clip(a, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def _depth(P, K, R, t, w, h, up=2):
    Xc = P @ R.T + t; z = Xc[:, 2]
    u = K[0, 0] * Xc[:, 0] / np.maximum(z, 1e-9) + K[0, 2]; v = K[1, 1] * Xc[:, 1] / np.maximum(z, 1e-9) + K[1, 2]
    W, Hh = w * up, h * up
    ui, vi = np.round(u * up).astype(int), np.round(v * up).astype(int)
    ok = (z > 0) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < Hh)
    d = np.full(W * Hh, np.inf); np.minimum.at(d, vi[ok] * W + ui[ok], z[ok]); d = d.reshape(Hh, W)
    d = cv2.erode(np.where(np.isinf(d), 1e9, d).astype(np.float32), np.ones((5, 5), np.uint8))   # fill pinholes
    d = cv2.erode(cv2.dilate(d, np.ones((3, 3), np.uint8)), np.ones((3, 3), np.uint8))
    d[d > 1e8] = np.inf
    return d, up


def closeup_splats(close_rgba: np.ndarray, full_rgba: np.ndarray, K, R, t, P: np.ndarray, N: np.ndarray, box, *,
                   use_box: bool = False, step: int = 2) -> Tuple[Optional[Dict[str, np.ndarray]], dict]:
    close = close_rgba[..., :3]; h, w = close.shape[:2]
    keep_c = close_rgba[..., 3] > 127 if close_rgba.shape[2] == 4 else np.ones((h, w), bool)
    full = full_rgba[..., :3]; fh, fw_ = full.shape[:2]
    full_m = full_rgba[..., 3] > 127 if full_rgba.shape[2] == 4 else None
    H, n = match(close, full, full_m, box)
    how = "matched"
    if H is None:
        if not use_box:
            return None, {"placed": "", "features": n}
        H, how = box_H(box, w, h), "box"
    fm = full_m if full_m is not None else np.ones((fh, fw_), bool)
    on = cv2.warpPerspective(fm.astype(np.uint8), H, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
    on = cv2.erode(on.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    keep = on & keep_c
    ref = cv2.warpPerspective(full, H, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    col_img = even_colour(close, ref, keep)
    if how == "box":       # a box is only roughly right: keep what agrees with the full shot
        span = np.ptp(cv2.perspectiveTransform(np.float32([[[0, 0]], [[w, 0]]]), H)[:, 0, 0])
        sg = 0.5 * w / max(1.0, float(span))
        la = cv2.cvtColor(cv2.GaussianBlur(col_img, (0, 0), 2 * sg), cv2.COLOR_BGR2LAB).astype(np.float32)
        lb = cv2.cvtColor(cv2.GaussianBlur(ref, (0, 0), sg), cv2.COLOR_BGR2LAB).astype(np.float32)
        agree = np.linalg.norm(la - lb, axis=2) < 30
        keep &= cv2.morphologyEx(agree.astype(np.uint8), cv2.MORPH_OPEN, np.ones((15, 15), np.uint8)) > 0
    d, up = _depth(P, K, R, t, fw_, fh)
    ys, xs = np.mgrid[0:h:step, 0:w:step]
    sel = keep[ys.ravel(), xs.ravel()]
    q = np.stack([xs.ravel(), ys.ravel()], 1)[sel].astype(np.float32) + 0.5 * step
    if len(q) < 50:
        return None, {"placed": "", "features": n}
    p = cv2.perspectiveTransform(q.reshape(-1, 1, 2), H).reshape(-1, 2)
    pu = np.round(p * up).astype(int)
    inside = (pu[:, 0] >= 0) & (pu[:, 0] < d.shape[1]) & (pu[:, 1] >= 0) & (pu[:, 1] < d.shape[0])
    q, p, pu = q[inside], p[inside], pu[inside]
    z = d[pu[:, 1], pu[:, 0]]
    ok = np.isfinite(z); q, p, z = q[ok], p[ok], z[ok]
    if len(q) < 50:
        return None, {"placed": "", "features": n}
    rays = np.c_[(p[:, 0] - K[0, 2]) / K[0, 0], (p[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(p))]
    C = -R.T @ t
    X = (rays * z[:, None]) @ R + C
    col = col_img[np.round(q[:, 1]).astype(int).clip(0, h - 1), np.round(q[:, 0]).astype(int).clip(0, w - 1)][:, ::-1]
    c0 = cv2.perspectiveTransform(np.float32([[[w / 2, h / 2]], [[w / 2 + step, h / 2]]]), H)
    J = float(np.linalg.norm(c0[1, 0] - c0[0, 0]))
    sig = 0.8 * J * z / K[0, 0]
    from scipy.spatial import cKDTree
    nn = cKDTree(P).query(X)[1]; nrm = N[nn].copy()
    nrm[np.einsum("ni,ni->n", nrm, C - X) < 0] *= -1
    X = X + nrm * (0.3 * sig[:, None])                 # just on top of the coarse splats
    a = np.where(np.abs(nrm[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    T1 = np.cross(nrm, a); T1 /= np.linalg.norm(T1, axis=1, keepdims=True); T2 = np.cross(nrm, T1)
    sp = {"xyz": X.astype(np.float32), "normal": nrm.astype(np.float32),
          "f_dc": ((col / 255.0 - 0.5) / SH_C0).astype(np.float32),
          "opacity": np.full(len(X), np.log(0.97 / 0.03), np.float32),
          "scale": np.log(np.stack([sig, sig, 0.2 * sig], 1)).astype(np.float32),
          "rot": _quat_from_basis(T1, T2, nrm).astype(np.float32)}
    return sp, {"placed": how, "features": n, "H": H, "keep": keep, "depth": (d, up)}


def _covered(sp, K, R, t, H, keep, depth, tol) -> np.ndarray:
    """Coarse splats that the close-up now shows (seen from the full shot, inside the kept part, on the front)."""
    Xc = sp["xyz"].astype(np.float64) @ R.T + t; z = Xc[:, 2]
    p = np.c_[K[0, 0] * Xc[:, 0] / np.maximum(z, 1e-9) + K[0, 2], K[1, 1] * Xc[:, 1] / np.maximum(z, 1e-9) + K[1, 2]]
    q = cv2.perspectiveTransform(p.reshape(-1, 1, 2).astype(np.float32), np.linalg.inv(H)).reshape(-1, 2)
    hh, ww = keep.shape
    idx = np.nonzero((z > 0) & (q[:, 0] >= 0) & (q[:, 0] < ww) & (q[:, 1] >= 0) & (q[:, 1] < hh))[0]
    idx = idx[keep[q[idx, 1].astype(int), q[idx, 0].astype(int)]]
    d, up = depth
    pu = np.round(p[idx] * up).astype(int)
    pu[:, 0] = pu[:, 0].clip(0, d.shape[1] - 1); pu[:, 1] = pu[:, 1].clip(0, d.shape[0] - 1)
    out = np.zeros(len(z), bool); out[idx[z[idx] < d[pu[:, 1], pu[:, 0]] + tol]] = True
    return out


def add_closeups(folder: str, scene: Scene, sp: Dict[str, np.ndarray], *, use_box: bool = False,
                 progress: Optional[Callable[[float, str], None]] = None
                 ) -> Tuple[Dict[str, np.ndarray], List[CloseupResult]]:
    """Read closeups.json in an export folder and add each close-up's splats to sp."""
    pr = progress or (lambda f, m: None)
    spec_p = Path(folder) / "closeups.json"
    if not spec_p.exists():
        return sp, []
    spec = json.loads(spec_p.read_text())
    P = scene.xyz.astype(np.float64)
    from .dense import estimate_normals
    N = estimate_normals(P.astype(np.float32), k=16).astype(np.float64)
    tol = 0.03 * float(np.ptp(P, 0).max())
    out, parts = dict(sp), []
    drop = np.zeros(len(sp["xyz"]), bool)
    for k, c in enumerate(spec):
        r = CloseupResult(c["file"], c["on"])
        pr(k / max(1, len(spec)), f"Close-up {k + 1}/{len(spec)}")
        if c["on"] not in scene.names:
            r.note = "the full shot it's on isn't in this export"; parts.append(r); continue
        i = scene.names.index(c["on"])
        cl = cv2.imread(str(Path(folder) / c["file"]), cv2.IMREAD_UNCHANGED)
        fu = cv2.imread(scene.paths[i], cv2.IMREAD_UNCHANGED)
        if cl is None or fu is None:
            r.note = "couldn't open the photo"; parts.append(r); continue
        if cl.ndim == 2:
            cl = cv2.cvtColor(cl, cv2.COLOR_GRAY2BGR)
        if fu.ndim == 2:
            fu = cv2.cvtColor(fu, cv2.COLOR_GRAY2BGR)
        cs, info = closeup_splats(cl, fu, scene.K[i], scene.R[i], scene.t[i], P, N, c["box"], use_box=use_box)
        r.features = int(info.get("features", 0))
        if cs is None:
            r.note = ("not enough of it matches that full shot (shot from another angle or light); "
                      "draw the box tighter, or pick another full shot")
            parts.append(r); continue
        cov = _covered(sp, scene.K[i], scene.R[i], scene.t[i], info["H"], info["keep"], info["depth"], tol)
        drop |= cov
        r.placed, r.splats, r.replaced = info["placed"], len(cs["xyz"]), int(cov.sum())
        parts.append(r)
        if "f_rest" in out:
            cs["f_rest"] = np.zeros((len(cs["xyz"]), out["f_rest"].shape[1]), np.float32)
        out = {key: np.concatenate([out[key], cs[key]]) if key in cs else out[key] for key in out}
    if drop.any():
        keep = np.r_[~drop, np.ones(len(out["xyz"]) - len(drop), bool)]
        out = {key: v[keep] for key, v in out.items()}
    pr(1.0, "Close-ups placed")
    return out, parts
