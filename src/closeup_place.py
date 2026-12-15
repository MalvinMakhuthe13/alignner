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
        r = CloseupResult(c["file"], c.get("on") or "")
        pr(k / max(1, len(spec)), f"Close-up {k + 1}/{len(spec)}")
        if not c.get("on") or not c.get("box"):
            r.note = "it didn't match any full shot well enough to place it"; parts.append(r); continue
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
        cam = c.get("camera") or {}
        j = scene.names.index(cam["name"]) if cam.get("name") in scene.names else None
        if j is not None:                       # a camera of its own: down its own rays onto the surface
            if cl.shape[2] == 3:
                own = cv2.imread(scene.paths[j], cv2.IMREAD_UNCHANGED)
                if own is not None and own.shape[2] == 4 and own.shape[:2] == cl.shape[:2]:
                    cl = np.dstack([cl, own[..., 3]])
            cs, info = closeup_splats_posed(cl, fu, scene.K[j], scene.R[j], scene.t[j], scene.K[i], scene.R[i],
                                            scene.t[i], P, N)
            r.features = int(cam.get("features", 0))
            if cs is not None:
                cov = _covered_posed(sp, scene.K[j], scene.R[j], scene.t[j], info["keep"], info["depth"], tol)
                drop |= cov
                r.placed, r.splats, r.replaced = "camera", len(cs["xyz"]), int(cov.sum())
                parts.append(r)
                if "f_rest" in out:
                    cs["f_rest"] = np.zeros((len(cs["xyz"]), out["f_rest"].shape[1]), np.float32)
                out = {key: np.concatenate([out[key], cs[key]]) if key in cs else out[key] for key in out}
                continue
        cs, info = closeup_splats(cl, fu, scene.K[i], scene.R[i], scene.t[i], P, N, c["box"], use_box=use_box)
        r.features = max(r.features, int(info.get("features", 0)))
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


# ---------------------------------------------------------------------------
# Close-ups with a camera of their own (no box needed)
#
# A close-up shot from an angle rarely lines up with the full shot as a flat picture, so instead of
# throwing it away Alignner finds where it sits on the object itself: features in the close-up are
# matched (with affine-tilt search, for shots at a slant) against every full shot, the matched
# full-shot points are lifted onto the object's surface, and the close-up's camera is solved from
# those 3D points (with the set's lens). A close-up with a camera then
#   * goes into the export as a view of its own, masked to the object, so Brush trains on it, and
#   * gets its full shot and box filled in, so its detail lands on the part it shows in the splats.
# Only a camera that many features agree on, mostly from one side of the object, is kept; anything
# weaker is left out rather than smearing the scene.

CLOSEUP_PREFIX = "closeup_"


def _clahe_gray(im: np.ndarray) -> np.ndarray:
    return cv2.createCLAHE(3.0, (8, 8)).apply(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))


def surface_features(scene: Scene, P: np.ndarray, views: List[int]) -> List[tuple]:
    """Per full shot: SIFT descriptors on the object and the 3D surface point under each feature."""
    sift = cv2.SIFT_create(8000)
    out = []
    for i in views:
        im = cv2.imread(scene.paths[i], cv2.IMREAD_UNCHANGED)
        if im is None:
            out.append((None, None, None)); continue
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        a = im[..., 3] > 127 if im.shape[2] == 4 else np.ones(im.shape[:2], bool)
        up = cv2.resize(im[..., :3], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        m = cv2.resize(cv2.erode(a.astype(np.uint8), np.ones((5, 5), np.uint8)) * 255, (up.shape[1], up.shape[0]),
                       interpolation=cv2.INTER_NEAREST)
        k, d = sift.detectAndCompute(_clahe_gray(up), m)
        if d is None:
            out.append((None, None, None)); continue
        pts = np.float64([q.pt for q in k]) / 2
        w, h = scene.size[i]
        D, u = _depth(P, scene.K[i], scene.R[i], scene.t[i], w, h)
        z = D[np.clip((pts[:, 1] * u).astype(int), 0, D.shape[0] - 1), np.clip((pts[:, 0] * u).astype(int), 0, D.shape[1] - 1)]
        ok = np.isfinite(z)
        K = scene.K[i]
        rays = np.c_[(pts[:, 0] - K[0, 2]) / K[0, 0], (pts[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(pts))]
        X = (rays[ok] * z[ok, None] - scene.t[i]) @ scene.R[i]
        out.append((d[ok], X, pts[ok]))
    return out


def _project(K, R, t, X):
    Xc = X @ R.T + t
    return np.c_[K[0, 0] * Xc[:, 0] / Xc[:, 2] + K[0, 2], K[1, 1] * Xc[:, 1] / Xc[:, 2] + K[1, 2]]


def find_camera(close: np.ndarray, feats: List[tuple], scene: Scene, views: List[int], P: np.ndarray,
                lens: float, *, min_features: int = 40, one_side: float = 0.6) -> Optional[dict]:
    """Solve the close-up's camera from what it shares with the full shots; None if it doesn't hold."""
    h, w = close.shape[:2]
    asift = cv2.AffineFeature_create(cv2.SIFT_create(1500), maxTilt=4, minTilt=0, tiltStep=1.4142, rotateStepBase=72)
    bf = cv2.BFMatcher()
    X3, x2, src = [], [], []
    for s in (0.15, 0.25, 0.4):
        cs = cv2.resize(close, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        kc, dc = asift.detectAndCompute(_clahe_gray(cs), None)
        if dc is None:
            continue
        pc = np.float64([q.pt for q in kc]) / s
        for v, (df, Xf, _) in enumerate(feats):
            if df is None or len(df) < 2:
                continue
            for m, n in (p for p in bf.knnMatch(dc, df, k=2) if len(p) == 2):
                if m.distance < 0.8 * n.distance:
                    X3.append(Xf[m.trainIdx]); x2.append(pc[m.queryIdx]); src.append(v)
    if len(X3) < min_features:
        return None
    X3, x2, src = np.array(X3), np.array(x2), np.array(src)
    keep = np.zeros(len(X3), bool)          # per full shot: the biggest group that agrees locally
    for v in range(len(feats)):
        idx = np.nonzero(src == v)[0]
        if len(idx) < 8:
            continue
        i = views[v]
        Hh, inl = cv2.findHomography(x2[idx], _project(scene.K[i], scene.R[i], scene.t[i], X3[idx]), cv2.RANSAC,
                                     0.03 * scene.size[i][0])
        if Hh is not None and inl is not None:
            keep[idx[inl.ravel() > 0]] = True
    X3, x2, src = X3[keep], x2[keep], src[keep]
    if len(X3) < min_features:
        return None
    ctr, ext = P.mean(0), float(np.ptp(P, 0).max())
    best = None
    for fk in [lens] + [lens * k for k in (0.5, 0.7, 1.4, 2.0)]:
        K = np.array([[fk * w, 0, w / 2], [0, fk * w, h / 2], [0, 0, 1.0]])
        try:
            ok, rv, tv, inl = cv2.solvePnPRansac(X3, x2, K, None, reprojectionError=0.015 * w, iterationsCount=4000,
                                                 confidence=0.999, flags=cv2.SOLVEPNP_SQPNP)
        except cv2.error:
            continue
        if not ok or inl is None or len(inl) < min_features:
            continue
        inl = inl.ravel()
        rv, tv = cv2.solvePnPRefineLM(X3[inl], x2[inl], K, None, rv, tv)
        R = cv2.Rodrigues(rv)[0]; t = tv.ravel(); C = -R.T @ t
        if not 0.2 < np.linalg.norm(C - ctr) / ext < 3.0 or ((X3[inl] @ R.T + t)[:, 2] <= 0).any():
            continue
        n = len(inl) if fk == lens else int(len(inl) / 1.25)     # the set's lens unless another is clearly better
        if best is None or n > best[0]:
            best = (n, K, R, t, inl)
    if best is None:
        return None
    _, K, R, t, inl = best
    per = np.bincount(src[inl], minlength=len(feats))
    # support from shots on opposite sides of the object means a look-alike part (front and back plates)
    sides = [scene.R[views[v]][2] for v in range(len(feats)) if per[v] >= (1 - one_side) * len(inl)]
    if any(float(a @ b) < np.cos(np.radians(100)) for a in sides for b in sides):
        return None
    v = int(per.argmax()); i = views[v]
    p = _project(scene.K[i], scene.R[i], scene.t[i], X3[inl][src[inl] == v])
    lo, hi = p.min(0), p.max(0); pad = 0.15 * (hi - lo) + 4
    fw, fh = scene.size[i]
    box = [float(max(0, lo[0] - pad[0])), float(max(0, lo[1] - pad[1])), float(min(fw, hi[0] + pad[0])),
           float(min(fh, hi[1] + pad[1]))]
    err = np.linalg.norm(cv2.projectPoints(X3[inl], cv2.Rodrigues(R)[0], t, K, None)[0].reshape(-1, 2) - x2[inl], axis=1)
    return {"K": K, "R": R, "t": t, "features": int(len(inl)), "on": scene.names[i], "box": box,
            "error_px": float(np.median(err))}


def on_object(K, R, t, w, h, P: np.ndarray) -> np.ndarray:
    """Pixels of a view whose ray meets the object's surface (the points, closed up at their spacing)."""
    Xc = P @ R.T + t; z = Xc[:, 2]
    zm = float(np.median(z[z > 0])) if (z > 0).any() else 1.0
    gap = float(np.ptp(P, 0).max()) / np.sqrt(max(len(P), 1) / 6.0) * 2.0      # rough point spacing
    ds = int(np.clip(gap * K[0, 0] / zm, 1, 24))
    W, H = max(1, w // ds), max(1, h // ds)
    u = ((K[0, 0] * Xc[:, 0] / np.maximum(z, 1e-9) + K[0, 2]) / ds).astype(int)
    v = ((K[1, 1] * Xc[:, 1] / np.maximum(z, 1e-9) + K[1, 2]) / ds).astype(int)
    ok = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    m = np.zeros((H, W), np.uint8); m[v[ok], u[ok]] = 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR) > 127
    return cv2.erode(m.astype(np.uint8), np.ones((int(max(3, 1.5 * ds)) | 1,) * 2, np.uint8)) > 0


def _agreement(close, full, Kc, Rc, tc, Kf, Rf, tf, P, with_map: bool = False):
    """How well the full shot, seen from the close-up's camera over the object's surface, matches the
    close-up (correlation of the blurred pictures, -1..1)."""
    h, w = close.shape[:2]
    z = _depth_dense(P, Kc, Rc, tc, w, h); ok = np.isfinite(z)
    if ok.mean() < 0.05:
        return (-1.0, None) if with_map else -1.0
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    rays = np.dstack([(xs - Kc[0, 2]) / Kc[0, 0], (ys - Kc[1, 2]) / Kc[1, 1], np.ones_like(xs)])
    X = ((rays * np.where(ok, z, 0)[..., None]) - tc) @ Rc
    Xf = X.reshape(-1, 3) @ Rf.T + tf
    uf = (Kf[0, 0] * Xf[:, 0] / np.maximum(Xf[:, 2], 1e-9) + Kf[0, 2]).reshape(h, w).astype(np.float32)
    vf = (Kf[1, 1] * Xf[:, 1] / np.maximum(Xf[:, 2], 1e-9) + Kf[1, 2]).reshape(h, w).astype(np.float32)
    ref = cv2.remap(full[..., :3], uf, vf, cv2.INTER_LINEAR)
    fm = full[..., 3] > 127 if full.ndim == 3 and full.shape[2] == 4 else np.ones(full.shape[:2], bool)
    ok &= cv2.remap(fm.astype(np.uint8), uf, vf, cv2.INTER_NEAREST) > 0
    if ok.sum() < 500:
        return (-1.0, None) if with_map else -1.0
    a = cv2.cvtColor(cv2.GaussianBlur(close, (0, 0), 3), cv2.COLOR_BGR2GRAY).astype(float)[ok]
    b = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(float)[ok]
    r = float(np.corrcoef(a, b)[0, 1]) if a.std() > 1 and b.std() > 1 else -1.0
    if not with_map:
        return r
    # where the close-up roughly agrees with the object in the full shot (drops floor and background
    # that the coarse shape reaches into)
    la = cv2.cvtColor(cv2.GaussianBlur(close, (0, 0), 4), cv2.COLOR_BGR2LAB).astype(np.float32)
    lb = cv2.cvtColor(cv2.GaussianBlur(ref, (0, 0), 2), cv2.COLOR_BGR2LAB).astype(np.float32)
    m = ok & (np.linalg.norm(la - lb, axis=2) < 45)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((21, 21), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8)) > 0
    return r, m & ok


_BINS = 16


def _lab_hist(px: np.ndarray) -> np.ndarray:
    H, _ = np.histogramdd(px.reshape(-1, 3).astype(float), bins=(_BINS,) * 3, range=[(0, 256)] * 3)
    return H / max(H.sum(), 1.0)


def _bg_likeness(img: np.ndarray, Hb: np.ndarray, Hf: np.ndarray) -> np.ndarray:
    """Log odds that each pixel's colour is background rather than object, from colour tables."""
    L = cv2.cvtColor(img, cv2.COLOR_BGR2Lab).astype(int) // (256 // _BINS)
    a, b, c = L[..., 0], L[..., 1], L[..., 2]
    return np.log((Hb[a, b, c] + 1e-6) / (Hf[a, b, c] + 1e-6))


def _object_colours(scene, views) -> np.ndarray:
    """The object's own colours, from the inside of every cut-out in the export."""
    px = []
    for i in views:
        im = cv2.imread(scene.paths[i], cv2.IMREAD_UNCHANGED)
        if im is None or im.ndim < 3 or im.shape[2] < 4:
            continue
        a = cv2.erode((im[..., 3] > 200).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        px.append(cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2Lab)[a][::4])
    return _lab_hist(np.concatenate(px)) if px else np.full((_BINS,) * 3, 1.0 / _BINS ** 3)


def _cut_out(img: np.ndarray, hull: np.ndarray, side: int = 480, bg: Optional[np.ndarray] = None) -> np.ndarray:
    """The object in a close-up: where its rays miss the shape is surely background; GrabCut learns that
    background's colours (a floor, a showroom) and takes them out of the part the shape covers too."""
    h, w = img.shape[:2]
    sc = side / max(h, w)
    small = cv2.resize(img, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
    hs = cv2.resize(hull.astype(np.uint8), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    out_ = ~cv2.dilate(hs.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    if hs.mean() < 0.02:
        return hull
    m = np.where(hs, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    m[out_] = cv2.GC_BGD
    m[cv2.erode(hs.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0] = cv2.GC_PR_FGD
    if bg is not None:   # colours seen around the object in the other close-ups, and never on it
        b = cv2.resize(bg.astype(np.float32), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA)
        m[hs & (b > 0.7)] = cv2.GC_PR_BGD
        m[hs & (cv2.erode((b > 2.5).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)] = cv2.GC_BGD
    sure_bg = (m == cv2.GC_BGD).mean()
    if sure_bg < 0.01 or (m == cv2.GC_PR_FGD).mean() < 0.02:   # nothing known to be background: keep the shape
        return hull
    try:
        cv2.grabCut(small, m, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return hull
    fg = ((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg)
    if n > 1:                                   # keep the pieces of any size, drop specks
        keep = [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= 0.01 * fg.size]
        fg = np.isin(lab, keep).astype(np.uint8)
    fg = cv2.resize(fg, (w, h), interpolation=cv2.INTER_LINEAR) > 0
    return fg & hull


def pose_closeups(folder: str, *, min_features: int = 40, min_agreement: float = 0.2,
                  progress: Optional[Callable[[float, str], None]] = None) -> List[dict]:
    """Give each close-up in closeups.json a camera of its own where it holds: fill in its full shot
    and box when none was drawn, and add it to the export (masked to the object) for Brush."""
    from .complete import View, write_model
    from .splat_make import load_colmap
    pr = progress or (lambda f, m: None)
    root = Path(folder); spec_p = root / "closeups.json"
    if not spec_p.exists():
        return []
    spec = json.loads(spec_p.read_text())
    scene = load_colmap(folder)
    views = [i for i, n in enumerate(scene.names) if not n.startswith(CLOSEUP_PREFIX)]
    P = scene.xyz.astype(np.float64)
    lens = float(np.median([scene.K[i][0, 0] / max(scene.size[i]) for i in views]))
    pr(0.0, "Reading the full shots")
    feats = surface_features(scene, P, views)
    added, report, placed = [], [], []
    for k, c in enumerate(spec):
        pr((k + 0.5) / max(1, len(spec)), f"Close-up {k + 1}/{len(spec)}: finding where it sits on the object")
        r = {"file": c["file"], "camera": False}
        im = cv2.imread(str(root / c["file"]), cv2.IMREAD_UNCHANGED)
        if im is None:
            report.append(dict(r, note="couldn't open the photo")); continue
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        own = im[..., 3] > 127 if im.shape[2] == 4 else None
        cam = find_camera(im[..., :3], feats, scene, views, P, lens, min_features=min_features)
        if cam is None:
            c.pop("camera", None)
            report.append(dict(r, note="too little of it matches the full shots to place it")); continue
        i_on = scene.names.index(cam["on"])
        fu = cv2.imread(scene.paths[i_on], cv2.IMREAD_UNCHANGED)
        agree = _agreement(im[..., :3], fu, cam["K"], cam["R"], cam["t"], scene.K[i_on], scene.R[i_on],
                           scene.t[i_on], P) if fu is not None else -1.0
        if agree < min_agreement:            # the features agree but the picture doesn't: a look-alike part
            c.pop("camera", None)
            report.append(dict(r, note="where its features point, the full shot looks different")); continue
        if not c.get("on") or not c.get("box"):
            c["on"], c["box"], c["auto"] = cam["on"], cam["box"], True
        h, w = im.shape[:2]
        placed.append((c, r, im, own, cam, on_object(cam["K"], cam["R"], cam["t"], w, h, P)))
    # what lies around the object (a floor, a showroom) shows outside the shape in some close-ups;
    # its colours, against the object's own, take it out where the coarse shape covers it in others
    Hf = _object_colours(scene, views) if placed else None
    ring = [cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2Lab)[
                ~cv2.dilate(hull.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)][::3]
            for c, r, im, own, cam, hull in placed]
    ring = [x for x in ring if len(x)]
    Hb = _lab_hist(np.concatenate(ring)) if ring else None
    for c, r, im, own, cam, hull in placed:
        h, w = im.shape[:2]
        bgl = _bg_likeness(im[..., :3], Hb, Hf) if Hb is not None else None
        mask = _cut_out(im[..., :3], hull, bg=bgl)
        if own is not None:
            mask &= own
        if mask.mean() < 0.05:
            c.pop("camera", None)
            report.append(dict(r, note="its camera doesn't see enough of the object")); continue
        name = f"{CLOSEUP_PREFIX}{Path(c['file']).stem}.png"
        rgba = np.dstack([im[..., :3], (mask * 255).astype(np.uint8)])
        cv2.imwrite(str(root / "images" / name), rgba)
        c["camera"] = {"name": name, "features": cam["features"], "error_px": round(cam["error_px"], 2)}
        added.append(View(name, cam["K"], cam["R"], cam["t"], w, h, 0))
        report.append(dict(r, camera=True, on=c["on"], features=cam["features"], auto=bool(c.get("auto"))))
    if added:
        old = [View(n, scene.K[i], scene.R[i], scene.t[i], scene.size[i][0], scene.size[i][1], 0)
               for i, n in enumerate(scene.names) if not n.startswith(CLOSEUP_PREFIX)]
        tmp = root / "_closeup_model"
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
        write_model(tmp, old + added, scene.xyz, scene.rgb)
        sp = root / "sparse" / "0" if (root / "sparse" / "0").exists() else root / "sparse"
        for f in (tmp / "sparse" / "0").iterdir():
            shutil.copy(f, sp / f.name)
        shutil.rmtree(tmp, ignore_errors=True)
    spec_p.write_text(json.dumps(spec, indent=2))
    pr(1.0, f"{len(added)} of {len(spec)} close-ups have a camera of their own")
    return report


def _depth_dense(P: np.ndarray, K, R, t, w: int, h: int) -> np.ndarray:
    """Front surface depth for every pixel of a view, the points closed up at their own spacing."""
    Xc = P @ R.T + t; z = Xc[:, 2]
    zm = float(np.median(z[z > 0])) if (z > 0).any() else 1.0
    gap = float(np.ptp(P, 0).max()) / np.sqrt(max(len(P), 1) / 6.0) * 2.0
    ds = int(np.clip(gap * K[0, 0] / zm, 1, 24))
    W, H = max(1, w // ds), max(1, h // ds)
    u = ((K[0, 0] * Xc[:, 0] / np.maximum(z, 1e-9) + K[0, 2]) / ds).astype(int)
    v = ((K[1, 1] * Xc[:, 1] / np.maximum(z, 1e-9) + K[1, 2]) / ds).astype(int)
    ok = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    d = np.full(W * H, np.inf); np.minimum.at(d, v[ok] * W + u[ok], z[ok]); d = d.reshape(H, W)
    big = np.where(np.isinf(d), 1e9, d).astype(np.float32)
    d = np.where(big > 1e8, cv2.erode(big, np.ones((3, 3), np.uint8)), big)
    d = cv2.medianBlur(np.where(d > 1e8, 0, d).astype(np.float32), 3)
    d = cv2.resize(d, (w, h), interpolation=cv2.INTER_NEAREST)
    good = cv2.resize((d > 0).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    sm = cv2.GaussianBlur(np.where(good, d, 0), (0, 0), ds); wt = cv2.GaussianBlur(good.astype(np.float32), (0, 0), ds)
    return np.where(good & (wt > 0.5), sm / np.maximum(wt, 1e-6), np.inf)


def closeup_splats_posed(close_rgba: np.ndarray, full: np.ndarray, Kc, Rc, tc, Kf, Rf, tf, P: np.ndarray,
                         N: np.ndarray, *, step: int = 2) -> Tuple[Optional[Dict[str, np.ndarray]], dict]:
    """Splats from a close-up that has a camera of its own: each pixel goes down its own ray onto the
    surface. Only what agrees with the full shot (seen from the close-up's camera) is kept, so a part
    the shape or camera gets slightly wrong is left to the full shots instead of smeared."""
    close = close_rgba[..., :3]; h, w = close.shape[:2]
    keep = close_rgba[..., 3] > 127 if close_rgba.shape[2] == 4 else np.ones((h, w), bool)
    z = _depth_dense(P, Kc, Rc, tc, w, h)
    keep &= np.isfinite(z)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    rays = np.dstack([(xs - Kc[0, 2]) / Kc[0, 0], (ys - Kc[1, 2]) / Kc[1, 1], np.ones_like(xs)])
    X = (rays * np.where(np.isfinite(z), z, 0)[..., None] - tc) @ Rc          # (h, w, 3) world
    Xf = X.reshape(-1, 3) @ Rf.T + tf
    uf = (Kf[0, 0] * Xf[:, 0] / np.maximum(Xf[:, 2], 1e-9) + Kf[0, 2]).reshape(h, w).astype(np.float32)
    vf = (Kf[1, 1] * Xf[:, 1] / np.maximum(Xf[:, 2], 1e-9) + Kf[1, 2]).reshape(h, w).astype(np.float32)
    fh, fw_ = full.shape[:2]
    inside = (uf >= 0) & (uf < fw_ - 1) & (vf >= 0) & (vf < fh - 1)
    full_m = full[..., 3] > 127 if full.shape[2] == 4 else np.ones((fh, fw_), bool)
    ref = cv2.remap(full[..., :3], uf, vf, cv2.INTER_LINEAR)
    onf = cv2.remap(full_m.astype(np.uint8), uf, vf, cv2.INTER_NEAREST) > 0
    keep &= inside & onf
    if keep.sum() < 200:
        return None, {"placed": "", "features": 0}
    span = float(np.median(np.hypot(np.gradient(uf, axis=1), np.gradient(vf, axis=1))[keep]))   # full px per close-up px
    sg = float(np.clip(0.5 / max(span, 1e-3), 0.5, 12))
    lb = cv2.cvtColor(cv2.GaussianBlur(ref, (0, 0), sg), cv2.COLOR_BGR2LAB).astype(np.float32)
    # even the colour out only over what already roughly agrees, so a mismatched patch can't tint the rest
    la0 = cv2.cvtColor(cv2.GaussianBlur(close, (0, 0), 2 * sg), cv2.COLOR_BGR2LAB).astype(np.float32)
    rough = keep & (np.linalg.norm(la0 - lb, axis=2) < 40)
    col_img = even_colour(close, ref, rough if rough.sum() > 0.2 * keep.sum() else keep)
    la = cv2.cvtColor(cv2.GaussianBlur(col_img, (0, 0), 2 * sg), cv2.COLOR_BGR2LAB).astype(np.float32)
    agree = (np.linalg.norm(la - lb, axis=2) < 22) & (np.abs(la[..., 1:] - lb[..., 1:]).max(2) < 10)
    keep &= cv2.morphologyEx(agree.astype(np.uint8), cv2.MORPH_OPEN, np.ones((15, 15), np.uint8)) > 0
    if keep.sum() < 200:
        return None, {"placed": "", "features": 0}
    sel = np.zeros_like(keep); sel[::step, ::step] = True; sel &= keep
    q = np.argwhere(sel)
    Xs = X[q[:, 0], q[:, 1]].astype(np.float64); zs = z[q[:, 0], q[:, 1]]
    col = col_img[q[:, 0], q[:, 1]][:, ::-1]
    sig = 0.8 * step * zs / Kc[0, 0]
    from scipy.spatial import cKDTree
    C = -Rc.T @ tc
    nrm = N[cKDTree(P).query(Xs)[1]].copy()
    nrm[np.einsum("ni,ni->n", nrm, C - Xs) < 0] *= -1
    Xs = Xs + nrm * (0.3 * sig[:, None])
    a = np.where(np.abs(nrm[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    T1 = np.cross(nrm, a); T1 /= np.linalg.norm(T1, axis=1, keepdims=True); T2 = np.cross(nrm, T1)
    sp = {"xyz": Xs.astype(np.float32), "normal": nrm.astype(np.float32),
          "f_dc": ((col / 255.0 - 0.5) / SH_C0).astype(np.float32),
          "opacity": np.full(len(Xs), np.log(0.97 / 0.03), np.float32),
          "scale": np.log(np.stack([sig, sig, 0.2 * sig], 1)).astype(np.float32),
          "rot": _quat_from_basis(T1, T2, nrm).astype(np.float32)}
    return sp, {"placed": "camera", "features": 0, "keep": keep, "depth": z}


def _covered_posed(sp, K, R, t, keep, z, tol) -> np.ndarray:
    """Coarse splats the close-up's own camera sees on the front, inside the part it kept."""
    Xc = sp["xyz"].astype(np.float64) @ R.T + t; d = Xc[:, 2]
    u = K[0, 0] * Xc[:, 0] / np.maximum(d, 1e-9) + K[0, 2]; v = K[1, 1] * Xc[:, 1] / np.maximum(d, 1e-9) + K[1, 2]
    hh, ww = keep.shape
    idx = np.nonzero((d > 0) & (u >= 0) & (u < ww) & (v >= 0) & (v < hh))[0]
    ui, vi = u[idx].astype(int), v[idx].astype(int)
    idx = idx[keep[vi, ui] & (d[idx] < z[vi, ui] + tol)]
    out = np.zeros(len(d), bool); out[idx] = True
    return out
