"""
Score any Gaussian splat (.ply, standard 3DGS layout: Alignner's, Brush's,
gsplat's, Postshot's …) against photos it was not made from.

The scene's COLMAP folder gives the cameras; every 8th photo (the standard
3DGS protocol) is held out. Each splat file is rendered from those cameras
with a CPU rasteriser (EWA projection, depth-sorted alpha compositing like
3DGS, spherical-harmonic colour up to degree 3) and compared with the real
photo: PSNR (higher = better, dB) and SSIM (0–1, higher = better).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from .splat_clean import read_splat_ply
from .splat_make import SH_C0, Scene, export_keep, split_views

_SH1 = 0.4886025119029199
_SH2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396]
_SH3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
        -0.4570457994644658, 1.445305721320277, -0.5900435899266435]


def load_splats(path: str) -> Dict[str, np.ndarray]:
    d, _ = read_splat_ply(path)
    names = d.dtype.names
    rest = sorted([n for n in names if n.startswith("f_rest_")], key=lambda n: int(n.split("_")[-1]))
    n_rest = len(rest) // 3
    sh = np.zeros((len(d), 1 + n_rest, 3), np.float32)
    sh[:, 0] = np.stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]], 1)
    if n_rest:
        r = np.stack([d[n] for n in rest], 1).reshape(len(d), 3, n_rest)   # INRIA layout: channel-major
        sh[:, 1:] = np.transpose(r, (0, 2, 1))
    q = np.stack([d["rot_0"], d["rot_1"], d["rot_2"], d["rot_3"]], 1).astype(np.float64)
    q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
    return {"xyz": np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64),
            "scale": np.exp(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], 1).astype(np.float64)),
            "rot": q, "alpha": 1.0 / (1.0 + np.exp(-d["opacity"].astype(np.float64))), "sh": sh}


def _sh_colour(sh: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    c = SH_C0 * sh[:, 0]
    k = sh.shape[1]
    if k >= 4:
        x, y, z = dirs[:, :1], dirs[:, 1:2], dirs[:, 2:3]
        c = c - _SH1 * y * sh[:, 1] + _SH1 * z * sh[:, 2] - _SH1 * x * sh[:, 3]
        if k >= 9:
            xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
            c = (c + _SH2[0] * xy * sh[:, 4] + _SH2[1] * yz * sh[:, 5] + _SH2[2] * (2 * zz - xx - yy) * sh[:, 6]
                 + _SH2[3] * xz * sh[:, 7] + _SH2[4] * (xx - yy) * sh[:, 8])
            if k >= 16:
                c = (c + _SH3[0] * y * (3 * xx - yy) * sh[:, 9] + _SH3[1] * xy * z * sh[:, 10]
                     + _SH3[2] * y * (4 * zz - xx - yy) * sh[:, 11] + _SH3[3] * z * (2 * zz - 3 * xx - 3 * yy) * sh[:, 12]
                     + _SH3[4] * x * (4 * zz - xx - yy) * sh[:, 13] + _SH3[5] * z * (xx - yy) * sh[:, 14]
                     + _SH3[6] * x * (xx - 3 * yy) * sh[:, 15])
    return np.clip(c + 0.5, 0, 1)


def _rotmats(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], 1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], 1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1)], 1)


def render(sp: Dict[str, np.ndarray], K: np.ndarray, R: np.ndarray, t: np.ndarray, w: int, h: int,
           *, rmax: int = 256, batch: int = 60_000, bg: float = 0.0, with_alpha: bool = False,
           budget: int = 6_000_000):
    """Render splats → float RGB image (h, w, 3) in [0, 1]."""
    Xc = sp["xyz"] @ R.T + t
    z = Xc[:, 2]
    vis = z > 0.01
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u = fx * Xc[:, 0] / np.maximum(z, 1e-6) + cx
    v = fy * Xc[:, 1] / np.maximum(z, 1e-6) + cy
    vis &= (u > -rmax) & (u < w + rmax) & (v > -rmax) & (v < h + rmax)
    idx = np.nonzero(vis)[0]
    if not len(idx):
        img0 = np.full((h, w, 3), bg)
        return (img0, np.zeros((h, w))) if with_alpha else img0
    Xs, zs, us, vs = Xc[idx], z[idx], u[idx], v[idx]
    Rm = _rotmats(sp["rot"][idx])
    S = sp["scale"][idx]
    M = R @ Rm * S[:, None, :]                                   # camera-frame axes × scale
    cov = M @ np.transpose(M, (0, 2, 1))
    J = np.zeros((len(idx), 2, 3))
    J[:, 0, 0] = fx / zs; J[:, 0, 2] = -fx * Xs[:, 0] / zs ** 2
    J[:, 1, 1] = fy / zs; J[:, 1, 2] = -fy * Xs[:, 1] / zs ** 2
    c2 = J @ cov @ np.transpose(J, (0, 2, 1))
    c2[:, 0, 0] += 0.3; c2[:, 1, 1] += 0.3                         # 3DGS low-pass
    a, b, d = c2[:, 0, 0], c2[:, 0, 1], c2[:, 1, 1]
    det = a * d - b * b
    ia, ib, id_ = d / det, -b / det, a / det
    lam = 0.5 * (a + d) + np.sqrt(np.maximum(0.25 * (a - d) ** 2 + b * b, 0))
    rad = np.minimum(np.ceil(3 * np.sqrt(lam)), rmax).astype(np.int64)
    centre = R.T @ (-t)
    dirs = sp["xyz"][idx] - centre; dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    col = _sh_colour(sp["sh"][idx], dirs)
    al = sp["alpha"][idx]
    order = np.argsort(zs)                                       # front to back
    img = np.zeros((h * w, 3)); T = np.ones(h * w)
    # batches bounded by count and by total footprint, so a few huge splats (common in
    # Brush / 3DGS files) are drawn whole instead of being cut into squares
    area = np.cumsum(((2 * rad[order] + 1) ** 2).astype(np.int64))
    starts = [0]
    while starts[-1] < len(order):
        a0 = area[starts[-1] - 1] if starts[-1] else 0
        e = int(np.searchsorted(area, a0 + budget, side="right"))
        starts.append(min(len(order), max(e, starts[-1] + 1), starts[-1] + batch))
    for s0, s1 in zip(starts[:-1], starts[1:]):
        sel = order[s0:s1]
        pix_l, a_l, c_l, z_l = [], [], [], []
        for r in np.unique(rad[sel]):
            g = sel[rad[sel] == r]
            off = np.arange(-r, r + 1)
            ox, oy = np.meshgrid(off, off); ox, oy = ox.ravel(), oy.ravel()
            px = np.round(us[g])[:, None] + ox[None, :]; py = np.round(vs[g])[:, None] + oy[None, :]
            dx = px - us[g][:, None]; dy = py - vs[g][:, None]
            pw = -0.5 * (ia[g][:, None] * dx * dx + 2 * ib[g][:, None] * dx * dy + id_[g][:, None] * dy * dy)
            alpha = np.minimum(0.99, al[g][:, None] * np.exp(pw))
            ok = (alpha > 1 / 255) & (px >= 0) & (px < w) & (py >= 0) & (py < h)
            # pixels already covered by nearer splats: nothing behind them shows
            pxi = np.clip(py, 0, h - 1) * w + np.clip(px, 0, w - 1)
            ok &= T[pxi.astype(np.int64)] > 1e-3
            rows = np.nonzero(ok)[0]
            pix_l.append((py[ok] * w + px[ok]).astype(np.int64))
            a_l.append(alpha[ok]); c_l.append(col[g][rows]); z_l.append(zs[g][rows])
        pix = np.concatenate(pix_l)
        if not len(pix):
            continue
        alp = np.concatenate(a_l); cc = np.concatenate(c_l); fz = np.concatenate(z_l)
        o = np.lexsort((fz, pix))                                  # by pixel, then front to back
        pix, alp, cc = pix[o], alp[o], cc[o]
        la = np.log1p(-alp)
        start = np.r_[True, pix[1:] != pix[:-1]]
        seg = np.cumsum(start) - 1
        cs = np.cumsum(la)
        first = np.nonzero(start)[0]
        excl = cs - la - (cs[first] - la[first])[seg]              # log T in front of this fragment
        contrib = (T[pix] * np.exp(excl) * alp)[:, None] * cc
        for ch in range(3):
            img[:, ch] += np.bincount(pix, weights=contrib[:, ch], minlength=h * w)
        T[pix[first]] *= np.exp(np.bincount(seg, weights=la))
    img += T[:, None] * bg
    if with_alpha:
        return img.reshape(h, w, 3), (1.0 - T).reshape(h, w)
    return img.reshape(h, w, 3)


def score(scene: Scene, splat_paths: Dict[str, str], *, every: int = 8, width: int = 640,
          save_dir: Optional[str] = None, progress=None) -> Dict[str, dict]:
    """PSNR / SSIM of each splat file on the held-out photos."""
    from skimage.metrics import structural_similarity
    _, test = split_views(len(scene.names), every)
    if not test:
        raise ValueError("No held-out photos are available for scoring; add more views or disable held-out scoring.")
    res: Dict[str, dict] = {}
    rows = []
    for name, path in splat_paths.items():
        sp = load_splats(path)
        ps, ss, pc, cov = [], [], [], []
        row, per_view = [], []
        for n, i in enumerate(test):
            w0, h0 = scene.size[i]
            s = width / w0
            w, h = width, round(h0 * s)
            K = scene.K[i].copy(); K[:2] *= s
            ren, alpha = render(sp, K, scene.R[i], scene.t[i], w, h, with_alpha=True)
            gt = cv2.resize(cv2.imread(scene.paths[i]), (w, h), interpolation=cv2.INTER_AREA)[:, :, ::-1] / 255.0
            keep = export_keep(scene.paths[i], (w, h))
            row.append((ren * 255).astype(np.uint8)[:, :, ::-1])
            if keep is not None and not bool(keep.any()):
                # An empty mask is not a perfect score. Record it as skipped and
                # exclude it from all aggregate quality measurements.
                per_view.append({"image": scene.names[i], "skipped": True,
                                 "reason": "held-out evaluation mask contains no valid pixels"})
                continue
            if keep is not None:                                    # left out: neither side is judged there
                gt = np.where(keep[..., None], gt, ren)
            mse = float(np.mean((ren - gt) ** 2)) if keep is None else float(np.mean((ren[keep] - gt[keep]) ** 2))
            ps.append(10 * np.log10(1.0 / max(mse, 1e-10)))
            ss.append(float(structural_similarity(gt, ren, channel_axis=2, data_range=1.0)))
            m = alpha > 0.5                                         # where the splats actually draw
            if keep is not None:
                m &= keep
            cov.append(float(m.mean()))
            pcv = 10 * np.log10(1.0 / max(float(np.mean((ren[m] - gt[m]) ** 2)), 1e-10)) if m.any() else 0.0
            if m.any():
                pc.append(pcv)
            per_view.append({"image": scene.names[i], "psnr": ps[-1], "ssim": ss[-1], "psnr_covered": pcv,
                             "coverage": cov[-1], "skipped": False})
            if progress:
                progress(f"{name}: view {n + 1}/{len(test)}")
        if not ps:
            raise ValueError(f"No held-out photos with valid evaluation masks were available for {name}.")
        res[name] = {"psnr": float(np.mean(ps)), "ssim": float(np.mean(ss)), "psnr_min": float(np.min(ps)), "ssim_min": float(np.min(ss)), "views": len(ps), "held_out_candidates": len(test), "skipped_views": len(test) - len(ps), "splats": len(sp["xyz"]),
                     "psnr_covered": float(np.mean(pc)) if pc else 0.0, "coverage": float(np.mean(cov)),
                     "per_view": per_view}
        rows.append(row)
    if save_dir:
        out = Path(save_dir); out.mkdir(parents=True, exist_ok=True)
        for n, i in enumerate(test):
            w0, h0 = scene.size[i]
            gt = cv2.resize(cv2.imread(scene.paths[i]), (width, round(h0 * width / w0)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out / f"compare_{Path(scene.names[i]).stem}.jpg"), np.hstack([gt] + [r[n] for r in rows]))
        import json
        report = {"width": width, "held_out_every": every,
                  "results": {k: {**v, "file": str(splat_paths[k])} for k, v in res.items()}}
        (out / "score_report.json").write_text(json.dumps(report, indent=2))
    return res
