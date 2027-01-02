"""
Polish splats against the training photos — CPU, NumPy only.

The splats from splat_make.py sit on the right surfaces but their colour,
opacity and size are first guesses. This pass renders them from one training
photo at a time, compares with the photo, and nudges every splat that
contributed (Adam on per-splat colour, opacity and size), like a splat
trainer — but starting from a finished surface, so far fewer steps are
needed. Held-out photos are never used.

The renderer is the same as src/splat_eval.render (EWA projection, depth-
sorted alpha compositing), written so it also returns what the backward
pass needs:

    C = Σ_k T_k α_k c_k + T_{K+1} bg,     T_k = Π_{i<k} (1 − α_i)
    ∂C/∂c_k = T_k α_k
    ∂C/∂α_k = T_k c_k − S_k / (1 − α_k),   S_k = Σ_{i>k} T_i α_i c_i + T_{K+1} bg
    α_k = o · exp(p),  p = −½ dᵀ Σ'⁻¹ d,  and scaling the splat by e^m makes p ≈ p₀ e^(−2m)
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional
from collections import OrderedDict

import cv2
import numpy as np

from .splat_eval import _rotmats
from .splat_make import SH_C0, Scene, export_keep


class Splats:
    def __init__(self, sp: Dict[str, np.ndarray]):
        self.xyz = sp["xyz"].astype(np.float64)
        self.normal = sp.get("normal", np.zeros_like(self.xyz)).astype(np.float32)
        self.rot = sp["rot"].astype(np.float64)
        self.log_scale = sp["scale"].astype(np.float64)                   # log σ per axis
        self.colour = np.clip(SH_C0 * sp["f_dc"].astype(np.float64) + 0.5, 0, 1)
        self.opa_logit = sp["opacity"].astype(np.float64)
        self.size = np.zeros(len(self.xyz))                               # extra log-size, learned
        self.xyz0 = self.xyz.copy()
        self.pos_u = np.zeros((len(self.xyz), 3))                          # offset in units of the splat's own size
        self.unit = np.exp(np.sort(self.log_scale, axis=1)[:, 1:].mean(1))  # its disc radius
        self._R = _rotmats(self.rot / np.linalg.norm(self.rot, axis=1, keepdims=True))
        # view-dependent colour: colour += Σ_k B_k(view dir) · sh1[k]. Degree 1 (3 terms), or degree 2
        # (8 terms) when the splats come with one (shot angles: how each photo sees the point is kept)
        rest = sp.get("f_rest")
        nr = 0 if rest is None else rest.shape[1] // 3
        self.nsh = 8 if nr >= 8 else 3
        self.sh1 = np.zeros((len(self.xyz), self.nsh, 3))
        if nr:
            k = min(nr, self.nsh)
            self.sh1[:, :k] = np.transpose(rest.reshape(len(self.xyz), 3, nr), (0, 2, 1))[:, :k]
        # shape: stretch each surface axis (log) and turn the disc about its normal,
        # so splats can line up with edges instead of staying round
        self.stretch = np.zeros((len(self.xyz), 2))
        self.spin = np.zeros(len(self.xyz))
        self._R0 = self._R.copy()

    PER_SPLAT = ("xyz", "normal", "rot", "log_scale", "colour", "opa_logit", "size", "xyz0", "pos_u", "unit", "_R",
                 "sh1", "stretch", "spin", "_R0")

    def scales(self, idx=slice(None)) -> np.ndarray:
        ls = self.log_scale[idx] + self.size[idx][:, None]
        ls[:, :2] += self.stretch[idx]
        return np.exp(ls)

    def set_spin(self, rows) -> None:
        c, s_ = np.cos(self.spin[rows]), np.sin(self.spin[rows])
        Rz = np.zeros((len(c), 3, 3)); Rz[:, 0, 0] = c; Rz[:, 0, 1] = -s_; Rz[:, 1, 0] = s_; Rz[:, 1, 1] = c
        Rz[:, 2, 2] = 1
        self._R[rows] = self._R0[rows] @ Rz

    def split(self, idx: np.ndarray, factor: float = 1.6) -> None:
        """Replace each chosen splat by two smaller ones side by side along its
        long surface axis (3DGS-style densification)."""
        if not len(idx):
            return
        axis = self._R[idx][:, :, 0]                       # first surface axis (world)
        off = (0.5 * self.unit[idx])[:, None] * axis
        new = {k: getattr(self, k)[idx].copy() for k in self.PER_SPLAT}
        for k in ("xyz", "xyz0"):
            getattr(self, k)[idx] -= off
            new[k] += off
        self.pos_u[idx] = 0; new["pos_u"][:] = 0
        self.log_scale[idx] -= np.log(factor); new["log_scale"] -= np.log(factor)
        self.unit[idx] /= factor; new["unit"] /= factor
        for k in self.PER_SPLAT:
            setattr(self, k, np.concatenate([getattr(self, k), new[k]]))

    def set_pos(self) -> None:
        self.xyz = self.xyz0 + self.pos_u * self.unit[:, None]

    def to_dict(self) -> Dict[str, np.ndarray]:
        sc = self.log_scale + self.size[:, None]
        sc[:, :2] += self.stretch
        return {"xyz": self.xyz.astype(np.float32), "normal": self.normal,
                "f_dc": ((np.clip(self.colour, 0, 1) - 0.5) / SH_C0).astype(np.float32),
                "opacity": self.opa_logit.astype(np.float32), "scale": sc.astype(np.float32),
                "rot": _quat(self._R).astype(np.float32),
                # INRIA layout: channel-major, coefficients 1..3 per channel
                "f_rest": np.transpose(self.sh1, (0, 2, 1)).reshape(len(self.xyz), 3 * self.nsh).astype(np.float32)}


def _quat(M: np.ndarray) -> np.ndarray:
    """Rotation matrices → unit quaternions (w, x, y, z), robust for any angle."""
    n = len(M); q = np.zeros((n, 4))
    m00, m11, m22 = M[:, 0, 0], M[:, 1, 1], M[:, 2, 2]
    tr = m00 + m11 + m22
    cases = np.argmax(np.stack([tr, m00, m11, m22], 1), 1)
    for c in range(4):
        i = np.nonzero(cases == c)[0]
        if not len(i):
            continue
        A = M[i]
        if c == 0:
            r = np.sqrt(1 + tr[i]) * 2
            q[i] = np.stack([0.25 * r, (A[:, 2, 1] - A[:, 1, 2]) / r, (A[:, 0, 2] - A[:, 2, 0]) / r,
                             (A[:, 1, 0] - A[:, 0, 1]) / r], 1)
        elif c == 1:
            r = np.sqrt(np.maximum(1 + m00[i] - m11[i] - m22[i], 1e-12)) * 2
            q[i] = np.stack([(A[:, 2, 1] - A[:, 1, 2]) / r, 0.25 * r, (A[:, 0, 1] + A[:, 1, 0]) / r,
                             (A[:, 0, 2] + A[:, 2, 0]) / r], 1)
        elif c == 2:
            r = np.sqrt(np.maximum(1 + m11[i] - m00[i] - m22[i], 1e-12)) * 2
            q[i] = np.stack([(A[:, 0, 2] - A[:, 2, 0]) / r, (A[:, 0, 1] + A[:, 1, 0]) / r, 0.25 * r,
                             (A[:, 1, 2] + A[:, 2, 1]) / r], 1)
        else:
            r = np.sqrt(np.maximum(1 + m22[i] - m00[i] - m11[i], 1e-12)) * 2
            q[i] = np.stack([(A[:, 1, 0] - A[:, 0, 1]) / r, (A[:, 0, 2] + A[:, 2, 0]) / r,
                             (A[:, 1, 2] + A[:, 2, 1]) / r, 0.25 * r], 1)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def shape_grads(s, sid, qx, qy, Jw):
    """d p / d stretch_a and d p / d spin per fragment (exact, incl. the low-pass)."""
    S2 = s.scales(sid)[:, :2] ** 2
    Rl = s._R[sid]
    v0 = np.einsum("fij,fj->fi", Jw[sid], Rl[:, :, 0]); v1 = np.einsum("fij,fj->fi", Jw[sid], Rl[:, :, 1])
    a0 = qx * v0[:, 0] + qy * v0[:, 1]; a1 = qx * v1[:, 0] + qy * v1[:, 1]
    return S2[:, 0] * a0 * a0, S2[:, 1] * a1 * a1, (S2[:, 0] - S2[:, 1]) * a0 * a1


def _sh1_basis(d: np.ndarray, n: int = 3) -> np.ndarray:
    """Real SH basis without the constant: degree 1 (n=3) or degree 2 (n=8), 3DGS sign convention."""
    if n == 8:
        from .splat_make import _sh2_basis
        return _sh2_basis(d)
    from .splat_eval import _SH1
    return np.stack([-_SH1 * d[:, 1], _SH1 * d[:, 2], -_SH1 * d[:, 0]], 1)


def _fragments(s: Splats, K, R, t, w, h, rmax: int = 10):
    """Everything the forward and backward passes need, per (pixel, splat) fragment."""
    Xc = s.xyz @ R.T + t
    z = Xc[:, 2]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    zz = np.maximum(z, 1e-6)
    u = fx * Xc[:, 0] / zz + cx; v = fy * Xc[:, 1] / zz + cy
    vis = (z > 0.01) & (u > -rmax) & (u < w + rmax) & (v > -rmax) & (v < h + rmax)
    idx = np.nonzero(vis)[0]
    if not len(idx):
        return None
    Xs, zs, us, vs = Xc[idx], z[idx], u[idx], v[idx]
    S = s.scales(idx)
    M = R @ s._R[idx] * S[:, None, :]
    cov = M @ np.transpose(M, (0, 2, 1))
    J = np.zeros((len(idx), 2, 3))
    J[:, 0, 0] = fx / zs; J[:, 0, 2] = -fx * Xs[:, 0] / zs ** 2
    J[:, 1, 1] = fy / zs; J[:, 1, 2] = -fy * Xs[:, 1] / zs ** 2
    c2 = J @ cov @ np.transpose(J, (0, 2, 1))
    c2[:, 0, 0] += 0.3; c2[:, 1, 1] += 0.3
    a, b, d = c2[:, 0, 0], c2[:, 0, 1], c2[:, 1, 1]
    det = a * d - b * b
    ia, ib, id_ = d / det, -b / det, a / det
    lam = 0.5 * (a + d) + np.sqrt(np.maximum(0.25 * (a - d) ** 2 + b * b, 0))
    rad = np.minimum(np.ceil(3 * np.sqrt(lam)), rmax).astype(np.int64)
    opa = 1.0 / (1.0 + np.exp(-s.opa_logit[idx]))
    P, A, Pw, Sid, Z, E, QX, QY = [], [], [], [], [], [], [], []
    for r in np.unique(rad):
      gall = np.nonzero(rad == r)[0]
      off = np.arange(-r, r + 1)
      ox, oy = np.meshgrid(off, off); ox, oy = ox.ravel(), oy.ravel()
      chunk = max(1, 3_000_000 // len(ox))                  # bounded memory per pass
      for c0 in range(0, len(gall), chunk):
        g = gall[c0:c0 + chunk]
        px = np.round(us[g])[:, None] + ox[None, :]; py = np.round(vs[g])[:, None] + oy[None, :]
        dx = px - us[g][:, None]; dy = py - vs[g][:, None]
        pw = -0.5 * (ia[g][:, None] * dx * dx + 2 * ib[g][:, None] * dx * dy + id_[g][:, None] * dy * dy)
        al = opa[g][:, None] * np.exp(pw)
        qx = ia[g][:, None] * dx + ib[g][:, None] * dy; qy = ib[g][:, None] * dx + id_[g][:, None] * dy
        ok = (al > 1 / 255) & (px >= 0) & (px < w) & (py >= 0) & (py < h)
        rows = np.nonzero(ok)[0]
        P.append((py[ok] * w + px[ok]).astype(np.int64)); A.append(al[ok]); Pw.append(pw[ok])
        Sid.append(idx[g][rows]); Z.append(zs[g][rows]); E.append(0.3 * (qx * qx + qy * qy)[ok])
        QX.append(qx[ok]); QY.append(qy[ok])
    pix = np.concatenate(P)
    if not len(pix):
        return None
    al = np.concatenate(A); pw = np.concatenate(Pw); sid = np.concatenate(Sid); fz = np.concatenate(Z)
    e = np.concatenate(E); qx = np.concatenate(QX); qy = np.concatenate(QY)
    o = np.lexsort((fz, pix))
    # stop going deeper once a pixel is covered (like 3DGS): fragments behind
    # T < 1/1000 change nothing visible, and dropping them saves most memory
    ps_, as_ = pix[o], np.minimum(al[o], 0.99)
    la = np.log1p(-as_)
    start = np.r_[True, ps_[1:] != ps_[:-1]]
    seg = np.cumsum(start) - 1
    cs = np.cumsum(la)
    first = np.nonzero(start)[0]
    Tin = np.exp(cs - la - (cs[first] - la[first])[seg])
    o = o[Tin > 1e-3]
    # d p / d m (exact with the 0.3 px low-pass): −2p − 0.3·|Σ'⁻¹d|²
    # d p / d μ2D = Σ'⁻¹ d = q   (moving the centre towards the pixel raises p)
    # d μ2D / d X_world = J R  (per splat, rows 2×3)
    Jw = np.zeros((len(s.xyz), 2, 3))
    Jw[idx] = J @ R
    return pix[o], np.minimum(al[o], 0.99), -2.0 * pw[o] - e[o], sid[o], qx[o], qy[o], Jw


def _composite(pix, al, col, npx, bg):
    """Front-to-back compositing with the quantities the backward pass needs."""
    la = np.log1p(-al)
    start = np.r_[True, pix[1:] != pix[:-1]]
    seg = np.cumsum(start) - 1
    first = np.nonzero(start)[0]
    cs = np.cumsum(la)
    T = np.exp(cs - la - (cs[first] - la[first])[seg])               # transmittance in front of each fragment
    wgt = T * al
    img = np.zeros((npx, 3))
    for ch in range(3):
        img[:, ch] = np.bincount(pix, weights=wgt * col[:, ch], minlength=npx)
    Tend = np.ones(npx)
    Tend[pix[first]] = np.exp(np.bincount(seg, weights=la))
    img += Tend[:, None] * bg
    # S_k: what is drawn behind fragment k (incl. background), per channel
    after = np.zeros((len(pix), 3))
    for ch in range(3):
        c = wgt * col[:, ch]
        tot = np.bincount(seg, weights=c)
        incl = np.cumsum(c)
        before_incl = incl - (incl[first] - c[first])[seg]           # Σ_{i≤k} within the pixel
        after[:, ch] = tot[seg] - before_incl + Tend[pix] * bg
    return img, T, wgt, after


class _Adam:
    def __init__(self, shape, lr):
        self.m = np.zeros(shape); self.v = np.zeros(shape); self.lr = lr; self.t = np.zeros(shape[0])

    def grow(self, n_new: int) -> None:
        self.m = np.concatenate([self.m, np.zeros((n_new,) + self.m.shape[1:])])
        self.v = np.concatenate([self.v, np.zeros((n_new,) + self.v.shape[1:])])
        self.t = np.concatenate([self.t, np.zeros(n_new)])

    def step(self, p, g, rows, b1=0.9, b2=0.999):
        self.t[rows] += 1
        self.m[rows] = b1 * self.m[rows] + (1 - b1) * g
        self.v[rows] = b2 * self.v[rows] + (1 - b2) * g * g
        tt = self.t[rows].reshape((-1,) + (1,) * (g.ndim - 1))
        mh = self.m[rows] / (1 - b1 ** tt); vh = self.v[rows] / (1 - b2 ** tt)
        p[rows] -= self.lr * mh / (np.sqrt(vh) + 1e-8)


_C1, _C2 = 0.01 ** 2, 0.03 ** 2


def _blur(a: np.ndarray) -> np.ndarray:
    # 11x11 Gaussian, sigma 1.5 (the SSIM window); symmetric, so it is its own adjoint
    return cv2.GaussianBlur(a, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)


def ssim_and_grad(x: np.ndarray, y: np.ndarray):
    """Mean SSIM of image x against y (HxWx3, 0..1) and d(sum of SSIM map)/dx."""
    x = x.astype(np.float64); y = y.astype(np.float64)
    mx, my = _blur(x), _blur(y)
    gxx, gyy, gxy = _blur(x * x), _blur(y * y), _blur(x * y)
    A1 = 2 * mx * my + _C1
    A2 = 2 * (gxy - mx * my) + _C2
    B1 = mx * mx + my * my + _C1
    B2 = (gxx - mx * mx) + (gyy - my * my) + _C2
    S = A1 * A2 / (B1 * B2)
    d_mx = (2 * my * A2 - 2 * my * A1) / (B1 * B2) - S * (2 * mx / B1 - 2 * mx / B2)
    d_gxy = 2 * A1 / (B1 * B2)
    d_gxx = -S / B2
    grad = _blur(d_mx) + 2 * x * _blur(d_gxx) + y * _blur(d_gxy)
    return float(S.mean()), grad


def polish(scene: Scene, sp: Dict[str, np.ndarray], train: List[int], *, steps: int = 300, width: int = 400,
           lr_colour: float = 0.02, lr_opacity: float = 0.05, lr_size: float = 0.02, prune: float = 0.03,
           lr_position: float = 0.02, max_move: float = 3.0, lr_sh: float = 0.004,
           densify: bool = True, densify_every: int = 50, densify_frac: float = 0.04, max_growth: float = 1.6,
           seed: int = 0, crop: int = 0, settle: bool = True, structure: float = 0.2,
           shape: bool = True, lr_spin: float = 0.03,
           progress: Optional[Callable[[float, str], None]] = None,
           guard: Optional[Callable[[Optional[float]], Optional[str]]] = None) -> Dict[str, np.ndarray]:
    """Adjust colour, opacity and size of every splat to match the training photos.

    guard(seconds of the last step): "memory" stops growth and ends polish early, keeping what was
    learned; "heat" stops growth and rests briefly between steps."""
    pr = progress or (lambda f, m: None)
    s = Splats(sp)
    n = len(s.xyz)
    opt_c, opt_o, opt_s = _Adam((n, 3), lr_colour), _Adam((n,), lr_opacity), _Adam((n,), lr_size)
    opt_p = _Adam((n, 3), lr_position)
    opt_h = _Adam((n, s.nsh, 3), lr_sh)
    opt_st, opt_sp = _Adam((n, 2), lr_size), _Adam((n,), lr_spin)
    opts = (opt_c, opt_o, opt_s, opt_p, opt_h, opt_st, opt_sp)
    base_lr = [o.lr for o in opts]
    # learning rates settle over training (like 3DGS): positions to 1 %, the rest to 30 %
    end_frac = (0.3, 0.3, 0.3, 0.01, 0.3, 0.3, 0.3)
    n0 = n
    grad_acc = np.zeros(n); seen_acc = np.zeros(n)
    rng = np.random.default_rng(seed)
    # Bound the decoded-image cache. Large captures may contain hundreds of
    # training photos; retaining every float32 image can consume gigabytes of RAM.
    # An eight-view LRU keeps small scans hot while bounding memory on large sets.
    photos = OrderedDict()
    order = []
    loss_hist = []
    import time
    t_step = None
    for k in range(steps):
        if guard is not None:
            now = time.monotonic()
            state = guard(None if t_step is None else now - t_step)
            if state == "memory":
                densify = False
                if k >= min(20, steps // 4):
                    pr(1.0, f"Memory is low: polishing stopped at step {k}")
                    break
            elif state == "heat":
                densify = False
                if t_step is not None:
                    time.sleep(min(1.0, 0.25 * (now - t_step)))
            t_step = time.monotonic()
        if not order:
            order = list(rng.permutation(train))
        i = order.pop()
        if settle:
            fr_ = k / max(1, steps - 1)
            for o, b, e in zip(opts, base_lr, end_frac):
                o.lr = b * e ** fr_
        cached = photos.pop(i, None)
        if cached is None:
            w0, h0 = scene.size[i]
            sc = width / w0
            img = cv2.imread(scene.paths[i], cv2.IMREAD_UNCHANGED)
            if img is None:
                raise ValueError(f"Could not read training image: {scene.paths[i]}")
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            if img.shape[2] == 4:            # a cut-out: off the subject is empty, like the black background we render on
                a = img[:, :, 3:].astype(np.float32) / 255.0
                img = (img[:, :, :3].astype(np.float32) * a).astype(np.uint8)
            target_size = (width, round(h0 * sc))
            gt = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)[:, :, ::-1] / 255.0
            keep = export_keep(scene.paths[i], target_size)
        else:
            gt, sc, keep = cached
        photos[i] = (gt, sc, keep)
        while len(photos) > 8:
            photos.popitem(last=False)
        h, w = gt.shape[:2]
        K = scene.K[i].copy(); K[:2] *= sc
        if crop and crop < min(h, w):
            # a random window: only splats inside it are rendered, so steps are much cheaper
            x0 = int(rng.integers(0, w - crop + 1)); y0 = int(rng.integers(0, h - crop + 1))
            K[0, 2] -= x0; K[1, 2] -= y0
            gt = gt[y0:y0 + crop, x0:x0 + crop]
            if keep is not None:
                keep = keep[y0:y0 + crop, x0:x0 + crop]
            h = w = crop
        fr = _fragments(s, K, scene.R[i], scene.t[i], w, h)
        if fr is None:
            continue
        pix, al, dpdm, sid, qx, qy, Jw = fr
        centre = -scene.R[i].T @ scene.t[i]
        dirs = s.xyz[sid] - centre
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12
        B = _sh1_basis(dirs, s.nsh)                                   # (F,nsh)
        col = np.clip(s.colour[sid] + np.einsum("fk,fkc->fc", B, s.sh1[sid]), 0, 1)
        img, T, wgt, after = _composite(pix, al, col, h * w, 0.0)
        res = img - gt.reshape(-1, 3)
        dC = (1 - structure) * np.sign(res) / (h * w)                  # L1 loss
        if structure > 0:                                              # + D-SSIM: crisp edges and texture
            _, gS = ssim_and_grad(img.reshape(h, w, 3), gt)
            dC -= structure * gS.reshape(-1, 3) / (h * w)
        if keep is not None:                                           # left out: doesn't train the splats
            dC *= keep.reshape(-1, 1)
            res = res * keep.reshape(-1, 1)
        loss_hist.append(float(np.abs(res).mean()))
        g_pix = dC[pix]                                                # (F,3)
        # colour
        gc = wgt[:, None] * g_pix
        # alpha
        dalpha = np.einsum("fc,fc->f", g_pix, T[:, None] * col - after / (1 - al)[:, None])
        # alpha = o * exp(pw): d/d logit(o) = alpha * (1 - o);  d/d m = alpha * (-2 pw)
        o_ = 1.0 / (1.0 + np.exp(-s.opa_logit[sid]))
        g_logit = dalpha * al * (1 - o_)
        g_m = dalpha * al * dpdm
        # position: α depends on the projected centre; moving in units of the splat's size
        ga = dalpha * al
        gX = ga[:, None] * (qx[:, None] * Jw[sid, 0] + qy[:, None] * Jw[sid, 1])
        rows, inv = np.unique(sid, return_inverse=True)
        Gc = np.stack([np.bincount(inv, weights=gc[:, ch]) for ch in range(3)], 1)
        Go = np.bincount(inv, weights=g_logit); Gm = np.bincount(inv, weights=g_m)
        Gp = np.stack([np.bincount(inv, weights=gX[:, ch]) for ch in range(3)], 1) * s.unit[rows][:, None]
        Gh = np.zeros((len(rows), s.nsh, 3))
        for kk in range(s.nsh):
            for ch in range(3):
                Gh[:, kk, ch] = np.bincount(inv, weights=gc[:, ch] * B[:, kk])
        opt_h.step(s.sh1, Gh, rows)
        # densification statistics: how hard each splat is pulled across the screen
        pull = np.hypot(np.bincount(inv, weights=ga * qx), np.bincount(inv, weights=ga * qy))
        grad_acc[rows] += pull; seen_acc[rows] += 1
        opt_c.step(s.colour, Gc, rows); opt_o.step(s.opa_logit, Go, rows); opt_s.step(s.size, Gm, rows)
        if shape:
            d0, d1, dsp = shape_grads(s, sid, qx, qy, Jw)
            Gst = np.stack([np.bincount(inv, weights=ga * d0), np.bincount(inv, weights=ga * d1)], 1)
            opt_st.step(s.stretch, Gst, rows); np.clip(s.stretch, -1.2, 1.2, out=s.stretch)
            opt_sp.step(s.spin, np.bincount(inv, weights=ga * dsp), rows)
            s.set_spin(rows)
        if lr_position > 0:
            opt_p.step(s.pos_u, Gp, rows)
            np.clip(s.pos_u, -max_move, max_move, out=s.pos_u)
            s.xyz[rows] = s.xyz0[rows] + s.pos_u[rows] * s.unit[rows][:, None]
        np.clip(s.colour, 0, 1, out=s.colour)
        np.clip(s.size, -1.5, 0.4, out=s.size)
        if densify and (k + 1) % densify_every == 0 and densify_every <= k + 1 <= 0.7 * steps \
                and len(s.xyz) < max_growth * n0:
            mean = np.where(seen_acc >= 2, grad_acc / np.maximum(seen_acc, 1), 0)
            room = int(max_growth * n0) - len(s.xyz)
            cnt = min(room, int(densify_frac * len(s.xyz)))
            if cnt > 0:
                pick = np.argpartition(-mean, cnt)[:cnt]
                pick = pick[mean[pick] > 0]
                s.split(pick)
                for o in opts:
                    o.grow(len(pick))
                grad_acc = np.zeros(len(s.xyz)); seen_acc = np.zeros(len(s.xyz))
        if (k + 1) % 10 == 0:
            pr((k + 1) / steps, f"Polishing {k + 1}/{steps} · photo error {np.mean(loss_hist[-10:]) * 255:.1f}")
    keep = 1.0 / (1.0 + np.exp(-s.opa_logit)) >= prune
    out = s.to_dict()
    return {k_: v[keep] for k_, v in out.items()}
