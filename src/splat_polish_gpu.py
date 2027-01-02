"""Optional CUDA final refinement using gsplat's surface-aware 2D Gaussian rasterizer.

This module is deliberately optional: importing Alignner never imports torch or
gsplat. The existing NumPy/CPU polish remains the portable default.

The backend starts from Alignner's dense, oriented surface splats and optimizes
means, tangent frames, scales, opacity and degree-1 SH appearance with
multi-view RGB + D-SSIM + 2DGS normal/distortion regularizers. It does not
reconstruct cameras or replace COLMAP/dense stereo.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Union
from collections import OrderedDict

import cv2
import numpy as np


def gpu_status() -> tuple[bool, str]:
    """Check whether CUDA and the optional gsplat package are available."""
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return False, f"PyTorch is not installed: {exc}"
    if not torch.cuda.is_available():
        return False, "PyTorch is installed, but CUDA is not available."
    import importlib.metadata
    import importlib.util
    if importlib.util.find_spec("gsplat") is None:
        return False, "gsplat is not installed in this Python environment."
    try:
        version = importlib.metadata.version("gsplat")
        parts = tuple(int(x) for x in version.split("+", 1)[0].split(".")[:3])
    except Exception:  # noqa: BLE001
        parts = (0, 0, 0)
        version = "unknown"
    if parts < (1, 5, 3):
        return False, f"gsplat {version} is too old; install gsplat 1.5.3 or newer for the 2DGS rasterizer."
    return True, f"{torch.cuda.get_device_name(0)} · {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB VRAM · gsplat {version}"


def _ssim_loss(torch, pred, target):
    """Differentiable channel-wise SSIM loss; inputs are [1,H,W,3] in [0,1]."""
    import torch.nn.functional as F

    x = pred.permute(0, 3, 1, 2)
    y = target.permute(0, 3, 1, 2)
    size = 11
    sigma = 1.5
    coords = torch.arange(size, device=x.device, dtype=x.dtype) - (size - 1) / 2
    kernel_1d = torch.exp(-(coords * coords) / (2 * sigma * sigma))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel = (kernel_1d[:, None] * kernel_1d[None, :]).expand(3, 1, size, size).contiguous()
    pad = size // 2
    x = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    y = F.pad(y, (pad, pad, pad, pad), mode="reflect")
    mu_x = F.conv2d(x, kernel, groups=3)
    mu_y = F.conv2d(y, kernel, groups=3)
    xx = F.conv2d(x * x, kernel, groups=3)
    yy = F.conv2d(y * y, kernel, groups=3)
    xy = F.conv2d(x * y, kernel, groups=3)
    c1, c2 = 0.01**2, 0.03**2
    var_x = (xx - mu_x * mu_x).clamp_min(0)
    var_y = (yy - mu_y * mu_y).clamp_min(0)
    cov_xy = xy - mu_x * mu_y
    ssim = ((2 * mu_x * mu_y + c1) * (2 * cov_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (var_x + var_y + c2)
    )
    return 1.0 - ssim.mean()


def _geometry_mask(n: int, geometry_count: Optional[int]) -> np.ndarray:
    """1 for measured surface splats, 0 for appearance-completion splats."""
    count = n if geometry_count is None else int(np.clip(geometry_count, 0, n))
    mask = np.zeros(n, dtype=np.float32)
    mask[:count] = 1.0
    return mask


def _make_sh(sp: Dict[str, np.ndarray]) -> np.ndarray:
    """Convert INRIA channel-major f_rest to gsplat [N,K,3] coefficients."""
    n = len(sp["xyz"])
    dc = np.asarray(sp["f_dc"], dtype=np.float32).reshape(n, 1, 3)
    rest = sp.get("f_rest")
    if rest is None or np.asarray(rest).size == 0:
        rest_k = np.zeros((n, 3, 3), dtype=np.float32)
    else:
        raw = np.asarray(rest, dtype=np.float32)
        if raw.ndim != 2 or raw.shape[0] != n or raw.shape[1] < 9:
            raise ValueError("GPU polish expects degree-1 SH data (9 f_rest values per splat).")
        rest_k = raw[:, :9].reshape(n, 3, 3).transpose(0, 2, 1).copy()
    return np.concatenate([dc, rest_k], axis=1)


def _quaternion_normals(quaternions: np.ndarray) -> np.ndarray:
    """Return the third rotation-matrix column for wxyz Gaussian quaternions."""
    q = np.asarray(quaternions, dtype=np.float32)
    if q.ndim != 2 or q.shape[1] != 4 or not np.isfinite(q).all():
        raise ValueError("quaternions must be a finite N×4 array.")
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-8)
    w, x, y, z = q.T
    return np.column_stack((2 * (x * z + w * y),
                            2 * (y * z - w * x),
                            1 - 2 * (x * x + y * y))).astype(np.float32)


def polish_gpu(
    scene,
    sp: Dict[str, np.ndarray],
    train: List[int],
    *,
    steps: int = 1500,
    width: int = 960,
    structure: float = 0.2,
    geometry_count: Optional[int] = None,
    normal_weight: float = 0.02,
    distortion_weight: float = 0.01,
    progress: Optional[Callable[[float, str], None]] = None,
    return_stats: bool = False,
) -> Union[Dict[str, np.ndarray], tuple[Dict[str, np.ndarray], dict]]:
    """Refine an existing Alignner splat set on CUDA with gsplat 2DGS."""
    try:
        import torch
        import torch.nn.functional as F
        from gsplat import rasterization_2dgs
        # gsplat 1.5.3 packed 2DGS does not gather SH coefficients before
        # spherical_harmonics; pre-evaluate this view's SH colours instead.
        from gsplat.cuda._wrapper import spherical_harmonics
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "GPU refinement requires a CUDA-enabled PyTorch install and gsplat. "
            "Install a PyTorch build matching your NVIDIA driver/CUDA setup, then "
            "install gsplat using its Windows/Linux installation instructions."
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError("GPU refinement was selected, but torch.cuda.is_available() is false.")
    if not train:
        raise ValueError("GPU refinement needs at least one training photo.")
    if steps < 1 or width < 128:
        raise ValueError("GPU refinement needs at least one step and an image width of at least 128px.")

    pr = progress or (lambda f, m: None)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)

    xyz_np = np.asarray(sp["xyz"], dtype=np.float32)
    n = len(xyz_np)
    if n == 0:
        raise ValueError("There are no splats to refine.")
    if isinstance(geometry_count, bool) or (geometry_count is not None and not isinstance(geometry_count, (int, np.integer))):
        raise ValueError("geometry_count must be an integer or None.")
    geometry_count = n if geometry_count is None else int(np.clip(geometry_count, 0, n))
    if not 0.0 <= float(structure) <= 1.0:
        raise ValueError("structure must be between 0 and 1.")
    if any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) or i < 0 or i >= len(scene.paths)
           for i in train):
        raise ValueError("GPU training view indices must be valid integers.")
    train = list(dict.fromkeys(int(i) for i in train))
    if not train:
        raise ValueError("GPU refinement needs at least one valid training photo.")
    extent = float(np.linalg.norm(np.ptp(xyz_np, axis=0)))
    extent = max(extent, 1e-3)

    # One view per iteration keeps the rasterizer's activation memory bounded.
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    effective_width = min(width, 960 if n >= 1_000_000 or free_bytes < 5 * 1024**3 else width)
    if free_bytes < 4 * 1024**3:
        effective_width = min(effective_width, 800)
    if free_bytes < 2 * 1024**3:
        effective_width = min(effective_width, 640)
    pr(0.01, f"GPU 2DGS · {n:,} splats · {effective_width}px · {steps:,} steps")

    means0 = torch.as_tensor(xyz_np, device=device)
    means = torch.nn.Parameter(means0.clone())
    q_np = np.asarray(sp["rot"], dtype=np.float32).copy()
    q_np /= np.maximum(np.linalg.norm(q_np, axis=1, keepdims=True), 1e-8)
    quats = torch.nn.Parameter(torch.as_tensor(q_np, device=device))
    scale_np = np.exp(np.asarray(sp["scale"], dtype=np.float32))
    scale_np = np.clip(scale_np, 1e-6, extent * 0.25)
    log_scales = torch.nn.Parameter(torch.log(torch.as_tensor(scale_np, device=device)))
    opacity_logits = torch.nn.Parameter(torch.as_tensor(np.asarray(sp["opacity"], dtype=np.float32), device=device))
    sh = torch.nn.Parameter(torch.as_tensor(_make_sh(sp), device=device))

    # Conservative rates: the input is already a reconstructed surface, not random initialization.
    optimizer = torch.optim.Adam(
        [
            {"params": [means], "lr": 1.6e-5 * extent},
            {"params": [quats], "lr": 2.5e-4},
            {"params": [log_scales], "lr": 5.0e-4},
            {"params": [opacity_logits], "lr": 2.5e-3},
            {"params": [sh], "lr": 1.0e-3},
        ],
        eps=1e-15,
    )
    geometry_mask = torch.as_tensor(_geometry_mask(n, geometry_count)[:, None], device=device)

    # Appearance-completion splats (floor/backdrop fill) may learn colour and
    # opacity, but their synthetic positions and tangent frames are not treated
    # as measured geometry and therefore remain fixed.
    def mask_geometry_gradient(grad):
        return grad * geometry_mask

    means.register_hook(mask_geometry_gradient)
    quats.register_hook(mask_geometry_gradient)
    log_scales.register_hook(mask_geometry_gradient)

    means_anchor = means0.detach().clone()
    max_displacement = torch.as_tensor(scale_np.max(axis=1) * 2.0, device=device)[:, None]
    max_displacement[geometry_count:] = 0.0
    min_log_scale = float(np.log(max(1e-6, extent * 1e-7)))
    max_log_scale = float(np.log(extent * 0.25))

    # Decode at most eight training photos at once. This keeps host RAM bounded
    # for 700+ photo captures while avoiding repeated decoding on small scans.
    photos = OrderedDict()
    from .splat_make import export_keep

    def get_photo(i):
        cached = photos.pop(i, None)
        if cached is not None:
            photos[i] = cached
            return cached
        w0, h0 = scene.size[i]
        scale = min(1.0, effective_width / w0)
        target_w = max(1, int(round(w0 * scale)))
        target_h = max(1, int(round(h0 * scale)))
        sx, sy = target_w / w0, target_h / h0
        bgr = cv2.imread(scene.paths[i], cv2.IMREAD_UNCHANGED)
        if bgr is None:
            raise ValueError(f"Could not read training image: {scene.paths[i]}")
        valid = np.full((h0, w0), 255, dtype=np.uint8)
        if bgr.ndim == 2:
            bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
        if bgr.shape[2] == 4:
            valid = np.minimum(valid, bgr[:, :, 3])
            bgr = bgr[:, :, :3]
        keep = export_keep(scene.paths[i], (w0, h0))
        if keep is not None:
            valid = np.minimum(valid, keep.astype(np.uint8) * 255)
        if (target_w, target_h) != (w0, h0):
            bgr = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
            valid = cv2.resize(valid, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
        if not np.any(valid > 127):
            raise ValueError(f"Training photo has no valid pixels after masks: {scene.paths[i]}")
        gt_np = bgr[:, :, ::-1].copy().astype(np.float32) / 255.0
        mask_np = (valid > 127).astype(np.float32)[None, :, :, None]
        K = scene.K[i].astype(np.float32).copy()
        K[0, :] *= sx
        K[1, :] *= sy
        R = np.asarray(scene.R[i], dtype=np.float32)
        t = np.asarray(scene.t[i], dtype=np.float32).reshape(3)
        view = np.eye(4, dtype=np.float32)
        view[:3, :3] = R
        view[:3, 3] = t
        cached = (
            torch.from_numpy(gt_np[None]),
            torch.from_numpy(mask_np),
            torch.as_tensor(view[None], device=device),
            torch.as_tensor(K[None], device=device),
            target_w,
            target_h,
        )
        photos[i] = cached
        while len(photos) > 8:
            photos.popitem(last=False)
        return cached

    rng = np.random.default_rng(2026)
    order: List[int] = []
    ema = None
    warmup = max(50, int(0.1 * steps))
    for step in range(steps):
        if not order:
            order = list(rng.permutation(train))
        i = order.pop()
        gt_cpu, mask_cpu, viewmat, K, w, h = get_photo(i)
        gt = gt_cpu.to(device, non_blocking=True)
        valid_mask = mask_cpu.to(device, non_blocking=True)

        # Smooth cosine decay without changing the relative parameter-group rates.
        frac = step / max(1, steps - 1)
        lr_factor = 0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * frac))
        for group, base in zip(optimizer.param_groups, (1.6e-5 * extent, 2.5e-4, 5e-4, 2.5e-3, 1.0e-3)):
            group["lr"] = base * lr_factor

        optimizer.zero_grad(set_to_none=True)
        scales = torch.exp(log_scales).clamp(1e-6, extent * 0.25)
        opacities = torch.sigmoid(opacity_logits)
        # Evaluate view-dependent colour before rasterization so SH remains
        # differentiable. Keep photometric and geometry rendering separate:
        # gsplat 1.5.3's combined RGB+ED path concatenates colour and depth
        # tensors with different visibility layouts for this 2DGS scene.
        camera_center = torch.linalg.inv(viewmat)[0, :3, 3]
        view_dirs = means - camera_center[None, :]
        view_colors = spherical_harmonics(1, view_dirs, sh)
        view_colors = torch.clamp_min(view_colors + 0.5, 0.0)
        render_rgb, alpha, _rgb_normals, _rgb_surface_normals, _rgb_distort, _rgb_median, _rgb_meta = rasterization_2dgs(
            means=means,
            quats=F.normalize(quats, dim=-1),
            scales=scales,
            opacities=opacities,
            colors=view_colors.unsqueeze(0),
            viewmats=viewmat,
            Ks=K,
            width=w,
            height=h,
            sh_degree=None,
            packed=False,
            sparse_grad=False,
            absgrad=False,
            distloss=False,
            render_mode="RGB",
            backgrounds=torch.zeros((1, 3), device=device, dtype=torch.float32),
        )
        # The ED-only pass avoids the broken RGB+ED concatenation while
        # retaining the 2DGS surface-normal and distortion regularizers.
        _depth, alpha, render_normals, surface_normals, distort, _median, _meta = rasterization_2dgs(
            means=means,
            quats=F.normalize(quats, dim=-1),
            scales=scales,
            opacities=opacities,
            colors=view_colors.unsqueeze(0),
            viewmats=viewmat,
            Ks=K,
            width=w,
            height=h,
            sh_degree=None,
            packed=False,
            sparse_grad=False,
            absgrad=False,
            distloss=True,
            render_mode="ED",
            backgrounds=None,
        )
        # Transparent object-first backgrounds and export exclusion masks must
        # not train the splats towards black or transient foreground pixels.
        render = render_rgb
        render_masked = render * valid_mask + gt * (1.0 - valid_mask)
        l1 = F.l1_loss(render_masked, gt)
        dssim = _ssim_loss(torch, render_masked, gt)
        loss = (1.0 - structure) * l1 + structure * dssim

        if step >= warmup:
            a = alpha.detach()
            rn = F.normalize(render_normals, dim=-1, eps=1e-6)
            sn = F.normalize(surface_normals, dim=-1, eps=1e-6)
            normal_error = (1.0 - (rn * sn).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0))
            normal_loss = (normal_error * a).sum() / a.sum().clamp_min(1e-6)
            distortion_loss = distort.mean()
            loss = loss + normal_weight * normal_loss + distortion_weight * distortion_loss

        if not torch.isfinite(loss):
            raise RuntimeError(f"GPU refinement produced a non-finite loss at step {step + 1}.")
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            quats.copy_(F.normalize(quats, dim=-1, eps=1e-8))
            log_scales.clamp_(min_log_scale, max_log_scale)
            delta = (means - means_anchor).clamp(-max_displacement, max_displacement)
            means.copy_(means_anchor + delta)
            opacity_logits.clamp_(-12.0, 12.0)
            sh.clamp_(-8.0, 8.0)

        value = float(loss.detach().item())
        ema = value if ema is None else 0.9 * ema + 0.1 * value
        if (step + 1) % 10 == 0 or step + 1 == steps:
            pr((step + 1) / steps, f"GPU 2DGS {step + 1:,}/{steps:,} · loss {ema:.5f}")

    torch.cuda.synchronize(device)
    peak_gb = torch.cuda.max_memory_allocated(device) / 1024**3
    result = dict(sp)
    result["xyz"] = means.detach().cpu().numpy().astype(np.float32)
    result["rot"] = F.normalize(quats.detach(), dim=-1).cpu().numpy().astype(np.float32)
    result["normal"] = _quaternion_normals(result["rot"])
    result["scale"] = log_scales.detach().cpu().numpy().astype(np.float32)
    result["opacity"] = opacity_logits.detach().cpu().numpy().astype(np.float32)
    sh_np = sh.detach().cpu().numpy().astype(np.float32)
    result["f_dc"] = sh_np[:, 0, :]
    optimised_rest = sh_np[:, 1:, :].transpose(0, 2, 1).reshape(n, 9)
    original_rest = np.asarray(sp.get("f_rest", np.empty((n, 0))), dtype=np.float32)
    result["f_rest"] = (np.concatenate([optimised_rest, original_rest[:, 9:]], axis=1)
                        if original_rest.ndim == 2 and original_rest.shape[1] > 9 else optimised_rest)
    stats = {
        "backend": "CUDA · gsplat 2DGS",
        "steps": int(steps),
        "effective_width": int(effective_width),
        "peak_vram_gb": round(float(peak_gb), 3),
        "vram_budget_gb": round(float(free_bytes / 1024**3), 3),
        "device_vram_gb": round(float(total_bytes / 1024**3), 3),
    }
    pr(1.0, f"GPU refinement complete · peak VRAM {peak_gb:.2f} GB / {free_bytes / 1024**3:.2f} GB available at start")
    return (result, stats) if return_stats else result
