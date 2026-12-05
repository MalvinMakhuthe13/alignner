"""Hybrid image-space loss for Gaussian splat polishing.

The EWA rasteriser and its analytic splat-parameter backward pass remain
NumPy/CPU. When PyTorch is installed, the image-space objective and its
gradient are evaluated with autograd on CUDA when available (or CPU).
This adds the structural D-SSIM signal without making PyTorch mandatory.

The returned gradient is d(loss)/d(rendered RGB), averaged over all pixels
and channels, ready to chain through the existing analytic rasteriser pass.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


def _numpy_l1(pred: np.ndarray, target: np.ndarray) -> Tuple[float, np.ndarray]:
    diff = np.asarray(pred, np.float32) - np.asarray(target, np.float32)
    grad = np.sign(diff) / max(1, diff.size)
    return float(np.abs(diff).mean()), grad.astype(np.float32)


def resolve_device(requested: str = "auto") -> str:
    """Choose an available Torch device without making CUDA a requirement."""
    try:
        import torch
    except ImportError:
        return "numpy"
    if requested == "numpy":
        return "numpy"
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        return "cpu"
    if requested not in ("cpu", "cuda"):
        raise ValueError("device must be 'auto', 'cpu', 'cuda' or 'numpy'")
    return requested


def image_loss_gradient(pred: np.ndarray, target: np.ndarray, *,
                        structural_weight: float = 0.20,
                        device: str = "auto") -> Tuple[float, np.ndarray]:
    """Return blended L1 + D-SSIM loss and gradient with respect to RGB render.

    If PyTorch is absent, a deterministic NumPy L1 fallback is used. The
    fallback is deliberately explicit: callers can run the same pipeline
    without a GPU or an additional dependency.
    """
    if not 0.0 <= structural_weight <= 1.0:
        raise ValueError("structural_weight must be between 0 and 1")
    p = np.asarray(pred, dtype=np.float32)
    t = np.asarray(target, dtype=np.float32)
    if p.shape != t.shape or p.ndim != 3 or p.shape[2] != 3:
        raise ValueError("pred and target must have matching H×W×3 RGB shapes")
    if not np.isfinite(p).all() or not np.isfinite(t).all():
        raise ValueError("pred and target must contain only finite values")
    if structural_weight == 0:
        return _numpy_l1(p, t)

    selected = resolve_device(device)
    if selected == "numpy":
        return _numpy_l1(p, t)

    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        return _numpy_l1(p, t)

    dev = torch.device(selected)
    # One channel-wise Gaussian window; reflect padding avoids dark borders.
    coords = torch.arange(11, dtype=torch.float32, device=dev) - 5.0
    g = torch.exp(-(coords * coords) / (2.0 * 1.5 * 1.5))
    g = g / g.sum()
    kernel2d = torch.outer(g, g)
    kernel = kernel2d.expand(3, 1, 11, 11).contiguous()

    x = torch.as_tensor(p, dtype=torch.float32, device=dev).permute(2, 0, 1).unsqueeze(0).detach()
    y = torch.as_tensor(t, dtype=torch.float32, device=dev).permute(2, 0, 1).unsqueeze(0)
    x.requires_grad_(True)

    def blur(a):
        return F.conv2d(F.pad(a, (5, 5, 5, 5), mode="reflect"), kernel, groups=3)

    mu_x, mu_y = blur(x), blur(y)
    ex2, ey2, exy = blur(x * x), blur(y * y), blur(x * y)
    vx = torch.clamp(ex2 - mu_x * mu_x, min=0.0)
    vy = torch.clamp(ey2 - mu_y * mu_y, min=0.0)
    cov = exy - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (vx + vy + c2) + 1e-12
    )
    l1 = torch.mean(torch.abs(x - y))
    dssim = 0.5 * (1.0 - torch.mean(ssim))
    objective = (1.0 - structural_weight) * l1 + structural_weight * dssim
    objective.backward()
    grad = x.grad.detach().squeeze(0).permute(1, 2, 0).cpu().numpy()
    return float(objective.detach().cpu()), grad.astype(np.float32, copy=False)


def backend_info(requested: str = "auto") -> dict:
    """Small diagnostic record for logs and reproducible run reports."""
    selected = resolve_device(requested)
    if selected == "numpy":
        return {"loss_backend": "numpy-l1", "loss_device": "cpu", "structural_loss": False}
    return {"loss_backend": "torch-l1+dssim", "loss_device": selected, "structural_loss": True}
