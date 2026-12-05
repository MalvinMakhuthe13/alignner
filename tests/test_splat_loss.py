"""Tests for the optional hybrid L1 + D-SSIM image loss."""
import numpy as np
import pytest

from src.splat_loss import image_loss_gradient, resolve_device


def test_l1_gradient_matches_mean_absolute_error():
    target = np.zeros((16, 20, 3), np.float32)
    pred = np.full_like(target, 0.25)
    loss, grad = image_loss_gradient(pred, target, structural_weight=0, device="numpy")
    assert loss == pytest.approx(0.25)
    assert grad.shape == pred.shape
    assert np.allclose(grad, 1.0 / pred.size)


def test_structural_loss_is_finite_and_zero_for_identical_images():
    rng = np.random.default_rng(4)
    image = rng.random((32, 40, 3), dtype=np.float32)
    loss, grad = image_loss_gradient(image, image.copy(), structural_weight=0.2, device="cpu")
    assert np.isfinite(loss)
    assert loss < 1e-5
    assert grad.shape == image.shape
    assert np.isfinite(grad).all()


def test_structural_loss_detects_edge_blurring():
    image = np.zeros((32, 32, 3), np.float32)
    image[:, 16:] = 1.0
    blurred = image.copy()
    blurred[:, 15:17] = 0.5
    l1, _ = image_loss_gradient(blurred, image, structural_weight=0, device="numpy")
    structural, grad = image_loss_gradient(blurred, image, structural_weight=0.35, device="cpu")
    assert structural > 0
    assert np.isfinite(grad).all()
    assert grad.shape == image.shape
    assert resolve_device("auto") in ("cpu", "cuda", "numpy")


def test_invalid_shapes_and_weights_are_rejected():
    with pytest.raises(ValueError):
        image_loss_gradient(np.zeros((4, 4, 3)), np.zeros((4, 4)), structural_weight=0.2)
    with pytest.raises(ValueError):
        image_loss_gradient(np.zeros((4, 4, 3)), np.zeros((4, 4, 3)), structural_weight=1.1)
