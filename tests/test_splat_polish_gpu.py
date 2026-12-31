"""Optional GPU 2DGS backend tests; CPU-only installations remain supported."""
import numpy as np
import pytest

from src.splat_polish_gpu import _geometry_mask, _make_sh, gpu_status


def test_geometry_mask_distinguishes_measured_and_fill_splats():
    np.testing.assert_array_equal(_geometry_mask(6, 4), np.array([1, 1, 1, 1, 0, 0], np.float32))
    np.testing.assert_array_equal(_geometry_mask(3, None), np.ones(3, np.float32))
    np.testing.assert_array_equal(_geometry_mask(3, 0), np.zeros(3, np.float32))


def test_make_sh_initializes_degree_one_coefficients_and_preserves_input_layout():
    n = 5
    dc = np.arange(n * 3, dtype=np.float32).reshape(n, 3)
    rest = np.arange(n * 24, dtype=np.float32).reshape(n, 24)
    sh = _make_sh({"xyz": np.zeros((n, 3), np.float32), "f_dc": dc, "f_rest": rest})
    assert sh.shape == (n, 4, 3)
    np.testing.assert_array_equal(sh[:, 0], dc)
    np.testing.assert_array_equal(sh[:, 1:], rest[:, :9].reshape(n, 3, 3).transpose(0, 2, 1))


def test_make_sh_without_rest_uses_zero_degree_one_terms():
    dc = np.ones((2, 3), np.float32)
    sh = _make_sh({"xyz": np.zeros((2, 3), np.float32), "f_dc": dc})
    assert sh.shape == (2, 4, 3)
    np.testing.assert_array_equal(sh[:, 0], dc)
    assert np.count_nonzero(sh[:, 1:]) == 0


def test_gpu_status_is_safe_without_cuda():
    available, message = gpu_status()
    assert isinstance(available, bool)
    assert isinstance(message, str) and message


def test_torch_ssim_loss_is_differentiable_when_torch_is_installed():
    torch = pytest.importorskip("torch")
    from src.splat_polish_gpu import _ssim_loss

    target = torch.rand((1, 24, 24, 3), dtype=torch.float32)
    pred = torch.nn.Parameter((target.detach() * 0.8 + 0.1).clone())
    loss = _ssim_loss(torch, pred, target)
    loss.backward()
    assert torch.isfinite(loss)
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()
    assert _ssim_loss(torch, target, target).item() < loss.item()


try:
    import torch as _torch
    _CUDA_AVAILABLE = _torch.cuda.is_available()
except Exception:  # noqa: BLE001
    _CUDA_AVAILABLE = False


@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="CUDA is not available")
def test_gpu_backend_runs_one_step_on_tiny_scene(tmp_path):
    import cv2
    from src.splat_polish_gpu import polish_gpu
    from src.splat_make import Scene

    tmp = tmp_path / "gpu_polish_test_image.jpg"
    cv2.imwrite(str(tmp), np.full((128, 128, 3), 127, np.uint8))
    scene = Scene(
        names=["view.jpg"], paths=[str(tmp)],
        K=[np.array([[80., 0, 64], [0, 80., 64], [0, 0, 1.]])],
        R=[np.eye(3)], t=[np.zeros(3)],
        size=[(128, 128)], xyz=np.array([[0., 0., 2.]], np.float32),
        rgb=np.array([[127, 127, 127]], np.uint8),
    )
    sp = {
        "xyz": np.array([[0., 0., 2.]], np.float32),
        "rot": np.array([[1., 0., 0., 0.]], np.float32),
        "scale": np.log(np.array([[0.1, 0.1, 0.005]], np.float32)),
        "opacity": np.array([2.0], np.float32),
        "f_dc": np.zeros((1, 3), np.float32),
    }
    out = polish_gpu(scene, sp, [0], steps=1, width=128)
    assert out["xyz"].shape == (1, 3)
    assert out["f_rest"].shape == (1, 9)
    assert np.isfinite(out["xyz"]).all()


def test_quaternion_normal_matches_rotated_surface_axis():
    from src.splat_polish_gpu import _quaternion_normals
    identity = np.array([[1.0, 0.0, 0.0, 0.0]], np.float32)
    np.testing.assert_allclose(_quaternion_normals(identity), [[0.0, 0.0, 1.0]], atol=1e-6)
    half = np.sqrt(0.5)
    rotate_x_90 = np.array([[half, half, 0.0, 0.0]], np.float32)
    np.testing.assert_allclose(_quaternion_normals(rotate_x_90), [[0.0, -1.0, 0.0]], atol=1e-6)
