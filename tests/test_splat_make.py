"""Splat maker: COLMAP folder in, splats out, scored on held-out photos."""
import subprocess, sys, tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.sfm import IncrementalSfM, export_colmap  # noqa: E402
from src.dense import densify  # noqa: E402
from src.splat_make import load_colmap, make_splats, split_views, write_splat_ply  # noqa: E402
from src.splat_eval import load_splats, render, score  # noqa: E402
from tests.synthetic_scene import make_scene  # noqa: E402


def test_render_single_splat_lands_where_expected():
    # one red splat straight ahead of a camera at the origin → red centre pixel
    sp = {"xyz": np.array([[0.0, 0.0, 5.0]]), "scale": np.full((1, 3), 0.05), "rot": np.array([[1.0, 0, 0, 0]]),
          "alpha": np.array([0.99]), "sh": np.array([[[(1 - 0.5) / 0.2820948, (0 - 0.5) / 0.2820948, (0 - 0.5) / 0.2820948]]], np.float32)}
    K = np.array([[100.0, 0, 32], [0, 100.0, 24], [0, 0, 1]])
    img = render(sp, K, np.eye(3), np.zeros(3), 64, 48)
    assert img[24, 32, 0] > 0.9 and img[24, 32, 1] < 0.1
    assert img[0, 0].sum() == 0



def test_surface_splat_frames_follow_anisotropic_local_neighbourhoods():
    from scipy.spatial import cKDTree
    from src.splat_make import _surface_frames

    x, y = np.meshgrid(np.linspace(-2.0, 2.0, 60), np.linspace(-0.5, 0.5, 30))
    P = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    N = np.tile(np.array([0.0, 0.0, 1.0]), (len(P), 1))
    distances, indices = cKDTree(P).query(P, k=9)
    spacing = np.median(distances[:, 1:], axis=1)
    t1, t2, scale = _surface_frames(P, N, indices[:, 1:], spacing, 0.65, 0.2)

    assert np.median(scale[:, 0] / scale[:, 1]) > 1.2
    assert np.mean(np.abs(t1[:, 0])) > 0.8
    assert np.allclose(np.linalg.norm(t1, axis=1), 1.0, atol=1e-6)
    assert np.allclose(np.linalg.norm(t2, axis=1), 1.0, atol=1e-6)
    frames = np.stack([t1, t2, N], axis=2)
    assert np.allclose(np.linalg.det(frames), 1.0, atol=1e-5)
    assert np.all(scale[:, 2] < scale[:, 1])


def test_make_and_score_splats_from_colmap():
    with tempfile.TemporaryDirectory() as td:
        paths, _, _ = make_scene(td + "/img", n=16)
        rec = IncrementalSfM(max_features=4000, focal_px=1100.0).run(paths)
        cloud = densify(rec, max_side=700, step=2, voxels_across=500, refine=False)
        export_colmap(rec, td + "/colmap", extra_points=(cloud.points, cloud.colors))
        scene = load_colmap(td + "/colmap")
        train, test = split_views(len(scene.names))
        assert len(test) == 2 and len(train) == 14
        sp = make_splats(scene, train)
        assert "f_rest" not in sp
        # The streamed second pass must also retain per-view observations when
        # directional colour is explicitly requested for shot-angle captures.
        directional = make_splats(scene, train, view_colour=True)
        assert directional["f_rest"].shape == (len(directional["xyz"]), 24)
        assert np.isfinite(directional["f_rest"]).all()
        write_splat_ply(td + "/ours.ply", sp)
        loaded = load_splats(td + "/ours.ply")
        assert len(loaded["xyz"]) > 0.8 * len(cloud)
        score_dir = Path(td) / "score_report"
        res = score(scene, {"ours": td + "/ours.ply"}, width=320, save_dir=str(score_dir))
        print(res)
        assert len(res["ours"]["per_view"]) == len(test)
        assert all("image" in row and "psnr" in row and "ssim" in row for row in res["ours"]["per_view"])
        assert (score_dir / "score_report.json").exists()
        # baseline today (plain-colour areas still have no dense points): ~13 dB
        assert res["ours"]["psnr"] > 11.5
        out = subprocess.run([sys.executable, str(ROOT / "score_splats.py"), td + "/colmap", f"ours={td}/ours.ply",
                              "--width", "240"], capture_output=True, text=True)
        assert out.returncode == 0 and "ours" in out.stdout, out.stderr


def test_polish_gradients_match_finite_differences():
    from src.splat_polish import Splats, _fragments, _composite
    rng = np.random.default_rng(1); n = 6
    sp = {"xyz": np.c_[rng.uniform(-0.3, 0.3, (n, 2)), rng.uniform(4, 6, n)], "rot": np.tile([1.0, 0, 0, 0], (n, 1)),
          "scale": np.log(rng.uniform(0.05, 0.15, (n, 3))), "f_dc": rng.normal(0, 1, (n, 3)), "opacity": rng.normal(0, 1, n)}
    K = np.array([[60.0, 0, 16], [0, 60, 12], [0, 0, 1]]); R = np.eye(3); t = np.zeros(3); w, h = 32, 24
    Wt = rng.normal(0, 1, (h * w, 3))

    def loss(s):
        pix, al, _, sid = _fragments(s, K, R, t, w, h)[:4]
        return (_composite(pix, al, s.colour[sid], h * w, 0.2)[0] * Wt).sum()
    s = Splats(sp)
    pix, al, dpdm, sid, qx, qy, Jw = _fragments(s, K, R, t, w, h); col = s.colour[sid]
    _, T, wgt, after = _composite(pix, al, col, h * w, 0.2)
    g = Wt[pix]
    da = np.einsum("fc,fc->f", g, T[:, None] * col - after / (1 - al)[:, None])
    o = 1 / (1 + np.exp(-s.opa_logit[sid]))
    grads = {"colour": np.bincount(sid, weights=wgt * g[:, 0], minlength=n),
             "opa_logit": np.bincount(sid, weights=da * al * (1 - o), minlength=n),
             "size": np.bincount(sid, weights=da * al * dpdm, minlength=n)}
    for name, G in grads.items():
        arr = getattr(s, name); a = arr if arr.ndim == 1 else arr[:, 0]
        for j in range(n):
            old = a[j]; a[j] = old + 1e-5; lp = loss(s); a[j] = old - 1e-5; lm = loss(s); a[j] = old
            assert abs((lp - lm) / 2e-5 - G[j]) < 1e-4 * max(1, abs(G[j])), (name, j)
    # position: the sideways part (what one photo can tell) is exact to the
    # shape-change term, which is ignored as in 3DGS-style trainers
    gX = (da * al)[:, None] * (qx[:, None] * Jw[sid, 0] + qy[:, None] * Jw[sid, 1])
    for ax in (0, 1):
        G = np.bincount(sid, weights=gX[:, ax], minlength=n)
        for j in range(n):
            old = s.xyz[j, ax]; s.xyz[j, ax] = old + 1e-5; lp = loss(s); s.xyz[j, ax] = old - 1e-5; lm = loss(s)
            s.xyz[j, ax] = old
            assert abs((lp - lm) / 2e-5 - G[j]) < 0.05 * max(1, abs(G[j])), ("xyz", ax, j)
    # shape: stretching each surface axis and turning about the normal (exact)
    from src.splat_polish import shape_grads
    s.stretch[:] = rng.normal(0, 0.3, (n, 2)); s.spin[:] = rng.normal(0, 0.5, n); s.set_spin(np.arange(n))
    pix, al, dpdm, sid, qx, qy, Jw = _fragments(s, K, R, t, w, h); col = s.colour[sid]
    _, T, wgt, after = _composite(pix, al, col, h * w, 0.2)
    g = Wt[pix]
    da = np.einsum("fc,fc->f", g, T[:, None] * col - after / (1 - al)[:, None]) * al
    d0, d1, dsp = shape_grads(s, sid, qx, qy, Jw)
    for name, dd, get in (("stretch0", d0, lambda: s.stretch[:, 0]), ("stretch1", d1, lambda: s.stretch[:, 1]),
                          ("spin", dsp, lambda: s.spin)):
        G = np.bincount(sid, weights=da * dd, minlength=n)
        for j in range(n):
            a = get(); old = a[j]
            a[j] = old + 1e-6; s.set_spin(np.arange(n)); lp = loss(s)
            a[j] = old - 1e-6; s.set_spin(np.arange(n)); lm = loss(s)
            a[j] = old; s.set_spin(np.arange(n))
            assert abs((lp - lm) / 2e-6 - G[j]) < 1e-3 * max(1, abs(G[j])), (name, j)


def test_polish_improves_unseen_views():
    from src.splat_polish import polish
    with tempfile.TemporaryDirectory() as td:
        paths, _, _ = make_scene(td + "/img", n=16)
        rec = IncrementalSfM(max_features=4000, focal_px=1100.0).run(paths)
        cloud = densify(rec, max_side=700, step=2, voxels_across=500, refine=False)
        export_colmap(rec, td + "/colmap", extra_points=(cloud.points, cloud.colors))
        scene = load_colmap(td + "/colmap")
        train, _ = split_views(len(scene.names))
        sp = make_splats(scene, train)
        write_splat_ply(td + "/a.ply", sp)
        write_splat_ply(td + "/b.ply", polish(scene, sp, train, steps=40, width=240))
        res = score(scene, {"made": td + "/a.ply", "polished": td + "/b.ply"}, width=320)
        print(res)
        assert res["polished"]["psnr"] > res["made"]["psnr"] + 0.2


def test_splats_from_export_uses_dense_cloud_and_warns_when_thin():
    from src.dense import write_ply
    from src.splat_make import splats_from_export
    with tempfile.TemporaryDirectory() as td:
        paths, _, _ = make_scene(td + "/img", n=16)
        rec = IncrementalSfM(max_features=4000, focal_px=1100.0).run(paths)
        export_colmap(rec, td + "/colmap")
        sp, info = splats_from_export(td + "/colmap")
        assert info["source"] == "points3D" and "warning" in info          # sparse only: thin, and says so
        assert info["polish_steps"] == 0
        assert info["polish_status"] == "untrained geometry preview"
        cloud = densify(rec, max_side=700, step=2, voxels_across=500, refine=False)
        write_ply(td + "/colmap/dense_points.ply", cloud)
        sp, info = splats_from_export(td + "/colmap")
        assert info["source"] == "dense cloud" and info["points"] == len(cloud)
        assert info["dense_points"] == len(cloud)
        assert info["sparse_points"] == len(load_colmap(td + "/colmap").xyz)
        if len(cloud) < 50_000:
            assert "existing dense cloud was detected and used" in info["warning"]
            assert "Build the dense cloud" not in info["warning"]
        assert info["splats"] > 0.8 * len(cloud) and info["test"] == 2

        # Dense filtering can intentionally produce fewer points than COLMAP's
        # sparse tracks. The dense file must remain authoritative; comparing
        # raw counts silently chose the sparse cloud and made splats much worse.
        sparse_count = info["sparse_points"]
        dense_count = min(len(cloud), sparse_count - 1)
        assert dense_count >= 100, (len(cloud), sparse_count)
        class FilteredCloud:
            def __init__(self, points, colors):
                self.points, self.colors = points, colors
                self.normals = np.tile([0.0, 0.0, 1.0], (len(points), 1))
            def __len__(self):
                return len(self.points)
        filtered = FilteredCloud(cloud.points[:dense_count], cloud.colors[:dense_count])
        write_ply(td + "/colmap/dense_points.ply", filtered)
        _, filtered_info = splats_from_export(td + "/colmap")
        assert filtered_info["source"] == "dense cloud"
        assert filtered_info["points"] == dense_count
        assert filtered_info["dense_points"] == dense_count
        assert filtered_info["sparse_points"] == sparse_count


def test_surroundings_fill_the_frame():
    from src.splat_make import add_background
    with tempfile.TemporaryDirectory() as td:
        paths, _, _ = make_scene(td + "/img", n=16)
        rec = IncrementalSfM(max_features=4000, focal_px=1100.0).run(paths)
        cloud = densify(rec, max_side=700, step=2, voxels_across=500, refine=False)
        export_colmap(rec, td + "/colmap", extra_points=(cloud.points, cloud.colors))
        scene = load_colmap(td + "/colmap")
        train, _ = split_views(len(scene.names))
        sp = make_splats(scene, train)
        full, info = add_background(scene, sp, train)
        assert info["floor"] and info["added"] > 0
        write_splat_ply(td + "/a.ply", sp); write_splat_ply(td + "/b.ply", full)
        res = score(scene, {"object": td + "/a.ply", "scene": td + "/b.ply"}, width=320)
        print(res)
        assert res["scene"]["coverage"] > 0.97 > res["object"]["coverage"]
        assert res["scene"]["psnr"] > res["object"]["psnr"] + 2


def test_structure_gradient_is_exact():
    from src.splat_polish import ssim_and_grad
    r = np.random.default_rng(0)
    y = r.random((20, 20, 3)); x = np.clip(y + 0.1 * r.standard_normal(y.shape), 0, 1)
    _, g = ssim_and_grad(x, y)
    for _ in range(4):
        i = tuple(int(r.integers(0, s)) for s in x.shape); e = 1e-5
        xp = x.copy(); xp[i] += e; xm = x.copy(); xm[i] -= e
        num = (ssim_and_grad(xp, y)[0] - ssim_and_grad(xm, y)[0]) / (2 * e) * x.size
        assert abs(num - g[i]) < 1e-5 * max(1, abs(num))


def test_snap_flattens_noisy_plane():
    from src.splat_make import snap_to_surface
    r = np.random.default_rng(1)
    P = np.c_[r.random((4000, 2)), 0.01 * r.standard_normal(4000)]
    N = np.tile([0.0, 0, 1], (4000, 1))
    Q = snap_to_surface(P, N, np.full(4000, 0.02))
    assert np.std(Q[:, 2]) < 0.5 * np.std(P[:, 2])
    assert np.allclose(Q[:, :2], P[:, :2])


def test_text_colmap_export_loads_like_binary():
    """RealityScan / Metashape export COLMAP as text: it must load the same as binary."""
    import shutil, tempfile
    from src.splat_make import load_colmap
    with tempfile.TemporaryDirectory() as td:
        paths, _, _ = make_scene(td + "/img", n=10)
        rec = IncrementalSfM(max_features=2000, focal_px=1100.0, affine=False).run(paths)
        export_colmap(rec, td + "/colmap")
        a = load_colmap(td + "/colmap")
        shutil.copytree(td + "/colmap", td + "/text")
        for f in ("cameras.bin", "images.bin", "points3D.bin"):
            (Path(td) / "text" / "sparse" / "0" / f).unlink()
        b = load_colmap(td + "/text")
        assert a.names == b.names and len(a.xyz) == len(b.xyz)
        assert np.allclose(a.K, b.K) and np.allclose(a.R, b.R, atol=1e-9) and np.allclose(a.t, b.t, atol=1e-9)


def test_view_colour_keeps_each_photos_look():
    """A point seen red from one side and green from the other keeps both (shot-angle splats)."""
    from src.splat_make import _fit_view_colour, _sh2_basis, SH_C0
    P = np.zeros((3, 3)); P[:, 0] = [0.0, 0.1, -0.1]
    idx = np.arange(3)
    left, right = np.array([-5.0, 0, 5.0]), np.array([5.0, 0, 5.0])
    red = np.tile([220.0, 30, 30], (3, 1)); green = np.tile([30.0, 220, 30], (3, 1))
    cosv = np.full(3, 0.7)
    samples = [(idx, red, cosv, left, cosv), (idx, green, cosv, right, cosv)]
    colour, rest = _fit_view_colour(P, samples, (red + green) / 2)
    assert rest.shape == (3, 24)
    sh = np.transpose(rest.reshape(3, 3, 8), (0, 2, 1))
    for C, want in ((left, red), (right, green)):
        d = P - C; d /= np.linalg.norm(d, axis=1, keepdims=True)
        got = (colour / 255.0 - 0.5) + np.einsum("nk,nkc->nc", _sh2_basis(d), sh)
        assert np.abs((got + 0.5) * 255 - want).max() < 15


def test_make_splats_rejects_missing_training_views_and_invalid_inputs():
    from types import SimpleNamespace
    rng = np.random.default_rng(7)
    scene = SimpleNamespace(xyz=rng.normal(size=(120, 3)), names=["photo.jpg"])

    import pytest
    with pytest.raises(ValueError, match="No training views"):
        make_splats(scene, [])
    with pytest.raises(ValueError, match="outside the exported image range"):
        make_splats(scene, [1])
    with pytest.raises(ValueError, match="Neighbour count"):
        make_splats(scene, [0], k=1)

    scene.xyz[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite coordinates"):
        make_splats(scene, [0])


def test_make_splats_rejects_malformed_geometry_and_camera_calibration(tmp_path):
    import pytest
    from types import SimpleNamespace

    with pytest.raises(ValueError, match="N×3"):
        make_splats(SimpleNamespace(xyz=np.zeros((120, 2)), names=["photo.jpg"]), [0])
    points = np.random.default_rng(12).normal(size=(120, 3))
    with pytest.raises(ValueError, match="smaller than the point count"):
        make_splats(SimpleNamespace(xyz=points, names=["photo.jpg"]), [0], k=120)

    scene = SimpleNamespace(
        xyz=points, names=["photo.jpg"], paths=[str(tmp_path / "missing.jpg")],
        size=[(640, 480)], R=[np.eye(2)], t=[np.zeros(3)],
        K=[np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])],
    )
    with pytest.raises(ValueError, match="invalid camera pose"):
        make_splats(scene, [0])


def test_make_splats_rejects_training_views_that_produce_no_usable_pixels(tmp_path):
    import pytest

    class Scene:
        xyz = np.random.default_rng(13).normal(size=(120, 3))
        names = ["missing.jpg"]
        paths = [str(tmp_path / "missing.jpg")]
        size = [(640, 480)]
        R = [np.eye(3)]
        t = [np.array([0.0, 0.0, 5.0])]
        K = [np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])]

        @staticmethod
        def centre(index):
            return np.array([0.0, 0.0, -5.0])

    with pytest.raises(ValueError, match="No usable pixels"):
        make_splats(Scene(), [0])


def test_gpu_backend_helpers_are_safe_in_cpu_only_installations():
    from src.splat_polish_gpu import _geometry_mask, _make_sh, gpu_status
    mask = _geometry_mask(5, None)
    np.testing.assert_array_equal(mask, np.ones(5, np.float32))
    dc = np.ones((2, 3), np.float32)
    rest = np.arange(48, dtype=np.float32).reshape(2, 24)
    sh = _make_sh({"xyz": np.zeros((2, 3), np.float32), "f_dc": dc, "f_rest": rest})
    assert sh.shape == (2, 4, 3)
    assert np.isfinite(sh).all()
    available, message = gpu_status()
    assert isinstance(available, bool) and isinstance(message, str) and message


def test_single_photo_is_kept_for_training_and_cannot_be_scored_as_held_out():
    import pytest
    from types import SimpleNamespace
    from src.splat_eval import score

    assert split_views(0) == ([], [])
    assert split_views(1) == ([0], [])
    assert split_views(3, every=1) == ([0, 1, 2], [])
    scene = SimpleNamespace(names=["only.jpg"])
    with pytest.raises(ValueError, match="No held-out photos"):
        score(scene, {}, width=320)


def test_empty_held_out_masks_are_skipped_not_reported_as_perfect_scores(monkeypatch):
    import pytest
    from types import SimpleNamespace
    from src import splat_eval

    image = np.zeros((32, 32, 3), np.uint8)
    scene = SimpleNamespace(
        names=[f"view_{i}.jpg" for i in range(16)],
        paths=[f"view_{i}.jpg" for i in range(16)],
        size=[(32, 32)] * 16,
        K=[np.array([[20., 0, 16], [0, 20., 16], [0, 0, 1.]])] * 16,
        R=[np.eye(3)] * 16,
        t=[np.zeros(3)] * 16,
    )
    monkeypatch.setattr(splat_eval, "load_splats", lambda _path: {"xyz": np.zeros((1, 3))})
    monkeypatch.setattr(splat_eval, "render", lambda _sp, _K, _R, _t, w, h, with_alpha=False:
                        (np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)))
    monkeypatch.setattr(splat_eval.cv2, "imread", lambda _path: image)
    monkeypatch.setattr(splat_eval, "export_keep", lambda _path, _size: np.zeros((32, 32), bool))
    with pytest.raises(ValueError, match="No held-out photos with valid evaluation masks"):
        splat_eval.score(scene, {"empty-mask": "unused.ply"}, width=32)


def test_score_counts_only_held_out_views_with_valid_masks(monkeypatch):
    from types import SimpleNamespace
    from src import splat_eval

    image = np.zeros((32, 32, 3), np.uint8)
    scene = SimpleNamespace(
        names=[f"view_{i}.jpg" for i in range(16)],
        paths=[f"view_{i}.jpg" for i in range(16)],
        size=[(32, 32)] * 16,
        K=[np.array([[20., 0, 16], [0, 20., 16], [0, 0, 1.]])] * 16,
        R=[np.eye(3)] * 16,
        t=[np.zeros(3)] * 16,
    )
    monkeypatch.setattr(splat_eval, "load_splats", lambda _path: {"xyz": np.zeros((1, 3))})
    monkeypatch.setattr(splat_eval, "render", lambda _sp, _K, _R, _t, w, h, with_alpha=False:
                        (np.zeros((h, w, 3), np.float32), np.ones((h, w), np.float32)))
    monkeypatch.setattr(splat_eval.cv2, "imread", lambda _path: image)
    monkeypatch.setattr(splat_eval, "export_keep", lambda path, _size:
                        np.zeros((32, 32), bool) if path == "view_0.jpg" else np.ones((32, 32), bool))
    result = splat_eval.score(scene, {"one": "unused.ply"}, width=32)["one"]
    assert result["views"] == 1
    assert result["held_out_candidates"] == 2
    assert result["skipped_views"] == 1
    assert result["per_view"][0]["skipped"] is True
    assert result["per_view"][1]["skipped"] is False


def test_exposure_balance_corrects_robust_per_channel_gain_and_ignores_tiny_overlap():
    from src.splat_make import _balance_exposure

    dark = np.full((100, 3), 100.0, np.float32)
    bright_reference = np.full((100, 3), 150.0, np.float32)
    corrected = _balance_exposure(dark, bright_reference)
    np.testing.assert_allclose(corrected, bright_reference, atol=1e-4)

    tiny = _balance_exposure(dark[:10], bright_reference[:10])
    np.testing.assert_allclose(tiny, dark[:10], atol=1e-4)


def test_exposure_balance_does_not_amplify_clipped_channels():
    from src.splat_make import _balance_exposure

    sample = np.full((100, 3), 250.0, np.float32)
    reference = np.full((100, 3), 150.0, np.float32)
    corrected = _balance_exposure(sample, reference)
    np.testing.assert_allclose(corrected, sample, atol=1e-4)


def test_splat_ply_export_rejects_corrupt_gaussians_and_normalises_quaternions(tmp_path):
    import pytest
    from src.splat_make import write_splat_ply

    base = {
        "xyz": np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]], np.float32),
        "normal": np.tile([0.0, 0.0, 1.0], (2, 1)).astype(np.float32),
        "f_dc": np.zeros((2, 3), np.float32),
        "opacity": np.zeros(2, np.float32),
        "scale": np.full((2, 3), -3.0, np.float32),
        "rot": np.tile([2.0, 0.0, 0.0, 0.0], (2, 1)).astype(np.float32),
    }
    path = tmp_path / "valid.ply"
    write_splat_ply(str(path), base)
    loaded = load_splats(str(path))
    np.testing.assert_allclose(np.linalg.norm(loaded["rot"], axis=1), 1.0, atol=1e-6)

    bad = {**base, "xyz": base["xyz"].copy()}
    bad["xyz"][0, 0] = np.nan
    with pytest.raises(ValueError, match="xyz contains non-finite"):
        write_splat_ply(str(tmp_path / "nan.ply"), bad)

    bad = {**base, "rot": np.zeros((2, 4), np.float32)}
    with pytest.raises(ValueError, match="quaternions must have non-zero"):
        write_splat_ply(str(tmp_path / "zero-rotation.ply"), bad)

    bad = {**base, "f_rest": np.zeros((2, 7), np.float32)}
    with pytest.raises(ValueError, match="f_rest must be an N"):
        write_splat_ply(str(tmp_path / "bad-sh.ply"), bad)
