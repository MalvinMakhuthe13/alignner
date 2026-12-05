"""Splat maker: COLMAP folder in, splats out, scored on held-out photos."""
import subprocess, sys, tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.sfm import IncrementalSfM, export_colmap  # noqa: E402
from src.dense import densify  # noqa: E402
from src.splat_make import load_colmap, make_splats, split_views, write_splat_ply  # noqa: E402
from src.splat_eval import load_splats, render, score  # noqa: E402
from tests.synthetic_scene import make_scene  # noqa: E402



def test_colour_observations_stream_one_photo_at_a_time(tmp_path):
    import cv2
    from src.splat_make import Scene, _iter_visible_colour_samples

    h = w = 64
    K = np.array([[40.0, 0, 32], [0, 40.0, 32], [0, 0, 1]])
    image_paths = []
    for i in range(2):
        img = np.full((h, w, 3), 70 + 40 * i, np.uint8)
        path = tmp_path / f"view_{i}.jpg"
        assert cv2.imwrite(str(path), img)
        image_paths.append(str(path))

    xy = np.linspace(-0.6, 0.6, 10)
    xx, yy = np.meshgrid(xy, xy)
    points = np.c_[xx.ravel(), yy.ravel(), np.full(xx.size, 3.0)]
    normals = np.tile([0.0, 0.0, -1.0], (len(points), 1))
    scene = Scene(
        names=["view_0.jpg", "view_1.jpg"], paths=image_paths,
        K=[K.copy(), K.copy()], R=[np.eye(3), np.eye(3)],
        t=[np.zeros(3), np.zeros(3)], size=[(w, h), (w, h)],
        xyz=points, rgb=np.full((len(points), 3), 128, np.uint8),
    )

    samples = _iter_visible_colour_samples(
        scene, points, normals, np.full(len(points), 0.1), [0, 1],
        max_side=64, map_side=64,
    )
    first = next(samples)
    assert first[0] == 0 and len(first[1]) > 0
    assert first[2].shape == (len(first[1]), 3)
    assert first[3].shape == (len(first[1]),)
    second = next(samples)
    assert second[0] == 1 and len(second[1]) > 0
    assert next(samples, None) is None



def test_cpu_colour_fusion_balances_per_photo_exposure(tmp_path):
    import cv2
    from src.splat_make import Scene, make_splats, SH_C0

    h = w = 64
    K = np.array([[40.0, 0, 32], [0, 40.0, 32], [0, 0, 1]])
    image_paths = []
    for i, level in enumerate((80, 100, 160)):
        path = tmp_path / f"exposure_{i}.jpg"
        assert cv2.imwrite(str(path), np.full((h, w, 3), level, np.uint8))
        image_paths.append(str(path))

    xy = np.linspace(-0.6, 0.6, 10)
    xx, yy = np.meshgrid(xy, xy)
    points = np.c_[xx.ravel(), yy.ravel(), np.full(xx.size, 3.0)]
    scene = Scene(
        names=[f"exposure_{i}.jpg" for i in range(3)], paths=image_paths,
        K=[K.copy() for _ in range(3)], R=[np.eye(3) for _ in range(3)],
        t=[np.zeros(3) for _ in range(3)], size=[(w, h) for _ in range(3)],
        xyz=points, rgb=np.full((len(points), 3), 128, np.uint8),
    )

    balanced = make_splats(scene, [0, 1, 2], snap=False, exposure_balance=True)
    unbalanced = make_splats(scene, [0, 1, 2], snap=False, exposure_balance=False)
    balanced_rgb = (SH_C0 * balanced["f_dc"] + 0.5) * 255
    unbalanced_rgb = (SH_C0 * unbalanced["f_dc"] + 0.5) * 255
    balanced_level = float(np.median(balanced_rgb))
    unbalanced_level = float(np.median(unbalanced_rgb))
    assert abs(balanced_level - 113.3) < 8, balanced_level
    assert balanced_level > unbalanced_level + 8, (balanced_level, unbalanced_level)



def test_held_out_split_keeps_training_photo_for_single_image():
    from src.splat_make import split_views
    assert split_views(1) == ([0], [])
    assert split_views(0) == ([], [])



def test_score_rejects_capture_without_held_out_views():
    from types import SimpleNamespace
    from src.splat_eval import score
    scene = SimpleNamespace(names=["only_photo.jpg"])
    with pytest.raises(ValueError, match="Held-out scoring needs at least one photo"):
        score(scene, {}, every=8)


def test_render_single_splat_lands_where_expected():
    # one red splat straight ahead of a camera at the origin → red centre pixel
    sp = {"xyz": np.array([[0.0, 0.0, 5.0]]), "scale": np.full((1, 3), 0.05), "rot": np.array([[1.0, 0, 0, 0]]),
          "alpha": np.array([0.99]), "sh": np.array([[[(1 - 0.5) / 0.2820948, (0 - 0.5) / 0.2820948, (0 - 0.5) / 0.2820948]]], np.float32)}
    K = np.array([[100.0, 0, 32], [0, 100.0, 24], [0, 0, 1]])
    img = render(sp, K, np.eye(3), np.zeros(3), 64, 48)
    assert img[24, 32, 0] > 0.9 and img[24, 32, 1] < 0.1
    assert img[0, 0].sum() == 0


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
        cloud = densify(rec, max_side=700, step=2, voxels_across=500, refine=False)
        write_ply(td + "/colmap/dense_points.ply", cloud)
        sp, info = splats_from_export(td + "/colmap")
        assert info["source"] == "dense cloud" and info["points"] == len(cloud)
        assert info["splats"] > 0.8 * len(cloud) and info["test"] == 2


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
