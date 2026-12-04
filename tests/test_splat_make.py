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
        res = score(scene, {"ours": td + "/ours.ply"}, width=320)
        print(res)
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
        pix, al, _, sid = _fragments(s, K, R, t, w, h)
        return (_composite(pix, al, s.colour[sid], h * w, 0.2)[0] * Wt).sum()
    s = Splats(sp)
    pix, al, dpdm, sid = _fragments(s, K, R, t, w, h); col = s.colour[sid]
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
