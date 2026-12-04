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
