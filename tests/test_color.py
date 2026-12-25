"""Exposure / white-balance evening between photos."""
import sys, tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sfm import IncrementalSfM, export_colmap  # noqa: E402
from src.color import estimate_color_correction, apply_correction  # noqa: E402
from tests.synthetic_scene import make_scene  # noqa: E402


def test_exposure_and_white_balance_are_evened_out():
    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as td:
        paths, gt, _ = make_scene(td + "/i", n=20)
        originals = [cv2.imread(p) for p in paths]
        gains = rng.uniform(0.75, 1.25, (len(paths), 3))      # per photo, BGR
        offs = rng.uniform(-12, 12, (len(paths), 3))
        for p, img, g, o in zip(paths, originals, gains, offs):
            cv2.imwrite(p, np.clip(img * g + o, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
        rec = IncrementalSfM(max_features=4000, affine=False).run(paths)
        corr, info = estimate_color_correction(rec)
        print(info)
        assert info["applied"]
        assert info["colour_error_after"] < 0.4 * info["colour_error_before"]
        # corrected photos differ from the untouched renders only by ONE shared
        # colour transform (the gauge): fit it on all photos, then check each
        diffs_before, X, Y = [], [], []
        for v in rec.registered_views:
            mod = cv2.imread(paths[v.id]).astype(np.float64)
            fixed = apply_correction(mod.astype(np.uint8), corr[v.id]).astype(np.float64)
            m = (originals[v.id] > 40).all(2) & (originals[v.id] < 215).all(2)
            X.append(fixed[m][::50]); Y.append(originals[v.id][m][::50].astype(np.float64))
            diffs_before.append(np.abs(mod[m] - originals[v.id][m]).mean())
        Xa, Ya = np.concatenate(X), np.concatenate(Y)
        fit = [np.polyfit(Xa[:, c], Ya[:, c], 1) for c in range(3)]
        after = []
        for x, y in zip(X, Y):
            pred = np.stack([np.polyval(fit[c], x[:, c]) for c in range(3)], 1)
            after.append(np.abs(pred - y).mean())
        print(f"per-photo colour error before {np.mean(diffs_before):.1f}, after {np.mean(after):.1f}")
        assert np.mean(after) < 0.25 * np.mean(diffs_before)
        out = export_colmap(rec, td + "/out", color_correction=corr)
        assert out["images"] == len(rec.registered_views)


def test_black_stays_black_when_the_object_is_one_plain_colour():
    """A flash-lit object in a dark room: noisy, nearly one colour. Matching it must not lift the
    photo's blacks into a grey fog."""
    from types import SimpleNamespace as NS
    rng = np.random.default_rng(3)
    n, m = 20, 1500
    base = rng.normal(150, 9, m)[:, None] * np.array([1.0, 0.95, 0.88])      # nearly one colour
    light = np.linspace(0.6, 1.4, n)
    views, tracks = [], []
    for v in range(n):
        views.append(NS(id=v, registered=True,
                        colors=np.clip(base * light[v] + rng.normal(0, 14, (m, 3)), 0, 255).astype(np.uint8)))
    for k in range(m):
        tracks.append(NS(obs={int(v): k for v in rng.choice(n, 5, replace=False)}))
    corr, info = estimate_color_correction(NS(registered_views=views, views=views, points=tracks))
    assert info["applied"]
    black = np.zeros((4, 4, 3), np.uint8)
    assert max(apply_correction(black, corr[v]).max() for v in range(n)) <= 15
    seen = np.array([(views[v].colors.mean(0) * corr[v][0] + corr[v][1]).mean() for v in range(n)])
    raw = np.array([views[v].colors.mean() for v in range(n)])
    assert np.ptp(seen) < 0.2 * np.ptp(raw)                                  # and the brightness is evened out
