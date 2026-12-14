"""Mask the main object once (a box on one photo) → found in every photo from the 3D
model, cut-outs keep the lens data, and the export carries the transparency."""
import copy
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.sfm import IncrementalSfM, export_colmap  # noqa: E402
from src.dense import densify  # noqa: E402
from src.masking import views_of, masks_from_3d, write_cutouts, grabcut_box  # noqa: E402
from tests.synthetic_scene import make_scene  # noqa: E402


def test_box_on_one_photo_masks_the_object_everywhere_and_exports_cutouts():
    with tempfile.TemporaryDirectory() as td:
        paths, _, _ = make_scene(td + "/img", n=12)
        rec = IncrementalSfM(max_features=4000, focal_px=1100.0, affine=False).run(paths)
        dense = densify(rec, max_side=640, voxels_across=400, refine=False)
        vs = views_of(rec)
        # the object stands in the middle of the synthetic photos
        w, h = vs.size[0]
        box = (0.3 * w, 0.2 * h, 0.7 * w, 0.75 * h)
        masks, obj = masks_from_3d(vs, dense.points.astype(np.float64), 0, box, return_points=True)
        shares = [m.mean() for m in masks.values()]
        assert len(masks) == len(vs.paths) and min(shares) > 0.01
        assert max(shares) < 0.6                        # not the whole photo (ground excluded)
        cut = write_cutouts(masks, td + "/cut")
        im = cv2.imread(next(iter(cut.values())), cv2.IMREAD_UNCHANGED)
        assert im.shape[2] == 4 and (im[:, :, 3] == 0).mean() > 0.3
        rec2 = copy.deepcopy(rec)
        for v in rec2.views:
            v.path = cut.get(v.path, v.path)
        export_colmap(rec2, td + "/out")
        exp = sorted((Path(td) / "out" / "images").iterdir())
        e = cv2.imread(str(exp[0]), cv2.IMREAD_UNCHANGED)
        assert e.ndim == 3 and e.shape[2] == 4 and (e[:, :, 3] == 0).any()


def test_grabcut_box_cuts_inside_the_box():
    img = np.full((200, 200, 3), 40, np.uint8)
    cv2.circle(img, (100, 100), 45, (40, 200, 230), -1)
    m = grabcut_box(img, (40, 40, 160, 160))
    assert m[100, 100] == 1 and m[10, 10] == 0 and 0.12 < m.mean() < 0.25


def test_grabcut_poly_keeps_only_what_is_inside_the_lasso():
    from src.masking import grabcut_poly, grabcut_shape, is_lasso
    img = np.full((200, 200, 3), 40, np.uint8)
    cv2.circle(img, (100, 100), 45, (40, 200, 230), -1)
    poly = [(50, 50), (120, 50), (120, 150), (50, 150)]      # cuts the circle in half
    m = grabcut_poly(img, poly)
    assert m[100, 80] == 1 and m[100, 140] == 0 and m[10, 10] == 0
    assert is_lasso(poly) and not is_lasso((1, 2, 3, 4))
    m2 = grabcut_shape(img, [(x * 2, y * 2) for x, y in poly], 0.5)
    assert (m2 == m).mean() > 0.98
