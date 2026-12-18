"""Shot-angle placement on a synthetic car-like object (two boxes) seen from known angles."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.shot_angles import Cam, build_from_angles, carve, place  # noqa: E402

BOXES = [((-2.0, -0.9, 0.0), (2.0, 0.9, 0.7)),      # body
         ((-0.6, -0.7, 0.7), (1.2, 0.7, 1.2))]      # cabin, set back: front and rear differ


def _corners(lo, hi):
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def _silhouette(th, el=8.0, w=400, h=260):
    c = Cam(th, el, 40.0, 0.0, 0.0, 8.0 * w, w, h)
    allc = np.vstack([_corners(*b) for b in BOXES])
    d, r, u = c.basis(); pr, pu = allc @ r, allc @ u
    s = 0.7 * min(w / np.ptp(pr), h / np.ptp(pu))
    c.D = c.f / s; c.a = (pr.max() + pr.min()) / 2; c.b = (pu.max() + pu.min()) / 2
    m = np.zeros((h, w), np.uint8)
    for b in BOXES:
        uu, vv, _ = c.project(_corners(*b))
        hull = cv2.convexHull(np.stack([uu, vv], 1).astype(np.float32)).astype(np.int32)
        cv2.fillConvexPoly(m, hull, 255)
    return m


def _write(tmp, angles):
    rng = np.random.default_rng(0)
    paths = []
    for k, a in enumerate(angles):
        m = _silhouette(a)
        rgb = rng.integers(40, 220, (m.shape[0], m.shape[1], 3), dtype=np.uint8)
        p = tmp / f"shot_{k}.png"
        cv2.imwrite(str(p), np.dstack([rgb, m]))
        paths.append(str(p))
    return paths


def test_carve_forgives_one_bad_outline():
    angles = [0, 45, 90, 135, 180, 225]
    masks = [_silhouette(a) > 0 for a in angles]
    cams, lo, hi = place(masks, angles, rounds=1, symmetric=False)
    bad = [m.copy() for m in masks]
    ys = np.nonzero(bad[4].any(1))[0]
    bad[4][: ys.min() + (ys.max() - ys.min()) // 2] = False          # top half of one cut-out lost
    strict, _, _ = carve(cams, bad, lo, hi, 50, miss=0)
    kind, _, _ = carve(cams, bad, lo, hi, 50, miss=1)
    full, _, _ = carve(cams, masks, lo, hi, 50, miss=0)
    assert strict.sum() < 0.8 * full.sum()
    assert kind.sum() >= 0.95 * full.sum()


def test_build_places_cameras_near_true_angles(tmp_path):
    true = [0, 45, 90, 140, 180]
    given = [0, 45, 90, 135, 180]                                    # one angle given 5° off
    paths = _write(tmp_path, true)
    b = build_from_angles(paths, given, str(tmp_path / "out"), detail=120)
    err = [abs((a - t + 180) % 360 - 180) for a, t in zip(b.angles, true)]
    assert max(err) <= 6, (b.angles, err)
    assert min(b.match) > 0.8, b.match
    out = Path(b.out)
    assert (out / "sparse" / "0").exists() or (out / "sparse").exists()
    assert b.mirrored >= 2                                           # 45, 90, 140 seen only on one side
    rep = json.loads((out / "shot_angles.json").read_text())
    assert rep["angles_given"] == given and len(rep["outline_match"]) == 5


def test_build_needs_cutouts(tmp_path):
    p = tmp_path / "plain.png"
    cv2.imwrite(str(p), np.full((100, 100, 3), 128, np.uint8))
    try:
        build_from_angles([str(p), str(p)], [0, 90], str(tmp_path / "o"))
    except ValueError as e:
        assert "cut" in str(e)
    else:
        raise AssertionError("expected a ValueError")


def test_leave_out_writes_masks_for_photo_and_its_mirror(tmp_path):
    angles = [0, 45, 90, 135, 180]
    paths = _write(tmp_path, angles)
    m = _silhouette(90) > 0
    ys, xs = np.nonzero(m)
    person = np.zeros_like(m)
    person[ys.min():ys.max(), xs.min():xs.min() + (xs.max() - xs.min()) // 4] = True   # left quarter of the side
    b = build_from_angles(paths, angles, str(tmp_path / "out"), detail=100, refine=False,
                          leave_out=[None, None, person, None, None])
    out = Path(b.out)
    keep = cv2.imread(str(out / "masks" / "02_shot_2.png"), cv2.IMREAD_GRAYSCALE)
    assert keep is not None and keep.shape == m.shape
    assert (keep[person] == 0).all() and (keep[~person] == 255).all()
    mir = cv2.imread(str(out / "masks" / "mirror_02_shot_2.png"), cv2.IMREAD_GRAYSCALE)
    assert mir is not None and (mir == keep[:, ::-1]).all()            # the mirrored photo is flipped
    assert not (out / "masks" / "00_shot_0.png").exists()
    assert json.loads((out / "shot_angles.json").read_text())["photos_with_parts_left_out"] == 1


def test_shapes_mask_box_and_lasso():
    from src.photo_boxes import shapes_mask
    assert shapes_mask([], (50, 40)) is None
    m = shapes_mask([(5, 5, 15, 25), [(30, 5), (45, 5), (45, 30)]], (50, 40))
    assert m.shape == (40, 50) and m[10, 10] and m[8, 42] and not m[35, 2]


def test_keep_whole_photos_swaps_cutouts_for_the_whole_photos(tmp_path):
    from src.shot_angles import keep_whole_photos
    from src.complete import _alpha_masks, load_model
    angles = [0, 45, 90, 135, 180]
    cuts = _write(tmp_path, angles)
    wholes = []
    for k, c in enumerate(cuts):                     # the "whole photos": the same pixels, a background added
        im = cv2.imread(c, cv2.IMREAD_UNCHANGED)
        rgb = im[..., :3].copy(); rgb[im[..., 3] == 0] = (10, 200, 30)
        p = tmp_path / f"whole_{k}.png"; cv2.imwrite(str(p), rgb); wholes.append(str(p))
    out = tmp_path / "colmap"
    build_from_angles(cuts, angles, str(out), symmetric=True, refine=False, detail=120)
    assert keep_whole_photos(str(out), wholes) == len(cuts)
    names = sorted(x.name for x in (out / "images").iterdir())
    for i in range(len(cuts)):
        n = f"{i:02d}_shot_{i}.png"
        im = cv2.imread(str(out / "images" / n), cv2.IMREAD_UNCHANGED)
        assert im.ndim == 3 and im.shape[2] == 3                       # whole, nothing see-through
        assert (im == (10, 200, 30)).all(-1).mean() > 0.1             # the background is still there
        m = cv2.imread(str(out / "masks" / n), cv2.IMREAD_GRAYSCALE) > 127
        sil = _silhouette(angles[i]) > 0
        assert (m & sil).sum() / (m | sil).sum() > 0.9              # the mask is the object
    mir = [n for n in names if n.startswith("mirror_")]
    assert mir and all((out / "masks" / n).exists() for n in mir)
    root, views, _, _ = load_model(str(out))
    assert _alpha_masks(root, views) is not None                    # the object is still known downstream
    assert json.loads((out / "shot_angles.json").read_text())["whole_photos"] == len(cuts)


def _painted(th, flip=False, lens=8.0, dist=40.0, w=400, h=260):
    """A two-box car with a yellow front, a red rear and a blue side, drawn by the painter's rule."""
    m = np.zeros((h, w, 4), np.uint8)
    c = Cam(th, 8.0, dist, 0.0, 0.4, lens * w, w, h)
    R, t = c.Rt(); C = -R.T @ t
    red, yellow, blue, grey = (40, 40, 220), (40, 220, 240), (200, 90, 30), (150, 150, 150)
    faces = []
    for lo, hi in BOXES:
        P = _corners(lo, hi)
        for ax in range(3):
            for s, v in ((-1, lo[ax]), (1, hi[ax])):
                q = P[P[:, ax] == v]; n = np.zeros(3); n[ax] = s
                if (C - q.mean(0)) @ n <= 0:
                    continue
                col = (yellow if s > 0 else red) if ax == 0 else (blue if ax == 1 else grey)
                faces.append((np.linalg.norm(C - q.mean(0)), q, col))
    for _, q, col in sorted(faces, key=lambda f: -f[0]):
        u, v, _ = c.project(q)
        cv2.fillConvexPoly(m, cv2.convexHull(np.stack([u, v], 1).astype(np.float32)).astype(np.int32), (*col, 255))
    return m


def test_surface_faces_outward():
    from src.shot_angles import surface
    angles = [0, 45, 90, 135, 180, 225, 270, 315]
    cams = [Cam(a, 8.0, 40.0, 0.0, 0.4, 3200.0, 400, 260) for a in angles]
    masks = [_painted(a)[..., 3] > 0 for a in angles]
    V, N, _ = surface(cams, masks, np.array([-3.0, -2, -1]), np.array([3.0, 2, 2]), n=90, keep=5000)
    assert ((V - V.mean(0)) * N).sum(1).mean() > 0


def test_side_gets_the_colour_of_the_side(tmp_path):
    angles = [0, 45, 90, 135, 180]
    paths = []
    for k, a in enumerate(angles):
        paths.append(str(tmp_path / f"s{k}.png")); cv2.imwrite(paths[-1], _painted(a, lens=1.0 * 8))
    b = build_from_angles(paths, angles, str(tmp_path / "out"), detail=120)
    from src.complete import load_model
    _, _, P, col = load_model(b.out)
    side = (P[:, 1] > 0.85 * P[:, 1].max()) & (np.abs(P[:, 0]) < 0.4 * np.ptp(P[:, 0]) / 2)
    assert side.sum() > 20
    blue = (col[side][:, 2] > 150) & (col[side][:, 0] < 90)                    # RGB
    assert blue.mean() > 0.8, col[side].mean(0)


def test_colours_tell_which_way_it_turned():
    from src.shot_angles import colours_agree, surface
    angles = [0, 45, 135, 180, 225, 315]
    ims = [_painted(a) for a in angles]; masks = [i[..., 3] > 0 for i in ims]
    score = []
    for sign in (1, -1):
        cams = [Cam(sign * a, 8.0, 40.0, 0.0, 0.4, 3200.0, 400, 260) for a in angles]
        V, N, _ = surface(cams, masks, np.array([-3.5, -3, -1]), np.array([3.5, 3, 2.5]), n=90, keep=8000)
        score.append(colours_agree(cams, ims, masks, V, N))
    assert score[0] >= score[1], score
