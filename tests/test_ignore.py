"""Leaving things out: a presenter walking round the car, a passer-by, a logo."""
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import ignore  # noqa: E402
from src.dense import _keep_und, _plane_sweep, _pose  # noqa: E402
from src.sfm import IncrementalSfM, export_colmap  # noqa: E402
from src.splat_make import export_keep, load_colmap  # noqa: E402
from src.video import smart_frames  # noqa: E402
from tests.synthetic_scene import make_edited_video, make_scene  # noqa: E402


def _texture(h, w, seed):
    rng = np.random.default_rng(seed)
    t = cv2.resize(rng.integers(0, 255, (h // 8, w // 8, 3), dtype=np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(t, (0, 0), 1.2)


def _walker_video(path, w=640, h=360, fps=30):
    """60 frames: a textured 'person' (80x160) walks right across a room, 4 px a frame, while the
    camera pans;
    then a hard cut to another place for 30 frames. Returns the person's true boxes."""
    room, other, person = _texture(h, w + 240, 1), _texture(h, w + 240, 2), _texture(160, 80, 3)
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    truth = {}
    for k in range(90):
        if k < 60:
            fr = room[:, 2 * k:2 * k + w].copy()                      # the camera pans slowly
            x0, y0 = 120 + 4 * k, 150
            fr[y0:y0 + 160, x0:x0 + 80] = person
            truth[k] = (x0 / w, y0 / h, (x0 + 80) / w, (y0 + 160) / h)
        else:
            fr = other[:, 2 * (k - 60):2 * (k - 60) + w].copy()
        vw.write(fr)
    vw.release()
    return truth


def test_follows_someone_walking_through_the_shot_and_stops_at_the_cut():
    with tempfile.TemporaryDirectory() as td:
        vp = td + "/walk.mp4"
        truth = _walker_video(vp)
        tr = ignore.track_box(vp, truth[20], 20 / 30)
        assert tr
        ks = sorted(tr)
        assert ks[0] <= 4 and ks[-1] >= 54, (ks[0], ks[-1])          # the whole shot, both ways
        assert max(ks) < 60                                          # stops at the cut
        for k in ks:
            bx, gt = np.array(tr[k]), np.array(truth[k])
            assert np.abs(bx - gt).max() < 0.03, (k, bx, gt)          # within ~3 % of the frame


def test_removals_mark_the_kept_frames():
    with tempfile.TemporaryDirectory() as td:
        vp = td + "/walk.mp4"
        truth = _walker_video(vp)
        rems = [ignore.Removal(truth[30], 1.0)]
        vf = smart_frames(vp, td + "/frames", target=24, mode="orbit", removals=rems)
        assert vf.info["left_out"]["frames"] > 0
        hits = 0
        for p, k in zip(vf.paths, vf.picked):
            keep = ignore.load_keep(p)
            if k >= 60:
                assert keep is None                                  # after the cut: nothing to leave out
                continue
            assert keep is not None, k
            x0, y0, x1, y1 = truth[k]
            h, w = keep.shape
            cx, cy = int((x0 + x1) / 2 * w), int((y0 + y1) / 2 * h)
            assert not keep[cy, cx]                                  # the person is left out
            assert keep[10, 10] and keep[h - 10, w - 10]             # the room isn't
            hits += 1
        assert hits >= 10
        # a logo that never moves: the same spot on every frame, no following
        vf2 = smart_frames(vp, td + "/frames2", target=24, mode="orbit",
                           removals=[ignore.Removal((0.85, 0.02, 0.98, 0.12), 0.0, everywhere=True)])
        assert all(ignore.load_keep(p) is not None for p in vf2.paths)


def test_left_out_areas_are_skipped_by_align_dense_and_export():
    with tempfile.TemporaryDirectory() as td:
        paths, _, _ = make_scene(td + "/img", n=16)
        h, w = cv2.imread(paths[0]).shape[:2]
        # a 'person' standing in the left fifth of the first four photos
        for p in paths[:4]:
            ignore.save_mask(p, ignore.boxes_mask(w, h, [(0, 0, w // 5, h)]))
        sfm = IncrementalSfM(max_features=4000, focal_px=1100.0)
        f0 = sfm._features_one(paths[0])
        assert f0["pts"][:, 0].min() >= w // 5 - 1                   # no features where it's left out
        f9 = IncrementalSfM(max_features=4000, focal_px=1100.0)._features_one(paths[9])
        assert f9["pts"][:, 0].min() < w // 5                        # other photos keep theirs
        rec = sfm.run(paths)
        assert rec.stats()["registered"] >= 14
        # dense: no depth measured where it's left out
        v0 = next(v for v in rec.views if v.registered and v.path == paths[0])
        others = [v.id for v in rec.views if v.registered and v.id != v0.id][:4]
        r = _plane_sweep(rec, v0.id, others, 600, 2)
        assert r is not None
        Xw = r[0].astype(np.float64)
        c = rec.cameras[v0.camera_id]
        Rr, tr = _pose(v0)
        Xc = Xw @ Rr.T + tr
        u = c.f * Xc[:, 0] / Xc[:, 2] + c.cx
        assert u.min() >= w / 5 - 4, u.min()
        assert _keep_und(rec, others[-1], 0.5) is None or others[-1] in [v.id for v in rec.views if v.path in paths[:4]]
        # export: a masks folder Brush reads (black = ignore), matched by name
        export_colmap(rec, td + "/colmap")
        masks = sorted((Path(td) / "colmap" / "masks").glob("*.png"))
        assert len(masks) == sum(1 for v in rec.views if v.registered and v.path in paths[:4])
        scene = load_colmap(td + "/colmap")
        i0 = next(i for i, n in enumerate(scene.names) if Path(n).stem == Path(paths[0]).stem)
        k = export_keep(scene.paths[i0])
        assert k is not None and not k[:, : w // 6].any() and k[:, w // 4:].all()
        i9 = next(i for i, n in enumerate(scene.names) if Path(n).stem == Path(paths[9]).stem)
        assert export_keep(scene.paths[i9]) is None


def test_moved_frames_keep_their_masks():
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "a" / "f.jpg"; src.parent.mkdir()
        cv2.imwrite(str(src), np.zeros((40, 60, 3), np.uint8))
        ignore.save_mask(str(src), ignore.boxes_mask(60, 40, [(0, 0, 10, 40)]))
        dst = Path(td) / "b" / "f.jpg"; dst.parent.mkdir()
        ignore.move_with_mask(str(src), str(dst))
        k = ignore.load_keep(str(dst))
        assert k is not None and not k[:, :5].any() and k[:, 20:].all()
        assert ignore.load_keep(str(src)) is None
        r = ignore.Removal((0.1, 0.2, 0.3, 0.4), 1.5, everywhere=True)
        assert ignore.Removal.from_dict(r.to_dict()) == r


def test_thin_watermark_is_found_and_hidden():
    """A small '@handle' in thin text that stays put over every shot (TikTok style)."""
    with tempfile.TemporaryDirectory() as td:
        make_edited_video(td + "/a.mp4")
        cap = cv2.VideoCapture(td + "/a.mp4")
        fps = cap.get(cv2.CAP_PROP_FPS)
        vw, text = None, None
        while True:
            ok, f = cap.read()
            if not ok:
                break
            h, w = f.shape[:2]
            if vw is None:
                vw = cv2.VideoWriter(td + "/b.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                text = np.zeros((h, w), np.uint8)
                cv2.putText(text, "@rhino.fan", (w - 190, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2, cv2.LINE_AA)
            cv2.putText(f, "@rhino.fan", (w - 190, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            vw.write(f)
        vw.release()
        vf = smart_frames(td + "/b.mp4", td + "/frames", target=30, mode="footage")
        shares = []
        for p in vf.paths:
            im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
            a = im[:, :, 3] if im.ndim == 3 and im.shape[2] == 4 else np.full(im.shape[:2], 255, np.uint8)
            shares.append(float((a[text > 128] < 128).mean()))
        print(np.mean(shares))
        assert np.mean(shares) > 0.6                                 # most of the handle is hidden


def test_lasso_is_followed_and_keep_only_turns_the_mask_round():
    """A freehand outline moves with the person; 'keep only this' uses just its inside,
    'leave it out' skips just its inside (not the whole box round it)."""
    with tempfile.TemporaryDirectory() as td:
        vp = td + "/walk.mp4"
        truth = _walker_video(vp)
        x0, y0, x1, y1 = truth[30]
        # a triangle over the person's upper-left: its bounds are the person's top half
        xs = [x0, x1, x0]
        ys = [y0, y0, (y0 + y1) / 2]
        keep_r = ignore.Removal.from_lasso(xs, ys, 1.0, keep=True)
        out_r = ignore.Removal.from_lasso(xs, ys, 1.0)
        assert keep_r is not None and keep_r.keep and keep_r.poly
        assert ignore.Removal.from_dict(keep_r.to_dict()) == keep_r
        assert ignore.Removal.from_lasso([0.1, 0.1001, 0.1], [0.1, 0.1, 0.1001], 0.0) is None   # too small
        for rem, inside_kept in ((keep_r, True), (out_r, False)):
            vf = smart_frames(vp, td + f"/f{int(inside_kept)}", target=24, mode="orbit", removals=[rem])
            seen = 0
            for p, k in zip(vf.paths, vf.picked):
                keep = ignore.load_keep(p)
                if k >= 60:
                    assert keep is None                              # after the cut: not followed
                    continue
                assert keep is not None, k
                h, w = keep.shape
                a0, b0, a1, b1 = truth[k]
                px = lambda fx, fy: (int(fy * h), int(fx * w))      # noqa: E731
                inside = px(a0 + 0.25 * (a1 - a0), b0 + 0.12 * (b1 - b0))       # inside the triangle
                below = px(a0 + 0.5 * (a1 - a0), b0 + 0.85 * (b1 - b0))        # person, outside the outline
                corner = (10, 10)
                assert bool(keep[inside]) == inside_kept, (k, inside_kept)
                assert bool(keep[below]) != inside_kept, (k, inside_kept)
                assert bool(keep[corner]) != inside_kept, (k, inside_kept)
                seen += 1
            assert seen >= 10
