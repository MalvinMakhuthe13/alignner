"""End-to-end SfM checks on a synthetic scene with known cameras."""
import sys, tempfile, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sfm import IncrementalSfM, export_colmap, read_colmap_bin, camera_center, project, View, TwoViewGeometry  # noqa: E402
from tests.synthetic_scene import make_scene, make_flyover  # noqa: E402


def umeyama(src, dst):
    """Similarity transform (s, R, t) minimising |s R src + t − dst|."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (xs ** 2).sum(1).mean()
    return s, R, mu_d - s * R @ mu_s


def run_case(n=24, k1=0.0, focal_hint=None):
    with tempfile.TemporaryDirectory() as td:
        paths, gt_centers, K = make_scene(td + "/imgs", n=n, k1=k1)
        t0 = time.time()
        sfm = IncrementalSfM(focal_px=focal_hint)
        rec = sfm.run(paths)
        dt = time.time() - t0
        st = rec.stats()
        reg = rec.registered_views
        est = np.array([camera_center(v) for v in reg])
        gt = gt_centers[[v.id for v in reg]]
        s, R, t = umeyama(est, gt)
        err = np.linalg.norm((s * est @ R.T + t) - gt, axis=1)
        out = export_colmap(rec, td + "/colmap")
        back = read_colmap_bin(td + "/colmap/sparse/0")
        return st, err, dt, out, back, rec


def test_orbit_recovers_cameras_and_points():
    st, err, dt, out, back, rec = run_case(24)
    print("stats", st, f"pose err mean {err.mean():.4f} max {err.max():.4f} (orbit radius 5)", f"{dt:.1f}s")
    assert st["registered"] == 24
    assert st["points"] > 2000
    assert st["mean_reprojection_error_px"] < 1.0
    assert err.max() < 0.05, err          # < 1 % of the orbit radius
    assert st["mean_track_length"] > 2.5   # real multi-view tracks, not pairwise
    # focal recovered from a wrong 1.2×max(w,h) guess (true 1100, guess 1536)
    f = list(rec.cameras.values())[0].f
    assert abs(f - 1100) / 1100 < 0.02, f
    # COLMAP binary round trip is complete and consistent
    assert len(back["images"]) == 24 and len(back["points"]) == st["points"]
    some = next(iter(back["points"].values()))
    assert len(some[3]) >= 2, "points carry tracks"
    img = next(iter(back["images"].values()))
    assert len(img[4]) > 100 and all(p[2] > 0 for p in img[4]), "images carry 2D↔3D links"
    # independent check: re-project every exported 2D↔3D link with the exported cameras
    errs = exported_reprojection(back)
    # filtered at 4 px in the distorted photo; undistorting shifts errors by ~0.001 px
    assert errs.mean() < 0.5 and errs.max() <= 4.0 * 1.01, (errs.mean(), errs.max())
    for pid, (_, _, _, tr) in back["points"].items():
        for iid, idx in tr:
            assert back["images"][iid][4][idx][2] == pid


def q2R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def exported_reprojection(back):
    errs = []
    for q, t, cid, name, p2d in back["images"].values():
        fx, fy, cx, cy = back["cameras"][cid][3]
        R = q2R(q)
        for x, y, pid in p2d:
            Xc = R @ back["points"][pid][0] + t
            errs.append(np.hypot(fx * Xc[0] / Xc[2] + cx - x, fy * Xc[1] / Xc[2] + cy - y))
    return np.array(errs)


def test_lens_distortion_is_estimated_and_undistorted():
    st, err, dt, out, back, rec = run_case(20, k1=-0.08, focal_hint=1100)
    k = list(rec.cameras.values())[0].k
    print("distortion", k, st, f"pose err max {err.max():.4f}")
    assert st["registered"] == 20
    assert abs(k - (-0.08)) < 0.02, k
    assert out["undistorted"] is True
    assert st["mean_reprojection_error_px"] < 1.0
    assert err.max() < 0.06


def test_phone_lens_k1_k2_recovered():
    # Phone wide lenses need a 2-term radial model; both terms must come back.
    with tempfile.TemporaryDirectory() as td:
        paths, gt, _ = make_scene(td, n=16, k1=-0.12, k2=0.06)
        st, err = _check_alignment(paths, gt)
        sfm_cam = _LAST["cam"]
        print("lens k1/k2", st, sfm_cam.f, sfm_cam.k, sfm_cam.k2)
        assert st["registered"] == len(paths)
        assert abs(sfm_cam.k + 0.12) < 0.01 and abs(sfm_cam.k2 - 0.06) < 0.015
        assert abs(sfm_cam.f - 1100) < 15
        assert err.max() < 0.02


_LAST = {}


def _check_alignment(paths, gt_centers, order=None, **kw):
    sfm = IncrementalSfM(max_features=5000, **kw)
    rec = sfm.run([paths[i] for i in order] if order is not None else paths)
    st = rec.stats()
    _LAST["cam"] = list(rec.cameras.values())[0]
    _LAST["log"] = rec.log
    _LAST["ncams"] = len(rec.cameras)
    reg = rec.registered_views
    idx = [order[v.id] if order is not None else v.id for v in reg]
    est = np.array([camera_center(v) for v in reg])
    s, R, t = umeyama(est, gt_centers[idx])
    err = np.linalg.norm((s * est @ R.T + t) - gt_centers[idx], axis=1)
    return st, err


def test_shuffled_large_set_uses_retrieval():
    with tempfile.TemporaryDirectory() as td:
        paths, gt, _ = make_scene(td, n=30)
        order = list(np.random.default_rng(3).permutation(30))
        st, err = _check_alignment(paths, gt, order=order, exhaustive_limit=10, sequential_window=3)
        print("shuffled", st, f"pose err max {err.max():.4f}")
        assert st["registered"] >= 28
        assert err.max() < 0.05
        assert st["mean_reprojection_error_px"] < 1.0


def test_flyover_grid():
    with tempfile.TemporaryDirectory() as td:
        paths, gt, _ = make_flyover(td)
        # Flat nadir flights can't tell focal length from altitude on their own,
        # so (like real drone photos) the focal comes from EXIF / the camera.
        st, err = _check_alignment(paths, gt, focal_px=1000.0)
        print("flyover", st, f"pose err max {err.max():.4f} (spacing 0.9)")
        assert st["registered"] == len(paths)
        assert err.max() < 0.002          # EXIF focal anchors f; was ~0.005 without it
        assert st["mean_reprojection_error_px"] < 1.0





def test_exif_focal_is_used():
    from PIL import Image
    from src.sfm import exif_focal_px
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "x.jpg"
        im = Image.new("RGB", (4000, 3000))
        ex = Image.Exif()
        ex[0x8769] = {0xA405: 28}           # 28 mm equivalent
        im.save(p, exif=ex)
        f = exif_focal_px(str(p), 4000, 3000)
        assert f is not None and abs(f - 28 / 36 * 4000) < 1e-6, f


if __name__ == "__main__":
    test_exif_focal_is_used()
    test_shuffled_large_set_uses_retrieval()
    test_flyover_grid()
    test_orbit_recovers_cameras_and_points()
    test_lens_distortion_is_estimated_and_undistorted()
    print("sfm: all tests passed")


def test_six_photos_far_apart_all_align():
    # 60° between neighbouring photos: plain SIFT placed only 2 of 6;
    # wide-angle (affine-simulated) features place all of them.
    with tempfile.TemporaryDirectory() as td:
        paths, gt, _ = make_scene(td, n=6)
        st, err = _check_alignment(paths, gt)
        f = _LAST["cam"].f
        print("six photos", st, f"pose err max {err.max():.4f}, focal {f:.0f}")
        assert st["registered"] == 6
        assert err.max() < 0.01
        assert abs(f - 1100) < 15


def test_progress_is_reported_on_the_calling_thread():
    # Streamlit (the app) can only be updated from its own thread: matching
    # runs in worker threads, its progress must not.
    import threading
    main = threading.get_ident()
    other = []

    def prog(f, m):
        if threading.get_ident() != main:
            other.append(m)

    with tempfile.TemporaryDirectory() as td:
        paths, _, _ = make_scene(td, n=14)
        IncrementalSfM(max_features=2000, focal_px=1100.0, affine=False, progress=prog).run(paths)
    assert not other, other[:3]


def _track_test_views(count=3):
    return [
        View(
            id=i,
            path=f"image_{i}.jpg",
            camera_id=i,
            keypoints=np.zeros((4, 2), dtype=np.float32),
            descriptors=np.zeros((4, 128), dtype=np.float32),
            colors=np.zeros((4, 3), dtype=np.uint8),
        )
        for i in range(count)
    ]


def test_build_tracks_preserves_valid_multiview_track():
    views = _track_test_views(3)
    pairs = [
        TwoViewGeometry(0, 1, np.array([[0, 0], [1, 1]]), 2),
        TwoViewGeometry(1, 2, np.array([[0, 0], [1, 1]]), 2),
    ]

    tracks = IncrementalSfM.build_tracks(views, pairs)

    observations = [track.obs for track in tracks]
    assert {0: 0, 1: 0, 2: 0} in observations
    assert {0: 1, 1: 1, 2: 1} in observations


def test_build_tracks_rejects_conflicting_merge_without_losing_valid_track():
    views = _track_test_views(3)
    pairs = [
        TwoViewGeometry(0, 1, np.array([[0, 0]]), 1),
        TwoViewGeometry(1, 2, np.array([[0, 0]]), 1),
        TwoViewGeometry(0, 2, np.array([[1, 0]]), 1),
    ]

    tracks = IncrementalSfM.build_tracks(views, pairs)

    assert {0: 0, 1: 0, 2: 0} in [track.obs for track in tracks]
    assert all(len(track.obs) == len(set(track.obs)) for track in tracks)


def test_build_tracks_ignores_redundant_matches():
    views = _track_test_views(2)
    pairs = [
        TwoViewGeometry(0, 1, np.array([[0, 0]]), 1),
        TwoViewGeometry(0, 1, np.array([[0, 0]]), 1),
    ]

    tracks = IncrementalSfM.build_tracks(views, pairs)

    assert len(tracks) == 1
    assert tracks[0].obs == {0: 0, 1: 0}


def test_conflict_aware_diagnostics_do_not_change_track_decisions():
    import json
    import tempfile
    from src.track_diagnostics import TrackDiagnostics

    views = _track_test_views(3)
    pairs = [
        TwoViewGeometry(0, 1, np.array([[0, 0], [1, 1]]), 2, 0.25),
        TwoViewGeometry(1, 2, np.array([[0, 0], [1, 1]]), 2, 0.30),
        TwoViewGeometry(0, 2, np.array([[1, 0]]), 1, 0.10),
    ]
    plain = IncrementalSfM.build_tracks(views, pairs)
    with tempfile.TemporaryDirectory() as td:
        sfm = IncrementalSfM()
        diag = TrackDiagnostics(Path(td) / "diag", ["a.jpg", "b.jpg", "c.jpg"], sfm)
        measured = IncrementalSfM.build_tracks(views, pairs, diagnostics=diag)
        diag.track_build_summary(IncrementalSfM._last_track_build_stats)
        diag.stage_snapshot("test", measured, views, {})
        diag.finalize(measured, views, {}, pairs, [])
        assert [t.obs for t in plain] == [t.obs for t in measured]
        rejects = (Path(td) / "diag" / "rejected_merges.jsonl").read_text().splitlines()
        assert len(rejects) == 1
        row = json.loads(rejects[0])
        assert row["descriptor_evidence_available"] is False
        assert row["conflicting_view_ids"] == [0, 1, 2]


def test_undistorted_export_has_no_black_border():
    """Undistorting bends the frame; the export crops to the inner rectangle so trainers
    never see black border pixels."""
    import cv2
    from src.sfm import Camera, _inner_rect
    for k, k2 in ((0.09, -0.06), (-0.2, 0.05)):
        cam = Camera(1, 1600, 1200, 800.0, 800.0, 600.0, k, k2)
        x0, y0, x1, y1 = _inner_rect(cam)
        K = cam.K()
        m = cv2.undistort(np.full((1200, 1600), 255, np.uint8), K, np.array([k, k2, 0, 0.0]), None, K)
        assert (m[y0:y1, x0:x1] > 250).all()
        assert (x1 - x0) * (y1 - y0) > 0.8 * 1600 * 1200


def test_mixed_sources_get_their_own_lens():
    """Photos of one object from different 'cameras': different sizes and zooms, no lens
    data (like frames from several videos). Auto mode gives each photo its own lens."""
    import cv2
    with tempfile.TemporaryDirectory() as td:
        paths, gt, _ = make_scene(td + "/src", n=16)
        sizes = [(1280, 960), (1024, 768), (800, 600), (1200, 900)]
        mixed = []
        for k, p in enumerate(paths):
            im = cv2.imread(p); h, w = im.shape[:2]
            z = 1.0 + 0.1 * (k % 4)                          # centred zoom: a different focal length
            cw, ch = int(w / z), int(h / z)
            im = im[(h - ch) // 2:(h - ch) // 2 + ch, (w - cw) // 2:(w - cw) // 2 + cw]
            out = f"{td}/m_{k:02d}.jpg"
            cv2.imwrite(out, cv2.resize(im, sizes[k % 4], interpolation=cv2.INTER_AREA))
            mixed.append(out)
        st, err = _check_alignment(mixed, gt)
        assert "own lens" in " ".join(_LAST["log"]) and _LAST["ncams"] == len(mixed)
        assert st["registered"] == len(mixed)
        assert err.max() < 0.08, err.max()
