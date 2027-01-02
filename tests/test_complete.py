"""Fill the side nobody filmed: mirrored cameras are exact, the mirror plane is found on a
half-filmed symmetric object, the whole step writes a Brush-ready folder, and a lopsided
object is left alone."""
import sys
import tempfile
import shutil
import pytest
import src.complete as complete_module
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.complete import (View, mirror_view, reflect_points, find_mirror_plane, fill_hidden_side,  # noqa: E402
                          load_model, write_model, azimuth_coverage, look_at_centre)


def _look(C, target, up=np.array([0, -1.0, 0])):
    """World→camera R, t for a camera at C looking at target (image y down = world -up)."""
    z = target - C; z /= np.linalg.norm(z)
    x = np.cross(z, up); x /= np.linalg.norm(x)        # image right
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, -R @ C


def _proj(v, X):
    Xc = X @ v.R.T + v.t
    return np.c_[v.K[0, 0] * Xc[:, 0] / Xc[:, 2] + v.K[0, 2], v.K[1, 1] * Xc[:, 1] / Xc[:, 2] + v.K[1, 2]]


def test_mirrored_camera_sees_the_mirrored_world_as_the_flipped_photo():
    rng = np.random.default_rng(1)
    n = np.array([0.3, 0.0, 0.95]); n /= np.linalg.norm(n); d = 0.4
    K = np.array([[900.0, 0, 610], [0, 900.0, 355], [0, 0, 1]])
    R, t = _look(np.array([4.0, -1.5, 3.0]), np.zeros(3))
    v = View("a.jpg", K, R, t, 1280, 720, 1)
    X = rng.normal(0, 0.6, (200, 3))
    mv = mirror_view(v, n, d, "mirror_a.png")
    assert abs(np.linalg.det(mv.R) - 1) < 1e-9, "a proper rotation"
    uv = _proj(v, X); uv2 = _proj(mv, reflect_points(X, n, d))
    assert np.allclose(uv2[:, 0], (v.w - 1) - uv[:, 0], atol=1e-6), "x flips about the pixel centre: u' = W - 1 - u"
    assert np.allclose(uv2[:, 1], uv[:, 1], atol=1e-6), "y unchanged"


def _car(rng, n=9000):
    """Points on a car-ish symmetric body (box + cabin + wheels), mirror plane z = 0."""
    pts = []
    for _ in range(n):
        f = rng.integers(0, 6)
        x, y, z = rng.uniform(-2.3, 2.3), rng.uniform(-0.7, 0), rng.uniform(-0.9, 0.9)
        if f == 0: z = 0.9 * rng.choice([-1, 1])
        elif f == 1: x = 2.3 * rng.choice([-1, 1])
        elif f == 2: y = -0.7
        elif f == 3:                                    # cabin
            x, y, z = rng.uniform(-1.2, 0.9), rng.uniform(-1.3, -0.7), rng.choice([-1, 1]) * 0.75
        elif f == 4:                                    # wheels on both sides
            c = rng.choice([-1.4, 1.4]); a = rng.uniform(0, 2 * np.pi); r = rng.uniform(0.1, 0.35)
            x, y, z = c + r * np.cos(a), -0.05 + r * np.sin(a) * 0.5, 0.92 * rng.choice([-1, 1])
        pts.append((x, y, z))
    P = np.array(pts)
    # mirrors on the sides, a bump on the bonnet: detail, still symmetric
    return P


def test_mirror_plane_found_when_only_one_side_was_filmed():
    rng = np.random.default_rng(3)
    P = _car(rng)
    seen = P[(P[:, 2] > -0.3) | (np.abs(P[:, 0]) > 2.2) | (P[:, 1] < -0.69)]   # right side, ends, roof
    # turn and move it so nothing is axis-aligned
    a = np.radians(27); Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    off = np.array([3.0, 0.2, -1.5])
    Q = seen @ Ry.T + off
    up = np.array([0, -1.0, 0])
    m = find_mirror_plane(Q, up)
    n_true = Ry @ np.array([0, 0, 1.0]); d_true = n_true @ off
    ang = np.degrees(np.arccos(min(1.0, abs(m.n @ n_true))))
    assert ang < 3.0, f"plane angle off by {ang:.1f}°"
    assert abs(np.sign(m.n @ n_true) * m.d - d_true) < 0.1, "plane in the middle of the car"


def _folder(td, P, cols, views, alpha=True):
    """A COLMAP folder with RGBA cut-outs: the object's points drawn into each photo."""
    root = Path(td) / "in"; (root / "images").mkdir(parents=True)
    for v in views:
        img = np.zeros((v.h, v.w, 4), np.uint8)
        uv = _proj(v, P)
        Xc = P @ v.R.T + v.t
        for (u, y), c, z in zip(uv.astype(int), cols, Xc[:, 2]):
            if z > 0 and 0 <= u < v.w and 0 <= y < v.h:
                cv2.circle(img, (int(u), int(y)), 3, (int(c[2]), int(c[1]), int(c[0]), 255), -1)
        if not alpha:
            img[:, :, 3] = 255
        cv2.imwrite(str(root / "images" / v.name), img)
    write_model(root, views, P, cols)
    return root


def _half_orbit(n=14, centre=np.zeros(3), r=7.0):
    K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    vs = []
    for k, a in enumerate(np.radians(np.linspace(-80, 80, n))):      # only the +z half of the circle
        C = centre + np.array([r * np.sin(a), -1.6, r * np.cos(a)])
        R, t = _look(C, centre)
        vs.append(View(f"v{k:02d}.png", K, R, t, 640, 480, 1))
    return vs


def test_fill_adds_mirrored_cameras_on_the_unfilmed_side_and_writes_a_brush_folder():
    rng = np.random.default_rng(5)
    P = _car(rng, 6000)
    seen = P[P[:, 2] > -0.3]
    cols = np.clip(rng.normal(180, 30, (len(seen), 3)), 0, 255).astype(np.uint8)
    views = _half_orbit()
    with tempfile.TemporaryDirectory() as td:
        root = _folder(td, seen, cols, views)
        out = Path(td) / "out"
        r = fill_hidden_side(str(root), str(out))
        assert not r.skipped, r.skipped
        assert r.mirrored >= 6
        assert r.coverage_after > r.coverage_before + 0.2
        assert r.info["object_from"] == "your cut-outs"
        root2, views2, P2, _ = load_model(str(out))
        assert len(views2) == len(views) + r.mirrored
        assert len(P2) > len(seen)                           # the mirrored half is in the starting points
        # mirrored cameras sit on the other half (z < 0) and their photos are the flipped cut-outs
        mv = [v for v in views2 if v.name.startswith("mirror_")]
        assert all(v.C[2] < 0 for v in mv)
        a = cv2.imread(str(out / "images" / mv[0].name), cv2.IMREAD_UNCHANGED)
        b = cv2.imread(str(root / "images" / mv[0].name.replace("mirror_", "")), cv2.IMREAD_UNCHANGED)
        assert a.shape[2] == 4 and np.mean(np.abs(a[:, :, 3].astype(int) - cv2.flip(b, 1)[:, :, 3])) < 2


def test_a_shapeless_object_is_not_mirrored():
    rng = np.random.default_rng(7)
    # an irregular lump: no mirror line stands out
    P = np.vstack([rng.normal([0.0, -0.5, 0.0], [1.2, 0.4, 0.6], (2500, 3)),
                   rng.normal([1.4, -1.0, 0.8], [0.3, 0.3, 0.3], (1200, 3)),
                   rng.normal([-0.9, -0.2, -0.4], [0.5, 0.2, 0.2], (800, 3))])
    cols = np.full((len(P), 3), 150, np.uint8)
    with tempfile.TemporaryDirectory() as td:
        root = _folder(td, P, cols, _half_orbit())
        r = fill_hidden_side(str(root), str(Path(td) / "out"))
        assert r.mirrored == 0 and r.skipped
        assert r.out == "" and not (Path(td) / "out").exists(), "nothing filled: no cut-out folder left behind"


def test_an_object_filmed_all_round_is_left_alone():
    rng = np.random.default_rng(9)
    P = _car(rng, 5000)
    cols = np.full((len(P), 3), 170, np.uint8)
    K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    vs = []
    for k, a in enumerate(np.radians(np.arange(0, 360, 10))):
        R, t = _look(np.array([7 * np.sin(a), -1.6, 7 * np.cos(a)]), np.zeros(3))
        vs.append(View(f"r{k:02d}.png", K, R, t, 640, 480, 1))
    with tempfile.TemporaryDirectory() as td:
        root = _folder(td, P, cols, vs)
        r = fill_hidden_side(str(root), str(Path(td) / "out"))
        assert r.mirrored == 0 and "already filmed" in r.skipped


def test_look_at_centre_and_coverage():
    vs = _half_orbit(centre=np.array([1.0, 0, 2.0]))
    c = look_at_centre(vs)
    assert np.linalg.norm(c - np.array([1.0, 0, 2.0])) < 1e-6
    cov = azimuth_coverage(vs, c, np.array([0, -1.0, 0]))
    assert 0.35 < cov < 0.5            # 160° of 360°, in 10° steps


def test_a_one_sided_scan_with_a_standout_line_counts_as_clear():
    from src.complete import Mirror, _clear
    n = np.array([1.0, 0, 0])
    # filmed all round: most points find their mirror image
    assert _clear(Mirror(n, 0.0, score=0.4, matched=900, contrast=3.0), 0.12, 1.6)
    # one side only: few points can, but the line stands far above all others
    assert _clear(Mirror(n, 0.0, score=0.01, matched=20, contrast=17.0), 0.12, 1.6)
    # one side only and nothing stands out, or too few points: not a mirror line
    assert not _clear(Mirror(n, 0.0, score=0.01, matched=20, contrast=3.0), 0.12, 1.6)
    assert not _clear(Mirror(n, 0.0, score=0.01, matched=5, contrast=30.0), 0.12, 1.6)
    assert not _clear(Mirror(n, 0.0, score=0.5, matched=900, contrast=1.1), 0.12, 1.6)


def test_screenshots_with_a_solid_alpha_channel_are_not_taken_as_cut_outs(tmp_path):
    import cv2
    from src.complete import View, _alpha_masks
    (tmp_path / "images").mkdir()
    solid = np.dstack([np.full((40, 60, 3), 90, np.uint8), np.full((40, 60), 255, np.uint8)])
    cv2.imwrite(str(tmp_path / "images" / "a.png"), solid)
    v = View("a.png", np.eye(3), np.eye(3), np.zeros(3), 60, 40, 1)
    assert _alpha_masks(tmp_path, [v]) is None
    cut = solid.copy(); cut[:, :20, 3] = 0
    cv2.imwrite(str(tmp_path / "images" / "a.png"), cut)
    m = _alpha_masks(tmp_path, [v])
    assert m is not None and m["a.png"][:, :20].sum() == 0 and m["a.png"][:, 20:].all()


def test_mirror_line_runs_along_the_car_even_with_stray_points_round_it():
    # a cut-out that keeps a little ground round the wheels and a corner of the background
    # makes the tightest rectangle round the points square; the line must still run along the car
    rng = np.random.default_rng(5)
    P = _car(rng)
    seen = P[(P[:, 2] > -0.3) | (np.abs(P[:, 0]) > 2.2) | (P[:, 1] < -0.69)]
    stray = np.c_[rng.uniform(-3.2, 3.2, 40), rng.uniform(0.6, 0.75, 40), rng.uniform(-3.2, 3.2, 40)]
    corners = np.array([[-3.2, 0.7, -3.2], [3.2, 0.7, 3.2], [-3.2, 0.7, 3.2], [3.2, 0.7, -3.2]])
    a = np.radians(-40); Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    off = np.array([1.0, 0.0, 2.0])
    Q = np.vstack([seen @ Ry.T, stray, np.repeat(corners, 3, 0)]) + off     # the strays don't turn with the car
    up = np.array([0, -1.0, 0])
    xy = np.c_[Q[:, 0], Q[:, 2]].astype(np.float32)
    (_, _), (rw, rh), _ = cv2.minAreaRect(xy)
    assert max(rw, rh) < 1.25 * min(rw, rh)                    # the footprint alone can't tell
    m = find_mirror_plane(Q, up)
    n_true = Ry @ np.array([0, 0, 1.0])
    ang = np.degrees(np.arccos(min(1.0, abs(m.n @ n_true))))
    assert ang < 5.0, f"plane angle off by {ang:.1f}°"


def test_failed_mirror_fill_preserves_previous_output_folder(monkeypatch, tmp_path):
    rng = np.random.default_rng(17)
    P = np.vstack([rng.normal([0.0, -0.5, 0.0], [1.2, 0.4, 0.6], (2500, 3)),
                   rng.normal([1.4, -1.0, 0.8], [0.3, 0.3, 0.3], (1200, 3)),
                   rng.normal([-0.9, -0.2, -0.4], [0.5, 0.2, 0.2], (800, 3))])
    cols = np.full((len(P), 3), 150, np.uint8)
    root = _folder(str(tmp_path), P, cols, _half_orbit())
    out = tmp_path / "out"
    out.mkdir()
    sentinel = out / "previous-good-result.txt"
    sentinel.write_text("keep this result")

    def fail_write(*_args, **_kwargs):
        raise OSError("simulated output disk failure")

    monkeypatch.setattr(complete_module, "write_model", fail_write)
    with pytest.raises(OSError, match="simulated output disk failure"):
        fill_hidden_side(str(root), str(out))

    assert sentinel.read_text() == "keep this result"
    assert not list(tmp_path.glob(".out.staging*"))
    assert not list(tmp_path.glob(".out.backup*"))


def test_mirror_fill_refuses_output_that_contains_or_overwrites_input():
    rng = np.random.default_rng(19)
    P = _car(rng, 1200)
    cols = np.full((len(P), 3), 150, np.uint8)
    with tempfile.TemporaryDirectory() as td:
        root = _folder(td, P, cols, _half_orbit())
        with np.testing.assert_raises_regex(ValueError, "separate from"):
            fill_hidden_side(str(root), str(root))
        with np.testing.assert_raises_regex(ValueError, "separate from"):
            fill_hidden_side(str(root), str(Path(td)))
        nested = root / "filled"
        with np.testing.assert_raises_regex(ValueError, "separate from"):
            fill_hidden_side(str(root), str(nested))
        assert not nested.exists()


def test_mirror_fill_never_deletes_preexisting_stage_or_backup_data(tmp_path):
    rng = np.random.default_rng(21)
    P = _car(rng, 1200)
    cols = np.full((len(P), 3), 150, np.uint8)
    root = _folder(str(tmp_path), P, cols, _half_orbit())
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("current output")
    backup = tmp_path / ".out.backup"
    backup.mkdir()
    (backup / "keep.txt").write_text("previous output")
    with np.testing.assert_raises_regex(FileExistsError, "Existing completion backup"):
        fill_hidden_side(str(root), str(out))
    assert (out / "keep.txt").read_text() == "current output"
    assert (backup / "keep.txt").read_text() == "previous output"

    shutil.rmtree(backup)
    stage = tmp_path / ".out.staging"
    stage.mkdir()
    (stage / "keep.txt").write_text("staged user data")
    with np.testing.assert_raises_regex(FileExistsError, "Existing completion staging"):
        fill_hidden_side(str(root), str(out))
    assert (stage / "keep.txt").read_text() == "staged user data"


def test_mirror_fill_does_not_auto_restore_unmarked_backup_folder(tmp_path):
    backup = tmp_path / ".out.backup"
    backup.mkdir()
    (backup / "keep.txt").write_text("unmarked data")
    root = _folder(str(tmp_path), _car(np.random.default_rng(22), 1200),
                   np.full((1200, 3), 150, np.uint8), _half_orbit())
    out = tmp_path / "out"
    with np.testing.assert_raises_regex(FileExistsError, "Existing completion backup"):
        fill_hidden_side(str(root), str(out))
    assert not out.exists()
    assert (backup / "keep.txt").read_text() == "unmarked data"


def test_noop_mirror_fill_preserves_an_existing_output_folder():
    rng = np.random.default_rng(17)
    P = np.vstack([rng.normal([0.0, -0.5, 0.0], [1.2, 0.4, 0.6], (2500, 3)),
                   rng.normal([1.4, -1.0, 0.8], [0.3, 0.3, 0.3], (1200, 3)),
                   rng.normal([-0.9, -0.2, -0.4], [0.5, 0.2, 0.2], (800, 3))])
    cols = np.full((len(P), 3), 150, np.uint8)
    K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    views = []
    for k, a in enumerate(np.radians(np.arange(0, 360, 10))):
        R, t = _look(np.array([7 * np.sin(a), -1.6, 7 * np.cos(a)]), np.zeros(3))
        views.append(View(f"full{k:02d}.png", K, R, t, 640, 480, 1))
    with tempfile.TemporaryDirectory() as td:
        root = _folder(td, P, cols, views)
        out = Path(td) / "out"
        out.mkdir()
        sentinel = out / "previous-good-result.txt"
        sentinel.write_text("keep this result")
        result = fill_hidden_side(str(root), str(out))
        assert result.mirrored == 0 and result.skipped
        assert sentinel.read_text(encoding="utf-8") == "keep this result"
        assert not list(Path(td).glob(".out.staging*"))
        assert not list(Path(td).glob(".out.backup*"))
