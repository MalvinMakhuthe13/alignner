"""Video input: smart frame picking and turntable (fixed camera) handling."""
import sys, tempfile
from pathlib import Path

import cv2
import pytest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sfm import IncrementalSfM, camera_center  # noqa: E402
from src.video import smart_frames  # noqa: E402
from tests.synthetic_scene import make_video  # noqa: E402
from tests.test_sfm import umeyama  # noqa: E402


def _blurred(n=150):
    rng = np.random.default_rng(5)                      # same draw as make_video
    return set(rng.choice(np.arange(10, n - 10), 6, replace=False).tolist())


def test_orbit_video_picks_sharp_even_frames():
    with tempfile.TemporaryDirectory() as td:
        vp, gt, _ = make_video(td + "/orbit.mp4", "orbit")
        vf = smart_frames(vp, td + "/f", target=30)
        print("orbit", vf.info, vf.picked)
        assert not vf.turntable
        assert 26 <= len(vf.paths) <= 30
        assert not (set(vf.picked) & _blurred()), "motion-blurred frames are skipped"
        pause = range(150 // 3 + 1, 150 // 3 + 25)          # camera standing still
        assert sum(p in pause for p in vf.picked) <= 1, "no duplicate frames while the camera stands still"
        # even spacing in viewing angle
        ang = np.unwrap(np.arctan2(gt[vf.picked, 1], gt[vf.picked, 0]))
        gaps = np.diff(ang)
        assert gaps.max() < 2.2 * np.median(gaps), gaps


def test_turntable_video_is_masked_and_aligns_from_12_frames():
    with tempfile.TemporaryDirectory() as td:
        vp, gt, _ = make_video(td + "/tt.mp4", "turntable")
        vf = smart_frames(vp, td + "/f", target=12)
        print("turntable", vf.info, vf.picked)
        assert vf.turntable
        img = cv2.imread(vf.paths[0], cv2.IMREAD_UNCHANGED)
        assert img.shape[2] == 4, "background is transparent"
        a = img[:, :, 3]
        assert a[:20, :20].max() == 0 and a[-20:, -20:].max() == 0      # corners are background
        assert a[a.shape[0] // 2, a.shape[1] // 2] == 255               # object in the middle
        # no focal in video frames: the focal search must find it from 12 views
        rec = IncrementalSfM(max_features=4000).run(vf.paths)
        reg = rec.registered_views
        assert len(reg) == len(vf.paths)
        est = np.array([camera_center(v) for v in reg]); g = gt[[vf.picked[v.id] for v in reg]]
        s, R, t = umeyama(est, g)
        err = np.linalg.norm((s * est @ R.T + t) - g, axis=1)
        f = list(rec.cameras.values())[0].f
        print("turntable align", rec.stats(), f"pose err max {err.max():.4f}, focal {f:.0f} (true 850)")
        assert err.max() < 0.03                             # orbit radius 4.2
        assert abs(f - 850) < 20


def test_edited_video_shots_overlays_and_lenses():
    """An edited review video: cuts are found (even between two shots of the same object),
    the still talking-head shot is skipped, the burned-in channel logo is hidden, and the
    frames are tagged by shot so each gets its own lens and wide-angle matching."""
    import collections
    import tempfile
    from tests.synthetic_scene import make_edited_video
    from src.sfm import IncrementalSfM
    with tempfile.TemporaryDirectory() as td:
        make_edited_video(td + "/review.mp4")
        r = smart_frames(td + "/review.mp4", td + "/frames", target=40)
        assert r.info["mode"] == "footage" and r.info["shots"] == 4
        shots = collections.Counter(Path(p).stem.split("_s")[-1][:2] for p in r.paths)
        assert set(shots) == {"00", "02", "03"}                     # 01 = talking head, skipped
        assert min(shots.values()) >= 8
        im = cv2.imread(r.paths[0], cv2.IMREAD_UNCHANGED)
        assert im.shape[2] == 4
        h, w = im.shape[:2]
        assert (im[25:65, w - 180:w - 30, 3] == 0).mean() > 0.9       # "CARTV" logo hidden
        assert (im[h // 2 - 50:h // 2 + 50, w // 2 - 50:w // 2 + 50, 3] == 255).all()   # object kept
        sfm = IncrementalSfM()
        assert sfm._shot_of(r.paths[0]) == "00"
        assert sfm._own_lens([{"w": w, "h": h, "known": None}] * 3, r.paths)


def test_subject_frames_keep_the_subject_across_shots():
    """Edited video → the subject's shots only (the talking head is dropped), with more
    frames than the first quick look."""
    import collections
    import tempfile
    from tests.synthetic_scene import make_edited_video
    from src.subject import subject_frames
    with tempfile.TemporaryDirectory() as td:
        make_edited_video(td + "/review.mp4")
        r = subject_frames(td + "/review.mp4", td + "/out", first=24, dense=60)
        assert r["subject_shots"] and set(r["subject_shots"]) <= {"00", "02", "03"}
        assert len(r["subject_shots"]) >= 2
        shots = collections.Counter(Path(p).stem.split("_s")[-1][:2] for p in r["paths"])
        assert "01" not in shots
        assert len(r["paths"]) > 24



def test_overlay_check_leaves_a_slowly_turning_subject_alone():
    """Jump cuts of one walk-round (like dealer clips): the subject is kept centred and
    turns only a little from frame to frame, and the shots come from nearby angles, so
    they look alike. Only the burned-in logo is an overlay; the subject must not be
    hidden. (The old few-frames check hid about 40 % of it.)"""
    import cv2
    from src.video import _overlay_mask
    h, w = 240, 320
    rng = np.random.default_rng(0)
    wall = cv2.GaussianBlur((rng.random((h, w * 4)) * 255).astype(np.float32), (0, 0), 3)
    grays, shots, k = [], [], 0
    for a0 in [0, 6, 3, 9, 1]:                                   # nearby angles, out of order
        a = len(grays)
        for i in range(60):
            x = (k * 3) % (w * 3); k += 1                        # the wall slides past
            g = wall[:, x:x + w].copy()
            g[h // 3:] = 200                                     # smooth, bright floor
            g = g.astype(np.uint8)
            ang = a0 + 0.5 * i                                   # the subject turns slowly
            cv2.ellipse(g, (w // 2, h // 2), (90, 45), ang, 0, 360, 40, -1, lineType=cv2.LINE_AA)
            cv2.ellipse(g, (w // 2, h // 2), (90, 45), ang, 0, 360, 120, 2, lineType=cv2.LINE_AA)
            g[10:30, w - 70:w - 10] = 255
            cv2.putText(g, "TV", (w - 60, 27), 0, 0.6, 0, 2)    # burned-in logo
            grays.append(g)
        shots.append((a, len(grays)))
    m = _overlay_mask(grays, np.full(len(grays), 3.0), shots)
    assert m is not None
    assert m[10:30, w - 70:w - 10].mean() > 0.9                 # the logo is hidden
    body = np.zeros((h, w), np.uint8)
    cv2.ellipse(body, (w // 2, h // 2), (95, 50), 0, 0, 360, 1, -1)
    body[h // 3 - 8:h // 3 + 8] = 0                               # the wall/floor line truly never moves
    assert m[body > 0].mean() < 0.05                             # the subject is not


def test_cuts_between_look_alike_places_are_found():
    """The same kind of busy floor in every place, filmed on the move: at a cut, colours and
    pixel change are no bigger than within a shot, yet every cut has to be found. A blurred
    frame (a jerk of the camera) inside a shot is not a cut."""
    from src.video import _motion, _shots
    h, w = 360, 480

    def texture(seed):
        rng = np.random.default_rng(seed)
        t = np.zeros((h * 2, w * 4, 3), np.float32)
        for _ in range(2500):                      # blobs of colour, same kind in every place
            c = (int(rng.integers(0, w * 4)), int(rng.integers(0, h * 2)))
            cv2.circle(t, c, int(rng.integers(3, 14)), [float(x) for x in rng.integers(40, 230, 3)], -1)
        return cv2.GaussianBlur(t, (0, 0), 1.2).astype(np.uint8)

    places = [texture(s) for s in (1, 2, 3)]
    grays, colors, truth = [], [], [0]
    for si, (pl, x0) in enumerate([(0, 0), (1, 300), (2, 100), (0, 900), (1, 40)]):
        if si:
            truth.append(len(grays))
        for i in range(30):
            fr = places[pl][100:100 + h, x0 + 14 * i:x0 + 14 * i + w].copy()
            if si == 2 and i == 15:
                fr = cv2.GaussianBlur(fr, (0, 0), 6)  # motion blur inside the shot
            colors.append(fr); grays.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    allm, _, _ = _motion(grays)
    shots = _shots(grays, colors, allm)
    assert [a for a, _ in shots] == truth



def test_subject_frames_thinning_keeps_every_shot():
    """260 frames of the subject over 5 shots, 140 to keep: every shot keeps its share
    (it used to keep the first 140, losing the last two shots)."""
    from src.subject import _thin
    names = [f"v_s{s:02d}_{k:04d}.jpg" for s, n in zip(range(5), (53, 41, 59, 57, 50)) for k in range(n)]
    keep = _thin(names, 140)
    assert len(keep) == 140
    per = {s: sum(f"_s{s:02d}_" in p for p in keep) for s in range(5)}
    assert all(abs(per[s] - n * 140 / 260) <= 1.5 for s, n in zip(range(5), (53, 41, 59, 57, 50))), per
    assert _thin(names[:30], 140) == sorted(names[:30])


def test_smart_video_frame_extraction_can_be_cancelled_while_reading(tmp_path):
    vp, _, _ = make_video(str(tmp_path / "cancel.mp4"), "orbit")
    calls = 0

    def stop():
        nonlocal calls
        calls += 1
        return calls >= 4

    with pytest.raises(InterruptedError, match="stopped"):
        smart_frames(vp, str(tmp_path / "frames"), target=30, should_stop=stop)
    assert calls == 4
