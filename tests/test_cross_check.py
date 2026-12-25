"""A low pixel error and a full photo count don't prove a photo is in the right place.

Real cases: a walk round a white car came out "15 of 16 placed, 0.38 px", with the right side of the
car folded onto the left (same wheels, same paving). And a shoe scan put the photos of one side next
to those of the other because the ribs of the sole look alike. What gives such a fold away is what
should be in a photo and isn't."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cross_check import CrossCheck  # noqa: E402
from src.join_parts import fit_parts, move_camera, similarity  # noqa: E402
from src.rescue import pair_is_real, pose_is_real  # noqa: E402
from src.sfm import Camera, IncrementalSfM, Track, View, project  # noqa: E402

W, H, F = 1600, 1200, 1500.0
CAMS = {0: Camera(0, W, H, F, W / 2, H / 2)}


def _look(C):
    f = -C / np.linalg.norm(C)
    r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r)
    R = np.stack([r, np.cross(f, r), f])
    return cv2.Rodrigues(R)[0].reshape(3), -R @ C


def _camera(deg, dist=5.0, up=1.0):
    a = np.radians(deg)
    return _look(np.array([dist * np.cos(a), dist * np.sin(a), up]))


def _drum(n, rng):
    """Points on a drum with their outward directions and a descriptor each."""
    a = rng.uniform(0, 2 * np.pi, n)
    N = np.c_[np.cos(a), np.sin(a), np.zeros(n)]
    X = N + np.c_[np.zeros((n, 2)), rng.uniform(-.8, .8, n)]
    D = rng.random((n, 128)).astype(np.float32) ** 4
    return X, N, np.sqrt(D / D.sum(1, keepdims=True))


def _scan(angles, n=6000, seed=0):
    rng = np.random.default_rng(seed)
    X, N, D = _drum(n, rng)
    views, obs = [], [dict() for _ in range(n)]
    for k, deg in enumerate(angles):
        rvec, tvec = _camera(deg)
        C = -cv2.Rodrigues(rvec)[0].T @ tvec
        px, z = project(CAMS[0], rvec, tvec, X)
        d = C - X
        see = (np.einsum("ij,ij->i", d, N) > 0.35 * np.linalg.norm(d, axis=1)) & (z > 0) \
            & (px > 0).all(1) & (px[:, 0] < W) & (px[:, 1] < H) & (rng.random(n) < 0.8)
        ids = np.flatnonzero(see)
        for i, p in enumerate(ids):
            obs[p][k] = i
        views.append(View(k, f"{k}.jpg", 0, px[ids] + rng.normal(0, .4, (len(ids), 2)), D[ids],
                          np.zeros((len(ids), 3), np.uint8), rvec, tvec))
    tracks = [Track(obs=o, xyz=x.copy()) for o, x in zip(obs, X) if len(o) >= 2]
    return views, tracks


RING = [0, 12, 24, 36, 180, 192, 204, 216]


def _fold(views, tracks, glue=40):
    """The far four photos turned round onto the near four, held there by some wrong tracks."""
    R = cv2.Rodrigues(np.array([0, 0, np.pi]))[0]
    for v in views[4:]:
        v.rvec, v.tvec = move_camera(v.rvec, v.tvec, 1.0, R, np.zeros(3))
    near = [t for t in tracks if 0 in t.obs and not any(k >= 4 for k in t.obs)]
    for t in tracks:
        if all(k >= 4 for k in t.obs):
            t.xyz = R @ t.xyz
    for n, t in enumerate(near[:glue]):
        t.obs[4] = n


def test_a_true_ring_holds_together():
    views, tracks = _scan(list(range(0, 360, 15)))
    assert len(CrossCheck(CAMS, views, tracks).false_joins()) == 1


def test_two_sides_folded_onto_each_other_come_apart():
    views, tracks = _scan(RING)
    _fold(views, tracks)
    groups = sorted(sorted(g) for g in CrossCheck(CAMS, views, tracks).false_joins())
    assert groups == [[0, 1, 2, 3], [4, 5, 6, 7]]


def test_split_un_places_the_smaller_side_and_cuts_its_tracks():
    views, tracks = _scan(RING + [48])           # five on one side, four on the other
    R = cv2.Rodrigues(np.array([0, 0, np.pi]))[0]
    for v in views[4:8]:
        v.rvec, v.tvec = move_camera(v.rvec, v.tvec, 1.0, R, np.zeros(3))
    for t in tracks:
        if all(4 <= k < 8 for k in t.obs):
            t.xyz = R @ t.xyz
    for n, t in enumerate([t for t in tracks if 0 in t.obs][:40]):
        t.obs[4] = n
    s = IncrementalSfM(); s._gauge = (0, 1)
    assert s.split_false_joins(CAMS, views, tracks) == 4
    assert [v.id for v in views if v.registered] == [0, 1, 2, 3, 8]
    assert not any(t.xyz is not None and any(4 <= k < 8 for k in t.obs) for t in tracks)


def test_a_camera_is_accepted_where_it_stood_and_refused_on_the_other_side():
    views, tracks = _scan(RING)
    v = views[5]
    right, wrong = (v.rvec, v.tvec), _camera(18)
    check = CrossCheck(CAMS, views, tracks)
    assert not check.contradicts(5, *right)
    assert check.contradicts(5, *wrong)


def test_parts_join_on_matches_that_are_mostly_wrong():
    rng = np.random.default_rng(3)
    views, tracks = _scan([0, 10, 20, 30, 40, 50])
    true = (2.3, cv2.Rodrigues(np.array([.4, -.9, .3]))[0], np.array([3.0, -1.0, 2.0]))
    part = [View(v.id, v.path, 0, v.keypoints, v.descriptors, v.colors,
                 *move_camera(v.rvec, v.tvec, 1 / true[0], true[1].T, -true[1].T @ true[2] / true[0])) for v in views]
    links, Xa, Xb = [], [], []
    for a in (0, 1, 2):
        for b in (3, 4, 5):
            both = [t for t in tracks if a in t.obs and b in t.obs][:40]
            X = np.array([t.xyz for t in both])
            pa = np.array([views[a].keypoints[t.obs[a]] for t in both])
            pb = np.array([views[b].keypoints[t.obs[b]] for t in both])
            junk = rng.permutation(len(tracks))[:360]               # nine wrong matches to each right one
            J, K = np.array([tracks[i].xyz for i in junk]), np.array([tracks[i].xyz for i in rng.permutation(junk)])
            pa = np.r_[pa, project(CAMS[0], views[a].rvec, views[a].tvec, J)[0]]
            pb = np.r_[pb, project(CAMS[0], views[b].rvec, views[b].tvec, K)[0]]
            links.append((a, b, pa, pb))
            Xa.append(np.r_[X, J]); Xb.append((np.r_[X, K] - true[2]) @ true[1] / true[0])
    s, R, t, rep = fit_parts(CAMS, views, part, links, Xa, Xb)
    assert abs(s / true[0] - 1) < 0.02
    assert np.degrees(np.arccos(np.clip((np.trace(R @ true[1].T) - 1) / 2, -1, 1))) < 1.0
    assert rep["agree"] > 3 * max(rep["second"], 15)


def test_similarity_and_moved_cameras_see_the_same_picture():
    rng = np.random.default_rng(0)
    P = rng.normal(size=(30, 3))
    R0 = cv2.Rodrigues(rng.normal(size=3))[0]
    s, R, t = similarity(P, 1.7 * P @ R0.T + [1, 2, 3])
    assert abs(s - 1.7) < 1e-9 and np.allclose(R, R0)
    rvec, tvec = _camera(30)
    a = project(CAMS[0], rvec, tvec, P * .2)[0]
    b = project(CAMS[0], *move_camera(rvec, tvec, s, R, t), s * (P * .2) @ R.T + t)[0]
    assert np.allclose(a, b, atol=1e-6)


def test_real_or_luck():
    assert pose_is_real(30, 14, 4, 4000, 3000)          # 14 of 30 can't be luck
    assert not pair_is_real(4000, 40, 3, 4000, 3000)    # 40 of 4,000 can


def test_detail_in_the_shadows_is_found():
    rng = np.random.default_rng(1)
    g = cv2.GaussianBlur(rng.integers(0, 255, (900, 1200), dtype=np.uint8), (0, 0), 3)
    g = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX)
    dark = (g * 0.06).astype(np.uint8)                     # the same scene, nearly black
    det = IncrementalSfM()._detector()
    before, after = len(det.detect(dark, None)), len(det.detect(IncrementalSfM.even_contrast(dark), None))
    assert after > 5 * max(before, 1)


def test_a_photo_that_contradicts_its_best_match_is_moved(tmp_path):
    """A photo standing in the wrong place while it matches its neighbour all over: found and moved back."""
    from src.rescue import Rescue
    from src.sfm import IncrementalSfM, camera_center
    from tests.synthetic_scene import make_scene
    paths, _, _ = make_scene(str(tmp_path / "i"), n=20)
    s = IncrementalSfM(max_features=4000, affine=False)
    rec = s.run(paths)
    views = rec.views
    u = 7
    right, spread = camera_center(views[u]), np.ptp([camera_center(v) for v in views], axis=0).max()
    views[u].rvec, views[u].tvec = views[(u + 10) % 20].rvec.copy(), views[(u + 10) % 20].tvec.copy()
    own = [t for t in rec.tracks if u in t.obs][30:]
    for t in own:                                            # it holds on by a few points only
        del t.obs[u]
    r = Rescue(s, rec.cameras, views, rec.tracks, rec.pairs)
    r.LEVELS = r.LEVELS[:1]                                  # quicker, plenty for a drawn scene
    moved, out = r.recheck([u])
    assert (moved, out) == (1, 0)
    assert np.linalg.norm(camera_center(views[u]) - right) < 0.02 * spread
    assert r.recheck([u]) == (0, 0)                          # and now it's content


def test_a_photo_most_points_agree_on_gets_the_position_they_agree_on():
    """A box seen from close by: the position handed back must fit the points that were counted."""
    import cv2
    from src.join_parts import pose_from_points
    rng = np.random.default_rng(5)
    for trial in range(12):
        X = rng.uniform(-1, 1, (400, 3)); X[np.arange(400), rng.integers(0, 3, 400)] = 1.0       # three faces of a box
        r, t = rng.normal(0, 0.6, 3), np.array([0.2, -0.1, 5.0])
        n = cv2.projectPoints(X, r, t, np.eye(3), None)[0].reshape(-1, 2) + rng.normal(0, 0.0004, (400, 2))
        n[:60] = rng.uniform(-0.3, 0.3, (60, 2))                                                # and some wrong ones
        rv, tv, inl, _ = pose_from_points(X, n, 0.004)
        e = np.linalg.norm(cv2.projectPoints(X, rv, tv, np.eye(3), None)[0].reshape(-1, 2) - n, axis=1)
        assert (e < 0.004).sum() >= 330, (trial, (e < 0.004).sum(), len(inl))
