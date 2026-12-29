import copy

import numpy as np

from src.sfm import IncrementalSfM
from src.sparse_ba import choose_points, flatten, sparse_bundle_adjust, thin_tracks
from tests.test_ba_memory import _rms, _scene


def test_sparse_matches_dense():
    cams, views, tracks = _scene(n_views=30, n_pts=600, L=6)
    c2, v2, t2 = copy.deepcopy((cams, views, tracks))
    s = IncrementalSfM()
    s._gauge = (0, 1)
    s.bundle_adjust(cams, views, tracks, max_nfev=40, tol=1e-6)
    sparse_bundle_adjust(c2, v2, t2, free_ids=range(30), fixed_ids=[0], scale_view=1, iters=20, tol=1e-6)
    a, b = _rms(cams, views, tracks), _rms(c2, v2, t2)
    assert b < 0.6 and abs(a - b) < 0.05
    assert abs(cams[1].f - c2[1].f) < 5


def test_sparse_with_fixed_neighbours_and_prior():
    cams, views, tracks = _scene(n_views=30, n_pts=600, L=6)
    cams[1].f_prior = 1100.0
    before = views[20].tvec.copy()
    r0 = _rms(cams, views, tracks)
    sparse_bundle_adjust(cams, views, tracks, free_ids=range(2, 15), refine_intrinsics=False)
    assert np.array_equal(before, views[20].tvec) and _rms(cams, views, tracks) < r0
    rms, _ = sparse_bundle_adjust(cams, views, tracks, free_ids=range(30), fixed_ids=[0], budget=1500)
    assert rms < 0.6


def test_budget_keeps_every_photo():
    cams, views, tracks = _scene(n_views=30, n_pts=900, L=4)
    ti, vid, kp = flatten(tracks, np.ones(30, bool))
    keep = choose_points(ti, vid, kp, views, cams, 1200)
    per = np.bincount(vid[keep[ti]], minlength=30)
    assert keep.sum() < 900 and per.min() >= 30


def test_thin_tracks():
    ti = np.repeat([0, 1, 2], [3, 10, 37])
    m = thin_tracks(ti, 10)
    assert np.bincount(ti[m]).tolist() == [3, 10, 10]
