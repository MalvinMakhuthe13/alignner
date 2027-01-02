"""Big photo sets stay within a home PC's memory.

714 phone photos at 16,000 features each needed about 6 GB for the features and
9 GB more for the matching indexes, all held at once right after the features step:
a 16 GB PC ran out of memory and the line-up seemed to stop after step one. Big sets
now keep their features in one byte per number (all 16,000 kept up to ~1,000 photos;
only bigger sets get fewer), and their matching indexes are built as the pairs need
them, only the recent ones kept. Sets up to ~240 photos are unchanged, and the indexes
of sets up to ~130 photos are still all built up front, as before."""
import sys
import threading
from types import SimpleNamespace
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sfm import IncrementalSfM, Reconstruction, View, _IndexCache, _as_f32  # noqa: E402
from tests.synthetic_scene import make_scene  # noqa: E402


def test_small_and_medium_sets_are_unchanged():
    s = IncrementalSfM()
    for n in (16, 92, 240):
        assert s._feature_plan(n) == (False, 16000)


def test_big_sets_keep_compact_features_and_only_huge_ones_get_fewer():
    s = IncrementalSfM()
    assert s._feature_plan(714) == (True, 16000)               # the car set keeps every feature
    compact, cap = s._feature_plan(1428)
    assert compact and 2000 <= cap < 16000
    assert 1428 * cap * 128 <= s.feature_memory                # one byte per number fits the budget
    assert s._feature_plan(100_000) == (True, 2000)            # never below a usable number
    orb = IncrementalSfM(detector="orb")
    assert orb._feature_plan(714) == (False, orb.max_features)


def test_compact_features_are_the_same_numbers_to_within_a_step(scene):
    path = scene[0][0]
    s = IncrementalSfM(max_features=1500)
    full = s._features_one(path)
    s._compact = True
    small = s._features_one(path)
    assert small["desc"].dtype == np.uint8 and full["desc"].dtype == np.float32
    assert small["desc"].nbytes * 4 == full["desc"].nbytes
    assert np.abs(_as_f32(small["desc"]) - full["desc"]).max() <= 0.5 / 255 + 1e-6


def _desc(n_photos=6, n=400, seed=0):
    rng = np.random.default_rng(seed)
    return {k: rng.random((n, 128)).astype(np.float32) for k in range(n_photos)}


def test_index_cache_builds_on_demand_and_keeps_only_the_recent_ones():
    c = _IndexCache(_desc(), keep=2)
    assert len(c) == 0 and c.built == 0
    a = c[0]
    assert c[0] is a and c.built == 1 and a[1].dtype == np.float32                          # second ask: the same index
    c[1]; c[2]
    assert len(c) == 2                                         # photo 0's index was dropped
    c[0]
    assert c.built == 4                                        # and rebuilt when asked again


def test_index_cache_gives_the_same_answers_whatever_the_order_or_thread():
    desc = _desc()
    q = np.random.default_rng(9).random((50, 128)).astype(np.float32)

    def answers(order, threaded):
        c = _IndexCache(desc, keep=3)
        got = {}

        def ask(k):
            cv2.setRNGSeed(12345 + k * 7)                      # whatever the thread ran before
            got[k] = c[k][0].knnSearch(q, 3, params=dict(checks=16))[0]
        if threaded:
            ts = [threading.Thread(target=ask, args=(k,)) for k in order]
            [t.start() for t in ts]; [t.join() for t in ts]
        else:
            for k in order:
                ask(k)
        return got

    one = answers(range(6), False)
    two = answers([5, 3, 1, 0, 2, 4], True)
    for k in range(6):
        assert np.array_equal(one[k], two[k])


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    d = tmp_path_factory.mktemp("big_sets")
    return make_scene(str(d), n=14, w=640, h=480, f=560.0)


def test_matching_with_indexes_built_as_needed_finds_the_same_pairs(scene):
    paths = scene[0]
    eager = IncrementalSfM(max_features=2000, exhaustive_limit=6, sequential_window=3, loop_check=False)
    lazy = IncrementalSfM(max_features=2000, exhaustive_limit=6, sequential_window=3, loop_check=False)
    lazy.index_memory = 1.0                                    # any set counts as big
    lazy.index_memory_kept = 1.0                               # keep as few as allowed
    lazy._compact = True                                       # and compact features, as big sets
    got = {}
    for name, s in (("eager", eager), ("lazy", lazy)):
        cams, views = s.extract(paths)
        got[name] = {(g.i, g.j): g.inliers for g in s.match(cams, views)}
    assert any("built as needed" in line for line in lazy.log)
    # FLANN's search is approximate and the look-alike search sees the compact numbers:
    # a pair or so can differ, and other trees find a few other matches per pair
    both = set(got["lazy"]) & set(got["eager"])
    assert len(both) >= 0.9 * len(got["eager"])
    for k in both:
        n = got["eager"][k]
        assert abs(got["lazy"][k] - n) <= max(10, 0.2 * n)
    total_e, total_l = sum(got["eager"].values()), sum(got["lazy"].values())
    assert abs(total_l - total_e) <= 0.05 * total_e


def test_big_set_lines_up_with_compact_features_and_says_so(scene):
    paths = scene[0]
    msgs = []
    s = IncrementalSfM(max_features=4000, progress=lambda f, m: msgs.append(m))
    s.feature_memory = len(paths) * 4000 * 128 * 2             # as if the set were big
    rec = s.run(paths)
    assert s.max_features == 4000 and not s._compact          # put back after the run
    assert "features kept compact" in rec.log[0] and "all 4,000 per photo" in rec.log[0]
    assert any("features kept compact" in m for m in msgs)
    assert len(rec.registered_views) == len(paths)


def test_huge_set_lines_up_with_fewer_features_and_says_so(scene):
    paths = scene[0]
    s = IncrementalSfM(max_features=4000)
    s.feature_memory = len(paths) * 2500 * 128                 # as if the set were huge
    rec = s.run(paths)
    assert s.max_features == 4000
    assert "2,500 per photo instead of 4,000" in rec.log[0]
    assert len(rec.registered_views) == len(paths)



def _large_retry_fixture(n=714, missing=50):
    s = IncrementalSfM()
    paths = [f"photo-{i:04d}.jpg" for i in range(n)]
    # A compact synthetic feature record is enough to exercise retry planning;
    # actual descriptors are reused by identity for every photo outside the frontier.
    features = {p: {"pts": np.zeros((1, 2)), "desc": np.zeros((1, 128), np.uint8),
                    "colors": np.zeros((1, 3), np.uint8)} for p in paths}
    s._features_of = features
    placed_paths = paths[:n - missing]
    first = SimpleNamespace(registered_views=[SimpleNamespace(path=p) for p in placed_paths])
    return s, paths, first


def test_714_photo_capture_allows_small_targeted_wide_angle_frontier():
    s, paths, first = _large_retry_fixture(missing=50)

    assert s._large_retry_allowed(paths, first)
    wide, keep, placed = s._retry_plan(paths, first)

    assert len(wide) <= 52                    # 50 missing photos + at most 2 boundary neighbours
    assert len(keep) == len(paths) - len(wide)
    assert placed == set(paths[:len(paths) - 50])
    assert all(keep[p] is s._features_of[p] for p in keep)
    assert all(p in wide for p in paths[-50:])


def test_714_photo_capture_skips_unbounded_wide_angle_frontier():
    s, paths, first = _large_retry_fixture(missing=150)

    assert not s._large_retry_allowed(paths, first)


def test_large_capture_without_a_registered_start_cannot_retry():
    s, paths, _ = _large_retry_fixture(missing=714)

    assert not s._large_retry_allowed(paths, None)



def _fake_reconstruction(paths, registered):
    views = []
    for i, path in enumerate(paths):
        placed = i < registered
        views.append(View(i, path, 0, np.zeros((1, 2), np.float32),
                          np.zeros((1, 128), np.float32), np.zeros((1, 3), np.uint8),
                          np.zeros(3, np.float64) if placed else None,
                          np.zeros(3, np.float64) if placed else None))
    return Reconstruction({}, views, [])


def test_714_photo_retry_runs_only_for_small_missing_frontier_and_reuses_features():
    s = IncrementalSfM()
    paths = [f"capture-{i:04d}.jpg" for i in range(714)]
    features = {p: {"pts": np.zeros((1, 2)), "desc": np.zeros((1, 128), np.uint8),
                    "colors": np.zeros((1, 3), np.uint8)} for p in paths}
    first = _fake_reconstruction(paths, 664)
    second = _fake_reconstruction(paths, 700)
    calls = []

    def fake_run(given_paths):
        calls.append(s.affine)
        if len(calls) == 1:
            s._features_of = features
            return first
        assert given_paths == paths
        assert s.affine is True
        assert s._start_in == set(paths[:664])
        assert s._wide_only == set(paths[663:])  # missing photos plus one bridge neighbour
        assert len(s._reuse_features) == len(paths) - len(s._wide_only)
        return second

    s._run = fake_run
    result = s._run_sets(paths)

    assert result is second
    assert calls == [False, True]
    assert s.affine is False
    assert s._wide_only is None and s._reuse_features is None and s._start_in is None


def test_714_photo_complete_first_pass_does_not_run_a_second_alignment():
    s = IncrementalSfM()
    paths = [f"capture-{i:04d}.jpg" for i in range(714)]
    first = _fake_reconstruction(paths, 714)
    calls = []
    s._run = lambda _: (calls.append(True) or first)

    assert s._run_sets(paths) is first
    assert len(calls) == 1
