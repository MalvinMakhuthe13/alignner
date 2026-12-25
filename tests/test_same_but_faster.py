"""Time saved in the line-up must not change it: the same features and matches as doing everything the long way."""
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import rescue as R, room  # noqa: E402
from src.sfm import IncrementalSfM  # noqa: E402


@pytest.fixture(scope="module")
def photos(tmp_path_factory):
    """One textured scene from four slightly different places."""
    d = tmp_path_factory.mktemp("photos")
    rng = np.random.default_rng(3)
    base = cv2.resize(rng.integers(0, 255, (90, 120, 3), np.uint8), (900, 675), interpolation=cv2.INTER_CUBIC)
    for _ in range(150):
        c = tuple(int(x) for x in rng.integers(0, 255, 3))
        cv2.circle(base, tuple(int(x) for x in rng.integers(0, 900, 2)), int(rng.integers(3, 25)), c, -1)
    out = []
    for i in range(4):
        q = np.float32([[0, 0], [900, 0], [900, 675], [0, 675]])
        A = cv2.getPerspectiveTransform(q, q + np.float32([[12 * i, 5 * i], [-9 * i, 14 * i], [4 * i, -8 * i], [16 * i, -3 * i]]))
        p = d / f"p{i}.png"
        cv2.imwrite(str(p), cv2.warpPerspective(base, A, (900, 675)))
        out.append(str(p))
    return out


def test_described_again_is_the_same_as_found_anew(photos):
    s = IncrementalSfM()
    for budget in (600, 8000):                      # few kept (often none from the doubled picture) and nearly all
        a = dict(affine=True, max_side=800, budget=budget, window=15, faint=0.02)
        shared = {}
        one, two = (s._features_one(photos[0], scope=c, shared=shared, **a) for c in (1.0, 2.0))
        for got, scope in ((one, 1.0), (two, 2.0)):
            want = s._features_one(photos[0], scope=scope, **a)
            for k in ("pts", "desc", "colors"):
                assert np.array_equal(got[k], want[k]), (budget, scope, k)
        assert not np.array_equal(one["desc"], two["desc"])


def rescue(photos):
    r = R.Rescue.__new__(R.Rescue)
    r.s = IncrementalSfM()
    r.views = [SimpleNamespace(id=i, path=p, registered=False, camera_id=0) for i, p in enumerate(photos)]
    r.cams = {0: SimpleNamespace(width=900, height=675)}
    r.wide, r.found, r.raw, r.hint, r.first, r._locks = {}, {}, {}, {}, {}, {}
    return r


def test_a_first_look_is_used_again_and_changes_nothing(photos):
    pairs = [(a, b) for a in range(4) for b in range(a + 1, 4)]
    r = rescue(photos)
    r._promising(set(pairs), 3)
    assert set(r.first) == set(pairs)
    r._match_all(pairs)
    got = r._check_all(pairs)
    assert not r.first                              # used up
    q = rescue(photos)                              # one after the other, with nothing remembered
    q._wide_features(range(4))
    for p, g in got:
        q.drop_indices()
        want = q._match(p)
        assert np.array_equal(r.found[p], q.found[p]) and len(q.found[p])
        assert (g is None) == (want is None) and (g is None or np.array_equal(g[2], want[2]))
    assert list(r.raw) == list(q.raw) and list(r.hint) == list(q.hint)


def test_one_search_table_is_built_once(photos, monkeypatch):
    r = rescue(photos[:1])
    r._wide_features([0])
    built, real = [], cv2.flann_Index
    monkeypatch.setattr(R.cv2, "flann_Index", lambda *a: (built.append(1), real(*a))[1])
    ts = [threading.Thread(target=r._index, args=(0, 0)) for _ in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(built) == 1


def test_tables_go_when_memory_is_short(photos, monkeypatch):
    r = rescue(photos)
    r._wide_features(range(4))
    [r._index(i, 0) for i in range(4)]
    held = lambda: sum(any(l and l[2] for l in w.levels) for w in r.wide.values())       # noqa: E731
    monkeypatch.setattr(R.Rescue, "KEEP", 2)
    monkeypatch.setattr(R, "free_gb", lambda: 16.0)
    r.tidy_indices()
    assert held() == 4
    monkeypatch.setattr(R, "free_gb", lambda: 0.4)
    r.tidy_indices()
    assert held() == 0
    assert room.free_gb() > 0


def test_the_order_workers_finish_in_does_not_matter(photos, monkeypatch):
    """Joining draws its samples in the order of raw: it must not depend on how fast each worker was."""
    import time
    pairs = [(a, b) for a in range(4) for b in range(a + 1, 4)]
    monkeypatch.setattr("os.cpu_count", lambda: 6)
    real, orders = R.Rescue._match, []
    for slow in (pairs[:1], pairs[-3:], []):
        r = rescue(photos)
        r._wide_features(range(4))
        r._match_all(pairs)

        def late(self, p, slow=slow):
            time.sleep(0.3 if p in slow else 0)
            return real(self, p)
        monkeypatch.setattr(R.Rescue, "_match", late)
        r._check_all(pairs)
        orders.append((list(r.raw), list(r.hint)))
    assert orders[0] == orders[1] == orders[2] and orders[0][0] == [p for p in pairs if p in r.raw]
