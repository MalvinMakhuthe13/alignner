"""Shot-order prior for mid-sized sets: match along the order and to look-alikes instead of every pair."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sfm import IncrementalSfM  # noqa: E402


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ("PRIOR_PAIRS", "SCALABLE", "SCALE_FROM"):
        monkeypatch.delenv("ALIGNNER_" + k, raising=False)


def _walk(n, per=150, seed=0, loop=False):
    """Descriptors of photos taken in order: photo i sees a window of a strip of points.
    loop: the strip closes on itself, so the last photos see what the first ones saw."""
    rng = np.random.default_rng(seed)
    m = n * 20 + (0 if loop else per)
    pts = rng.random((m, 128)).astype(np.float32) ** 4
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    return [SimpleNamespace(descriptors=pts[np.arange(i * 20, i * 20 + per) % m], path=f"/nowhere/img_{i:03d}.jpg")
            for i in range(n)]


def test_ordered_set_matches_along_the_order_not_every_pair():
    n = 60
    views = _walk(n, loop=True)
    s = IncrementalSfM()
    s.prior_pairs = "auto"
    pairs = s.candidate_pairs(n, views)
    assert s._chooser is not None and s._chooser.ordered
    assert len(pairs) < 12 * n < n * (n - 1) // 2                 # ~12n instead of 1770
    assert all((i, i + 1) in pairs for i in range(n - 1))          # every photo linked to the next
    assert {i for p in pairs for i in p} == set(range(n))          # no photo dropped
    # the way round closes: the last photos are paired with the first ones (look-alikes far in order)
    assert any(i < 4 and j > n - 5 for i, j in pairs)


def test_default_shuffled_small_or_switched_off_keeps_every_pair(monkeypatch):
    n = 60
    views = _walk(n)
    perm = np.random.default_rng(1).permutation(n)
    shuffled = [views[i] for i in perm]
    for k, v in enumerate(shuffled):
        v.path = f"/nowhere/img_{k:03d}.jpg"
    s = IncrementalSfM()
    assert len(s.candidate_pairs(n, _walk(n))) == n * (n - 1) // 2    # off by default
    s.prior_pairs = "auto"
    assert len(s.candidate_pairs(n, shuffled)) == n * (n - 1) // 2
    assert s._chooser is None
    assert len(s.candidate_pairs(20, _walk(20))) == 20 * 19 // 2    # below prior_pairs_from
    monkeypatch.setenv("ALIGNNER_PRIOR_PAIRS", "0")
    assert len(s.candidate_pairs(n, _walk(n))) == n * (n - 1) // 2


def test_env_switches_it_on(monkeypatch):
    monkeypatch.setenv("ALIGNNER_PRIOR_PAIRS", "1")
    n = 40
    s = IncrementalSfM()
    assert len(s.candidate_pairs(n, _walk(n, loop=True))) < n * (n - 1) // 2


def test_denser_adds_untried_look_alikes_only():
    n = 40
    s = IncrementalSfM()
    s.prior_pairs = "auto"
    first = set(s.candidate_pairs(n, _walk(n, loop=True)))
    ch = s._chooser
    more = ch.denser(0)
    assert more and not (set(more) & first)                     # nothing tried twice
    assert len(more) <= ch.dense_k * n
    assert not (set(ch.denser(1)) & (set(more) | first))
