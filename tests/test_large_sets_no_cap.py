"""Large photo sets are not truncated or refused, and memory budgets stay within RAM."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.scale_plan import make_plan  # noqa: E402
from src.sfm import IncrementalSfM  # noqa: E402

# i5-7500: 4 cores, 16 GB, about 10 GB free while the app and a browser are open
I5 = dict(cores=4, ram=(16.0, 10.0))


def test_feature_plan_keeps_large_sets_usable():
    s = IncrementalSfM()
    for n in (1000, 1500, 2000):
        compact, cap = s._feature_plan(n)
        assert compact
        assert cap >= 2000, (n, cap)          # fewer features only when memory needs it, never dropped photos


def test_pair_selection_does_not_drop_photos():
    s = IncrementalSfM()
    n = 1500
    pairs = s.candidate_pairs(n, None)
    seen = {i for p in pairs for i in p}
    assert seen == set(range(n))
    assert len(pairs) < n * (n - 1) // 2       # retrieval/sequential strategy, not exhaustive


def test_memory_budget_estimate_under_available_ram():
    # (src/hw_profile.py, which this used to read, was not merged; the scalable plan is what runs)
    avail = 10.0e9
    s = IncrementalSfM()
    for n in (1000, 2000, 5000):
        plan = make_plan(n, max_features=s.max_features, exhaustive_limit=s.exhaustive_limit, **I5)
        assert plan is not None, n                       # big sets take the scalable route, never refused
        feats = plan.feature_cap or s.max_features
        desc = 0 if plan.disk else n * feats * 128       # compact (one byte per number) unless on disk
        est = desc + plan.index_bytes + plan.ba_obs * 3000 + 0.6e9
        assert est < avail, (n, est)
