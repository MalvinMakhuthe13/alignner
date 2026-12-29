"""Large photo sets are not truncated or refused, and memory budgets stay within RAM."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import hw_profile as hw  # noqa: E402
from src.sfm import IncrementalSfM  # noqa: E402


def i5():
    return hw.HardwareProfile(system="Windows", physical_cores=4, logical_cores=4, ram_total_gb=16.0,
                              ram_available_gb=10.0, has_battery=False)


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
    st = hw.pick_settings(i5())
    avail = 10.0e9
    for n in (1000, 2000):
        compact, cap = IncrementalSfM()._feature_plan(n)
        desc = n * cap * 128 * (1 if compact else 4)
        est = desc + st.index_memory_kept + st.ba_max_obs * 3000 + 0.6e9
        assert est < avail, (n, est)
