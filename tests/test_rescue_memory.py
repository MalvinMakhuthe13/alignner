"""Memory-budget regression tests for large-set rescue on low-RAM PCs."""
from types import SimpleNamespace

import src.rescue as rescue


def test_rescue_worker_count_scales_with_available_memory():
    assert rescue.Rescue._feature_workers(4.7, 4) == 1
    assert rescue.Rescue._feature_workers(8.5, 4) == 2
    assert rescue.Rescue._feature_workers(12.0, 4) == 3
    assert rescue.Rescue._feature_workers(12.0, 1) == 1
    assert rescue.Rescue._feature_workers(0.5, 0) == 1


def test_rescue_index_room_respects_four_gb_reserve(monkeypatch):
    stage = object.__new__(rescue.Rescue)
    monkeypatch.setattr(rescue, "free_gb", lambda: 4.7)
    assert stage._room(0) == 17
    assert stage._room(24) == 41
    monkeypatch.setattr(rescue, "free_gb", lambda: 3.0)
    assert stage._room(24) == 2


def test_tidy_indices_drops_cache_when_over_budget(monkeypatch):
    stage = object.__new__(rescue.Rescue)
    stage.wide = {
        i: SimpleNamespace(levels=[(0, 1, (object(), object()), 1.0)])
        for i in range(5)
    }
    monkeypatch.setattr(rescue, "free_gb", lambda: 3.9)

    stage.tidy_indices()

    assert all(level[2] is None for wide in stage.wide.values()
               for level in wide.levels)
