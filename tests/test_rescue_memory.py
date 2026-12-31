"""Memory-budget regression tests for large-set rescue on low-RAM PCs."""
from types import SimpleNamespace

import numpy as np

import src.rescue as rescue



def test_wide_rescue_descriptors_use_disk_store_when_available(tmp_path):
    from src.disk_store import DiskStore

    class FakeSfM:
        def __init__(self):
            self._store = DiskStore(str(tmp_path))
        def _features_one(self, path, **kwargs):
            return {
                "pts": np.arange(100, dtype=np.float64).reshape(50, 2),
                "desc": np.full((50, 128), 0.25, np.float32),
                "colors": np.full((50, 3), 120, np.uint8),
                "w": 800, "h": 600,
            }

    sfm = FakeSfM()
    stage = object.__new__(rescue.Rescue)
    stage.s = sfm
    stage.views = [SimpleNamespace(path="synthetic.jpg")]
    stage.wide = {}
    stage.LEVELS = ((800, 1.0, 50, 15), (800, 2.0, 50, 15), (1200, 1.0, 50, 30))
    stage._wide_features([0])
    wide = stage.wide[0]
    assert wide is not None
    assert wide.desc.dtype == np.uint8
    assert not wide.desc.flags.writeable
    assert wide.pts.dtype == np.float32
    assert np.allclose(wide.floats(slice(0, 50)), 0.25, atol=1 / 255)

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



def test_large_photo_extraction_workers_respect_available_ram():
    from src.sfm import IncrementalSfM

    workers = IncrementalSfM._feature_extraction_workers
    assert workers(4.7, 8) == 1
    assert workers(8.5, 8) == 2
    assert workers(12.0, 8) == 3
    assert workers(12.0, 2) == 2
    assert workers(0.5, 0) == 1
