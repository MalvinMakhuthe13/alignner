"""Hardware auto-adaptation: settings picked from a profile, and detection that never raises."""
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import hw_profile as hw  # noqa: E402


def i5_7500():
    return hw.HardwareProfile(system="Windows", physical_cores=4, logical_cores=4, ram_total_gb=16.0,
                              ram_available_gb=9.0, gpus=[hw.GPU("Intel(R) HD Graphics 630", "intel", None, True)],
                              disk_free_gb=200.0, on_battery=False, has_battery=False)


def laptop_8gb():
    return hw.HardwareProfile(system="Windows", physical_cores=2, logical_cores=2, ram_total_gb=8.0,
                              ram_available_gb=3.5, gpus=[hw.GPU("Intel UHD Graphics", "intel", None, True)],
                              on_battery=True, has_battery=True)


def workstation():
    return hw.HardwareProfile(system="Linux", physical_cores=16, logical_cores=32, ram_total_gb=64.0,
                              ram_available_gb=50.0, gpus=[hw.GPU("NVIDIA GeForce RTX 3060", "nvidia", 12.0, False, True)],
                              has_battery=False)


def test_i5_7500_keeps_one_core_free_and_the_same_memory_budgets():
    s = hw.pick_settings(i5_7500())
    assert (s.extract_workers, s.match_workers, s.aux_workers, s.focal_workers, s.rescue_workers) == (3, 3, 3, 3, 3)
    assert s.cv2_threads == 1 and s.blas_threads == 1
    assert s.lower_priority
    # same budgets as before, so compact descriptors switch on at the same set size
    assert (s.feature_memory, s.index_memory, s.index_memory_kept, s.ba_max_obs) == (2.0e9, 2.0e9, 1.0e9, 600_000)
    assert not s.low_ram_mode
    assert not s.use_gpu


def test_small_laptop_gets_low_ram_safe_mode():
    s = hw.pick_settings(laptop_8gb())
    assert s.extract_workers == 1 and s.match_workers == 1
    assert s.low_ram_mode
    assert s.feature_memory == pytest.approx(1.0e9)
    assert s.index_memory_kept == pytest.approx(0.5e9)
    assert s.ba_max_obs == 300_000
    assert s.lower_priority


def test_big_machine_keeps_previous_caps_and_budgets():
    s = hw.pick_settings(workstation())
    assert s.extract_workers == 6          # as before: min(6, cores)
    assert s.match_workers == 8            # as before: min(8, cores)
    assert (s.feature_memory, s.index_memory, s.ba_max_obs) == (2.0e9, 2.0e9, 600_000)
    assert not s.lower_priority
    # no GPU path exists yet, so even a 12 GB NVIDIA card stays on the CPU
    assert not s.use_gpu


def test_gpu_used_only_when_a_path_exists_and_vram_is_enough(monkeypatch):
    monkeypatch.setattr(hw, "GPU_PATH_AVAILABLE", True)
    monkeypatch.delenv("ALIGNNER_FORCE_CPU", raising=False)
    assert hw.pick_settings(workstation()).use_gpu
    small = workstation()
    small.gpus = [hw.GPU("NVIDIA GTX 1050", "nvidia", 2.0, False, True)]
    assert not hw.pick_settings(small).use_gpu
    monkeypatch.setenv("ALIGNNER_FORCE_CPU", "1")
    assert not hw.pick_settings(workstation()).use_gpu


def test_detection_failure_gives_safe_defaults():
    s = hw.pick_settings(hw.HardwareProfile())          # nothing known
    assert s.extract_workers >= 1 and s.match_workers >= 1
    s2 = hw.pick_settings(hw.SAFE_PROFILE)
    assert s2.low_ram_mode and s2.feature_memory <= 1.0e9
    assert not s2.use_gpu


def test_overrides_from_environment_and_file():
    s = hw.pick_settings(i5_7500())
    o = hw.apply_overrides(s, environ={"ALIGNNER_THREADS": "2"}, file_values={})
    assert o.extract_workers == 2 and o.match_workers == 2 and o.focal_workers == 2
    o = hw.apply_overrides(s, environ={"ALIGNNER_MATCH_WORKERS": "4"}, file_values={"feature_memory": 1e9})
    assert o.match_workers == 4 and o.extract_workers == 3
    assert o.feature_memory == 1e9
    o = hw.apply_overrides(s, environ={"ALIGNNER_THREADS": "not a number"}, file_values={})
    assert o.match_workers == 3


def test_detection_never_raises(monkeypatch):
    def boom(*a, **k):
        raise OSError("probe failed")
    monkeypatch.setattr(hw, "_cpu_counts", boom)
    monkeypatch.setattr(hw, "_memory", boom)
    monkeypatch.setattr(hw, "_power", boom)
    monkeypatch.setattr(hw, "_detect_gpus", boom)
    monkeypatch.setattr(subprocess, "run", boom)
    p = hw.detect_hardware(refresh=True)
    assert isinstance(p, hw.HardwareProfile)
    assert p.logical_cores >= 1
    hw._CACHE.clear()
    hw._SETTINGS.clear()


def test_real_detection_is_sane_and_cached():
    p = hw.detect_hardware(refresh=True)
    assert p.logical_cores >= 1 and p.physical_cores >= 1
    assert hw.detect_hardware() is p
    lines = hw.describe(p, hw.pick_settings(p))
    assert any(line.startswith("CPU:") for line in lines)
    hw._SETTINGS.clear()


def test_i5_profile_does_not_change_descriptor_format():
    from src.sfm import IncrementalSfM
    s = IncrementalSfM()
    hw_s = hw.pick_settings(i5_7500())
    for n in (24, 100, 244, 245, 300, 500, 1200):
        before = (n * s.max_features * 128 * 4 <= IncrementalSfM.feature_memory,
                  int(IncrementalSfM.feature_memory // (n * 128)) // 500 * 500)
        after = (n * s.max_features * 128 * 4 <= hw_s.feature_memory,
                 int(hw_s.feature_memory // (n * 128)) // 500 * 500)
        assert before == after, n
