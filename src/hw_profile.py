"""Hardware settings compatibility interface for Alignner's alignment pipeline."""
from __future__ import annotations

import os
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional

from . import cpu_threads, hw_tier


@dataclass
class HardwareProfile:
    system: str
    physical_cores: int
    logical_cores: int
    ram_total_gb: float
    ram_available_gb: float
    has_battery: bool = False


def pick_settings(profile: Optional[HardwareProfile] = None):
    """Memory budgets for SfM and bundle adjustment."""
    if profile is None:
        hw = hw_tier.detect()
        ram_total = hw.ram_gb
        ram_available = hw.ram_free_gb or ram_total
        profile = HardwareProfile(
            system=os.name,
            physical_cores=cpu_threads.physical_cores(),
            logical_cores=os.cpu_count() or 1,
            ram_total_gb=ram_total,
            ram_available_gb=ram_available,
        )

    available = max(1.0, float(profile.ram_available_gb))
    index_memory = min(2.0e9, available * 0.10e9)
    index_memory_kept = min(1.0e9, available * 0.06e9)
    ba_max_obs = int(max(200_000, min(600_000, available * 60_000)))

    return SimpleNamespace(
        profile=profile,
        index_memory=index_memory,
        index_memory_kept=index_memory_kept,
        ba_max_obs=ba_max_obs,
        lower_priority=profile.physical_cores <= 4,
    )


def get_settings():
    hw = hw_tier.detect()
    return pick_settings(HardwareProfile(
        system=hw_tier.platform.system(),
        physical_cores=cpu_threads.physical_cores(),
        logical_cores=os.cpu_count() or 1,
        ram_total_gb=hw.ram_gb,
        ram_available_gb=hw.ram_free_gb or hw.ram_gb,
    ))


def lower_process_priority():
    if os.name != "nt":
        try:
            os.setpriority(os.PRIO_PROCESS, 0, 10)
        except (OSError, AttributeError):
            pass
