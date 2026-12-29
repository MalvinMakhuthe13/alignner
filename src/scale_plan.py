"""
Which scalable methods a line-up uses, chosen from the number of photos and the PC.

Small sets get no plan at all and run exactly as before. From `scale_from` photos on
(100 by default) the plan turns on leaner pair selection, batched growth and sparse
bundle adjustment, and sizes memory budgets from the RAM and cores this PC has.

Settings (argument of IncrementalSfM, or environment):
  scalable="auto" | True | False      ALIGNNER_SCALABLE=auto|on|off
  scale_from=100                      ALIGNNER_SCALE_FROM
  feature_cap=None (auto) | 0 (off) | N   ALIGNNER_FEATURE_CAP
  disk_features="auto" | True | False ALIGNNER_DISK_FEATURES=auto|on|off
  clusters="auto" | True | False      ALIGNNER_CLUSTERS=auto|on|off
  ALIGNNER_RAM_GB=16                  pretend this much RAM (for testing)
"""
from __future__ import annotations

import os
from dataclasses import dataclass, asdict
from typing import Optional

SCALE_FROM = 100


def mode(given, env: str, default="auto"):
    """True / False / "auto" from an argument, else the environment, else the default."""
    for v in (given, os.environ.get(env)):
        if v is None or v == "":
            continue
        if isinstance(v, bool):
            return v
        s = str(v).strip().lower()
        if s in ("1", "on", "true", "yes"):
            return True
        if s in ("0", "off", "false", "no"):
            return False
        if s == "auto":
            return "auto"
    return default


def number(given, env: str, default: Optional[int]) -> Optional[int]:
    for v in (given, os.environ.get(env)):
        if v is None or v == "":
            continue
        try:
            n = int(v)
        except (TypeError, ValueError):
            continue
        if n >= 0:
            return n
    return default


def ram_gb() -> tuple:
    """(total, available) RAM in GB. (16, 8) when the system doesn't say."""
    try:
        forced = float(os.environ.get("ALIGNNER_RAM_GB", ""))
        if forced > 0:
            return forced, forced * 0.6
    except ValueError:
        pass
    try:
        info = {}
        with open("/proc/meminfo") as fh:
            for line in fh:
                k, v = line.split(":", 1)
                info[k] = int(v.split()[0]) * 1024 / 1e9
        return info["MemTotal"], info.get("MemAvailable", info["MemTotal"] / 2)
    except (OSError, KeyError, ValueError):
        pass
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ("total", "avail", "pt", "pa", "vt", "va", "ve")]
        m = MS(); m.len = ctypes.sizeof(MS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return m.total / 1e9, m.avail / 1e9
    except Exception:  # noqa: BLE001 - not Windows
        pass
    return 16.0, 8.0


@dataclass
class ScalePlan:
    n: int
    cores: int
    ram_total: float
    ram_free: float
    near: tuple = (1, 2, 3, 4, 6, 8)   # offsets tried for photos taken in order
    far_k: int = 4                     # look-alikes beyond those, per photo (revisits, next strip)
    k: int = 10                        # look-alikes per photo when the order means nothing
    min_degree: int = 4                # photos with fewer verified links get more candidates
    extra_k: int = 8                   # ... this many per round
    extra_rounds: int = 3
    feature_cap: int = 0               # 0: no extra cap
    feature_side: int = 0              # 0: keep feature_max_side
    disk: bool = False
    index_bytes: float = 1.0e9
    ba_obs: int = 300_000
    ba_track: int = 10                 # observations per point inside one refinement
    grow_ratio: float = 1.6            # refine everything when the model grew by this factor
    batch: int = 8                     # photos placed together
    clusters: bool = False
    cluster_size: int = 120
    cluster_overlap: int = 12
    cluster_workers: int = 2

    def describe(self) -> str:
        bits = [f"scalable mode for {self.n} photos ({self.cores} cores, {self.ram_total:.0f} GB RAM)"]
        if self.feature_cap:
            bits.append(f"up to {self.feature_cap:,} features per photo")
        if self.disk:
            bits.append("features kept on disk")
        if self.clusters:
            bits.append(f"built in parts of about {self.cluster_size} photos")
        return ", ".join(bits)

    def as_dict(self) -> dict:
        return asdict(self)


def make_plan(n: int, *, scalable=None, scale_from=None, feature_cap=None, disk_features=None,
              clusters=None, max_features: int = 16000, exhaustive_limit: int = 60,
              cores: Optional[int] = None, ram: Optional[tuple] = None) -> Optional[ScalePlan]:
    """The plan for n photos, or None to run the classic pipeline."""
    on = mode(scalable, "ALIGNNER_SCALABLE")
    start = number(scale_from, "ALIGNNER_SCALE_FROM", SCALE_FROM)
    if on is False or n < 3:
        return None
    if on == "auto" and (n < start or n <= exhaustive_limit):
        return None
    if cores is None:
        from .cpu_threads import budget
        cores = budget()
    total, free = ram if ram is not None else ram_gb()
    # memory this run may spend: at most 6 GB, less on small or busy PCs
    room = max(1.0, min(6.0, 0.4 * total, 0.7 * max(free, 0.3 * total)))
    p = ScalePlan(n=n, cores=cores, ram_total=total, ram_free=free)

    cap = number(feature_cap, "ALIGNNER_FEATURE_CAP", None)
    if cap is None:
        # Work grows with photos x features. Fewer cores or less RAM: cap sooner. Never
        # below 8000 on a 4-core PC with 16 GB: fewer features can cost placed photos.
        # More than the default 16000 asked for ("High detail") is left alone.
        work = n * (4.0 / max(2, min(cores, 16)))
        cap = 0 if work < 300 or max_features > 16000 else 10000 if work < 1000 else 8000
        if cap and room < 3:
            cap = 6000
        if cap and work >= 1000:
            p.feature_side = 2000
    p.feature_cap = cap if 0 < cap < max_features else 0
    feats = p.feature_cap or max_features

    p.index_bytes = min(1.5e9, room * 0.2e9)
    p.ba_obs = int(max(100_000, min(400_000, room * 60_000)))
    disk = mode(disk_features, "ALIGNNER_DISK_FEATURES")
    p.disk = (n * feats * 128 > min(0.5e9, room * 0.1e9)) if disk == "auto" else bool(disk)
    p.batch = int(max(4, min(16, n // 20)))
    cl = mode(clusters, "ALIGNNER_CLUSTERS")
    # Measured up to 1000 photos: no CPU saving over batched growth and more memory
    # (though less drift at 1000), so "auto" leaves it off until tested on real big sets.
    p.clusters = False if cl == "auto" else bool(cl)
    p.cluster_workers = int(max(1, min(cores, room // 1.0, 6)))
    if room < 3:
        p.cluster_size = 80
    return p
