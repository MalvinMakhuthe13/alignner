"""
Auto settings for splat making: pick a tier for this computer from config/hw_presets.json.

    state = get_state()                       # detection + cached speed test, once per process
    cfg = choose(state["hw"], bench=state["bench"])
    result, used, notes = run_adaptive(lambda c: make(c), cfg)

All thresholds and numbers live in the JSON table. choose() is a pure function of its inputs.
"""
from __future__ import annotations

import contextlib
import copy
import gc
import hashlib
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from . import hw_detect

log = logging.getLogger("alignner.hw")

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "config" / "hw_presets.json"
BENCH_VERSION = 1
BACKENDS = {"cpu": "CPU trainer", "brush-gpu": "Brush on the GPU"}

# Used only if the JSON table is missing or broken.
BUILTIN = {
    "version": 0,
    "preset_labels": {"quick": "Quick preview", "balanced": "Balanced", "quality": "Quality"},
    "rules": {"default_tier": "cpu_low", "default_preset": "balanced"},
    "select": [],
    "tiers": {"cpu_low": {"label": "Light CPU", "backend": "cpu", "threads": {"max": 4}, "ram_cap_gb": 5,
                          "pick_points": 40000, "pick_snap_px": 16,
                          "presets": {"quick": {"steps": 0, "resolution": 400, "splat_budget": 300000, "sh_degree": 0},
                                      "balanced": {"steps": 150, "resolution": 400, "splat_budget": 300000, "sh_degree": 0},
                                      "quality": {"steps": 400, "resolution": 480, "splat_budget": 400000, "sh_degree": 1}}}},
}


def home() -> Path:
    return Path(os.environ.get("ALIGNNER_HOME", Path.home() / ".alignner"))


def cache_path() -> Path:
    return home() / "hw_cache.json"


# ───────────────────────────────────────────── the table
def _valid(t: dict) -> dict:
    tiers = t["tiers"]
    if not tiers:
        raise ValueError("no tiers")
    for name, tier in tiers.items():
        if tier.get("backend") not in BACKENDS:
            raise ValueError(f"{name}: unknown backend {tier.get('backend')!r}")
        if not tier.get("presets"):
            raise ValueError(f"{name}: no presets")
        for p in tier["presets"].values():
            for k in ("steps", "resolution", "splat_budget", "sh_degree"):
                int(p.get(k, tier.get(k)))
    return t


def load_table(path=None) -> dict:
    """The user's table if there is one, else the shipped one, else a built-in minimum."""
    tries = [path] if path else [os.environ.get("ALIGNNER_HW_PRESETS"), home() / "hw_presets.json", TABLE]
    for p in tries:
        if not p or not Path(p).exists():
            continue
        try:
            return _valid(json.loads(Path(p).read_text(encoding="utf-8")))
        except Exception as e:  # noqa: BLE001
            log.warning("ignoring preset table %s: %s", p, e)
    return copy.deepcopy(BUILTIN)


def _rule(table: dict, key: str, default):
    return (table.get("rules") or {}).get(key, default)


def preset_label(table: dict, key: str) -> str:
    return (table.get("preset_labels") or {}).get(key, key)


# ───────────────────────────────────────────── choosing
def best_gpu(hw: dict) -> Optional[dict]:
    gpus = [g for g in hw.get("gpus") or [] if g.get("kind") in ("discrete", "integrated")]
    if not gpus:
        return None
    return max(gpus, key=lambda g: (g["kind"] == "discrete", g.get("vram_gb") or 0, g.get("cores") or 0))


def facts(hw: dict) -> dict:
    g = best_gpu(hw) or {}
    return {"gpu_kind": g.get("kind", "none"), "gpu_vendor": g.get("vendor", "none"), "gpu_name": g.get("name", ""),
            "vram_gb": float(g.get("vram_gb") or 0), "shared_gb": float(g.get("shared_gb") or 0),
            "gpu_cores": int(g.get("cores") or 0), "cpu_name": hw.get("cpu", ""),
            "cores": int(hw.get("cores") or hw.get("threads") or 1), "threads": int(hw.get("threads") or 1),
            "ram_gb": float(hw.get("ram_gb") or 0), "avx2": bool(hw.get("avx2")), "avx512": bool(hw.get("avx512")),
            "neon": bool(hw.get("neon")), "os": hw.get("os", ""), "arch": hw.get("arch", "")}


def matches(when: dict, f: dict) -> bool:
    for k, want in (when or {}).items():
        if k in f:
            if (f[k] not in want) if isinstance(want, list) else (f[k] != want):
                return False
            continue
        key, _, op = k.rpartition("_")
        if key not in f:
            return False
        have = f[key]
        if op == "min" and not have >= want:
            return False
        if op == "max" and not have <= want:
            return False
        if op == "match":
            try:
                if not re.search(want, str(have)):
                    return False
            except re.error:
                return False
        elif op not in ("min", "max"):
            return False
    return True


def select_tier(hw: dict, table: dict, bench: Optional[dict] = None, backend: Optional[str] = None
                ) -> Tuple[str, List[str]]:
    tiers, f, notes = table["tiers"], facts(hw), []
    name = None
    for r in table.get("select") or []:
        t = r.get("tier")
        if t in tiers and (backend is None or tiers[t]["backend"] == backend) and matches(r.get("when"), f):
            name = t
            break
    if name is None:
        d = _rule(table, "default_tier", None)
        pool = [t for t in tiers if backend is None or tiers[t]["backend"] == backend] or list(tiers)
        name = d if d in pool else pool[0]
    score = (bench or {}).get("cpu_score")
    b = tiers[name].get("bench") or {}
    if score:
        if b.get("down_to") in tiers and score < b.get("down_below", 0):
            notes.append(f"The speed test was slow ({score:.0f}/s), so lighter settings are used.")
            name = b["down_to"]
        elif b.get("up_to") in tiers and score > b.get("up_above", float("inf")) and matches(b.get("up_when"), f):
            notes.append(f"The speed test was fast ({score:.0f}/s), so higher settings are used.")
            name = b["up_to"]
    return name, notes


def _threads(spec, have: int) -> int:
    if isinstance(spec, (int, float)):
        return max(1, min(int(spec), have))
    spec = spec or {}
    return max(1, min(int(spec.get("max", have)), have - int(spec.get("reserve", 0))))


def _mem_budget(table: dict, backend: str, ram_cap: float) -> int:
    kb = (_rule(table, "kb_per_splat", {}) or {}).get(backend, 4.0)
    return max(int(_rule(table, "min_splat_budget", 50_000)), int(ram_cap * 1024 * 1024 / max(kb, 0.1)))


def choose(hw: dict, table: Optional[dict] = None, bench: Optional[dict] = None, *, tier: Optional[str] = None,
           preset: Optional[str] = None, backend: Optional[str] = None, override: Optional[dict] = None) -> dict:
    """Settings for this computer. tier / preset / backend / override are optional manual choices."""
    table = table or load_table()
    tiers = table["tiers"]
    notes: List[str] = []
    if tier in tiers:
        name, manual = tier, True
    else:
        (name, notes), manual = select_tier(hw, table, bench), False
    if backend in BACKENDS and tiers[name]["backend"] != backend:
        fb = tiers[name].get("fallback_tier")
        if fb in tiers and tiers[fb]["backend"] == backend:
            name = fb
        else:
            name, more = select_tier(hw, table, bench, backend=backend)
            notes = notes + more
    t = tiers[name]
    presets = t["presets"]
    key = next((p for p in (preset, t.get("default_preset"), _rule(table, "default_preset", "balanced"))
                if p in presets), next(iter(presets)))
    p = {**{k: v for k, v in t.items() if k not in ("presets", "bench", "threads")}, **presets[key]}
    have = int(hw.get("threads") or 2)
    total = float(hw.get("ram_gb") or 8)
    avail = float(hw.get("ram_avail_gb") or total)
    reserve = float(_rule(table, "ram_reserve_gb", 2.0))
    cap = min(float(t.get("ram_cap_gb") or total), max(1.0, total - reserve))
    budget = int(p["splat_budget"])
    if not manual:
        # what is free right now, leaving a little for the rest of the computer
        cap = min(cap, max(1.0, avail - min(reserve, 0.1 * total)))
    fits = _mem_budget(table, t["backend"], cap)
    if budget > fits:
        notes.append(f"Splat budget lowered from {budget:,} to {fits:,} to fit the free memory.")
        budget = fits
    cfg = {"tier": name, "tier_label": t.get("label", name), "backend": t["backend"], "preset": key,
           "preset_label": preset_label(table, key), "steps": int(p["steps"]), "resolution": int(p["resolution"]),
           "splat_budget": budget, "sh_degree": int(p["sh_degree"]), "threads": _threads(t.get("threads"), have),
           "ram_cap_gb": round(cap, 2), "crop": int(p.get("crop", 200)), "max_growth": float(p.get("max_growth", 1.4)),
           "pick_points": int(t.get("pick_points") or p.get("pick_points") or 80000),
           "pick_snap_px": int(t.get("pick_snap_px") or p.get("pick_snap_px") or 14),
           "notes": notes, "manual": manual, "level": 0}
    for k, v in (override or {}).items():
        if k in ("steps", "resolution", "splat_budget", "sh_degree", "threads", "crop", "max_growth", "ram_cap_gb") \
                and v is not None:
            cfg[k] = type(cfg[k])(v)
            cfg["manual"] = True
    return cfg


def summary(cfg: dict) -> str:
    return (f"{BACKENDS.get(cfg['backend'], cfg['backend'])}, {cfg['preset_label']} ({cfg['tier_label']}): "
            f"{cfg['steps']:,} steps, {cfg['resolution']} px, up to {cfg['splat_budget']:,} splats, "
            f"SH {cfg['sh_degree']}, {cfg['threads']} threads, {cfg['ram_cap_gb']:.0f} GB RAM cap")


# ───────────────────────────────────────────── speed test and cache
def fingerprint(hw: dict, table: Optional[dict] = None) -> str:
    """Changes when the hardware, a driver, the speed test or the table version changes. Free RAM is left out."""
    gpus = sorted([g.get("name", ""), g.get("kind", ""), g.get("vram_gb") or 0, g.get("driver", "")]
                  for g in hw.get("gpus") or [])
    key = [BENCH_VERSION, (table or {}).get("version"), hw.get("os"), hw.get("cpu"), hw.get("cores"),
           hw.get("threads"), round(float(hw.get("ram_gb") or 0)), hw.get("avx2"), hw.get("avx512"), gpus]
    return hashlib.sha1(json.dumps(key, default=str).encode()).hexdigest()[:16]


def benchmark(seconds: float = 1.5) -> dict:
    """The kind of work the CPU polish does (project, weight, sort, accumulate) on a fixed set.
    cpu_score is rounds per second, from the fastest batch so a passing hiccup doesn't count."""
    import numpy as np
    rng = np.random.default_rng(0)
    n = 200_000
    X = rng.random((n, 3))
    R = np.eye(3) + 0.1
    pix = rng.integers(0, 40000, n)

    def one():
        Y = X @ R.T
        w = np.exp(-0.5 * (Y ** 2).sum(1))
        o = np.argsort(Y[:, 2], kind="stable")
        return np.bincount(pix[o], weights=w[o], minlength=40000)

    one()
    best, rounds, t_all = float("inf"), 0, time.perf_counter()
    while rounds < 3 or time.perf_counter() - t_all < seconds:
        t0 = time.perf_counter()
        for _ in range(3):
            one()
        best = min(best, (time.perf_counter() - t0) / 3)
        rounds += 3
        if time.perf_counter() - t_all > 4 * max(seconds, 0.5):
            break
    return {"cpu_score": round(1.0 / max(best, 1e-9), 2), "seconds": round(time.perf_counter() - t_all, 2),
            "rounds": rounds, "at": time.time()}


def _downgraded(hw: dict, table: dict, bench: dict) -> bool:
    b = table["tiers"][select_tier(hw, table)[0]].get("bench") or {}
    return bool(b.get("down_to")) and (bench.get("cpu_score") or 0) < b.get("down_below", 0)


def cached_benchmark(hw: dict, table: dict, force: bool = False, path: Optional[Path] = None,
                     run: Optional[Callable[[float], dict]] = None) -> Optional[dict]:
    path = Path(path) if path else cache_path()
    fp = fingerprint(hw, table)
    if not force:
        try:
            c = json.loads(path.read_text(encoding="utf-8"))
            if c.get("fingerprint") == fp and isinstance(c.get("bench"), dict):
                # a score low enough to downgrade may have been taken on a busy computer: measure again
                if not _downgraded(hw, table, c["bench"]):
                    return dict(c["bench"], cached=True)
        except (OSError, ValueError, AttributeError):
            pass
    secs = float(_rule(table, "bench_seconds", 1.5))
    b = hw_detect.probe("speed test", lambda: (run or benchmark)(secs), None, timeout=max(10.0, 6 * secs))
    if not b:
        return None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"fingerprint": fp, "bench": b}), encoding="utf-8")
        os.replace(tmp, path)
    except OSError as e:
        log.info("could not save the speed test: %s", e)
    return dict(b, cached=False)


_STATE: Optional[dict] = None
_LOCK = threading.Lock()


def get_state(force: bool = False) -> dict:
    """{"hw", "bench", "table"}: worked out once per process; force=True checks everything again."""
    global _STATE
    with _LOCK:
        if _STATE is None or force:
            table = load_table()
            try:
                hw = hw_detect.detect()
            except Exception:  # noqa: BLE001
                hw = hw_detect.fallback()
            try:
                bench = cached_benchmark(hw, table, force=force)
            except Exception:  # noqa: BLE001
                bench = None
            _STATE = {"hw": hw, "bench": bench, "table": table}
        return _STATE


def start_background() -> None:
    """Begin detecting while the rest of the app starts."""
    if _STATE is None and not _LOCK.locked():
        threading.Thread(target=get_state, name="hw-detect", daemon=True).start()


# ───────────────────────────────────────────── stepping down
def step_down(cfg: dict, table: Optional[dict] = None, why: str = "") -> dict:
    """One level lighter: the tier named in step_down, or a scaled-down copy at the bottom.
    Nothing ever goes up."""
    table = table or load_table()
    tiers = table["tiers"]
    scale = float(_rule(table, "bottom_scale", 0.6))
    floor = int(_rule(table, "min_splat_budget", 50_000))
    new = copy.deepcopy(cfg)
    lower = (tiers.get(cfg["tier"]) or {}).get("step_down")
    t = tiers.get(lower) if lower else None
    if t and t["backend"] == cfg["backend"]:
        p = {**t, **(t["presets"].get(cfg["preset"]) or next(iter(t["presets"].values())))}
        new.update(tier=lower, tier_label=t.get("label", lower),
                   steps=min(cfg["steps"], int(p["steps"])), resolution=min(cfg["resolution"], int(p["resolution"])),
                   splat_budget=min(cfg["splat_budget"], int(p["splat_budget"])),
                   sh_degree=min(cfg["sh_degree"], int(p["sh_degree"])),
                   crop=min(cfg["crop"], int(p.get("crop", cfg["crop"]))),
                   max_growth=min(cfg["max_growth"], float(p.get("max_growth", cfg["max_growth"]))),
                   ram_cap_gb=min(cfg["ram_cap_gb"], float(t.get("ram_cap_gb") or cfg["ram_cap_gb"])))
    if new["splat_budget"] > 0.85 * cfg["splat_budget"]:       # must actually get lighter
        new["splat_budget"] = max(min(floor, cfg["splat_budget"]), int(cfg["splat_budget"] * scale))
        new["resolution"] = min(new["resolution"], max(min(240, cfg["resolution"]), int(cfg["resolution"] * 0.8)))
        new["sh_degree"] = min(new["sh_degree"], max(0, cfg["sh_degree"] - 1))
    new["level"] = cfg.get("level", 0) + 1
    new["notes"] = list(cfg.get("notes") or []) + [
        f"{why or 'Stepped down'}: now up to {new['splat_budget']:,} splats at {new['resolution']} px."]
    return new


def is_oom(e: BaseException, table: Optional[dict] = None) -> bool:
    if isinstance(e, MemoryError):
        return True
    if type(e).__name__ == "BrushStopped":
        return False
    pats = _rule(table or {}, "oom_patterns", ["out of memory", "outofmemory", "failed to allocate",
                                               "insufficient memory", "device lost", "bad_alloc"])
    text = str(e).lower()
    return any(re.search(r"\b" + re.escape(p.lower()) + r"\b", text) for p in pats)


def low_ram_limit(table: dict, total_gb: Optional[float] = None) -> float:
    lim = float(_rule(table, "low_ram_gb", 1.5))
    if total_gb:
        lim = min(lim, max(0.5, float(_rule(table, "low_ram_fraction", 0.08)) * total_gb))
    return lim


# Thermal hook: a callable returning a reason (str) when the computer is throttling, else None.
thermal_hook: Optional[Callable[[], Optional[str]]] = None


def set_thermal_hook(fn: Optional[Callable[[], Optional[str]]]) -> None:
    global thermal_hook
    thermal_hook = fn


def read_thermal(hot_c: float = 95.0) -> Optional[str]:
    """Default hook: CPU temperature where psutil can read it (mostly Linux)."""
    ps = hw_detect._psutil()
    try:
        temps = ps.sensors_temperatures() if ps is not None and hasattr(ps, "sensors_temperatures") else {}
        cur = [s.current for k in ("coretemp", "k10temp", "zenpower", "cpu_thermal") for s in temps.get(k, [])]
        if cur and max(cur) >= hot_c:
            return f"The CPU is at {max(cur):.0f} °C"
    except Exception:  # noqa: BLE001
        pass
    return None


class Monitor:
    """Watched while a run goes on. check() returns "memory", "heat" or None."""

    def __init__(self, table: Optional[dict] = None, total_gb: Optional[float] = None,
                 free: Optional[Callable[[], Optional[float]]] = None,
                 thermal: Optional[Callable[[], Optional[str]]] = None, every: float = 2.0):
        table = table or load_table()
        self.limit = low_ram_limit(table, total_gb)
        self.free = free or hw_detect.available_ram_gb
        hot = float(_rule(table, "hot_c", 95))
        self.thermal = thermal or (lambda: thermal_hook() if thermal_hook else read_thermal(hot))
        self.slow = float(_rule(table, "slowdown_factor", 2.5))
        self.every, self._last, self._state = every, -1e9, None
        self._times: List[float] = []
        self.events: List[str] = []

    def check(self, step_seconds: Optional[float] = None) -> Optional[str]:
        if step_seconds:
            self._times.append(step_seconds)
        now = time.monotonic()
        if now - self._last < self.every:
            return self._state
        self._last = now
        state, why = None, None
        try:
            free = self.free()
            if free is not None and free < self.limit:
                state, why = "memory", f"Free memory fell to {free:.1f} GB"
            else:
                why = self.thermal()
                t = self._times
                if not why and len(t) >= 20:
                    early, late = sorted(t[:10])[5], sorted(t[-10:])[5]
                    if late > self.slow * early:
                        why = "Steps slowed down a lot (possible overheating)"
                state = "heat" if why else None
        except Exception:  # noqa: BLE001
            state = None
        if state and state != self._state:
            self.events.append(why)
        self._state = state
        return state


def run_adaptive(fn: Callable[[dict], object], cfg: dict, table: Optional[dict] = None, *,
                 free: Optional[Callable[[], Optional[float]]] = None, total_gb: Optional[float] = None,
                 thermal: Optional[Callable[[], Optional[str]]] = None, retries: Optional[int] = None):
    """fn(cfg), stepping down first if memory is short or the computer is hot, and again after an
    out-of-memory error. Returns (result, cfg used, notes)."""
    table = table or load_table()
    free = free or hw_detect.available_ram_gb
    start = len(cfg.get("notes") or [])
    try:
        avail = free()
    except Exception:  # noqa: BLE001
        avail = None
    if avail is not None and avail < low_ram_limit(table, total_gb):
        cfg = step_down(cfg, table, f"Only {avail:.1f} GB of memory was free")
    try:
        hot = (thermal or thermal_hook or (lambda: read_thermal(float(_rule(table, "hot_c", 95)))))()
    except Exception:  # noqa: BLE001
        hot = None
    if hot:
        cfg = step_down(cfg, table, hot)
    left = int(_rule(table, "max_step_downs", 2)) if retries is None else retries
    while True:
        try:
            return fn(cfg), cfg, cfg["notes"][start:]
        except Exception as e:  # noqa: BLE001
            if left <= 0 or not is_oom(e, table):
                raise
            e.__traceback__ = None
        left -= 1
        gc.collect()
        cfg = step_down(cfg, table, "Ran out of memory")


# ───────────────────────────────────────────── handing settings to the makers
@contextlib.contextmanager
def thread_limit(n: Optional[int]):
    """Hold OpenCV (and BLAS, where threadpoolctl is installed) to n threads for a while."""
    if not n:
        yield
        return
    import cv2
    old = cv2.getNumThreads()
    cv2.setNumThreads(int(n))
    lim = None
    try:
        from threadpoolctl import threadpool_limits
        lim = threadpool_limits(limits=int(n))
    except Exception:  # noqa: BLE001
        lim = None
    try:
        yield
    finally:
        cv2.setNumThreads(old)
        if lim is not None:
            lim.restore_original_limits()


def cpu_kwargs(cfg: dict, table: Optional[dict] = None) -> dict:
    """Arguments for splat_make.splats_from_export."""
    table = table or load_table()
    return {"polish_steps": cfg["steps"], "polish_width": cfg["resolution"], "polish_crop": cfg["crop"],
            "max_growth": cfg["max_growth"], "splat_budget": cfg["splat_budget"], "sh_degree": cfg["sh_degree"],
            "threads": cfg["threads"], "seed_share": float(_rule(table, "seed_share", 0.8))}


def brush_kwargs(cfg: dict, table: Optional[dict] = None) -> dict:
    """What brush_job passes on to brush_run.train."""
    table = table or load_table()
    return {"steps": max(500, cfg["steps"]), "max_resolution": cfg["resolution"], "max_splats": cfg["splat_budget"],
            "sh_degree": cfg["sh_degree"],
            "seed_budget": min(cfg["splat_budget"], int(_rule(table, "brush_seed_max", 80_000)))}
