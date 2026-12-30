"""Compatibility adapter for the hardware auto-tuning API used by older jobs/tests."""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

from . import hw_tier

ROOT = Path(__file__).resolve().parents[1]
TABLE = str(hw_tier.SHIPPED)


def load_table(path):
    if path is None:
        path = TABLE
    return json.loads(Path(path).read_text(encoding="utf-8"))


def available_ram_gb():
    value = hw_tier.free_ram_gb()
    return float(value if value is not None else hw_tier.total_ram_gb())


hw_detect = SimpleNamespace(available_ram_gb=available_ram_gb)


def _tier_name(tier):
    names = {
        "cpu_low": "cpu",
        "cpu_mid": "igpu",
        "cpu_high": "igpu",
        "igpu": "igpu",
        "dgpu_entry": "entry",
        "dgpu_mainstream": "mid",
        "dgpu_high": "high",
    }
    return names.get(tier or "", tier or "")


def choose(hw, table, tier=None, override=None):
    override = dict(override or {})
    ram_gb = float(hw.get("ram_gb", 16))
    ram_avail_gb = float(hw.get("ram_avail_gb", ram_gb))
    threads = int(hw.get("threads", os.cpu_count() or 4))

    chosen = _tier_name(tier)
    if chosen not in ("cpu", "igpu", "entry", "mid", "high"):
        gpus = hw.get("gpus") or []
        first = gpus[0] if gpus else {}
        vram = float(first.get("vram_gb", 0)) if isinstance(first, dict) else 0.0
        if vram >= 11:
            chosen = "high"
        elif vram >= 4.5:
            chosen = "mid"
        elif vram > 0:
            chosen = "entry"
        elif gpus:
            chosen = "igpu"
        else:
            chosen = "cpu"

    presets = table["presets"]
    preset_name = override.pop("preset", "balanced")
    if preset_name not in presets:
        preset_name = table["default_preset"]
    spec = table["tiers"][chosen]
    brush_spec = table["tiers"].get(spec.get("brush_like", chosen), spec)
    preset = brush_spec["presets"][preset_name]

    cfg = {
        "tier": chosen,
        "threads": threads,
        "ram_gb": ram_gb,
        "ram_avail_gb": ram_avail_gb,
        "splat_budget": int(preset["max_splats"]),
        "max_splats": int(preset["max_splats"]),
        "steps": int(preset["steps"]),
        "resolution": int(preset["max_resolution"]),
        "crop": 0,
        "sh_degree": int(preset["sh_degree"]),
        "label": spec.get("label", chosen),
        "preset_label": presets[preset_name],
        "growth_share": float(preset["growth_stop_iter"]) / float(preset["steps"]),
        "min_growth_stop": int(spec.get("min_growth_stop", 0)),
        "preview_saves": int(preset["preview_saves"]),
        "small_first": spec.get("small_first", [[0.25, 0.15], [0.5, 0.2], [1, 0.65]]),
        "extra": [],
        "use_card_ceiling": bool(spec.get("use_card_ceiling", False)),
        "stall_seconds": float(spec.get("stall_seconds", 600)),
        "critical_ram_gb": float(table["safety"]["critical_free_ram_gb"]) if spec.get("ram_guard") else 0.0,
        "critical_seconds": float(table["safety"].get("critical_seconds", 30)),
        "auto": True,
        "cpu": False,
        "preset": preset_name,
    }
    cfg.update({key: override[key] for key in ("splat_budget", "steps", "resolution", "crop", "sh_degree") if key in override})
    if "splat_budget" in override:
        cfg["max_splats"] = int(override["splat_budget"])
    return cfg


def cpu_kwargs(cfg, table):
    del table
    return {
        "polish_steps": int(cfg.get("steps", 0)),
        "polish_width": int(cfg.get("resolution", 480)),
        "polish_crop": int(cfg.get("crop", 0)),
        "splat_budget": int(cfg.get("splat_budget", 0) or 0),
        "sh_degree": int(cfg.get("sh_degree", 0)),
        "threads": int(cfg.get("threads", 0) or 0),
    }


@contextlib.contextmanager
def thread_limit(threads):
    import cv2

    old = cv2.getNumThreads()
    cv2.setNumThreads(max(1, int(threads)))
    try:
        yield
    finally:
        cv2.setNumThreads(old)
