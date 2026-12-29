"""Brush settings fitted to the computer: tiers, presets, arguments and remembering (made-up hardware)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import brush_run, hw_tier as H  # noqa: E402


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(brush_run, "SETTINGS", tmp_path / "home" / "settings.json")
    monkeypatch.delenv("ALIGNNER_TIER", raising=False)
    monkeypatch.delenv("ALIGNNER_TIERS", raising=False)


HD630 = ("Intel(R) HD Graphics 630", "Intel", 0.125, 7.9)


def pc(*gpus, ram=15.9, threads=4, free=10.0, disk=100.0):
    return H.Hardware([H.adapter(*g) for g in gpus], ram, free, threads, disk, "C:/Temp", "TEST-PC")


MACHINES = {
    "igpu": pc(HD630, ("Microsoft Basic Render Driver", "Microsoft", 0)),
    "entry": pc(HD630, ("NVIDIA GeForce GTX 1650", "NVIDIA", 3.9), threads=8),
    "mid": pc(("AMD Radeon RX 6600", "AMD", 7.98), ram=16, threads=12),
    "high": pc(("NVIDIA GeForce RTX 4070", "NVIDIA", 11.99), ram=32, threads=16),
    "cpu": pc(("Microsoft Basic Render Driver", "Microsoft", 0), threads=8),
}


@pytest.mark.parametrize("tier", list(MACHINES))
def test_each_machine_gets_its_tier(tier):
    p = H.plan(MACHINES[tier])
    assert p["tier"] == tier and p["auto"] and p["preset"] == "balanced"
    assert p["cpu"] == (tier == "cpu")
    assert "Auto: " in H.summary(p) and p["label"] in H.summary(p)


@pytest.mark.parametrize("preset,args", [
    ("fast", "--total-steps 3000 --max-resolution 800 --sh-degree 0 --max-splats 250000 --growth-stop-iter 2250"),
    ("balanced", "--total-steps 8000 --max-resolution 1024 --sh-degree 1 --max-splats 350000 --growth-stop-iter 6000"),
    ("max", "--total-steps 15000 --max-resolution 1200 --sh-degree 1 --max-splats 500000 --growth-stop-iter 11250"),
])
def test_hd630_presets(preset, args):
    p = H.plan(MACHINES["igpu"], preset=preset)
    assert " ".join(H.full_args(p)) == args
    assert [s for _, s in p["small_first"]] == [0.15, 0.20, 0.65]
    assert p["one_job_at_a_time"] and not p["low_priority"] and p["critical_ram_gb"] > 0


@pytest.mark.parametrize("tier", list(MACHINES))
@pytest.mark.parametrize("preset", ["fast", "balanced", "max"])
def test_every_tier_builds_capped_args(tier, preset):
    p = H.plan(MACHINES[tier], preset=preset)
    a = H.full_args(p, "--total-train-iters")
    d = dict(zip(a[::2], map(int, a[1::2])))
    assert d["--total-train-iters"] == p["steps"] and d["--max-resolution"] == p["max_resolution"]
    assert d["--max-splats"] > p["start_points"] and 0 < d["--growth-stop-iter"] <= p["steps"]
    full_from = sum(s for _, s in p["small_first"][:-1]) * p["steps"]
    assert d["--growth-stop-iter"] > full_from                      # splats still grow at full size
    json.dumps(p)


def test_a_dedicated_card_gets_more_than_built_in_graphics():
    a, b, c = (H.plan(MACHINES[t]) for t in ("igpu", "entry", "mid"))
    assert a["max_resolution"] < b["max_resolution"] < c["max_resolution"]
    assert a["max_splats"] < b["max_splats"] < c["max_splats"] and a["sh_degree"] < c["sh_degree"]
    assert (c["steps"], c["max_resolution"], c["sh_degree"], c["start_points"]) == (30000, 1920, 3, 300000)
    assert MACHINES["entry"].gpu.vendor == "NVIDIA"


def test_args_respect_the_build_the_person_and_the_card():
    mid, igpu = H.plan(MACHINES["mid"]), H.plan(MACHINES["igpu"])
    assert "--growth-stop-iter" not in H.brush_args(igpu, 8000, flags={"--max-splats", "--sh-degree"})
    assert "--max-splats" not in H.brush_args(igpu, 8000, given=["--max-splats", "900"])
    assert H.brush_args(mid, 30000, card_cap=2_750_000)[3] == "2750000"        # NVIDIA keeps its own ceiling
    assert H.brush_args(igpu, 8000, card_cap=2_750_000)[3] == "350000"
    assert H.brush_args(igpu, 8000, start_count=400_000)[3] == "400000"
    assert H.brush_args(igpu, 10000)[5] == "7500"                               # follows a changed step count
    assert H.brush_args(mid, 5000)[5] == "5000"


@pytest.mark.parametrize("name,gb,kind", [
    ("Intel(R) UHD Graphics 620", 0.125, "integrated"), ("Intel(R) Arc(TM) A770 Graphics", 16, "discrete"),
    ("Intel(R) Arc(TM) 140V GPU (16GB)", 0.125, "integrated"), ("AMD Radeon(TM) Graphics", 2, "integrated"),
    ("AMD Radeon 780M Graphics", 4, "integrated"), ("Radeon RX 580 Series", 8, "discrete"),
    ("Apple M2", 0, "unified"), ("llvmpipe (LLVM 15)", 0, "software"), ("Mystery 3D", 0, "unknown"),
])
def test_kinds_of_graphics(name, gb, kind):
    assert H.adapter(name, vram_gb=gb).kind == kind


def test_ram_changes_the_settings():
    small = H.plan(pc(HD630, ram=7.8))
    assert (small["steps"], small["max_resolution"], small["max_splats"]) == (6000, 768, 200000)
    assert H.plan(pc(HD630, ram=16.2))["max_splats"] == 350000
    assert H.plan(pc(HD630, ram=32))["max_splats"] == 450000


def test_override_and_own_table(tmp_path, monkeypatch):
    p = H.plan(MACHINES["igpu"], "mid", "max")
    assert p["tier"] == "mid" and not p["auto"] and H.summary(p).startswith("Chosen")
    monkeypatch.setenv("ALIGNNER_TIER", "entry")
    assert H.default_choice() == "entry"
    cfg = json.loads(H.SHIPPED.read_text(encoding="utf-8"))
    cfg["rules"].insert(0, {"kind": "discrete", "min_vram_gb": 20, "tier": "mid"})
    own = tmp_path / "own.json"
    own.write_text(json.dumps(cfg))
    monkeypatch.setenv("ALIGNNER_TIERS", str(own))
    assert H.choose_tier(pc(("NVIDIA Future", "NVIDIA", 24))) == "mid"
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    monkeypatch.setenv("ALIGNNER_TIERS", str(bad))
    assert H.choose_tier(pc(("NVIDIA Future", "NVIDIA", 24))) == "high"


def test_stepping_down_and_remembering():
    hw = MACHINES["mid"]
    low = H.lighter(H.plan(hw))
    assert low["tier"] == "entry" and low["auto"]
    assert H.lighter(H.plan(hw, "igpu"))["preset"] == "fast"
    assert H.lighter(H.plan(hw, "igpu", "fast")) is None and H.lighter(H.plan(MACHINES["cpu"])) is None
    H.remember(H.plan(hw, "entry"), lowered=True)                  # a hand-picked tier isn't kept
    assert H.plan(hw)["tier"] == "mid"
    H.remember(low, lowered=True)
    again = H.plan(hw)
    assert again["tier"] == "entry" and "lowered" in H.summary(again)
    H.remember(again)
    assert H.plan(hw)["tier"] == "entry"
    H.forget(hw.key)
    assert H.plan(hw)["tier"] == "mid"
    H.remember(H.lighter(H.plan(MACHINES["igpu"])), lowered=True, lighter_preset=True)
    assert H.plan(MACHINES["igpu"])["preset"] == "fast"


def test_failures_and_warnings():
    assert H.failure_kind("wgpu error: Out of Memory") == "memory"
    assert H.failure_kind("Error: DeviceLost") == "memory"
    assert H.failure_kind("No possible adapter available for backend") == "unsupported"
    assert H.failure_kind("dataset not found") == ""
    hw = pc(HD630, free=3.5, disk=4)
    assert len(H.warnings(hw, H.plan(hw))) == 2 and not H.warnings(MACHINES["igpu"], H.plan(MACHINES["igpu"]))


def test_watchdog():
    w = H.Watch(stall=100)
    assert not w.update(0, 0) and not w.update(150, 0)             # loading gets longer
    assert not w.update(160, 200) and not w.update(250, 200)
    assert "no progress" in w.update(270, 200)
    w = H.Watch(stall=100)
    for t, m in ((0, 0), (10, 1), (90, 2)):
        w.update(t, m)
    assert not w.update(400, 2) and w.update(460, 2)               # slow graphics get more time
    free = [0.5]
    w = H.Watch(critical=1.0, hold=30, read=lambda: free[0])
    assert not w.update(0, 0) and not w.update(20, 1)
    free[0] = 4
    assert not w.update(25, 2)
    free[0] = 0.5
    assert not w.update(30, 3) and "memory" in w.update(60, 4)


def test_detection_probes(tmp_path, monkeypatch):
    for card, slot, vid, vram in (("card0", "0000:00:02.0", "0x8086", None), ("card1", "0000:03:00.0", "0x1002", 8)):
        dev = tmp_path / "pci" / slot
        dev.mkdir(parents=True)
        (dev / "vendor").write_text(vid)
        if vram:
            (dev / "mem_info_vram_total").write_text(str(vram * 2 ** 30))
        (tmp_path / "drm" / card).mkdir(parents=True)
        try:
            (tmp_path / "drm" / card / "device").symlink_to(dev)
        except OSError:
            pytest.skip("no symlinks here")
    monkeypatch.setattr(H.shutil, "which", lambda n: None)
    got = H.linux_adapters(tmp_path / "drm")
    assert [a.kind for a in got] == ["integrated", "discrete"] and got[1].vram_gb == 8

    def broken():
        raise OSError("no dxgi")
    monkeypatch.setattr(H.platform, "system", lambda: "Windows")
    monkeypatch.setattr(H, "dxgi_adapters", broken)
    monkeypatch.setattr(H, "_run", lambda cmd, timeout=8: json.dumps({"Name": HD630[0], "AdapterRAM": 2 ** 30}))
    assert [(a.kind, a.source) for a in H.find_adapters()] == [("integrated", "WMI")]
    monkeypatch.setattr(H, "nvidia_adapters", lambda: [H.adapter("NVIDIA RTX", "NVIDIA", 12)])
    monkeypatch.setattr(H, "_FOUND", None)
    hw = H.detect(tmp_path / "not" / "yet")
    assert hw.disk_free_gb > 0 and hw.threads >= 1 and H.choose_tier(hw) == "high"
