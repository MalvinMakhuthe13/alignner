"""Hardware detection fallbacks, tier choice, the cached speed test and stepping down."""
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import hw_adapt as A, hw_detect as H  # noqa: E402


def machine(**kw):
    hw = {"os": "Windows", "arch": "amd64", "cpu": "Intel(R) Core(TM) i5-7500 CPU @ 3.40GHz", "cores": 4,
          "threads": 4, "avx2": True, "avx512": False, "neon": False, "ram_gb": 15.9, "ram_avail_gb": 11.0,
          "gpus": [dict(H.gpu("Intel(R) HD Graphics 630", vid=0x8086, vram_gb=1.0), shared_gb=8.0)], "notes": []}
    hw.update(kw)
    return hw


def gamer(vram=8.0, name="NVIDIA GeForce RTX 4060"):
    return machine(cpu="AMD Ryzen 5 5600", cores=6, threads=12, ram_gb=32.0, ram_avail_gb=24.0,
                   gpus=[H.gpu(name, vram_gb=vram)])


@pytest.fixture
def table():
    t = A.load_table(A.TABLE)
    assert t is not A.BUILTIN and t["version"] >= 1
    return t


# ── detection fallbacks
def test_missing_tools_give_nothing(monkeypatch):
    monkeypatch.setattr(H.shutil, "which", lambda *_: None)
    monkeypatch.setattr(H.importlib.util, "find_spec", lambda *_: None)
    assert H.run_tool(["nvidia-smi"]) is None
    assert H.nvidia_gpus() == [] and H.windows_gpus() == [] and H.mac_gpus() == [] and H.wgpu_gpus() == []
    assert H.linux_gpus("/does/not/exist") == []


def test_tool_timeout_and_crash_are_swallowed(monkeypatch):
    monkeypatch.setattr(H.shutil, "which", lambda x: x)

    def slow(cmd, **kw):
        assert kw["timeout"] > 0
        raise subprocess.TimeoutExpired(cmd, kw["timeout"])
    monkeypatch.setattr(H.subprocess, "run", slow)
    assert H.nvidia_gpus() == [] and H.windows_gpus() == []

    def gone(cmd, **kw):
        raise OSError("nope")
    monkeypatch.setattr(H.subprocess, "run", gone)
    assert H.run_tool(["x"]) is None


def test_probe_hang_and_error_fall_back():
    stop, notes = threading.Event(), []
    t0 = time.time()
    assert H.probe("hang", lambda: stop.wait(5), "safe", 0.1, notes) == "safe"
    stop.set()
    assert time.time() - t0 < 2
    assert H.probe("boom", lambda: 1 / 0, 7, 1, notes) == 7
    assert len(notes) == 2


@pytest.mark.parametrize("system", ["Windows", "Linux", "Darwin"])
def test_detect_survives_every_probe_failing(monkeypatch, system):
    def boom(*a, **k):
        raise RuntimeError("broken")
    monkeypatch.setattr(H, "_system", lambda: system)
    for f in ("cpu_counts", "cpu_name", "simd_flags", "memory", "nvidia_gpus", "windows_gpus", "linux_gpus",
              "mac_gpus", "wgpu_gpus"):
        monkeypatch.setattr(H, f, boom)
    hw = H.detect(timeout=1)
    assert hw["ram_gb"] == H.FALLBACK_RAM_GB and hw["gpus"] == [] and hw["threads"] >= 1
    assert not hw["avx2"] and len(hw["notes"]) >= 5
    assert A.choose(hw, A.load_table(A.TABLE))["backend"] == "cpu"


def test_without_psutil_and_with_broken_psutil(monkeypatch):
    monkeypatch.setattr(H, "_psutil", lambda: None)
    c, t = H.cpu_counts()
    assert 1 <= c <= t
    if sys.platform.startswith("linux"):
        total, avail = H.memory()
        assert 0 < avail <= total
    monkeypatch.setattr(H, "_psutil", lambda: object())
    assert H.cpu_counts() == (c, t)


def test_real_detection_is_sane():
    hw = H.detect()
    assert hw["threads"] >= hw["cores"] >= 1 and hw["ram_gb"] > 0 and isinstance(hw["gpus"], list)
    assert "RAM" in H.describe(hw)


# ── parsing per OS
def test_windows_hd630_is_integrated(monkeypatch):
    row = {"Name": "Intel(R) HD Graphics 630", "AdapterRAM": 1073741824,
           "PNPDeviceID": "PCI\\VEN_8086&DEV_5912", "DriverVersion": "31.0"}
    monkeypatch.setattr(H, "run_tool", lambda cmd, timeout=5: json.dumps(row) if cmd[0] == "powershell" else None)
    monkeypatch.setattr(H, "_win_registry_vram", lambda: {})
    monkeypatch.setattr(H, "_system", lambda: "Windows")
    monkeypatch.setattr(H, "wgpu_gpus", lambda: [])
    (g,) = H.detect_gpus()
    assert g["kind"] == "integrated" and g["vendor"] == "intel" and g["vram_gb"] is None


def test_windows_registry_beats_capped_wmi_and_merges_nvidia(monkeypatch):
    rows = [{"Name": "AMD Radeon RX 6700 XT", "AdapterRAM": 4293918720, "PNPDeviceID": "PCI\\VEN_1002&DEV_73DF"},
            {"Name": "Microsoft Basic Display Adapter", "AdapterRAM": 0, "PNPDeviceID": ""}]
    monkeypatch.setattr(H, "run_tool", lambda cmd, timeout=5: json.dumps(rows))
    monkeypatch.setattr(H, "_win_registry_vram", lambda: {"amd radeon rx 6700 xt": 12.0})
    g = H.windows_gpus()
    assert g[0]["kind"] == "discrete" and g[0]["vram_gb"] == 12.0 and g[1]["kind"] == "software"
    m = H.merge_gpus([[H.gpu("NVIDIA GeForce RTX 3060", vram_gb=12, source="nvidia-smi")],
                      [H.gpu("NVIDIA Corporation GA106", vid=0x10DE, source="sysfs")]])
    assert len(m) == 1 and m[0]["vram_gb"] == 12


def test_linux_sysfs_and_lspci(monkeypatch, tmp_path):
    d = tmp_path / "card0" / "device"
    d.mkdir(parents=True)
    (d / "vendor").write_text("0x1002\n")
    (d / "device").write_text("0x73ff\n")
    (d / "mem_info_vram_total").write_text(str(8 * H.GB))
    monkeypatch.setattr(H, "run_tool", lambda cmd, timeout=5:
                        "0000:00:02.0 VGA compatible controller [0300]: Intel Corporation HD Graphics 630 [8086:5912] (rev 04)\n")
    kinds = sorted(g["kind"] for g in H.linux_gpus(str(tmp_path)))
    assert kinds == ["discrete", "integrated"]


def test_mac_and_wgpu(monkeypatch):
    mac = {"SPDisplaysDataType": [{"sppci_model": "Apple M2", "spdisplays_vendor": "sppci_vendor_Apple", "sppci_cores": "10"}]}
    monkeypatch.setattr(H, "run_tool", lambda cmd, timeout=5: json.dumps(mac))
    (g,) = H.mac_gpus()
    assert g["vendor"] == "apple" and g["kind"] == "integrated" and g["cores"] == 10
    monkeypatch.setattr(H.importlib.util, "find_spec", lambda *_: object())
    ads = [{"name": "llvmpipe", "type": "CPU"}, {"name": "Radeon RX 6600", "vendor_id": 0x1002, "type": "DiscreteGPU"}]
    monkeypatch.setattr(H, "run_tool", lambda cmd, timeout=5: json.dumps(ads))
    assert [g["kind"] for g in H.wgpu_gpus()] == ["software", "discrete"]


@pytest.mark.parametrize("name,kind", [
    ("Intel(R) UHD Graphics 620", "integrated"), ("Intel(R) Iris(R) Xe Graphics", "integrated"),
    ("Intel(R) Arc(TM) A750 Graphics", "discrete"), ("Intel(R) Arc(TM) 140V GPU (16GB)", "integrated"),
    ("AMD Radeon(TM) Graphics", "integrated"), ("AMD Radeon 780M Graphics", "integrated"),
    ("AMD Radeon RX 6600", "discrete"), ("NVIDIA GeForce GTX 1650", "discrete")])
def test_classify(name, kind):
    assert H.gpu(name, vram_gb=2.0)["kind"] == kind


# ── tiers
def test_table_is_complete(table):
    for t in ("cpu_low", "cpu_mid", "igpu", "dgpu_entry", "dgpu_mainstream", "dgpu_high"):
        assert set(table["tiers"][t]["presets"]) == {"quick", "balanced", "quality"}
        cfg = A.choose(machine(), table, tier=t)
        for k in ("backend", "steps", "resolution", "splat_budget", "sh_degree", "threads", "ram_cap_gb"):
            assert k in cfg


def test_i5_7500_uses_cpu_balanced(table):
    cfg = A.choose(machine(), table, {"cpu_score": 20})
    assert (cfg["tier"], cfg["backend"], cfg["preset_label"], cfg["threads"]) == ("cpu_mid", "cpu", "Balanced", 4)
    assert cfg["steps"] == 300 and cfg["splat_budget"] == table["tiers"]["cpu_mid"]["presets"]["balanced"]["splat_budget"]
    assert "integrated" in H.describe(machine()) and "no dedicated GPU" in H.describe(machine())
    assert A.choose(machine(), table, backend="brush-gpu")["tier"] == "igpu"


def test_mainstream_dgpu(table):
    cfg = A.choose(gamer(), table)
    assert (cfg["tier"], cfg["backend"], cfg["preset"]) == ("dgpu_mainstream", "brush-gpu", "balanced")
    b = A.brush_kwargs(cfg, table)
    assert b["max_splats"] == cfg["splat_budget"] and b["max_resolution"] == cfg["resolution"]
    assert A.choose(gamer(), table, backend="cpu")["backend"] == "cpu"


@pytest.mark.parametrize("hw,tier", [
    (machine(threads=2, cores=2), "cpu_low"), (machine(ram_gb=8.0), "cpu_low"),
    (machine(threads=16, ram_gb=32.0, gpus=[]), "cpu_high"),
    (gamer(4.0, "NVIDIA GeForce GTX 1650"), "dgpu_entry"), (gamer(None), "dgpu_entry"),
    (gamer(12.0, "NVIDIA GeForce RTX 4070"), "dgpu_high"), (gamer(1.0, "NVIDIA GeForce GT 710"), "cpu_high"),
    (machine(gpus=[H.gpu("Apple M2")]), "igpu")])
def test_other_tiers(table, hw, tier):
    assert A.choose(hw, table)["tier"] == tier


def test_new_hardware_needs_only_json(table, tmp_path):
    table["tiers"]["future"] = dict(table["tiers"]["dgpu_high"], label="Future")
    table["select"].insert(0, {"tier": "future", "when": {"gpu_name_match": "RTX 9090"}})
    p = tmp_path / "t.json"
    p.write_text(json.dumps(table))
    assert A.choose(gamer(24, "NVIDIA GeForce RTX 9090"), A.load_table(p))["tier"] == "future"
    p.write_text("{broken")
    assert A.choose(machine(), A.load_table(p))["backend"] == "cpu"


def test_bench_and_memory_refine(table):
    assert A.choose(machine(), table, {"cpu_score": 2})["tier"] == "cpu_low"
    tight = A.choose(machine(ram_avail_gb=2.5), table)
    assert tight["splat_budget"] < A.choose(machine(), table)["splat_budget"] and tight["notes"]
    o = A.choose(machine(), table, preset="quality", override={"steps": 123})
    assert o["steps"] == 123 and o["preset"] == "quality"


def test_benchmark_cache_follows_fingerprint(table, tmp_path):
    calls = []
    run = lambda s: calls.append(s) or {"cpu_score": 30.0}  # noqa: E731
    p = tmp_path / "c" / "hw.json"
    assert not A.cached_benchmark(machine(), table, path=p, run=run)["cached"]
    assert A.cached_benchmark(machine(ram_avail_gb=3.0), table, path=p, run=run)["cached"]
    assert len(calls) == 1
    A.cached_benchmark(gamer(), table, path=p, run=run)
    A.cached_benchmark(gamer(), table, force=True, path=p, run=run)
    assert len(calls) == 3
    slow = lambda s: {"cpu_score": 1.0}  # noqa: E731
    A.cached_benchmark(machine(), table, path=p, run=slow)
    assert A.cached_benchmark(machine(), table, path=p, run=run)["cpu_score"] == 30.0   # a slow score is rechecked
    assert A.cached_benchmark(gamer(), table, path=p, run=lambda s: 1 / 0) is None
    assert A.benchmark(0.05)["cpu_score"] > 0


# ── stepping down
def test_step_down_on_memory_error(table):
    cfg = A.choose(machine(), table)
    seen = []

    def fn(c):
        seen.append(c["tier"])
        if len(seen) == 1:
            raise MemoryError()
        return "ok"
    r, used, notes = A.run_adaptive(fn, cfg, table, free=lambda: 10.0, thermal=lambda: None)
    assert r == "ok" and seen == ["cpu_mid", "cpu_low"] and used["splat_budget"] < cfg["splat_budget"] and notes
    low = A.step_down(used, table)
    assert low["splat_budget"] < used["splat_budget"]

    def always(c):
        raise MemoryError()
    with pytest.raises(MemoryError):
        A.run_adaptive(always, cfg, table, free=lambda: 10.0, thermal=lambda: None)

    def bad(c):
        seen.append("bad")
        raise ValueError("no room")
    with pytest.raises(ValueError):
        A.run_adaptive(bad, cfg, table, free=lambda: 10.0, thermal=lambda: None)
    assert seen.count("bad") == 1
    assert A.is_oom(RuntimeError("wgpu error: Out of Memory"), table)


def test_step_down_on_low_ram_and_heat(table, monkeypatch):
    cfg = A.choose(gamer(), table)
    _, used, _ = A.run_adaptive(lambda c: c, cfg, table, free=lambda: 0.5, total_gb=32, thermal=lambda: None)
    assert used["tier"] == "dgpu_entry"
    monkeypatch.setattr(A, "thermal_hook", lambda: "Too hot")
    _, used, notes = A.run_adaptive(lambda c: c, cfg, table, free=lambda: 20.0, total_gb=32)
    assert used["tier"] == "dgpu_entry" and "Too hot" in notes[0]
    assert A.Monitor(table, 16, free=lambda: 0.2, every=0).check() == "memory"
    assert A.Monitor(table, 16, free=lambda: 8.0, every=0).check() == "heat"
    m = A.Monitor(table, 16, free=lambda: 8.0, thermal=lambda: None, every=0)
    states = [m.check(s) for s in [1.0] * 10 + [4.0] * 10]
    assert states[0] is None and states[-1] == "heat" and len(m.events) == 1
