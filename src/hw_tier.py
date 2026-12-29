"""
Fits Brush to the computer Alignner runs on.

detect() looks at the graphics, memory, processor threads and free disk space. plan() turns that into
Brush settings, using the table in brush_tiers.json. Tiers depend on the kind of graphics and how much
memory it has, not on model names, so a graphics card bought later is picked up without new code.

    python -m src.hw_tier          # what this computer has and what Alignner would use

Override with ALIGNNER_TIER=auto|cpu|igpu|entry|mid|high. A copy of the table at
~/.alignner/brush_tiers.json (or ALIGNNER_TIERS=path) replaces the one shipped here.
"""
from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from . import room

SHIPPED = Path(__file__).with_name("brush_tiers.json")
IS_WIN = os.name == "nt"
VENDORS = {0x8086: "Intel", 0x10DE: "NVIDIA", 0x1002: "AMD", 0x1022: "AMD", 0x106B: "Apple",
           0x1414: "Microsoft", 0x5143: "Qualcomm", 0x4D4F4351: "Qualcomm"}
LOOK_EVERY = 5.0                             # seconds between memory readings
NO_WINDOW = {"creationflags": 0x08000000} if IS_WIN else {}


def _home() -> Path:
    from . import brush_run
    return Path(brush_run.SETTINGS).parent


# ───────────────────────────────────────────── the table
_CFG: dict = {}


def _valid(cfg: dict) -> bool:
    try:
        for name in cfg["order"]:
            t = cfg["tiers"][name]
            t = cfg["tiers"][t["brush_like"]] if "brush_like" in t else t
            for p in cfg["presets"]:
                s = t["presets"][p]
                assert all(int(s[k]) >= 0 for k in ("steps", "max_resolution", "sh_degree", "max_splats",
                                                     "growth_stop_iter", "start_points", "preview_saves"))
                assert s["steps"] >= 500 and s["max_splats"] > 0 and s["max_resolution"] >= 160
            assert t["small_first"][-1][0] == 1.0
        assert cfg["default_preset"] in cfg["presets"] and all(r["tier"] in cfg["order"] for r in cfg["rules"])
        return bool(cfg["safety"] and cfg["adapters"])
    except Exception:  # noqa: BLE001
        return False


def config() -> dict:
    """The tier table: the person's own copy when it is there and whole, else the shipped one."""
    own = Path(os.environ.get("ALIGNNER_TIERS") or _home() / "brush_tiers.json")
    key = str(own)
    if key not in _CFG:
        cfg = None
        if own.is_file():
            try:
                cfg = json.loads(own.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                cfg = None
        if not (cfg and _valid(cfg)):
            cfg = json.loads(SHIPPED.read_text(encoding="utf-8"))
        _CFG[key] = cfg
    return _CFG[key]


# ───────────────────────────────────────────── what the computer has
@dataclass
class Adapter:
    name: str
    vendor: str = ""
    vram_gb: float = 0.0          # its own memory (0: unknown or none)
    shared_gb: float = 0.0
    kind: str = "unknown"         # discrete | integrated | unified | software | unknown
    source: str = ""


@dataclass
class Hardware:
    adapters: List[Adapter] = field(default_factory=list)
    ram_gb: float = 0.0
    ram_free_gb: float = 0.0
    threads: int = 4
    disk_free_gb: Optional[float] = None
    work_dir: str = ""
    machine: str = ""

    @property
    def gpu(self) -> Optional[Adapter]:
        """The graphics Brush will use: a dedicated card before built-in graphics, then the most memory."""
        rank = {"discrete": 3, "unified": 2, "integrated": 1, "unknown": 0}
        real = [a for a in self.adapters if a.kind in rank]
        return max(real, key=lambda a: (rank[a.kind], a.vram_gb)) if real else None

    @property
    def key(self) -> str:
        g = self.gpu
        return f"{self.machine or platform.node()}|{g.name if g else 'no gpu'}|{round(self.ram_gb)}GB"


def _run(cmd: List[str], timeout: float = 8.0) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout,
                           stdin=subprocess.DEVNULL, **NO_WINDOW)
        return r.stdout if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError, ValueError):
        return ""


def _vendor_of(name: str) -> str:
    n = name.lower()
    for v, words in (("NVIDIA", ("nvidia", "geforce", "quadro")), ("AMD", ("amd", "radeon", "advanced micro")),
                     ("Intel", ("intel",)), ("Apple", ("apple",)), ("Microsoft", ("microsoft",)),
                     ("Qualcomm", ("qualcomm", "adreno"))):
        if any(w in n for w in words):
            return v
    return ""


def classify(name: str, vendor: str, vram_gb: float, cfg: Optional[dict] = None) -> str:
    a = (cfg or config())["adapters"]
    n = name.lower()
    hit = lambda k: any(re.search(p, n) for p in a.get(k, []))   # noqa: E731
    if vendor == "Microsoft" or hit("software"):
        return "software"
    if hit("discrete"):
        return "discrete"
    if hit("integrated") or vendor == "Qualcomm":
        return "integrated"
    if vendor == "Apple":
        return "unified"
    if vendor == "Intel":
        return "integrated"
    if vendor == "NVIDIA":
        return "discrete"
    if vendor == "AMD":
        return "integrated" if 0 < vram_gb < a.get("integrated_below_gb", 1.0) else "discrete"
    return "unknown"


def adapter(name: str, vendor: str = "", vram_gb: float = 0.0, shared_gb: float = 0.0, source: str = "",
            kind: str = "") -> Adapter:
    vendor = vendor or _vendor_of(name)
    return Adapter(name.strip(), vendor, round(vram_gb, 2), round(shared_gb, 2),
                   kind or classify(name, vendor, vram_gb), source)


class _DxgiDesc1(ctypes.Structure):          # DXGI_ADAPTER_DESC1
    _fields_ = [("Description", ctypes.c_uint16 * 128), ("VendorId", ctypes.c_uint32),
                ("DeviceId", ctypes.c_uint32), ("SubSysId", ctypes.c_uint32), ("Revision", ctypes.c_uint32),
                ("DedicatedVideoMemory", ctypes.c_size_t), ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t), ("LuidLow", ctypes.c_uint32), ("LuidHigh", ctypes.c_int32),
                ("Flags", ctypes.c_uint32)]


def dxgi_adapters() -> List[Adapter]:
    """Windows: every graphics adapter DXGI knows, with its real dedicated memory."""
    import uuid
    dxgi = ctypes.WinDLL("dxgi")
    iid = (ctypes.c_char * 16).from_buffer_copy(uuid.UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le)
    create = dxgi.CreateDXGIFactory1
    create.restype, create.argtypes = ctypes.c_long, [ctypes.c_void_p, ctypes.c_void_p]
    factory = ctypes.c_void_p()
    if create(ctypes.addressof(iid), ctypes.addressof(factory)) != 0 or not factory.value:
        return []

    def call(obj, index, restype, *args):
        table = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *[t for t, _ in args])(table[index])(
            obj, *[v for _, v in args])

    ptr, out = ctypes.c_void_p, []
    try:
        for i in range(16):
            ad = ctypes.c_void_p()
            if call(factory, 12, ctypes.c_long, (ctypes.c_uint, i), (ptr, ctypes.addressof(ad))) != 0 \
                    or not ad.value:                                    # IDXGIFactory1::EnumAdapters1
                break
            d = _DxgiDesc1()
            if call(ad, 10, ctypes.c_long, (ptr, ctypes.addressof(d))) == 0:   # IDXGIAdapter1::GetDesc1
                name = bytes(d.Description).decode("utf-16-le", "replace").split("\0")[0]
                out.append(adapter(name, VENDORS.get(d.VendorId, ""), d.DedicatedVideoMemory / 2 ** 30,
                                   d.SharedSystemMemory / 2 ** 30, "DXGI", "software" if d.Flags & 2 else ""))
            call(ad, 2, ctypes.c_ulong)                                 # Release
    finally:
        call(factory, 2, ctypes.c_ulong)
    return out


def _registry_vram() -> dict:
    """Windows fallback: {adapter name: GB} from the display drivers' registry entries."""
    found = {}
    try:
        import winreg
        base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        for i in range(16):
            try:
                with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, rf"{base}\{i:04d}") as k:
                    name = winreg.QueryValueEx(k, "DriverDesc")[0]
                    for val in ("HardwareInformation.qwMemorySize", "HardwareInformation.MemorySize"):
                        try:
                            v = winreg.QueryValueEx(k, val)[0]
                        except OSError:
                            continue
                        v = int.from_bytes(v[:8], "little") if isinstance(v, bytes) else int(v)
                        found[name] = v / 2 ** 30
                        break
            except (OSError, ValueError, TypeError):
                continue
    except ImportError:
        pass
    return found


def wmi_adapters() -> List[Adapter]:
    """Windows fallback when DXGI gives nothing: WMI through PowerShell, or wmic on older systems.
    WMI's own memory figure stops at 4 GB, so the registry's is preferred."""
    rows = []
    text = _run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                 "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM | ConvertTo-Json"], 15)
    if text.strip():
        try:
            got = json.loads(text)
            rows = [(r.get("Name") or "", r.get("AdapterRAM") or 0) for r in (got if isinstance(got, list) else [got])]
        except (ValueError, AttributeError):
            rows = []
    if not rows:
        for line in _run(["wmic", "path", "win32_VideoController", "get", "Name,AdapterRAM", "/format:csv"]).splitlines():
            v = line.strip().split(",")
            if len(v) >= 3 and v[1].isdigit():
                rows.append((",".join(v[2:]), int(v[1])))
    reg = _registry_vram()
    return [adapter(n, vram_gb=reg.get(n, int(m) / 2 ** 30), source="WMI") for n, m in rows if n]


def nvidia_adapters() -> List[Adapter]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    out = []
    for line in _run([exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], 5).splitlines():
        name, _, mem = line.rpartition(",")
        try:
            out.append(adapter(name, "NVIDIA", float(mem) / 1024, source="nvidia-smi"))
        except ValueError:
            continue
    return out


def linux_adapters(drm: Path = Path("/sys/class/drm")) -> List[Adapter]:
    out = []
    for card in sorted(drm.glob("card[0-9]*")) if drm.is_dir() else []:
        if "-" in card.name:                                   # card0-HDMI-A-1 is a screen output
            continue
        dev = card / "device"
        try:
            vid = int((dev / "vendor").read_text().strip(), 16)
        except (OSError, ValueError):
            continue
        vendor = VENDORS.get(vid, "")
        if not vendor:
            continue                                           # virtual or server display chips
        try:
            vram = int((dev / "mem_info_vram_total").read_text().strip()) / 2 ** 30
        except (OSError, ValueError):
            vram = 0.0
        slot = dev.resolve().name
        name = _run(["lspci", "-s", slot], 3).strip() if shutil.which("lspci") else ""
        name = name.split(": ", 1)[-1] if name else f"{vendor} graphics"
        kind = ""
        if vendor == "Intel" and not slot.endswith(":00:02.0"):
            kind = "discrete"                                  # Intel's built-in graphics always sits at 00:02.0
        out.append(adapter(name, vendor, vram, source="sysfs", kind=kind))
    return out


def mac_adapters() -> List[Adapter]:
    if platform.machine().lower() == "arm64":
        chip = _run(["sysctl", "-n", "machdep.cpu.brand_string"], 3).strip() or "Apple silicon"
        return [adapter(chip, "Apple", source="sysctl", kind="unified")]
    try:
        rows = json.loads(_run(["system_profiler", "SPDisplaysDataType", "-json"], 15) or "{}")
    except ValueError:
        return []
    out = []
    for r in rows.get("SPDisplaysDataType", []):
        m = re.match(r"([\d.]+)\s*(GB|MB)", r.get("spdisplays_vram", ""))
        gb = (float(m.group(1)) / (1 if m.group(2) == "GB" else 1024)) if m else 0.0
        out.append(adapter(r.get("sppci_model", "Mac graphics"), vram_gb=gb, source="system_profiler"))
    return out


def find_adapters() -> List[Adapter]:
    found: List[Adapter] = []
    system = platform.system()
    for probe in {"Windows": (dxgi_adapters, wmi_adapters), "Linux": (linux_adapters,),
                  "Darwin": (mac_adapters,)}.get(system, ()):
        try:
            found = probe()
        except Exception:  # noqa: BLE001 — a probe that fails just hands over to the next
            found = []
        if any(a.kind != "software" for a in found):
            break
    if system != "Darwin":
        nv = nvidia_adapters()                                 # exact memory, also where the others missed it
        if nv:
            found = [a for a in found if a.vendor != "NVIDIA"] + nv
    return found


def total_ram_gb() -> float:
    try:
        if IS_WIN:
            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                            ("total", ctypes.c_ulonglong), ("rest", ctypes.c_ulonglong * 6)]
            s = Status()
            s.length = ctypes.sizeof(Status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
                return s.total / 2 ** 30
        elif sys.platform == "darwin":
            return int(_run(["sysctl", "-n", "hw.memsize"], 3) or 0) / 2 ** 30
        else:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
    except (OSError, ValueError, AttributeError):
        pass
    return 0.0


def free_ram_gb() -> Optional[float]:
    """Memory free now, or None where the system doesn't say (a Mac)."""
    v = room.free_gb(-1.0)
    return v if v >= 0 else None


def disk_free_gb(path) -> Optional[float]:
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        return shutil.disk_usage(p).free / 2 ** 30
    except OSError:
        return None


_FOUND: Optional[Hardware] = None


def detect(work_dir=None, fresh: bool = False) -> Hardware:
    """This computer. The graphics are looked up once; free memory and disk space are read each time."""
    global _FOUND
    if _FOUND is None or fresh:
        _FOUND = Hardware(find_adapters(), round(total_ram_gb(), 1), threads=os.cpu_count() or 4,
                          machine=platform.node())
    where = str(work_dir or tempfile.gettempdir())
    return Hardware(list(_FOUND.adapters), _FOUND.ram_gb, free_ram_gb() or 0.0, _FOUND.threads,
                    disk_free_gb(where), where, _FOUND.machine)


# ───────────────────────────────────────────── choosing
def choose_tier(hw: Hardware, cfg: Optional[dict] = None) -> str:
    """The first rule in the table that fits this computer."""
    cfg = cfg or config()
    g = hw.gpu
    kind, vram = (g.kind, g.vram_gb) if g else ("none", 0.0)
    for r in cfg["rules"]:
        if r["kind"] == kind and vram >= r.get("min_vram_gb", 0) and hw.ram_gb >= r.get("min_ram_gb", 0):
            return r["tier"]
    return cfg["order"][0]


def _tier(cfg: dict, tier: str) -> dict:
    t = cfg["tiers"][tier]
    return cfg["tiers"][t["brush_like"]] if "brush_like" in t else t


def lower(tier: str, preset: str, cfg: Optional[dict] = None) -> Optional[Tuple[str, str]]:
    """One step lighter: the next tier down, or a lighter preset on the lowest graphics tier. None at the end."""
    cfg = cfg or config()
    order, presets = cfg["order"], list(cfg["presets"])
    if _tier(cfg, tier).get("retry_lighter_preset"):
        i = presets.index(preset)
        return (tier, presets[i - 1]) if i > 0 and "brush_like" not in cfg["tiers"][tier] else None
    i = order.index(tier) - 1
    if i < 0 or "brush_like" in cfg["tiers"][order[i]]:
        return None
    return order[i], preset


def _scaled(v: int, f: float, unit: int, least: int) -> int:
    return int(v) if f == 1 else max(least, int(round(v * f / unit)) * unit)


def settings(tier: str, preset: str, ram_gb: float = 16.0, threads: int = 8, cfg: Optional[dict] = None) -> dict:
    """Brush settings for one tier and preset, as a plain dict that can travel with a job."""
    cfg = cfg or config()
    t, s = _tier(cfg, tier), cfg["safety"]
    p = t["presets"][preset]
    mod = next((m for m in cfg.get("ram_modifiers", []) if (ram_gb or 16) < m["below_gb"]), {})
    if mod.get("tiers") and tier not in mod["tiers"]:
        mod = {}
    steps = _scaled(p["steps"], mod.get("steps", 1), 500, 500)
    cap = _scaled(p["max_splats"], mod.get("splats", 1), 50_000, 100_000)
    low = threads <= s.get("low_threads", 4)
    return {
        "tier": tier, "preset": preset, "label": cfg["tiers"][tier]["label"], "preset_label": cfg["presets"][preset],
        "cpu": "brush_like" in cfg["tiers"][tier], "cpu_profile": cfg["tiers"][tier].get("cpu_profile"),
        "steps": steps, "max_resolution": _scaled(p["max_resolution"], mod.get("resolution", 1), 32, 320),
        "sh_degree": int(p["sh_degree"]), "max_splats": cap,
        "growth_share": p["growth_stop_iter"] / p["steps"], "min_growth_stop": int(t.get("min_growth_stop", 0)),
        "start_points": min(int(p["start_points"]), cap // 2),
        "preview_saves": int(p["preview_saves"]),
        "small_first": [list(x) for x in t["small_first"]],
        "extra": [str(x) for x in t.get("extra", [])],
        "use_card_ceiling": bool(t.get("use_card_ceiling")), "classic_steps": bool(t.get("classic_steps")),
        "stall_seconds": float(t.get("stall_seconds", 600)),
        "critical_ram_gb": float(s["critical_free_ram_gb"]) if t.get("ram_guard") else 0.0,
        "critical_seconds": float(s.get("critical_seconds", 30)),
        "one_job_at_a_time": low, "low_priority": not low,
        "ram_gb": ram_gb, "threads": threads, "ram_note": mod.get("note", ""),
        "auto": False, "machine": "", "why": "",
    }


def plan(hw: Hardware, tier: str = "auto", preset: Optional[str] = None, cfg: Optional[dict] = None) -> dict:
    """The settings to use. tier "auto" picks from the hardware, held down to what last worked here."""
    cfg = cfg or config()
    preset = preset if preset in cfg["presets"] else cfg["default_preset"]
    auto = tier not in cfg["order"]
    why = ""
    if auto:
        tier = choose_tier(hw, cfg)
        was = remembered(hw.key)
        order, presets = cfg["order"], list(cfg["presets"])
        if was.get("lowered") and was.get("tier") in order and was.get("preset") in presets:
            if order.index(was["tier"]) < order.index(tier):
                tier, why = was["tier"], "lowered to what last worked on this computer"
            if was["tier"] == tier and was.get("lighter") and presets.index(was["preset"]) < presets.index(preset):
                preset, why = was["preset"], "lowered to what last worked on this computer"
    out = settings(tier, preset, hw.ram_gb, hw.threads, cfg)
    out.update(auto=auto, machine=hw.key, why=why, detected=choose_tier(hw, cfg), hardware=describe(hw))
    return out


def lighter(p: dict, cfg: Optional[dict] = None) -> Optional[dict]:
    nxt = lower(p["tier"], p["preset"], cfg)
    if not nxt:
        return None
    out = settings(nxt[0], nxt[1], p["ram_gb"], p["threads"], cfg)
    out.update({k: p.get(k, "") for k in ("auto", "machine", "detected", "hardware")})
    out["use_card_ceiling"] = False                    # stepping down must really lower the cap
    out["max_splats"] = min(out["max_splats"], p["max_splats"])
    return out


def default_choice(cfg: Optional[dict] = None) -> str:
    v = os.environ.get("ALIGNNER_TIER", "auto").strip().lower()
    return v if v in (cfg or config())["order"] else "auto"


# ───────────────────────────────────────────── Brush arguments
def brush_args(p: dict, steps: int, flags=None, given=(), card_cap: Optional[int] = None,
               start_count: int = 0, offset: int = 0) -> List[str]:
    """The extra Brush flags for a plan. Steps and photo size are set by brush_run.build_command.
    Flags the person set themselves win, and flags this Brush lacks are left out."""
    cap = card_cap if (card_cap and p.get("use_card_ceiling")) else min(p["max_splats"], card_cap or p["max_splats"])
    cap = max(cap, start_count)          # Brush 0.3 miscounts when it starts with more splats than the cap
    stop = max(p.get("min_growth_stop", 0), int(round(steps * p["growth_share"])))
    stop = max(1, min(stop, steps) - offset)
    want = [("--sh-degree", p["sh_degree"]), ("--max-splats", cap), ("--growth-stop-iter", stop)]
    want += list(zip(p.get("extra", [])[::2], p.get("extra", [])[1::2]))
    args: List[str] = []
    for flag, v in want:
        if flag not in given and (flags is None or flag in flags):
            args += [flag, str(v)]
    return args


def full_args(p: dict, steps_flag: str = "--total-steps") -> List[str]:
    return [steps_flag, str(p["steps"]), "--max-resolution", str(p["max_resolution"])] + brush_args(p, p["steps"])


# ───────────────────────────────────────────── words for the page
def describe(hw: Hardware) -> str:
    g = hw.gpu
    if g is None:
        bits = ["no usable graphics found"]
    elif g.kind == "discrete":
        bits = [g.name + (f" ({g.vram_gb:.0f} GB)" if g.vram_gb else "")]
    else:
        bits = [g.name + (" (shared memory)" if g.kind in ("integrated", "unified") else "")]
    if hw.ram_gb:
        bits.append(f"{hw.ram_gb:.1f} GB RAM")
    bits.append(f"{hw.threads} CPU threads")
    return ", ".join(bits)


def summary(p: dict) -> str:
    head = f"{'Auto' if p.get('auto') else 'Chosen'}: {p['label']}"
    head += f" · {p['hardware']}" if p.get("hardware") else ""
    if p.get("cpu"):
        return f"{head} → use ⑥ Make splats ({p.get('cpu_profile') or 'Quick preview'})" + (f" ({p['why']})" if p.get("why") else "")
    cap = "splats fitted to the card's memory" if p.get("use_card_ceiling") else f"up to {p['max_splats'] // 1000:,}k splats"
    tail = f"{p['preset_label']}: {p['steps']:,} steps, {p['max_resolution']} px, SH {p['sh_degree']}, {cap}"
    notes = "; ".join(x for x in (p.get("why"), p.get("ram_note")) if x)
    return f"{head} → {tail}" + (f" ({notes})" if notes else "")


def warnings(hw: Hardware, p: dict, cfg: Optional[dict] = None) -> List[str]:
    s, out = (cfg or config())["safety"], []
    if p.get("critical_ram_gb") and 0 < hw.ram_free_gb < s["warn_free_ram_gb"]:
        out.append(f"Only {hw.ram_free_gb:.1f} GB of memory is free. Close other programs before training.")
    if hw.disk_free_gb is not None and hw.disk_free_gb < s["min_free_disk_gb"]:
        out.append(f"Only {hw.disk_free_gb:.1f} GB is free on the disk Alignner works on ({hw.work_dir}). "
                   f"Free up space; {s['min_free_disk_gb']} GB or more is best.")
    return out


# ───────────────────────────────────────────── failures
def failure_kind(text: str, cfg: Optional[dict] = None) -> str:
    """'memory' when lighter settings may help, 'unsupported' when this graphics can't run Brush, else ''."""
    s, low = (cfg or config())["safety"], text.lower()
    if any(m in low for m in s.get("unsupported_markers", [])):
        return "unsupported"
    return "memory" if any(m in low for m in s.get("failure_markers", [])) else ""


class Watch:
    """Looks after one Brush run: notices a run that stopped moving, and memory that stays nearly gone.
    update() returns why the run should end, or ''."""

    def __init__(self, stall: float = 0.0, critical: float = 0.0, hold: float = 30.0, read=None, every: Optional[float] = None):
        self.stall, self.critical, self.hold = stall, critical, hold
        self.every = LOOK_EVERY if every is None else every
        self.read = read or free_ram_gb
        self.mark, self.since, self.gap, self.moves = None, 0.0, 0.0, 0
        self.low_since: Optional[float] = None
        self.looked: Optional[float] = None
        self.free: Optional[float] = None

    def update(self, now: float, mark, moving: bool = True) -> str:
        """now: seconds of training time (pauses left out). mark: anything that changes as Brush advances."""
        if self.mark is None or mark != self.mark:
            if self.mark is not None:
                if self.moves:
                    self.gap = max(self.gap, now - self.since)
                self.moves += 1
            self.mark, self.since = mark, now
        elif self.stall and moving:
            # loading and first-time tuning take longer; slow graphics report progress less often
            limit = max(self.stall * (1 if self.moves else 2), 4 * self.gap)
            if now - self.since > limit:
                return f"Brush made no progress for {int(limit // 60) or 1} min"
        if self.critical and (self.looked is None or now - self.looked >= self.every):
            self.looked = now
            self.free = self.read()
            if self.free is None or self.free >= self.critical:
                self.low_since = None
            elif self.low_since is None:
                self.low_since = now
            elif now - self.low_since >= self.hold:
                return f"the computer ran out of free memory ({self.free:.1f} GB left)"
        return ""


# ───────────────────────────────────────────── remembering
def _state_file() -> Path:
    return _home() / "brush_autotier.json"


def _state() -> dict:
    try:
        d = json.loads(_state_file().read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def remembered(key: str) -> dict:
    r = _state().get(key)
    return r if isinstance(r, dict) else {}


def _save(d: dict) -> None:
    try:
        f = _state_file()
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=2), encoding="utf-8")
        os.replace(tmp, f)
    except OSError:
        pass                                           # forgetting only costs one more try


def remember(p: dict, lowered: bool = False, lighter_preset: bool = False) -> None:
    """Keep the tier that just finished on this computer. lowered: Auto had to step down to get there."""
    if not p.get("machine") or not p.get("auto"):
        return
    d = _state()
    was = remembered(p["machine"])
    keep = bool(was.get("lowered")) and was.get("tier") == p["tier"]
    d[p["machine"]] = {"tier": p["tier"], "preset": was.get("preset", p["preset"]) if keep and not lowered else p["preset"],
                       "lowered": lowered or keep,
                       "lighter": lighter_preset or (keep and bool(was.get("lighter"))),
                       "when": time.strftime("%Y-%m-%d %H:%M")}
    _save(d)


def forget(key: str) -> None:
    d = _state()
    if d.pop(key, None) is not None:
        _save(d)


if __name__ == "__main__":
    h = detect()
    chosen = plan(h, default_choice())
    print(json.dumps({"hardware": asdict(h), "tier": chosen["tier"], "summary": summary(chosen),
                      "brush_args": " ".join(full_args(chosen))}, indent=2))
