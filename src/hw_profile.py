"""Hardware detection and automatic performance settings.

On startup Alignner looks at the machine (CPU cores, RAM, GPU, disk, battery) and
picks safe, fast settings for it, so nothing has to be changed by hand when the
user adds RAM or a GPU, or runs Alignner on another PC or laptop.

* `detect_hardware()` never raises. Every probe has a timeout and falls back to a
  safe value. The result is cached for the session.
* `pick_settings(profile)` is a pure function from a profile to `Settings`, using
  rules based on cores and memory, not machine names.
* Overrides: environment variables, or a JSON file (`ALIGNNER_SETTINGS`, else
  `~/.alignner/settings.json`). Environment wins over the file.

BLAS/OpenMP thread limits are read by NumPy when it is imported. Importing this
module before NumPy sets them in the environment; importing it later limits the
already loaded libraries through threadpoolctl if that is installed, else through
the libraries' own thread-count functions.
"""
from __future__ import annotations

import ctypes
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import threading
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_NUMPY_PRELOADED = "numpy" in sys.modules
_BLAS_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
GB = 1024 ** 3
PROBE_TIMEOUT = 4.0


# ─────────────────────────────────────────────────────────────── profile

@dataclass
class GPU:
    name: str = ""
    vendor: str = "unknown"          # nvidia / amd / intel / apple / unknown
    vram_gb: Optional[float] = None  # None when it can't be read (common for integrated GPUs)
    integrated: Optional[bool] = None
    cuda: bool = False               # a CUDA device that a library can actually use
    source: str = ""


@dataclass
class HardwareProfile:
    system: str = ""
    physical_cores: int = 1
    logical_cores: int = 1
    ram_total_gb: Optional[float] = None
    ram_available_gb: Optional[float] = None
    gpus: List[GPU] = field(default_factory=list)
    disk_free_gb: Optional[float] = None
    on_battery: Optional[bool] = None
    has_battery: Optional[bool] = None
    detection_ok: bool = True
    notes: List[str] = field(default_factory=list)

    @property
    def best_gpu(self) -> Optional[GPU]:
        if not self.gpus:
            return None
        return max(self.gpus, key=lambda g: (g.cuda, g.vram_gb or 0.0, not g.integrated))


@dataclass
class Settings:
    extract_workers: int = 1
    match_workers: int = 1
    aux_workers: int = 1             # rotation re-reads, joining parts, rescue parts
    focal_workers: int = 1
    rescue_workers: int = 1
    cv2_threads: int = 1             # OpenCV threads while worker pools run
    blas_threads: int = 1
    lower_priority: bool = True
    feature_memory: float = 2.0e9
    index_memory: float = 2.0e9
    index_memory_kept: float = 1.0e9
    ba_max_obs: int = 600_000
    low_ram_mode: bool = False
    use_gpu: bool = False            # only if a GPU path exists, is usable and has enough VRAM
    gpu_reason: str = "no GPU path in the alignment"
    reasons: List[str] = field(default_factory=list)
    overrides: Dict[str, Any] = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────── probes

def _run(cmd: List[str], timeout: float = PROBE_TIMEOUT) -> Optional[str]:
    try:
        flags = {"creationflags": 0x08000000} if os.name == "nt" else {}
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL,
                           errors="replace", **flags)
        return r.stdout if r.returncode == 0 else None
    except Exception:  # noqa: BLE001 - a probe that fails means "unknown"
        return None


def _call_with_timeout(fn, timeout: float):
    """Run fn in a thread; None if it fails or takes longer than timeout."""
    box: Dict[str, Any] = {}

    def go():
        try:
            box["v"] = fn()
        except Exception:  # noqa: BLE001
            box["v"] = None
    t = threading.Thread(target=go, daemon=True)
    t.start()
    t.join(timeout)
    return None if t.is_alive() else box.get("v")


def _vendor_of(name: str) -> str:
    n = (name or "").lower()
    if "nvidia" in n or "geforce" in n or "quadro" in n or "rtx" in n or "tesla" in n:
        return "nvidia"
    if "amd" in n or "radeon" in n or "ati " in n:
        return "amd"
    if "intel" in n or "uhd" in n or "iris" in n or "hd graphics" in n:
        return "intel"
    if "apple" in n:
        return "apple"
    return "unknown"


def _cpu_counts() -> tuple:
    logical = os.cpu_count() or 1
    physical = None
    try:
        import psutil  # optional, not a dependency
        physical = psutil.cpu_count(logical=False)
    except Exception:  # noqa: BLE001
        physical = None
    try:
        if not physical and sys.platform.startswith("linux"):
            pairs, phys, core = set(), None, None
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("physical id"):
                        phys = line.split(":", 1)[1].strip()
                    elif line.startswith("core id"):
                        core = line.split(":", 1)[1].strip()
                    elif not line.strip():
                        if core is not None:
                            pairs.add((phys, core))
                        phys = core = None
            if core is not None:
                pairs.add((phys, core))
            physical = len(pairs) or None
        elif not physical and sys.platform == "darwin":
            out = _run(["sysctl", "-n", "hw.physicalcpu"])
            physical = int(out.strip()) if out and out.strip().isdigit() else None
        elif not physical and os.name == "nt":
            out = _run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                        "(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum"])
            if not (out and out.strip().isdigit()):
                out = _run(["wmic", "cpu", "get", "NumberOfCores"])
                nums = [int(x) for x in (out or "").split() if x.strip().isdigit()]
                physical = sum(nums) or None
            else:
                physical = int(out.strip())
    except Exception:  # noqa: BLE001
        physical = None
    physical = physical or logical
    return max(1, int(physical)), max(1, int(logical))


def _memory() -> tuple:
    """(total GB, available GB), None where unknown."""
    try:
        import psutil  # optional
        vm = psutil.virtual_memory()
        return vm.total / GB, vm.available / GB
    except Exception:  # noqa: BLE001
        pass
    try:
        if os.name == "nt":
            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (k, ctypes.c_ulonglong) for k in ("total", "avail", "total_page", "avail_page",
                                                      "total_virtual", "avail_virtual", "avail_extended")]
            s = Status()
            s.length = ctypes.sizeof(Status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
                return s.total / GB, s.avail / GB
        elif sys.platform == "darwin":
            out = _run(["sysctl", "-n", "hw.memsize"])
            total = int(out.strip()) / GB if out and out.strip().isdigit() else None
            avail = None
            vm = _run(["vm_stat"])
            if vm:
                page, free = 4096, 0
                for line in vm.splitlines():
                    if "page size of" in line:
                        page = int(line.split("page size of")[1].split()[0])
                    for key in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
                        if line.startswith(key):
                            free += int(line.split(":")[1].strip().rstrip("."))
                avail = free * page / GB
            return total, avail
        else:
            total = avail = None
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        total = int(line.split()[1]) / 1024 ** 2
                    elif line.startswith("MemAvailable:"):
                        avail = int(line.split()[1]) / 1024 ** 2
            return total, avail
    except Exception:  # noqa: BLE001
        pass
    return None, None


def _power() -> tuple:
    """(on_battery, has_battery), None where unknown."""
    try:
        import psutil  # optional
        b = psutil.sensors_battery()
        if b is not None:
            return (not b.power_plugged), True
    except Exception:  # noqa: BLE001
        pass
    try:
        if os.name == "nt":
            class SPS(ctypes.Structure):
                _fields_ = [("ACLineStatus", ctypes.c_byte), ("BatteryFlag", ctypes.c_byte),
                            ("BatteryLifePercent", ctypes.c_byte), ("SystemStatusFlag", ctypes.c_byte),
                            ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
            s = SPS()
            if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
                flag = s.BatteryFlag & 0xFF
                has = None if flag == 255 else not (flag & 128)
                ac = s.ACLineStatus & 0xFF
                return (ac == 0) if ac in (0, 1) else None, has
        elif sys.platform == "darwin":
            out = _run(["pmset", "-g", "batt"]) or ""
            if "InternalBattery" in out:
                return ("Battery Power" in out), True
            return None, False if out else None
        else:
            base = Path("/sys/class/power_supply")
            if base.is_dir():
                bats = [p for p in base.iterdir() if p.name.startswith("BAT")]
                online = []
                for p in base.iterdir():
                    f = p / "online"
                    if (p.name.startswith("A") or (p / "type").exists() and (p / "type").read_text().strip() == "Mains") and f.exists():
                        online.append(f.read_text().strip() == "1")
                if not bats:
                    return None, False
                return (not any(online)) if online else None, True
    except Exception:  # noqa: BLE001
        pass
    return None, None


def _gpu_torch() -> List[GPU]:
    if "torch" not in sys.modules:
        import importlib.util
        if importlib.util.find_spec("torch") is None:
            return []
    import torch  # noqa: WPS433
    if not torch.cuda.is_available():
        return []
    out = []
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        out.append(GPU(p.name, _vendor_of(p.name) if _vendor_of(p.name) != "unknown" else "nvidia",
                       p.total_memory / GB, False, True, "torch.cuda"))
    return out


def _gpu_nvidia_smi() -> List[GPU]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    out = _run([exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
    gpus = []
    for line in (out or "").splitlines():
        parts = [x.strip() for x in line.split(",")]
        if not parts or not parts[0]:
            continue
        try:
            vram = float(parts[1]) / 1024
        except (ValueError, IndexError):
            vram = None
        gpus.append(GPU(parts[0], "nvidia", vram, False, True, "nvidia-smi"))
    return gpus


def _gpu_opencv() -> List[GPU]:
    import cv2
    try:
        n = cv2.cuda.getCudaEnabledDeviceCount() if hasattr(cv2, "cuda") else 0
    except Exception:  # noqa: BLE001
        n = 0
    if n and n > 0:
        return [GPU("CUDA device", "nvidia", None, False, True, "cv2.cuda")]
    return []


def _gpu_windows() -> List[GPU]:
    out = _run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM,AdapterCompatibility | ConvertTo-Json -Compress"])
    rows = []
    if out and out.strip():
        try:
            data = json.loads(out)
            rows = data if isinstance(data, list) else [data]
        except ValueError:
            rows = []
    if not rows:
        out = _run(["wmic", "path", "win32_VideoController", "get", "Name,AdapterRAM", "/format:csv"]) or ""
        for line in out.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 3 and parts[1] != "AdapterRAM":
                rows.append({"AdapterRAM": parts[1], "Name": parts[2]})
    gpus = []
    for r in rows:
        name = str(r.get("Name") or "")
        if not name or "basic display" in name.lower() or "remote" in name.lower():
            continue
        vendor = _vendor_of(name + " " + str(r.get("AdapterCompatibility") or ""))
        vram = None
        # Registry qwMemorySize is 64-bit; AdapterRAM is 32-bit and caps at 4 GB
        try:
            vram = float(r.get("AdapterRAM")) / GB if r.get("AdapterRAM") else None
        except (TypeError, ValueError):
            vram = None
        integrated = vendor == "intel" and "arc" not in name.lower()
        if integrated:
            vram = None                      # shared system memory, not real VRAM
        gpus.append(GPU(name, vendor, vram, integrated, False, "Win32_VideoController"))
    # fix NVIDIA/AMD VRAM from the registry when possible
    try:
        import winreg  # type: ignore
        base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as k:
            i = 0
            sizes = {}
            while True:
                try:
                    sub = winreg.EnumKey(k, i)
                except OSError:
                    break
                i += 1
                try:
                    with winreg.OpenKey(k, sub) as sk:
                        desc = winreg.QueryValueEx(sk, "DriverDesc")[0]
                        size = winreg.QueryValueEx(sk, "HardwareInformation.qwMemorySize")[0]
                        sizes[str(desc)] = float(size) / GB
                except OSError:
                    continue
        for g in gpus:
            if g.name in sizes and not g.integrated:
                g.vram_gb = sizes[g.name]
    except Exception:  # noqa: BLE001
        pass
    return gpus


def _gpu_linux() -> List[GPU]:
    out = _run(["lspci"]) or ""
    gpus = []
    for line in out.splitlines():
        low = line.lower()
        if "vga compatible controller" in low or "3d controller" in low or "display controller" in low:
            name = line.split(": ", 1)[-1]
            vendor = _vendor_of(name)
            gpus.append(GPU(name, vendor, None, vendor == "intel", False, "lspci"))
    # AMD VRAM from sysfs
    try:
        cards = sorted(Path("/sys/class/drm").glob("card[0-9]*/device/mem_info_vram_total"))
        vals = [int(c.read_text().strip()) / GB for c in cards]
        amd = [g for g in gpus if g.vendor == "amd"]
        for g, v in zip(amd, vals):
            g.vram_gb = v
    except Exception:  # noqa: BLE001
        pass
    return gpus


def _gpu_macos() -> List[GPU]:
    out = _run(["system_profiler", "SPDisplaysDataType", "-json"], timeout=8.0)
    gpus = []
    try:
        for d in json.loads(out or "{}").get("SPDisplaysDataType", []):
            name = d.get("sppci_model") or d.get("_name") or ""
            vendor = _vendor_of(name + " " + str(d.get("spdisplays_vendor", "")))
            vram = None
            for key in ("spdisplays_vram", "spdisplays_vram_shared"):
                v = d.get(key)
                if v:
                    num = "".join(ch for ch in v if ch.isdigit() or ch == ".")
                    if num:
                        vram = float(num) / (1024 if "MB" in v else 1)
            apple = vendor == "apple" or platform.machine() == "arm64"
            gpus.append(GPU(name, "apple" if apple else vendor, vram, apple, False, "system_profiler"))
    except Exception:  # noqa: BLE001
        pass
    return gpus


def _detect_gpus(notes: List[str]) -> List[GPU]:
    for probe in (_gpu_torch, _gpu_nvidia_smi, _gpu_opencv):
        got = _call_with_timeout(probe, PROBE_TIMEOUT + 2.0)
        if got:
            return got
    if os.name == "nt":
        got = _call_with_timeout(_gpu_windows, PROBE_TIMEOUT * 2)
    elif sys.platform == "darwin":
        got = _call_with_timeout(_gpu_macos, 10.0)
    else:
        got = _call_with_timeout(_gpu_linux, PROBE_TIMEOUT)
    if not got:
        notes.append("no GPU found (or GPU detection failed): CPU only")
    return got or []


def _disk_free() -> Optional[float]:
    try:
        return shutil.disk_usage(str(Path.home())).free / GB
    except Exception:  # noqa: BLE001
        try:
            return shutil.disk_usage(os.getcwd()).free / GB
        except Exception:  # noqa: BLE001
            return None


_CACHE: Dict[str, HardwareProfile] = {}
_LOCK = threading.Lock()


def detect_hardware(refresh: bool = False) -> HardwareProfile:
    """The machine's hardware, cached for the session. Never raises."""
    with _LOCK:
        if not refresh and "p" in _CACHE:
            return _CACHE["p"]
    p = HardwareProfile(system=platform.system())
    try:
        p.physical_cores, p.logical_cores = _call_with_timeout(_cpu_counts, PROBE_TIMEOUT * 2) or (os.cpu_count() or 1, os.cpu_count() or 1)
        mem = _call_with_timeout(_memory, PROBE_TIMEOUT)
        if mem:
            p.ram_total_gb, p.ram_available_gb = mem
        if p.ram_total_gb is None:
            p.detection_ok = False
            p.notes.append("RAM size unknown: planning as if 8 GB")
        p.gpus = _detect_gpus(p.notes)
        p.disk_free_gb = _disk_free()
        pw = _call_with_timeout(_power, PROBE_TIMEOUT)
        if pw:
            p.on_battery, p.has_battery = pw
    except Exception as e:  # noqa: BLE001
        p.detection_ok = False
        p.notes.append(f"hardware detection failed ({e}): safe defaults")
    with _LOCK:
        _CACHE["p"] = p
    return p


# ─────────────────────────────────────────────────────────────── rules

SAFE_PROFILE = HardwareProfile(physical_cores=2, logical_cores=2, ram_total_gb=8.0, ram_available_gb=4.0,
                               detection_ok=False, notes=["safe defaults"])

# A GPU alignment path does not exist yet. When one is added, set this to True and
# it will be used only on a usable CUDA GPU with at least GPU_MIN_VRAM_GB, with CPU fallback.
GPU_PATH_AVAILABLE = False
GPU_MIN_VRAM_GB = 4.0


def pick_settings(profile: HardwareProfile) -> Settings:
    """Settings for a machine, from rules on cores and memory. Pure function."""
    s = Settings()
    logical = max(1, int(profile.logical_cores or 1))
    cores_for_work = max(1, logical - 1)                  # one core stays free for the UI and the OS
    s.extract_workers = max(1, min(6, cores_for_work))
    s.match_workers = max(1, min(8, cores_for_work))
    s.aux_workers = s.match_workers
    s.focal_workers = s.match_workers
    s.rescue_workers = s.match_workers
    s.cv2_threads = 1
    s.blas_threads = 1
    s.reasons.append(f"{logical} logical cores: up to {cores_for_work} worker(s), one core kept for the UI")

    total = profile.ram_total_gb if profile.ram_total_gb else 8.0
    avail = profile.ram_available_gb if profile.ram_available_gb is not None else total * 0.5
    # Budgets as tuned for a 16 GB PC stay the same from 12 GB total up; smaller machines scale down.
    if total >= 12.0:
        scale = 1.0
    else:
        scale = max(0.25, total / 16.0)
    # Budgets follow total RAM, not free RAM, so the same photos on the same PC always get the
    # same descriptor format (compact or not) and the same result.
    s.feature_memory = 2.0e9 * scale
    s.index_memory = 2.0e9 * scale
    s.index_memory_kept = 1.0e9 * scale
    s.ba_max_obs = int(600_000 * scale) // 10_000 * 10_000
    s.low_ram_mode = total <= 8.5 or avail < 3.0
    if s.low_ram_mode:
        if total <= 8.5:
            cap = max(1, cores_for_work // 2)
            s.extract_workers = min(s.extract_workers, cap)
            s.rescue_workers = min(s.rescue_workers, cap)
        s.reasons.append("low-RAM safe mode: smaller memory budgets" + (" and fewer extraction threads" if total <= 8.5 else ""))
    s.reasons.append(f"RAM {total:.1f} GB total, {avail:.1f} GB available: memory budgets x{scale:.2f}")

    if profile.on_battery:
        s.extract_workers = max(1, min(s.extract_workers, max(1, logical // 2)))
        s.match_workers = max(1, min(s.match_workers, max(1, logical // 2)))
        s.aux_workers = s.focal_workers = s.rescue_workers = min(s.aux_workers, s.match_workers)
        s.reasons.append("on battery: fewer workers to save power and heat")

    s.lower_priority = logical <= 8 or s.low_ram_mode or bool(profile.on_battery)
    if profile.disk_free_gb is not None and profile.disk_free_gb < 2.0:
        s.reasons.append(f"only {profile.disk_free_gb:.1f} GB free on disk")

    gpu = profile.best_gpu
    if os.environ.get("ALIGNNER_FORCE_CPU", "").strip() not in ("", "0", "false", "no"):
        s.use_gpu, s.gpu_reason = False, "CPU forced (ALIGNNER_FORCE_CPU)"
    elif not GPU_PATH_AVAILABLE:
        s.use_gpu = False
        s.gpu_reason = (f"{gpu.name or gpu.vendor} found, but the alignment has no GPU path yet: CPU"
                        if gpu else "no GPU: CPU")
    elif gpu and gpu.cuda and (gpu.vram_gb or 0) >= GPU_MIN_VRAM_GB:
        s.use_gpu, s.gpu_reason = True, f"{gpu.name}: CUDA, {gpu.vram_gb:.1f} GB"
    else:
        s.use_gpu, s.gpu_reason = False, "no usable CUDA GPU with enough VRAM: CPU"
    return s


# ─────────────────────────────────────────────────────────────── overrides

_ENV_FIELDS = {
    "ALIGNNER_THREADS": ("extract_workers", "match_workers", "aux_workers", "focal_workers", "rescue_workers"),
    "ALIGNNER_EXTRACT_WORKERS": ("extract_workers",),
    "ALIGNNER_MATCH_WORKERS": ("match_workers",),
    "ALIGNNER_CV2_THREADS": ("cv2_threads",),
    "ALIGNNER_BLAS_THREADS": ("blas_threads",),
}
_INT_FIELDS = {"extract_workers", "match_workers", "aux_workers", "focal_workers", "rescue_workers",
               "cv2_threads", "blas_threads", "ba_max_obs"}
_FLOAT_FIELDS = {"feature_memory", "index_memory", "index_memory_kept"}
_BOOL_FIELDS = {"lower_priority", "low_ram_mode", "use_gpu"}


def _settings_file() -> Dict[str, Any]:
    path = os.environ.get("ALIGNNER_SETTINGS") or str(Path.home() / ".alignner" / "settings.json")
    try:
        p = Path(path)
        if p.is_file():
            data = json.loads(p.read_text())
            return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001
        pass
    return {}


def _coerce(name: str, value: Any) -> Any:
    if name in _INT_FIELDS:
        return max(1 if name != "ba_max_obs" else 10_000, int(value))
    if name in _FLOAT_FIELDS:
        return float(value)
    if name in _BOOL_FIELDS:
        return str(value).strip().lower() in ("1", "true", "yes", "on") if not isinstance(value, bool) else value
    return value


def apply_overrides(s: Settings, environ: Optional[Dict[str, str]] = None, file_values: Optional[Dict[str, Any]] = None) -> Settings:
    s = replace(s, overrides=dict(s.overrides))
    names = {f.name for f in fields(Settings)}
    fv = _settings_file() if file_values is None else file_values
    env = os.environ if environ is None else environ
    for source, values in (("settings file", fv), ("environment", env)):
        for key, val in values.items():
            k = key.lower()
            if k.startswith("alignner_"):
                k = k[len("alignner_"):]
            if source == "environment" and not key.upper().startswith("ALIGNNER_"):
                continue
            if k in names and k not in ("reasons", "overrides", "gpu_reason"):
                try:
                    setattr(s, k, _coerce(k, val))
                    s.overrides[k] = f"{val} ({source})"
                except (TypeError, ValueError):
                    pass
        if source == "environment":
            for var, targets in _ENV_FIELDS.items():
                if env.get(var, "").strip():
                    try:
                        n = max(1, int(env[var]))
                    except ValueError:
                        continue
                    for t in targets:
                        setattr(s, t, n)
                        s.overrides[t] = f"{n} ({var})"
            if env.get("ALIGNNER_FORCE_CPU", "").strip().lower() not in ("", "0", "false", "no"):
                s.use_gpu = False
                s.gpu_reason = "CPU forced (ALIGNNER_FORCE_CPU)"
    return s


_SETTINGS: Dict[str, Settings] = {}


def get_settings(refresh: bool = False) -> Settings:
    """Detected profile -> rules -> overrides. Cached. Never raises."""
    if refresh or "s" not in _SETTINGS:
        try:
            s = pick_settings(detect_hardware(refresh=refresh))
        except Exception:  # noqa: BLE001
            s = pick_settings(SAFE_PROFILE)
        try:
            s = apply_overrides(s)
        except Exception:  # noqa: BLE001
            pass
        _SETTINGS["s"] = s
        apply_runtime(s)
    return _SETTINGS["s"]


def apply_runtime(s: Settings) -> None:
    """Apply thread limits that can be changed at run time. Never raises."""
    try:
        import cv2
        cv2.setNumThreads(max(1, int(s.cv2_threads)))
    except Exception:  # noqa: BLE001
        pass
    n = max(1, int(s.blas_threads))
    if not _NUMPY_PRELOADED:
        for v in _BLAS_ENV:
            os.environ.setdefault(v, str(n))
    try:
        import threadpoolctl  # optional
        threadpoolctl.threadpool_limits(limits=n, user_api="blas")
        return
    except Exception:  # noqa: BLE001
        pass
    if _NUMPY_PRELOADED:
        _limit_openblas(n)


def _limit_openblas(n: int) -> None:
    """Best effort: call openblas_set_num_threads in loaded OpenBLAS libraries (Linux, macOS, Windows)."""
    try:
        if sys.platform.startswith("linux"):
            paths = set()
            with open("/proc/self/maps") as f:
                for line in f:
                    if "openblas" in line.lower():
                        paths.add(line.split()[-1])
            for p in paths:
                try:
                    lib = ctypes.CDLL(p)
                    for fn in ("openblas_set_num_threads64_", "openblas_set_num_threads"):
                        if hasattr(lib, fn):
                            getattr(lib, fn)(int(n))
                            break
                except Exception:  # noqa: BLE001
                    continue
    except Exception:  # noqa: BLE001
        pass


_PRIORITY_DONE = False


def lower_process_priority() -> None:
    """Below-normal priority once per process, so the UI and other programs go first. Never raises."""
    global _PRIORITY_DONE
    if _PRIORITY_DONE:
        return
    _PRIORITY_DONE = True
    try:
        if os.name == "nt":
            k = ctypes.windll.kernel32
            k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)       # BELOW_NORMAL_PRIORITY_CLASS
        else:
            os.setpriority(os.PRIO_PROCESS, 0, max(10, os.getpriority(os.PRIO_PROCESS, 0)))
    except Exception:  # noqa: BLE001
        pass
    if os.name == "nt":
        try:
            from ctypes import wintypes
            psapi = ctypes.WinDLL("psapi")
            k32 = ctypes.WinDLL("kernel32")
            arr = (ctypes.c_void_p * 1024)()
            need = wintypes.DWORD()
            if psapi.EnumProcessModules(k32.GetCurrentProcess(), arr, ctypes.sizeof(arr), ctypes.byref(need)):
                count = min(1024, need.value // ctypes.sizeof(ctypes.c_void_p))
                for i in range(count):
                    name = ctypes.create_unicode_buffer(1024)
                    psapi.GetModuleFileNameExW(k32.GetCurrentProcess(), arr[i], name, 1024)
                    if "openblas" in name.value.lower():
                        lib = ctypes.CDLL(name.value)
                        for fn in ("openblas_set_num_threads", "scipy_openblas_set_num_threads64_"):
                            if hasattr(lib, fn):
                                getattr(lib, fn)(int(n))
                                break
        except Exception:  # noqa: BLE001
            pass


# ─────────────────────────────────────────────────────────────── reporting

def _fmt_gb(v: Optional[float]) -> str:
    return "?" if v is None else f"{v:.1f} GB"


def describe(profile: Optional[HardwareProfile] = None, settings: Optional[Settings] = None) -> List[str]:
    """Lines for the UI and the log."""
    p = profile or detect_hardware()
    s = settings or get_settings()
    g = p.best_gpu
    gpu = "none found"
    if g:
        gpu = f"{g.name or g.vendor} ({g.vendor}, VRAM {_fmt_gb(g.vram_gb) if g.vram_gb else 'unknown'}{', integrated' if g.integrated else ''})"
        if len(p.gpus) > 1:
            gpu += f" + {len(p.gpus) - 1} more"
    power = {True: "on battery", False: "plugged in"}.get(p.on_battery, "unknown")
    if p.has_battery is False:
        power = "desktop (no battery)"
    lines = [
        f"CPU: {p.physical_cores} cores / {p.logical_cores} threads ({p.system or 'unknown OS'})",
        f"RAM: {_fmt_gb(p.ram_total_gb)} total, {_fmt_gb(p.ram_available_gb)} available",
        f"GPU: {gpu}",
        f"Disk free: {_fmt_gb(p.disk_free_gb)} · Power: {power}",
        f"Workers: extraction {s.extract_workers}, matching {s.match_workers}, other steps {s.aux_workers}, "
        f"focal search {s.focal_workers}, rescue {s.rescue_workers}",
        f"Threads inside workers: OpenCV {s.cv2_threads}, BLAS {s.blas_threads} · lower priority: {'yes' if s.lower_priority else 'no'}",
        f"Memory budgets: features {s.feature_memory / 1e9:.2f} GB, matching indexes {s.index_memory / 1e9:.2f} GB "
        f"({s.index_memory_kept / 1e9:.2f} GB kept when built as needed), refinement up to {s.ba_max_obs:,} observations"
        + (" · low-RAM safe mode" if s.low_ram_mode else ""),
        f"GPU use: {'yes' if s.use_gpu else 'no'} ({s.gpu_reason})",
    ]
    lines += [f"Why: {r}" for r in s.reasons]
    if s.overrides:
        lines.append("Overrides: " + ", ".join(f"{k}={v}" for k, v in sorted(s.overrides.items())))
    lines += [f"Note: {n}" for n in p.notes]
    return lines


def summary_line() -> str:
    try:
        p, s = detect_hardware(), get_settings()
        g = p.best_gpu
        return (f"Hardware: {p.physical_cores}C/{p.logical_cores}T, RAM {_fmt_gb(p.ram_total_gb)} "
                f"({_fmt_gb(p.ram_available_gb)} free), GPU {g.name if g else 'none'} · "
                f"workers {s.extract_workers}/{s.match_workers}, OpenCV threads {s.cv2_threads}"
                + (", low-RAM mode" if s.low_ram_mode else ""))
    except Exception:  # noqa: BLE001
        return "Hardware: detection unavailable, safe defaults"


# Set BLAS limits early when this module is imported before NumPy.
if not _NUMPY_PRELOADED:
    try:
        _n = str(max(1, int(os.environ.get("ALIGNNER_BLAS_THREADS", "1"))))
        for _v in _BLAS_ENV:
            os.environ.setdefault(_v, _n)
    except Exception:  # noqa: BLE001
        pass
