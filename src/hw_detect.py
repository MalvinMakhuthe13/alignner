"""
What computer is this? CPU cores and threads, SIMD, memory and graphics cards.

Every probe has a time limit and a safe answer for when it fails, so detection never stops or hangs
Alignner. psutil is used when it is installed; otherwise the same facts come from the operating system
through the standard library. Tools that may be missing (nvidia-smi, PowerShell, lspci, system_profiler,
sysctl, wgpu) are simply skipped.

    hw = detect()          # a plain dict, see detect()
    print(describe(hw))
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

log = logging.getLogger("alignner.hw")

GB = 1024 ** 3
TIMEOUT = 5.0                 # seconds for one probe
FALLBACK_RAM_GB = 8.0         # assumed when memory can't be read at all
FALLBACK_THREADS = 2

VENDORS = {0x10DE: "nvidia", 0x1002: "amd", 0x1022: "amd", 0x8086: "intel", 0x106B: "apple",
           0x5143: "qualcomm", 0x1414: "microsoft"}

# Adapters that are not real graphics hardware.
_SOFTWARE = re.compile(r"basic (render|display)|llvmpipe|lavapipe|swiftshader|softpipe|software|virtualbox|vmware|"
                       r"virtio|qxl|cirrus|bochs|parallels|remote display|parsec|iddsample|citrix|aspeed|matrox|"
                       r"displaylink|spacedesk|indirect display", re.I)
_SOFTWARE_IDS = {0x1414, 0x1234, 0x1AF4, 0x1B36, 0x15AD, 0x80EE, 0x1A03, 0x102B, 0x1013}


# ───────────────────────────────────────────── safe probing
def _system() -> str:
    return platform.system()          # "Windows", "Linux", "Darwin"


def _psutil():
    try:
        import psutil
        return psutil
    except Exception:  # noqa: BLE001
        return None


def probe(name: str, fn: Callable, fallback=None, timeout: float = TIMEOUT, notes: Optional[list] = None):
    """Run one probe on a thread of its own. An error or a hang gives the fallback."""
    box: dict = {}

    def work():
        try:
            box["v"] = fn()
        except BaseException as e:  # noqa: BLE001 — a probe may fail in any way
            box["e"] = e

    t = threading.Thread(target=work, name=f"hw-{name}", daemon=True)
    t.start()
    t.join(timeout)
    why = None
    if t.is_alive():
        why = f"{name}: no answer in {timeout:g} s"
    elif "e" in box:
        why = f"{name}: {type(box['e']).__name__}: {box['e']}"
    if why:
        log.info("hardware probe failed: %s", why)
        if notes is not None:
            notes.append(why)
        return fallback
    return box.get("v", fallback)


def run_tool(cmd: List[str], timeout: float = TIMEOUT) -> Optional[str]:
    """Output of an outside tool, or None when it is missing, fails or takes too long."""
    exe = shutil.which(cmd[0])
    if not exe:
        return None
    kw = {"creationflags": 0x08000000} if os.name == "nt" else {}      # no console window
    try:
        r = subprocess.run([exe] + list(cmd[1:]), capture_output=True, text=True, errors="replace",
                           timeout=timeout, stdin=subprocess.DEVNULL, **kw)
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        log.info("%s: %s", cmd[0], e)
        return None
    return r.stdout if r.returncode == 0 else None


def _read(path) -> str:
    try:
        return Path(path).read_text(errors="replace").strip()
    except OSError:
        return ""


def _sysctl(key: str) -> str:
    return (run_tool(["sysctl", "-n", key], 2.0) or "").strip()


def _winreg(path: str, value: str):
    import winreg
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as k:
        return winreg.QueryValueEx(k, value)[0]


# ───────────────────────────────────────────── CPU
def cpu_counts() -> Tuple[int, int]:
    """(physical cores, threads)."""
    threads = os.cpu_count() or FALLBACK_THREADS
    cores = None
    ps = _psutil()
    if ps is not None:
        try:
            threads = ps.cpu_count(logical=True) or threads
            cores = ps.cpu_count(logical=False)
        except Exception:  # noqa: BLE001
            cores = None
    if not cores:
        s = _system()
        if s == "Linux":
            pairs, phys = set(), None
            for line in _read("/proc/cpuinfo").splitlines():
                k, _, v = line.partition(":")
                if k.strip() == "physical id":
                    phys = v.strip()
                elif k.strip() == "core id":
                    pairs.add((phys, v.strip()))
            cores = len(pairs) or None
        elif s == "Darwin":
            v = _sysctl("hw.physicalcpu")
            cores = int(v) if v.isdigit() else None
    return int(min(cores or threads, threads)), int(threads)


def cpu_name() -> str:
    s, name = _system(), ""
    if s == "Linux":
        m = re.search(r"^(?:model name|Hardware|cpu model)\s*:\s*(.+)$", _read("/proc/cpuinfo"), re.M)
        name = m.group(1) if m else ""
    elif s == "Windows":
        try:
            name = str(_winreg(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0", "ProcessorNameString"))
        except Exception:  # noqa: BLE001
            name = ""
    elif s == "Darwin":
        name = _sysctl("machdep.cpu.brand_string")
    return " ".join((name or platform.processor() or platform.machine() or "Unknown CPU").split())


def _numpy_features() -> Dict[str, bool]:
    for mod in ("numpy._core._multiarray_umath", "numpy.core._multiarray_umath"):
        try:
            m = importlib.import_module(mod)
            f = getattr(m, "__cpu_features__", None)
            if f:
                return {k.lower(): bool(v) for k, v in f.items()}
        except Exception:  # noqa: BLE001
            continue
    return {}


def simd_flags() -> Dict[str, bool]:
    out = {"avx2": False, "avx512": False, "neon": False}
    s, flags = _system(), None
    if s == "Linux":
        m = re.search(r"^(?:flags|Features)\s*:\s*(.+)$", _read("/proc/cpuinfo"), re.M)
        if m:
            f = set(m.group(1).split())
            flags = {"avx2": "avx2" in f, "avx512": "avx512f" in f, "neon": bool(f & {"asimd", "neon"})}
    elif s == "Darwin":
        if platform.machine().lower() in ("arm64", "aarch64"):
            flags = {"avx2": False, "avx512": False, "neon": True}
        else:
            f = set(_sysctl("machdep.cpu.leaf7_features").lower().split())
            if f:
                flags = {"avx2": "avx2" in f, "avx512": "avx512f" in f, "neon": False}
    elif s == "Windows":
        try:
            import ctypes
            has = ctypes.windll.kernel32.IsProcessorFeaturePresent
            # 40 AVX2, 41 AVX512F (Windows 10 2004 and later), 19 NEON
            flags = {"avx2": bool(has(40)), "avx512": bool(has(41)), "neon": bool(has(19))}
        except Exception:  # noqa: BLE001
            flags = None
    nf = _numpy_features()
    extra = {"avx2": nf.get("avx2", False), "avx512": nf.get("avx512f", False),
             "neon": nf.get("asimd", nf.get("neon", False))}
    for k in out:
        out[k] = bool((flags or {}).get(k) or extra[k])
    return out


# ───────────────────────────────────────────── memory
def memory() -> Tuple[float, float]:
    """(total GB, available GB). Raises when nothing can tell."""
    ps = _psutil()
    if ps is not None:
        try:
            vm = ps.virtual_memory()
            return vm.total / GB, vm.available / GB
        except Exception:  # noqa: BLE001
            pass
    s = _system()
    if s == "Windows":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (k, ctypes.c_ulonglong) for k in ("total", "avail", "tp", "ap", "tv", "av", "ae")]
        st = Status()
        st.length = ctypes.sizeof(Status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return st.total / GB, st.avail / GB
    elif s == "Darwin":
        total = int(_sysctl("hw.memsize")) / GB
        vm = run_tool(["vm_stat"], 2.0) or ""
        page = re.search(r"page size of (\d+)", vm)
        pages = sum(int(x) for x in re.findall(r"Pages (?:free|inactive|speculative):\s+(\d+)", vm))
        avail = pages * int(page.group(1)) / GB if page and pages else total / 2
        return total, avail
    else:
        info = {k: int(v) * 1024 for k, v in re.findall(r"^(\w+):\s+(\d+) kB", _read("/proc/meminfo"), re.M)}
        if "MemTotal" in info:
            return info["MemTotal"] / GB, info.get("MemAvailable", info.get("MemFree", 0)) / GB
    raise RuntimeError("memory size unknown")


def available_ram_gb() -> Optional[float]:
    try:
        return memory()[1]
    except Exception:  # noqa: BLE001
        return None


# ───────────────────────────────────────────── graphics
def vendor_of(name: str, vid: Optional[int] = None) -> str:
    if vid in VENDORS:
        return VENDORS[vid]
    n = (name or "").lower()
    for v, pat in (("nvidia", r"nvidia|geforce|quadro|tesla|\brtx\b|\bgtx\b"),
                   ("amd", r"\bamd\b|radeon|\bati\b|advanced micro"),
                   ("intel", r"intel|\biris\b|\buhd\b"), ("apple", r"apple"), ("qualcomm", r"qualcomm|adreno"),
                   ("microsoft", r"microsoft")):
        if re.search(pat, n):
            return v
    return "unknown"


def classify(name: str, vendor: str, vram_gb: Optional[float] = None) -> str:
    """"discrete", "integrated" or "software", from the name first (Windows reports 1–2 GB for
    integrated Intel graphics, so the memory figure alone misleads)."""
    n = " ".join(re.sub(r"\((r|tm|c)\)", " ", (name or "").lower()).split())
    if _SOFTWARE.search(n) or vendor == "microsoft":
        return "software"
    if vendor == "nvidia":
        return "discrete"
    if vendor in ("apple", "qualcomm"):
        return "integrated"
    if vendor == "intel":
        # Arc A/B cards, Iris Xe MAX, Data Center Flex/Max are separate cards; "Arc Graphics", "Arc 140V" are built in
        if re.search(r"arc (pro )?[ab]\d{2,3}|xe max|data center|\bdg[12]\b|flex \d|battlemage|alchemist", n):
            return "discrete"
        return "integrated"
    if vendor == "amd":
        if re.search(r"\brx\b|radeon pro|\br[579] \d|firepro|instinct|radeon vii|\bhd [5-8]\d{3}|navi|polaris|"
                     r"ellesmere|baffin|lexa|tonga|fiji|hawaii|vega 10|vega 20|\bw\d{4}", n):
            return "discrete"
        if re.search(r"radeon( vega)?( \d+)? graphics|vega \d+ graphics|\b\d{3,4}[ms]\b|renoir|"
                     r"cezanne|lucienne|barcelo|rembrandt|phoenix|hawk point|raphael|granite ridge|mendocino|"
                     r"picasso|raven|strix|krackan|van gogh|vangogh|apu", n):
            return "integrated"
    return "discrete" if (vram_gb or 0) >= 3 else "integrated"


def gpu(name: str, *, vid: Optional[int] = None, vram_gb: Optional[float] = None, kind: Optional[str] = None,
        driver: str = "", source: str = "") -> dict:
    vendor = vendor_of(name, vid)
    if vid in _SOFTWARE_IDS:
        kind = "software"
    kind = kind or classify(name, vendor, vram_gb)
    vram = round(float(vram_gb), 2) if vram_gb and vram_gb > 0 else None
    return {"name": " ".join((name or "Unknown GPU").split()), "vendor": vendor, "kind": kind,
            "vram_gb": vram if kind == "discrete" else None, "shared_gb": None,
            "driver": driver or "", "source": source}


def nvidia_gpus() -> List[dict]:
    out = run_tool(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"], 4.0)
    gpus = []
    for line in (out or "").splitlines():
        v = [x.strip() for x in line.split(",")]
        if len(v) < 2 or not v[0]:
            continue
        try:
            mem = float(v[1]) / 1024
        except ValueError:
            mem = None
        gpus.append(gpu(v[0], vid=0x10DE, vram_gb=mem, driver=v[2] if len(v) > 2 else "", source="nvidia-smi"))
    return gpus


def _win_registry_vram() -> Dict[str, float]:
    """Real video memory per adapter name. WMI's AdapterRAM stops at 4 GB; the registry doesn't."""
    import winreg
    base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    found: Dict[str, float] = {}
    for i in range(16):
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base + f"\\{i:04d}") as k:
                desc = str(winreg.QueryValueEx(k, "DriverDesc")[0])
                for key in ("HardwareInformation.qwMemorySize", "HardwareInformation.MemorySize"):
                    try:
                        val = winreg.QueryValueEx(k, key)[0]
                    except OSError:
                        continue
                    if isinstance(val, bytes):
                        val = int.from_bytes(val[:8], "little")
                    if val:
                        found[" ".join(desc.split()).lower()] = int(val) / GB
                        break
        except OSError:
            continue
    return found


def windows_gpus() -> List[dict]:
    out = run_tool(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                    "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM,PNPDeviceID,DriverVersion"
                    " | ConvertTo-Json -Compress"], 8.0)
    if not out or not out.strip():
        return []
    rows = json.loads(out)
    rows = [rows] if isinstance(rows, dict) else rows
    try:
        real = _win_registry_vram()
    except Exception:  # noqa: BLE001
        real = {}
    gpus = []
    for r in rows:
        name = " ".join(str(r.get("Name") or "").split())
        if not name:
            continue
        m = re.search(r"VEN_([0-9A-Fa-f]{4})", str(r.get("PNPDeviceID") or ""))
        vid = int(m.group(1), 16) if m else None
        mem = real.get(name.lower()) or ((int(r.get("AdapterRAM") or 0) & 0xFFFFFFFF) / GB or None)
        gpus.append(gpu(name, vid=vid, vram_gb=mem, driver=str(r.get("DriverVersion") or ""), source="wmi"))
    return gpus


def _lspci() -> Dict[str, Tuple[str, int]]:
    """PCI slot → (name, vendor id) for display controllers."""
    out = run_tool(["lspci", "-nn", "-D"], 3.0) or ""
    found = {}
    for line in out.splitlines():
        m = re.match(r"(\S+) (?:VGA compatible controller|3D controller|Display controller)[^:]*: (.+?) "
                     r"\[([0-9a-fA-F]{4}):[0-9a-fA-F]{4}\]", line)
        if m:
            found[m.group(1)] = (m.group(2), int(m.group(3), 16))
    return found


def linux_gpus(root: str = "/sys/class/drm") -> List[dict]:
    pci = _lspci()
    gpus, seen = [], set()
    for card in sorted(Path(root).glob("card[0-9]*")) if Path(root).is_dir() else []:
        if "-" in card.name:
            continue
        dev = card / "device"
        try:
            vid = int(_read(dev / "vendor"), 16)
        except ValueError:
            continue
        slot = os.path.realpath(dev).rsplit("/", 1)[-1]
        seen.add(slot)
        did = _read(dev / "device")
        name = pci.get(slot, (f"{VENDORS.get(vid, 'GPU').capitalize()} graphics ({did})", vid))[0]
        vram = _read(dev / "mem_info_vram_total") or _read(dev / "lmem_total_bytes")
        mem = int(vram) / GB if vram.isdigit() else None
        drv = os.path.basename(os.path.realpath(dev / "driver")) if (dev / "driver").exists() else ""
        gpus.append(gpu(name, vid=vid, vram_gb=mem, driver=drv, source="sysfs"))
    for slot, (name, vid) in pci.items():
        if slot not in seen:
            gpus.append(gpu(name, vid=vid, source="lspci"))
    return gpus


def _parse_size(s) -> Optional[float]:
    m = re.search(r"([\d.]+)\s*(GB|MB|TB)", str(s or ""), re.I)
    if not m:
        return None
    return float(m.group(1)) * {"MB": 1 / 1024, "GB": 1, "TB": 1024}[m.group(2).upper()]


def mac_gpus() -> List[dict]:
    out = run_tool(["system_profiler", "SPDisplaysDataType", "-json"], 8.0)
    if not out:
        return []
    gpus = []
    for r in json.loads(out).get("SPDisplaysDataType", []):
        name = r.get("sppci_model") or r.get("_name") or ""
        vend = str(r.get("spdisplays_vendor", ""))
        m = re.search(r"0x([0-9a-fA-F]{4})", vend)
        vid = int(m.group(1), 16) if m else (0x106B if "apple" in vend.lower() else None)
        mem = _parse_size(r.get("spdisplays_vram") or r.get("_spdisplays_vram"))
        g = gpu(name, vid=vid, vram_gb=mem, source="system_profiler")
        cores = str(r.get("sppci_cores") or "")
        if cores.isdigit():
            g["cores"] = int(cores)
        gpus.append(g)
    return gpus


_WGPU_PROBE = r"""
import json, wgpu
g = wgpu.gpu
ads = g.enumerate_adapters_sync() if hasattr(g, "enumerate_adapters_sync") else g.request_adapters(power_preference="high-performance")
out = []
for a in ads:
    i = dict(a.info)
    out.append({"name": i.get("device", ""), "vendor_id": i.get("vendor_id"), "type": i.get("adapter_type", ""),
                "backend": i.get("backend_type", "")})
print(json.dumps(out))
"""


def wgpu_gpus() -> List[dict]:
    """Adapters wgpu can use, asked in a separate process so a driver crash can't take Alignner down."""
    if importlib.util.find_spec("wgpu") is None or not sys.executable:
        return []
    out = run_tool([sys.executable, "-c", _WGPU_PROBE], 8.0)
    kinds = {"DiscreteGPU": "discrete", "IntegratedGPU": "integrated", "CPU": "software", "VirtualGPU": "software"}
    gpus, seen = [], set()
    for a in json.loads(out) if out else []:
        name = a.get("name") or ""
        if not name or name in seen:
            continue
        seen.add(name)
        g = gpu(name, vid=a.get("vendor_id") or None, kind=kinds.get(a.get("type")), source="wgpu")
        g["backend"] = a.get("backend", "")
        g["wgpu"] = True
        gpus.append(g)
    return gpus


def merge_gpus(lists: List[List[dict]]) -> List[dict]:
    """One entry per card. Earlier lists win; later ones fill in what is missing."""
    merged: List[dict] = []
    for lst in lists:
        taken = set()
        for g in lst:
            same = [i for i, m in enumerate(merged) if i not in taken and m["vendor"] == g["vendor"]]
            exact = [i for i in same if merged[i]["name"].lower() == g["name"].lower()]
            alike = [i for i in same if merged[i]["kind"] == g["kind"]]
            pick = (exact or alike or [None])[0]
            if pick is None:
                merged.append(dict(g))
                taken.add(len(merged) - 1)
                continue
            taken.add(pick)
            m = merged[pick]
            for k, v in g.items():
                if v and not m.get(k):
                    m[k] = v
    return merged


def detect_gpus(notes: Optional[list] = None, timeout: float = 10.0) -> List[dict]:
    s = _system()
    probes = []
    if s != "Darwin":
        probes.append(("nvidia-smi", nvidia_gpus))
    probes.append({"Windows": ("windows gpus", windows_gpus), "Darwin": ("mac gpus", mac_gpus)}.get(
        s, ("linux gpus", linux_gpus)))
    probes.append(("wgpu", wgpu_gpus))
    res: List[List[dict]] = [[] for _ in probes]

    def one(i, name, fn):
        res[i] = probe(name, fn, [], timeout, notes) or []
    ts = [threading.Thread(target=one, args=(i, n, f), daemon=True) for i, (n, f) in enumerate(probes)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout + 1)
    return [g for g in merge_gpus(res) if g["kind"] != "software"]


# ───────────────────────────────────────────── everything
def fallback() -> dict:
    n = os.cpu_count() or FALLBACK_THREADS
    return {"os": _system(), "arch": platform.machine().lower(), "cpu": "Unknown CPU", "cores": n, "threads": n,
            "avx2": False, "avx512": False, "neon": False, "ram_gb": FALLBACK_RAM_GB,
            "ram_avail_gb": FALLBACK_RAM_GB / 2, "gpus": [], "notes": []}


def detect(timeout: float = TIMEOUT) -> dict:
    """{"os", "arch", "cpu", "cores", "threads", "avx2", "avx512", "neon", "ram_gb", "ram_avail_gb",
    "gpus": [{"name", "vendor", "kind": "discrete"|"integrated", "vram_gb", "shared_gb", ...}], "notes"}"""
    hw = fallback()
    notes = hw["notes"]
    try:
        hw["cores"], hw["threads"] = probe("cpu count", cpu_counts, (hw["cores"], hw["threads"]), timeout, notes)
        hw["cpu"] = probe("cpu name", cpu_name, hw["cpu"], timeout, notes)
        hw.update(probe("simd", simd_flags, {}, timeout, notes))
        total, avail = probe("memory", memory, (hw["ram_gb"], hw["ram_avail_gb"]), timeout, notes)
        hw["ram_gb"], hw["ram_avail_gb"] = round(total, 2), round(avail, 2)
        hw["gpus"] = detect_gpus(notes, 10.0 if timeout >= TIMEOUT else timeout)
        for g in hw["gpus"]:
            if g["kind"] == "integrated":
                # built-in graphics borrow system memory: about half on PCs, about three quarters on Apple silicon
                g["shared_gb"] = round(hw["ram_gb"] * (0.75 if g["vendor"] == "apple" else 0.5), 1)
    except Exception as e:  # noqa: BLE001
        notes.append(f"detect: {type(e).__name__}: {e}")
    return hw


def describe(hw: dict) -> str:
    """One plain line about the computer."""
    cores, threads = hw.get("cores"), hw.get("threads")
    bits = [hw.get("cpu") or "Unknown CPU",
            f"{cores} cores" + (f" / {threads} threads" if threads != cores else "")]
    simd = "AVX-512" if hw.get("avx512") else "AVX2" if hw.get("avx2") else "NEON" if hw.get("neon") else ""
    if simd:
        bits.append(simd)
    bits.append(f"{hw.get('ram_gb', 0):.1f} GB RAM ({hw.get('ram_avail_gb', 0):.1f} GB free)")
    gpus = hw.get("gpus") or []
    for g in gpus:
        if g.get("kind") == "discrete":
            bits.append(f"{g['name']} (dedicated, " + (f"{g['vram_gb']:.0f} GB)" if g.get("vram_gb") else "memory unknown)"))
        else:
            bits.append(f"{g['name']} (integrated, shares RAM)")
    if not any(g.get("kind") == "discrete" for g in gpus):
        bits.append("no dedicated GPU")
    return ", ".join(bits)


if __name__ == "__main__":
    print(json.dumps(detect(), indent=2))
