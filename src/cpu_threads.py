"""How many CPU threads Alignner uses (no extra packages; imports neither NumPy nor OpenCV).

Alignner already spreads photos and pairs over one worker thread per core. When OpenCV and
the maths library under NumPy (OpenBLAS) start their own threads inside every one of those
workers, a 4-core PC has far more busy threads than cores. So:

  * at start, before NumPy is loaded, OMP / OpenBLAS / MKL get one thread per physical core
    (a value the user set themselves is kept);
  * while a pool of workers runs, OpenCV and OpenBLAS use one thread per worker; afterwards
    they get their threads back for the steps that run on one thread.

Overrides (environment variables):
  ALIGNNER_THREADS=N            use at most N threads (workers and maths threads)
  ALIGNNER_NESTED_THREADS=1     the old behaviour: leave OpenCV and maths threads alone
"""
from __future__ import annotations

import ctypes
import contextlib
import functools
import logging
import os
import subprocess
import sys
import contextlib
import threading
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

ENV_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
_BLAS_NAMES = (("scipy_openblas_get_num_threads64_", "scipy_openblas_set_num_threads64_"),
               ("scipy_openblas_get_num_threads", "scipy_openblas_set_num_threads"),
               ("openblas_get_num_threads64_", "openblas_set_num_threads64_"),
               ("openblas_get_num_threads", "openblas_set_num_threads"))


def nested_allowed() -> bool:
    """True when the user asked for the old behaviour."""
    return os.environ.get("ALIGNNER_NESTED_THREADS", "").strip().lower() in ("1", "true", "yes", "on")


def override() -> int:
    """ALIGNNER_THREADS as a positive number, 0 when unset or unreadable."""
    try:
        return max(0, int(os.environ.get("ALIGNNER_THREADS", "").strip() or 0))
    except ValueError:
        return 0


def _windows_cores() -> int:
    from ctypes import wintypes
    k32 = ctypes.windll.kernel32
    size = wintypes.DWORD(0)
    k32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(size))      # 0: one record per core
    if not size.value:
        return 0
    buf = ctypes.create_string_buffer(size.value)
    if not k32.GetLogicalProcessorInformationEx(0, buf, ctypes.byref(size)):
        return 0
    raw, at, n = buf.raw, 0, 0
    while at + 8 <= size.value:
        step = int.from_bytes(raw[at + 4:at + 8], "little")
        if step <= 0:
            break
        n += 1
        at += step
    return n


def _linux_cores() -> int:
    cores, pkg = set(), "0"
    with open("/proc/cpuinfo") as f:
        for line in f:
            key, _, val = line.partition(":")
            key = key.strip()
            if key == "physical id":
                pkg = val.strip()
            elif key == "core id":
                cores.add((pkg, val.strip()))
    return len(cores)


@functools.lru_cache(maxsize=1)
def _detected() -> int:
    try:
        if os.name == "nt":
            return _windows_cores()
        if sys.platform == "darwin":
            return int(subprocess.run(["sysctl", "-n", "hw.physicalcpu"], capture_output=True, text=True,
                                      timeout=2).stdout.strip())
        return _linux_cores()
    except Exception:  # noqa: BLE001 - detection is best effort
        return 0


def physical_cores() -> int:
    """Physical cores this process may use (logical cores when the system doesn't say)."""
    logical = os.cpu_count() or 2
    usable = logical
    if hasattr(os, "sched_getaffinity"):
        try:
            usable = min(logical, len(os.sched_getaffinity(0)))
        except OSError:
            pass
    return max(1, min(_detected() or logical, usable))


def budget() -> int:
    return override() or physical_cores()


def configure_env() -> None:
    """Size the maths libraries' threads. Has to run before NumPy is imported."""
    if nested_allowed():
        return
    n = str(budget())
    for k in ENV_VARS:
        if override():
            os.environ[k] = n
        else:
            os.environ.setdefault(k, n)


def _blas_libs():
    """(get, set) of every OpenBLAS loaded in this process. Best effort."""
    paths = set()
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/self/maps") as f:
                for line in f:
                    if "openblas" in line.lower() and "/" in line:
                        paths.add(line[line.index("/"):].strip())
        elif os.name == "nt":
            from ctypes import wintypes
            k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            me = wintypes.HANDLE(k32.GetCurrentProcess())
            arr, need = (ctypes.c_void_p * 1024)(), wintypes.DWORD()
            if psapi.EnumProcessModules(me, arr, ctypes.sizeof(arr), ctypes.byref(need)):
                name = ctypes.create_unicode_buffer(1024)
                for h in arr[:min(1024, need.value // ctypes.sizeof(ctypes.c_void_p))]:
                    psapi.GetModuleFileNameExW(me, ctypes.c_void_p(h), name, 1024)
                    if "openblas" in os.path.basename(name.value).lower():
                        paths.add(name.value)
    except Exception:  # noqa: BLE001
        return []
    out = []
    for p in sorted(paths):
        try:
            lib = ctypes.CDLL(p)
            for g, s in _BLAS_NAMES:
                if hasattr(lib, g) and hasattr(lib, s):
                    out.append((getattr(lib, g), getattr(lib, s)))
                    break
        except Exception:  # noqa: BLE001
            continue
    return out


def apply_override() -> None:
    """ALIGNNER_THREADS also caps OpenCV outside the pools."""
    n = override()
    if n and not nested_allowed():
        import cv2
        cv2.setNumThreads(n)
        for _, put in _blas_libs():
            put(n)


_lock = threading.Lock()
_active = 0
_saved = []          # (setter, value) to put back when the last pool ends


def _enter() -> None:
    global _active, _saved
    with _lock:
        _active += 1
        if _active > 1:
            return
        _saved = []
        try:
            import cv2
            _saved.append((cv2.setNumThreads, cv2.getNumThreads()))
            cv2.setNumThreads(1)
        except Exception:  # noqa: BLE001
            logger.debug("could not limit OpenCV threads", exc_info=True)
        for get, put in _blas_libs():
            try:
                _saved.append((put, get()))
                put(1)
            except Exception:  # noqa: BLE001
                pass


def _leave() -> None:
    global _active, _saved
    with _lock:
        _active -= 1
        if _active:
            return
        for put, n in _saved:
            try:
                put(n)
            except Exception:  # noqa: BLE001
                pass
        _saved = []


class WorkerPool(ThreadPoolExecutor):
    """A ThreadPoolExecutor whose workers don't each start more threads inside OpenCV and
    OpenBLAS. cv2.setNumThreads holds for the whole process, so it is set once around the
    pool (pools inside pools or side by side share it) and put back when the last one ends."""

    def __init__(self, max_workers=None, **kw):
        n = override()
        if n and max_workers:
            max_workers = min(max_workers, n)
        super().__init__(max_workers=max_workers, **kw)
        self._limited = False

    def __enter__(self):
        if self._max_workers > 1 and not nested_allowed():
            _enter()
            self._limited = True
        return super().__enter__()

    def __exit__(self, *exc):
        try:
            return super().__exit__(*exc)
        finally:
            if self._limited:
                self._limited = False
                _leave()


@contextlib.contextmanager
def thread_limit(n):
    """Hold OpenCV and the BLAS libraries to at most n threads for a while (n falsy: no change).

    Used by splat_make for its threads= argument. It used to live in hw_adapt, which was
    superseded by hw_tier and is no longer shipped; importing it there made every splat run
    with a thread limit end with ModuleNotFoundError."""
    if not n:
        yield
        return
    n = max(1, int(n))
    saved = []
    try:
        import cv2
        saved.append((cv2.setNumThreads, cv2.getNumThreads()))
        cv2.setNumThreads(n)
    except Exception:  # noqa: BLE001
        logger.debug("could not limit OpenCV threads", exc_info=True)
    for get, put in _blas_libs():
        try:
            saved.append((put, get()))
            put(n)
        except Exception:  # noqa: BLE001
            pass
    try:
        yield
    finally:
        for put, old in reversed(saved):
            try:
                put(old)
            except Exception:  # noqa: BLE001
                pass
