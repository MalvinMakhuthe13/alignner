"""How much memory the computer has free now, without needing any extra package."""
from __future__ import annotations

import os


def free_gb(default: float = 2.0) -> float:
    """Memory programs can still take, in GB (default when the system doesn't say)."""
    try:
        if os.name == "nt":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (k, ctypes.c_ulonglong) for k in ("total", "avail", "total_page", "avail_page",
                                                      "total_virtual", "avail_virtual", "avail_extended")]
            s = Status()
            s.length = ctypes.sizeof(Status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
                return s.avail / 1024 ** 3
        else:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) / 1024 ** 2
    except (OSError, ValueError, AttributeError):
        pass
    return default                                   # a Mac doesn't say in a simple way
