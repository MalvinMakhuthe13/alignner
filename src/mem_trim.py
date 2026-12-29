"""Give freed memory back to the system between alignment stages.

After feature extraction, glibc can keep a lot of freed memory in the process (measured:
RSS about 1.9 GB after extraction, about 0.4 GB after malloc_trim). Trimming returns it,
which matters on a 16 GB PC with a browser open. It never changes results: it only
releases memory that is already free. Set ALIGNNER_TRIM=0 to turn it off.
"""
from __future__ import annotations

import gc
import os
import sys


def trim_memory() -> bool:
    """Collect garbage and release free heap memory to the OS. Never raises. True if trimmed."""
    if os.environ.get("ALIGNNER_TRIM", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    try:
        gc.collect()
    except Exception:  # noqa: BLE001
        pass
    try:
        if sys.platform.startswith("linux"):
            import ctypes
            libc = ctypes.CDLL("libc.so.6")
            if hasattr(libc, "malloc_trim"):
                libc.malloc_trim(0)
                return True
        elif os.name == "nt":
            import ctypes
            k32 = ctypes.windll.kernel32
            # ask the heap to coalesce and release free blocks; does not page out memory in use
            k32.GetProcessHeap.restype = ctypes.c_void_p
            k32.HeapCompact.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
            k32.HeapCompact(k32.GetProcessHeap(), 0)
            return True
    except Exception:  # noqa: BLE001
        pass
    return False
