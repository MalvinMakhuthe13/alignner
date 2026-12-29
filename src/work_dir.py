"""
Where Alignner keeps its working files (photos, exports, Brush's saves).

In order: ALIGNNER_WORKDIR, the folder chosen in the app (kept in ~/.alignner/settings.json), then the
system's temp folder (TEMP / TMP). When that temp folder is on a spinning hard disk and Alignner's own
folder (ALIGNNER_HOME, ~/.alignner) is on an SSD with room, the SSD is used instead.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional

MIN_FREE_GB = 10


def _brush():
    from . import brush_run
    return brush_run


def _usable(path) -> Optional[Path]:
    try:
        p = Path(os.path.expandvars(os.path.expanduser(str(path))))
        if not p.is_absolute():
            return None
        p.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=p):
            pass
        return p
    except (OSError, ValueError):
        return None


def is_ssd(path) -> Optional[bool]:
    """True for an SSD, False for a spinning disk, None when unknown."""
    try:
        p = Path(path).resolve()
        if os.name == "nt":
            return _windows_ssd(p.drive)
        dev = os.stat(p).st_dev
        node = Path(f"/sys/dev/block/{os.major(dev)}:{os.minor(dev)}").resolve()
        for d in (node, node.parent):
            q = d / "queue" / "rotational"
            if q.exists():
                return q.read_text().strip() == "0"
    except Exception:  # noqa: BLE001
        pass
    return None


def _windows_ssd(drive: str) -> Optional[bool]:
    """Asks Windows whether the drive has a seek penalty (hard disks do)."""
    import ctypes
    from ctypes import wintypes
    if len(drive) != 2:
        return None
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateFileW.restype = wintypes.HANDLE
    k.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                              wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    k.DeviceIoControl.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
                                  ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p, ctypes.c_void_p]
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    h = k.CreateFileW("\\\\.\\" + drive, 0, 3, None, 3, 0, None)
    if h in (None, wintypes.HANDLE(-1).value):
        return None
    try:
        query = (ctypes.c_uint32 * 3)(7, 0, 0)             # StorageDeviceSeekPenaltyProperty
        out, got = (ctypes.c_uint32 * 3)(), wintypes.DWORD()
        if not k.DeviceIoControl(h, 0x2D1400, query, 12, out, 12, ctypes.byref(got), None) or got.value < 9:
            return None
        return not (out[2] & 0xFF)
    finally:
        k.CloseHandle(h)


def chosen() -> str:
    return os.environ.get("ALIGNNER_WORKDIR") or str(_brush()._settings().get("work_dir") or "")


def choose(path: str) -> Optional[Path]:
    """Keep this folder for next time ('' goes back to automatic). None when it can't be used."""
    p = _usable(path) if path else None
    if path and p is None:
        return None
    b = _brush()
    s = b._settings()
    s.pop("work_dir", None)
    if p:
        s["work_dir"] = str(p)
    b.SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    b.SETTINGS.write_text(json.dumps(s, indent=2), encoding="utf-8")
    return p or root()


_AUTO: dict = {}


def root() -> Path:
    c = chosen()
    if c and (p := _usable(c)):
        return p
    tmp = Path(tempfile.gettempdir())
    home = Path(_brush().SETTINGS).parent
    key = (str(tmp), str(home))
    if key not in _AUTO:
        pick = tmp
        try:
            if is_ssd(tmp) is False and home.exists() and is_ssd(home) \
                    and shutil.disk_usage(home).free / 2 ** 30 >= MIN_FREE_GB:
                pick = _usable(home / "work") or tmp
        except OSError:
            pass
        _AUTO[key] = pick
    return _AUTO[key]


def make(prefix: str = "alignner_") -> str:
    """A new working folder."""
    return tempfile.mkdtemp(prefix=prefix, dir=str(root()))
