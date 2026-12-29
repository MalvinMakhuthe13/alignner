"""
Arrays kept in one temporary file and handed out as read-only memory maps.

The operating system pages them in when they're used and can drop them again under
memory pressure, so thousands of photos' features don't have to sit in RAM. The file
is unlinked at once on Linux/macOS (freed with the last array) and removed at exit elsewhere.
"""
from __future__ import annotations

import atexit
import errno
import mmap
import os
import shutil
import tempfile
import threading

import numpy as np


def _remove(folder: str):
    shutil.rmtree(folder, ignore_errors=True)


class DiskStore:
    CHUNK = 64 << 20

    def __init__(self, root: str | None = None, chunk: int | None = None):
        root = root or os.environ.get("ALIGNNER_SCRATCH") or None
        self.folder = tempfile.mkdtemp(prefix="alignner-", dir=root)
        atexit.register(_remove, self.folder)
        self.chunk = chunk or self.CHUNK
        self._lock = threading.Lock()
        self._map = None
        self._used = 0
        self._count = 0
        self.bytes = 0
        self._full = False

    def _grow(self, need: int):
        size = max(self.chunk, need)
        path = os.path.join(self.folder, f"{self._count}.bin")
        self._count += 1
        with open(path, "w+b") as fh:
            try:
                os.posix_fallocate(fh.fileno(), 0, size)   # a full disk fails here, not mid-write
            except AttributeError:
                fh.truncate(size)
            except OSError as e:
                if e.errno not in (errno.EOPNOTSUPP, errno.EINVAL):
                    raise
                fh.truncate(size)
            self._map = mmap.mmap(fh.fileno(), size)
        if os.name == "posix":
            os.unlink(path)                  # freed by the system even if we crash
        self._used = 0

    def put(self, a: np.ndarray) -> np.ndarray:
        """A read-only copy of `a` that lives on disk."""
        a = np.ascontiguousarray(a)
        if a.nbytes == 0:
            return a
        with self._lock:
            if self._map is None or self._used + a.nbytes > len(self._map):
                if self._full:
                    return a
                try:
                    self._grow(a.nbytes)
                except (OSError, ValueError):
                    self._full = True                # no room on disk: keep the rest in RAM
                    return a
            view = np.ndarray(a.shape, a.dtype, buffer=self._map, offset=self._used)
            self._used += (a.nbytes + 63) // 64 * 64
            self.bytes += a.nbytes
        view[...] = a
        view.flags.writeable = False
        return view

