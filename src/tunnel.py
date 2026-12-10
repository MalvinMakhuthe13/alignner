"""
Reach the capture page from anywhere (mobile data), not just the same Wi-Fi.

Uses a Cloudflare *quick tunnel*: the free `cloudflared` program connects out from this
computer to Cloudflare and gets a random https://….trycloudflare.com address that
forwards to the local capture server. No account, no port forwarding, no cloud storage:
photos go straight from the phone to this computer. The address changes every session
and the page still needs the session's secret token.
"""
from __future__ import annotations

import os
import platform
import re
import shutil
import stat
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Callable, Optional

BIN = Path.home() / ".alignner" / "bin"
RELEASE = "https://github.com/cloudflare/cloudflared/releases/latest/download/"
URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


def _asset() -> str:
    sysname = platform.system().lower()
    arch = platform.machine().lower()
    arm = arch in ("arm64", "aarch64")
    if sysname == "windows":
        return "cloudflared-windows-amd64.exe"
    if sysname == "darwin":
        return "cloudflared-darwin-arm64.tgz" if arm else "cloudflared-darwin-amd64.tgz"
    return "cloudflared-linux-arm64" if arm else "cloudflared-linux-amd64"


def find_cloudflared() -> Optional[str]:
    exe = shutil.which("cloudflared")
    if exe:
        return exe
    local = BIN / ("cloudflared.exe" if os.name == "nt" else "cloudflared")
    return str(local) if local.exists() else None


def install_cloudflared(progress: Optional[Callable[[float, str], None]] = None) -> str:
    """Download the official cloudflared release from GitHub into ~/.alignner/bin."""
    BIN.mkdir(parents=True, exist_ok=True)
    asset = _asset()
    target = BIN / ("cloudflared.exe" if os.name == "nt" else "cloudflared")
    tmp = BIN / (asset + ".part")
    with urllib.request.urlopen(RELEASE + asset, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0); got = 0
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            f.write(chunk); got += len(chunk)
            if progress and total:
                progress(got / total, f"Downloading cloudflared {got / 1e6:.0f}/{total / 1e6:.0f} MB")
    if asset.endswith(".tgz"):
        import tarfile
        with tarfile.open(tmp) as t:
            m = next(x for x in t.getmembers() if x.name.endswith("cloudflared") and x.isfile())
            m.name = target.name
            t.extract(m, BIN, filter="data")
        tmp.unlink()
    else:
        tmp.replace(target)
    target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(target)


class Tunnel:
    """One quick tunnel to a local address, for as long as the capture session runs."""

    def __init__(self, local_url: str, exe: Optional[str] = None):
        self.local_url = local_url
        self.exe = exe or find_cloudflared()
        self.public_url: Optional[str] = None
        self.proc: Optional[subprocess.Popen] = None
        self.lines: list = []

    def start(self, timeout: float = 45.0) -> str:
        if not self.exe:
            raise RuntimeError("cloudflared is not installed")
        args = [self.exe, "tunnel", "--no-autoupdate"]
        if self.local_url.startswith("https://"):
            args.append("--no-tls-verify")          # our own self-signed certificate, this computer only
        args += ["--url", self.local_url]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     creationflags=flags)
        found = threading.Event()

        def read():
            for line in self.proc.stdout:
                self.lines.append(line.rstrip())
                m = URL_RE.search(line)
                if m and not self.public_url:
                    self.public_url = m.group(0); found.set()
        threading.Thread(target=read, daemon=True).start()
        t0 = time.time()
        while not found.wait(0.5):
            if self.proc.poll() is not None or time.time() - t0 > timeout:
                self.stop()
                raise RuntimeError("Could not open the internet link:\n" + "\n".join(self.lines[-8:]))
        return self.public_url

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
