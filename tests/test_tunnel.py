"""Anywhere link: the tunnel finds the public address cloudflared prints, and the
capture server hands out that address (with its token) and closes the tunnel on stop."""
import os
import stat
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.capture_server import CaptureServer  # noqa: E402
from src.live import LiveCapture  # noqa: E402
from src.tunnel import Tunnel  # noqa: E402

FAKE = """#!/usr/bin/env python3
import sys, time
print("INF Requesting new quick Tunnel on trycloudflare.com...", flush=True)
print("INF |  https://bright-lake-alignner-test.trycloudflare.com  |", flush=True)
print("ARGS " + " ".join(sys.argv[1:]), flush=True)
time.sleep(60)
"""


def _fake_exe(td):
    p = Path(td) / "cloudflared"
    p.write_text(FAKE)
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return str(p)


def test_tunnel_reads_public_address_and_stops():
    if os.name == "nt":
        return
    with tempfile.TemporaryDirectory() as td:
        t = Tunnel("https://127.0.0.1:8765", _fake_exe(td))
        assert t.start(timeout=10) == "https://bright-lake-alignner-test.trycloudflare.com"
        t.stop()
        assert t.proc.poll() is not None
        assert any("--no-tls-verify" in ln and "--url https://127.0.0.1:8765" in ln for ln in t.lines)


def test_capture_server_gives_the_anywhere_link():
    if os.name == "nt":
        return
    with tempfile.TemporaryDirectory() as td:
        srv = CaptureServer(LiveCapture(td + "/live"), host="127.0.0.1").start()
        try:
            import src.tunnel as tn
            orig = tn.find_cloudflared
            tn.find_cloudflared = lambda: _fake_exe(td)
            try:
                url = srv.open_to_internet()
            finally:
                tn.find_cloudflared = orig
            assert url == f"https://bright-lake-alignner-test.trycloudflare.com/?t={srv.token}"
        finally:
            srv.stop()
        assert srv.tunnel.proc.poll() is not None
