"""Live capture: per-photo checks, background re-alignment, coverage score and the
phone upload server (token, image-only)."""
import json
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.live import CachedSfM, LiveCapture, photo_check  # noqa: E402
from src.sfm import IncrementalSfM  # noqa: E402
from src.capture_server import CaptureServer  # noqa: E402
from tests.synthetic_scene import make_scene  # noqa: E402


def test_photo_check_flags_blur_and_darkness():
    with tempfile.TemporaryDirectory() as td:
        paths, _, _ = make_scene(td, n=1)
        img = cv2.imread(paths[0])
        assert photo_check(img)["ok"]
        assert "blurry" in " ".join(photo_check(cv2.GaussianBlur(img, (0, 0), 6))["issues"])
        assert "too dark" in photo_check((img * 0.1).astype(np.uint8))["issues"]


def test_live_session_places_photos_and_score_grows():
    with tempfile.TemporaryDirectory() as td:
        paths, _, _ = make_scene(td + "/img", n=12)
        lc = LiveCapture(td + "/live")
        for p in paths[:6]:
            assert lc.add(Path(p).read_bytes())["ok"]
        lc.solve(); s1 = lc.status()
        assert lc._sfm._store is not None
        assert all(not r["desc"].flags.writeable for r in lc._sfm._feat.values()
                   if isinstance(r, dict))
        # The second batch must extend the existing reconstruction, not call run()
        # and rebuild the complete scene from scratch.
        def unexpected_full_rebuild(_paths):
            raise AssertionError("live capture performed a full reconstruction instead of extending it")
        lc._sfm.run = unexpected_full_rebuild
        for p in paths[6:]:
            lc.add(Path(p).read_bytes())
        lc.solve(); s2 = lc.status(points=500)
        assert s2["placed"] == 12
        assert s2["score"] > s1["score"]
        assert sum(sum(1 for c in b["sectors"] if c) for b in s2["dome"]) >= 6
        assert s2["next"] and len(s2["points"]) == 500
        assert lc._sfm.focal_override is not None          # focal search done once, then kept



def test_live_session_resumes_saved_photos_and_settings():
    with tempfile.TemporaryDirectory() as td:
        paths, _, _ = make_scene(td + "/img", n=5)
        folder = Path(td) / "live"
        first = LiveCapture(str(folder), has_inside=True, span=180)
        for p in paths[:4]:
            first.add(Path(p).read_bytes(), mode="inside")
        assert len(first.shots) == 4

        resumed = LiveCapture(str(folder))
        assert len(resumed.shots) == 4
        assert resumed.has_inside
        assert resumed.span == 180
        assert all(s.mode == "inside" for s in resumed.shots)

        # New photos continue the durable sequence instead of overwriting a prior shot.
        result = resumed.add(Path(paths[4]).read_bytes(), mode="outside")
        assert result["index"] == 4
        assert (folder / "live_0004_outside.jpg").exists()
        assert len(list(folder.glob("live_*.jpg"))) == 5

def test_capture_server_needs_token_and_takes_only_images():
    with tempfile.TemporaryDirectory() as td:
        paths, _, _ = make_scene(td + "/img", n=2)
        srv = CaptureServer(LiveCapture(td + "/live"), host="127.0.0.1").start()
        assert srv.https and srv.url.startswith("https://")
        base = f"https://127.0.0.1:{srv.port}"
        import ssl
        ctx = ssl.create_default_context(); ctx.check_hostname = False; ctx.verify_mode = ssl.CERT_NONE

        def req(path, data=None):
            try:
                r = urllib.request.urlopen(urllib.request.Request(base + path, data=data,
                                                                  method="POST" if data else "GET"), context=ctx)
                return r.status, r.read()
            except urllib.error.HTTPError as e:
                return e.code, e.read()
        try:
            assert req("/")[0] == 403 and req("/status?t=wrong")[0] == 403
            assert req("/upload?t=wrong", b"x")[0] == 403
            assert req("/?t=" + srv.token)[0] == 200
            assert req("/upload?t=" + srv.token, b"not a photo")[0] == 400
            code, body = req("/upload?t=" + srv.token + "&mode=detail", Path(paths[0]).read_bytes())
            assert code == 200 and json.loads(body)["index"] == 0
            st = json.loads(req("/status?t=" + srv.token)[1])
            assert st["photos"] == 1 and st["shots"][0]["mode"] == "detail"
            names = sorted(p.name for p in Path(td, "live").iterdir() if p.name.startswith("live_"))
            assert names == ["live_0000_detail.jpg"]
            assert (Path(td, "live") / "session.json").exists()
        finally:
            srv.stop()


def test_phone_page_shoots_by_itself_with_live_camera():
    """In a real browser with a camera: the page opens the camera over HTTPS and sends
    full-resolution photos without any confirm step (auto shoot and shutter tap)."""
    import pytest
    pw = pytest.importorskip("playwright.sync_api")
    with tempfile.TemporaryDirectory() as td:
        srv = CaptureServer(LiveCapture(td + "/live"), host="127.0.0.1").start()
        try:
            with pw.sync_playwright() as p:
                try:
                    b = p.chromium.launch(args=["--use-fake-device-for-media-stream",
                                                "--use-fake-ui-for-media-stream"])
                except Exception:
                    pytest.skip("no browser installed")
                ctx = b.new_context(ignore_https_errors=True, permissions=["camera"])
                pg = ctx.new_page()
                pg.goto(f"https://127.0.0.1:{srv.port}/?t={srv.token}")
                deadline = time.time() + 20
                while time.time() < deadline and not srv.session.shots:
                    time.sleep(0.5)
                assert srv.session.shots, "auto shoot took no photo"
                # Verify auto capture first, then stop it so an automatic frame
                # cannot race the manual shutter's exact +1 assertion.
                pg.click("#auto")
                deadline = time.time() + 3
                last = len(srv.session.shots)
                quiet_since = time.time()
                while time.time() < deadline and time.time() - quiet_since < 1.0:
                    current = len(srv.session.shots)
                    if current != last:
                        last, quiet_since = current, time.time()
                    time.sleep(0.1)
                n = len(srv.session.shots)
                pg.click("#shutter")
                deadline = time.time() + 10
                while time.time() < deadline and len(srv.session.shots) == n:
                    time.sleep(0.3)
                assert len(srv.session.shots) == n + 1
                assert not pg.is_visible("#fallback")
                b.close()
        finally:
            srv.stop()


def test_phone_app_keeps_photos_offline_and_sends_them_once():
    """The installable app (docs/capture) pairs through the link, keeps photos on the phone
    while offline and sends each one exactly once when the connection returns."""
    import functools
    import http.server
    import threading
    from urllib.parse import quote
    import pytest
    pw = pytest.importorskip("playwright.sync_api")
    import src.capture_server as cs

    class Q(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass
    root = str(Path(__file__).resolve().parents[1] / "docs" / "capture")
    web = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Q, directory=root))
    threading.Thread(target=web.serve_forever, daemon=True).start()
    origin = f"http://localhost:{web.server_address[1]}"
    old = cs.APP_ORIGIN, cs.APP_URL
    cs.APP_ORIGIN, cs.APP_URL = origin, origin + "/"
    with tempfile.TemporaryDirectory() as td:
        srv = cs.CaptureServer(LiveCapture(td + "/live"), host="127.0.0.1").start()
        try:
            link = f"{origin}/#s={quote(f'https://127.0.0.1:{srv.port}', safe='')}&t={srv.token}"
            with pw.sync_playwright() as p:
                try:
                    b = p.chromium.launch(args=["--use-fake-device-for-media-stream",
                                                "--use-fake-ui-for-media-stream"])
                except Exception:
                    pytest.skip("no browser installed")
                ctx = b.new_context(ignore_https_errors=True, permissions=["camera"])
                pg = ctx.new_page()
                pg.goto(link); pg.click("#go")

                def wait(cond, t=25):
                    end = time.time() + t
                    while time.time() < end and not cond():
                        time.sleep(0.4)
                    return cond()
                assert wait(lambda: len(srv.session.shots) >= 1)
                # The first auto-shot proves camera capture works. Disable auto
                # before testing the manual offline queue to avoid extra frames.
                pg.click("#auto")
                time.sleep(1.2)  # allow any in-flight canvas.toBlob upload to settle
                n = len(srv.session.shots)
                ctx.set_offline(True)
                for _ in range(3):
                    pg.click("#shutter"); time.sleep(0.7)
                time.sleep(2)
                assert len(srv.session.shots) == n
                assert "3 waiting" in pg.inner_text("#count")
                ctx.set_offline(False)
                assert wait(lambda: len(srv.session.shots) == n + 3)
                time.sleep(4)
                assert len(srv.session.shots) == n + 3          # no duplicates
                b.close()
        finally:
            srv.stop(); web.shutdown()
            cs.APP_ORIGIN, cs.APP_URL = old


def test_quick_preview_from_a_live_session():
    """Phone → /preview/start → turntable frames and the spin viewer, from the session's
    current alignment, plus a standalone HTML to send the client."""
    import ssl
    with tempfile.TemporaryDirectory() as td:
        paths, _, _ = make_scene(td + "/img", n=12)
        lc = LiveCapture(td + "/live")
        for p in paths:
            lc.add(Path(p).read_bytes())
        srv = CaptureServer(lc, host="127.0.0.1").start()
        ctx = ssl.create_default_context(); ctx.check_hostname = False; ctx.verify_mode = ssl.CERT_NONE
        base = f"https://127.0.0.1:{srv.port}"

        def req(path, data=None):
            try:
                r = urllib.request.urlopen(urllib.request.Request(base + path, data=data,
                                                                  method="POST" if data is not None else "GET"),
                                           context=ctx)
                return r.status, r.read()
            except urllib.error.HTTPError as e:
                return e.code, e.read()
        try:
            end = time.time() + 240
            while time.time() < end and (lc.rec is None or lc.solving):
                time.sleep(1)
            assert lc.rec is not None
            code, body = req(f"/preview/start?t={srv.token}", b"")
            assert code == 200 and json.loads(body)["started"]
            end = time.time() + 600
            while time.time() < end:
                st = json.loads(req(f"/preview/status?t={srv.token}")[1])
                if st["state"] in ("done", "error"):
                    break
                time.sleep(2)
            assert st["state"] == "done", st
            assert st["frames"] == 48
            code, jpg = req(f"/preview/f/0?t={srv.token}")
            assert code == 200 and cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR) is not None
            assert req(f"/preview/f/0?t=wrong")[0] == 403
            code, html = req(f"/preview?t={srv.token}")
            assert code == 200 and b"/preview/f/47" in html
            info = lc.preview["info"]
            assert Path(info["html"]).stat().st_size > 10_000 and Path(info["ply"]).exists()
        finally:
            srv.stop()


def test_front_only_goal_scores_only_the_front():
    """A TV on a wall: covering just the front arc counts as complete coverage there, and
    the guidance never asks to walk round the back."""
    with tempfile.TemporaryDirectory() as td:
        paths, _, _ = make_scene(td + "/img", n=24)
        front = paths[:6]                                   # ~90° of the orbit
        full = LiveCapture(td + "/a")
        part = LiveCapture(td + "/b", span=90)
        for p in front:
            full.add(Path(p).read_bytes()); part.add(Path(p).read_bytes())
        full.solve(); part.solve()
        f, p_ = full.status(), part.status()
        assert p_["parts"]["coverage"]["value"] > 2 * f["parts"]["coverage"]["value"]
        assert p_["score"] > f["score"]
        assert "walk round" not in p_["next"]
        assert not any(p_["dome"][2]["active"])


def test_done_on_the_phone_finishes_the_capture():
    """✓ Done stops the camera, sends what's left and tells the computer to take over."""
    import pytest
    pw = pytest.importorskip("playwright.sync_api")
    with tempfile.TemporaryDirectory() as td:
        srv = CaptureServer(LiveCapture(td + "/live"), host="127.0.0.1").start()
        try:
            with pw.sync_playwright() as p:
                try:
                    b = p.chromium.launch(args=["--use-fake-device-for-media-stream",
                                                "--use-fake-ui-for-media-stream"])
                except Exception:
                    pytest.skip("no browser installed")
                ctx = b.new_context(ignore_https_errors=True, permissions=["camera"])
                pg = ctx.new_page()
                pg.goto(f"https://127.0.0.1:{srv.port}/?t={srv.token}")
                end = time.time() + 20
                while time.time() < end and not srv.session.shots:
                    time.sleep(0.4)
                pg.click("#shutter"); time.sleep(0.3)
                pg.click("#done")
                end = time.time() + 20
                while time.time() < end and not srv.session.finished:
                    time.sleep(0.4)
                assert srv.session.finished
                assert pg.is_visible("#fin")
                assert len(srv.session.shots) >= 2
                b.close()
        finally:
            srv.stop()

def test_live_feature_cache_keeps_normal_and_wide_features_separate(monkeypatch):
    calls = []

    def fake_features(self, path, affine=None):
        calls.append((str(path), bool(affine)))
        return {"path": str(path), "affine": bool(affine)}

    monkeypatch.setattr(IncrementalSfM, "_features_one", fake_features)
    sfm = CachedSfM(affine=False)

    normal = sfm._features_one("same-photo.jpg")
    assert sfm._features_one("same-photo.jpg") is normal

    wide = sfm._features_one("same-photo.jpg", True)
    assert wide is not normal
    assert sfm._features_one("same-photo.jpg", True) is wide

    # The default follows the current mode, so a later wide-mode extraction
    # cannot accidentally receive the normal-mode cache entry.
    sfm.affine = True
    assert sfm._features_one("same-photo.jpg") is wide
    assert calls == [("same-photo.jpg", False), ("same-photo.jpg", True)]

def test_live_feature_mode_change_invalidates_only_affected_pair_matches(monkeypatch):
    def fake_features(self, path, affine=None):
        return {"path": str(path), "affine": bool(affine)}

    monkeypatch.setattr(IncrementalSfM, "_features_one", fake_features)
    sfm = CachedSfM(affine=False)
    sfm._features_one("a.jpg")
    sfm._features_one("b.jpg")
    sfm._features_one("c.jpg")
    sfm._pairs = {
        ("a.jpg", "b.jpg"): object(),
        ("b.jpg", "c.jpg"): object(),
        ("a.jpg", "c.jpg"): object(),
    }

    sfm._features_one("a.jpg", True)

    assert set(sfm._pairs) == {("b.jpg", "c.jpg")}
    assert sfm._features_one("a.jpg", True)["affine"] is True

def test_live_cached_feature_mode_switch_back_invalidates_pair_matches(monkeypatch):
    calls = []

    def fake_features(self, path, affine=None):
        calls.append((str(path), bool(affine)))
        return {"path": str(path), "affine": bool(affine)}

    monkeypatch.setattr(IncrementalSfM, "_features_one", fake_features)
    sfm = CachedSfM(affine=False)

    normal = sfm._features_one("a.jpg")
    sfm._features_one("b.jpg")
    sfm._pairs[("a.jpg", "b.jpg")] = object()

    wide = sfm._features_one("a.jpg", True)
    assert wide["affine"] is True
    sfm._pairs[("a.jpg", "b.jpg")] = object()

    # The normal features are cached, but returning them must still invalidate
    # matches made against the wide keypoint indices.
    assert sfm._features_one("a.jpg", False) is normal
    assert ("a.jpg", "b.jpg") not in sfm._pairs
    assert sfm._active_feature_mode["a.jpg"] is False
    assert calls == [("a.jpg", False), ("b.jpg", False), ("a.jpg", True)]



def test_capture_server_rejects_malformed_content_length_without_crashing():
    import socket
    with tempfile.TemporaryDirectory() as td:
        srv = CaptureServer(LiveCapture(td + "/live"), host="127.0.0.1", https=False).start()
        try:
            with socket.create_connection(("127.0.0.1", srv.port), timeout=3) as sock:
                request = (f"POST /upload?t={srv.token} HTTP/1.1\r\n"
                           f"Host: 127.0.0.1\r\nContent-Length: invalid\r\n"
                           "Connection: close\r\n\r\n").encode()
                sock.sendall(request)
                chunks = []
                while True:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    chunks.append(chunk)
                response = b"".join(chunks)
            assert b"400" in response.split(b"\r\n", 1)[0]
            assert b"invalid Content-Length" in response
        finally:
            srv.stop()


def test_phone_app_keeps_rejected_uploads_and_will_not_finish_early(monkeypatch, tmp_path):
    """A rejected HTTP upload remains on-device; Done cannot finalize a partial session."""
    import functools
    import http.server
    import threading
    import pytest
    pw = pytest.importorskip("playwright.sync_api")
    import src.capture_server as cs

    class Q(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass

    root = str(Path(__file__).resolve().parents[1] / "docs" / "capture")
    web = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Q, directory=root))
    threading.Thread(target=web.serve_forever, daemon=True).start()
    origin = f"http://localhost:{web.server_address[1]}"
    old_origin, old_url, old_limit = cs.APP_ORIGIN, cs.APP_URL, cs.MAX_UPLOAD
    cs.APP_ORIGIN, cs.APP_URL, cs.MAX_UPLOAD = origin, origin + "/", 1
    with tempfile.TemporaryDirectory() as td:
        srv = cs.CaptureServer(LiveCapture(td + "/live"), host="127.0.0.1").start()
        try:
            from urllib.parse import quote
            server_scheme = "https" if srv.https else "http"
            link = f"{origin}/#s={quote(f'{server_scheme}://127.0.0.1:{srv.port}', safe='')}&t={srv.token}"
            with pw.sync_playwright() as p:
                try:
                    browser = p.chromium.launch(args=["--use-fake-device-for-media-stream",
                                                      "--use-fake-ui-for-media-stream"])
                except Exception:
                    pytest.skip("no browser installed")
                ctx = browser.new_context(ignore_https_errors=True, permissions=["camera"])
                page = ctx.new_page()
                page.goto(link)
                page.click("#go")

                deadline = time.time() + 25
                while time.time() < deadline and "photo too large" not in page.inner_text("#msg"):
                    time.sleep(0.3)
                assert "photo too large" in page.inner_text("#msg")
                assert len(srv.session.shots) == 0

                page.click("#done")
                deadline = time.time() + 10
                while time.time() < deadline and "could not be uploaded" not in page.inner_text("#finTxt"):
                    time.sleep(0.2)
                assert "could not be uploaded" in page.inner_text("#finTxt")
                assert not srv.session.finished

                cs.MAX_UPLOAD = old_limit
                page.click("#more")
                page.click("#mSession")
                page.click("#sRetry")
                deadline = time.time() + 25
                while time.time() < deadline and len(srv.session.shots) == 0:
                    time.sleep(0.3)
                assert len(srv.session.shots) >= 1
                deadline = time.time() + 10
                while time.time() < deadline and "0 waiting" not in page.inner_text("#count"):
                    time.sleep(0.2)
                assert "0 waiting" in page.inner_text("#count")
                page.click("#done")
                deadline = time.time() + 15
                while time.time() < deadline and not srv.session.finished:
                    time.sleep(0.3)
                assert srv.session.finished
                browser.close()
        finally:
            srv.stop()
            web.shutdown()
            cs.APP_ORIGIN, cs.APP_URL, cs.MAX_UPLOAD = old_origin, old_url, old_limit


def test_capture_server_upload_ids_remain_idempotent_after_restart(tmp_path):
    paths, _, _ = make_scene(str(tmp_path / "img"), n=2)
    folder = tmp_path / "live"
    payload = Path(paths[0]).read_bytes()
    photo_id = "capture-retry-0001"

    first = CaptureServer(LiveCapture(str(folder)), host="127.0.0.1", https=False).start()
    original_token = first.token
    try:
        url = f"http://127.0.0.1:{first.port}/upload?t={first.token}&mode=outside&id={photo_id}"
        request = urllib.request.Request(url, data=payload, method="POST")
        with urllib.request.urlopen(request) as response:
            first_result = json.loads(response.read())
        assert first_result["index"] == 0
        assert (folder / "capture_upload_ids.jsonl").is_file()
    finally:
        first.stop()

    # Simulate a process crash after the photo's atomic rename but before its
    # idempotency receipt reached disk. The upload ID embedded in the photo name
    # must still prevent the phone's retry from adding a second copy.
    (folder / "capture_upload_ids.jsonl").unlink()
    resumed = CaptureServer(LiveCapture(str(folder)), host="127.0.0.1", https=False).start()
    try:
        assert resumed.token == original_token
        url = f"http://127.0.0.1:{resumed.port}/upload?t={resumed.token}&mode=outside&id={photo_id}"
        request = urllib.request.Request(url, data=payload, method="POST")
        with urllib.request.urlopen(request) as response:
            retry_result = json.loads(response.read())
        assert retry_result["duplicate"] is True
        assert retry_result["index"] == 0
        assert len(resumed.session.shots) == 1
    finally:
        resumed.stop()


def test_phone_app_keeps_previous_session_queue_separate_from_new_session():
    """Unsent photos from an older capture stay local and are never uploaded to a new session."""
    import functools
    import http.server
    import threading
    from urllib.parse import quote
    import pytest
    pw = pytest.importorskip("playwright.sync_api")
    import src.capture_server as cs

    class Q(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass

    root = str(Path(__file__).resolve().parents[1] / "docs" / "capture")
    web = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Q, directory=root))
    threading.Thread(target=web.serve_forever, daemon=True).start()
    origin = f"http://localhost:{web.server_address[1]}"
    old = cs.APP_ORIGIN, cs.APP_URL
    cs.APP_ORIGIN, cs.APP_URL = origin, origin + "/"
    with tempfile.TemporaryDirectory() as td:
        srv = cs.CaptureServer(LiveCapture(td + "/live"), host="127.0.0.1").start()
        try:
            link = f"{origin}/#s={quote(f'https://127.0.0.1:{srv.port}', safe='')}&t={srv.token}"
            with pw.sync_playwright() as p:
                try:
                    browser = p.chromium.launch()
                except Exception:
                    pytest.skip("no browser installed")
                context = browser.new_context(ignore_https_errors=True)
                page = context.new_page()
                page.goto(link)
                page.evaluate("""async()=>{const r=indexedDB.open('alignner',1);await new Promise((ok,no)=>{r.onupgradeneeded=()=>r.result.createObjectStore('photos',{keyPath:'id'});r.onsuccess=ok;r.onerror=()=>no(r.error)});
                    const db=r.result;await new Promise((ok,no)=>{const q=db.transaction('photos','readwrite').objectStore('photos').put({id:'old-session-photo',blob:new Blob(['old'],{type:'image/jpeg'}),mode:'outside',ts:1,sent:false,session:'old-session-token'});q.onsuccess=ok;q.onerror=()=>no(q.error)});db.close()}""")
                page.reload()
                assert page.wait_for_function("document.querySelector('#link') && document.querySelector('#link').textContent.includes('connected to the computer')")
                assert page.wait_for_function("document.querySelector('#count').textContent.includes('previous-session photo(s) saved')")
                time.sleep(4)  # allow the background uploader to attempt any eligible records
                assert len(srv.session.shots) == 0
                saved = page.evaluate("""async()=>{const r=indexedDB.open('alignner',1);await new Promise((ok,no)=>{r.onsuccess=ok;r.onerror=()=>no(r.error)});const db=r.result;const a=await new Promise((ok,no)=>{const q=db.transaction('photos','readonly').objectStore('photos').getAll();q.onsuccess=()=>ok(q.result);q.onerror=()=>no(q.error)});db.close();return a.map(p=>({id:p.id,session:p.session,sent:p.sent}))}""")
                assert len(saved) == 1 and saved[0]["id"] == "old-session-photo"
                assert saved[0]["sent"] is False
                browser.close()
        finally:
            srv.stop()
            web.shutdown()
            cs.APP_ORIGIN, cs.APP_URL = old



def test_capture_server_enforces_commercial_license_at_service_boundary(monkeypatch, tmp_path):
    from src.live import LiveCapture
    from src.capture_server import CaptureServer

    monkeypatch.setenv("ALIGNNER_REQUIRE_LICENSE", "1")
    monkeypatch.delenv("ALIGNNER_LICENSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("ALIGNNER_LICENSE_PUBLIC_KEY_FILE", raising=False)
    monkeypatch.setenv("ALIGNNER_LICENSE_FILE", str(tmp_path / "missing-license.json"))

    with pytest.raises(PermissionError, match="not licensed"):
        CaptureServer(LiveCapture(str(tmp_path / "live")), host="127.0.0.1", https=False)



def test_capture_server_accepts_valid_signed_live_capture_license(monkeypatch, tmp_path):
    import base64
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from src.licensing import issue_license
    from src.live import LiveCapture
    from src.capture_server import CaptureServer

    private = Ed25519PrivateKey.generate()
    public = private.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    monkeypatch.setenv("ALIGNNER_REQUIRE_LICENSE", "1")
    monkeypatch.setenv("ALIGNNER_LICENSE_PUBLIC_KEY", base64.urlsafe_b64encode(public).decode().rstrip("="))
    monkeypatch.setenv("ALIGNNER_LICENSE_FILE", str(tmp_path / "license.json"))
    token = issue_license({
        "customer": "Capture Service Test",
        "features": ["live_capture"],
        "issued_at": int(time.time()),
        "expires_at": int(time.time()) + 3600,
    }, private)
    (tmp_path / "license.json").write_text(json.dumps(token), encoding="utf-8")

    server = CaptureServer(LiveCapture(str(tmp_path / "live")), host="127.0.0.1", https=False)
    server.httpd.server_close()



def test_live_session_ignores_malformed_manifest_values(tmp_path):
    folder = tmp_path / "live"
    folder.mkdir()
    (folder / "session.json").write_text(json.dumps({
        "has_inside": "false",
        "has_under": [],
        "span": "not-a-number",
        "finished": "false",
    }), encoding="utf-8")

    session = LiveCapture(str(folder))
    assert session.has_inside is False
    assert session.has_under is False
    assert session.span == 360.0
    assert session.finished is False
    saved = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    assert saved["has_inside"] is False
    assert saved["has_under"] is False
    assert saved["finished"] is False
    assert saved["span"] == 360.0


def test_live_photo_write_is_fsynced_and_failed_write_leaves_no_partial_file(monkeypatch, tmp_path):
    import pytest
    from src import live as live_module

    paths, _, _ = make_scene(str(tmp_path / "source"), n=1)
    session = LiveCapture(str(tmp_path / "live"))

    def fail_fsync(_fd):
        raise OSError("simulated storage failure")

    monkeypatch.setattr(live_module.os, "fsync", fail_fsync)
    with pytest.raises(OSError, match="simulated storage failure"):
        session.add(Path(paths[0]).read_bytes())

    assert session.shots == []
    assert session._next_index == 0
    assert not list(session.folder.glob("live_*"))
