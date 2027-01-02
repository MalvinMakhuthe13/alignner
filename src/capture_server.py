"""
Phone capture page for live capture, served on the local network.

The phone opens http://<laptop-ip>:<port>/?t=<token>, takes photos with its own camera
app (full resolution, lens data kept) and sends them here; the page shows the live
score, coverage dome and the next step.

Security: every request needs the session's random token; only image uploads up to
40 MB are accepted and they are decoded before being stored under generated names;
the server only runs while a capture session is open.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import secrets
import ssl
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional
from urllib.parse import parse_qs, urlparse

from .live import LiveCapture, MODES, _fsync_directory, _upload_id_tag

MAX_UPLOAD = 40 * 1024 * 1024
# the installable phone app (works offline, keeps photos until they're sent)
APP_URL = "https://malvinmakhuthe13.github.io/alignner/docs/capture/"
APP_ORIGIN = "https://malvinmakhuthe13.github.io"


def lan_ip() -> str:
    """The laptop's address on the local network (no traffic is sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def _certificate() -> Optional[tuple]:
    """A self-signed certificate for the capture page, made once and kept in
    ~/.alignner, so the phone only has to accept it the first time. Phones only let a
    web page use the camera over HTTPS. None if the cryptography package is missing."""
    import datetime
    import ipaddress
    from pathlib import Path
    d = Path.home() / ".alignner"
    cert, key = d / "capture_cert.pem", d / "capture_key.pem"
    if cert.exists() and key.exists():
        return str(cert), str(key)
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID
    except ImportError:
        return None
    k = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Alignner capture")])
    now = datetime.datetime.now(datetime.timezone.utc)
    alt = [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
    try:
        alt.append(x509.IPAddress(ipaddress.ip_address(lan_ip())))
    except ValueError:
        pass
    c = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(k.public_key())
         .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1))
         .not_valid_after(now + datetime.timedelta(days=3650))
         .add_extension(x509.SubjectAlternativeName(alt), critical=False).sign(k, hashes.SHA256()))
    d.mkdir(parents=True, exist_ok=True)
    key.write_bytes(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
                                    serialization.NoEncryption()))
    try:
        os.chmod(key, 0o600)
    except OSError:
        pass
    cert.write_bytes(c.public_bytes(serialization.Encoding.PEM))
    return str(cert), str(key)


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        # phones probing the self-signed certificate, dropped Wi-Fi: not worth a traceback
        import sys
        if isinstance(sys.exc_info()[1], (ssl.SSLError, ConnectionError, TimeoutError, OSError)):
            return
        super().handle_error(request, client_address)


class CaptureServer:
    def __init__(self, session: LiveCapture, port: int = 0, host: str = "0.0.0.0", https: bool = True):
        # Enforce the commercial entitlement at the service boundary as well as in
        # the Streamlit UI, so direct Python/API callers cannot bypass the UI toggle.
        from .licensing import require_feature
        require_feature("live_capture")
        self.session = session
        self.token_path = self.session.folder / "capture_token"
        try:
            saved_token = self.token_path.read_text(encoding="utf-8").strip()
            if len(saved_token) < 24:
                raise ValueError("saved capture token is too short")
            self.token = saved_token
        except (OSError, ValueError):
            self.token = secrets.token_urlsafe(24)
            self.token_path.parent.mkdir(parents=True, exist_ok=True)
            temporary_token = self.token_path.with_suffix(".tmp")
            try:
                with temporary_token.open("w", encoding="utf-8") as stream:
                    stream.write(self.token)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary_token, self.token_path)
                _fsync_directory(self.token_path.parent)
            except OSError:
                try:
                    temporary_token.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
        try:
            self.token_path.chmod(0o600)
        except OSError:
            pass
        handler = _make_handler(self)
        self.httpd = _Server((host, port), handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.https = False
        if https:
            pair = _certificate()
            if pair:
                ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                ctx.minimum_version = ssl.TLSVersion.TLSv1_2
                ctx.load_cert_chain(*pair)
                self.httpd.socket = ctx.wrap_socket(self.httpd.socket, server_side=True,
                                                       do_handshake_on_connect=False)
                self.https = True
        self._thread: Optional[threading.Thread] = None
        self.tunnel = None
        self.seen_path = self.session.folder / "capture_upload_ids.jsonl"
        self.seen: dict = {}
        try:
            with self.seen_path.open("r", encoding="utf-8") as journal:
                for line in journal:
                    try:
                        item = json.loads(line)
                        if isinstance(item, dict) and isinstance(item.get("id"), str) and isinstance(item.get("result"), dict):
                            self.seen[item["id"]] = item["result"]
                    except (ValueError, TypeError):
                        continue  # ignore a torn journal line after an interrupted write
        except OSError:
            pass
        self.lock = threading.Lock()

    def _save_seen(self, pid: str, feedback: dict) -> None:
        """Append one durable idempotency receipt; never rewrite an O(n) map per photo."""
        self.seen_path.parent.mkdir(parents=True, exist_ok=True)
        new_file = not self.seen_path.exists()
        with self.seen_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"id": pid, "result": feedback}, separators=(",", ":")) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        if new_file:
            _fsync_directory(self.seen_path.parent)

    def _recover_seen(self, pid: str) -> Optional[dict]:
        """Recover a photo whose durable image rename preceded a crash before receipt append."""
        tag = _upload_id_tag(pid)
        if not tag:
            return None
        with self.session._lock:
            shots = tuple(self.session.shots)
        for shot in shots:
            path = Path(shot.path)
            if not path.stem.endswith("_" + tag):
                continue
            try:
                index = int(path.stem.split("_", 2)[1])
            except (IndexError, ValueError):
                continue
            feedback = {"index": index, **{
                key: value for key, value in shot.check.items() if not key.startswith("_")
            }}
            self.seen[pid] = feedback
            try:
                self._save_seen(pid, feedback)
            except OSError:
                pass
            return feedback
        return None

    @property
    def local_url(self) -> str:
        return f"{'https' if self.https else 'http'}://{lan_ip()}:{self.port}/?t={self.token}"

    @property
    def url(self) -> str:
        if self.tunnel is not None and self.tunnel.public_url:
            return f"{self.tunnel.public_url}/?t={self.token}"
        return self.local_url

    @property
    def app_url(self) -> str:
        """Opens the installable phone app already paired with this session. The
        computer's address and token ride after '#', which browsers never send to the
        app's host."""
        from urllib.parse import quote
        base = self.url.split("/?", 1)[0]
        return f"{APP_URL}#s={quote(base, safe='')}&t={self.token}"

    def open_to_internet(self, progress=None) -> str:
        """Make the page reachable from anywhere (mobile data) through a Cloudflare
        quick tunnel; installs cloudflared the first time."""
        from .tunnel import Tunnel, find_cloudflared, install_cloudflared
        exe = find_cloudflared() or install_cloudflared(progress)
        scheme = "https" if self.https else "http"
        self.tunnel = Tunnel(f"{scheme}://127.0.0.1:{self.port}", exe)
        self.tunnel.start()
        return self.url

    def start(self):
        self.session.start()
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        if self.tunnel is not None:
            self.tunnel.stop()
        self.session.stop()
        self.httpd.shutdown()
        self.httpd.server_close()


def _make_handler(server: CaptureServer):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):          # keep the console quiet
            pass

        def _ok_token(self) -> bool:
            q = parse_qs(urlparse(self.path).query)
            t = (q.get("t") or [""])[0]
            return secrets.compare_digest(t, server.token)

        def _cors(self):
            # the installed phone app lives on GitHub Pages and talks to this computer
            if self.headers.get("Origin") == APP_ORIGIN:
                self.send_header("Access-Control-Allow-Origin", APP_ORIGIN)
                self.send_header("Vary", "Origin")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                self.send_header("Access-Control-Max-Age", "600")
                # Chrome: a public web page may reach a computer on the home network
                self.send_header("Access-Control-Allow-Private-Network", "true")

        def do_OPTIONS(self):
            self.send_response(204 if self.headers.get("Origin") == APP_ORIGIN else 403)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self._cors()
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            if not self._ok_token():
                return self._send(403, b"Not allowed", "text/plain")
            path = urlparse(self.path).path
            if path == "/":
                return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            if path == "/status":
                return self._json(200, server.session.status())
            if path == "/preview/status":
                return self._json(200, server.session.preview_status())
            if path.startswith("/preview/f/"):
                fr = server.session.preview.get("frames") or []
                try:
                    k = int(path.rsplit("/", 1)[1])
                    return self._send(200, fr[k], "image/jpeg")
                except (ValueError, IndexError):
                    return self._send(404, b"Not found", "text/plain")
            if path == "/preview":
                n = len(server.session.preview.get("frames") or [])
                from .quick_preview import viewer_html
                html = viewer_html([f"/preview/f/{k}?t={server.token}" for k in range(n)])
                return self._send(200, html.encode(), "text/html; charset=utf-8")
            if path == "/ping":
                return self._json(200, {"ok": True, "photos": len(server.session.shots)})
            self._send(404, b"Not found", "text/plain")

        def do_POST(self):
            if not self._ok_token():
                return self._send(403, b"Not allowed", "text/plain")
            if urlparse(self.path).path == "/finish":
                server.session.finished = True
                server.session._finalized = False
                server.session._final_tries = 0
                server.session._save_manifest()
                server.session._wake.set()
                return self._json(200, {"finished": True, "photos": len(server.session.shots)})
            if urlparse(self.path).path == "/settings":
                q = parse_qs(urlparse(self.path).query)
                try:
                    span = float((q.get("span") or ["360"])[0])
                except ValueError:
                    span = 360.0
                server.session.span = span if span in (90.0, 180.0, 360.0) else 360.0
                server.session._save_manifest()
                return self._json(200, {"span": server.session.span})
            if urlparse(self.path).path == "/preview/start":
                ok = server.session.start_preview()
                return self._json(200 if ok else 409, {"started": ok, **server.session.preview_status(),
                                                        **({} if ok or server.session.rec is not None
                                                           else {"msg": "Take more photos first"})})
            if urlparse(self.path).path != "/upload":
                return self._send(404, b"Not found", "text/plain")
            raw_length = self.headers.get("Content-Length")
            try:
                n = int(raw_length or 0)
            except (TypeError, ValueError):
                return self._json(400, {"error": "invalid Content-Length"})
            if n <= 0:
                return self._json(400, {"error": "empty photo upload"})
            if n > MAX_UPLOAD:
                return self._json(413, {"error": "photo too large (40 MB max)"})
            data = self.rfile.read(n)
            if len(data) != n:
                return self._json(400, {"error": "incomplete photo upload"})
            q = parse_qs(urlparse(self.path).query)
            mode = (q.get("mode") or ["outside"])[0]
            if mode not in MODES:
                mode = "outside"
            # the phone app retries after a dropped connection: the same photo id is stored once
            pid = (q.get("id") or [""])[0][:64]
            with server.lock:
                if pid:
                    prior = server.seen.get(pid)
                    if prior is None:
                        prior = server._recover_seen(pid)
                    if prior is not None:
                        return self._json(200, {**prior, "duplicate": True})
                try:
                    fb = server.session.add(data, mode, name=pid or None)
                except ValueError:
                    return self._json(400, {"error": "that file is not a photo"})
                if pid:
                    server.seen[pid] = fb
                    try:
                        server._save_seen(pid, fb)
                    except OSError:
                        # The photo itself is already durable; keep this process idempotent
                        # even if the receipt file cannot be updated on this disk.
                        pass
            self._json(200, fb)

    return H


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>Alignner capture</title>
<style>
:root{--a:#c8ff00;--bg:#0d0f12;--card:#161a20;--mut:#8a919b}
*{box-sizing:border-box}html,body{margin:0;height:100%;background:#000;color:#e8eaed;font:15px/1.35 system-ui,-apple-system,sans-serif;overflow:hidden}
#wrap{position:fixed;inset:0}
video{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;background:#000}
#flash{position:absolute;inset:0;background:#fff;opacity:0;pointer-events:none;transition:opacity .25s}
.top{position:absolute;left:10px;right:10px;top:calc(10px + env(safe-area-inset-top));display:flex;gap:8px;align-items:stretch}
.pill{background:#0d0f12cc;border:1px solid #2b313a;border-radius:14px;padding:8px 10px;backdrop-filter:blur(6px)}
#score{font:800 30px/1 system-ui;color:var(--a);text-align:center;min-width:58px}
#grade{font-size:12px;color:var(--mut)}#next{font-weight:600;font-size:14px}
#dome{width:76px;height:76px;flex:none}
.bottom{position:absolute;left:0;right:0;bottom:0;padding:10px 12px calc(14px + env(safe-area-inset-bottom));background:linear-gradient(transparent,#000c 30%)}
.modes{display:flex;gap:6px;margin-bottom:10px}.modes button{flex:1;padding:9px 4px;border-radius:10px;border:1px solid #2b313a;background:#1b2027cc;color:#cfd3d8;font-weight:600}
.modes button.on{background:var(--a);color:#111;border-color:var(--a)}
.ctl{display:flex;align-items:center;justify-content:space-between;gap:10px}
#shutter{width:78px;height:78px;border-radius:50%;border:5px solid #fff;background:var(--a);flex:none}
#shutter:active{transform:scale(.94)}
.tog{display:flex;flex-direction:column;align-items:center;gap:4px;font-size:12px;color:var(--mut);min-width:84px}
.sw{width:58px;height:32px;border-radius:16px;background:#2b313a;position:relative;border:0}
.sw::after{content:"";position:absolute;top:3px;left:3px;width:26px;height:26px;border-radius:50%;background:#fff;transition:left .15s}
.sw.on{background:var(--a)}.sw.on::after{left:29px}
#count{font:700 18px/1 system-ui;text-align:center}#count small{display:block;font:500 11px/1.2 system-ui;color:var(--mut)}
#msg{font-size:13px;min-height:18px;margin-bottom:6px;text-shadow:0 1px 2px #000}
.bad{color:#ff8a8a}.good{color:var(--a)}
#done{position:absolute;z-index:4;right:12px;top:calc(96px + env(safe-area-inset-top));box-shadow:0 2px 10px #0008;background:#fff;color:#111;border:0;border-radius:22px;padding:11px 18px;font-weight:800;font-size:15px}
#fin{display:none;position:absolute;z-index:6;inset:0;background:#0d0f12;padding:calc(40px + env(safe-area-inset-top)) 22px;text-align:center}
#fin h2{color:#c8ff00;margin:.2em 0}#fin p{color:#cfd3d8}#fin button{margin-top:18px;padding:14px 20px;border-radius:12px;border:1px solid #2b313a;background:#1b2027;color:#e8eaed;font-weight:600}
#steady{position:absolute;left:50%;top:50%;width:64px;height:64px;margin:-32px 0 0 -32px;border-radius:50%;border:3px solid #fff8;pointer-events:none;transition:border-color .15s}
#fallback{display:none;position:absolute;inset:0;padding:24px;background:var(--bg)}
#fallback label{display:block;margin-top:16px;padding:16px;border-radius:14px;background:var(--a);color:#111;font-weight:700;text-align:center}
</style></head><body>
<div id="wrap">
 <video id="v" playsinline muted autoplay></video><div id="flash"></div><div id="steady"></div>
 <div class="top">
  <div class="pill"><div id="score">–</div><div id="grade">start</div></div>
  <div class="pill" style="flex:1"><div id="next">Point at the object, then move slowly around it.</div></div>
  <div class="pill" style="padding:4px"><svg id="dome" viewBox="-124 -124 248 248"></svg></div>
 </div>
 <button id="done">✓ Done</button>
 <div id="fin"><h2>✓ Capture done</h2><p id="finTxt">Sending the last photos…</p>
  <p style="color:#8a919b;font-size:13px">The computer takes it from here: it aligns the photos and builds the model.</p>
  <button id="more">Keep shooting</button></div>
 <div class="bottom">
  <div id="msg"></div><div id="autoTxt" style="font-size:12px;color:#aab;min-height:16px;margin-bottom:6px"></div>
  <div class="modes" id="goal"><button data-s="360" class="on">All round</button><button data-s="180">Half</button><button data-s="90">Front only</button></div>
  <div class="modes"><button data-m="outside" class="on">Outside</button><button data-m="detail">Close-up</button><button data-m="inside">Inside</button><button data-m="under">Underneath</button></div>
  <div class="ctl">
   <div class="tog"><button id="auto" class="sw on" aria-label="Auto shoot"></button>Auto shoot</div>
   <button id="shutter" aria-label="Take photo"></button>
   <div id="count">0<small>photos · 0 sending</small></div>
  </div>
 </div>
 <div id="fallback"><h2>Camera not available here</h2>
  <p>This browser didn't allow the live camera. You can still shoot with the camera app (one photo at a time):</p>
  <label for="cam">📷 Take photo</label><label for="gal" style="background:#1b2027;color:#e8eaed">Add from gallery</label>
  <input id="cam" type="file" accept="image/*" capture="environment" hidden><input id="gal" type="file" accept="image/*" multiple hidden></div>
</div>
<script>
const T=new URLSearchParams(location.search).get('t');let mode='outside',auto=true,shots=0,queue=[],sending=false;
const $=id=>document.getElementById(id);
document.querySelectorAll('.modes button[data-m]').forEach(b=>b.onclick=()=>{mode=b.dataset.m;
 document.querySelectorAll('.modes button[data-m]').forEach(x=>x.classList.toggle('on',x===b))});
document.querySelectorAll('#goal button').forEach(b=>b.onclick=async()=>{
 document.querySelectorAll('#goal button').forEach(x=>x.classList.toggle('on',x===b));
 try{await fetch('/settings?t='+T+'&span='+b.dataset.s,{method:'POST'})}catch(e){}});
$('auto').onclick=()=>{auto=!auto;$('auto').classList.toggle('on',auto)};
const autoTxt=t=>{const e=document.getElementById('autoTxt');if(e&&e.textContent!==t)e.textContent=t};
const msg=(t,c)=>{$('msg').textContent=t;$('msg').className=c||''};
function counts(){$('count').innerHTML=`${shots}<small>photos · ${queue.length+(sending?1:0)} sending</small>`}
async function pump(){if(sending||!queue.length)return;sending=true;const it=queue.shift();counts();let blocked=false;
 try{const r=await fetch('/upload?t='+T+'&mode='+it.mode+'&id='+it.id,{method:'POST',body:it.blob});const j=await r.json();
  if(r.status===400||r.status===413){msg((j.error||'Photo rejected')+' — skipped, please retake it','bad')}
  else if(!r.ok){queue.unshift(it);blocked=true;msg(j.error||'Upload failed — photo kept in the queue','bad')}
  else msg(j.issues.length?('Photo '+(j.index+1)+': '+j.issues[0]):('Photo '+(j.index+1)+' ✓'),j.issues.length?'bad':'good');
 }catch(e){queue.unshift(it);msg('Laptop not reachable — retrying…','bad');await new Promise(r=>setTimeout(r,1500))}
 sending=false;counts();if(!blocked)pump()}
function enqueue(blob,m){const id=(crypto.randomUUID?crypto.randomUUID():Date.now()+'-'+Math.random()).replace(/[^a-z0-9-]/gi,'');
 queue.push({id,blob,mode:m||mode});shots++;counts();pump()}
// ---------- camera
const v=$('v');let full=document.createElement('canvas'),small=document.createElement('canvas');
small.width=160;small.height=120;const sx=small.getContext('2d',{willReadFrequently:true});
let prev=null,lastShot=null,lastT=0,steadyN=0;
async function start(){
 if(!navigator.mediaDevices||!navigator.mediaDevices.getUserMedia){$('fallback').style.display='block';return}
 try{const st=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:'environment'},
   width:{ideal:3840},height:{ideal:2160}}});v.srcObject=st;await v.play();loop()}
 catch(e){$('fallback').style.display='block'}}
function gray(){sx.drawImage(v,0,0,160,120);const d=sx.getImageData(0,0,160,120).data;const g=new Uint8Array(160*120);
 for(let i=0,j=0;i<d.length;i+=4,j++)g[j]=(d[i]*77+d[i+1]*150+d[i+2]*29)>>8;return g}
function diff(a,b){let n=0;for(let i=0;i<a.length;i+=2){if(Math.abs(a[i]-b[i])>22)n++}return n/(a.length/2)}
function sharp(g){let s=0,s2=0,n=0;for(let y=1;y<119;y+=2)for(let x=1;x<159;x+=2){const i=y*160+x;
 const l=4*g[i]-g[i-1]-g[i+1]-g[i-160]-g[i+160];s+=l;s2+=l*l;n++}const m=s/n;return s2/n-m*m}
function snap(m){if(!v.videoWidth)return;full.width=v.videoWidth;full.height=v.videoHeight;
 full.getContext('2d').drawImage(v,0,0);full.toBlob(b=>b&&enqueue(b,m),'image/jpeg',0.93);
 $('flash').style.opacity=.55;setTimeout(()=>$('flash').style.opacity=0,90);if(navigator.vibrate)navigator.vibrate(25)}
$('shutter').onclick=()=>{snap();lastShot=gray();lastT=performance.now()};
// auto shoot: no need to hold still. A photo is taken when the view has changed enough
// since the last one, at a moment that is sharp for this scene (among the sharpest of the
// last half second); if you keep moving and nothing fired for 1.5 s, the best recent one.
let sharpHist=[],recent=[];
function median(a){const b=[...a].sort((x,y)=>x-y);return b.length?b[b.length>>1]:0}
function loop(){const now=performance.now();
 if(v.videoWidth){const g=gray();
  const moving=prev?diff(g,prev):1;prev=g;
  const sh=sharp(g);sharpHist.push(sh);if(sharpHist.length>40)sharpHist.shift();
  recent.push({t:now,sh});recent=recent.filter(r=>now-r.t<600);
  const typical=median(sharpHist);const peak=Math.max(...recent.map(r=>r.sh));
  const sharpEnough=sh>=0.85*peak&&sh>=0.55*typical;
  $('steady').style.borderColor=sharpEnough?'#c8ff00':'#fff8';
  const novel=lastShot?diff(g,lastShot):1;
  if(auto&&queue.length<6&&now-lastT>350){
   if(novel>0.16&&sharpEnough){snap();lastShot=g;lastT=now}
   else if(novel>0.12&&now-lastT>1500&&sh>=0.4*typical){snap();lastShot=g;lastT=now};
  }
  autoTxt(!auto?'Auto off: tap the shutter':novel<=0.12?'Auto: move to a new angle':!sharpEnough?'Auto: waiting for a sharp moment':'');
  if(auto&&novel>0.7&&now-lastT>1200)msg('Slow down a little so photos overlap','bad');
 }
 setTimeout(loop,100)}
// ---------- fallback inputs
async function sendFiles(fs){for(const f of fs)enqueue(f)}
$('cam').onchange=e=>{sendFiles(e.target.files);e.target.value=''};$('gal').onchange=e=>{sendFiles(e.target.files);e.target.value=''};
// ---------- status
function arc(r0,r1,a0,a1){const p=(r,a)=>[r*Math.sin(a*Math.PI/180),-r*Math.cos(a*Math.PI/180)];
 const [x0,y0]=p(r1,a0),[x1,y1]=p(r1,a1),[x2,y2]=p(r0,a1),[x3,y3]=p(r0,a0);const l=(a1-a0)>180?1:0;
 return `M${x0},${y0}A${r1},${r1} 0 ${l} 1 ${x1},${y1}L${x2},${y2}A${r0},${r0} 0 ${l} 0 ${x3},${y3}Z`}
function drawDome(s){const g=[];const radii=[[70,100],[38,68],[0,36],[105,122]];
 // outer blue ring (only when the object has an underside to capture): looking up at the base
 s.dome.forEach((b,i)=>{const n=b.sectors.length;b.sectors.forEach((c,k)=>{
  const on=!b.active||b.active[k];const col=!on?'#121418':b.under?(c>=2?'#4fb3ff':c==1?'#2f6fa8':'#1d2a3a'):c>=2?'#c8ff00':c==1?'#7a9a00':'#2a2f37';g.push(`<path d="${arc(radii[i][0],radii[i][1],k*360/n+1,(k+1)*360/n-1)}" fill="${col}"/>`)})});
 if(s.last){const el=Math.min(90,s.last.el);const r=el<-10&&s.dome.length>3?113:el<25?85:el<55?53:18;const a=s.last.az*Math.PI/180;
  g.push(`<circle cx="${r*Math.sin(a)}" cy="${-r*Math.cos(a)}" r="10" fill="#fff" stroke="#111" stroke-width="3"/>`)}
 $('dome').innerHTML=g.join('')}
async function poll(){try{const r=await fetch('/status?t='+T);const s=await r.json();
 $('score').textContent=s.score;$('grade').textContent=s.solving?'updating…':`${s.placed}/${s.photos} placed`;
 $('next').textContent=s.next;drawDome(s);maybePause(s)}catch(e){}}

// ───────────── finish: stop shooting, send what's left, hand over to the computer
let finishing=false,autoPaused=false;
async function finish(){if(finishing)return;finishing=true;auto=false;
 const tog=document.getElementById('auto');if(tog)tog.classList.remove('on');
 try{(v.srcObject&&v.srcObject.getTracks()||[]).forEach(t=>t.stop())}catch(e){}
 document.getElementById('fin').style.display='block';
 const deadline=Date.now()+60000;
 while(Date.now()<deadline){const w=queue.length+(sending?1:0);
  document.getElementById('finTxt').textContent=w?`Sending the last ${w} photo(s)…`:'All photos are on the computer.';
  if(!w&&!sending)break;if(!sending)pump();await new Promise(r=>setTimeout(r,500))}
 try{if(queue.length||sending){document.getElementById('finTxt').textContent=`${queue.length+(sending?1:0)} photo(s) remain in the upload queue. Keep this page open, reconnect, then try Done again.`;finishing=false;return}
  const response=await fetch('/finish?t='+T,{method:'POST'});
  if(!response.ok)throw new Error('computer did not accept the finish request');
  document.getElementById('finTxt').textContent='All photos are on the computer. It is aligning them now.'}
 catch(e){document.getElementById('finTxt').textContent='Could not finish: the photos remain in the upload queue. Check the connection and try Done again.';finishing=false}}
document.getElementById('done').onclick=finish;
document.getElementById('more').onclick=()=>{document.getElementById('fin').style.display='none';finishing=false;start()};
// coverage complete (or plenty of photos): stop auto shoot and say so
function maybePause(s){if(autoPaused||!auto||!s)return;
 if(s.score>=85||s.photos>=150){autoPaused=true;auto=false;const tog=document.getElementById('auto');if(tog)tog.classList.remove('on');
  msg(s.score>=85?'Coverage complete ✓ Tap Done to finish (or turn Auto shoot back on).':'That is plenty of photos. Tap Done to finish.','good')}}
start();poll();setInterval(poll,2000);counts();
</script></body></html>"""
