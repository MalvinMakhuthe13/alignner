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
import secrets
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional
from urllib.parse import parse_qs, urlparse

from .live import LiveCapture, MODES

MAX_UPLOAD = 40 * 1024 * 1024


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


class CaptureServer:
    def __init__(self, session: LiveCapture, port: int = 0, host: str = "0.0.0.0"):
        self.session = session
        self.token = secrets.token_urlsafe(12)
        handler = _make_handler(self)
        self.httpd = ThreadingHTTPServer((host, port), handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self._thread: Optional[threading.Thread] = None

    @property
    def url(self) -> str:
        return f"http://{lan_ip()}:{self.port}/?t={self.token}"

    def start(self):
        self.session.start()
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self):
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

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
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
            self._send(404, b"Not found", "text/plain")

        def do_POST(self):
            if not self._ok_token():
                return self._send(403, b"Not allowed", "text/plain")
            if urlparse(self.path).path != "/upload":
                return self._send(404, b"Not found", "text/plain")
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_UPLOAD:
                return self._json(413, {"error": "photo too large (40 MB max)"})
            data = self.rfile.read(n)
            q = parse_qs(urlparse(self.path).query)
            mode = (q.get("mode") or ["outside"])[0]
            if mode not in MODES:
                mode = "outside"
            try:
                fb = server.session.add(data, mode)
            except ValueError:
                return self._json(400, {"error": "that file is not a photo"})
            self._json(200, fb)

    return H


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>Alignner capture</title>
<style>
:root{--a:#c8ff00;--bg:#0d0f12;--card:#161a20;--mut:#8a919b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:#e8eaed;font:15px/1.4 system-ui,-apple-system,sans-serif;padding:14px 14px 120px}
h1{font-size:18px;margin:0 0 10px}h1 b{color:var(--a)}
.card{background:var(--card);border:1px solid #232830;border-radius:14px;padding:12px;margin-bottom:12px}
.row{display:flex;gap:12px;align-items:center}
#score{font:700 44px/1 system-ui;color:var(--a);min-width:84px;text-align:center}
#grade{font-weight:600}#meta{color:var(--mut);font-size:13px}
#next{font-size:17px;font-weight:600}
.modes{display:flex;gap:6px}.modes button{flex:1;padding:10px 4px;border-radius:10px;border:1px solid #2b313a;background:#1b2027;color:#cfd3d8;font-weight:600}
.modes button.on{background:var(--a);color:#111;border-color:var(--a)}
.bar{position:fixed;left:0;right:0;bottom:0;padding:12px 14px calc(12px + env(safe-area-inset-bottom));background:#0d0f12ee;border-top:1px solid #232830;display:flex;gap:10px}
.bar label{flex:1;text-align:center;padding:16px;border-radius:14px;font-weight:700;font-size:17px}
#shoot{background:var(--a);color:#111}#pick{background:#1b2027;color:#e8eaed;border:1px solid #2b313a;flex:.5!important}
input[type=file]{display:none}
#toast{margin-top:8px;font-size:14px;min-height:20px}
.bad{color:#ff8a8a}.good{color:var(--a)}
.parts{display:grid;grid-template-columns:1fr 1fr;gap:4px 12px;font-size:13px;color:var(--mut)}
.parts b{color:#e8eaed;font-weight:600}
svg{width:100%;max-width:340px;display:block;margin:auto}
</style></head><body>
<h1><b>Alignner</b> live capture</h1>
<div class="card row"><div id="score">–</div><div><div id="grade">Take the first photo</div><div id="meta"></div></div></div>
<div class="card"><div id="next">Put the object in the middle and take the first photo.</div><div id="toast"></div></div>
<div class="card"><div class="modes">
<button data-m="outside" class="on">Outside</button><button data-m="detail">Close-up</button><button data-m="inside">Inside</button></div></div>
<div class="card"><svg id="dome" viewBox="-110 -110 220 220"></svg>
<div style="text-align:center;color:var(--mut);font-size:12px;margin-top:4px">Seen from above · outer ring = low · centre = top · white dot = you</div></div>
<div class="card"><div class="parts" id="parts"></div></div>
<div class="bar"><label id="shoot" for="cam">📷 Take photo</label><label id="pick" for="gal">Add</label></div>
<input id="cam" type="file" accept="image/*" capture="environment">
<input id="gal" type="file" accept="image/*" multiple>
<script>
const T=new URLSearchParams(location.search).get('t');let mode='outside';
document.querySelectorAll('.modes button').forEach(b=>b.onclick=()=>{mode=b.dataset.m;
 document.querySelectorAll('.modes button').forEach(x=>x.classList.toggle('on',x===b))});
const toast=(t,cls)=>{const e=document.getElementById('toast');e.textContent=t;e.className=cls||''};
async function send(files){for(const f of files){toast('Sending '+f.name+'…');
 try{const r=await fetch('/upload?t='+T+'&mode='+mode,{method:'POST',body:f});const j=await r.json();
  if(!r.ok){toast(j.error||'Upload failed','bad');continue}
  toast(j.issues.length?('Photo '+(j.index+1)+': '+j.issues.join(', ')):('Photo '+(j.index+1)+' ✓ sharp, overlaps'),j.issues.length?'bad':'good');
 }catch(e){toast('Lost connection to the laptop','bad')}}poll()}
document.getElementById('cam').onchange=e=>{send(e.target.files);e.target.value=''};
document.getElementById('gal').onchange=e=>{send(e.target.files);e.target.value=''};
function arc(r0,r1,a0,a1){const p=(r,a)=>[r*Math.sin(a*Math.PI/180),-r*Math.cos(a*Math.PI/180)];
 const [x0,y0]=p(r1,a0),[x1,y1]=p(r1,a1),[x2,y2]=p(r0,a1),[x3,y3]=p(r0,a0);const l=(a1-a0)>180?1:0;
 return `M${x0},${y0}A${r1},${r1} 0 ${l} 1 ${x1},${y1}L${x2},${y2}A${r0},${r0} 0 ${l} 0 ${x3},${y3}Z`}
function drawDome(s){const g=[];const radii=[[70,100],[38,68],[0,36]];
 s.dome.forEach((b,i)=>{const n=b.sectors.length;b.sectors.forEach((c,k)=>{
  const col=c>=2?'#c8ff00':c==1?'#7a9a00':'#2a2f37';g.push(`<path d="${arc(radii[i][0],radii[i][1],k*360/n+1,(k+1)*360/n-1)}" fill="${col}"/>`)})});
 if(s.last){const el=Math.max(-10,Math.min(90,s.last.el));const r=el<25?85:el<55?53:18;
  const a=s.last.az*Math.PI/180;g.push(`<circle cx="${r*Math.sin(a)}" cy="${-r*Math.cos(a)}" r="6" fill="#fff" stroke="#111" stroke-width="2"/>`)}
 document.getElementById('dome').innerHTML=g.join('')}
const NAMES={coverage:'Angles covered',placed:'Photos placed',sharp:'Sharp photos',overlap:'Overlap depth',detail:'Close-ups',inside:'Inside'};
async function poll(){try{const r=await fetch('/status?t='+T);const s=await r.json();
 document.getElementById('score').textContent=s.score;document.getElementById('grade').textContent=s.grade;
 document.getElementById('meta').textContent=`${s.photos} photos · ${s.placed} placed`+(s.solving?' · updating…':'');
 document.getElementById('next').textContent=s.next;drawDome(s);
 document.getElementById('parts').innerHTML=Object.entries(s.parts).map(([k,v])=>`<div>${NAMES[k]||k}</div><b>${Math.round(v.value*100)}%</b>`).join('');
}catch(e){}}
poll();setInterval(poll,2000);
</script></body></html>"""
