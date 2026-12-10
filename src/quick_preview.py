"""
Quick client preview: from an aligned capture to a spin-around turntable in a few minutes,
for showing a client on the spot. The full-quality pipeline (Normal/High alignment, full
dense, Brush or Photo-finish splats) still runs later in the office.

Steps: fast dense cloud → quick splats (no polishing) → keep the object → render a
48-frame turntable on the CPU → a viewer you spin with a finger (no 3D support needed on
the phone) and a single HTML file to send.
"""
from __future__ import annotations

import base64
import math
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np

from .sfm import Reconstruction, camera_center, export_colmap
from .dense import densify, write_ply
from .splat_make import splats_from_export, write_splat_ply
from .splat_eval import load_splats, render


def _orbit_frame(rec: Reconstruction):
    """Object centre (closest point to all lines of sight), up direction, orbit radius
    and typical height angle, from the placed photos."""
    views = rec.registered_views
    A = np.zeros((3, 3)); b = np.zeros(3); ups, dirs = [], []
    for v in views:
        R = cv2.Rodrigues(v.rvec)[0]; c = camera_center(v); d = R[2]
        M = np.eye(3) - np.outer(d, d); A += M; b += M @ c
        ups.append(-R[1]); dirs.append(c)
    centre = np.linalg.solve(A + 1e-9 * np.eye(3), b)
    cams = np.array(dirs)
    spread = float(np.median(np.linalg.norm(cams - np.median(cams, axis=0), axis=1))) + 1e-9
    if not np.isfinite(centre).all() or np.linalg.norm(centre - np.median(cams, axis=0)) > 3 * spread:
        # lines of sight nearly parallel (tracking shots): the subject is what most photos
        # see, so use the middle of the points with the most sightings
        pts = [t for t in rec.points]
        if pts:
            n = np.array([len(t.obs) for t in pts]); P = np.array([t.xyz for t in pts])
            top = P[n >= np.percentile(n, 80)]
            centre = np.median(top, axis=0)
    up = np.mean(ups, axis=0); up /= np.linalg.norm(up)
    rel = np.array(dirs) - centre
    dist = np.linalg.norm(rel, axis=1)
    elev = np.degrees(np.arcsin(np.clip(rel @ up / dist, -1, 1)))
    first = rel[0] - up * (rel[0] @ up); first /= np.linalg.norm(first)
    return centre, up, first, float(np.median(dist)), float(np.median(elev))


def _look_at(pos, target, up):
    z = target - pos; z /= np.linalg.norm(z)
    y = -(up - z * (up @ z)); y /= np.linalg.norm(y)        # image y points down
    x = np.cross(y, z)
    R = np.stack([x, y, z])
    return R, -R @ pos


def turntable(sp: Dict[str, np.ndarray], rec: Reconstruction, *, frames: int = 48, width: int = 560,
              bg: float = 0.06, zoom: float = 0.9, progress: Optional[Callable[[float, str], None]] = None) -> List[bytes]:
    centre, up, ref, radius, elev = _orbit_frame(rec)
    side = np.cross(up, ref)
    cam = next(iter(rec.cameras.values()))
    aspect = cam.height / cam.width
    h = int(round(width * aspect / 2) * 2)
    f = cam.f * width / cam.width
    K = np.array([[f, 0, width / 2], [0, f, h / 2], [0, 0, 1.0]])
    el = math.radians(np.clip(elev, 10, 60))
    out = []
    for k in range(frames):
        a = 2 * math.pi * k / frames
        horiz = math.cos(a) * ref + math.sin(a) * side
        pos = centre + zoom * radius * (math.cos(el) * horiz + math.sin(el) * up)
        R, t = _look_at(pos, centre, up)
        img = render(sp, K, R, t, width, h, bg=bg)
        ok, jpg = cv2.imencode(".jpg", (np.clip(img, 0, 1) * 255).astype(np.uint8)[:, :, ::-1],
                               [cv2.IMWRITE_JPEG_QUALITY, 85])
        out.append(jpg.tobytes())
        if progress:
            progress(0.7 + 0.3 * (k + 1) / frames, f"Turntable frame {k + 1}/{frames}")
    return out


def object_splats(sp: Dict[str, np.ndarray], rec: Reconstruction, keep: float = 0.55,
                  max_splats: int = 350_000) -> Dict[str, np.ndarray]:
    """Keep what's around the object (drops far background), and thin for speed."""
    centre, _, _, radius, _ = _orbit_frame(rec)
    d = np.linalg.norm(sp["xyz"] - centre, axis=1)
    sel = np.nonzero(d < keep * radius)[0]
    if len(sel) > max_splats:
        sel = np.random.default_rng(0).choice(sel, max_splats, replace=False)
    return {k: v[sel] for k, v in sp.items()}


def make_quick_preview(rec: Reconstruction, out_dir: str, *, frames: int = 48, width: int = 560,
                       dense=None, progress: Optional[Callable[[float, str], None]] = None) -> dict:
    """Aligned capture → turntable frames + quick splat file + standalone viewer."""
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    p = progress or (lambda f, m: None)
    p(0.02, "Quick dense cloud…")
    if dense is None:
        # point spacing from the subject's size, not the whole scene (footage from several
        # places spans far more than the subject)
        _, _, _, radius, _ = _orbit_frame(rec)
        dense = densify(rec, max_side=800, per_image=2, step=1, voxel=0.55 * radius * 2 / 350, refine=False,
                        progress=lambda f, m: p(0.02 + 0.38 * f, m))
    with tempfile.TemporaryDirectory() as td:
        export_colmap(rec, td)
        write_ply(str(Path(td) / "dense_points.ply"), dense)
        p(0.42, "Quick splats…")
        sp_raw, info = splats_from_export(td, polish_steps=0, hold_out=False, clean=True, surroundings=False,
                                          progress=lambda f, m: p(0.42 + 0.26 * f, m))
        tmp_ply = Path(td) / "quick.ply"
        write_splat_ply(str(tmp_ply), sp_raw)
        sp = load_splats(str(tmp_ply))
    sp = object_splats(sp, rec)
    ply = out / "quick_preview_splats.ply"
    write_splat_ply(str(ply), _subset(sp_raw, rec))
    p(0.7, "Turntable…")
    jpgs = turntable(sp, rec, frames=frames, width=width, progress=p)
    for k, j in enumerate(jpgs):
        (out / f"frame_{k:02d}.jpg").write_bytes(j)
    html = out / "quick_preview.html"
    html.write_text(viewer_html([base64.b64encode(j).decode() for j in jpgs], embedded=True), encoding="utf-8")
    p(1.0, "Preview ready")
    return {"frames": len(jpgs), "dense_points": len(dense), "splats": len(sp["xyz"]),
            "html": str(html), "ply": str(ply), "dir": str(out)}


def _subset(sp_raw: Dict[str, np.ndarray], rec: Reconstruction) -> Dict[str, np.ndarray]:
    centre, _, _, radius, _ = _orbit_frame(rec)
    sel = np.linalg.norm(sp_raw["xyz"] - centre, axis=1) < 0.55 * radius
    return {k: v[sel] for k, v in sp_raw.items()}


VIEWER = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>3D preview</title><style>
html,body{margin:0;height:100%;background:#0f0f10;color:#ddd;font:14px system-ui,sans-serif;overflow:hidden}
#s{position:fixed;inset:0;display:flex;align-items:center;justify-content:center;touch-action:none;cursor:grab}
#s img{max-width:100%;max-height:100%;user-select:none;-webkit-user-drag:none}
#h{position:fixed;left:0;right:0;bottom:calc(16px + env(safe-area-inset-bottom));text-align:center;color:#999;pointer-events:none}
#tag{position:fixed;left:14px;top:calc(12px + env(safe-area-inset-top));font-weight:700;color:#c8ff00}
</style></head><body><div id="tag">Quick 3D preview</div><div id="s"><img id="i" alt="3D preview"></div>
<div id="h">Drag to spin · final quality is made in the studio</div>
<script>
const F=__FRAMES__;const img=document.getElementById('i');const imgs=F.map(s=>{const m=new Image();m.src=s;return m});
let k=0,drag=false,x0=0,k0=0,spin=true;const show=()=>{img.src=imgs[((k%F.length)+F.length)%F.length].src};
const s=document.getElementById('s');
s.onpointerdown=e=>{drag=true;spin=false;x0=e.clientX;k0=k;s.setPointerCapture(e.pointerId)};
s.onpointermove=e=>{if(!drag)return;k=k0+Math.round((x0-e.clientX)/(s.clientWidth/F.length/1.5));show()};
s.onpointerup=()=>{drag=false};
setInterval(()=>{if(spin){k++;show()}},90);show();
</script></body></html>"""


def viewer_html(frames: List[str], embedded: bool = False) -> str:
    """frames: base64 JPEGs (embedded=True) or URLs."""
    srcs = [("data:image/jpeg;base64," + f) if embedded else f for f in frames]
    import json
    return VIEWER.replace("__FRAMES__", json.dumps(srcs))
