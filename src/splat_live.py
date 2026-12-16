"""
The live splat view in Alignner's Brush studio: Brush's in-between saves turned into a compact file the
browser view polls and draws, so the splat can be watched forming and turned round while Brush trains.

Files go to static/live/<id>/ next to app.py, which Streamlit serves at /app/static/live/<id>/ when
static serving is on (.streamlit/config.toml). The view fetches status.json every couple of seconds
and the splat file whenever status.json says there is a newer one, so training is never interrupted
and turning the view round doesn't stop anything.

The splat file is the common 32-byte .splat layout: position (3 float), scale (3 float, not log),
colour + opacity (4 bytes), rotation w,x,y,z (4 bytes, q*128+128). Only the base colour is kept, and at
most `limit` splats (the ones that matter most: opaque and large), to stay smooth on built-in graphics.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .splat_clean import read_splat_ply

STATIC = Path(__file__).resolve().parents[1] / "static"
SH_C0 = 0.28209479177387814
LIMIT = 250_000


def folder(live_id: str) -> Path:
    return STATIC / "live" / live_id


def url(live_id: str, name: str) -> str:
    return f"/app/static/live/{live_id}/{name}"


def trim_needles(scale: np.ndarray, ratio: float) -> int:
    """Cut each splat's longest axis back to `ratio` × its middle axis (in place), as the clean step does:
    the thin spikes Brush grows where only one or two photos see a spot become short, soft splats in the
    same place and colour. Returns how many were trimmed."""
    order = np.argsort(scale, axis=1)
    rows = np.arange(len(scale))
    mid, lng = scale[rows, order[:, 1]], scale[rows, order[:, 2]]
    spike = lng > ratio * mid
    scale[rows[spike], order[spike, 2]] = ratio * mid[spike]
    return int(spike.sum())


def to_splat(ply: str, limit: int = LIMIT, needle_ratio: Optional[float] = None) -> Dict[str, object]:
    """A Brush/3DGS .ply → (.splat bytes, counts, a centre to turn round). With `needle_ratio`, spikes are
    trimmed in the view the way the clean step will trim them in the result."""
    d, _ = read_splat_ply(ply)
    n = len(d)
    xyz = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float32)
    scale = np.exp(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], 1).astype(np.float32))
    alpha = 1.0 / (1.0 + np.exp(-d["opacity"].astype(np.float32)))
    if "f_dc_0" in d.dtype.names:
        rgb = 0.5 + SH_C0 * np.stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]], 1).astype(np.float32)
    else:
        rgb = np.stack([d["red"], d["green"], d["blue"]], 1).astype(np.float32) / 255.0
    q = np.stack([d["rot_0"], d["rot_1"], d["rot_2"], d["rot_3"]], 1).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
    trimmed = trim_needles(scale, needle_ratio) if needle_ratio else 0
    ok = np.isfinite(xyz).all(1) & np.isfinite(scale).all(1) & (alpha > 0.02)
    idx = np.flatnonzero(ok)
    if len(idx) > limit:                          # keep what shows most: opaque and large
        weight = alpha[idx] * np.prod(scale[idx], 1) ** (1 / 3)
        idx = idx[np.argpartition(-weight, limit)[:limit]]
    rec = np.zeros(len(idx), dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("r", "u1", 4)])
    rec["p"], rec["s"] = xyz[idx], scale[idx]
    rec["c"][:, :3] = np.clip(rgb[idx] * 255, 0, 255).astype(np.uint8)
    rec["c"][:, 3] = np.clip(alpha[idx] * 255, 0, 255).astype(np.uint8)
    rec["r"] = np.clip(q[idx] * 128 + 128, 0, 255).astype(np.uint8)
    keep = idx[alpha[idx] > 0.3] if (alpha[idx] > 0.3).sum() > 20 else idx
    centre = np.median(xyz[keep], 0) if len(keep) else np.zeros(3, np.float32)
    return {"bytes": rec.tobytes(), "shown": int(len(idx)), "total": int(n), "centre": [float(v) for v in centre],
            "trimmed": trimmed}


def cameras(scene, max_views: int = 60) -> List[dict]:
    """The training cameras for the view: start from one, and jump between them like Brush's photo list."""
    out = []
    step = max(1, len(scene.names) // max_views)
    for i in range(0, len(scene.names), step):
        w, h = scene.size[i]
        K = np.asarray(scene.K[i], float)
        out.append({"name": Path(scene.names[i]).name, "w": int(w), "h": int(h),
                    "f": [float(K[0, 0]), float(K[1, 1])],
                    "R": np.asarray(scene.R[i], float).tolist(), "t": np.asarray(scene.t[i], float).ravel().tolist()})
    return out


class Live:
    """Writes the live view's files for one person's session (one studio)."""

    def __init__(self, live_id: str, limit: int = LIMIT, every: float = 3.0, needle_ratio: Optional[float] = None):
        self.dir = folder(live_id)
        self.limit, self.every, self.needle_ratio = limit, every, needle_ratio
        self.version = 0
        self.last = 0.0
        self.shown_from: Optional[str] = None
        self.dir.mkdir(parents=True, exist_ok=True)
        try:
            self.version = int(json.loads((self.dir / "status.json").read_text()).get("version", 0))
        except Exception:  # noqa: BLE001
            self.version = 0
        self.status: dict = {}

    def reset(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.status = {}
        self._write()

    def _write(self) -> None:
        tmp = self.dir / "status.json.tmp"
        tmp.write_text(json.dumps(dict(self.status, version=self.version, written=time.time())))
        os.replace(tmp, self.dir / "status.json")

    def update(self, state: dict, ply: Optional[str] = None, force: bool = False) -> None:
        """New numbers every call; a new splat file only when Brush saved one and a few seconds have passed."""
        self.status.update({k: v for k, v in state.items() if k != "latest"})
        ply = ply or state.get("latest")
        now = time.time()
        if ply and ply != self.shown_from and (force or now - self.last >= self.every):
            try:
                sp = to_splat(ply, self.limit, self.needle_ratio)
            except (OSError, ValueError):
                sp = None                         # Brush may still be writing it: the next one will do
            if sp is not None:
                self.version += 1
                name = f"splat_{self.version}.splat"
                tmp = self.dir / (name + ".tmp")
                tmp.write_bytes(sp["bytes"])
                os.replace(tmp, self.dir / name)
                for old in self.dir.glob("splat_*.splat"):
                    if old.name != name:
                        old.unlink(missing_ok=True)
                self.status.update(file=name, shown=sp["shown"], total=sp["total"], centre=sp["centre"],
                                   splat_step=state.get("iter"), trimmed=sp["trimmed"])
                self.shown_from, self.last = ply, now
        self._write()


def clean_old(hours: float = 24.0) -> None:
    """Live folders nobody has looked at for a day are removed."""
    root = STATIC / "live"
    if not root.is_dir():
        return
    cut = time.time() - hours * 3600
    for d in root.iterdir():
        try:
            if d.is_dir() and max((f.stat().st_mtime for f in d.iterdir()), default=0) < cut:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass

