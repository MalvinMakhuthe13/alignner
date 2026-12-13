"""
Things to leave out: a presenter walking round the car, a passer-by, your own
shadow, a tripod.

You draw a box round the thing on one frame of a video. Alignner follows it
through that shot (forwards and backwards, until the shot cuts or the thing
leaves the frame) and marks it in every frame it keeps. Those areas are then
ignored everywhere:

* Align: no features are taken there, so the person can't pull cameras off.
* Dense cloud: no depth is measured there.
* Splats: those pixels don't colour splats and don't count in training or
  scoring, so no ghost of the person is baked into the scene.
* Export: a ``masks/`` folder (white = use, black = ignore) that Brush reads
  for its training, so Brush ignores the person too.

Each frame's ignore mask is kept beside it as ``_ignore/<frame name>.png``
(white = use, black = ignore), so every step that has the frame finds it.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

Box = Tuple[float, float, float, float]          # x0, y0, x1, y1 as fractions of the frame (0..1)
DIR = "_ignore"


@dataclass
class Removal:
    """Something to leave out: a box round it on the frame at `at` seconds. It is followed
    through that shot; with everywhere=True the box stays put on every frame of the video
    instead (a logo, a watermark, a caption that never moves)."""
    box: Box
    at: float
    everywhere: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Removal":
        return Removal(tuple(float(v) for v in d["box"]), float(d["at"]), bool(d.get("everywhere", False)))


# ─────────────────────────────────────────────── masks beside the frames


def mask_path(path: str) -> Path:
    p = Path(path)
    return p.parent / DIR / (p.stem + ".png")


def save_mask(path: str, keep: np.ndarray) -> None:
    """keep: uint8/bool, the frame's size, true/255 where the photo is used."""
    mp = mask_path(path)
    mp.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(mp), (np.asarray(keep) > 0).astype(np.uint8) * 255)


def load_keep(path: str, size: Optional[Tuple[int, int]] = None) -> Optional[np.ndarray]:
    """The frame's 'use' mask (bool, True = use), resized to size=(w, h); None when
    nothing is left out of this frame."""
    mp = mask_path(path)
    if not mp.exists():
        return None
    m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    if size is not None and (m.shape[1], m.shape[0]) != tuple(size):
        m = cv2.resize(m, tuple(size), interpolation=cv2.INTER_NEAREST)
    return m > 127


def copy_mask(src: str, dst: str) -> bool:
    """Carry a frame's mask over to a copy of it (a cut-out, a renamed frame)."""
    k = load_keep(src)
    if k is None:
        return False
    img = cv2.imread(str(dst), cv2.IMREAD_UNCHANGED)
    if img is not None and img.shape[:2] != k.shape:
        k = cv2.resize(k.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    save_mask(dst, k)
    return True


def has_any(paths: Iterable[str]) -> bool:
    return any(mask_path(p).exists() for p in paths)


def boxes_mask(w: int, h: int, boxes_px: Sequence[Tuple[float, float, float, float]]) -> np.ndarray:
    keep = np.full((h, w), 255, np.uint8)
    for x0, y0, x1, y1 in boxes_px:
        cv2.rectangle(keep, (int(max(0, x0)), int(max(0, y0))), (int(min(w - 1, x1)), int(min(h - 1, y1))), 0, -1)
    return keep


# ─────────────────────────────────────────────── following a box through a shot


def _frames(video_path: str, a: int, b: int, stride: int, side: int):
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a)
    out, i = {}, a
    while i <= b:
        ok = cap.grab()
        if not ok:
            break
        if (i - a) % stride == 0:
            ok, fr = cap.retrieve()
            if ok:
                h, w = fr.shape[:2]
                s = min(1.0, side / max(h, w))
                g = cv2.cvtColor(cv2.resize(fr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
                                 if s < 1 else fr, cv2.COLOR_BGR2GRAY)
                out[i] = g
        i += 1
    cap.release()
    return out


def _cut(g0: np.ndarray, g1: np.ndarray) -> bool:
    """A hard cut between two frames (the whole picture changes)."""
    a = cv2.resize(g0, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
    b = cv2.resize(g1, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
    ha = cv2.calcHist([g0], [0], None, [32], [0, 256]); hb = cv2.calcHist([g1], [0], None, [32], [0, 256])
    hist = cv2.compareHist(ha, hb, cv2.HISTCMP_CORREL)
    a, b = a - a.mean(), b - b.mean()
    corr = float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))
    return float(np.mean(np.abs(a - b))) > 45 or hist < 0.5 or corr < 0.4


def _seed(g: np.ndarray, box) -> Optional[np.ndarray]:
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    h, w = g.shape
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    m = np.zeros_like(g); m[y0:y1, x0:x1] = 255
    p = cv2.goodFeaturesToTrack(g, 200, 0.01, 4, mask=m)
    return None if p is None else p.reshape(-1, 2).astype(np.float32)


def _step(g0, g1, box, pts):
    """Move the box from frame g0 to g1 with the points inside it. Returns (box, points) or None when lost."""
    if pts is None or len(pts) < 6:
        pts = _seed(g0, box)
        if pts is None or len(pts) < 6:
            return None
    lk = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, pts, None, **lk)
    p0b, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, **lk)
    good = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(p0b - pts, axis=1) < 1.5)
    if good.sum() < 6 or good.sum() < 0.25 * len(pts):
        return None
    a, b = pts[good], p1[good]
    d = np.median(b - a, axis=0)
    # scale from how the points spread out or close in
    ca, cb = a - np.median(a, axis=0), b - np.median(b, axis=0)
    ra, rb = np.linalg.norm(ca, axis=1), np.linalg.norm(cb, axis=1)
    ok = ra > 3
    s = float(np.clip(np.median(rb[ok] / ra[ok]), 0.85, 1.18)) if ok.sum() >= 4 else 1.0
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2 + d[0], (y0 + y1) / 2 + d[1]
    hw, hh = (x1 - x0) / 2 * s, (y1 - y0) / 2 * s
    nb = (cx - hw, cy - hh, cx + hw, cy + hh)
    h, w = g1.shape
    if nb[2] < 2 or nb[0] > w - 2 or nb[3] < 2 or nb[1] > h - 2:
        return None                                              # left the frame
    return nb, b


def track_box(video_path: str, box: Box, at: float, *, side: int = 480, max_seconds: float = 120.0,
              stride: Optional[int] = None) -> Dict[int, Box]:
    """Follow the thing in `box` (fractions of the frame, drawn at `at` seconds) through its
    shot. Returns {frame number: box (fractions)} for the frames it was followed on."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if total <= 0:
        return {}
    k0 = int(min(total - 1, max(0, round(at * fps))))
    half = int(max_seconds * fps)
    a, b = max(0, k0 - half), min(total - 1, k0 + half)
    if stride is None:
        stride = max(1, int(round(fps / 15)))                    # about 15 looks a second
    # the drawn frame must be one of the looked-at frames
    a = k0 - ((k0 - a) // stride) * stride
    fr = _frames(video_path, a, b, stride, side)
    if k0 not in fr:
        return {}
    g = fr[k0]
    h, w = g.shape
    b0 = (box[0] * w, box[1] * h, box[2] * w, box[3] * h)
    out = {k0: b0}
    for direction in (1, -1):
        cur, bx, pts = k0, b0, None
        while True:
            nxt = cur + direction * stride
            if nxt not in fr:
                break
            if _cut(fr[cur], fr[nxt]):
                break
            r = _step(fr[cur], fr[nxt], bx, pts)
            if r is None:
                break
            bx, pts = r
            if (nxt - k0) // stride % 8 == 0:
                pts = None                                       # re-seed now and then (bodies change shape)
            out[nxt] = bx
            cur = nxt
    return {k: (x0 / w, y0 / h, x1 / w, y1 / h) for k, (x0, y0, x1, y1) in out.items()}


def removal_boxes(video_path: str, removals: Sequence[Removal], frames: Dict[str, int], *, pad: float = 0.12,
                  progress=None) -> Dict[str, List[Box]]:
    """For each kept frame {path: frame number}: the boxes (fractions, padded) to leave out."""
    out: Dict[str, List[Box]] = {}
    if not removals or not frames:
        return out
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    stride = max(1, int(round(fps / 15)))
    for n, r in enumerate(removals):
        if progress:
            progress(n / len(removals), f"Following what to leave out {n + 1}/{len(removals)}")
        if r.everywhere:
            for p in frames:
                x0, y0, x1, y1 = r.box
                out.setdefault(p, []).append((x0, y0, x1, y1))
            continue
        tr = track_box(video_path, r.box, r.at, stride=stride)
        if not tr:
            continue
        ks = np.array(sorted(tr))
        for p, k in frames.items():
            if k < ks[0] or k > ks[-1]:
                continue                                         # outside the stretch it was followed on
            j = int(np.argmin(np.abs(ks - k)))
            if abs(int(ks[j]) - k) > stride:
                continue
            x0, y0, x1, y1 = tr[int(ks[j])]
            dx, dy = (x1 - x0) * pad, (y1 - y0) * pad
            out.setdefault(p, []).append((max(0.0, x0 - dx), max(0.0, y0 - dy), min(1.0, x1 + dx), min(1.0, y1 + dy)))
    return out


def apply_removals(video_path: str, removals: Sequence[Removal], frames: Dict[str, int], progress=None) -> int:
    """Write the ignore masks of the kept frames. Returns how many frames got one."""
    bx = removal_boxes(video_path, removals, frames, progress=progress)
    n = 0
    for p, boxes in bx.items():
        img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        h, w = img.shape[:2]
        save_mask(p, boxes_mask(w, h, [(x0 * w, y0 * h, x1 * w, y1 * h) for x0, y0, x1, y1 in boxes]))
        n += 1
    return n


def move_with_mask(src: str, dst: str) -> str:
    """Move a frame and, when it has one, its leave-out mask."""
    import shutil
    shutil.move(src, dst)
    m = mask_path(src)
    if m.exists():
        md = mask_path(dst)
        md.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(m), str(md))
    return dst
