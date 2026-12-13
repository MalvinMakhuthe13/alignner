"""
Things to leave out: a presenter walking round the car, a passer-by, your own
shadow, a tripod. Or the other way round: the one thing to keep (the car), with
everything else in those frames left out.

You draw a box, or a lasso (a freehand outline), round the thing on one frame of
a video. Alignner follows it
through that shot (forwards and backwards, until the shot cuts or the thing
leaves the frame) and marks it in every frame it keeps. Those areas are then
ignored everywhere:

* Align: no features are taken there, so the person can't pull cameras off.
* Dense cloud: no depth is measured there.
* Splats: those pixels don't colour splats and don't count in training or
  scoring, so no ghost of the person is baked into the scene.
* Export: a ``masks/`` folder (white = use, black = ignore) that Brush reads
  for its training, so Brush ignores the person too.

A lasso is moved and resized along with the followed box, so its shape goes with
the thing. When the thing turns a lot within one shot, draw it again on a later
frame: every outline you draw is followed on its own.

"Keep only this" works the same way but turns the mask round: on the frames the
outline is followed on, only the inside of the outline is used.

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
Poly = List[Tuple[float, float]]                 # outline points, fractions of the frame
DIR = "_ignore"


@dataclass
class Removal:
    """Something to leave out: a box round it on the frame at `at` seconds. It is followed
    through that shot; with everywhere=True the box stays put on every frame of the video
    instead (a logo, a watermark, a caption that never moves).

    poly: a lasso outline (fractions of the frame) instead of the plain box; `box` is then
    the outline's bounds. keep=True turns it round: keep only the inside, leave out the rest."""
    box: Box
    at: float
    everywhere: bool = False
    poly: Optional[Poly] = None
    keep: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        if self.poly is not None:
            d["poly"] = [[float(x), float(y)] for x, y in self.poly]
        return d

    @staticmethod
    def from_dict(d: dict) -> "Removal":
        poly = d.get("poly")
        return Removal(tuple(float(v) for v in d["box"]), float(d["at"]), bool(d.get("everywhere", False)),
                       [(float(x), float(y)) for x, y in poly] if poly else None, bool(d.get("keep", False)))

    @staticmethod
    def from_lasso(xs: Sequence[float], ys: Sequence[float], at: float, **kw) -> Optional["Removal"]:
        """From a lasso drawn on the frame (xs, ys as fractions). None when it is too small to use."""
        poly = clean_poly(list(zip(xs, ys)))
        if poly is None:
            return None
        a = np.array(poly)
        box = (float(a[:, 0].min()), float(a[:, 1].min()), float(a[:, 0].max()), float(a[:, 1].max()))
        return Removal(box, float(at), poly=poly, **kw)

    def outline(self) -> Poly:
        """The lasso, or the box's four corners."""
        if self.poly:
            return list(self.poly)
        x0, y0, x1, y1 = self.box
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def clean_poly(pts: Sequence[Tuple[float, float]], max_points: int = 200) -> Optional[Poly]:
    """Inside the frame, no repeats, at most max_points points; None when it encloses (almost) nothing."""
    a = np.clip(np.array([(float(x), float(y)) for x, y in pts if np.isfinite(x) and np.isfinite(y)],
                         np.float64).reshape(-1, 2), 0.0, 1.0)
    if len(a) >= 2:
        keep = np.r_[True, np.any(np.abs(np.diff(a, axis=0)) > 1e-5, axis=1)]
        a = a[keep]
    if len(a) < 3:
        return None
    if len(a) > max_points:
        a = a[np.linspace(0, len(a) - 1, max_points).round().astype(int)]
    x, y = a[:, 0], a[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))
    if area < 1e-4:                                   # under 0.01% of the frame
        return None
    return [(float(u), float(v)) for u, v in a]


def move_poly(poly: Poly, b0: Box, b1: Box) -> Poly:
    """Carry an outline drawn inside box b0 over to where that box has moved (b1)."""
    sx = (b1[2] - b1[0]) / max(1e-9, b0[2] - b0[0])
    sy = (b1[3] - b1[1]) / max(1e-9, b0[3] - b0[1])
    return [(b1[0] + (x - b0[0]) * sx, b1[1] + (y - b0[1]) * sy) for x, y in poly]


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


def _seed(g: np.ndarray, box, shape=None, avoid=None) -> Optional[np.ndarray]:
    """Points to follow inside the box, or inside the outline `shape` (pixels, drawn in that box),
    leaving out the outlines in `avoid` (pixels: things passing in front, like a presenter)."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    h, w = g.shape
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    m = np.zeros_like(g)
    if shape is not None:
        cv2.fillPoly(m, [np.round(np.array(shape)).astype(np.int32)], 255)
        m = cv2.erode(m, np.ones((5, 5), np.uint8))             # off the outline's edge (the background)
    if shape is None or cv2.countNonZero(m) < 64:
        m[:] = 0; m[y0:y1, x0:x1] = 255
    if avoid:
        m0 = m.copy()
        for a in avoid:
            cv2.fillPoly(m, [np.round(np.array(a)).astype(np.int32)], 0)
        m = cv2.erode(m, np.ones((7, 7), np.uint8))
        if cv2.countNonZero(m) < 64:
            m = m0
    p = cv2.goodFeaturesToTrack(g, 200, 0.01, 4, mask=m)
    return None if p is None else p.reshape(-1, 2).astype(np.float32)


def _step(g0, g1, box, pts, shape=None, avoid=None):
    """Move the box from frame g0 to g1 with the points inside it (or inside `shape`, the outline
    in pixels for this box). Returns (box, points) or None when lost."""
    if pts is None or len(pts) < 6:
        pts = _seed(g0, box, shape, avoid)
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
              stride: Optional[int] = None, poly: Optional[Poly] = None,
              avoid: Optional[Dict[int, List[Poly]]] = None) -> Dict[int, Box]:
    """Follow the thing in `box` (fractions of the frame, drawn at `at` seconds) through its
    shot. With a lasso `poly`, only points inside the outline are followed (not the background
    showing inside its box). `avoid` {frame number: outlines (fractions)}: things passing in front
    that aren't followed (a presenter walking past the car). Returns {frame number: box
    (fractions)} for the frames it was followed on."""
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
            shape = None
            if poly:
                shape = [(x * w, y * h) for x, y in move_poly(poly, box, (bx[0] / w, bx[1] / h, bx[2] / w, bx[3] / h))]
            av = None
            if avoid:
                near = min(avoid, key=lambda q: abs(q - cur))
                if abs(near - cur) <= stride:
                    av = [[(x * w, y * h) for x, y in a] for a in avoid[near]]
            r = _step(fr[cur], fr[nxt], bx, pts, shape, av)
            if r is None:
                break
            bx, pts = r
            if (nxt - k0) // stride % 8 == 0:
                pts = None                                       # re-seed now and then (bodies change shape)
            out[nxt] = bx
            cur = nxt
    return {k: (x0 / w, y0 / h, x1 / w, y1 / h) for k, (x0, y0, x1, y1) in out.items()}


def _follow(video_path: str, removals: Sequence[Removal], frames: Dict[str, int], progress=None):
    """{path: [(removal, outline on this frame as fractions)]} for the kept frames each outline reaches.
    What to leave out is followed first, so that following what to keep can skip it (a presenter
    walking in front of the car mustn't drag the car's outline along)."""
    out: Dict[str, List[Tuple[Removal, Poly]]] = {}
    if not removals or not frames:
        return out
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    stride = max(1, int(round(fps / 15)))
    order = sorted(range(len(removals)), key=lambda i: removals[i].keep)
    avoid: Dict[int, List[Poly]] = {}
    for n, i in enumerate(order):
        r = removals[i]
        if progress:
            progress(n / len(removals), f"Following what you marked {n + 1}/{len(removals)}")
        shape = r.outline()
        if r.everywhere:
            for p in frames:
                out.setdefault(p, []).append((r, shape))
            continue
        tr = track_box(video_path, r.box, r.at, stride=stride, poly=r.poly, avoid=avoid if r.keep else None)
        if not tr:
            continue
        if not r.keep:
            for k, bk in tr.items():
                avoid.setdefault(k, []).append(move_poly(shape, r.box, bk))
        ks = np.array(sorted(tr))
        for p, k in frames.items():
            if k < ks[0] or k > ks[-1]:
                continue                                         # outside the stretch it was followed on
            j = int(np.argmin(np.abs(ks - k)))
            if abs(int(ks[j]) - k) > stride:
                continue
            out.setdefault(p, []).append((r, move_poly(shape, r.box, tr[int(ks[j])])))
    return out


def removal_boxes(video_path: str, removals: Sequence[Removal], frames: Dict[str, int], *, pad: float = 0.12,
                  progress=None) -> Dict[str, List[Box]]:
    """For each kept frame {path: frame number}: the boxes (fractions, padded) round what is left out."""
    out: Dict[str, List[Box]] = {}
    for p, items in _follow(video_path, [r for r in removals if not r.keep], frames, progress).items():
        for r, poly in items:
            a = np.array(poly)
            x0, y0, x1, y1 = a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()
            dx, dy = ((x1 - x0) * pad, (y1 - y0) * pad) if not r.everywhere else (0.0, 0.0)
            out.setdefault(p, []).append((max(0.0, x0 - dx), max(0.0, y0 - dy), min(1.0, x1 + dx), min(1.0, y1 + dy)))
    return out


def shapes_mask(w: int, h: int, items: Sequence[Tuple[Removal, Poly]], *, pad: float = 0.12,
                lasso_pad: float = 0.06) -> np.ndarray:
    """The keep mask (255 = use) of one frame from the outlines on it. With any "keep only this"
    outline, only the inside of those is used; "leave it out" outlines are then cut from that.
    A box gets `pad` of its size added round it. A lasso of what to leave out gets the same; a lasso
    of what to keep only `lasso_pad` (it already follows the subject's edge)."""
    def fill(r: Removal, poly: Poly) -> np.ndarray:
        m = np.zeros((h, w), np.uint8)
        a = np.array(poly) * [w, h]
        if not r.poly:                                 # a box: padded along each side, as before
            x0, y0 = a.min(axis=0); x1, y1 = a.max(axis=0)
            dx, dy = ((x1 - x0) * pad, (y1 - y0) * pad) if not r.everywhere else (0.0, 0.0)
            cv2.rectangle(m, (int(max(0, x0 - dx)), int(max(0, y0 - dy))),
                          (int(min(w - 1, x1 + dx)), int(min(h - 1, y1 + dy))), 255, -1)
            return m
        pts = np.round(a).astype(np.int32)
        cv2.fillPoly(m, [pts], 255)
        if not r.everywhere:
            # what's left out gets the same margin as a box: the edge of a moving person is what
            # pulls cameras off, and photo features near the line still "see" across it
            g = int(round((lasso_pad if r.keep else pad) * max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]))))
            if g > 0:
                m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1)))
        return m
    keeps = [fill(r, p) for r, p in items if r.keep]
    if keeps:
        keep = np.max(np.stack(keeps), axis=0)
    else:
        keep = np.full((h, w), 255, np.uint8)
    for r, p in items:
        if not r.keep:
            keep[fill(r, p) > 0] = 0
    return keep


def apply_removals(video_path: str, removals: Sequence[Removal], frames: Dict[str, int], progress=None) -> int:
    """Write the ignore masks of the kept frames. Returns how many frames got one."""
    n = 0
    for p, items in _follow(video_path, removals, frames, progress).items():
        img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        h, w = img.shape[:2]
        save_mask(p, shapes_mask(w, h, items))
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
