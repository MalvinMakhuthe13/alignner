"""Boxes and lassos you draw round the object on plain photos, for *Line up the object only*.

The app shows each photo shrunk to fit the screen; what you draw there is stored in the
photo's own pixels (a box as (x0, y0, x1, y1), a lasso as [(x, y), …]), the same way video
sections store their boxes, so object_first can cut the object out starting from it. Works
the same on a close-up (a headlight, a badge): box the part you want and it is cut out."""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

Box = Tuple[float, float, float, float]
Lasso = List[Tuple[float, float]]
Shape = Union[Box, Lasso]


def shown(path: str, side: int = 900) -> Tuple[Optional[np.ndarray], float]:
    """The photo as shown for drawing (RGB, longest side at most `side`) and its scale
    (shown pixels per photo pixel)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None, 1.0
    h, w = img.shape[:2]
    s = min(1.0, side / float(max(h, w)))
    if s < 1.0:
        img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return img[:, :, ::-1].copy(), s


def from_selection(xs: Iterable[float], ys: Iterable[float], scale: float, size: Tuple[int, int],
                   min_side: float = 0.03) -> Optional[Box]:
    """The box round what you drew (box corners or lasso points, in shown pixels), in the
    photo's own pixels, kept inside the photo. None when it is too small to mean anything
    (under `min_side` of the photo across or down)."""
    xs, ys = [float(x) for x in xs], [float(y) for y in ys]
    if len(xs) < 2 or len(xs) != len(ys) or scale <= 0:
        return None
    w, h = size
    x0, x1 = np.clip([min(xs) / scale, max(xs) / scale], 0, w)
    y0, y1 = np.clip([min(ys) / scale, max(ys) / scale], 0, h)
    if x1 - x0 < min_side * w or y1 - y0 < min_side * h:
        return None
    return float(x0), float(y0), float(x1), float(y1)


def lasso_from_selection(xs: Iterable[float], ys: Iterable[float], scale: float, size: Tuple[int, int],
                         min_side: float = 0.03, max_points: int = 120) -> Optional[Lasso]:
    """The lasso you drew (shown pixels) as points in the photo's own pixels, kept inside the
    photo and thinned to at most `max_points`. None when it is too small or not a shape."""
    xs, ys = [float(x) for x in xs], [float(y) for y in ys]
    if len(xs) < 3 or len(xs) != len(ys) or from_selection(xs, ys, scale, size, min_side) is None:
        return None
    w, h = size
    pts = [(float(np.clip(x / scale, 0, w)), float(np.clip(y / scale, 0, h))) for x, y in zip(xs, ys)]
    if len(pts) > max_points:
        step = len(pts) / max_points
        pts = [pts[int(i * step)] for i in range(max_points)]
    a = np.array(pts)
    area = 0.5 * abs(np.dot(a[:, 0], np.roll(a[:, 1], 1)) - np.dot(a[:, 1], np.roll(a[:, 0], 1)))
    return pts if area >= (min_side * w) * (min_side * h) else None


def bbox_of(shape: Shape) -> Box:
    """The box round a box or a lasso."""
    from .masking import is_lasso
    if is_lasso(shape):
        a = np.asarray(shape, float)
        return float(a[:, 0].min()), float(a[:, 1].min()), float(a[:, 0].max()), float(a[:, 1].max())
    return tuple(float(v) for v in shape)


def shapes_mask(shapes: Sequence[Shape], size: Tuple[int, int]) -> Optional[np.ndarray]:
    """What you drew to leave out (boxes and lassos in the photo's own pixels) as one mask,
    True inside; None when nothing was drawn. size = (width, height)."""
    from .masking import is_lasso
    w, h = size
    m = np.zeros((h, w), np.uint8)
    for sh in shapes or []:
        if is_lasso(sh):
            cv2.fillPoly(m, [np.round(np.asarray(sh, float)).astype(np.int32)], 1)
        else:
            x0, y0, x1, y1 = (int(round(v)) for v in sh)
            m[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = 1
    return m.astype(bool) if m.any() else None


Stroke = dict    # {"keep": bool, "r": radius, "pts": [[x, y], …]} in the photo's own pixels


def strokes_to_photo(strokes: Sequence[dict], scale: float) -> List[Stroke]:
    """Brush strokes painted on the shown photo (shown pixels) in the photo's own pixels."""
    out = []
    for st_ in strokes or []:
        pts = [[float(x) / scale, float(y) / scale] for x, y in (st_.get("pts") or [])]
        if pts:
            out.append({"keep": bool(st_.get("keep")), "r": max(1.0, float(st_.get("r", 8)) / scale), "pts": pts})
    return out


def paint(strokes: Sequence[Stroke], size: Tuple[int, int], scale: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """The strokes as two masks at `size` (width, height; `scale` pixels per photo pixel):
    painted to keep, painted to leave out. A later stroke wins where they cross."""
    w, h = size
    lab = np.zeros((h, w), np.uint8)                  # 0 nothing, 1 keep, 2 leave out
    for st_ in strokes or []:
        pts = np.round(np.asarray(st_["pts"], float) * scale).astype(np.int32).reshape(-1, 2)
        r = max(1, int(round(float(st_["r"]) * scale)))
        v = 1 if st_["keep"] else 2
        if len(pts) == 1:
            cv2.circle(lab, tuple(int(c) for c in pts[0]), r, v, -1)
        else:
            cv2.polylines(lab, [pts], False, v, thickness=2 * r, lineType=cv2.LINE_8)
            for q in pts[[0, -1]]:
                cv2.circle(lab, tuple(int(c) for c in q), r, v, -1)
    return lab == 1, lab == 2


def exact_with_strokes(mask: Optional[np.ndarray], strokes: Sequence[Stroke], size: Tuple[int, int],
                       scale: float = 1.0) -> np.ndarray:
    """Only your paint decides: the cut-out so far, plus everything painted green, minus
    everything painted red, with nothing trimmed or grown by itself. A spot you ring with green
    is kept inside too (unless you painted red in it). `size` is (width, height)."""
    w, h = size
    keep, drop = paint(strokes, (w, h), scale)
    base = (mask > 0) if mask is not None else np.zeros((h, w), bool)
    out = (base | keep) & ~drop
    if not out.any():
        return out.astype(np.uint8)
    ff = out.astype(np.uint8).copy()
    cv2.floodFill(ff, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 1)
    holes = (ff == 0) & ~out
    if holes.any():
        hn, hl = cv2.connectedComponents(holes.astype(np.uint8), connectivity=4)
        red = np.unique(hl[drop & holes])
        out = out | (holes & ~np.isin(hl, red[red > 0]))
    return out.astype(np.uint8)


def refine_with_strokes(img: np.ndarray, mask: Optional[np.ndarray], strokes: Sequence[Stroke],
                        scale: float = 1.0, iters: int = 5) -> np.ndarray:
    """Cut the object out again with brush strokes: green strokes are certainly the object,
    red ones certainly not, and the rest of the picture follows their colours and the edges
    (GrabCut). `mask` is the cut-out so far (or None), at the image's size; `scale` is image
    pixels per photo pixel. A red stroke over a window or between the wheels stays a hole."""
    h, w = img.shape[:2]
    keep, drop = paint(strokes, (w, h), scale)
    base = (mask > 0) if mask is not None else np.zeros((h, w), bool)
    if not keep.any() and not base.any():
        return base.astype(np.uint8)
    seed = (base | keep) & ~drop
    if not seed.any():
        return np.zeros((h, w), np.uint8)
    # what may still change: round the cut-out and the green strokes, so a missed part can
    # grow back without the cut spreading over the whole photo
    grow = max(9, int(0.06 * np.hypot(h, w)))
    near = cv2.dilate(seed.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1,) * 2)) > 0
    gc = np.full((h, w), cv2.GC_BGD, np.uint8)
    gc[near] = cv2.GC_PR_BGD
    if not base.any():                                # strokes only: the area they span is probably the object
        hull = cv2.convexHull(np.argwhere(keep)[:, ::-1].astype(np.int32))
        inner = np.zeros((h, w), np.uint8); cv2.fillConvexPoly(inner, hull, 1)
        gc[inner > 0] = cv2.GC_PR_FGD
    gc[base] = cv2.GC_PR_FGD
    gc[keep] = cv2.GC_FGD
    gc[drop] = cv2.GC_BGD
    if not (gc == cv2.GC_BGD).any():
        gc[[0, -1], :] = cv2.GC_BGD; gc[:, [0, -1]] = cv2.GC_BGD
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(img, gc, None, bg, fg, iters, cv2.GC_INIT_WITH_MASK)
        out = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD))
    except cv2.error:
        out = seed.copy()
    out = (out | keep) & ~drop
    if base.any():
        # a stroke changes the part of the cut-out round it, never the far side of the photo:
        # what was added must touch a green stroke, what was taken away a red one
        touch = max(3, grow // 3)
        near_keep = cv2.dilate(keep.astype(np.uint8), np.ones((2 * touch + 1,) * 2, np.uint8)) > 0
        near_drop = cv2.dilate(drop.astype(np.uint8), np.ones((2 * touch + 1,) * 2, np.uint8)) > 0
        out = (base & ~_touching(base & ~out, near_drop)) | _touching(out & ~base, near_keep)
        out = (out | keep) & ~drop
    # pieces cut loose: keep the big one and any you painted green, drop crumbs
    n, lab, stats, _ = cv2.connectedComponentsWithStats(out.astype(np.uint8), 8)
    if n > 1:
        big = stats[1:, cv2.CC_STAT_AREA].max()
        ok = np.zeros(n, bool)
        ok[1:] = stats[1:, cv2.CC_STAT_AREA] >= 0.08 * big
        ok[np.unique(lab[keep & (lab > 0)])] = True
        ok[0] = False
        out = ok[lab]
    # fill holes, but not the ones you painted red (a window you can see through)
    ff = out.astype(np.uint8).copy()
    cv2.floodFill(ff, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 1)
    holes = (ff == 0)
    if holes.any():
        hn, hl = cv2.connectedComponents(holes.astype(np.uint8), connectivity=4)
        red = np.unique(hl[drop & holes])
        fill = holes & ~np.isin(hl, red[red > 0])
        out = out | fill
    return out.astype(np.uint8)


def _touching(region: np.ndarray, near: np.ndarray) -> np.ndarray:
    """The connected pieces of `region` that touch `near`."""
    if not region.any() or not near.any():
        return np.zeros_like(region, bool)
    n, lab = cv2.connectedComponents(region.astype(np.uint8), connectivity=8)
    hit = np.unique(lab[near & region])
    return np.isin(lab, hit[hit > 0])


def _own_alpha(path: str, side: int) -> Optional[np.ndarray]:
    """The photo's own transparency at shown size when it is already a cut-out (a PNG with
    the background removed), else None."""
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None or im.ndim != 3 or im.shape[2] != 4:
        return None
    a = im[..., 3]
    if (a > 127).all() or not (a > 127).any():
        return None
    h, w = a.shape
    s = min(1.0, side / float(max(h, w)))
    if s < 1.0:
        a = cv2.resize(a, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return (a > 127).astype(np.uint8)


def cutout(path: str, shape: Optional[Shape], side: int = 900,
           strokes: Optional[Sequence[Stroke]] = None, base: Optional[np.ndarray] = None,
           exact: bool = False) -> Optional[np.ndarray]:
    """The object cut out of the photo from your box or lasso (or the photo's own
    transparency when it is already a cut-out), touched up with your brush strokes, as it
    will be used for lining up: RGBA at shown size (transparent where it is left out).
    base: a mask made another way (the automatic cut-out), used when nothing is drawn.
    exact: only your paint decides (green always stays, red always goes, nothing else changes).
    None if nothing could be cut."""
    from .masking import grabcut_shape
    img, s = shown(path, side)
    if img is None:
        return None
    bgr = np.ascontiguousarray(img[:, :, ::-1])
    m = None
    if shape is not None:
        try:
            m = grabcut_shape(bgr, shape, s)
        except (ValueError, cv2.error):
            m = None
    if (m is None or not m.any()) and base is not None and base.any():
        m = (cv2.resize(base.astype(np.uint8) * 255, (img.shape[1], img.shape[0]),
                        interpolation=cv2.INTER_LINEAR) > 127).astype(np.uint8)
    if m is None or not m.any():
        m = _own_alpha(path, side)
    if strokes:
        m = (exact_with_strokes(m, strokes, (img.shape[1], img.shape[0]), s) if exact
             else refine_with_strokes(bgr, m, strokes, s))
    if m is None or not m.any():
        return None
    return np.dstack([img, (m > 0).astype(np.uint8) * 255])


def on_checks(rgba: np.ndarray, tile: int = 12) -> np.ndarray:
    """An RGBA cut-out over a grey checkerboard, to show what was left out (RGB)."""
    h, w = rgba.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    board = np.where(((yy // tile + xx // tile) % 2)[..., None] == 0, 70, 45).astype(np.uint8).repeat(3, 2)
    a = rgba[:, :, 3:4] / 255.0
    return (rgba[:, :, :3] * a + board * (1 - a)).astype(np.uint8)


def highlight(rgba: np.ndarray, dim: float = 0.3, edge=(255, 200, 0)) -> np.ndarray:
    """The whole photo with the selection standing out: what is not selected is dimmed and
    the selection's edge is drawn (RGB). Nothing is cut away."""
    rgb = rgba[:, :, :3].copy()
    keep = (rgba[:, :, 3] > 127).astype(np.uint8)
    rgb[keep == 0] = (rgb[keep == 0] * dim).astype(np.uint8)
    cs, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(rgb, cs, -1, edge, max(1, round(max(rgb.shape[:2]) / 400)))
    return rgb


def png_bytes(rgba: np.ndarray) -> bytes:
    """The cut-out as a PNG with transparency, to download."""
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    return buf.tobytes() if ok else b""


def for_alignment(drawn: Dict[str, Shape], other: Dict[str, Box], paths: Sequence[str]) -> Dict[str, Shape]:
    """The boxes to start the cut-out from: the ones from video sections, then yours on
    photos (yours win on the same photo), only for photos that are being aligned."""
    keep = set(paths)
    out = {p: tuple(b) for p, b in (other or {}).items() if p in keep}
    out.update({p: (list(map(tuple, b)) if len(b) != 4 or not all(isinstance(v, (int, float)) for v in b)
                    else tuple(b)) for p, b in (drawn or {}).items() if p in keep and b is not None})
    return out
