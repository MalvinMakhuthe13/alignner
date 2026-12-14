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


def cutout(path: str, shape: Shape, side: int = 900) -> Optional[np.ndarray]:
    """The object cut out of the photo from your box or lasso, as it will be used for lining
    up: RGBA at shown size (transparent where it is left out). None if nothing could be cut."""
    from .masking import grabcut_shape
    img, s = shown(path, side)
    if img is None:
        return None
    bgr = np.ascontiguousarray(img[:, :, ::-1])
    try:
        m = grabcut_shape(bgr, shape, s)
    except (ValueError, cv2.error):
        return None
    if not m.any():
        return None
    return np.dstack([img, (m > 0).astype(np.uint8) * 255])


def on_checks(rgba: np.ndarray, tile: int = 12) -> np.ndarray:
    """An RGBA cut-out over a grey checkerboard, to show what was left out (RGB)."""
    h, w = rgba.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    board = np.where(((yy // tile + xx // tile) % 2)[..., None] == 0, 70, 45).astype(np.uint8).repeat(3, 2)
    a = rgba[:, :, 3:4] / 255.0
    return (rgba[:, :, :3] * a + board * (1 - a)).astype(np.uint8)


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
                    else tuple(b)) for p, b in (drawn or {}).items() if p in keep})
    return out
