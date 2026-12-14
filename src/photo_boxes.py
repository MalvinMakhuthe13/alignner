"""Boxes you draw round the object on plain photos, for *Line up the object only*.

The app shows each photo shrunk to fit the screen; a box drawn there (or a lasso, which
becomes the box round it) is stored in the photo's own pixels, the same way video
sections store theirs, so object_first can cut the object out starting from it."""
from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np

Box = Tuple[float, float, float, float]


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


def for_alignment(drawn: Dict[str, Box], other: Dict[str, Box], paths: Sequence[str]) -> Dict[str, Box]:
    """The boxes to start the cut-out from: the ones from video sections, then yours on
    photos (yours win on the same photo), only for photos that are being aligned."""
    keep = set(paths)
    out = {p: tuple(b) for p, b in (other or {}).items() if p in keep}
    out.update({p: tuple(b) for p, b in (drawn or {}).items() if p in keep})
    return out
