"""The photo grid on ① Inputs, one page at a time.

714 photos drawn as 714 separate pieces of the page, each with its picture inside,
kept the page busy for minutes after "714 images ready": the ② Align tab only gets
its controls once the whole page has been drawn, so it kept saying "Add photos in
① Inputs first". The grid is now one block of at most PER_PAGE pictures, with a page
picker for bigger sets. Thumbnails are made in parallel from a quarter-size decode."""
from __future__ import annotations

import base64
import html
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2

PER_PAGE = 48


def thumb_b64(path: str, w: int = 240) -> str:
    """A small JPEG of the photo, base64. Big JPEGs are decoded at a quarter of their
    size (much faster: the decoder skips most of the work), which is still far more
    than a 240 px thumbnail needs."""
    img = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_4)
    if img is None or img.shape[1] < w:
        img = cv2.imread(str(path))
    if img is None:
        return ""
    h = max(1, int(img.shape[0] * w / img.shape[1]))
    ok, buf = cv2.imencode(".jpg", cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA),
                           [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buf.tobytes()).decode() if ok else ""


def thumbs_for(paths: Iterable[str], w: int = 240) -> Dict[str, str]:
    """Thumbnails for many photos at once, in parallel (OpenCV releases the GIL)."""
    paths = list(paths)
    workers = max(1, min(8, os.cpu_count() or 2))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return dict(zip(paths, ex.map(lambda p: thumb_b64(p, w), paths)))


def pages(n: int, per_page: int = PER_PAGE) -> int:
    return max(1, math.ceil(n / per_page))


def page_slice(n: int, page: int, per_page: int = PER_PAGE) -> Tuple[int, int]:
    """(start, end) of page `page` (1-based, clamped) in a list of n."""
    page = min(max(1, int(page)), pages(n, per_page))
    start = (page - 1) * per_page
    return start, min(n, start + per_page)


def grid_html(items: List[Tuple[str, str, str, str]], columns: int = 6) -> str:
    """One HTML block for the grid. items: (thumbnail base64, name, css class, badge)."""
    cells = []
    for b64, name, cls, badge in items:
        cells.append(f'<div class="thumb {html.escape(cls)}"><img src="data:image/jpeg;base64,{b64}">'
                     f'<div class="name">{html.escape(name)}</div>'
                     + (f'<div class="badge">{html.escape(badge)}</div>' if badge else "") + "</div>")
    return (f'<div style="display:grid;grid-template-columns:repeat({columns},minmax(0,1fr));gap:8px">'
            + "".join(cells) + "</div>")
