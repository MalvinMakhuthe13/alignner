"""A synthetic scene with the printed scale sheet lying next to the box, at a known
real size, for testing measurements end to end."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from src import measure as M
from tests.synthetic_scene import faces, look_at, texture

UNIT_M = 0.25            # one scene unit is 25 cm: the box is 40 × 40 cm and 30 cm high
BOX_CM = (40.0, 40.0, 30.0)


def sheet_world_corners(x0: float = 1.05, y_top: float = 0.6) -> np.ndarray:
    """The sheet's page corners (top-left, top-right, bottom-right, bottom-left as
    printed) on the ground, in scene units: page right = +x, page up = +y."""
    w, h = (v / 1000 / UNIT_M for v in M.PAGE_MM)
    return np.array([[x0, y_top, 0], [x0 + w, y_top, 0], [x0 + w, y_top - h, 0], [x0, y_top - h, 0]], float)


def _draw(img, R, t, K, corners, tex):
    Xc = corners @ R.T + t
    if np.any(Xc[:, 2] <= 0.05):
        return
    px = Xc @ K.T
    px = px[:, :2] / px[:, 2:3]
    h, w = tex.shape[:2]
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(px))
    warped = cv2.warpPerspective(tex, H, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, (img.shape[1], img.shape[0]), flags=cv2.INTER_NEAREST)
    img[mask > 0] = warped[mask > 0]


def render(R, t, K, w, h, sheet_tex):
    img = np.full((h, w, 3), 30, np.uint8)
    C = -R.T @ t
    fl = faces()
    _draw(img, R, t, K, fl[0][0], texture(fl[0][1]))                  # ground
    _draw(img, R, t, K, sheet_world_corners(), sheet_tex)              # the sheet lies on it
    for corners, seed in fl[1:]:                                       # box faces facing the camera
        n = np.cross(corners[1] - corners[0], corners[3] - corners[0])
        if np.dot(n, C - corners.mean(0)) > 0:
            _draw(img, R, t, K, corners, texture(seed))
    return img


def make(out_dir: str, n: int = 16, w: int = 1280, h: int = 960, f: float = 1100.0):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    tex = cv2.cvtColor(cv2.GaussianBlur(M.make_sheet(150), (0, 0), 1.0), cv2.COLOR_GRAY2BGR)
    paths, centres = [], []
    for i in range(n):
        a = 2 * math.pi * i / n
        C = np.array([4.2 * math.cos(a), 4.2 * math.sin(a), 3.2 + 0.4 * math.sin(3 * a)])
        R, t = look_at(C, (0.4, 0, 0.3))
        p = out / f"sheet_{i:03d}.jpg"
        cv2.imwrite(str(p), render(R, t, K, w, h, tex), [cv2.IMWRITE_JPEG_QUALITY, 95])
        paths.append(str(p)); centres.append(C)
    return paths, np.array(centres), K
