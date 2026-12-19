"""
Real size from a printed scale sheet.

Print the Alignner scale sheet (A4, at 100 %) and lay it flat next to the object, on the
same surface, so it shows in a good number of the photos. After aligning, Alignner finds
the sheet's four square markers in every placed photo, works out where their corners are
in 3D, and fits the model to the sheet's known layout. That sets:

- real size: the model is in metres, so lengths come out in centimetres
- the ground: the sheet lies on the surface the object stands on, so "up" is the
  sheet's normal and heights are measured from the surface
- an accuracy figure: how far the fitted corners are from where the sheet says they
  are, in millimetres

No AI: OpenCV's ArUco marker detector, triangulation from the aligned cameras and a
similarity fit.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .scene_tools import apply_similarity, umeyama
from .sfm import Reconstruction, camera_center, triangulate_track, undistort_points

# ─────────────────────────────────────────── the sheet (millimetres, as printed)

PAGE_MM = (210.0, 297.0)                 # A4 portrait
MARKER_MM = 60.0
MARGIN_MM = 15.0
DICT = cv2.aruco.DICT_4X4_50
IDS = (0, 1, 2, 3)                       # top-left, top-right, bottom-left, bottom-right
RULER_MM = 100.0


def _marker_origins() -> Dict[int, Tuple[float, float]]:
    w, h = PAGE_MM
    m, g = MARKER_MM, MARGIN_MM
    return {0: (g, g), 1: (w - g - m, g), 2: (g, h - g - m), 3: (w - g - m, h - g - m)}


def sheet_corners() -> Dict[int, np.ndarray]:
    """Each marker's 4 corners in the order ArUco reports them (top-left, top-right,
    bottom-right, bottom-left as printed), in metres in the sheet's frame:
    x right, y up the page, z out of the paper (towards the camera)."""
    out = {}
    for i, (x0, y0) in _marker_origins().items():
        m = MARKER_MM
        mm = np.array([[x0, y0], [x0 + m, y0], [x0 + m, y0 + m], [x0, y0 + m]], float)
        out[i] = np.column_stack([mm[:, 0], -mm[:, 1], np.zeros(4)]) / 1000.0
    return out


def make_sheet(dpi: int = 300) -> np.ndarray:
    """The printable sheet as a white A4 image (grayscale) at `dpi`."""
    px = dpi / 25.4
    W, H = round(PAGE_MM[0] * px), round(PAGE_MM[1] * px)
    img = np.full((H, W), 255, np.uint8)
    d = cv2.aruco.getPredefinedDictionary(DICT)
    side = round(MARKER_MM * px)
    for i, (x0, y0) in _marker_origins().items():
        mk = cv2.aruco.generateImageMarker(d, i, side)
        x, y = round(x0 * px), round(y0 * px)
        img[y:y + side, x:x + side] = mk
    # a 100 mm check line in the middle, so the print can be checked with a ruler
    y = round(PAGE_MM[1] / 2 * px)
    x0, x1 = round((PAGE_MM[0] - RULER_MM) / 2 * px), round((PAGE_MM[0] + RULER_MM) / 2 * px)
    t = max(2, round(0.5 * px))
    cv2.line(img, (x0, y), (x1, y), 0, t)
    for k in range(11):
        xx = round(x0 + k * (x1 - x0) / 10)
        cv2.line(img, (xx, y - round((4 if k % 5 == 0 else 2) * px)), (xx, y), 0, t)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for j, line in enumerate(["Alignner scale sheet", "Print at 100% (no 'fit to page').",
                              "This line must measure 100 mm:"]):
        cv2.putText(img, line, (x0, y - round((40 - 9 * j) * px)), font, 0.42 * px / 3, 0, max(1, t // 2),
                    cv2.LINE_AA)
    cv2.putText(img, "Lay it flat next to the object, on the same surface.", (x0, y + round(14 * px)), font,
                0.42 * px / 3, 0, max(1, t // 2), cv2.LINE_AA)
    return img


def sheet_pdf(dpi: int = 300) -> bytes:
    """The sheet as a one-page A4 PDF that prints at true size."""
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(make_sheet(dpi)).convert("RGB").save(buf, "PDF", resolution=float(dpi))
    return buf.getvalue()


# ─────────────────────────────────────────── finding it in the photos

def _detector():
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICT), p)


def detect(path: str) -> Dict[int, np.ndarray]:
    """Marker id → its 4 corners in full-resolution pixels (only the sheet's ids)."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return {}
    corners, ids, _ = _detector().detectMarkers(img)
    out = {}
    if ids is not None:
        for c, i in zip(corners, ids.ravel()):
            if int(i) in IDS:
                out[int(i)] = c.reshape(4, 2).astype(np.float64)
    return out


@dataclass
class Measurement:
    photos_with_sheet: int
    markers: int                          # distinct markers placed in 3D
    corners: int                          # corners used for the fit
    error_mm: float                       # RMS distance between fitted and printed corners
    scale: float                          # applied to the model (model units → metres)
    length_cm: Optional[float] = None
    width_cm: Optional[float] = None
    height_cm: Optional[float] = None
    object_points: int = 0
    per_photo: Dict[str, int] = field(default_factory=dict)

    def summary(self) -> str:
        s = (f"Scale sheet found in {self.photos_with_sheet} photos ({self.markers} of 4 markers, "
             f"fit error {self.error_mm:.1f} mm). Model is now in metres, standing on the sheet's surface.")
        if self.length_cm is not None:
            s += (f" Object: {self.length_cm:.1f} × {self.width_cm:.1f} cm, "
                  f"{self.height_cm:.1f} cm high.")
        return s


class SheetNotFound(ValueError):
    pass


def _triangulate(rec: Reconstruction, obs: List[Tuple[int, np.ndarray]]) -> Optional[Tuple[np.ndarray, float]]:
    Ps, xs, errs = [], [], []
    for vid, px in obs:
        v = rec.views[vid]
        cam = rec.cameras[v.camera_id]
        R = cv2.Rodrigues(v.rvec)[0]
        Ps.append(np.hstack([R, v.tvec.reshape(3, 1)]))
        xs.append(undistort_points(cam, px.reshape(1, 2))[0])
    X = triangulate_track(Ps, xs)
    for (vid, _), P, x in zip(obs, Ps, xs):
        Xc = P[:, :3] @ X + P[:, 3]
        if Xc[2] <= 0:
            return None
        cam = rec.cameras[rec.views[vid].camera_id]
        errs.append(cam.f * float(np.linalg.norm(Xc[:2] / Xc[2] - x)))
    return X, float(np.median(errs))


def find_sheet(rec: Reconstruction, progress=None) -> Tuple[np.ndarray, np.ndarray, Dict[str, int], set]:
    """3D corners of the sheet's markers (model units) and where the sheet says they are
    (metres). Raises SheetNotFound when fewer than one marker is seen in two photos."""
    pr = progress or (lambda f, m: None)
    seen: Dict[Tuple[int, int], List[Tuple[int, np.ndarray]]] = {}
    per_photo: Dict[str, int] = {}
    reg = rec.registered_views
    for k, v in enumerate(reg):
        pr(k / max(1, len(reg)), f"Looking for the scale sheet {k + 1}/{len(reg)}")
        found = detect(v.path)
        if found:
            per_photo[Path(v.path).name] = len(found)
        for mid, cs in found.items():
            for c in range(4):
                seen.setdefault((mid, c), []).append((v.id, cs[c]))
    ref = sheet_corners()
    world, sheet, used = [], [], set()
    for (mid, c), obs in sorted(seen.items()):
        if len(obs) < 2:
            continue
        # the photos furthest apart give the best depth; keep it to the 12 widest
        if len(obs) > 12:
            cs = np.array([camera_center(rec.views[vid]) for vid, _ in obs])
            far = np.argsort(-np.linalg.norm(cs - cs.mean(0), axis=1))[:12]
            obs = [obs[i] for i in far]
        r = _triangulate(rec, obs)
        if r is None or r[1] > 4.0:
            continue
        world.append(r[0]); sheet.append(ref[mid][c]); used.add(mid)
    pr(1.0, "Scale sheet: fitting")
    if len(world) < 4:
        raise SheetNotFound(
            "Couldn't find the scale sheet in at least two placed photos. Print it at 100%, lay it flat next "
            "to the object, and make sure it's sharp and fully in view in several photos.")
    return np.array(world), np.array(sheet), per_photo, used


def measure_object(rec: Reconstruction, error_m: float = 0.0) -> Tuple[Optional[Tuple[float, float, float]], int]:
    """Length, width (top view, smallest box round it) and height above the sheet's
    surface, in metres, of the points that stand on the surface. Model must already be
    in the sheet's frame."""
    if not rec.points:
        return None, 0
    X = np.array([t.xyz for t in rec.points])
    thr = max(0.003, 3 * error_m)
    obj = X[X[:, 2] > thr]
    if len(obj) < 20:
        return None, len(obj)
    # trim strays: keep the points near the main cluster, by a robust distance from its middle
    mid = np.median(obj[:, :2], axis=0)
    d = np.linalg.norm(obj[:, :2] - mid, axis=1)
    obj = obj[d <= np.percentile(d, 95) * 1.25]
    lo, hi = np.percentile(obj, 1, axis=0), np.percentile(obj, 99, axis=0)
    keep = np.all((obj >= lo) & (obj <= hi), axis=1)
    obj = obj[keep]
    (_, _), (a, b), _ = cv2.minAreaRect(obj[:, :2].astype(np.float32))
    return (float(max(a, b)), float(min(a, b)), float(np.percentile(obj[:, 2], 99))), len(obj)


def scale_from_sheet(rec: Reconstruction, progress=None) -> Measurement:
    """Find the sheet, put the model in metres standing on the sheet's surface (z up,
    origin at the sheet's top-left corner), and measure the object."""
    world, sheet, per_photo, used = find_sheet(rec, progress)
    s, R, t = umeyama(world, sheet)
    fit = (s * (R @ world.T)).T + t
    err = float(np.sqrt(np.mean(np.sum((fit - sheet) ** 2, axis=1))))
    apply_similarity(rec, s, R, t)
    dims, n = measure_object(rec, err)
    m = Measurement(photos_with_sheet=len(per_photo), markers=len(used), corners=len(world), error_mm=1000 * err,
                    scale=s, object_points=n, per_photo=per_photo)
    if dims:
        m.length_cm, m.width_cm, m.height_cm = (100 * v for v in dims)
    rec.log.append(m.summary())
    return m
