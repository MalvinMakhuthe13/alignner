"""
Alignner incremental Structure-from-Motion (CPU only, no AI).

Pipeline (the same stages COLMAP / RealityScan use):

  1. features     SIFT (default) or ORB, computed on a down-scaled copy and
                  mapped back to full-resolution pixel coordinates
  2. intrinsics   per-image focal from EXIF (35 mm equivalent) when present,
                  otherwise 1.2 × the longer side; images that share size and
                  focal share one camera
  3. matching     ratio test + mutual check, then two-view geometric
                  verification (MAGSAC fundamental + essential matrix)
  4. tracks       verified matches are joined across all views into feature
                  tracks (union-find); tracks that hit one image twice are
                  dropped
  5. init pair    many inliers, low homography ratio and a real triangulation
                  angle, so the first 3D points are well conditioned
  6. register     every next image is placed with PnP (RANSAC + refinement)
                  against the points already in the model
  7. triangulate  multi-view DLT for tracks seen by ≥ 2 registered images,
                  with cheirality, angle and reprojection checks
  8. bundle adj.  sparse Levenberg–Marquardt (scipy) over poses, focal,
                  radial distortion and points, Huber loss; local after each
                  registration, global periodically and at the end, followed
                  by outlier filtering and re-triangulation

Output is a real COLMAP model (cameras / images / points3D, text and
binary) with full 2D↔3D tracks, which Brush, gsplat, Nerfstudio and COLMAP's
own tools read directly.
"""
from __future__ import annotations

import logging
import math
import shutil
import struct
import copy
import os
import threading
import time
from collections import OrderedDict
from .cpu_threads import WorkerPool as ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from . import cpu_threads
from .track_diagnostics import TrackDiagnostics
from .registration_diagnostics import RegistrationTrace
from .ba_diagnostics import BundleAdjustmentTrace
from .track_index import TrackIndex, kps_of, xyz_of
from . import ignore
from .mem_trim import trim_memory
from .cross_check import REAL, CrossCheck
from .join_parts import pose_from_points
from .rescue import Rescue, cells, drop_odd_cameras, odd_camera_ids, pose_is_real, weak_alignment_warnings

import cv2
import numpy as np

cpu_threads.apply_override()

logger = logging.getLogger(__name__)

# How hard FLANN looks for each feature's nearest neighbours (leaves visited). Fewer is
# faster but finds fewer true matches. The defaults keep the matches Alignner always had:
# in tests 24 or 32 for the first matching lost 7-17 % of the verified pairs on small,
# sparse photos, and 48 or 32 for guided matching cost more than 2 % of the 3D points.
# ALIGNNER_FLANN_CHECKS / ALIGNNER_GUIDED_CHECKS in the environment, or the same names
# (lower case) given to IncrementalSfM, opt in to a lighter search.
FLANN_CHECKS = 48           # first matching: 2 nearest neighbours and the check back
GUIDED_CHECKS = 64          # guided matching: 8 nearest neighbours along the epipolar line


def _checks(given, env: str, default: int) -> int:
    """A positive whole number from the argument, else the environment, else the default."""
    for v in (given, os.environ.get(env)):
        try:
            n = int(v)
        except (TypeError, ValueError):
            continue
        if n > 0:
            return n
    return default

# ─────────────────────────────────────────────────────────────── data types


@dataclass
class Camera:
    id: int
    width: int
    height: int
    f: float
    cx: float
    cy: float
    k: float = 0.0                     # radial k1
    k2: float = 0.0                    # radial k2 (phone lenses need both)
    f_prior: Optional[float] = None    # focal from EXIF / the user: a soft anchor in BA

    def K(self) -> np.ndarray:
        return np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1]], dtype=np.float64)


@dataclass
class View:
    id: int
    path: str
    camera_id: int
    keypoints: np.ndarray               # (N, 2) full-resolution pixels
    descriptors: np.ndarray
    colors: np.ndarray                  # (N, 3) uint8 RGB sampled at keypoints
    rvec: Optional[np.ndarray] = None   # world → camera (Rodrigues)
    tvec: Optional[np.ndarray] = None
    base: Optional[int] = None          # how many features came from the first pass (the rescue adds more)

    @property
    def registered(self) -> bool:
        return self.rvec is not None


@dataclass
class TwoViewGeometry:
    i: int
    j: int
    matches: np.ndarray                 # (M, 2) keypoint indices (in i, in j)
    inliers: int
    h_ratio: float = 1.0                # homography inliers / essential inliers
    R: Optional[np.ndarray] = None      # rotation from photo i to photo j (x_j ~ R x_i), from E
    R_alt: Optional[list] = None        # other rotations that fit, from a homography (flat scenes)


@dataclass
class Track:
    obs: Dict[int, int]                 # view id → keypoint index
    xyz: Optional[np.ndarray] = None
    color: Optional[np.ndarray] = None
    error: float = 0.0


@dataclass
class Reconstruction:
    cameras: Dict[int, Camera]
    views: List[View]
    tracks: List[Track]
    pairs: List[TwoViewGeometry] = field(default_factory=list)
    log: List[str] = field(default_factory=list)
    extra: List["Reconstruction"] = field(default_factory=list)  # groups kept apart after a false join

    # convenience
    @property
    def registered_views(self) -> List[View]:
        return [v for v in self.views if v.registered]

    @property
    def points(self) -> List[Track]:
        return [t for t in self.tracks if t.xyz is not None]

    def placed_paths(self) -> set:
        """Photos kept in this model or in a separate component."""
        kept = {v.path for v in self.registered_views}
        for extra in self.extra:
            kept.update(extra.placed_paths())
        return kept

    def placed_count(self) -> int:
        return len(self.placed_paths())

    def stats(self) -> dict:
        pts = self.points
        errs = [t.error for t in pts]
        obs = [len([v for v in t.obs if self.views[v].registered]) for t in pts]
        extra_pts = sum(len(e.points) for e in self.extra)
        extra_errs = [t.error for e in self.extra for t in e.points]
        all_errs = errs + extra_errs
        return {
            "images": len(self.views),
            "registered": self.placed_count(),
            "points": len(pts) + extra_pts,
            "mean_reprojection_error_px": float(np.mean(all_errs)) if all_errs else None,
            "mean_track_length": float(np.mean(obs)) if obs else None,
            "verified_pairs": len(self.pairs),
            "components": 1 + len(self.extra),
        }


# ─────────────────────────────────────────────────────────────── geometry


def project(cam: Camera, rvec, tvec, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Project world points; returns pixels (N,2) and camera-space depth (N,)."""
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))
    Xc = X @ R.T + np.asarray(tvec, dtype=np.float64).reshape(1, 3)
    z = Xc[:, 2]
    zs = np.where(np.abs(z) < 1e-12, 1e-12, z)
    u, v = Xc[:, 0] / zs, Xc[:, 1] / zs
    r2 = u * u + v * v
    d = 1.0 + cam.k * r2 + cam.k2 * r2 * r2
    return np.stack([cam.f * u * d + cam.cx, cam.f * v * d + cam.cy], axis=1), z


def undistort_points(cam: Camera, px: np.ndarray) -> np.ndarray:
    """Pixels → normalised image coordinates (removes SIMPLE_RADIAL)."""
    u = (px[:, 0] - cam.cx) / cam.f
    v = (px[:, 1] - cam.cy) / cam.f
    if abs(cam.k) < 1e-12 and abs(cam.k2) < 1e-12:
        return np.stack([u, v], axis=1)
    uu, vv = u.copy(), v.copy()
    for _ in range(8):  # fixed-point inversion
        r2 = uu * uu + vv * vv
        d = 1.0 + cam.k * r2 + cam.k2 * r2 * r2
        uu, vv = u / d, v / d
    return np.stack([uu, vv], axis=1)


def camera_center(view: View) -> np.ndarray:
    R, _ = cv2.Rodrigues(view.rvec)
    return -R.T @ view.tvec.reshape(3)


def triangulate_track(Ps: List[np.ndarray], xs: List[np.ndarray]) -> np.ndarray:
    """Multi-view linear (DLT) triangulation from normalised coordinates."""
    A = []
    for P, x in zip(Ps, xs):
        A.append(x[0] * P[2] - P[0])
        A.append(x[1] * P[2] - P[1])
    _, _, Vt = np.linalg.svd(np.asarray(A))
    X = Vt[-1]
    return X[:3] / (X[3] if abs(X[3]) > 1e-12 else 1e-12)


# ─────────────────────────────────────────────────────────────── EXIF


def exif_focal_px(path: str, width: int, height: int) -> Optional[float]:
    """Focal length in pixels from EXIF, if the photo carries it."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            exif = im.getexif()
            sub = exif.get_ifd(0x8769) if hasattr(exif, "get_ifd") else {}
            data = {**dict(exif), **dict(sub)}
        f35 = data.get(0xA405)                    # FocalLengthIn35mmFilm
        if f35:
            return float(f35) / 36.0 * max(width, height)
        f_mm = data.get(0x920A)                   # FocalLength
        fpx_res = data.get(0xA20E)                # FocalPlaneXResolution
        unit = data.get(0xA210, 2)                # 2 = inch, 3 = cm
        if f_mm and fpx_res:
            per_mm = float(fpx_res) / (25.4 if int(unit) == 2 else 10.0)
            return float(f_mm) * per_mm
    except Exception:  # noqa: BLE001 - EXIF is best effort
        return None
    return None


def _as_f32(d: np.ndarray) -> np.ndarray:
    """Descriptors as FLANN wants them. Big sets keep RootSIFT in one byte per number
    (value x 255): back to 0..1 floats here, so every distance means the same."""
    if d.dtype == np.uint8:
        return d.astype(np.float32) * np.float32(1.0 / 255.0)
    return np.ascontiguousarray(d, dtype=np.float32)


class _IndexCache:
    """FLANN indexes for matching, built when a pair first needs them and dropped
    (oldest first) when more than `keep` are held. Each entry is (index, the photo's
    descriptors as float32).

    An index holds its own copy of the photo's descriptors plus its trees, about
    1.5x their size. Built for every photo up front, 714 phone photos with 16,000
    features each needed about 9 GB for the indexes alone, on top of 6 GB of
    descriptors: home PCs ran out of memory right after the features step and the
    line-up seemed to stop. Each index is built from its own fixed seed, so the
    result doesn't depend on which worker thread builds it, or when."""

    def __init__(self, descriptors: Dict[int, np.ndarray], keep: int):
        self._src, self.keep = descriptors, max(2, int(keep))
        self._held: "OrderedDict[int, tuple]" = OrderedDict()
        self._lock = threading.Lock()
        self._building: Dict[int, threading.Lock] = {}
        self.built = 0

    def __getitem__(self, k: int):
        with self._lock:
            if k in self._held:
                self._held.move_to_end(k)
                return self._held[k]
            gate = self._building.setdefault(k, threading.Lock())
        with gate:                                  # one thread builds it, the others wait for it
            with self._lock:
                if k in self._held:
                    self._held.move_to_end(k)
                    return self._held[k]
            d = _as_f32(self._src[k])
            cv2.setRNGSeed(7919 + k)
            entry = (cv2.flann_Index(d, dict(algorithm=1, trees=4)), d)
            with self._lock:
                self._held[k] = entry
                self.built += 1
                while len(self._held) > self.keep:
                    self._held.popitem(last=False)
                self._building.pop(k, None)
            return entry

    def __len__(self) -> int:
        return len(self._held)


# ─────────────────────────────────────────────────────────────── the pipeline


class IncrementalSfM:
    flann_checks = FLANN_CHECKS
    guided_checks = GUIDED_CHECKS

    def __init__(
        self,
        detector: str = "sift",
        max_features: int = 16000,
        feature_max_side: int = 2400,
        ratio: float = 0.8,
        min_inliers: int = 30,
        max_reproj_px: float = 4.0,
        min_tri_angle_deg: float = 1.5,
        exhaustive_limit: int = 60,
        sequential_window: int = 12,
        focal_px: Optional[float] = None,
        affine="auto",
        guided: bool = True,
        complete: bool = True,
        loop_check: bool = True,
        progress: Optional[Callable[[float, str], None]] = None,
        diagnostics_dir: Optional[str] = None,
        per_image_lens="auto",
        local_contrast: bool = True,
        rescue: bool = True,
        flann_checks: Optional[int] = None,
        guided_checks: Optional[int] = None,
        scalable=None,
        scale_from: Optional[int] = None,
        feature_cap: Optional[int] = None,
        disk_features=None,
        clusters=None,
    ):
        # scalable methods for big sets (src/scale_plan.py); None leaves the choice to the environment
        self._scale_args = dict(scalable=scalable, scale_from=scale_from, feature_cap=feature_cap,
                                disk_features=disk_features, clusters=clusters)
        self.detector_name = detector.lower()
        self.max_features = max_features
        self.feature_max_side = feature_max_side
        self.ratio = ratio
        self.min_inliers = min_inliers
        self.max_reproj_px = max_reproj_px
        self.min_tri_angle = math.radians(min_tri_angle_deg)
        self.exhaustive_limit = exhaustive_limit
        self.sequential_window = sequential_window
        self.focal_override = focal_px
        self.affine_mode = affine            # True / False / "auto"
        self.flann_checks = _checks(flann_checks, "ALIGNNER_FLANN_CHECKS", FLANN_CHECKS)
        self.guided_checks = _checks(guided_checks, "ALIGNNER_GUIDED_CHECKS", GUIDED_CHECKS)
        self.guided = guided                 # epipolar-guided matching after verification
        self.complete = complete             # track completion before the final refinement
        self.loop_check = loop_check         # leave out pairs whose rotation doesn't fit the way round
        self.loop_confidence: dict = {}       # per checked pair: disagreement, cycle, limit, confidence
        self.affine = affine is True
        self._progress = progress
        self.log: List[str] = []
        self.ba_x_scale = "jac"
        self.ba_tr_options = {}
        self.diagnostics_dir = diagnostics_dir
        self._diagnostics = None
        self._registration_trace = None
        self._registration_invocation_count = 0
        self._registration_run_count = 0
        self._registration_last_termination_reason = None
        self._ba_trace = None
        self._ba_invocation_count = 0
        self._ba_stage = "unspecified"
        # photos from different cameras / crops / zooms (web images, video frames from
        # several sources): every photo gets its own lens instead of sharing one by size
        self.per_image_lens = per_image_lens
        self.local_contrast = local_contrast   # find features in the shadows too
        self.settle = True                     # and pull what it joined on tight
        self.rescue = rescue                   # go back for photos the first pass couldn't place

    def _ba_trace_call(self, method: str, *args, **kwargs):
        """Diagnostics are best-effort and must never affect reconstruction."""
        trace = self._ba_trace
        if trace is None:
            return
        try:
            getattr(trace, method)(*args, **kwargs)
        except Exception:
            logger.warning("BA trace %s failed", method, exc_info=True)

    # -- helpers ------------------------------------------------------------
    def _p(self, frac: float, msg: str):
        logger.info(msg)
        if self._progress:
            self._progress(max(0.0, min(1.0, frac)), msg)

    def _note(self, msg: str):
        self.log.append(msg)
        logger.info(msg)

    @staticmethod
    def log_debug(msg: str):
        logger.debug(msg)

    def _detector(self, faint: float = 0.03):
        if self.detector_name == "orb":
            return cv2.ORB_create(nfeatures=self.max_features * 3, scaleFactor=1.2, nlevels=8)
        # detect generously (incl. low-contrast detail), then spread evenly below
        return cv2.SIFT_create(nfeatures=self.max_features * 3, contrastThreshold=faint)

    @staticmethod
    def _describe(det, img, mask, scope: float):
        """Features, each described from `scope` times the usual surroundings."""
        if scope == 1.0:
            return det.detectAndCompute(img, mask)
        kps = list(det.detect(img, mask))
        for k in kps:
            k.size *= scope
        return det.compute(img, kps) if kps else (kps, None)

    @staticmethod
    def _describe_again(det, seen, rows: np.ndarray, scope: float) -> np.ndarray:
        """Features found before, described from `scope` times the usual surroundings.

        seen: [(view, its features, which of them were inside the photo)] as _affine_features found them;
        rows: the ones that were kept, counted over all views. The same numbers as finding and describing
        everything anew, without the finding and without describing what isn't kept."""
        out, at = [], 0
        for img, ks, inside in seen:
            a, b = np.searchsorted(rows, [at, at + len(inside)])
            if b > a:
                some = [ks[i] for i in inside[rows[a:b] - at]]
                # SIFT starts from a doubled picture when any feature it gets was found there (octave -1). If none
                # of these was, one that was goes along, so the picture pyramid is the one used for all of them
                if not any((k.octave & 255) > 127 for k in some):
                    some += [k for k in ks if (k.octave & 255) > 127][:1]
                some = [cv2.KeyPoint(k.pt[0], k.pt[1], k.size * scope, k.angle, k.response, k.octave) for k in some]
                out.append(det.compute(img, some)[1][:b - a])
            at += len(inside)
        return np.vstack(out)

    _TILTS = ((math.sqrt(2.0), (0.0, 51.0, 102.0, 153.0)), (2.0, (0.0, 36.0, 72.0, 108.0, 144.0)))

    def _affine_features(self, det, gray, fmask, kps, desc, scope: float = 1.0, seen: Optional[list] = None):
        """ASIFT-style: also detect on the photo seen at a slant (squashed along
        rotated axes), and map those keypoints back. Matches survive much
        bigger changes of viewing angle (45°+ between photos)."""
        h, w = gray.shape
        all_k, all_d = list(kps), [desc] if desc is not None else []
        for tilt, rots in self._TILTS:
            for phi in rots:
                A = cv2.getRotationMatrix2D((w / 2, h / 2), phi, 1.0)
                c, s_ = abs(A[0, 0]), abs(A[0, 1])
                W, H = int(h * s_ + w * c), int(h * c + w * s_)
                A[0, 2] += W / 2 - w / 2; A[1, 2] += H / 2 - h / 2
                img = cv2.warpAffine(gray, A, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
                msk = cv2.warpAffine(fmask if fmask is not None else np.full_like(gray, 255), A, (W, H),
                                     flags=cv2.INTER_NEAREST, borderValue=0)
                img = cv2.GaussianBlur(img, (0, 0), sigmaX=0.8 * math.sqrt(tilt * tilt - 1), sigmaY=0.01)
                Wt = max(8, int(round(W / tilt)))
                img = cv2.resize(img, (Wt, H), interpolation=cv2.INTER_AREA)
                msk = cv2.erode(cv2.resize(msk, (Wt, H), interpolation=cv2.INTER_NEAREST), np.ones((5, 5), np.uint8))
                k2, d2 = self._describe(det, img, msk, scope)
                if d2 is None or not len(k2):
                    continue
                pts = np.array([kp.pt for kp in k2], np.float64)
                pts[:, 0] *= W / Wt
                Ainv = cv2.invertAffineTransform(A)
                back = pts @ Ainv[:, :2].T + Ainv[:, 2]
                ok = (back[:, 0] >= 0) & (back[:, 0] < w) & (back[:, 1] >= 0) & (back[:, 1] < h)
                for kp, (x, y), o in zip(k2, back, ok):
                    if o:
                        all_k.append(cv2.KeyPoint(float(x), float(y), kp.size, kp.angle, kp.response, kp.octave))
                all_d.append(d2[ok])
                if seen is not None:
                    seen.append((img, k2, np.flatnonzero(ok)))
        if not all_d:
            return kps, desc
        return all_k, np.vstack(all_d)

    def _spread(self, kps, desc, w: int, h: int, wide: Optional[bool] = None,
                budget: Optional[int] = None):
        """Keep `max_features`, spread evenly over the photo: each cell of a grid
        gets an equal share (half the budget) of its strongest features, the rest go to the
        strongest overall. Plain "strongest N" clusters on busy texture and
        leaves plain areas empty — uneven, gappy sparse clouds."""
        n = len(kps)
        budget = budget or self.max_features * (2 if (self.affine if wide is None else wide) else 1)
        if n <= budget:
            return kps, desc
        gx, gy = 16, max(4, round(16 * h / max(1, w)))
        resp = np.array([k.response for k in kps]); pts = np.array([k.pt for k in kps])
        cell = (np.minimum(gy - 1, (pts[:, 1] * gy / h).astype(int)) * gx + np.minimum(gx - 1, (pts[:, 0] * gx / w).astype(int)))
        quota = max(1, int(budget * 0.5) // (gx * gy))
        order = np.lexsort((-resp, cell))                  # by cell, strongest first
        rank = np.empty(n, int); start = 0
        sc = cell[order]
        for i in range(n):
            if i == 0 or sc[i] != sc[i - 1]: start = i
            rank[order[i]] = i - start
        keep = rank < quota
        rest = np.where(~keep)[0]
        extra = budget - int(keep.sum())
        if extra > 0 and len(rest):
            keep[rest[np.argsort(-resp[rest])[:extra]]] = True
        idx = np.where(keep)[0]
        return [kps[i] for i in idx], desc[idx]

    # -- 1+2 features & cameras ---------------------------------------------
    @staticmethod
    def even_contrast(gray: np.ndarray, floor: float = 4.0, window: int = 60) -> np.ndarray:
        """The photo with the same contrast everywhere: each spot measured against the average
        and spread of what's around it. Detail in deep shadow (a dark room behind a flash-lit
        object) and on plain, bright surfaces (white paint, canvas) then counts as much as
        detail in good light. `floor` keeps sensor noise in empty areas from being blown up."""
        f = cv2.GaussianBlur(gray, (0, 0), 0.7).astype(np.float32)
        h, w = gray.shape
        k = 8 if max(h, w) >= 1200 else 4
        size = (max(1, w // k), max(1, h // k))
        sig = max(1.0, max(h, w) / window / k)

        def around(a):
            return cv2.GaussianBlur(cv2.resize(a, size, interpolation=cv2.INTER_AREA), (0, 0), sig)
        mean = around(f)
        spread = np.sqrt(np.maximum(around(f * f) - mean * mean, 0))
        mean, spread = cv2.resize(mean, (w, h)), cv2.resize(spread, (w, h))
        return np.clip(128 + 45 * (f - mean) / (spread + floor), 0, 255).astype(np.uint8)

    def _features_one(self, path, affine: Optional[bool] = None, max_side: Optional[int] = None,
                      budget: Optional[int] = None, scope: float = 1.0, window: int = 60,
                      faint: float = 0.03, shared: Optional[dict] = None):
        """Read one photo and find its features (runs in a worker thread).
        Returns a dict, or a string saying why the photo was skipped.
        shared: kept between calls for the same photo that differ in `scope` only, the first with scope 1:
        the features are then found once and only described again."""
        if shared and scope != 1.0 and "rows" in shared:
            return dict(shared["result"], desc=self._root(
                self._describe_again(self._detector(faint), shared["seen"], shared["rows"], scope)))
        affine = self.affine if affine is None else affine
        det = self._detector(faint)                  # one detector per call: thread-safe
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            return f"skipped unreadable image {Path(path).name}"
        mask = None
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            # transparent background (turntable frames, cut-outs): only
            # use features on the object, a few px inside its outline
            mask = img[:, :, 3]
            img = np.ascontiguousarray(img[:, :, :3])
        if img.dtype != np.uint8:
            img = cv2.convertScaleAbs(img, alpha=255.0 / max(1, int(img.max())))
        h, w = img.shape[:2]
        s = min(1.0, (max_side or self.feature_max_side) / max(h, w))
        small = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if np.median(gray) < 60 and not self.local_contrast:    # even_contrast below does this job for every photo
            # dark photo (dim room, black backdrop): lift local contrast so the detector
            # finds the faint texture that's there. Photos in normal light are left as they are.
            gray = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
        fmask = None
        if mask is not None:
            fm = cv2.resize(mask, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST) if s < 1 else mask
            fmask = cv2.erode((fm > 127).astype(np.uint8) * 255, np.ones((9, 9), np.uint8))
        keep = ignore.load_keep(str(path), (gray.shape[1], gray.shape[0]))
        if keep is not None:
            # something you marked to leave out (a person walking past, a logo): no features there
            km = keep.astype(np.uint8) * 255
            fmask = km if fmask is None else cv2.bitwise_and(fmask, km)
        if self.local_contrast:
            gray = self.even_contrast(gray, window=window)
        kps, desc = self._describe(det, gray, fmask, scope)
        share = shared is not None and scope == 1.0 and affine and self.detector_name != "orb"
        seen = [(gray, list(kps or []), np.arange(len(kps or [])))] if share else None
        if affine and self.detector_name != "orb":
            kps, desc = self._affine_features(det, gray, fmask, list(kps or []), desc, scope, seen)
        if desc is not None and len(kps):
            if share:
                _, rows = self._spread(kps, np.arange(len(kps)), gray.shape[1], gray.shape[0], affine, budget)
                kps, desc = [kps[i] for i in rows], desc[rows]
            else:
                kps, desc = self._spread(kps, desc, gray.shape[1], gray.shape[0], affine, budget)
        if desc is None or len(kps) < 50:
            return f"skipped {Path(path).name}: only {0 if kps is None else len(kps)} features"
        if self.detector_name != "orb":
            # RootSIFT: noticeably better matching for the same cost
            desc = self._root(desc)
        pts = np.array([kp.pt for kp in kps], dtype=np.float64) / s
        ix = np.clip(pts[:, 0].round().astype(int), 0, w - 1)
        iy = np.clip(pts[:, 1].round().astype(int), 0, h - 1)
        colors = img[iy, ix][:, ::-1].copy()  # BGR → RGB
        known = self.focal_override or exif_focal_px(path, w, h)
        r = dict(w=w, h=h, pts=pts, desc=desc, colors=colors, known=known)
        if share:
            shared.update(result=r, seen=seen, rows=rows)
        return r

    def _root(self, desc: np.ndarray) -> np.ndarray:
        """RootSIFT, as bytes for big sets."""
        desc = desc / (np.abs(desc).sum(axis=1, keepdims=True) + 1e-7)
        desc = np.sqrt(desc).astype(np.float32)
        if getattr(self, "_compact", False):
            # big set: one byte per number instead of four (0..1 kept in steps of 1/255)
            desc = np.clip(np.rint(desc * 255.0), 0, 255).astype(np.uint8)
        return desc

    @staticmethod
    def _feature_extraction_workers(available_gb: float, cpu_count: int = 6) -> int:
        """Keep concurrent full-resolution feature extraction within a RAM budget."""
        cpus = max(1, int(cpu_count or 1))
        memory_workers = 1 if available_gb < 8.0 else 2 if available_gb < 10.0 else 3
        return max(1, min(6, cpus, memory_workers))

    def extract(self, paths: List[str]) -> Tuple[Dict[int, Camera], List[View]]:
        import os
        from .cpu_threads import WorkerPool as ThreadPoolExecutor
        cameras: Dict[Tuple, Camera] = {}
        views: List[View] = []
        # Photos in parallel (OpenCV releases the GIL); results and progress in order,
        # on this thread. Large captures use a RAM-aware cap: each SIFT worker holds
        # decoded pixels, detector buffers and descriptors at once. Six concurrent
        # extractions can exhaust a 16 GB desktop before matching even starts.
        cpus = max(1, os.cpu_count() or 2)
        workers = max(1, min(6, cpus))
        if len(paths) >= 100:
            from .room import free_gb
            available = free_gb()
            workers = self._feature_extraction_workers(available, cpus)
        results = []
        # The wide-angle retry only redoes the photos the first try left out (and their
        # neighbours); every other photo keeps the features it already has.
        reuse = getattr(self, "_reuse_features", None) or {}
        wide_only = getattr(self, "_wide_only", None)

        store = self._store

        def one(path):
            if path in reuse:
                return reuse[path]
            r = self._features_one(path) if wide_only is None else self._features_one(path, path in wide_only)
            if store is not None and not isinstance(r, str) and r["desc"].flags.writeable:
                r["desc"] = store.put(r["desc"])
            return r
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for n, (path, r) in enumerate(zip(paths, ex.map(one, paths))):
                results.append(r)
                if not isinstance(r, str):
                    self._p(0.15 * (n + 1) / len(paths), f"Features {n + 1}/{len(paths)}: {len(r['pts'])} in {Path(path).name}")
        self._features_of = dict(zip(paths, results))       # kept for a retry to reuse
        self._split_lenses = self._own_lens(results, paths)
        for n, (path, r) in enumerate(zip(paths, results)):
            if isinstance(r, str):
                self._note(r)
                continue
            w, h, known = r["w"], r["h"], r["known"]
            f = known or 1.2 * max(w, h)
            key = (w, h, round(f, 1))
            if key not in cameras:
                cameras[key] = Camera(id=len(cameras) + 1, width=w, height=h, f=float(f), cx=w / 2.0, cy=h / 2.0,
                                      f_prior=float(known) if known else None)
            views.append(View(id=len(views), path=str(path), camera_id=cameras[key].id,
                              keypoints=r["pts"], descriptors=r["desc"], colors=r["colors"]))
        cams = {c.id: c for c in cameras.values()}
        for c in cams.values():
            self._note(f"camera {c.id}: {c.width}×{c.height}, focal {c.f:.0f}px")
        if self.affine and wide_only is not None:
            self._note(f"wide-angle features on for {sum(p in wide_only for p in paths)} of {len(paths)} photos "
                       "(the ones not placed before, and their neighbours)")
        elif self.affine:
            self._note("wide-angle features on (photos far apart): slower matching, many more matches")
        return cams, views

    def _split_cameras(self, cams, views) -> None:
        """Mixed sources: the model is built with one lens per image size (a stable shape),
        then every placed photo gets its own copy of that lens for the final refinement,
        softly anchored to the shared value, so crops and zooms get their own focal."""
        nxt = max(cams) + 1
        for v in views:
            if not v.registered:
                continue
            c = cams[v.camera_id]
            if sum(1 for w in views if w.camera_id == c.id) == 1:
                continue
            cams[nxt] = Camera(id=nxt, width=c.width, height=c.height, f=c.f, cx=c.cx, cy=c.cy,
                               k=c.k, k2=c.k2, f_prior=c.f_prior or c.f)
            v.camera_id = nxt; nxt += 1
        for c in [c for c in cams if not any(w.camera_id == c for w in views)]:
            del cams[c]
        self._note(f"mixed sources: every photo refined with its own lens ({len(cams)} lenses)")

    @staticmethod
    def _shot_of(path) -> Optional[str]:
        """Shot tag of a frame from an edited video ("…_s03_0012.png" → "03")."""
        import re
        m = re.search(r"_s(\d{2})_\d{4}\.", str(path))
        return m.group(1) if m else None

    def _own_lens(self, results, paths=()) -> bool:
        """Should every photo get its own lens? Yes when asked, and in "auto" when the set
        clearly mixes sources: no lens data and three or more different image sizes."""
        if self.per_image_lens in (True, False):
            return bool(self.per_image_lens)
        ok = [r for r in results if not isinstance(r, str)]
        if len(ok) < 3 or self.focal_override:
            return False
        # frames from several shots of an edited video: each shot can be zoomed differently.
        # (Tested: one shared lens per shot settled on wrong zooms; a lens per frame, refined
        # at the end, placed the cameras 2x more accurately.)
        if len({self._shot_of(p_) for p_ in paths} - {None}) >= 2:
            return True
        sizes = {(r["w"], r["h"]) for r in ok}
        no_exif = sum(1 for r in ok if not r["known"]) >= 0.8 * len(ok)
        return no_exif and len(sizes) >= 3

    # -- 3 matching ----------------------------------------------------------
    def _matcher(self):
        if self.detector_name == "orb":
            return cv2.BFMatcher(cv2.NORM_HAMMING)
        return cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=self.flann_checks))

    def _ratio_matches(self, matcher, d1, d2) -> np.ndarray:
        """Lowe ratio test one way, then a mutual-nearest check on the survivors only."""
        fwd = {}
        for m in matcher.knnMatch(d1, d2, k=2):
            if len(m) == 2 and m[0].distance < self.ratio * m[1].distance:
                fwd[m[0].queryIdx] = m[0].trainIdx
        if not fwd:
            return np.zeros((0, 2), dtype=np.int64)
        q = np.fromiter(fwd.keys(), dtype=np.int64)
        t = np.fromiter(fwd.values(), dtype=np.int64)
        back = matcher.knnMatch(d2[t], d1, k=1)
        best = np.array([b[0].trainIdx if b else -1 for b in back], dtype=np.int64)
        keep = best == q
        return np.stack([q[keep], t[keep]], axis=1)

    def _look_alikes(self, views):
        sig = (len(views), tuple(len(v.descriptors) for v in views[:8]))
        if self._look is None or self._look[0] != sig:
            from .pair_select import LookAlikes, global_vectors
            self._look = (sig, LookAlikes(global_vectors([v.descriptors for v in views])))
        return self._look[1]

    def candidate_pairs(self, n: int, views: Optional[List[View]] = None) -> List[Tuple[int, int]]:
        """Exhaustive for small sets; otherwise sequential neighbours + visual retrieval."""
        if self._scale is not None and views is not None and n > 2:
            from .pair_select import PairChooser, exif_meta
            self._p(0.15, f"Finding which of the {n} photos look alike, to choose the pairs to match…")
            self._chooser = PairChooser(self._look_alikes(views), self._scale,
                                        [exif_meta(v.path) for v in views], [self._shot_of(v.path) for v in views])
            return self._chooser.first()
        self._chooser = None
        if views is not None and self._prior_pairs_wanted(n):
            got = self._ordered_pairs(views)
            if got is not None:
                return got
        if n <= self.exhaustive_limit:
            return [(i, j) for i in range(n) for j in range(i + 1, n)]
        pairs = set()
        for i in range(n):
            for d in range(1, self.sequential_window + 1):
                if i + d < n:
                    pairs.add((i, i + d))
        if views is not None:
            self._p(0.15, f"Finding which of the {n} photos look alike, to choose the pairs to match…")
            for i, j in self.retrieval_pairs(views, k=self.retrieval_k):
                pairs.add((min(i, j), max(i, j)))
        return sorted(pairs)

    # Shot-order prior for mid-sized sets. A set shot in order (the photos' order — names, or
    # EXIF time when nearly all have it — agrees with how alike they look, see
    # pair_select.looks_ordered) is matched along the order (offsets 1-8), plus each photo's
    # closest and farthest-in-order look-alikes (revisits, the end of the way round: loop
    # closures), plus further rounds for any photo or group left weakly linked. Exhaustive
    # matching tries all n(n-1)/2 pairs; this tries about 12n. A set whose order means
    # nothing (shuffled, several sessions mixed) keeps the exhaustive / retrieval pairs.
    # ALIGNNER_PRIOR_PAIRS=1 turns it on (any set from 3 photos), "auto" on the instance uses it
    # from prior_pairs_from photos. OFF by default for now: on the 48-photo flyover grid it
    # verified 398 of 402 candidates (overlap much denser than ~12 per photo) and camera centres
    # came out less exact than with every pair (median 0.48% vs 0.39% of scene size). The
    # adaptive budget (PairChooser.denser) brings that back to exactly main's 0.39%/0.61%. Still
    # off: on orbit_gap the median camera-centre error is 0.014% vs 0.011% with every pair
    # (max equal, 0.029%), and peak RAM on orbit48 is ~8% higher.
    prior_pairs = False
    prior_pairs_from = 30

    def _prior_pairs_wanted(self, n: int) -> bool:
        if self._scale is not None or self.detector_name == "orb" or self.diagnostics_dir:
            return False
        on = self.prior_pairs
        env = os.environ.get("ALIGNNER_PRIOR_PAIRS", "").strip().lower()
        if env in ("0", "off", "false", "no"):
            on = False
        elif env in ("1", "on", "true", "yes"):
            on = True
        if on is False:
            return False
        return n >= (3 if on is True else self.prior_pairs_from)

    def _ordered_pairs(self, views: List[View]) -> Optional[List[Tuple[int, int]]]:
        from .pair_select import PairChooser, exif_meta
        from .scale_plan import ScalePlan
        n = len(views)
        plan = ScalePlan(n=n, cores=0, ram_total=0.0, ram_free=0.0)
        if self.sequential_window != 12 and self.sequential_window > 0:
            w = self.sequential_window
            plan.near = tuple(sorted({max(1, round(d * w / 8)) for d in plan.near} | {1, 2}))
        self._p(0.15, f"Checking whether the {n} photos were taken in order…")
        chooser = PairChooser(self._look_alikes(views), plan,
                              [exif_meta(v.path) for v in views], [self._shot_of(v.path) for v in views])
        if not chooser.ordered:
            self._note("photos not in shot order: every pair is a candidate")
            return None
        self._chooser = chooser
        pairs = chooser.first()
        self._note(f"photos taken in order: {len(pairs)} candidate pairs along the way round and to look-alikes "
                   f"(instead of all {n * (n - 1) // 2})")
        return pairs

    retrieval_k = 20
    # Matching indexes (one per photo, about 1.5x its features) are built up front while
    # all of them fit in index_memory (every set up to ~130 photos at 16,000 features, the
    # shoe set's wide-angle retry included); bigger sets build them as the pairs need them
    # and keep only index_memory_kept of the most recent.
    index_memory = 2.0e9
    index_memory_kept = 1.0e9
    # Observations refined together in one bundle adjustment of all cameras (~2-3 KB each
    # while it runs, so about 1.5 GB). Bigger models refine their best-seen points and
    # triangulate the rest again from the refined cameras.
    ba_max_obs = 600_000

    def retrieval_pairs(self, views: List[View], k: int = 20, words: int = 512) -> List[Tuple[int, int]]:
        """
        Bag-of-visual-words image retrieval (TF-IDF, cosine) so photos taken
        out of order, revisits and flyover strips still get matched.
        """
        if self._scale is not None and len(views) > 2:
            look = self._look_alikes(views)
            return [(i, j) for i in range(len(views)) for j in look.nb[i, :k].tolist()]
        rng = np.random.default_rng(0)
        sample = np.concatenate([_as_f32(v.descriptors[rng.choice(len(v.descriptors), min(300, len(v.descriptors)), replace=False)])
                                 for v in views])
        words = int(min(words, max(16, len(sample) // 20)))
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1e-3)
        _, _, centers = cv2.kmeans(sample, words, None, crit, 1, cv2.KMEANS_PP_CENTERS)
        index = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=16))
        hist = np.zeros((len(views), words), np.float32)
        for n, v in enumerate(views):
            ms = index.match(_as_f32(v.descriptors), centers)
            np.add.at(hist[n], [m.trainIdx for m in ms], 1)
        df = (hist > 0).sum(0)
        idf = np.log(len(views) / np.maximum(df, 1))
        tf = hist / np.maximum(hist.sum(1, keepdims=True), 1)
        vec = tf * idf
        vec /= np.linalg.norm(vec, axis=1, keepdims=True) + 1e-12
        sim = vec @ vec.T
        np.fill_diagonal(sim, -1)
        out = []
        for i in range(len(views)):
            for j in np.argsort(-sim[i])[:k]:
                out.append((i, int(j)))
        return out

    def _flann_matches(self, idx_j, d_i, idx_i, d_j, pts_i=None, pts_j=None) -> np.ndarray:
        """Ratio test with a prebuilt FLANN index per photo (built once, reused
        for every pair), then the mutual-nearest check on the survivors.
        With keypoint positions (affine features: one spot is described several
        times), the runner-up must be at a *different* spot, and the mutual
        check accepts any description of the same spot."""
        if pts_i is not None:
            return self._flann_matches_spatial(idx_j, d_i, idx_i, d_j, pts_i, pts_j)
        nn, dd = idx_j.knnSearch(d_i, 2, params=dict(checks=self.flann_checks))
        ok = dd[:, 0] < (self.ratio ** 2) * dd[:, 1]                 # squared L2 distances
        q = np.flatnonzero(ok).astype(np.int64)
        if not len(q):
            return np.zeros((0, 2), dtype=np.int64)
        t = nn[q, 0].astype(np.int64)
        back, _ = idx_i.knnSearch(np.ascontiguousarray(d_j[t]), 1, params=dict(checks=self.flann_checks))
        keep = back[:, 0].astype(np.int64) == q
        return np.stack([q[keep], t[keep]], axis=1)

    def _flann_matches_spatial(self, idx_j, d_i, idx_i, d_j, pts_i, pts_j, k: int = 6, near: float = 4.0,
                               knn=None, ratio: Optional[float] = None) -> np.ndarray:
        # knn: the 8 nearest neighbours already found for guided matching (the first k are used)
        nn, dd = knn if knn is not None else idx_j.knnSearch(d_i, k, params=dict(checks=64))
        nn, dd = nn[:, :k].astype(np.int64), dd[:, :k]
        best = nn[:, 0]
        far = np.linalg.norm(pts_j[nn] - pts_j[best][:, None, :], axis=2) > near        # (n,k)
        far[:, 0] = False
        has = far.any(1)
        second = np.where(has, dd[np.arange(len(dd)), np.argmax(far, axis=1)], np.inf)
        ok = dd[:, 0] < ((ratio or self.ratio) ** 2) * second
        q = np.flatnonzero(ok)
        if not len(q):
            return np.zeros((0, 2), dtype=np.int64)
        t = best[q]
        back, _ = idx_i.knnSearch(np.ascontiguousarray(d_j[t]), 1, params=dict(checks=64))
        keep = np.linalg.norm(pts_i[back[:, 0].astype(np.int64)] - pts_i[q], axis=1) <= near
        m = np.stack([q[keep], t[keep]], axis=1)
        # one match per spot pair
        if len(m):
            key = np.round(np.c_[pts_i[m[:, 0]], pts_j[m[:, 1]]] / 2.0).astype(np.int64)
            _, first = np.unique(key, axis=0, return_index=True)
            m = m[np.sort(first)]
        return m

    def _guided(self, views, g: TwoViewGeometry, index, desc, k: int = 8, px: float = 1.0,
                ratio: float = 0.8, knn_ij=None) -> TwoViewGeometry:
        """Guided matching: once a pair's geometry is known, a feature can only
        match along its epipolar line in the other photo. Among descriptor
        neighbours on that line, the best must still beat the runner-up, but
        look-alikes elsewhere (repeating floors, tiles, fabric) no longer
        count as ambiguity — many more true matches survive."""
        i, j = g.i, g.j
        pi, pj = views[i].keypoints, views[j].keypoints
        try:
            F, _ = cv2.findFundamentalMat(pi[g.matches[:, 0]], pj[g.matches[:, 1]], cv2.FM_LMEDS)
        except cv2.error:
            return g
        if F is None or F.shape != (3, 3):
            return g

        def one_way(idx_b, d_a, pa, pb, Fab, knn=None):
            # wide-angle (affine) matching is the retry for hard photos: it keeps its full search
            checks = 64 if self.affine else self.guided_checks
            nn, dd = knn if knn is not None else idx_b.knnSearch(d_a, k, params=dict(checks=checks))
            nn = nn.astype(np.int64)
            la = np.c_[pa, np.ones(len(pa))] @ Fab.T                    # epipolar lines in b
            la /= np.linalg.norm(la[:, :2], axis=1, keepdims=True) + 1e-12
            pbn = pb[nn]                                                   # (n,k,2)
            dist = np.abs(la[:, None, 0] * pbn[..., 0] + la[:, None, 1] * pbn[..., 1] + la[:, None, 2])
            on = dist < px
            dd = np.where(on, dd, np.inf)
            o = np.argsort(dd, axis=1)
            best = o[:, 0]; second = o[:, 1]
            r = np.arange(len(nn))
            d1, d2 = dd[r, best], dd[r, second]
            # runner-up on the line at the same spot (affine duplicates) doesn't count
            same = np.linalg.norm(pbn[r, best] - pbn[r, second], axis=1) < 3.0
            d2 = np.where(same, np.inf, d2)
            ok = np.isfinite(d1) & (d1 < (ratio ** 2) * d2)
            return np.where(ok, nn[r, best], -1)

        ab = one_way(index[j], desc[i], pi, pj, F, knn=knn_ij)
        ba = one_way(index[i], desc[j], pj, pi, F.T)
        a = np.nonzero(ab >= 0)[0]
        b = ab[a]
        mutual = ba[b] == a
        if self.affine:                                                    # same spot, other description
            mutual |= np.linalg.norm(pi[np.maximum(ba[b], 0)] - pi[a], axis=1) < 3.0
        new = np.stack([a[mutual], b[mutual]], 1)
        allm = np.unique(np.vstack([g.matches, new]), axis=0)
        # one partner per feature on each side (keep the original matches first)
        _, fi = np.unique(allm[:, 0], return_index=True); allm = allm[np.sort(fi)]
        _, fj = np.unique(allm[:, 1], return_index=True); allm = allm[np.sort(fj)]
        if len(allm) <= len(g.matches):
            return g
        return TwoViewGeometry(i, j, allm, len(allm), g.h_ratio, g.R, g.R_alt)

    def _verify_pair(self, cameras, views, i, j, m) -> Optional[TwoViewGeometry]:
        """Check one pair's matches against two-view geometry. A pair OpenCV can't solve
        (e.g. two identical frames, or all matches on one line: the 5-point solver then
        stops with "solvePoly" in OpenCV 5) is left out, it never stops the whole run."""
        try:
            return self._verify_pair_cv(cameras, views, i, j, m)
        except cv2.error:
            return None

    def _verify_pair_cv(self, cameras, views, i, j, m) -> Optional[TwoViewGeometry]:
        vi, vj = views[i], views[j]
        if len(m) < self.min_inliers:
            return None
        p1, p2 = vi.keypoints[m[:, 0]], vj.keypoints[m[:, 1]]
        ci, cj = cameras[vi.camera_id], cameras[vj.camera_id]
        # A date stamp, watermark or screen edge burned into every photo stays at the same
        # spot while everything else moves: those matches say nothing about the cameras
        # (and let look-alike pairs pass), so they go.
        d = np.linalg.norm(p1 - p2, axis=1)
        w = float(max(ci.width, cj.width))
        if np.median(d) > 0.1 * w:
            moving = d >= 0.012 * w
            if moving.sum() < self.min_inliers:
                return None
            m, p1, p2 = m[moving], p1[moving], p2[moving]
        F, mask = cv2.findFundamentalMat(p1, p2, cv2.USAC_MAGSAC, 1.5, 0.9999, 10000)
        if F is None or mask is None or F.shape != (3, 3):
            return None
        keep = mask.ravel().astype(bool)
        if keep.sum() < self.min_inliers:
            return None
        m, p1, p2 = m[keep], p1[keep], p2[keep]
        n1, n2 = undistort_points(ci, p1), undistort_points(cj, p2)
        thr = 2.0 / ((ci.f + cj.f) / 2)
        if self._degenerate(n1, n2, thr):
            return None
        E, emask = cv2.findEssentialMat(n1, n2, np.eye(3), cv2.RANSAC, 0.9999, thr)
        if E is None or emask is None or E.shape != (3, 3):
            return None
        ekeep = emask.ravel().astype(bool)
        ne = int(ekeep.sum())
        if ne < self.min_inliers:
            return None
        if self._one_patch(p1[ekeep], p2[ekeep], ci, cj):
            return None
        H, hmask = cv2.findHomography(p1[ekeep], p2[ekeep], cv2.RANSAC, 4.0)
        hr = float(hmask.sum()) / ne if hmask is not None else 1.0
        R, R_alt = None, None
        try:
            _, R, _, _ = cv2.recoverPose(E, n1[ekeep], n2[ekeep], np.eye(3))
            if hr >= 0.8:
                # mostly one flat surface: the rotation from E can be the wrong one of two,
                # so the homography's solutions are kept as well
                Hn, _ = cv2.findHomography(n1[ekeep], n2[ekeep], cv2.RANSAC, thr * 2)
                if Hn is not None:
                    R_alt = list(cv2.decomposeHomographyMat(Hn, np.eye(3))[1])
        except cv2.error:
            pass
        return TwoViewGeometry(i, j, m[ekeep], ne, hr, R, R_alt)

    def _one_patch(self, p1: np.ndarray, p2: np.ndarray, ci: Camera, cj: Camera, grid: int = 12) -> bool:
        """Most matches on one small patch and only a handful elsewhere: typically one wheel
        matched to another wheel (the same rim on all four), or one badge to another. A small
        patch can't tell where the cameras are, so the rest of the photo has to agree."""
        def blob(p, cam):
            gx = np.clip((p[:, 0] / cam.width * grid).astype(int), 0, grid - 1)
            gy = np.clip((p[:, 1] / cam.height * grid).astype(int), 0, grid - 1)
            M = np.zeros((grid + 2, grid + 2))
            np.add.at(M, (gy + 1, gx + 1), 1)
            c = np.cumsum(np.cumsum(M, 0), 1)
            c = np.pad(c, ((1, 0), (1, 0)))
            s = c[3:, 3:] - c[:-3, 3:] - c[3:, :-3] + c[:-3, :-3]      # every 3x3 block of cells
            return float(s.max())
        n = len(p1)
        top = max(blob(p1, ci), blob(p2, cj))
        return top > 0.6 * n and n - top < max(15, self.min_inliers // 2)

    @staticmethod
    def _degenerate(n1: np.ndarray, n2: np.ndarray, thr: float) -> bool:
        """Matches the essential-matrix solver can't use: nothing moved between the two
        photos (the same frame twice), or all points lie on one line in either photo."""
        if np.median(np.linalg.norm(n1 - n2, axis=1)) < 0.25 * thr:
            return True
        for n in (n1, n2):
            sv = np.linalg.svd(n - n.mean(axis=0), compute_uv=False)
            if sv[0] <= 0 or sv[-1] / sv[0] < 1e-3:
                return True
        return False

    def match(self, cameras: Dict[int, Camera], views: List[View]) -> List[TwoViewGeometry]:
        cand = self.candidate_pairs(len(views), views)
        out: List[TwoViewGeometry] = []
        if self.detector_name == "orb":
            matcher = self._matcher()
            for k, (i, j) in enumerate(cand):
                try:
                    mm = self._ratio_matches(matcher, views[i].descriptors, views[j].descriptors)
                except cv2.error:
                    continue
                g = self._verify_pair(cameras, views, i, j, mm)
                if g is not None:
                    out.append(g)
        else:
            # one FLANN index per photo, pairs matched in parallel (OpenCV releases the GIL)
            import os
            from .cpu_threads import WorkerPool as ThreadPoolExecutor
            used = sorted({k for pair in cand for k in pair})
            if self._scale is not None:
                used = list(range(len(views)))
            per_index = 1.5 * sum(len(views[k].descriptors) * 128 * 4 for k in used) / max(1, len(used))
            lazy = per_index * len(used) > self.index_memory or self._store is not None
            if lazy:
                # big set: indexes built as the pairs need them, only the recent ones kept
                entry = _IndexCache({k: views[k].descriptors for k in used},
                                    max(32, int(self.index_memory_kept // max(1.0, per_index + per_index / 1.5))))
                self._note(f"{len(used)} photos: matching indexes built as needed, at most {entry.keep} held "
                           f"(all at once would take {per_index * len(used) / 1e9:.1f} GB)")
            else:
                self._p(0.15, f"Matching {len(cand)} pairs of photos…")
                desc = {k: _as_f32(views[k].descriptors) for k in used}
                cv2.setRNGSeed(0)
                index = {k: cv2.flann_Index(desc[k], dict(algorithm=1, trees=4)) for k in used}
                entry = {k: (index[k], desc[k]) for k in used}
            self._p(0.15, f"Matching 0/{len(cand)} pairs")

            def work(pair):
                try:
                    return work_cv(pair)
                except cv2.error:
                    return None                  # one pair OpenCV can't handle is left out

            def work_cv(pair):
                i, j = pair
                # the two indexes first (building one draws random numbers), then the pair's seed
                (ix_i, desc_i), (ix_j, desc_j) = entry[i], entry[j]
                ix, desc = {i: ix_i, j: ix_j}, {i: desc_i, j: desc_j}
                # each pair gets its own seed, so the result doesn't depend on which
                # worker thread (and what it ran before) picks the pair up
                cv2.setRNGSeed(1 + i * 100003 + j)
                knn = None
                if self.affine:
                    # one neighbour search from photo i into photo j serves both the first matching
                    # and the guided matching after it (it was searched twice, the slowest part)
                    knn = ix[j].knnSearch(desc[i], 8, params=dict(checks=64))
                    mm = self._flann_matches_spatial(ix[j], desc[i], ix[i], desc[j], views[i].keypoints,
                                                     views[j].keypoints, knn=knn)
                else:
                    mm = self._flann_matches(ix[j], desc[i], ix[i], desc[j])
                g = self._verify_pair(cameras, views, i, j, mm)
                if g is not None and self.guided and not defer:
                    try:
                        g = self._guided(views, g, ix, desc, knn_ij=knn)
                    except cv2.error:
                        pass                     # keep the pair as verified, without extra matches
                return g

            defer = self._scale is not None and self._chooser is not None and not self.affine
            workers = max(1, min(8, (os.cpu_count() or 2)))
            # progress is reported here, on the calling thread: UIs such as
            # Streamlit can only be updated from the thread that runs the app
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for k, g in enumerate(ex.map(work, cand), start=1):
                    if g is not None:
                        out.append(g)
                    if k % 8 == 0 or k == len(cand):
                        self._p(0.15 + 0.35 * k / len(cand), f"Matching {k}/{len(cand)} pairs")
                if self._chooser is not None:
                    cand = list(cand)
                    rounds = self._scale.extra_rounds if self._scale is not None else self._chooser.plan.extra_rounds
                    for rnd in range(rounds):
                        extra = self._chooser.more({(g.i, g.j): g.inliers for g in out}, rnd)
                        if not extra:
                            break
                        self._p(0.5, f"Looking further for weakly linked photos: {len(extra)} more pairs")
                        got = [g for g in ex.map(work, extra) if g is not None]
                        out += got
                        cand += extra
                        self._note(f"weakly linked photos: {len(got)} of {len(extra)} extra pairs verified")
                    ch = self._chooser
                    if self._scale is None and ch.ordered and len(out) >= ch.dense_rate * len(cand):
                        # nearly every candidate verified: overlap is denser than the budget
                        for rnd in range(ch.dense_rounds):
                            extra = ch.denser(rnd)
                            if not extra:
                                break
                            self._p(0.5, f"Photos overlap a lot: trying {len(extra)} more pairs")
                            got = [g for g in ex.map(work, extra) if g is not None]
                            out += got
                            cand += extra
                            self._note(f"dense overlap: {len(got)} of {len(extra)} more pairs verified")
                            if len(got) < ch.keep_rate * len(extra):
                                break
                    out.sort(key=lambda g: (g.i, g.j))
                    if self.guided and defer:
                        from .pair_select import needs_guidance
                        at = {(g.i, g.j): n for n, g in enumerate(out)}
                        todo = needs_guidance({(g.i, g.j): g.inliers for g in out}, [len(v.keypoints) for v in views])

                        def guide(pair):
                            (i, j), g = pair, out[at[pair]]
                            try:
                                (a, da), (b, db) = entry[i], entry[j]
                                return self._guided(views, g, {i: a, j: b}, {i: da, j: db})
                            except cv2.error:
                                return g
                        self._p(0.5, f"Guided matching on {len(todo)} of {len(out)} pairs")
                        for pair, g in zip(todo, list(ex.map(guide, todo))):
                            out[at[pair]] = g
                        self._note(f"guided matching on {len(todo)} of {len(out)} pairs (the others were rich already)")
                    if self._store is not None:
                        for g in out:
                            g.matches = self._store.put(g.matches)
        self._note(f"{len(out)} of {len(cand)} candidate pairs verified")
        self._verified = list(out)               # before the loop check: read again if the lens moves
        if self.loop_check:
            out = self._loop_check(out, cameras, views)
        return out

    def _loop_check(self, pairs: List[TwoViewGeometry], cams=None, views=None,
                    max_deg: float = 25.0) -> List[TwoViewGeometry]:
        """Leave out pairs that disagree with the way round through the strongest pairs.

        Look-alike parts (the four wheels of a car, paving bricks, rows of windows, the
        mirror-image left and right side of a car) can give two photos from opposite sides
        hundreds of matches. Each such pair looks fine on its own, but its rotation doesn't
        fit the chain of strong pairs between the same two photos (photo 1 → 2 → 3 … all the
        way round). The strongest pairs (most matches) form a spanning tree; every other
        pair has to agree with the rotation the tree gives between its two photos.

        A pair whose matches all lie on one flat surface (a floor, a wall, the side of a box)
        can fit more than one rotation. Such a pair takes the reading that the routes through
        a third photo agree with, and outside the tree it passes when any of its readings fits.

        The rotations depend on the lens guess, and a guess that is far off bends every turn
        a little, which adds up all the way round. When many pairs disagree, the check is
        tried again with other lens guesses, and one that makes clearly more pairs agree wins."""
        rot = {(g.i, g.j): g for g in pairs if g.R is not None}
        if len(rot) < 3:
            return pairs
        cands = {k: [g.R] + list(g.R_alt or []) for k, g in rot.items()}
        # drift-scaled limit (src/loop_drift.py): ALIGNNER_LOOP_DRIFT=0 goes back to one fixed limit
        drift_on = os.environ.get("ALIGNNER_LOOP_DRIFT", "1").strip().lower() not in ("0", "off", "no", "false")
        info: dict = {}
        bad, n_ok, n_all = self._loop_bad(rot, cands, max_deg, {} if drift_on else None, info)
        if views is not None and n_all >= 8 and n_ok < 0.9 * n_all:
            # the noise is read once, from the first lens guess, so every guess faces the same limits
            fixed = {"s": info["s"]} if drift_on and "s" in info else None if not drift_on else {}
            best = (n_ok, bad, info)
            for scale in (0.5, 0.6, 0.7, 0.8, 0.9, 1.15, 1.3, 1.5, 1.8):
                c2 = self._rotations_at(cams, views, rot, scale)
                i2: dict = {"triangles": info.get("triangles", 0)}
                b2, ok2, _ = self._loop_bad(rot, c2, max_deg, fixed, i2)
                if ok2 > best[0]:
                    best = (ok2, b2, i2)
            if best[0] >= n_ok + max(5, 0.2 * n_all):
                bad, info = best[1], best[2]
        keep = [g for g in pairs if (g.i, g.j) not in bad]
        self.loop_confidence = info.get("pairs", {})
        if info.get("pairs"):
            self._loop_drift_note(info, bad, max_deg)
        if bad:
            self._note(f"left out {len(bad)} pair(s) that disagree with the way round "
                       f"(look-alike parts such as wheels, bricks or windows)")
        return keep

    def _loop_drift_note(self, info, bad, max_deg):
        """One line for the log: the noise read from the set, the limits it gave, and how
        the drift-scaled limit decided differently from the fixed one."""
        rows = info["pairs"]
        lims = [r["limit"] for r in rows.values()]
        kept = [r for k, r in rows.items() if k not in bad]
        longer = sum(1 for r in kept if r["deg"] > max_deg)
        tighter = sum(1 for k, r in rows.items() if k in bad and r["deg"] <= max_deg)
        low = min((r["conf"] for r in kept), default=1.0)
        s = info.get("s", float("nan"))
        from .loop_drift import SIGMA_TRUST
        bent = f" (turns look bent, e.g. lens guess; held at {max_deg:g} deg max)" if s > SIGMA_TRUST else ""
        how = (f"rotation noise per pair {s:.3f} deg from {info.get('triangles', 0)} triangles{bent}"
               if s == s else f"too few triangles ({info.get('triangles', 0)}) to read the noise, fixed {max_deg:g} deg")
        self._note(f"loop check: {how}; limits {min(lims):.1f}-{max(lims):.1f} deg over {len(rows)} pairs; "
                   f"lowest kept confidence {low:.3g}; {longer} long-loop pair(s) kept past {max_deg:g} deg, "
                   f"{tighter} short-path pair(s) left out under it")

    @staticmethod
    def _rotations_at(cams, views, rot, scale):
        """Each pair's rotation readings again, as if every focal length were scale× the guess.
        The pairs are read side by side (OpenCV lets several run at once), each with its own seed."""
        def one(k):
            g = rot[k]
            ci, cj = cams[views[g.i].camera_id], cams[views[g.j].camera_id]
            n1 = undistort_points(ci, views[g.i].keypoints[g.matches[:, 0]]) / scale
            n2 = undistort_points(cj, views[g.j].keypoints[g.matches[:, 1]]) / scale
            thr = 2.0 / ((ci.f + cj.f) / 2 * scale)
            cv2.setRNGSeed(1 + g.i * 100003 + g.j)
            try:
                E, m = cv2.findEssentialMat(n1, n2, np.eye(3), cv2.RANSAC, 0.999, thr)
                if E is None:
                    return None
                _, R, _, _ = cv2.recoverPose(E[:3], n1, n2, np.eye(3), mask=m)
                found = [R]
                if g.R_alt is not None:
                    Hn, _ = cv2.findHomography(n1, n2, cv2.RANSAC, thr * 2)
                    if Hn is not None:
                        found += list(cv2.decomposeHomographyMat(Hn, np.eye(3))[1])
                return found
            except cv2.error:
                return None

        keys = list(rot)
        with ThreadPoolExecutor(max_workers=max(1, min(8, os.cpu_count() or 2))) as ex:
            return {k: r for k, r in zip(keys, ex.map(one, keys)) if r is not None}

    @staticmethod
    def _loop_bad(rot, cands, max_deg, drift=None, info=None):
        """Pairs that disagree with the spanning tree, how many agree, and how many were checked.

        drift None: one fixed limit, max_deg. drift a dict: each pair's limit grows with the
        tree path between its photos and the rotation noise per pair (drift["s"], read from the
        triangles when missing); see src/loop_drift.py. info (a dict) gets the noise and, per
        checked pair, its disagreement, cycle length, limit and confidence."""
        import heapq

        def deg(R):
            return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))

        stacks: Dict[Tuple[int, int], np.ndarray] = {}

        def readings(a, b):                     # rotations from photo a to photo b, stacked
            got = stacks.get((a, b))
            if got is None:
                if (a, b) in cands:
                    got = np.array(cands[(a, b)], np.float64).reshape(-1, 3, 3)
                else:
                    got = np.array([R.T for R in cands.get((b, a), [])], np.float64).reshape(-1, 3, 3)
                stacks[(a, b)] = got
            return got

        def agree(Rs, Vs):
            """(len(Rs), len(Vs)): whether each two rotations are within max_deg. The trace of
            R @ V.T is the sum of R * V; right on the limit the one-by-one sum decides."""
            tr = Rs.reshape(-1, 9) @ Vs.reshape(-1, 9).T
            d = np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))
            ok = d <= max_deg
            for x, y in zip(*np.nonzero(np.abs(d - max_deg) < 1e-6)):
                ok[x, y] = deg(Rs[x] @ Vs[y].T) <= max_deg
            return ok

        nbr: Dict[int, set] = {}
        for i, j in cands:
            nbr.setdefault(i, set()).add(j)
            nbr.setdefault(j, set()).add(i)
        choice = {k: 0 for k in cands}
        for (a, b), cs in cands.items():        # flat pairs: the reading the routes via a third photo agree with
            if len(cs) < 2:
                continue
            votes = [0] * len(cs)
            via, owner = [], []
            for n, c in enumerate(nbr[a] & nbr[b]):
                r1, r2 = readings(a, c), readings(c, b)
                if not len(r1) or not len(r2):
                    raise ValueError("min() arg is an empty sequence")
                via.append((r2[None] @ r1[:, None]).reshape(-1, 3, 3))
                owner.append(np.full(len(via[-1]), n))
            if via:
                ok = agree(readings(a, b), np.concatenate(via))
                owner = np.concatenate(owner)
                # one vote per third photo when any route through it agrees
                votes = [len(np.unique(owner[row])) for row in ok]
            choice[(a, b)] = max(range(len(cs)), key=lambda x: (votes[x], x == 0))
        adj: Dict[int, list] = {}
        for (i, j) in cands:
            w = rot[(i, j)].inliers
            adj.setdefault(i, []).append((w, i, j))
            adj.setdefault(j, []).append((w, j, i))
        world: Dict[int, np.ndarray] = {}
        comp: Dict[int, int] = {}
        parent: Dict[int, int] = {}
        depth: Dict[int, int] = {}
        tree = set()
        for root in sorted(adj, key=lambda k: -max(w for w, _, _ in adj[k])):
            if root in comp:
                continue
            comp[root], world[root], depth[root] = root, np.eye(3), 0
            heap = [(-w, a, b) for w, a, b in adj[root]]
            heapq.heapify(heap)
            while heap:
                _, a, b = heapq.heappop(heap)
                if b in comp:
                    continue
                k = (a, b) if (a, b) in cands else (b, a)
                R = cands[k][choice[k]]
                world[b] = (R if k == (a, b) else R.T) @ world[a]
                comp[b] = root
                parent[b], depth[b] = a, depth[a] + 1
                tree.add(k)
                for w2, a2, b2 in adj[b]:
                    if b2 not in comp:
                        heapq.heappush(heap, (-w2, a2, b2))
        bad, n_ok = set(), 0
        keys = [k for k in cands if k not in tree and comp[k[0]] == comp[k[1]]]
        n_all = len(keys)
        if keys:
            want = np.array([world[k[1]] for k in keys]) @ np.array([world[k[0]].T for k in keys])
            cnt = np.array([len(cands[k]) for k in keys])
            if not cnt.all():
                raise ValueError("min() arg is an empty sequence")
            Rs = np.concatenate([readings(*k) for k in keys])
            owner = np.repeat(np.arange(n_all), cnt)
            tr = np.einsum("nij,nij->n", Rs, want[owner])
            d = np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))
            lim = np.full(n_all, float(max_deg))
            if drift is not None:
                from . import loop_drift as LD
                s = drift.get("s")
                if s is None:
                    s, ntri = LD.pair_noise({k: cands[k][choice[k]] for k in cands})
                    if info is not None:
                        info["triangles"] = ntri
                L = LD.tree_hops(parent, depth, keys) + 1
                if s == s:                                          # not NaN: the noise was read
                    lim = LD.limits(L, s, max_deg)
                if info is not None:
                    info["s"] = s
            lo = lim[owner]
            over = d > lo
            for x in np.flatnonzero(np.abs(d - lo) < 1e-6).tolist():
                over[x] = deg(Rs[x] @ want[owner[x]].T) > lo[x]
            # as min(): a NaN in front stays in front, and NaN > max_deg is False
            first = np.cumsum(cnt) - cnt
            if drift is not None and info is not None:
                dmin = np.fmin.reduceat(d, first)
                conf = LD.confidence(dmin, L, s) if s == s else np.full(n_all, np.nan)
                info["pairs"] = {keys[x]: {"deg": float(dmin[x]), "cycle": int(L[x]), "limit": float(lim[x]),
                                           "conf": float(conf[x])} for x in range(n_all)}
            all_over = np.logical_and.reduceat(over, first) & ~np.isnan(d[first])
            bad = {keys[x] for x in np.flatnonzero(all_over).tolist()}
            n_ok = n_all - len(bad)
        return bad, n_ok, n_all

    # -- 4 tracks ------------------------------------------------------------
    @staticmethod
    def build_tracks(views: List[View], pairs: List[TwoViewGeometry], diagnostics=None) -> List[Track]:
        """Build conflict-aware feature tracks.

        A track may contain at most one keypoint from each image.
        Conflicting unions are rejected without discarding valid tracks.
        """
        offsets = np.cumsum([0] + [len(v.keypoints) for v in views])
        total = int(offsets[-1])

        parent = np.arange(total, dtype=np.int64)
        sizes = np.ones(total, dtype=np.int64)
        observations: Dict[int, Dict[int, int]] = {}

        accepted_merges = 0
        rejected_conflicting_merges = 0
        redundant_connections = 0

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = int(parent[x])
            return x

        for pair_index, pair in enumerate(pairs):
            i, j = int(pair.i), int(pair.j)

            if i == j or i < 0 or j < 0 or i >= len(views) or j >= len(views):
                continue

            for match in pair.matches:
                a, b = int(match[0]), int(match[1])

                if (
                    a < 0 or b < 0
                    or a >= len(views[i].keypoints)
                    or b >= len(views[j].keypoints)
                ):
                    continue

                ga = int(offsets[i] + a)
                gb = int(offsets[j] + b)
                ra, rb = find(ga), find(gb)

                if ra == rb:
                    redundant_connections += 1
                    if diagnostics is not None:
                        diagnostics.pair_edge_event(pair_index, pair, 'redundant', int(sizes[ra]), int(sizes[rb]))
                    continue

                obs_a = observations.get(ra, {i: a})
                obs_b = observations.get(rb, {j: b})

                conflict = any(
                    view_id in obs_b and obs_b[view_id] != kp
                    for view_id, kp in obs_a.items()
                )

                if conflict:
                    rejected_conflicting_merges += 1
                    if diagnostics is not None:
                        conflicts = [
                            {
                                "view_id": int(view_id),
                                "keypoint_a": int(kp),
                                "keypoint_b": int(obs_b[view_id]),
                            }
                            for view_id, kp in obs_a.items()
                            if view_id in obs_b and obs_b[view_id] != kp
                        ]
                        diagnostics.pair_edge_event(pair_index, pair, 'rejected_conflict', int(sizes[ra]), int(sizes[rb]))
                        diagnostics.rejected_merge(
                            pair=pair, pair_index=pair_index,
                            view_i=i, view_j=j, keypoint_i=a, keypoint_j=b,
                            root_a=int(ra), root_b=int(rb),
                            size_a=int(sizes[ra]), size_b=int(sizes[rb]),
                            obs_a=obs_a, obs_b=obs_b, conflicts=conflicts,
                        )
                    continue

                root_a_before = int(ra)
                root_b_before = int(rb)
                size_a_before = int(sizes[ra])
                size_b_before = int(sizes[rb])
                if sizes[ra] < sizes[rb]:
                    ra, rb = rb, ra
                    obs_a, obs_b = obs_b, obs_a

                root_after = int(ra)
                absorbed_root = int(rb)
                parent[rb] = ra
                sizes[ra] += sizes[rb]

                merged = dict(obs_a)
                merged.update(obs_b)
                observations[ra] = merged
                observations.pop(rb, None)

                accepted_merges += 1
                if diagnostics is not None:
                    diagnostics.accepted_merge(
                        pair=pair,
                        pair_index=pair_index,
                        view_i=i,
                        view_j=j,
                        keypoint_i=a,
                        keypoint_j=b,
                        global_a=ga,
                        global_b=gb,
                        root_a_before=root_a_before,
                        root_b_before=root_b_before,
                        size_a_before=size_a_before,
                        size_b_before=size_b_before,
                        root_after=root_after,
                        absorbed_root=absorbed_root,
                        size_after=int(sizes[ra]),
                        observations_after=len(merged),
                    )
                if diagnostics is not None:
                    diagnostics.pair_edge_event(pair_index, pair, 'accepted', int(sizes[ra]), int(sizes[rb]))

        tracks = []
        for root, obs in observations.items():
            if find(root) == root and len(obs) >= 2:
                tracks.append(Track(obs=dict(sorted(obs.items()))))

        tracks.sort(key=lambda track: tuple(track.obs.items()))

        IncrementalSfM._last_track_build_stats = {
            "accepted_merges": accepted_merges,
            "rejected_conflicting_merges": rejected_conflicting_merges,
            "redundant_connections": redundant_connections,
            "retained_tracks": len(tracks),
            "retained_observations": sum(len(t.obs) for t in tracks),
        }

        if diagnostics is not None:
            diagnostics.track_build_summary(IncrementalSfM._last_track_build_stats)
        return tracks

    # -- 5 initial pair --------------------------------------------------------
    def initialize(self, cams, views, pairs, tracks) -> bool:
        self._ba_stage = "initialization"
        ranked = sorted(pairs, key=lambda p: p.inliers * (1.0 - min(0.95, p.h_ratio)), reverse=True)
        start_in = getattr(self, "_start_in", None)
        if start_in:
            # the retry starts where the first try did (the photos it placed), not on a
            # side group the wide-angle features made strong, from which the rest can't be reached
            inside = [p for p in ranked if views[p.i].path in start_in and views[p.j].path in start_in]
            ids = {id(p) for p in inside}
            ranked = inside + [p for p in ranked if id(p) not in ids]
        for p in ranked[:30]:
            vi, vj = views[p.i], views[p.j]
            ci, cj = cams[vi.camera_id], cams[vj.camera_id]
            n1 = undistort_points(ci, vi.keypoints[p.matches[:, 0]])
            n2 = undistort_points(cj, vj.keypoints[p.matches[:, 1]])
            try:
                E, mask = cv2.findEssentialMat(n1, n2, np.eye(3), cv2.RANSAC, 0.9999, 1.5 / ci.f)
                if E is None or E.shape != (3, 3):
                    continue
                good, R, t, pmask = cv2.recoverPose(E, n1, n2, np.eye(3), mask=mask)
            except cv2.error:
                continue                         # a pair OpenCV can't solve: try the next one
            if good < self.min_inliers:
                continue
            vi.rvec, vi.tvec = np.zeros(3), np.zeros(3)
            vj.rvec, vj.tvec = cv2.Rodrigues(R)[0].reshape(3), t.reshape(3)
            n_pts = self.triangulate(cams, views, tracks)
            angle = self._median_angle(views, tracks)
            if n_pts >= max(50, self.min_inliers) and angle > math.radians(2.0):
                self._note(f"initial pair {Path(vi.path).name} ↔ {Path(vj.path).name}: "
                           f"{n_pts} points, median angle {math.degrees(angle):.1f}°")
                self._gauge = (vi.id, vj.id)
                self.bundle_adjust(cams, views, tracks, refine_intrinsics=False)
                return True
            # reject and try the next candidate
            vi.rvec = vi.tvec = vj.rvec = vj.tvec = None
            for t_ in tracks:
                t_.xyz = None
        return False

    def start_from(self, cams, views, tracks, i: int, j: int) -> bool:
        """Start a model from two given photos, if their matches give solid 3D points."""
        vi, vj = views[i], views[j]
        ci, cj = cams[vi.camera_id], cams[vj.camera_id]
        both = [(t.obs[i], t.obs[j]) for t in tracks if i in t.obs and j in t.obs]
        if len(both) < 20:
            return False
        k = np.array(both)
        n1, n2 = undistort_points(ci, vi.keypoints[k[:, 0]]), undistort_points(cj, vj.keypoints[k[:, 1]])
        try:
            cv2.setRNGSeed(1 + i)
            E, mask = cv2.findEssentialMat(n1, n2, np.eye(3), cv2.RANSAC, 0.9999, 3.0 / ci.f)
            if E is None or E.shape != (3, 3):
                return False
            good, R, t, _ = cv2.recoverPose(E, n1, n2, np.eye(3), mask=mask)
        except cv2.error:
            return False
        if good < 20:
            return False
        vi.rvec, vi.tvec = np.zeros(3), np.zeros(3)
        vj.rvec, vj.tvec = cv2.Rodrigues(R)[0].reshape(3), t.reshape(3)
        if self.triangulate(cams, views, tracks) < 20 or self._median_angle(views, tracks) < math.radians(1.5):
            vi.rvec = vi.tvec = vj.rvec = vj.tvec = None
            for t_ in tracks:
                t_.xyz = None
            return False
        self._gauge = (i, j)
        self.bundle_adjust(cams, views, tracks, refine_intrinsics=False)
        return True

    def _partial_fit(self, cams, views, pairs, tracks, max_views: int) -> Tuple[int, float, Dict[int, float]]:
        self._ba_stage = "partial_fit"
        """Initialise and register up to `max_views` photos, then refine with
        free intrinsics. Returns (registered, median reprojection px, focal per camera)."""
        if not self.initialize(cams, views, pairs, tracks):
            return 0, float("inf"), {}
        def steps():
            while len([v for v in views if v.registered]) < max_views:
                vid = self.register_next(cams, views, tracks)
                if vid is None:
                    break
                self.triangulate(cams, views, tracks)
                self.bundle_adjust(cams, views, tracks, refine_intrinsics=False, max_nfev=15)
        self._indexed(views, tracks, steps)
        for _ in range(2):
            self.bundle_adjust(cams, views, tracks, max_nfev=40)
            self.triangulate(cams, views, tracks)
        per_view: Dict[int, Tuple[List[np.ndarray], List[int]]] = {}
        for t in tracks:
            if t.xyz is None:
                continue
            for vid, kp in t.obs.items():
                if views[vid].registered:
                    xs, ks = per_view.setdefault(vid, ([], []))
                    xs.append(t.xyz); ks.append(kp)
        errs = []
        for vid, (xs, ks) in per_view.items():          # one projection per photo
            v = views[vid]
            px = project(cams[v.camera_id], v.rvec, v.tvec, np.asarray(xs))[0]
            errs.append(np.linalg.norm(px - v.keypoints[ks], axis=1))
        errs = np.concatenate(errs) if errs else []
        nreg = len([v for v in views if v.registered])
        return nreg, (float(np.median(errs)) if len(errs) else float("inf")), {c: cams[c].f for c in cams}

    def _sweep_focal(self, cams, views, pairs, tracks, factors=(0.55, 0.7, 0.85, 1.0, 1.2, 1.45)) -> None:
        """No focal from EXIF or the user (typical for video): with few, widely
        spaced views, bundle adjustment started from a wrong focal settles in a
        wrong shape. Try several starting focals on a small partial model and
        keep the one whose refined model fits the photos best."""
        start = {c: (cam.f, cam.k, cam.k2) for c, cam in cams.items()}
        sub = min(len(views), 8)
        if self._diagnostics is not None:
            results = self._sweep_focal_in_turn(cams, views, pairs, tracks, factors, sub)
        else:
            # Every starting focal is tried on its own copy of the cameras, photos and points, all at
            # once (one worker each): the tries don't depend on each other.
            def one(n_fac):
                n, fac = n_fac
                worker = copy.copy(self)
                worker._progress, worker._diagnostics, worker._gauge, worker.log = None, None, None, []
                worker._pnp_tried = {}
                cs = {c: replace(cam, f=fac * max(cam.width, cam.height), k=0.0, k2=0.0) for c, cam in cams.items()}
                vs = [replace(v, rvec=None, tvec=None) for v in views]
                ts = [Track(obs=t.obs) for t in tracks]
                cv2.setRNGSeed(1 + n)                      # each try the same every run, whichever worker
                try:
                    return worker._partial_fit(cs, vs, pairs, ts, sub)
                except Exception:
                    return 0, float("inf"), {}

            results = []
            self._p(0.5, f"Finding the lens: trying {len(factors)} focal lengths…")
            with ThreadPoolExecutor(max_workers=max(1, min(len(factors), os.cpu_count() or 2))) as ex:
                for n, (fac, (nreg, err, fs)) in enumerate(zip(factors, ex.map(one, enumerate(factors))), start=1):
                    results.append((nreg, err, fac, fs))
                    self._p(0.5, f"Finding the lens: {n} of {len(factors)} focal lengths tried")
        best = self._best_lens(results)
        if best[0] < 2 or not best[3]:
            for c, cam in cams.items():
                cam.f, cam.k, cam.k2 = start[c]
            return
        for c, cam in cams.items():
            cam.f, cam.k, cam.k2 = best[3][c], 0.0, 0.0
        self._note("focal search: " + ", ".join(f"{r[2]:.2f}→{r[1]:.2f}px/{r[0]}" for r in results)
                   + f"; using {next(iter(best[3].values())):.0f}px")

    def _best_lens(self, results):
        """The try that places the most photos, among those whose model really fits: with a wrong
        lens photos can pile up in a wrecked model (77 px off) and still outnumber a right one."""
        fits = [r for r in results if r[1] <= self.max_reproj_px]
        return max(fits or results, key=lambda r: (r[0], -r[1]))

    def _sweep_focal_in_turn(self, cams, views, pairs, tracks, factors, sub):
        """The focal search one try after another, on the shared model (used when diagnostics are recorded)."""
        quiet, self._progress = self._progress, None
        log_len = len(self.log)
        results = []
        for fac in factors:
            for c, cam in cams.items():
                cam.f, cam.k, cam.k2 = fac * max(cam.width, cam.height), 0.0, 0.0
            try:
                nreg, err, fs = self._partial_fit(cams, views, pairs, tracks, sub)
            except Exception:
                nreg, err, fs = 0, float("inf"), {}
            results.append((nreg, err, fac, fs))
            for v in views:
                v.rvec = v.tvec = None
            for t in tracks:
                t.xyz = None; t.color = None; t.error = 0.0
            self._gauge = None
            self._pnp_tried = {}
        self._progress = quiet
        del self.log[log_len:]
        return results

    @staticmethod
    def _lens_moved(guess, cams, far: float = 0.2) -> bool:
        """Did the focal search land far (more than 20 %) from the first guess?"""
        r = [cams[c].f / f for c, f in guess.items() if c in cams and f > 0]
        return bool(r) and abs(math.log(float(np.median(r)))) > math.log(1 + far)

    def _recheck_pairs(self, cams, views) -> List[TwoViewGeometry]:
        """The way-round check again, with the lens the focal search found.

        Without lens data the first guess is 1.2× the long side, a longish lens. Phone
        photos and screenshots of them are often far wider (about 0.7×). Every pair's
        rotation read with the wrong lens comes out bent, so true pairs between far-apart
        photos (left side ↔ rear quarter, front ↔ front quarter) disagree with the way
        round and are left out, while the left side of a car can be stacked onto the rear.
        So each verified pair's rotation is read again with the found lens and the check
        is redone on all of them."""
        pairs = list(getattr(self, "_verified", []))
        rot = {(g.i, g.j): g for g in pairs if g.R is not None}
        old = sum(1 for g in pairs if g.R is not None)
        for k, rs in self._rotations_at(cams, views, rot, 1.0).items():
            g = rot[k]
            g.R = rs[0]
            if g.R_alt is not None:
                g.R_alt = rs[1:]
        fs = sorted(c.f for c in cams.values())
        self._note(f"lens guess was off (now about {fs[len(fs) // 2]:.0f}px): checked the {old} pairs "
                   "again with it")
        return self._loop_check(pairs, cams, views)

    @staticmethod
    def _median_angle(views, tracks) -> float:
        angs = []
        for t in tracks:
            if t.xyz is None:
                continue
            reg = [v for v in t.obs if views[v].registered]
            if len(reg) < 2:
                continue
            a, b = camera_center(views[reg[0]]) - t.xyz, camera_center(views[reg[1]]) - t.xyz
            c = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
            angs.append(math.acos(max(-1.0, min(1.0, c))))
        return float(np.median(angs)) if angs else 0.0

    # -- 6 registration ------------------------------------------------------
    _scope = None           # (views, tracks) while a growth loop runs: observations only change in filter_points
    _index = None

    def _indexed(self, views, tracks, fn, *args):
        """Run a growth loop with a photo -> tracks index (same results, less walking)."""
        outer = (self._scope, self._index)
        self._scope, self._index = (views, tracks, len(tracks)), None
        try:
            return fn(*args)
        finally:
            self._scope, self._index = outer

    def _track_index(self, views, tracks) -> Optional[TrackIndex]:
        s = self._scope
        if s is None or s[0] is not views or s[1] is not tracks or s[2] != len(tracks):
            return None
        if self._index is None:
            self._index = TrackIndex(tracks, len(views))
        return self._index if self._index.usable else None

    def _correspondences(self, views, tracks) -> dict:
        """2D–3D correspondences per unregistered image."""
        index = self._track_index(views, tracks)
        if index is not None:
            return index.correspondences(views)
        corr: Dict[int, List[Tuple[int, np.ndarray]]] = {}
        for t in tracks:
            if t.xyz is None:
                continue
            for vid, kp in t.obs.items():
                if not views[vid].registered:
                    corr.setdefault(vid, []).append((kp, t.xyz))
        return corr

    def _near(self, views, tracks, vid, k) -> List[int]:
        index = self._track_index(views, tracks)
        return self._neighbours(views, tracks, vid, k) if index is None else index.neighbours(views, vid, k)

    def _register_plain(self, cams, views, tracks) -> Optional[int]:
        """The quick way, for live capture and rough setups (rescue off): most points first,
        and stop at the first photo with too few."""
        # 2D–3D correspondences per unregistered image
        corr = self._correspondences(views, tracks)
        for vid, items in sorted(corr.items(), key=lambda kv: -len(kv[1])):
            if len(items) < max(12, self.min_inliers // 2):
                return None
            v, cam = views[vid], cams[views[vid].camera_id]
            obj = xyz_of(items)
            img = undistort_points(cam, v.keypoints[kps_of(items)])
            try:
                ok, rvec, tvec, inl = cv2.solvePnPRansac(
                    obj, img, np.eye(3), None, iterationsCount=2000,
                    reprojectionError=self.max_reproj_px / cam.f, confidence=0.9999, flags=cv2.SOLVEPNP_SQPNP)
                if not ok or inl is None or len(inl) < max(12, self.min_inliers // 2):
                    continue
                inl = inl.ravel()
                rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img[inl], np.eye(3), None, rvec, tvec)
            except cv2.error:
                continue                         # this photo can't be placed from these points yet
            v.rvec, v.tvec = rvec.reshape(3), tvec.reshape(3)
            return vid
        return None

    # -- 7 triangulation -----------------------------------------------------
    def register_next(self, cams, views, tracks) -> Optional[int]:
        """Place the next photo. Registration tracing is observational only."""
        self._registration_invocation_count += 1
        invocation_id = self._registration_invocation_count
        run_pass = max(1, self._registration_run_count)
        trace = self._registration_trace
        unregistered = [v for v in views if not v.registered]
        threshold = 10

        if not self.rescue:
            if trace is not None:
                trace.begin_invocation(
                    invocation_id=invocation_id, run_pass=run_pass,
                    unregistered_count=len(unregistered), candidates_with_correspondences=0,
                    zero_correspondence_count=0, minimum_correspondences=threshold)
            result = self._register_plain(cams, views, tracks)
            reason = "camera_registered" if result is not None else "plain_registration_failed"
            self._registration_last_termination_reason = reason
            if trace is not None:
                # The plain path performs its own candidate search; do not label
                # every unregistered view as a zero-correspondence candidate.
                trace.end_invocation(invocation_id, outcome=reason, termination_reason=reason,
                                     registered_view_id=result)
            return result

        corr = self._correspondences(views, tracks)
        tried = self.__dict__.setdefault("_pnp_tried", {})
        ordered = sorted(corr.items(), key=lambda kv: -cells(
            views[kv[0]].keypoints[kps_of(kv[1])],
            cams[views[kv[0]].camera_id].width,
            cams[views[kv[0]].camera_id].height) * min(len(kv[1]), 200))
        candidate_ids = {int(vid) for vid, _ in ordered}
        zero_candidates = [v for v in unregistered if v.id not in candidate_ids]
        if trace is not None:
            trace.begin_invocation(
                invocation_id=invocation_id, run_pass=run_pass,
                unregistered_count=len(unregistered),
                candidates_with_correspondences=len(ordered),
                zero_correspondence_count=len(zero_candidates),
                minimum_correspondences=threshold)

        check = None

        def record_candidate(order, vid, items, *, reason, candidate_evaluated,
                             pnp_attempted=False, solver_success=None, inlier_count=0,
                             fit_count=0, fit_ratio=None, cell_count=0, skip_reason=None,
                             fallback_to_solver_pose=False, started=None):
            if trace is None:
                return
            trace.record_candidate({
                "invocation_id": invocation_id, "run_pass": run_pass,
                "candidate_order": int(order), "view_id": int(vid),
                "image": Path(views[vid].path).name,
                "correspondence_count": int(len(items)),
                "minimum_correspondences": threshold,
                "pnp_attempted": bool(pnp_attempted),
                "solver_success": solver_success,
                "inlier_count": int(inlier_count),
                "inlier_ratio": (float(inlier_count / len(items)) if items else None),
                "fit_count": int(fit_count), "fit_ratio": fit_ratio,
                "spatial_cells": int(cell_count),
                "fallback_to_solver_pose": bool(fallback_to_solver_pose),
                "registration_accepted": reason == "accepted",
                "reason": reason, "skip_reason": skip_reason,
                "candidate_evaluated": bool(candidate_evaluated),
                "elapsed_seconds": (float(time.perf_counter() - started)
                                    if started is not None else 0.0),
            })

        for candidate_order, (vid, items) in enumerate(ordered):
            candidate_started = __import__("time").perf_counter()
            v, cam = views[vid], cams[views[vid].camera_id]
            may = getattr(self, "_may_place", None)
            if may is not None and not may(views, vid):
                record_candidate(candidate_order, vid, items, reason="not_allowed_by_build_policy",
                                 candidate_evaluated=False, skip_reason="may_place_rejected",
                                 started=candidate_started)
                continue
            if len(items) < 10:
                record_candidate(candidate_order, vid, items, reason="below_min_correspondences",
                                 candidate_evaluated=False, skip_reason="fewer_than_10_correspondences",
                                 started=candidate_started)
                continue
            if len(items) < 1.1 * tried.get(vid, 0):
                record_candidate(candidate_order, vid, items, reason="insufficient_growth",
                                 candidate_evaluated=False, skip_reason="not_enough_new_correspondences",
                                 started=candidate_started)
                continue
            self._borrow_lens(cams, views, vid)
            v, cam = views[vid], cams[views[vid].camera_id]
            obj = xyz_of(items)
            kps = v.keypoints[kps_of(items)]
            img = undistort_points(cam, kps)
            tried[vid] = len(items)
            try:
                cv2.setRNGSeed(1 + vid)
                got = pose_from_points(obj, img, self.max_reproj_px / cam.f)
                if got is None or len(got[2]) < 10:
                    record_candidate(candidate_order, vid, items,
                                     reason="pnp_failed" if got is None else "insufficient_inliers",
                                     candidate_evaluated=True, pnp_attempted=True,
                                     solver_success=got is not None,
                                     inlier_count=0 if got is None else len(got[2]),
                                     started=candidate_started)
                    logger.debug(f"photo {vid}: {len(items)} points, no fit")
                    continue
                rvec, tvec, inliers, own = got
            except cv2.error:
                record_candidate(candidate_order, vid, items, reason="pnp_exception",
                                 candidate_evaluated=True, pnp_attempted=True,
                                 solver_success=False, started=candidate_started)
                raise
            inlier_count = len(inliers)
            if not np.all(np.isfinite(rvec)) or not np.all(np.isfinite(tvec)):
                record_candidate(candidate_order, vid, items, reason="nonfinite_pose",
                                 candidate_evaluated=True, pnp_attempted=True,
                                 solver_success=True, inlier_count=inlier_count,
                                 started=candidate_started)
                continue
            px, z = project(cam, rvec, tvec, obj)
            fit = (z > 0) & (np.linalg.norm(px - kps, axis=1) <= self.max_reproj_px)
            fallback = False
            if fit.mean() < 0.5:
                rvec, tvec = own
                fallback = True
                if not np.all(np.isfinite(rvec)) or not np.all(np.isfinite(tvec)):
                    record_candidate(candidate_order, vid, items, reason="nonfinite_solver_pose",
                                     candidate_evaluated=True, pnp_attempted=True,
                                     solver_success=True, inlier_count=inlier_count,
                                     fit_count=int(fit.sum()), fit_ratio=float(fit.mean()),
                                     fallback_to_solver_pose=True, started=candidate_started)
                    continue
                px, z = project(cam, rvec, tvec, obj)
                fit = (z > 0) & (np.linalg.norm(px - kps, axis=1) <= self.max_reproj_px)
            fit_count = int(fit.sum())
            fit_ratio = float(fit.mean()) if len(fit) else 0.0
            cell_count = cells(kps[fit], cam.width, cam.height)
            if (not pose_is_real(len(items), fit_count, self.max_reproj_px, cam.width, cam.height)
                    or cell_count < 5):
                record_candidate(candidate_order, vid, items, reason="pose_validation_failed",
                                 candidate_evaluated=True, pnp_attempted=True,
                                 solver_success=True, inlier_count=inlier_count,
                                 fit_count=fit_count, fit_ratio=fit_ratio, cell_count=cell_count,
                                 fallback_to_solver_pose=fallback, started=candidate_started)
                logger.debug(f"photo {vid}: {fit_count} of {len(items)} points fit, "
                             f"{cell_count} cells: not enough")
                continue
            if self.rescue:
                check = check or self.cross_check(cams, views, tracks)
                if check.contradicts(vid, rvec, tvec):
                    record_candidate(candidate_order, vid, items, reason="cross_check_contradiction",
                                     candidate_evaluated=True, pnp_attempted=True,
                                     solver_success=True, inlier_count=inlier_count,
                                     fit_count=fit_count, fit_ratio=fit_ratio, cell_count=cell_count,
                                     fallback_to_solver_pose=fallback, started=candidate_started)
                    logger.debug(f"photo {vid}: {fit_count} of {len(items)} points fit, but it should see "
                                 "%d nearby points and sees %d" % check.share_seen(vid, rvec, tvec))
                    continue
            v.rvec, v.tvec = rvec.reshape(3), tvec.reshape(3)
            tried.pop(vid, None)
            record_candidate(candidate_order, vid, items, reason="accepted",
                             candidate_evaluated=True, pnp_attempted=True,
                             solver_success=True, inlier_count=inlier_count,
                             fit_count=fit_count, fit_ratio=fit_ratio, cell_count=cell_count,
                             fallback_to_solver_pose=fallback, started=candidate_started)
            for offset, candidate_view in enumerate(zero_candidates, start=len(ordered)):
                if trace is not None:
                    trace.record_candidate({
                        "invocation_id": invocation_id, "run_pass": run_pass,
                        "candidate_order": offset, "view_id": int(candidate_view.id),
                        "image": Path(candidate_view.path).name, "correspondence_count": 0,
                        "minimum_correspondences": threshold, "pnp_attempted": False,
                        "solver_success": None, "inlier_count": 0, "inlier_ratio": None,
                        "registration_accepted": False, "reason": "zero_correspondences",
                        "skip_reason": "zero_correspondences", "candidate_evaluated": False,
                        "elapsed_seconds": 0.0,
                    })
            self._registration_last_termination_reason = "camera_registered"
            if trace is not None:
                trace.end_invocation(invocation_id, outcome="camera_registered",
                                     termination_reason="camera_registered", registered_view_id=vid)
            return vid

        for offset, candidate_view in enumerate(zero_candidates, start=len(ordered)):
            if trace is not None:
                trace.record_candidate({
                    "invocation_id": invocation_id, "run_pass": run_pass,
                    "candidate_order": offset, "view_id": int(candidate_view.id),
                    "image": Path(candidate_view.path).name, "correspondence_count": 0,
                    "minimum_correspondences": threshold, "pnp_attempted": False,
                    "solver_success": None, "inlier_count": 0, "inlier_ratio": None,
                    "registration_accepted": False, "reason": "zero_correspondences",
                    "skip_reason": "zero_correspondences", "candidate_evaluated": False,
                    "elapsed_seconds": 0.0,
                })
        reason = "all_cameras_registered" if not unregistered else (
            "no_candidates_with_correspondences" if not ordered else "no_candidate_passed_pose_checks")
        self._registration_last_termination_reason = reason
        if trace is not None:
            trace.end_invocation(invocation_id, outcome="no_camera_registered",
                                 termination_reason=reason)
        return None

    def cross_check(self, cams, views, tracks) -> CrossCheck:
        """The cross-check, with how much agreement this scan can be expected to show."""
        index = self._track_index(views, tracks)
        if index is not None:
            return CrossCheck(cams, views, tracks, getattr(self, "_bar", None) or REAL, index=index)
        return CrossCheck(cams, views, tracks, getattr(self, "_bar", None) or REAL)

    def split_false_joins(self, cams, views, tracks, strict: bool = False) -> int:
        """Take apart what was folded together by look-alike parts: keep the biggest group of
        photos that agree on what they see, un-place the rest and cut the tracks between them,
        so the photos can still be placed again, in the right spot."""
        if not self.rescue or len([v for v in views if v.registered]) < 4:
            return 0
        if self._scale is not None and len(views) > 100:
            from .scalable_grow import NearCheck
            ix = TrackIndex(tracks, len(views))
            check = NearCheck(cams, views, tracks, getattr(self, "_bar", None) or REAL, index=ix if ix.usable else None)
        else:
            check = self.cross_check(cams, views, tracks)
        groups = check.false_joins(strict)
        if not strict:
            self._bar = check.real
        if len(groups) < 2:
            return 0
        home = {v: n for n, g in enumerate(groups) for v in g}
        extra = []
        for t in tracks:
            parts: Dict[int, Dict[int, int]] = {}
            for vid, k in t.obs.items():
                if vid in home:
                    parts.setdefault(home[vid], {})[vid] = k
            if len(parts) < 2 and 0 in parts:
                continue
            rest = {vid: k for vid, k in t.obs.items() if vid not in home}
            for n, obs in sorted(parts.items()):
                if n != 0 and len(obs) >= 2:
                    extra.append(Track(obs=obs))
            t.obs = {**parts.get(0, {}), **rest}
            if len(parts.get(0, {})) < 2:
                t.xyz = None
        tracks += extra
        gone = [v for g in groups[1:] for v in g]
        for v in gone:
            views[v].rvec = views[v].tvec = None
        if self._gauge and any(g in gone for g in self._gauge):
            self._gauge = (groups[0][0], groups[0][1]) if len(groups[0]) > 1 else None
        return len(gone)

    def register_ready(self, cams, views, tracks) -> int:
        """Place the photos the last one opened the way for, without a full refinement."""
        return self._indexed(views, tracks, self._register_ready_steps, cams, views, tracks)

    def _register_ready_steps(self, cams, views, tracks) -> int:
        n = 0
        while (vid := self.register_next(cams, views, tracks)) is not None:
            self.triangulate(cams, views, tracks)
            self.bundle_adjust(cams, views, tracks, view_ids=[vid] + self._near(views, tracks, vid, 8),
                               refine_intrinsics=False, max_nfev=25, max_points=6000)
            n += 1
        return n

    def drop_loose(self, cams, views, tracks) -> List[int]:
        """Un-place photos that hardly any point agrees with after refinement: a wrong camera
        does more harm to a splat than a missing one."""
        n: Dict[int, list] = {}
        for t in tracks:
            if t.xyz is not None:
                for vid, kp in t.obs.items():
                    n.setdefault(vid, []).append(kp)
        gone = []
        for v in views:
            if not v.registered or v.id in (self._gauge or ()):
                continue
            k = n.get(v.id, [])
            cam = cams[v.camera_id]
            if len(k) < 10 or cells(v.keypoints[k], cam.width, cam.height) < 5:
                v.rvec = v.tvec = None
                gone.append(v.id)
        return gone

    # -- 7 triangulation -----------------------------------------------------
    def complete_tracks(self, cams, views, tracks, radius: float = 3.0, max_desc: float = 0.35) -> int:
        """Track completion: project every 3D point into every placed photo that
        doesn't use it yet, and attach the feature found right there if it
        looks like the point (descriptor close to the track's own). Points are
        then seen — and pinned down — by more photos, like professional
        pipelines do after matching."""
        from scipy.spatial import cKDTree
        reg = [v for v in views if v.registered]
        used = {v.id: np.zeros(len(v.keypoints), bool) for v in reg}
        for t in tracks:
            for vid, k in t.obs.items():
                if vid in used:
                    used[vid][k] = True
        live = [t for t in tracks if t.xyz is not None]
        if not live:
            if self._diagnostics is not None:
                self._diagnostics.completion_event(0, 0)
            return 0
        before_obs = sum(len(t.obs) for t in live)
        X = np.array([t.xyz for t in live])
        # one reference descriptor per track (its first observation)
        ref = np.array([_as_f32(views[next(iter(t.obs))].descriptors[t.obs[next(iter(t.obs))]][None])[0] for t in live], np.float32)
        added = 0
        for v in reg:
            cam = cams[v.camera_id]
            px, depth = project(cam, v.rvec, v.tvec, X)
            inside = (depth > 1e-6) & (px[:, 0] >= 0) & (px[:, 0] < cam.width) & (px[:, 1] >= 0) & (px[:, 1] < cam.height)
            cand = np.array([i for i in np.nonzero(inside)[0] if v.id not in live[i].obs], np.int64)
            if not len(cand):
                continue
            tree = cKDTree(v.keypoints)
            d, nb = tree.query(px[cand], k=4, distance_upper_bound=radius)
            best_k = np.full(len(cand), -1); best_d = np.full(len(cand), np.inf)
            for c in range(nb.shape[1]):
                kk = nb[:, c]; ok = np.isfinite(d[:, c]) & (kk < len(v.keypoints))
                if not ok.any():
                    continue
                dd = np.full(len(cand), np.inf)
                dd[ok] = np.linalg.norm(_as_f32(v.descriptors[kk[ok]]) - ref[cand[ok]], axis=1)
                better = ok & (dd < best_d) & ~used[v.id][np.where(ok, kk, 0)]
                best_d[better] = dd[better]; best_k[better] = kk[better]
            take = (best_k >= 0) & (best_d < max_desc)
            # a feature may be claimed by one track only (the closest descriptor wins)
            order = np.argsort(best_d[take])
            for ti, kk in zip(cand[take][order], best_k[take][order]):
                if not used[v.id][kk]:
                    live[ti].obs[v.id] = int(kk); used[v.id][kk] = True; added += 1
        if self._diagnostics is not None:
            self._diagnostics.completion_event(added, before_obs)
        return added

    def triangulate(self, cams, views, tracks, only_new: bool = True) -> int:
        if self._diagnostics is None:
            return self._triangulate_fast(cams, views, tracks, only_new)
        P = {}
        for v in views:
            if v.registered:
                R, _ = cv2.Rodrigues(v.rvec)
                P[v.id] = np.hstack([R, v.tvec.reshape(3, 1)])
        made = 0
        tri_stats = {k: 0 for k in ('already_xyz', 'not_enough_registered', 'attempted', 'nonfinite_xyz', 'too_few_good_observations', 'insufficient_angle', 'succeeded')}
        for t in tracks:
            if only_new and t.xyz is not None:
                tri_stats['already_xyz'] += 1
                continue
            reg = [vid for vid in t.obs if vid in P]
            if len(reg) < 2:
                tri_stats['not_enough_registered'] += 1
                continue
            tri_stats['attempted'] += 1
            xs = [undistort_points(cams[views[vid].camera_id], views[vid].keypoints[[t.obs[vid]]])[0] for vid in reg]
            X = triangulate_track([P[vid] for vid in reg], xs)
            if not np.all(np.isfinite(X)):
                tri_stats['nonfinite_xyz'] += 1
                continue
            # cheirality, reprojection and angle checks
            good = []
            nonpositive_depth = 0
            reprojection_rejects = 0
            for vid in reg:
                cam, v = cams[views[vid].camera_id], views[vid]
                px, z = project(cam, v.rvec, v.tvec, X[None])
                if z[0] <= 0:
                    nonpositive_depth += 1
                    continue
                if np.linalg.norm(px[0] - v.keypoints[t.obs[vid]]) <= self.max_reproj_px:
                    good.append(vid)
                else:
                    reprojection_rejects += 1
            if len(good) < 2:
                tri_stats['too_few_good_observations'] += 1
                if self._diagnostics is not None:
                    self._diagnostics.triangulation_track_event(t, 'too_few_valid_observations', len(reg), len(good), nonpositive_depth, reprojection_rejects, None)
                continue
            centers = [camera_center(views[vid]) for vid in good]
            best = 0.0
            for a in range(len(centers)):
                for b in range(a + 1, len(centers)):
                    r1, r2 = centers[a] - X, centers[b] - X
                    c = np.dot(r1, r2) / (np.linalg.norm(r1) * np.linalg.norm(r2) + 1e-12)
                    best = max(best, math.acos(max(-1.0, min(1.0, c))))
            if best < self.min_tri_angle:
                tri_stats['insufficient_angle'] += 1
                if self._diagnostics is not None:
                    self._diagnostics.triangulation_track_event(t, 'insufficient_angle', len(reg), len(good), nonpositive_depth, reprojection_rejects, math.degrees(best))
                continue
            t.xyz = X
            if self._diagnostics is not None:
                self._diagnostics.triangulation_track_event(t, 'succeeded', len(reg), len(good), nonpositive_depth, reprojection_rejects, math.degrees(best))
            made += 1
            tri_stats['succeeded'] += 1
        if self._diagnostics is not None:
            self._diagnostics.triangulation_event(tri_stats, tracks, views)
        return made

    def _triangulate_fast(self, cams, views, tracks, only_new: bool = True) -> int:
        """The same triangulation as the per-track loop (DLT, then depth, reprojection
        and angle checks), done for all tracks at once in numpy: tracks are grouped by
        how many placed photos see them, so every group is one batch of small SVDs."""
        reg_ids = [v.id for v in views if v.registered]
        if len(reg_ids) < 2:
            return 0
        Rs, ts, Cs = {}, {}, {}
        for vid in reg_ids:
            v = views[vid]
            R, _ = cv2.Rodrigues(np.asarray(v.rvec, dtype=np.float64))
            Rs[vid], ts[vid] = R, np.asarray(v.tvec, dtype=np.float64).reshape(3)
            Cs[vid] = -R.T @ ts[vid]
        groups: Dict[int, List[Tuple[Track, List[int]]]] = {}
        for t in tracks:
            if only_new and t.xyz is not None:
                continue
            reg = [vid for vid in t.obs if vid in Rs]
            if len(reg) >= 2:
                groups.setdefault(len(reg), []).append((t, reg))
        if not groups:
            return 0
        # normalised coordinates of every observation that takes part, one undistortion per photo
        need: Dict[int, List[int]] = {}
        for items in groups.values():
            for t, reg in items:
                for vid in reg:
                    need.setdefault(vid, []).append(t.obs[vid])
        norm = {}
        for vid, kps in need.items():
            k = np.unique(np.asarray(kps, np.int64))
            xy = undistort_points(cams[views[vid].camera_id], views[vid].keypoints[k])
            norm[vid] = (k, xy)

        def lookup(vid_arr, kp_arr):
            out = np.empty(vid_arr.shape + (2,))
            for vid in np.unique(vid_arr):
                sel = vid_arr == vid
                k, xy = norm[int(vid)]
                out[sel] = xy[np.searchsorted(k, kp_arr[sel])]
            return out

        made = 0
        for n, items in groups.items():
            m = len(items)
            V = np.array([reg for _, reg in items], np.int64)                         # (m, n)
            K = np.array([[t.obs[vid] for vid in reg] for t, reg in items], np.int64)
            x = lookup(V, K)                                                          # (m, n, 2)
            R = np.stack([Rs[int(v)] for v in V.ravel()]).reshape(m, n, 3, 3)
            tt = np.stack([ts[int(v)] for v in V.ravel()]).reshape(m, n, 3)
            P = np.concatenate([R, tt[..., None]], axis=3)                            # (m, n, 3, 4)
            A = np.empty((m, n, 2, 4))
            A[:, :, 0] = x[..., 0:1] * P[:, :, 2] - P[:, :, 0]
            A[:, :, 1] = x[..., 1:2] * P[:, :, 2] - P[:, :, 1]
            _, _, Vt = np.linalg.svd(A.reshape(m, 2 * n, 4))
            Xh = Vt[:, -1]
            w = np.where(np.abs(Xh[:, 3]) > 1e-12, Xh[:, 3], 1e-12)
            X = Xh[:, :3] / w[:, None]                                                # (m, 3)
            finite = np.all(np.isfinite(X), axis=1)
            Xs = np.where(finite[:, None], X, 0.0)
            # depth and reprojection in every photo that sees the point
            Xc = np.einsum("mnij,mj->mni", R, Xs) + tt                                # (m, n, 3)
            z = Xc[..., 2]
            zs = np.where(np.abs(z) < 1e-12, 1e-12, z)
            u, vv = Xc[..., 0] / zs, Xc[..., 1] / zs
            r2 = u * u + vv * vv
            cid = np.array([views[int(v)].camera_id for v in V.ravel()]).reshape(m, n)
            f = np.vectorize(lambda c: cams[c].f)(cid); cx = np.vectorize(lambda c: cams[c].cx)(cid)
            cy = np.vectorize(lambda c: cams[c].cy)(cid)
            k1 = np.vectorize(lambda c: cams[c].k)(cid); k2 = np.vectorize(lambda c: cams[c].k2)(cid)
            d = 1.0 + k1 * r2 + k2 * r2 * r2
            px = np.stack([f * u * d + cx, f * vv * d + cy], axis=-1)
            kp = np.empty((m, n, 2))
            for vid in np.unique(V):
                sel = V == vid
                kp[sel] = views[int(vid)].keypoints[K[sel]]
            good = (z > 0) & (np.linalg.norm(px - kp, axis=-1) <= self.max_reproj_px)
            ok = finite & (good.sum(1) >= 2)
            # widest angle between two good lines of sight
            C = np.stack([Cs[int(v)] for v in V.ravel()]).reshape(m, n, 3)
            ray = C - Xs[:, None, :]
            ray = ray / (np.linalg.norm(ray, axis=-1, keepdims=True) + 1e-12)
            best = np.zeros(m)
            for a in range(n):
                for b in range(a + 1, n):
                    c = np.clip(np.einsum("mi,mi->m", ray[:, a], ray[:, b]), -1.0, 1.0)
                    ang = np.where(good[:, a] & good[:, b], np.arccos(c), 0.0)
                    best = np.maximum(best, ang)
            ok &= best >= self.min_tri_angle
            for i in np.flatnonzero(ok):
                items[i][0].xyz = X[i]
            made += int(ok.sum())
        return made

    # -- 8 bundle adjustment ---------------------------------------------------
    def bundle_adjust(self, cams, views, tracks, *, view_ids: Optional[List[int]] = None,
                      fix_first: Optional[List[int]] = None, fix_scale_view: Optional[int] = None,
                      refine_intrinsics: bool = True, max_nfev: int = 60,
                      max_points: Optional[int] = None, tol: float = 1e-3, delta: float = 3.0) -> float:
        self._ba_invocation_count += 1
        ba_id = self._ba_invocation_count
        reg = [v for v in views if v.registered]
        if view_ids is not None:
            free_views = [views[i] for i in view_ids if views[i].registered]
        else:
            free_views = reg
        gauge = getattr(self, "_gauge", None)
        if fix_first is None and gauge is not None:
            # gauge: first camera of the initial pair fixed, distance to the second held
            fix_first, fix_scale_view = [gauge[0]], gauge[1]
        fixed = set(fix_first or [reg[0].id])
        free_views = [v for v in free_views if v.id not in fixed]
        free_set = {v.id for v in free_views}
        index = self._track_index(views, tracks) if view_ids is not None else None
        if index is not None:
            pts = index.seen_by(free_set)
        else:
            pts = [t for t in tracks if t.xyz is not None and (view_ids is None or any(v in free_set for v in t.obs))]
        if not pts:
            if self._diagnostics is not None:
                self._diagnostics.bundle_adjust_event(0, 0.0)
            self._ba_trace_call("skip", ba_id, stage=self._ba_stage,
                                reason="no_optimizable_points", registered_views=len(reg),
                                free_views=len(free_views), view_ids=view_ids,
                                refine_intrinsics=refine_intrinsics)
            return 0.0
        point_count_before_cap = len(pts)
        point_cap_applied = bool(max_points and point_count_before_cap > max_points)
        if max_points and len(pts) > max_points:
            # local refinement: the best-constrained points (longest tracks) pin
            # the poses just as well; the rest are re-triangulated afterwards
            pts.sort(key=lambda t: -len(t.obs))
            pts = pts[:max_points]
        self._ba_trace_call(
            "begin", invocation_id=ba_id, stage=self._ba_stage,
            registered_views=reg, free_views=free_views, fixed_view_ids=fixed,
            points=pts, views=views, cams=cams, max_points=max_points,
            point_cap_applied=point_cap_applied, view_ids=view_ids,
            refine_intrinsics=refine_intrinsics)
        if self._scale is not None and len(free_views) >= 24:
            from .sparse_ba import sparse_bundle_adjust
            budget = self._scale.ba_obs
            if view_ids is not None:
                budget = min(budget, 400 * len(free_views))
            fam = self._lens_family(cams, views) if refine_intrinsics and len(cams) >= 3 else None
            rms, left = sparse_bundle_adjust(cams, views, pts, free_ids=free_set, fixed_ids=fixed,
                                             scale_view=fix_scale_view, refine_intrinsics=refine_intrinsics,
                                             iters=max(3, max_nfev // 2), tol=tol, delta=delta, budget=budget,
                                             track_limit=self._scale.ba_track, family=fam)
            if left and view_ids is None:
                self.triangulate(cams, views, left, only_new=False)
            self._ba_trace_call("sparse_finish", ba_id, stage=self._ba_stage,
                                rms=float(rms), points=len(pts),
                                observations=sum(len(t.obs) for t in pts),
                                remaining_points=len(left))
            return rms
        rest: List[Track] = []
        n_obs = sum(len(t.obs) for t in pts)
        if self.ba_max_obs and n_obs > self.ba_max_obs:
            # Each observation costs ~2-3 KB during the refinement. A dense set (700 photos a
            # second apart, points seen by dozens of photos) can have several million: the
            # last minutes of the line-up needed more memory than a 16 GB PC has free. The
            # points with the longest tracks pin every camera; the others (seen by fewer
            # photos) are triangulated again from the refined cameras afterwards.
            pts.sort(key=lambda t: -len(t.obs))
            keep = int(np.searchsorted(np.cumsum([len(t.obs) for t in pts]), self.ba_max_obs, side="right"))
            pts, rest = pts[:keep], pts[keep:]
            if not getattr(self, "_said_ba_cap", False):
                self._note(f"refinement: {n_obs:,} observations, the {keep:,} points seen by the most photos "
                           f"refined together (up to {self.ba_max_obs:,} observations), the other "
                           f"{len(rest):,} triangulated again from the refined cameras")
                self._said_ba_cap = True
        cam_ids = sorted({views[v].camera_id for t in pts for v in t.obs if views[v].registered}) if refine_intrinsics else []

        vidx = {v.id: k for k, v in enumerate(free_views)}
        cidx = {c: k for k, c in enumerate(cam_ids)}
        nv, nc, npt = len(free_views), len(cam_ids), len(pts)
        o_c, o_p = 6 * nv, 6 * nv + 3 * nc

        rows_v, rows_c, rows_p, obs_px, obs_view, obs_cam = [], [], [], [], [], []
        for pi, t in enumerate(pts):
            for vid, kp in t.obs.items():
                v = views[vid]
                if not v.registered:
                    continue
                rows_v.append(vidx.get(vid, -1))
                rows_c.append(cidx.get(v.camera_id, -1))
                rows_p.append(pi)
                obs_px.append(v.keypoints[kp])
                obs_view.append(vid)
                obs_cam.append(v.camera_id)
        rows_v, rows_c, rows_p = map(np.array, (rows_v, rows_c, rows_p))
        obs_px = np.array(obs_px)
        obs_view, obs_cam = np.array(obs_view), np.array(obs_cam)
        m = len(rows_p)

        x0 = np.concatenate([
            np.concatenate([np.r_[v.rvec, v.tvec] for v in free_views]) if nv else np.zeros(0),
            np.concatenate([[cams[c].f, cams[c].k, cams[c].k2] for c in cam_ids]) if nc else np.zeros(0),
            np.concatenate([t.xyz for t in pts]),
        ])
        fixed_pose = {vid: (views[vid].rvec, views[vid].tvec) for vid in set(obs_view) if vid not in vidx}
        base_cam = {c: (cams[c].f, cams[c].k, cams[c].k2) for c in set(obs_cam)}
        scale_ref = None
        if fix_scale_view is not None and fix_scale_view in vidx:
            scale_ref = (vidx[fix_scale_view], float(np.linalg.norm(views[fix_scale_view].tvec)))

        # k2 trades off against focal length when the scene is (nearly) flat,
        # e.g. nadir drone flights: only refine it when the points have depth.
        freeze_k2 = True
        if nc:
            P = np.array([t.xyz for t in pts[:: max(1, len(pts) // 20000)]])
            ev = np.sort(np.linalg.eigvalsh(np.cov((P - P.mean(0)).T)))[::-1]
            freeze_k2 = bool(ev[2] < (0.25 ** 2) * ev[1])
        # A near-pinhole lens gains nothing from k2, and freeing it lets the
        # focal length wander on low-relief scenes (drone flights).
        if nc and all(abs(cams[c].k) < 0.03 and abs(cams[c].k2) < 1e-6 for c in cam_ids):
            freeze_k2 = True
        poses = x0[:o_c].reshape(nv, 6).copy()
        intr = x0[o_c:o_p].reshape(nc, 3).copy()
        X = x0[o_p:].reshape(npt, 3).copy()
        sel_of = {int(vid): np.nonzero(obs_view == vid)[0] for vid in np.unique(obs_view)}
        n_cam = 6 * nv + 3 * nc
        # delta: robust loss, matches further off than this fade out (px)

        # camera-parameter column indices per observation (−1 = not optimised)
        cam_cols = np.full((m, 9), -1, dtype=np.int64)
        okv, okc = rows_v >= 0, rows_c >= 0
        cam_cols[okv, :6] = 6 * rows_v[okv, None] + np.arange(6)
        cam_cols[okc, 6:] = 6 * nv + 3 * rows_c[okc, None] + np.arange(3)

        def evaluate(poses, intr, X, with_jac):
            res = np.empty((m, 2))
            Jc = np.zeros((m, 2, 9)) if with_jac else None
            Jp = np.zeros((m, 2, 3)) if with_jac else None
            for vid, sel in sel_of.items():
                k = vidx.get(vid)
                rvec, tvec = (poses[k, :3], poses[k, 3:]) if k is not None else fixed_pose[vid]
                c = int(obs_cam[sel[0]])
                ci = cidx.get(c)
                f, kk, kk2 = (intr[ci, 0], intr[ci, 1], intr[ci, 2]) if ci is not None else base_cam[c]
                cam = cams[c]
                Km = np.array([[f, 0, cam.cx], [0, f, cam.cy], [0, 0, 1]])
                rvec = np.asarray(rvec, np.float64); tvec = np.asarray(tvec, np.float64)
                px, J = cv2.projectPoints(X[rows_p[sel]], rvec, tvec, Km, np.array([kk, kk2, 0, 0, 0.0]))
                res[sel] = px.reshape(-1, 2) - obs_px[sel]
                if with_jac:
                    J = J.reshape(len(sel), 2, -1)
                    Jc[sel, :, :6] = J[:, :, :6]
                    Jc[sel, :, 6] = J[:, :, 6] + J[:, :, 7]
                    Jc[sel, :, 7] = J[:, :, 10]
                    if not freeze_k2:
                        Jc[sel, :, 8] = J[:, :, 11]
                    R, _ = cv2.Rodrigues(rvec)
                    Jp[sel] = J[:, :, 3:6] @ R
            return res, Jc, Jp

        def robust(res):
            # Cauchy loss: the further off a match is, the less it pulls. A wrong match 300 px
            # out then barely counts, where Huber still let it tug as hard as any other
            q = np.einsum("ij,ij->i", res, res) / (delta * delta)
            return 1.0 / (1.0 + q), float(delta * delta * np.log1p(q).sum())

        # Focal priors: on low-relief scenes (drone flights) focal length and
        # altitude are nearly interchangeable, so a known focal (EXIF / user)
        # keeps f from wandering. Weight grows with the evidence so the data
        # still wins whenever it really constrains f.
        fpri = []
        for c in cam_ids:
            f0 = cams[c].f_prior
            if f0:
                nobs = int(np.count_nonzero(obs_cam == c))
                fpri.append((6 * nv + 3 * cidx[c], f0, np.sqrt(max(nobs, 1)) / (0.2 * f0)))
        # No lens data and many lenses (screenshots and crops, each a slightly different size): a
        # photo held by a few points can't work out its own lens and runs off to a wild one. Each
        # lens is softly held to what the photos agree on; a real zoom still wins with enough points.
        if len(cam_ids) >= 3:
            fam = self._lens_family(cams, views)
            for c in cam_ids:
                if cams[c].f_prior:
                    continue
                nobs = int(np.count_nonzero(obs_cam == c))
                col, f0 = 6 * nv + 3 * cidx[c], fam[0] * max(cams[c].width, cams[c].height)
                soft = np.sqrt(nobs + 100.0)
                fpri += [(col, f0, soft / (0.15 * f0)), (col + 1, fam[1], soft / 0.15), (col + 2, fam[2], soft / 0.15)]

        def scale_term(poses, intr=None):
            r_all, j_all, c_all = [], [], 0.0
            if scale_ref is not None:
                k, s0 = scale_ref
                tv = poses[k, 3:]; nrm = np.linalg.norm(tv) + 1e-12
                r = 100.0 * (nrm - s0)
                jrow = np.zeros(n_cam); jrow[6 * k + 3: 6 * k + 6] = 100.0 * tv / nrm
                r_all.append(r); j_all.append(jrow); c_all += r * r
            if intr is not None:
                for col, f0, wgt in fpri:
                    r = wgt * (intr.flat[col - 6 * nv] - f0)
                    jrow = np.zeros(n_cam); jrow[col] = wgt
                    r_all.append(r); j_all.append(jrow); c_all += r * r
            if not r_all:
                return 0.0, None, None
            return np.array(r_all), np.array(j_all), c_all

        # scatter indices, built once
        cols = np.where(cam_cols < 0, n_cam, cam_cols)
        p9 = (rows_p[:, None] * 9 + np.arange(9)[None, :]).ravel()
        p3 = (rows_p[:, None] * 3 + np.arange(3)[None, :]).ravel()
        # Camera blocks are summed per photo and per pair of photos with one small matrix product
        # each, not per observation: all observations in one photo share the same 9 columns.
        # (Column n_cam collects what isn't optimised: a fixed photo's pose, a lens held still.)
        by_view = [(sel, np.ix_(cols[sel[0]], cols[sel[0]])) for sel in sel_of.values()]
        order = np.argsort(rows_p, kind="stable")
        starts = np.flatnonzero(np.r_[True, rows_p[order][1:] != rows_p[order][:-1]])
        lens = np.diff(np.r_[starts, m])
        pa_, pb_ = [], []
        for L in np.unique(lens[lens > 1]):
            g = order[starts[lens == L][:, None] + np.arange(L)[None, :]]               # (k, L)
            for a in range(L):
                for b in range(a + 1, L):
                    pa_.append(g[:, a]); pb_.append(g[:, b])
        by_pair = []                                     # (obs in photo A, same points' obs in photo B, A×B cols)
        if pa_:
            pa_, pb_ = np.concatenate(pa_), np.concatenate(pb_)
            va, vb = obs_view[pa_], obs_view[pb_]
            flip = va > vb
            pa_, pb_ = np.where(flip, pb_, pa_), np.where(flip, pa_, pb_)
            key = obs_view[pa_].astype(np.int64) * (int(obs_view.max()) + 1) + obs_view[pb_]
            o = np.argsort(key, kind="stable")
            cut = np.flatnonzero(np.diff(key[o])) + 1
            for grp in np.split(o, cut):
                a_, b_ = pa_[grp], pb_[grp]
                by_pair.append((a_, b_, np.ix_(cols[a_[0]], cols[b_[0]]), np.ix_(cols[b_[0]], cols[a_[0]])))

        def flat(A):                                     # (k, 9, r) → (9, k·r)
            return A.transpose(1, 0, 2).reshape(A.shape[1], -1)

        res, Jc, Jp = evaluate(poses, intr, X, True)
        w, cost = robust(res)
        sr, sj, sc = scale_term(poses, intr)
        cost += sc or 0.0
        before = float(np.sqrt(np.mean(res ** 2)))
        self._ba_trace_call("initial", ba_id, res, cost, intr, cams, cam_ids)
        lam = 1e-3
        iters = max(3, max_nfev // 2)
        for iteration_index in range(iters):
            # ---- normal equations with the Schur complement on points
            wJc = Jc * w[:, None, None]
            wJp = Jp * w[:, None, None]
            Hpp = np.matmul(wJp.transpose(0, 2, 1), Jp)
            # bincount sums are ~10x faster than np.add.at for these scatters
            Hpp_full = np.bincount(p9, weights=Hpp.ravel(), minlength=npt * 9).reshape(npt, 3, 3)
            gp = np.bincount(p3, weights=np.matmul(wJp.transpose(0, 2, 1), res[:, :, None]).ravel(), minlength=npt * 3).reshape(npt, 3)
            wJcT = wJc.transpose(0, 2, 1)
            gc_o = np.matmul(wJcT, res[:, :, None])[:, :, 0]                    # (m,9)
            Hcp_o = np.matmul(wJcT, Jp)                                         # (m,9,3)
            Hcc_f = np.zeros((n_cam + 1, n_cam + 1))
            for sel, ix in by_view:
                Hcc_f[ix] += flat(wJcT[sel]) @ flat(Jc[sel].transpose(0, 2, 1)).T
            Hcc = Hcc_f[:n_cam, :n_cam]
            gc = np.bincount(cols.ravel(), weights=gc_o.ravel(), minlength=n_cam + 1)[:n_cam]
            if sj is not None:
                Hcc += sj.T @ sj; gc += sj.T @ sr
            # damping
            Hpp_d = Hpp_full + lam * (np.einsum("pii->pi", Hpp_full)[:, :, None] * np.eye(3) + 1e-9 * np.eye(3))
            Hpp_inv = np.linalg.inv(Hpp_d)
            Hcc_d = Hcc + lam * np.diag(np.diag(Hcc) + 1e-9)
            if freeze_k2 and nc:
                kcols = 6 * nv + 3 * np.arange(nc) + 2
                Hcc_d[kcols, kcols] += 1.0                      # k2 held where it is
            if n_cam:
                # Schur S = Hcc − Hcp Hpp⁻¹ Hpc, summed block by block: every pair of observations
                # of the same point adds Hcp_a Hpp⁻¹ Hcp_bᵀ (9×9) at their camera columns
                Y = np.matmul(Hcp_o, Hpp_inv[rows_p])                               # (m,9,3)
                Sc = np.zeros((n_cam + 1, n_cam + 1))
                for sel, ix in by_view:                                             # a point with itself
                    Sc[ix] += flat(Y[sel]) @ flat(Hcp_o[sel]).T
                for a_, b_, ab, ba in by_pair:                                      # two photos of one point
                    blk = flat(Y[a_]) @ flat(Hcp_o[b_]).T
                    Sc[ab] += blk
                    Sc[ba] += blk.T
                S = Hcc_d - Sc[:n_cam, :n_cam]
                ty = np.matmul(Y, gp[rows_p][:, :, None])[:, :, 0]                  # (m,9)
                rhs = -gc + np.bincount(cols.ravel(), weights=ty.ravel(), minlength=n_cam + 1)[:n_cam]
                try:
                    dc = np.linalg.solve(S, rhs)
                except np.linalg.LinAlgError:
                    dc = np.linalg.lstsq(S, rhs, rcond=None)[0]
                dcx = np.append(dc, 0.0)                                            # column n_cam: not optimised
                hpc = np.bincount(p3, weights=np.matmul(Hcp_o.transpose(0, 2, 1), dcx[cols][:, :, None]).ravel(),
                                  minlength=npt * 3).reshape(npt, 3)
                dp = -np.matmul(Hpp_inv, (gp + hpc)[:, :, None])[:, :, 0]
            else:
                dc = np.zeros(0)
                dp = -(Hpp_inv @ gp[:, :, None])[:, :, 0]
            # ---- try the step
            np_poses = poses + dc[:6 * nv].reshape(nv, 6)
            np_intr = intr + dc[6 * nv:].reshape(nc, 3)
            np_X = X + dp
            res_n, _, _ = evaluate(np_poses, np_intr, np_X, False)
            w_n, cost_n = robust(res_n)
            sr_n, _, sc_n = scale_term(np_poses, np_intr)
            cost_n += sc_n or 0.0
            accepted = bool(cost_n < cost)
            lam_after = max(lam / 3, 1e-9) if accepted else lam * 5
            self._ba_trace_call(
                "iteration", ba_id, iteration=iteration_index, accepted=accepted,
                lam_before=lam, lam_after=lam_after, residual=res_n,
                robust_cost=float(cost_n), previous_robust_cost=float(cost),
                proposed_pose_step=dc[:6 * nv], proposed_intrinsics_step=dc[6 * nv:],
                proposed_point_step=dp, current_poses=poses, proposed_poses=np_poses,
                current_intrinsics=intr, proposed_intrinsics=np_intr,
                current_points=X, proposed_points=np_X, cameras=cams, camera_ids=cam_ids)
            if accepted:
                rel = (cost - cost_n) / max(cost, 1e-12)
                poses, intr, X, cost = np_poses, np_intr, np_X, cost_n
                lam = max(lam / 3, 1e-9)
                res, Jc, Jp = evaluate(poses, intr, X, True)
                w, _ = robust(res)
                sr, sj, _ = scale_term(poses, intr)
                if rel < tol:
                    break
            else:
                lam *= 5
                if lam > 1e8:
                    break

        for k, v in enumerate(free_views):
            v.rvec, v.tvec = poses[k, :3].copy(), poses[k, 3:].copy()
        for k, c in enumerate(cam_ids):
            f, kk, kk2 = intr[k]
            if 0.3 * cams[c].f < f < 3 * cams[c].f and abs(kk) < 0.5 and abs(kk2) < 0.5:   # reject runaway intrinsics
                cams[c].f, cams[c].k, cams[c].k2 = float(f), float(kk), float(kk2)
            else:
                logger.info(f"BA: rejected intrinsics f={f:.1f} k={kk:.4f}")
        for pi, t in enumerate(pts):
            t.xyz = X[pi].copy()
        after = float(np.sqrt(np.mean(res ** 2)))
        self._ba_trace_call("finish", ba_id, res, cost, intr, cams, cam_ids, before, after)
        if rest:
            self.triangulate(cams, views, rest, only_new=False)
        logger.info(f"BA: {nv} views, {npt} points, {nc} cams, rms {before:.2f} → {after:.2f}px f={[round(cams[c].f) for c in cam_ids]} k={[round(cams[c].k,4) for c in cam_ids]}")
        if self._diagnostics is not None:
            self._diagnostics.bundle_adjust_event(npt, after)
        return after

    @staticmethod
    def _lens_family(cams, views) -> Tuple[float, float, float]:
        """(focal / long side, k1, k2) the placed photos agree on: the middle value, each
        photo counted once."""
        use = [cams[v.camera_id] for v in views if v.registered] or list(cams.values())
        return (float(np.median([c.f / max(c.width, c.height) for c in use])),
                float(np.median([c.k for c in use])), float(np.median([c.k2 for c in use])))

    def _borrow_lens(self, cams, views, vid) -> None:
        """A photo about to be placed whose lens no placed photo uses yet starts from the lens
        the placed photos agree on (no EXIF, every photo its own size)."""
        cam = cams[views[vid].camera_id]
        if cam.f_prior or any(v.registered and v.camera_id == cam.id for v in views):
            return
        r, k, k2 = self._lens_family(cams, views)
        cam.f, cam.k, cam.k2 = r * max(cam.width, cam.height), k, k2

    def filter_points(self, cams, views, tracks) -> int:
        """Drop observations that disagree with their point, then points left with < 2 views.
        Vectorised: every registered view projects all of its points in one call."""
        live = [t for t in tracks if t.xyz is not None]
        if not live:
            if self._diagnostics is not None:
                self._diagnostics.filter_event(0, 0, 0)
            return 0
        before_obs = sum(len(t.obs) for t in live)
        by_view: Dict[int, List[Tuple[int, int]]] = {}
        for ti, t in enumerate(live):
            for vid, kp in t.obs.items():
                if views[vid].registered:
                    by_view.setdefault(vid, []).append((ti, kp))
        bad: Dict[int, List[int]] = {}
        err_sum = np.zeros(len(live)); err_n = np.zeros(len(live), dtype=np.int64)
        for vid, items in by_view.items():
            v = views[vid]
            ti = np.fromiter((a for a, _ in items), dtype=np.int64, count=len(items))
            kp = np.fromiter((b for _, b in items), dtype=np.int64, count=len(items))
            X = np.array([live[k].xyz for k in ti])
            px, z = project(cams[v.camera_id], v.rvec, v.tvec, X)
            e = np.linalg.norm(px - v.keypoints[kp], axis=1)
            ok = (z > 0) & (e <= self.max_reproj_px)
            np.add.at(err_sum, ti[ok], e[ok]); np.add.at(err_n, ti[ok], 1)
            for k in ti[~ok]:
                bad.setdefault(int(k), []).append(vid)
        for k, vids in bad.items():
            for vid in vids:
                live[k].obs.pop(vid, None)
        if bad and self._index is not None:
            self._index = None                      # observations changed: index them again
        removed = 0
        for k, t in enumerate(live):
            if err_n[k] < 2:
                t.xyz = None
                removed += 1
            else:
                t.error = float(err_sum[k] / err_n[k])
        after_obs = sum(len(t.obs) for t in live)
        if self._diagnostics is not None:
            self._diagnostics.filter_event(len(live), before_obs - after_obs, removed)
        return removed

    def colorize(self, views, tracks):
        for t in tracks:
            if t.xyz is None:
                continue
            cols = [views[v].colors[k] for v, k in t.obs.items() if views[v].registered]
            t.color = np.median(np.array(cols), axis=0).astype(np.uint8)

    # -- run -------------------------------------------------------------------
    # Every feature is kept in memory for matching. As float32 that's 512 bytes: 714 photos
    # at 16,000 features each is 5.8 GB, more than a 16 GB PC has free with Alignner and a
    # browser open, so the line-up slowed to a crawl after the features step. Sets whose
    # features would pass feature_memory keep them in one byte per number (128 bytes a
    # feature, 714 photos: 1.5 GB, all 16,000 kept); only sets too big even then (about
    # 1,000+ photos at 16,000) get fewer features per photo.
    feature_memory = 2.0e9

    def _feature_plan(self, n: int) -> Tuple[bool, int]:
        """(one byte per number?, features per photo) for a set of n photos."""
        if self.detector_name == "orb" or n <= 0:
            return False, self.max_features
        if n * self.max_features * 128 * 4 <= self.feature_memory:
            return False, self.max_features
        cap = int(self.feature_memory // (n * 128)) // 500 * 500
        return True, max(2000, min(self.max_features, cap))

    def _feature_cap(self, n: int) -> int:
        return self._feature_plan(n)[1]

    _scale = None
    _scale_args: dict = {}
    _store = None
    _chooser = None
    _look = None

    def _scale_plan(self, n: int):
        if type(self) is not IncrementalSfM or self.detector_name == "orb" or self.diagnostics_dir:
            return None
        from .scale_plan import make_plan
        plan = make_plan(n, max_features=self.max_features, exhaustive_limit=self.exhaustive_limit, **self._scale_args)
        if plan is not None and self.sequential_window != 12 and self.sequential_window > 0:
            w = self.sequential_window              # the user's own reach: same spread, scaled to it
            plan.near = tuple(sorted({max(1, round(d * w / 8)) for d in plan.near} | {1, 2}))
        return plan

    def run(self, paths: List[str]) -> Reconstruction:
        """Align the photos. Big sets (100 photos and more) take the scalable route."""
        plan = self._scale_plan(len(paths))
        if plan is None:
            return self._run_sized(paths)
        keep = {k: self.__dict__.get(k) for k in ("max_features", "feature_max_side", "index_memory", "index_memory_kept")}
        try:
            self._scale = plan
            self._p(0.0, plan.describe())
            if plan.feature_cap:
                self.max_features = plan.feature_cap
            if plan.feature_side:
                self.feature_max_side = min(self.feature_max_side, plan.feature_side)
            self.index_memory = min(self.index_memory, plan.index_bytes)
            self.index_memory_kept = min(self.index_memory_kept, plan.index_bytes)
            if plan.disk:
                from .disk_store import DiskStore
                try:
                    self._store = DiskStore()
                except OSError:
                    self._store = None
            rec = self._run_sized(paths)
            rec.log.append(plan.describe())
            return rec
        finally:
            for k, v in keep.items():
                if v is None:
                    self.__dict__.pop(k, None)
                else:
                    self.__dict__[k] = v
            self._scale = self._store = self._chooser = self._look = None

    def _run_sized(self, paths: List[str]) -> Reconstruction:
        """Align the photos (see _run_sets); big sets with compact features, and fewer
        per photo only when even compact ones wouldn't fit."""
        full = self.max_features
        compact, cap = self._feature_plan(len(paths))
        if self._store is not None:
            compact, cap = True, full           # on disk: bytes, and no need to drop features for RAM
        note = None
        if compact:
            gb = len(paths) * cap * 128 / 1e9
            note = (f"{len(paths)} photos: features kept compact (one byte per number, about {gb:.1f} GB)"
                    + (f", {cap:,} per photo instead of {full:,} so they fit in memory" if cap < full else
                       f", all {full:,} per photo"))
            self._p(0.0, note)
        self.max_features, self._compact = cap, compact
        try:
            rec = self._run_sets(paths)
        finally:
            self.max_features, self._compact = full, False
        if note:
            rec.log.insert(0, note)
        return rec

    def _run_sets(self, paths: List[str]) -> Reconstruction:
        """Align the photos. With affine="auto", small sets (≤ 10 photos, usually
        far apart) use wide-angle (affine-simulated) features from the start.
        Other small captures retry below 95 % registration. Large captures retry
        only when the unresolved photo frontier and its feature-expansion neighbours
        remain within explicit bounds; unaffected photo features are reused."""
        if self.affine_mode != "auto" or self.detector_name == "orb":
            return self._run(paths)
        if len(paths) <= 10:
            # few photos, usually far apart: wide-angle at once
            self.affine = True
            return self._run(paths)
        # Shots of an edited video start with normal features too: each shot is a run of
        # close frames, and the cuts are bridged by the retrieval pairs. Wide-angle features
        # from the start (as before) were 4x slower and, on cut-up walk-round clips, put
        # most cameras in the wrong spot; they stay as the retry when too few get placed.
        footage = len({self._shot_of(p_) for p_ in paths} - {None}) >= 2
        retry_max = 160 if footage else 120
        # The retry is a second full line-up. Shown as one: the first try never says "Done"
        # (the bar used to reach 100 % and then start again from 0 with no word why), the
        # second is labelled, and "Done" comes once, for the result that is kept.
        report = self._progress
        first_end: List[Tuple[float, str]] = []

        def first_try(f, m):
            if f >= 1.0:
                first_end.append((f, m))         # held back: there may be a second try
            else:
                report(f, m)
        self.affine = False
        self._progress = first_try if report else None
        first, err = None, None
        try:
            first = self._run(paths)
            # Small object/product captures are cheap enough to retry, and a partial
            # 70 % solution (e.g. 14/20 cameras) is not a satisfactory final alignment.
            # Large sets keep the lower rescue threshold because a second full pass is costly.
            retry_fraction = 0.95 if (not self.rescue or len(paths) <= 60) else 0.5
            if len(paths) > retry_max:
                # A second full wide-angle pass is too expensive for a large capture.
                # Permit it only when the unresolved frontier is small enough that
                # _retry_plan can reuse nearly all ordinary features and widen only
                # the missing photos plus their immediate neighbours.
                if not self._large_retry_allowed(paths, first):
                    if first is None:
                        raise err
                    if len(first.registered_views) < len(first.views):
                        first.log.append("wide-angle retry skipped: large capture exceeds the bounded rescue frontier")
                    if report and first_end:
                        report(*first_end[-1])
                    return first
            elif len(first.registered_views) >= retry_fraction * len(first.views):
                if report and first_end:
                    report(*first_end[-1])
                return first
        except ValueError as e:
            err = e
        finally:
            self._progress = report
        if len(paths) > retry_max and first is None:
            raise err
        self.affine = True
        note = (f"only {len(first.registered_views)}/{len(first.views)} photos placed" if first else "no start pair")
        # Only the photos the first try left out (and their neighbours, to bridge to them) get
        # the slow wide-angle features; the rest keep the features they have, and the second
        # try starts from photos the first one placed. Shoe set (92 photos): same 70 placed,
        # the whole line-up about half the time.
        self._wide_only, self._reuse_features, self._start_in = self._retry_plan(paths, first)
        if report:
            report(0.0, (f"Only {len(first.registered_views)} of {len(first.views)} photos placed" if first
                         else "No pair of photos to start from")
                   + ", so lining up once more with wide-angle features (try 2 of 2, slower)…")
            self._progress = lambda f, m: (report(f, "Try 2 of 2 · " + m) if f < 1.0 else None)
        try:
            second = self._run(paths)
        except ValueError:
            if first is None:
                raise
            first.log.insert(0, f"{note} — retried with wide-angle features, which placed none: kept the first try")
            if report:
                report(1.0, self._done_message(first) + " · kept the first try")
            return first
        finally:
            self.affine = False
            self._progress = report
            self._wide_only = self._reuse_features = self._start_in = None
        second.log.insert(0, f"{note} — retried with wide-angle features")
        if first is None or len(second.registered_views) > len(first.registered_views):
            if report:
                report(1.0, self._done_message(second) + " · from the wide-angle try")
            return second
        first.log.insert(0, f"{note} — retried with wide-angle features ({len(second.registered_views)} placed): "
                            "kept the first try")
        if report:
            report(1.0, self._done_message(first) + " · kept the first try")
        return first

    def _large_retry_allowed(self, paths: List[str], first: Optional["Reconstruction"]) -> bool:
        """Bound the extra wide-angle pass on large sets to a genuinely small frontier.

        The retry still matches the complete set, but _retry_plan reuses ordinary
        features for every photo outside the frontier. Keep both the unresolved
        photos and the expanded (missing + neighbour) feature set bounded.
        """
        wide, _, placed = self._retry_plan(paths, first)
        if not wide or not placed:
            return False
        missing = len(paths) - len(placed)
        return (missing <= max(24, int(len(paths) * 0.15))
                and len(wide) <= max(36, int(len(paths) * 0.30)))

    def _retry_plan(self, paths: List[str], first: Optional["Reconstruction"], reach: int = 1):
        """What the wide-angle retry redoes: (photos that get wide-angle features, features
        to keep for the others, photos to start from). All None (redo everything, as
        before) when there's no first try to build on."""
        feats = getattr(self, "_features_of", None) or {}
        if first is None or not feats or not first.registered_views:
            return None, None, None
        placed = {getattr(v, "path", None) for v in first.registered_views} - {None}
        if not placed:
            return None, None, None
        left = [k for k, p_ in enumerate(paths) if p_ not in placed]
        wide = {paths[k + d] for k in left for d in range(-reach, reach + 1) if 0 <= k + d < len(paths)}
        keep = {p_: r for p_, r in feats.items() if p_ not in wide and not isinstance(r, str)}
        return wide, keep, placed

    @staticmethod
    def _done_message(rec: "Reconstruction") -> str:
        st = rec.stats()
        extra = f", {st['components']} components" if st.get("components", 1) > 1 else ""
        return (f"Done: {st['registered']}/{st['images']} images, {st['points']} points, "
                f"{st['mean_reprojection_error_px'] or 0:.2f}px mean error{extra}")

    def _run(self, paths: List[str]) -> Reconstruction:
        # OpenCV's random numbers (FLANN trees, RANSAC) are per thread and carry over from
        # whatever ran before: start from the same state so a set always aligns the same way
        cv2.setRNGSeed(0)
        self.log = []
        self._gauge = None
        self._registration_run_count += 1
        self._registration_last_termination_reason = None
        from src.versions import library_versions
        self._note(library_versions())
        self._said_ba_cap = False
        if self.diagnostics_dir:
            diagnostics_path = Path(self.diagnostics_dir)
            if self._registration_run_count > 1:
                diagnostics_path = diagnostics_path / f"run_{self._registration_run_count:02d}"
            self._diagnostics = TrackDiagnostics(diagnostics_path, paths, self)
            self._registration_trace = RegistrationTrace(
                diagnostics_path / "registration_attempts.jsonl",
                run_pass=self._registration_run_count)
            try:
                self._ba_trace = BundleAdjustmentTrace(diagnostics_path / "bundle_adjustment.jsonl")
            except Exception as exc:
                self._ba_trace = None
                logger.warning("Bundle-adjustment diagnostics unavailable: %s", exc)
        else:
            self._diagnostics = None
            self._registration_trace = None
            self._ba_trace = None
        cams, views = self.extract(paths)
        trim_memory()                            # freed decode and SIFT buffers back to the OS
        if len(views) < 2:
            raise ValueError("Need at least two readable images with features.")
        pairs = self.match(cams, views)
        tracks = self.build_tracks(views, pairs, diagnostics=self._diagnostics)
        trim_memory()
        if self._diagnostics is not None:
            self._diagnostics.stage_snapshot('after_track_build', tracks, views, cams)
        self._note(f"{len(tracks)} feature tracks across {len(views)} images")
        if pairs and not self.focal_override and not any(c.f_prior for c in cams.values()):
            guess = {c: cam.f for c, cam in cams.items()}
            self._sweep_focal(cams, views, pairs, tracks)
            if self.loop_check and self._lens_moved(guess, cams):
                pairs = self._recheck_pairs(cams, views)
                tracks = self.build_tracks(views, pairs, diagnostics=self._diagnostics)
        built = False
        if pairs and self._scale is not None and self._scale.clusters:
            built = self._build_in_parts(cams, views, tracks, pairs)
        if not built and (not pairs or not self.initialize(cams, views, pairs, tracks)):
            raise ValueError("Could not find a pair of photos with enough overlap and parallax to start. "
                             "Capture with more overlap (60–80 %) and move between shots instead of rotating in place.")
        if self._diagnostics is not None:
            self._diagnostics.stage_snapshot('after_initialization', tracks, views, cams)
        self._pnp_tried, self._bar = {}, None
        self._ba_stage = "incremental_growth"
        self._grow(cams, views, tracks)
        placed = len([v for v in views if v.registered])
        if self.rescue and placed < len(views) and self.detector_name != "orb":
            placed -= self.split_false_joins(cams, views, tracks)
            early = {v.id for v in views if v.registered}
            rescue = Rescue(self, cams, views, tracks, pairs)
            got = rescue.run(lambda: self._grow(cams, views, tracks))
            if got and self.settle:
                for _ in range(3):
                    late = [v.id for v in views if v.registered and v.id not in early]
                    moved, out = rescue.recheck(late)
                    if not moved and not out:
                        break
                    self._note(f"checked against their best matches: {moved} photo(s) moved to where they fit, "
                               f"{out} left out")
                    if not moved or not rescue.missing():
                        break
                    got += rescue.run(lambda: self._grow(cams, views, tracks))     # the way may be open now
                # A sparse verified-pair graph can leave an initially registered camera
                # unchallenged: the ordinary rescue recheck above only revisits late
                # placements. For small scans, independently recheck every placed view
                # against its strongest neighbours before final refinement. Keep this
                # bounded to small captures; large sets use the indexed odd-camera pass.
                if len(views) <= 60 and len(pairs) < 2 * len(views):
                    # Recheck the complete placed set after every rescue wave, not just once.
                    # A global recheck can reject several misplaced cameras; the subsequent
                    # rescue wave may then place their replacements (or other newly reachable
                    # photos). Those new poses must be checked too, otherwise the final model
                    # can still contain a camera that was never challenged by the strong graph.
                    for validation_round in range(3):
                        all_placed = [v.id for v in views if v.registered]
                        moved, out = rescue.recheck(all_placed)
                        if not moved and not out:
                            break
                        self._note(
                            f"checked the full sparse match graph (round {validation_round + 1}): "
                            f"{moved} photo(s) moved, {out} left out"
                        )
                        if rescue.missing():
                            got += rescue.run(lambda: self._grow(cams, views, tracks))
                odd = [i for i in odd_camera_ids(views, tracks, gauge=self._gauge) if views[i].registered]
                if odd:
                    moved, out = rescue.recheck(odd)
                    if moved or out:
                        self._note(f"checked cameras that stood apart from their neighbours: "
                                   f"{moved} photo(s) moved to where they fit, {out} left out")
                n = rescue.settle([v.id for v in views if v.registered and v.id not in early])
                if n:
                    self._note(f"pulled the joints tight with {n} links between neighbouring photos")
            rescue.wide.clear()
            got = sum(v.registered for v in views) - placed
            self._note(f"rescue: {placed}/{len(views)} placed at first, {got} more after a closer look")
        elif self.rescue and self.settle and self.detector_name != "orb" and not self.affine \
                and 5 <= len(views) <= 60 and len(pairs) < 2 * len(views):
            # all placed, but hanging together by a thin ring of links: a small error in each adds up
            # on the way round. Wide-angle matching finds more links between neighbours.
            rescue = Rescue(self, cams, views, tracks, pairs)
            rescue.LEVELS = rescue.LEVELS[:1]                # one coarse level finds plenty here, much sooner
            n = rescue.settle([v.id for v in views], rounds=1, near=4)
            if n:
                self._note(f"few links between the photos: added {n} more between neighbours")
            rescue.wide.clear()
        # final refinement: converged tightly (intermediate ones stop at 0.1 % gain)
        if self.complete and len(views) <= 50:
            self._p(0.92, "Completing tracks…")
            added = self.complete_tracks(cams, views, tracks)
            self._note(f"track completion: {added:,} more observations of existing points")
        elif self.complete:
            self._note("track completion skipped (set larger than 50 images — keeps final steps fast)")
            if self._diagnostics is not None:
                self._diagnostics.stage_snapshot("after_track_completion", tracks, views, cams)
        cut = self.split_false_joins(cams, views, tracks)
        if cut:
            self._note(f"took out {cut} photo(s) that look-alike parts had put in the wrong place")
            self._pnp_tried = {}
            self._grow(cams, views, tracks)          # they may now fit in the right spot
            again = self.split_false_joins(cams, views, tracks)
            if again:
                self._note(f"took out {again} photo(s) that look-alike parts had put in the wrong place")
        extras = self._keep_leftover_groups(cams, views, tracks, pairs)
        if getattr(self, "_split_lenses", False):
            self._split_cameras(cams, views)
        self._p(0.96, "Final refinement of all cameras and points…")
        self._ba_stage = "final_refinement"
        for _ in range(1):                          # was 2
            self.bundle_adjust(cams, views, tracks, max_nfev=40, tol=1e-4)  # was 80 / 1e-5
            self.filter_points(cams, views, tracks)
            self.triangulate(cams, views, tracks)
            if self.drop_loose(cams, views, tracks):
                self._note("left out photo(s) hardly any point agreed with")
        odd = drop_odd_cameras(views, tracks, gauge=self._gauge)
        if odd:
            names = [Path(views[i].path).name for i in odd]
            self._note(f"left out {len(odd)} photo(s) that stood far from their neighbours: "
                       + ", ".join(names[:10]) + ("…" if len(names) > 10 else ""))
            self.filter_points(cams, views, tracks)
        self.filter_points(cams, views, tracks)
        self.colorize(views, tracks)
        for extra in extras:
            self._ba_stage = "extra_component_refinement"
            self.bundle_adjust(extra.cameras, extra.views, extra.tracks, max_nfev=40, tol=1e-4)
            self.filter_points(extra.cameras, extra.views, extra.tracks)
            self.colorize(extra.views, extra.tracks)
        trim_memory()
        if self._diagnostics is not None:
            self._diagnostics.stage_snapshot('final', tracks, views, cams)
        rec = Reconstruction(cameras=cams, views=views, tracks=tracks, pairs=pairs, log=self.log, extra=extras)
        kept = rec.placed_paths()
        unreg = [Path(v.path).name for v in views if v.path not in kept]
        if extras:
            names = []
            for extra in extras:
                names.append(", ".join(Path(v.path).name for v in extra.registered_views[:6])
                             + ("…" if len(extra.registered_views) > 6 else ""))
            self._note(f"kept {sum(len(e.registered_views) for e in extras)} photo(s) as "
                       f"{len(extras)} separate component(s) that could not be joined: "
                       + "; ".join(names))
        if unreg:
            self._note(f"{len(unreg)} image(s) could not be placed: {', '.join(unreg[:10])}{'…' if len(unreg) > 10 else ''}")
        for msg in weak_alignment_warnings(cams, views, pairs, exhaustive_limit=self.exhaustive_limit):
            self._note(msg)
        self._p(1.0, self._done_message(rec))
        if self._diagnostics is not None:
            self._diagnostics.finalize(tracks, views, cams, pairs, self.log)
        if self._registration_trace is not None:
            self._registration_trace.finalize(
                views=views, termination_reason=self._registration_last_termination_reason or "run_completed")
        return rec

    def _groups_among(self, ids, pairs) -> List[List[int]]:
        """Connected groups of photo ids, linked by verified pairs."""
        parent = {i: i for i in ids}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        inside = set(ids)
        for p in pairs:
            if p.i in inside and p.j in inside:
                ra, rb = find(p.i), find(p.j)
                if ra != rb:
                    parent[rb] = ra
        groups: Dict[int, List[int]] = {}
        for i in ids:
            groups.setdefault(find(i), []).append(i)
        return [g for g in groups.values() if len(g) >= 2]

    def _align_group(self, cams, views, pairs, ids: List[int]) -> Optional[Reconstruction]:
        """Line up one leftover group from the matches already found. View ids are packed
        from 0 so the copy is a reconstruction of its own."""
        ids = sorted(ids)
        index = {old: new for new, old in enumerate(ids)}
        sub_views = [View(index[i], views[i].path, views[i].camera_id, views[i].keypoints,
                          views[i].descriptors, views[i].colors, base=views[i].base) for i in ids]
        sub_pairs = [replace(p, i=index[p.i], j=index[p.j]) for p in pairs if p.i in index and p.j in index]
        if not sub_pairs:
            return None
        sub_cams = {c: replace(cam) for c, cam in cams.items()}
        tracks = self.build_tracks(sub_views, sub_pairs)
        keep = (self._gauge, getattr(self, "_pnp_tried", {}), getattr(self, "_bar", None),
                self._progress, getattr(self, "_diagnostics", None))
        self._gauge, self._pnp_tried, self._bar, self._progress, self._diagnostics = None, {}, None, None, None
        try:
            if not self.initialize(sub_cams, sub_views, sub_pairs, tracks):
                return None
            self._grow(sub_cams, sub_views, tracks)
            self.split_false_joins(sub_cams, sub_views, tracks)
            if sum(v.registered for v in sub_views) < 2:
                return None
            self._refine_all(sub_cams, sub_views, tracks)
            self.filter_points(sub_cams, sub_views, tracks)
            self.colorize(sub_views, tracks)
            return Reconstruction(cameras=sub_cams, views=sub_views, tracks=tracks, pairs=sub_pairs)
        finally:
            self._gauge, self._pnp_tried, self._bar, self._progress, self._diagnostics = keep

    def _reconstruction_from_part(self, part, pairs) -> Optional[Reconstruction]:
        """A solved leftover part, packed as its own reconstruction."""
        ids = [i for i in part.ids() if part.views[i].registered]
        if len(ids) < 2:
            return None
        index = {old: new for new, old in enumerate(ids)}
        sub_views = []
        for old in ids:
            v = part.views[old]
            sub_views.append(View(index[old], v.path, v.camera_id, v.keypoints, v.descriptors, v.colors,
                                  None if v.rvec is None else np.array(v.rvec, copy=True),
                                  None if v.tvec is None else np.array(v.tvec, copy=True), v.base))
        sub_tracks = []
        for t in part.tracks:
            obs = {index[vid]: kp for vid, kp in t.obs.items() if vid in index}
            if len(obs) >= 2:
                sub_tracks.append(Track(obs=obs, xyz=None if t.xyz is None else np.array(t.xyz, copy=True),
                                        color=None if t.color is None else np.array(t.color, copy=True),
                                        error=t.error))
        sub_pairs = [replace(p, i=index[p.i], j=index[p.j]) for p in pairs if p.i in index and p.j in index]
        sub_cams = {c: replace(cam) for c, cam in part.cams.items()}
        self.filter_points(sub_cams, sub_views, sub_tracks)
        self.colorize(sub_views, sub_tracks)
        if sum(v.registered for v in sub_views) < 2:
            return None
        return Reconstruction(cameras=sub_cams, views=sub_views, tracks=sub_tracks, pairs=sub_pairs)

    def _try_join_part(self, rescue, part) -> bool:
        """Join a leftover part onto the main model when the object (or the room) holds them."""
        if len(rescue.ids()) < 2 or len(part.ids()) < 2:
            return False
        fit = rescue._fit_onto(part)
        if fit is None:
            return False
        return bool(rescue._attach(part, fit[1]))

    def _keep_leftover_groups(self, cams, views, tracks, pairs) -> List[Reconstruction]:
        """After a false join is split, keep the photos that were taken out.

        First try to join a rebuilt group onto the main model through the shared object.
        If that is not certain, keep the group as its own component and say so."""
        extras: List[Reconstruction] = []
        if not self.rescue:
            return extras
        missing = [v.id for v in views if not v.registered]
        if len(missing) < 2:
            return extras
        self._p(0.94, f"Keeping {len(missing)} photo(s) that were split off or left out")
        kept_paths = set()
        rescue = Rescue(self, cams, views, tracks, pairs)
        try:
            for part in rescue._solve_parts(set(missing)):
                if self._try_join_part(rescue, part):
                    kept_paths.update(views[i].path for i in part.ids() if views[i].registered)
                    continue
                extra = self._reconstruction_from_part(part, pairs)
                if extra is not None:
                    extras.append(extra)
                    kept_paths.update(v.path for v in extra.registered_views)
                    self._note(f"{len(extra.registered_views)} photo(s) fit together as a part of their own")
        finally:
            rescue.wide.clear()
        still = [v.id for v in views if not v.registered and v.path not in kept_paths]
        for group in self._groups_among(still, pairs):
            extra = self._align_group(cams, views, pairs, group)
            if extra is None:
                continue
            extras.append(extra)
            self._note(f"{len(extra.registered_views)} photo(s) fit together as a part of their own")
        return extras

    def _grow(self, cams, views, tracks) -> int:
        """Place photo after photo until none fits; refine along the way."""
        if self._scale is not None and getattr(self, "_may_place", None) is None:
            return self._scalable_grow(cams, views, tracks)
        return self._indexed(views, tracks, self._grow_steps, cams, views, tracks)

    def _build_in_parts(self, cams, views, tracks, pairs) -> bool:
        from .hier_sfm import reconstruct
        return reconstruct(self, cams, views, tracks, pairs, self._scale)

    def _scalable_grow(self, cams, views, tracks) -> int:
        from .scalable_grow import grow
        return grow(self, cams, views, tracks, self._scale, workers=getattr(self, "_grow_workers", self._scale.cores))

    def _grow_steps(self, cams, views, tracks) -> int:
        n_total, since_global, placed = len(views), 0, 0
        while True:
            vid = self.register_next(cams, views, tracks)
            if vid is None:
                if not since_global:
                    break
                # refine everything once, then see whether that lets another photo in
                self._refine_all(cams, views, tracks)
                since_global = 0
                self._pnp_tried = {}
                continue
            placed += 1
            self.triangulate(cams, views, tracks)
            if self._diagnostics is not None:
                self._diagnostics.stage_snapshot(f'after_registration_{vid}', tracks, views, cams)
            neigh = self._near(views, tracks, vid, 8)
            self.bundle_adjust(cams, views, tracks, view_ids=[vid] + neigh, refine_intrinsics=False, max_nfev=25,
                               max_points=6000)
            since_global += 1
            nreg = len([v for v in views if v.registered])
            if since_global >= max(5, nreg // 5):
                self._refine_all(cams, views, tracks)
                since_global = 0
            self._p(0.5 + 0.3 * nreg / n_total, f"Registered {nreg}/{n_total} images")
        return placed

    def _refine_all(self, cams, views, tracks):
        # a part of a few photos can't tell the lens from the shape: it keeps the lens it was given
        self.bundle_adjust(cams, views, tracks, max_nfev=40, refine_intrinsics=not getattr(self, "_hold_lens", False))
        self.filter_points(cams, views, tracks)
        self.triangulate(cams, views, tracks)
        if self._diagnostics is not None:
            nreg = len([v for v in views if v.registered])
            self._diagnostics.stage_snapshot(f'after_global_refinement_{nreg}', tracks, views, cams)

    @staticmethod
    def _neighbours(views, tracks, vid, k) -> List[int]:
        count: Dict[int, int] = {}
        for t in tracks:
            if t.xyz is not None and vid in t.obs:
                for o in t.obs:
                    if o != vid and views[o].registered:
                        count[o] = count.get(o, 0) + 1
        return [o for o, _ in sorted(count.items(), key=lambda kv: -kv[1])[:k]]


# ─────────────────────────────────────────────────────────────── COLMAP export


def _qvec(rvec) -> np.ndarray:
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x = math.copysign(x, R[2, 1] - R[1, 2])
    y = math.copysign(y, R[0, 2] - R[2, 0])
    z = math.copysign(z, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def _inner_rect(cam: Camera) -> Tuple[int, int, int, int]:
    """Largest axis-aligned rectangle (x0, y0, x1, y1) of the undistorted frame that holds
    only real image pixels (no black border). Found by shrinking whichever edge still
    touches the border, on a reduced-size validity mask."""
    w, h = cam.width, cam.height
    s = min(1.0, 700 / max(w, h))
    sw, sh = max(8, int(round(w * s))), max(8, int(round(h * s)))
    K = np.array([[cam.f * s, 0, cam.cx * s], [0, cam.f * s, cam.cy * s], [0, 0, 1]], np.float64)
    mask = cv2.undistort(np.full((sh, sw), 255, np.uint8), K, np.array([cam.k, cam.k2, 0, 0], np.float64), None, K,)
    valid = mask > 250
    x0, y0, x1, y1 = 0, 0, sw, sh
    while x1 - x0 > sw // 3 and y1 - y0 > sh // 3:
        bad = {"top": int((~valid[y0, x0:x1]).sum()), "bottom": int((~valid[y1 - 1, x0:x1]).sum()),
               "left": int((~valid[y0:y1, x0]).sum()), "right": int((~valid[y0:y1, x1 - 1]).sum())}
        edge = max(bad, key=bad.get)
        if bad[edge] == 0:
            break
        if edge == "top": y0 += 1
        elif edge == "bottom": y1 -= 1
        elif edge == "left": x0 += 1
        else: x1 -= 1
    # back to full resolution, one reduced pixel inside for safety
    X0, Y0 = int(np.ceil((x0 + 1) / s)), int(np.ceil((y0 + 1) / s))
    X1, Y1 = int(np.floor((x1 - 1) / s)), int(np.floor((y1 - 1) / s))
    return max(0, X0), max(0, Y0), min(w, max(X1, X0 + 16)), min(h, max(Y1, Y0 + 16))


def export_colmap(rec: Reconstruction, out_dir: str, *, undistort_threshold: float = 0.005,
                  copy_images: bool = True, extra_points=None, color_correction=None,
                  model: int = 0) -> dict:
    """
    Write a COLMAP model Brush / gsplat / Nerfstudio can train on:

        out_dir/images/…            original photos (byte-for-byte), or
                                    undistorted copies when lens distortion
                                    is significant
        out_dir/sparse/0/cameras.{bin,txt}
        out_dir/sparse/0/images.{bin,txt}
        out_dir/sparse/0/points3D.{bin,txt}

    Extra components that could not be joined are written beside it as sparse/1,
    sparse/2, … so those photos are kept instead of dropped.

    Cameras are written as PINHOLE (what splat trainers expect). If the
    estimated radial distortion is non-negligible the images are undistorted
    so that PINHOLE is exact.

    extra_points: optional (points Nx3, colors Nx3 uint8), e.g. a dense
    cloud, appended to points3D without tracks so trainers start from it.

    color_correction: optional {view id: (2,3) RGB [gain; offset]} from
    src.color.estimate_color_correction — evens out exposure between photos.
    """
    out = Path(out_dir)
    img_dir = out / "images"
    sp = out / "sparse" / str(model)
    img_dir.mkdir(parents=True, exist_ok=True)
    sp.mkdir(parents=True, exist_ok=True)

    reg = rec.registered_views
    used_cams = sorted({v.camera_id for v in reg})
    undistort = {c: abs(rec.cameras[c].k) + abs(rec.cameras[c].k2) > undistort_threshold for c in used_cams}
    names: Dict[int, str] = {}
    seen = set()
    for v in reg:
        name = Path(v.path).name
        base, ext = Path(name).stem, Path(name).suffix
        k = 1
        while name.lower() in seen:
            name = f"{base}_{k}{ext}"
            k += 1
        seen.add(name.lower())
        names[v.id] = name

    # Undistorting bends the frame, leaving black curved borders. Trainers (Brush, gsplat)
    # treat those as real black pixels and grow junk at the edges, so crop every undistorted
    # camera to its largest fully-valid rectangle (RealityScan's "inner region").
    crop = {c: (_inner_rect(rec.cameras[c]) if undistort[c] else
                (0, 0, rec.cameras[c].width, rec.cameras[c].height)) for c in used_cams}

    def out_cam(c: int):
        cam = rec.cameras[c]; x0, y0, x1, y1 = crop[c]
        return x1 - x0, y1 - y0, cam.f, cam.cx - x0, cam.cy - y0

    def undistorted_px(cam: Camera, px: np.ndarray, c: int) -> np.ndarray:
        n = undistort_points(cam, px)
        return np.stack([cam.f * n[:, 0] + cam.cx - crop[c][0], cam.f * n[:, 1] + cam.cy - crop[c][1]], axis=1)

    if copy_images:
        for v in reg:
            cam = rec.cameras[v.camera_id]
            dst = img_dir / names[v.id]
            gb = (color_correction or {}).get(v.id)
            if undistort[v.camera_id] or gb is not None:
                img = cv2.imread(v.path, cv2.IMREAD_UNCHANGED)          # keeps a transparent background
                if img.ndim == 2:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                if undistort[v.camera_id]:
                    K = cam.K()
                    img = cv2.undistort(img, K, np.array([cam.k, cam.k2, 0, 0], dtype=np.float64), None, K)
                    x0, y0, x1, y1 = crop[v.camera_id]
                    img = img[y0:y1, x0:x1]
                if gb is not None:
                    from .color import apply_correction
                    img = apply_correction(img, gb)
                cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 97])
            else:
                shutil.copy2(v.path, dst)
        # things you marked to leave out: a masks/ folder (white = use, black = ignore) that
        # Brush reads, cut and undistorted exactly like its photo
        for v in reg:
            keep = ignore.load_keep(v.path)
            if keep is None:
                continue
            cam = rec.cameras[v.camera_id]
            m = keep.astype(np.uint8) * 255
            if m.shape != (cam.height, cam.width):
                m = cv2.resize(m, (cam.width, cam.height), interpolation=cv2.INTER_NEAREST)
            if undistort[v.camera_id]:
                K = cam.K()
                m = cv2.undistort(m, K, np.array([cam.k, cam.k2, 0, 0], dtype=np.float64), None, K)
                x0, y0, x1, y1 = crop[v.camera_id]
                m = m[y0:y1, x0:x1]
            md = out / "masks"
            md.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(md / (Path(names[v.id]).stem + ".png")), np.where(m > 127, 255, 0).astype(np.uint8))

    # point ids and per-image 2D lists
    pts = rec.points
    pid = {id(t): n + 1 for n, t in enumerate(pts)}
    kp_to_pid: Dict[int, Dict[int, int]] = {}
    for t in pts:
        for vid, kp in t.obs.items():
            if rec.views[vid].registered:
                kp_to_pid.setdefault(vid, {})[kp] = pid[id(t)]

    img_id = {v.id: n + 1 for n, v in enumerate(reg)}
    image_rows = []
    for v in reg:
        cam = rec.cameras[v.camera_id]
        mapping = kp_to_pid.get(v.id, {})
        # write only the keypoints that belong to a 3D point (keeps files small)
        kps = sorted(mapping)
        px = v.keypoints[kps] if kps else np.zeros((0, 2))
        if undistort[v.camera_id] and len(px):
            px = undistorted_px(cam, px, v.camera_id)
            x0, y0, x1, y1 = crop[v.camera_id]
            inside = (px[:, 0] >= 0) & (px[:, 1] >= 0) & (px[:, 0] < x1 - x0) & (px[:, 1] < y1 - y0)
            px, kps = px[inside], [k for k, ok in zip(kps, inside) if ok]
        pts2d = [(float(px[n, 0]), float(px[n, 1]), mapping[k]) for n, k in enumerate(kps)]
        image_rows.append((img_id[v.id], _qvec(v.rvec), v.tvec, v.camera_id, names[v.id], pts2d, kps))

    # point tracks reference the 2D index inside each image's written list
    idx_in_image = {row[0]: {k: n for n, k in enumerate(row[6])} for row in image_rows}
    by_view = {v.id: img_id[v.id] for v in reg}

    ex_p = np.zeros((0, 3)) if extra_points is None else np.asarray(extra_points[0], dtype=np.float64)
    ex_c = np.zeros((0, 3), np.uint8) if extra_points is None else np.asarray(extra_points[1], dtype=np.uint8)

    # ---------- text
    with open(sp / "cameras.txt", "w") as f:
        f.write("# Camera list with one line of data per camera:\n#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        f.write(f"# Number of cameras: {len(used_cams)}\n")
        for c in used_cams:
            w_, h_, f_, cx_, cy_ = out_cam(c)
            f.write(f"{c} PINHOLE {w_} {h_} {f_:.17g} {f_:.17g} {cx_:.17g} {cy_:.17g}\n")
    with open(sp / "images.txt", "w") as f:
        f.write("# Image list with two lines of data per image:\n#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
                "#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        f.write(f"# Number of images: {len(image_rows)}\n")
        for iid, q, t, c, name, p2d, _ in image_rows:
            f.write(f"{iid} {q[0]:.17g} {q[1]:.17g} {q[2]:.17g} {q[3]:.17g} {t[0]:.17g} {t[1]:.17g} {t[2]:.17g} {c} {name}\n")
            f.write(" ".join(f"{x:.17g} {y:.17g} {p}" for x, y, p in p2d) + "\n")
    with open(sp / "points3D.txt", "w") as f:
        f.write("# 3D point list with one line of data per point:\n"
                "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        f.write(f"# Number of points: {len(pts) + len(ex_p)}\n")
        for t in pts:
            tr = [(by_view[v], idx_in_image[by_view[v]][kp]) for v, kp in t.obs.items() if v in by_view and kp in idx_in_image[by_view[v]]]
            col = t.color if t.color is not None else np.array([128, 128, 128])
            f.write(f"{pid[id(t)]} {t.xyz[0]:.17g} {t.xyz[1]:.17g} {t.xyz[2]:.17g} {int(col[0])} {int(col[1])} {int(col[2])} {t.error:.17g} "
                    + " ".join(f"{a} {b}" for a, b in tr) + "\n")
        for k, (x, c) in enumerate(zip(ex_p, ex_c)):
            f.write(f"{len(pts) + k + 1} {float(x[0]):.17g} {float(x[1]):.17g} {float(x[2]):.17g} {int(c[0])} {int(c[1])} {int(c[2])} 1.0\n")

    # ---------- binary (COLMAP's native format; most trainers prefer it)
    with open(sp / "cameras.bin", "wb") as f:
        f.write(struct.pack("<Q", len(used_cams)))
        for c in used_cams:
            w_, h_, f_, cx_, cy_ = out_cam(c)
            f.write(struct.pack("<iiQQ", c, 1, w_, h_))  # model 1 = PINHOLE
            f.write(struct.pack("<4d", f_, f_, cx_, cy_))
    with open(sp / "images.bin", "wb") as f:
        f.write(struct.pack("<Q", len(image_rows)))
        for iid, q, t, c, name, p2d, _ in image_rows:
            f.write(struct.pack("<i4d3di", iid, *q, *t, c))
            f.write(name.encode("utf-8") + b"\x00")
            f.write(struct.pack("<Q", len(p2d)))
            for x, y, p in p2d:
                f.write(struct.pack("<ddq", x, y, p))
    with open(sp / "points3D.bin", "wb") as f:
        f.write(struct.pack("<Q", len(pts) + len(ex_p)))
        for t in pts:
            tr = [(by_view[v], idx_in_image[by_view[v]][kp]) for v, kp in t.obs.items() if v in by_view and kp in idx_in_image[by_view[v]]]
            col = t.color if t.color is not None else np.array([128, 128, 128])
            f.write(struct.pack("<Q3d3Bd", pid[id(t)], *map(float, t.xyz), int(col[0]), int(col[1]), int(col[2]), float(t.error)))
            f.write(struct.pack("<Q", len(tr)))
            for a, b in tr:
                f.write(struct.pack("<ii", a, b))
        for k, (x, c) in enumerate(zip(ex_p, ex_c)):
            f.write(struct.pack("<Q3d3Bd", len(pts) + k + 1, float(x[0]), float(x[1]), float(x[2]), int(c[0]), int(c[1]), int(c[2]), 1.0))
            f.write(struct.pack("<Q", 0))

    # sparse point cloud for quick inspection
    with open(out / "sparse_points.ply", "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(pts)}\nproperty float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for t in pts:
            col = t.color if t.color is not None else (128, 128, 128)
            f.write(f"{t.xyz[0]:.6f} {t.xyz[1]:.6f} {t.xyz[2]:.6f} {int(col[0])} {int(col[1])} {int(col[2])}\n")

    info = {"path": str(out), "images": len(image_rows), "points": len(pts), "dense_points": len(ex_p), "cameras": len(used_cams),
            "undistorted": any(undistort.values()), "components": 1}
    extras = list(getattr(rec, "extra", None) or [])
    if extras and model == 0:
        n_img, n_pts = info["images"], info["points"]
        for k, extra in enumerate(extras, start=1):
            more = export_colmap(extra, out_dir, undistort_threshold=undistort_threshold,
                                 copy_images=copy_images, extra_points=None, color_correction=None, model=k)
            n_img += more["images"]
            n_pts += more["points"]
        info["images"] = n_img
        info["points"] = n_pts
        info["components"] = 1 + len(extras)
    return info


# ─────────────────────────────────────────────────────────────── reader (for tests / round trips)


_MODEL_IDS = {"SIMPLE_PINHOLE": 0, "PINHOLE": 1, "SIMPLE_RADIAL": 2, "RADIAL": 3, "OPENCV": 4}


def read_colmap_text(sparse_dir: str) -> dict:
    """COLMAP text model (cameras.txt, images.txt, points3D.txt), as exported by
    RealityScan, Metashape and others, in the same layout as read_colmap_bin."""
    sp = Path(sparse_dir)
    cams, imgs, pts = {}, {}, {}

    def rows(name):
        with open(sp / name, encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.strip() and not line.lstrip().startswith("#"):
                    yield line.rstrip("\n")
    for line in rows("cameras.txt"):
        p = line.split()
        if p[1] not in _MODEL_IDS:
            raise ValueError(f"Unsupported COLMAP camera model {p[1]}")
        cams[int(p[0])] = (_MODEL_IDS[p[1]], int(p[2]), int(p[3]), tuple(float(x) for x in p[4:]))
    lines = list(rows("images.txt"))
    k = 0
    while k < len(lines):
        p = lines[k].split()
        if len(p) < 10:
            k += 1
            continue
        nxt = lines[k + 1].split() if k + 1 < len(lines) else []
        if len(nxt) % 3 or (nxt and len(nxt) >= 10 and not _is_point_row(nxt)):
            nxt = []; k += 1                       # image line without a points line
        else:
            k += 2
        p2d = [(float(nxt[j]), float(nxt[j + 1]), int(nxt[j + 2])) for j in range(0, len(nxt), 3)]
        imgs[int(p[0])] = (np.array([float(x) for x in p[1:5]]), np.array([float(x) for x in p[5:8]]),
                           int(p[8]), " ".join(p[9:]), p2d)
    if (sp / "points3D.txt").exists():
        for line in rows("points3D.txt"):
            p = line.split()
            tr = [(int(p[j]), int(p[j + 1])) for j in range(8, len(p) - 1, 2)]
            pts[int(p[0])] = (np.array([float(x) for x in p[1:4]]), tuple(int(x) for x in p[4:7]), float(p[7]), tr)
    return {"cameras": cams, "images": imgs, "points": pts}


def _is_point_row(p) -> bool:
    try:
        return all(float(p[j + 2]) == int(float(p[j + 2])) for j in range(0, len(p), 3))
    except ValueError:
        return False


def read_colmap_bin(sparse_dir: str) -> dict:
    sp = Path(sparse_dir)
    cams, imgs, pts = {}, {}, {}
    with open(sp / "cameras.bin", "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            cid, model, w, h = struct.unpack("<iiQQ", f.read(24))
            n = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8}[model]
            cams[cid] = (model, w, h, struct.unpack(f"<{n}d", f.read(8 * n)))
    with open(sp / "images.bin", "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            vals = struct.unpack("<i4d3di", f.read(64))
            name = b""
            while (ch := f.read(1)) != b"\x00":
                name += ch
            n2 = struct.unpack("<Q", f.read(8))[0]
            p2d = [struct.unpack("<ddq", f.read(24)) for _ in range(n2)]
            imgs[vals[0]] = (np.array(vals[1:5]), np.array(vals[5:8]), vals[8], name.decode(), p2d)
    with open(sp / "points3D.bin", "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            v = struct.unpack("<Q3d3Bd", f.read(43))
            nt = struct.unpack("<Q", f.read(8))[0]
            tr = [struct.unpack("<ii", f.read(8)) for _ in range(nt)]
            pts[v[0]] = (np.array(v[1:4]), v[4:7], v[7], tr)
    return {"cameras": cams, "images": imgs, "points": pts}
