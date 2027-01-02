"""
Live capture guide: photos arrive one by one (from a phone over Wi-Fi, or added on the
desktop), every photo gets instant feedback, and the whole set is re-aligned in the
background so a coverage dome, a capture score and "where to go next" stay current.

Nothing here needs a GPU: features and pair matches are cached, so each re-solve only
does the work the new photos add.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .sfm import IncrementalSfM, TwoViewGeometry, camera_center, Reconstruction

MODES = ("outside", "inside", "detail", "under")


def _upload_id_tag(upload_id: Optional[str]) -> Optional[str]:
    """Stable, filesystem-safe tag used to recover uploads if a receipt write is interrupted."""
    if not isinstance(upload_id, str) or not upload_id:
        return None
    return hashlib.sha256(upload_id.encode("utf-8")).hexdigest()[:24]

def _fsync_directory(path: Path) -> None:
    """Best-effort directory sync after atomic rename (supported on POSIX filesystems)."""
    if os.name == "nt":
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


# dome: elevation bands (degrees above the object's horizon) and how many sectors each has
BANDS = [(-10.0, 25.0, 12), (25.0, 55.0, 12), (55.0, 90.1, 6)]
# underneath: camera below the object's horizon, looking up at the base (shoe soles,
# the bottom of a product). Only judged when the object has an underside to capture.
UNDER_BAND = (-90.0, -10.0, 6)
INSIDE_SECTORS = 8


# ─────────────────────────────────────────────────────────────── cached aligner


class CachedSfM(IncrementalSfM):
    """IncrementalSfM that remembers features per photo and verified matches per photo
    pair, so re-aligning after a few new photos only does the new work."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        # A photo has a distinct feature representation for normal and wide-angle
        # extraction. Reusing by path alone silently disabled wide-angle retries.
        self._feat: Dict[Tuple[str, bool], object] = {}
        self._pairs: Dict[Tuple[str, str], Optional[TwoViewGeometry]] = {}
        self._active_feature_mode: Dict[str, bool] = {}
        self._lock = threading.Lock()

    def _features_one(self, path, wide=None):
        path = str(path)
        affine = bool(self.affine if wide is None else wide)
        key = (path, affine)

        def activate_mode():
            previous_mode = self._active_feature_mode.get(path)
            if previous_mode is not None and previous_mode != affine:
                # Pair matches contain keypoint indices. Once either endpoint changes
                # feature mode, every cached pair touching that photo is stale—even
                # when the requested feature array itself is already cached.
                for pair in [pair for pair in self._pairs if path in pair]:
                    del self._pairs[pair]
            self._active_feature_mode[path] = affine

        with self._lock:
            activate_mode()
            cached = self._feat.get(key)
            if cached is not None:
                return cached

        # Feature extraction is expensive; do it outside the lock so separate photos
        # can still be processed in parallel.
        result = super()._features_one(path, affine)
        with self._lock:
            # Another extraction may have switched this image's active mode while this
            # one was running. Re-activate before publishing the result.
            activate_mode()
            existing = self._feat.get(key)
            if existing is not None:
                return existing
            self._feat[key] = result
        return result

    def extract(self, paths):
        """Keep live-session descriptors disk-backed across incremental batches."""
        if getattr(self, "_store", None) is None:
            try:
                from .disk_store import DiskStore
                self._store = DiskStore()
            except OSError:
                self._store = None
        return super().extract(paths)

    def match(self, cameras, views):
        all_cand = IncrementalSfM.candidate_pairs(self, len(views), views)
        names = [v.path for v in views]
        todo = [(i, j) for i, j in all_cand if (names[i], names[j]) not in self._pairs]
        self._todo = todo
        loop, self.loop_check = self.loop_check, False      # checked below, on all pairs at once
        try:
            fresh = super().match(cameras, views) if todo else []
        finally:
            self._todo = None
            self.loop_check = loop
        got = {(g.i, g.j): g for g in fresh}
        for i, j in todo:
            g = got.get((i, j))
            self._pairs[(names[i], names[j])] = None if g is None else \
                TwoViewGeometry(-1, -1, g.matches, g.inliers, g.h_ratio, g.R, g.R_alt)
        out = []
        for i, j in all_cand:
            g = self._pairs.get((names[i], names[j]))
            if g is not None:
                out.append(TwoViewGeometry(i, j, g.matches, g.inliers, g.h_ratio, g.R, g.R_alt))
        if self.loop_check:
            out = self._loop_check(out, cameras, views)
        return out

    def extend(self, previous: Reconstruction, paths: List[str], *, final: bool = False) -> Reconstruction:
        """Extend a solved session without rebuilding its established geometry.

        Existing camera poses and triangulated tracks are carried forward by their
        (view, keypoint) observations. Only newly registered views receive PnP and
        local bundle adjustment; a global refinement is run periodically and at finish.
        If the old geometry cannot be mapped safely, fall back to a clean full solve.
        """
        paths = [str(p) for p in paths]
        old_paths = {v.path for v in previous.views}
        if not old_paths or not old_paths.issubset(set(paths)) or not getattr(self, "_gauge", None):
            return self.run(paths)

        new_paths = set(paths) - old_paths
        if not new_paths:
            if not final:
                return previous
            self.log = list(previous.log)
            self._refine_all(previous.cameras, previous.views, previous.tracks)
            self.colorize(previous.views, previous.tracks)
            self._note("Final live-capture refinement completed.")
            return Reconstruction(previous.cameras, previous.views, previous.tracks,
                                  previous.pairs, self.log, previous.extra)

        cams, views = self.extract(paths)
        by_path = {v.path: v for v in views}
        if not old_paths.issubset(by_path):
            return self.run(paths)
        current_old_order = [v.path for v in views if v.path in old_paths]
        previous_order = [v.path for v in previous.views]
        if current_old_order != previous_order:
            return self.run(paths)

        # Camera IDs may have been split to one lens per image by the previous
        # solve. Rebuild that mapping by path, not by the newly extracted ID.
        extracted_cameras = dict(cams)
        next_camera_id = max(previous.cameras, default=0) + 1
        new_camera_ids = {}
        for old in previous.views:
            current = by_path[old.path]
            old_cam = previous.cameras[old.camera_id]
            cams[old.camera_id] = copy.copy(old_cam)
            current.camera_id = old.camera_id
            current.rvec = None if old.rvec is None else old.rvec.copy()
            current.tvec = None if old.tvec is None else old.tvec.copy()
        for current in views:
            if current.path in old_paths:
                continue
            source_id = current.camera_id
            if source_id not in new_camera_ids:
                source = extracted_cameras[source_id]
                cloned = copy.copy(source)
                cloned.id = next_camera_id
                cams[next_camera_id] = cloned
                new_camera_ids[source_id] = next_camera_id
                next_camera_id += 1
            current.camera_id = new_camera_ids[source_id]
        used_camera_ids = {v.camera_id for v in views}
        cams = {cid: cam for cid, cam in cams.items() if cid in used_camera_ids}

        pairs = self.match(cams, views)
        tracks = self.build_tracks(views, pairs)

        # Re-associate old 3D points to the rebuilt tracks through exact feature
        # observations. Conflicting old points are rejected rather than averaged
        # into a false surface.
        track_for_observation = {
            (vid, kp): ti
            for ti, track in enumerate(tracks)
            for vid, kp in track.obs.items()
        }
        votes = [[] for _ in tracks]
        old_xyz = [np.asarray(t.xyz, dtype=np.float64) for t in previous.tracks if t.xyz is not None]
        for old in previous.tracks:
            if old.xyz is None:
                continue
            mapped = {track_for_observation.get((vid, kp)) for vid, kp in old.obs.items()}
            if len(mapped) == 1 and None not in mapped:
                votes[next(iter(mapped))].append(np.asarray(old.xyz, dtype=np.float64))

        extent = 1.0
        if old_xyz:
            extent = max(float(np.linalg.norm(np.ptp(np.asarray(old_xyz), axis=0))), 1e-3)
        carried = 0
        for track, points in zip(tracks, votes):
            if not points:
                continue
            values = np.asarray(points)
            centre = np.median(values, axis=0)
            if float(np.max(np.linalg.norm(values - centre, axis=1))) <= max(1e-4, extent * 0.02):
                track.xyz = centre
                carried += 1

        minimum = max(5, min(20, int(0.10 * max(1, len(previous.points)))))
        if carried < minimum:
            self.log = list(previous.log)
            self._note(f"Incremental geometry mapping was insufficient ({carried}/{minimum} tracks); using a full solve.")
            return self.run(paths)

        self.log = list(previous.log)
        self._pnp_tried = {}
        self._scope = self._index = None
        before = sum(v.registered for v in views)
        added = self.register_ready(cams, views, tracks)
        self.triangulate(cams, views, tracks)

        self._incremental_since_global = getattr(self, "_incremental_since_global", 0) + added
        if final or self._incremental_since_global >= 5:
            self._refine_all(cams, views, tracks)
            self._incremental_since_global = 0
        self.colorize(views, tracks)
        after = sum(v.registered for v in views)
        self._note(
            f"Incremental update: retained {carried:,} established 3D tracks; "
            f"registered {max(0, after - before):,} additional photo(s)."
        )
        if final:
            self._note("Final live-capture refinement completed.")
        return Reconstruction(cams, views, tracks, pairs, self.log, previous.extra)

    def candidate_pairs(self, n, views=None):
        # called by IncrementalSfM.match: only the pairs not matched before
        return getattr(self, "_todo", None) if getattr(self, "_todo", None) is not None \
            else super().candidate_pairs(n, views)


# ─────────────────────────────────────────────────────────────── per-photo checks


def photo_check(img: np.ndarray) -> dict:
    """Instant checks on one photo: sharpness, exposure."""
    h, w = img.shape[:2]
    s = 800 / max(h, w)
    g = cv2.cvtColor(cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
    mean = float(g.mean())
    dark = float((g < 12).mean()); bright = float((g > 245).mean())
    issues = []
    if sharp < 40:
        issues.append("blurry — hold still or add light")
    if mean < 45 or dark > 0.35:
        issues.append("too dark")
    if bright > 0.2:
        issues.append("overexposed / glare")
    return {"sharpness": sharp, "brightness": mean, "issues": issues, "ok": not issues, "size": [w, h]}


# ─────────────────────────────────────────────────────────────── the session


@dataclass
class Shot:
    path: str
    mode: str
    check: dict
    added: float = field(default_factory=time.time)
    placed: bool = False
    links: int = 0            # verified matches to other photos (after a solve)


class LiveCapture:
    """One capture session. Thread-safe: add() from any thread, a worker re-solves."""

    def __init__(self, folder: str, *, has_inside: Optional[bool] = None, has_under: Optional[bool] = None,
                 span: Optional[float] = None, max_features: int = 6000,
                 feature_max_side: int = 1600, min_new: int = 1):
        from .licensing import require_feature
        self.license_status = require_feature("live_capture")
        self.folder = Path(folder); self.folder.mkdir(parents=True, exist_ok=True)
        self._manifest = self.folder / "session.json"
        try:
            saved = json.loads(self._manifest.read_text(encoding="utf-8"))
            if not isinstance(saved, dict):
                saved = {}
        except (OSError, ValueError, TypeError):
            saved = {}
        saved_inside = saved.get("has_inside") is True
        saved_under = saved.get("has_under") is True
        self.has_inside = saved_inside if has_inside is None else has_inside is True
        self.has_under = saved_under if has_under is None else has_under is True
        try:
            requested_span = float(saved.get("span", 360) if span is None else span)
        except (TypeError, ValueError, OverflowError):
            requested_span = 360.0
        self.span = (requested_span if math.isfinite(requested_span)
                     and requested_span in (90.0, 180.0, 360.0) else 360.0)
        self.shots: List[Shot] = []
        self._next_index = 0
        # A session directory is its durable queue: restore every complete photo and
        # its mode after a process restart. Descriptors and poses are rebuilt safely.
        for photo in sorted(self.folder.glob("live_*")):
            parts = photo.stem.split("_")
            if len(parts) < 3 or parts[0] != "live":
                continue
            try:
                index = int(parts[1])
            except ValueError:
                continue
            mode = parts[2] if parts[2] in MODES else "outside"
            try:
                raw = photo.read_bytes()
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            except OSError:
                img = None
            if img is None:
                continue
            self.shots.append(Shot(str(photo), mode, photo_check(img)))
            self._next_index = max(self._next_index, index + 1)
        self.has_inside = self.has_inside or any(s.mode == "inside" for s in self.shots)
        self.has_under = self.has_under or any(s.mode == "under" for s in self.shots)
        self.rec: Optional[Reconstruction] = None
        self.solving = False
        self.solves = 0
        self.last_solve_s = 0.0
        self.error: Optional[str] = None
        self.min_new = max(1, int(min_new))
        self._solved_count = 0
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._sfm = CachedSfM(max_features=max_features, feature_max_side=feature_max_side,
                              affine=False, guided=False, complete=False, rescue=False, local_contrast=False)
        self._status: dict = {}
        self.preview: dict = {"state": "none"}
        self.finished = saved.get("finished") is True
        self._finalized = False
        self._final_tries = 0
        self._worker: Optional[threading.Thread] = None
        self._save_manifest()

    def _save_manifest(self) -> None:
        """Persist capture settings and completion state atomically beside the photos."""
        data = {"version": 1, "has_inside": self.has_inside, "has_under": self.has_under,
                "span": self.span, "finished": self.finished,
                "license_id": self.license_status.get("license_id")}
        temp = self._manifest.with_suffix(".json.tmp")
        try:
            with temp.open("w", encoding="utf-8") as stream:
                stream.write(json.dumps(data, sort_keys=True))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, self._manifest)
            _fsync_directory(self.folder)
        except OSError:
            # The photos remain recoverable even if settings cannot be persisted.
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass

    # -- photos in
    def add(self, data: bytes, mode: str = "outside", name: Optional[str] = None) -> dict:
        """Store one photo (raw file bytes, EXIF kept) and return instant feedback."""
        if mode not in MODES:
            mode = "outside"
        arr = np.frombuffer(data, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("not an image")
        ext = ".png" if data[:8] == b"\x89PNG\r\n\x1a\n" else ".jpg"
        with self._lock:
            n = self._next_index
            self._next_index += 1
            tag = _upload_id_tag(name)
            suffix = f"_{tag}" if tag else ""
            p = self.folder / f"live_{n:04d}_{mode}{suffix}{ext}"
            temp = p.with_name(p.name + ".tmp")
            try:
                with temp.open("wb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temp, p)
                _fsync_directory(self.folder)
            except OSError:
                try:
                    temp.unlink(missing_ok=True)
                except OSError:
                    pass
                self._next_index = n
                raise
            chk = photo_check(img)
            # quick link test against the latest photos (before any solve)
            chk["links_recent"] = self._quick_links(img, n)
            if self.shots and chk["links_recent"] < 25:
                chk["issues"].append("doesn't overlap the last photos — take smaller steps")
                chk["ok"] = False
            self.shots.append(Shot(str(p), mode, chk))
            self.finished = False
            self._finalized = False
            self._final_tries = 0
            self._save_manifest()
        self._wake.set()
        return {"index": n, **chk}

    def _quick_links(self, img, n) -> int:
        if n == 0:
            return 999
        sift = cv2.SIFT_create(1500)
        s = 900 / max(img.shape[:2])
        g = cv2.cvtColor(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        _, d = sift.detectAndCompute(g, None)
        if d is None:
            return 0
        best = 0
        bf = cv2.BFMatcher()
        for sh in self.shots[-3:]:
            if "_d" not in sh.check:
                im2 = cv2.imread(sh.path)
                s2 = 900 / max(im2.shape[:2])
                g2 = cv2.cvtColor(cv2.resize(im2, None, fx=s2, fy=s2, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                sh.check["_d"] = sift.detectAndCompute(g2, None)[1]
            d2 = sh.check["_d"]
            if d2 is None or len(d2) < 2:
                continue
            mm = bf.knnMatch(d, d2, k=2)
            good = sum(1 for m in mm if len(m) == 2 and m[0].distance < 0.75 * m[1].distance)
            best = max(best, good)
        self._last_desc = d
        return best

    # -- background solving
    def start(self):
        if self._worker is None:
            self._worker = threading.Thread(target=self._loop, daemon=True)
            self._worker.start()
            if len(self.shots) >= 3 and (self.rec is None or self._solved_count < len(self.shots) or self.finished):
                self._wake.set()

    def stop(self):
        self._stop.set(); self._wake.set()

    def _loop(self):
        while not self._stop.is_set():
            self._wake.wait(2.0); self._wake.clear()
            if self._stop.is_set():
                break
            with self._lock:
                n = len(self.shots)
            if n >= 3 and (n - self._solved_count >= self.min_new or (self.finished and not self._finalized)):
                self.solve(final=self.finished)

    def solve(self, *, final: bool = False):
        with self._lock:
            paths = [s.path for s in self.shots]
            self.solving = True
        t = time.time()
        ok = False
        try:
            rec = self._sfm.run(paths) if self.rec is None else self._sfm.extend(self.rec, paths, final=final)
            with self._lock:
                self.rec = rec
                self.error = None
                placed = {v.path for v in rec.registered_views}
                links = {}
                for g in rec.pairs:
                    for k in (g.i, g.j):
                        links[rec.views[k].path] = links.get(rec.views[k].path, 0) + 1
                for s in self.shots:
                    s.placed = s.path in placed
                    s.links = links.get(s.path, 0)
                # no lens data in the photos: the focal length is guessed once, then kept,
                # so later re-solves skip the slow focal search
                if (self._sfm.focal_override is None and len(placed) >= 8
                        and not any(c.f_prior for c in rec.cameras.values())):
                    self._sfm.focal_override = float(np.median([c.f for c in rec.cameras.values()]))
            ok = True
        except Exception as e:                     # too few overlaps yet, etc.
            with self._lock:
                self.error = str(e)
        finally:
            with self._lock:
                self.solving = False
                self._solved_count = len(paths)
                if final:
                    self._final_tries = 0 if ok else self._final_tries + 1
                # a failed final solve is retried, but not for ever
                self._finalized = bool(final and len(paths) == len(self.shots)
                                       and (ok or self._final_tries >= 3))
                self.solves += 1
                self.last_solve_s = time.time() - t

    # -- quick client preview
    def start_preview(self) -> bool:
        """Start the quick turntable preview in the background (needs a solved capture)."""
        with self._lock:
            if self.rec is None or self.preview.get("state") == "running":
                return False
            self.preview = {"state": "running", "progress": 0.0, "msg": "Starting…", "started": time.time()}
            rec = self.rec

        def work():
            from .quick_preview import make_quick_preview

            def prog(f, m):
                self.preview.update(progress=round(float(f), 3), msg=m)
            try:
                out = self.folder.parent / "quick_preview"
                info = make_quick_preview(rec, str(out), progress=prog)
                frames = [(out / f"frame_{k:02d}.jpg").read_bytes() for k in range(info["frames"])]
                self.preview.update(state="done", progress=1.0, msg="Preview ready", info=info, frames=frames,
                                    seconds=round(time.time() - self.preview["started"]))
            except Exception as e:
                self.preview.update(state="error", msg=f"Preview failed: {e}")
        threading.Thread(target=work, daemon=True).start()
        return True

    def preview_status(self) -> dict:
        p = self.preview
        return {k: p.get(k) for k in ("state", "progress", "msg", "seconds")} | \
            {"frames": len(p.get("frames") or [])}

    # -- what the phone and the desktop show
    def status(self, points: int = 0) -> dict:
        with self._lock:
            shots = list(self.shots)
            rec = self.rec
            st = {"photos": len(shots), "solving": self.solving, "finished": self.finished, "solves": self.solves,
                  "solve_seconds": round(self.last_solve_s, 1), "error": self.error,
                  "has_inside": self.has_inside, "has_under": self.has_under,
                  "shots": [{"i": k, "mode": s.mode, "ok": s.check["ok"], "issues": s.check["issues"],
                             "placed": s.placed, "sharpness": round(s.check["sharpness"])} for k, s in enumerate(shots)]}
        st.update(coverage(shots, rec, self.has_inside, self.span, self.has_under))
        if points and rec is not None:
            P = np.array([t.xyz for t in rec.points]) if rec.points else np.zeros((0, 3))
            C = np.array([t.color for t in rec.points]) if rec.points else np.zeros((0, 3))
            if len(P) > points:
                sel = np.random.default_rng(0).choice(len(P), points, replace=False); P, C = P[sel], C[sel]
            st["points"] = P.tolist(); st["colors"] = np.asarray(C).astype(int).tolist()
            st["cameras"] = [camera_center(v).tolist() for v in rec.registered_views]
        return st


# ─────────────────────────────────────────────────────────────── coverage + score


def _frame(views) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Object centre (point nearest to every camera's line of sight), up direction
    (average camera up) and a horizontal reference direction."""
    if len(views) < 2:
        return None
    A = np.zeros((3, 3)); b = np.zeros(3); ups = []; sides = []
    for v in views:
        R = cv2.Rodrigues(v.rvec)[0]
        c = camera_center(v); d = R[2]                   # viewing direction in world
        M = np.eye(3) - np.outer(d, d)
        A += M; b += M @ c
        ups.append(-R[1]); sides.append(R[0])
    try:
        centre = np.linalg.solve(A + 1e-9 * np.eye(3), b)
    except np.linalg.LinAlgError:
        return None
    cams = np.array([camera_center(v) for v in views])
    spread = float(np.median(np.linalg.norm(cams - np.median(cams, axis=0), axis=1))) + 1e-9
    if np.linalg.norm(centre - np.median(cams, axis=0)) > 3 * spread:
        return None                     # lines of sight nearly parallel: no reliable centre yet
    up = _up_direction(np.array(ups), np.array(sides))
    first = camera_center(views[0]) - centre
    ref = first - up * (first @ up)
    if np.linalg.norm(ref) < 1e-9:
        ref = np.cross(up, [1, 0, 0])
    ref /= np.linalg.norm(ref)
    return centre, up, ref, np.cross(up, ref)


def _up_direction(ups: np.ndarray, sides: np.ndarray) -> np.ndarray:
    """Which way is up. A photo's own up tilts back by however far it looks down, so on
    photos taken from one side (the start of every capture, a part view) the average leans
    over and high photos read as low ones. Each photo's sideways direction stays level
    however it is tilted, so up is the direction square to all of them; the average up
    only picks which end, and stands in when the sideways directions are too alike
    (photos all facing the same way) to pin it down."""
    up = ups.mean(axis=0); up /= np.linalg.norm(up) + 1e-12
    if len(sides) >= 3:
        w, e = np.linalg.eigh(sides.T @ sides)
        if w[1] > 0.02 * len(sides) and w[0] < 0.25 * w[1]:
            level = e[:, 0] if e[:, 0] @ up >= 0 else -e[:, 0]
            if level @ up > 0.5:                    # within 60° of the photos' own up: trust it
                return level
    return up


def _angles(c, centre, up, ref, side):
    d = c - centre
    r = np.linalg.norm(d) + 1e-12
    el = math.degrees(math.asin(np.clip(d @ up / r, -1, 1)))
    az = (math.degrees(math.atan2(d @ side, d @ ref)) + 360) % 360
    return az, el, r


def _active(n: int, centre_az: float, span: float) -> List[bool]:
    """Which of n sectors lie inside the arc you mean to cover (span° around centre_az)."""
    if span >= 359:
        return [True] * n
    out = []
    for k in range(n):
        mid = (k + 0.5) * 360 / n
        d = abs((mid - centre_az + 180) % 360 - 180)
        out.append(d <= span / 2 + 0.5 * 360 / n * 0.5)
    return out


def coverage(shots: List[Shot], rec: Optional[Reconstruction], has_inside: bool, span: float = 360,
             has_under: bool = False) -> dict:
    """Dome coverage, capture score (0–100) and the next thing to do. span: the arc you
    mean to cover (360 = all round; 180 = half; 90 = front only, e.g. a TV on a wall).
    has_under: the object has an underside to capture (a shoe's sole): adds a fourth,
    "underneath" ring to the dome, to the score and to the guidance. It turns on by
    itself once a photo is taken in Underneath mode."""
    by_path = {s.path: s for s in shots}
    has_under = has_under or any(s.mode == "under" for s in shots)
    dome = [{"lo": lo, "hi": hi, "sectors": [0] * n} for lo, hi, n in BANDS]
    if has_under:
        lo, hi, n = UNDER_BAND
        dome.append({"lo": lo, "hi": hi, "sectors": [0] * n, "under": True})
    inside = [0] * INSIDE_SECTORS
    out = {"dome": dome, "inside": inside, "last": None}
    placed_views = [v for v in (rec.registered_views if rec else []) if v.path in by_path]
    outside_views = [v for v in placed_views if by_path[v.path].mode != "inside"]
    fr = _frame(outside_views or placed_views)
    dists = []
    if fr is not None:
        centre, up, ref, side = fr
        for v in placed_views:
            s = by_path[v.path]
            az, el, r = _angles(camera_center(v), centre, up, ref, side)
            if s.mode == "inside":
                inside[int(az // (360 / INSIDE_SECTORS)) % INSIDE_SECTORS] += 1
                continue
            dists.append(r)
            if not s.check["ok"]:
                continue
            for band in dome:
                if band["lo"] <= el < band["hi"]:
                    n = len(band["sectors"])
                    band["sectors"][int(az // (360 / n)) % n] += 1
                    break
            if el < BANDS[0][0] and not has_under:      # no underside asked for: counts as the low ring
                dome[0]["sectors"][int(az // 30) % 12] += 1
        # the arc to cover is centred on where the photos actually are
        azs = [_angles(camera_center(v), centre, up, ref, side)[0] for v in outside_views or placed_views]
        if azs:
            cm = math.degrees(math.atan2(np.mean(np.sin(np.radians(azs))), np.mean(np.cos(np.radians(azs)))))
            out["span_centre"] = cm % 360
        last = next((v for v in reversed(placed_views) if v.path == shots[-1].path), None)
        if last is None and placed_views:
            last = max(placed_views, key=lambda v: v.path)
        if last is not None:
            az, el, _ = _angles(camera_center(last), centre, up, ref, side)
            idx = next((k for k, sh in enumerate(shots) if sh.path == last.path), None)
            out["last"] = {"az": az, "el": el, "i": idx}       # i: which photo, so the phone can track from it

    # ---- score
    n = len(shots)
    placed = len(placed_views)
    sharp = sum(1 for s in shots if s.check["ok"])
    cz = out.get("span_centre", 0.0)
    for b in dome:
        b["active"] = _active(len(b["sectors"]), cz, span)
    if span < 359:
        dome[2]["active"] = [False] * len(dome[2]["sectors"])        # no top ring for a part view
    if has_under:
        dome[3]["active"] = [True] * len(dome[3]["sectors"])         # the base is one face: judged whole
    band_cov = []
    for b in dome:
        act = [c for c, a in zip(b["sectors"], b["active"]) if a]
        band_cov.append(sum(1 for c in act if c) / len(act) if act else 1.0)
    cov = (0.45 * band_cov[0] + 0.4 * band_cov[1] + 0.15 * band_cov[2]) if span >= 359 else \
        (0.35 * band_cov[0] + 0.65 * band_cov[1])
    out["span"] = span
    depth = 0.0
    if rec is not None and rec.points:
        depth = min(1.0, (rec.stats()["mean_track_length"] or 0) / 3.0)
    close = 0
    if dists:
        med = float(np.median(dists))
        close = sum(1 for d in dists if d < 0.75 * med)
    parts = {
        "coverage": (cov, 40), "placed": (placed / n if n else 0, 20),
        "sharp": (sharp / n if n else 0, 15), "overlap": (depth, 10),
        "detail": (min(1.0, close / 4), 5),
    }
    if has_inside or any(s.mode == "inside" for s in shots):
        has_inside = True
        parts["inside"] = (sum(1 for c in inside if c) / INSIDE_SECTORS, 10)
    under_left = 0
    if has_under:
        parts["underside"] = (band_cov[3], 15)
        under_left = sum(1 for s in shots if s.mode == "under" and s.path not in {v.path for v in placed_views})
    out["has_under"] = has_under
    total_w = sum(w for _, w in parts.values())
    score = round(100 * sum(v * w for v, w in parts.values()) / total_w)
    if n < 3:
        score = min(score, 5)
    out["score"] = score
    out["parts"] = {k: {"value": round(v, 3), "weight": w} for k, (v, w) in parts.items()}
    out["grade"] = ("Ready — capture is complete" if score >= 85 else "Good — fill the last gaps" if score >= 70
                    else "Getting there" if score >= 40 else "Keep going")
    out["placed"] = placed
    out["under_unplaced"] = under_left
    out["next"] = _next_step(shots, out, band_cov, close, has_inside, rec is not None, span, has_under, under_left)
    out["path"] = _path(out, band_cov, span, has_under)
    return out


RING_NAMES = {0: "Low ring", 1: "Middle ring", 2: "Top ring", 3: "Underneath"}


def _ring_order(span: float, has_under: bool) -> tuple:
    order = (1, 0, 2) if span >= 359 else (1, 0)
    return order + (3,) if has_under else order


def _path(cov: dict, band_cov: List[float], span: float, has_under: bool) -> dict:
    """The path the phone draws over the camera view: every ring with its sectors and
    percentage, the ring to work on now (the same one the next-step text is about) and the
    middle of the nearest gap in it, as an azimuth on the same scale as cov["last"]["az"]."""
    rings = []
    for b, band in enumerate(cov["dome"]):
        rings.append({"band": b, "name": RING_NAMES.get(b, f"Ring {b}"), "lo": band["lo"], "hi": band["hi"],
                      "sectors": band["sectors"], "active": band.get("active"), "under": bool(band.get("under")),
                      "pct": round(100 * band_cov[b])})
    target = next((b for b in _ring_order(span, has_under) if band_cov[b] < 0.8), None)
    next_az = None
    if target is not None:
        sectors = cov["dome"][target]["sectors"]
        n = len(sectors)
        act = cov["dome"][target].get("active") or [True] * n
        gaps = [k for k in range(n) if not sectors[k] and act[k]]
        if gaps:
            here = int(cov["last"]["az"] // (360 / n)) % n if cov.get("last") else gaps[0]
            k = min(gaps, key=lambda g: min((g - here) % n, (here - g) % n))
            next_az = (k + 0.5) * 360 / n
    return {"rings": rings, "target": target, "next_az": next_az}


def _next_step(shots, cov, band_cov, close, has_inside, solved, span: float = 360, has_under: bool = False,
               under_unplaced: int = 0) -> str:
    if not shots:
        return "Start anywhere: put the object in the middle and take the first photo."
    last = shots[-1]
    if last.check["issues"]:
        return "Last photo: " + last.check["issues"][0] + ". Retake it."
    if len(shots) < 3:
        return "Step about 15° to the side, keep the object centred, and take the next photo."
    if not solved:
        return "Keep going in small steps around the object."
    if under_unplaced >= 2:
        # the usual way a base goes missing: photos of the base that don't link to the sides
        return (f"{under_unplaced} underneath photos don't connect to the rest yet. Go back to the low ring and "
                "move down in small steps, keeping part of the side in view, until you're looking up at the base.")
    names = {0: "low (camera near the object's base)", 1: "middle height", 2: "high (looking down)",
             3: "underneath (looking up at the base)"}
    for b in _ring_order(span, has_under):
        if band_cov[b] < 0.8:
            sectors = cov["dome"][b]["sectors"]
            n = len(sectors)
            if cov.get("last"):
                here = int(cov["last"]["az"] // (360 / n)) % n
                gaps = [k for k in range(n) if not sectors[k]]
                lvl = cov["last"]["el"]
                lo, hi = cov["dome"][b]["lo"], cov["dome"][b]["hi"]
                if b == 3 and not (lo <= lvl < hi):
                    return ("Now the underneath: prop the object up (on a glass or a stand) without turning it "
                            "over, start at the low ring and move down in small steps until you look up at the "
                            "base, then go round it. Use Underneath mode.")
                if not (lo <= lvl < hi):
                    return (f"Go {'lower' if lvl >= hi else 'higher'} ({names[b]}) and "
                            + ("walk round at that height in small steps." if span >= 359 else
                               "sweep across the front at that height in small steps."))
                act = cov["dome"][b].get("active") or [True] * n
                gaps = [k for k in range(n) if not sectors[k] and k != here and act[k]]
                if gaps:
                    k = min(gaps, key=lambda g: min((g - here) % n, (here - g) % n))
                    steps = (k - here) % n
                    turn = "right" if steps <= n // 2 else "left"
                    deg = round(min(steps, n - steps) * 360 / n)
                    return f"Move {turn} about {deg}°: the {names[b]} ring has a gap there."
            if b == 3:
                return "Fill the underneath: go round below the object, looking up at the base, in small steps."
            return (f"Fill the {names[b]} ring: walk round at that height." if span >= 359 else
                    f"Fill the {names[b]} row: sweep across the front at that height.")
    if close < 4:
        return "Take 4–6 close-ups of details and dark or plain areas (switch to Close-up)."
    if has_inside and sum(1 for c in cov["inside"] if c) < INSIDE_SECTORS * 0.75:
        return "Switch to Inside: shoot into the opening from every side, a little overlapping each time."
    return "Coverage complete. Add a few extra angles if you like, then send it to Align."
