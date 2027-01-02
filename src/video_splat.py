"""
Video → splat in one go: frames, lining up, Brush-ready export, Brush, clean.

A splat is trained from still pictures with known camera spots, so a video works as long as the
camera goes round the subject: Alignner pulls the frames, lines them up (finds where each was
taken), writes the COLMAP folder Brush reads, and Brush trains the splat. This runs all of that
on a thread of its own in the Alignner server, like a Brush job (see brush_job.py), so pressing
things on the page doesn't stop it; only Stop does.

What limits it: frames that are blurry or dark are skipped, so fast pans leave gaps; a video that
only walks past the subject (not round it) gives a splat of what it saw, from one side; Brush on a
computer without a graphics card is the slow part.
"""
from __future__ import annotations

import atexit
import json
import shutil
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

from . import ignore
from .video import smart_frames

STAGES = [("frames", "Frames"), ("align", "Line up"), ("export", "Brush-ready"), ("brush", "Brush"),
          ("clean", "Clean")]
# share of the bar each stage gets (Brush is by far the longest)
_WEIGHT = {"frames": 0.08, "align": 0.22, "export": 0.05, "brush": 0.62, "clean": 0.03}

_JOBS: Dict[str, "VideoSplatJob"] = {}
_LOCK = threading.Lock()


class StopJob(RuntimeError):
    pass


def extract_video_frames(video_path: str, out_dir: str, *, target: int = 80, mode: str = "auto",
                         subject: bool = True, sections=None, removals=None, progress=None, should_stop=None):
    """Alignner's own pick of frames from a video (the same as ① Inputs): by how far the view
    moved, sharpest first. Edited videos keep only the main subject when `subject` is on."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(video_path).stem
    if sections:
        return smart_frames(video_path, str(out), target=target, mode=mode, sections=sections, removals=removals,
                            progress=progress, should_stop=should_stop)
    if mode in ("auto", "footage") and subject:
        look = out.parent / f"_look_{stem}"
        vf = smart_frames(video_path, str(look), target=target, mode=mode, removals=removals,
                          progress=(lambda f, m: progress(0.25 * f, m)) if progress else None, should_stop=should_stop)
        if vf.info.get("mode") == "footage":
            # edited video: keep only the main subject (what matches across shots), with many frames
            from .subject import subject_frames
            r = subject_frames(video_path, str(out.parent / f"_subject_{stem}"), first_look=vf,
                               removals=removals, progress=(lambda f, m: progress(0.25 + 0.75 * f, m)) if progress else None,
                               should_stop=should_stop)
            if r.get("subject_shots"):
                for p_ in r["paths"]:
                    if should_stop and should_stop():
                        raise InterruptedError("Video processing stopped.")
                    ignore.move_with_mask(p_, str(out / Path(p_).name))
                vf.paths = [str(out / Path(p_).name) for p_ in r["paths"]]
                vf.info.update(subject_shots=len(r["subject_shots"]), dropped=r.get("dropped", 0))
                return vf
        # not edited footage (or no clear subject): keep the first pass's frames
        for p_ in vf.paths:
            if should_stop and should_stop():
                raise InterruptedError("Video processing stopped.")
            ignore.move_with_mask(p_, str(out / Path(p_).name))
        vf.paths = [str(out / Path(p_).name) for p_ in vf.paths]
        return vf
    return smart_frames(video_path, str(out), target=target, mode=mode, removals=removals, progress=progress,
                        should_stop=should_stop)


class VideoSplatJob:
    """opts:
    frames: {"how": "smart", "target", "mode", "subject", "sections": [Section dicts], "removals": [...]}
            or {"how": "recipe", "recipe": FrameRecipe dict, "parts": [(start, end), …], "cuts": [...]}
    align:  IncrementalSfM settings (detector, max_features, ratio, min_inliers, exhaustive_limit,
            sequential_window, focal_px, affine, per_image_lens)
    export: {"brush_points": 300000 (0 = sparse only), "even_colour": True}
    brush:  {"exe", "steps", "max_resolution", "clean"} or None to stop at the Brush-ready folder
    """

    def __init__(self, live_id: str, video_path: str, work_dir: str, opts: dict):
        self.live_id, self.video_path, self.work_dir, self.opts = live_id, video_path, work_dir, dict(opts)
        self.stage, self.fraction, self.message = "frames", 0.0, "Starting…"
        self.state: Dict[str, str] = {k: "waiting" for k, _ in STAGES}
        self.seconds: Dict[str, float] = {}
        self.result: Optional[dict] = None
        self.error: Optional[str] = None
        self.started, self.finished = time.time(), None
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name=f"video-splat-{live_id}", daemon=True)
        if not self.opts.get("brush"):
            self.state["brush"] = self.state["clean"] = "skipped"
        elif not self.opts["brush"].get("clean"):
            self.state["clean"] = "skipped"

    @property
    def running(self) -> bool:
        return self.thread.is_alive()

    @property
    def in_brush(self) -> bool:
        return self.running and self.stage == "brush"

    def stop(self) -> None:
        self._stop.set()

    def _check(self) -> None:
        if self._stop.is_set():
            raise StopJob("Stopped.")

    def _bar(self, stage: str, f: float, m: str) -> None:
        done = sum(_WEIGHT[k] for k, _ in STAGES if self.state.get(k) in ("done", "skipped") and k != stage)
        # never goes backwards (lining up retries with other settings when frames weren't placed)
        self.fraction = max(self.fraction, min(1.0, done + _WEIGHT[stage] * min(1.0, max(0.0, f))))
        self.message = m
        if self._stop.is_set() and stage not in ("brush",):
            raise StopJob("Stopped.")

    def _begin(self, stage: str, msg: str) -> float:
        self.stage = stage
        self.state[stage] = "running"
        self._bar(stage, 0.0, msg)
        return time.time()

    def _end(self, stage: str, t0: float) -> None:
        self.state[stage] = "done"
        self.seconds[stage] = time.time() - t0

    def _run(self) -> None:
        o = self.opts
        work = Path(self.work_dir)
        work.mkdir(parents=True, exist_ok=True)
        res: dict = {"work_dir": str(work)}
        try:
            # ── 1. frames
            t0 = self._begin("frames", "Pulling frames from the video…")
            fr_dir = work / "input"
            shutil.rmtree(fr_dir, ignore_errors=True)
            fo = o.get("frames") or {}
            boxes = {}
            if fo.get("how") == "recipe":
                from . import ffmpeg_tools as F
                rec_ = F.FrameRecipe.from_dict(fo.get("recipe") or {})
                info = F.probe(self.video_path)
                parts = fo.get("parts") or [(rec_.start, rec_.end or info.duration)]
                got = F.pull_parts(self.video_path, rec_, parts, str(fr_dir), info=info, cuts=fo.get("cuts"),
                                   progress=lambda f, m: self._bar("frames", f, m), should_stop=self._stop.is_set)
                paths = got["paths"]
                res["frames_info"] = {"how": "recipe", "asked": got["asked"], "kept": len(paths),
                                      "blurry": got["blurry"], "repeats": got["repeats"]}
            else:
                from .sections import Section
                secs = [Section.from_dict(d) for d in fo.get("sections") or []] or None
                rems = [ignore.Removal.from_dict(d) for d in fo.get("removals") or []] or None
                vf = extract_video_frames(self.video_path, str(fr_dir), target=int(fo.get("target", 80)),
                                          mode=fo.get("mode", "auto"), subject=bool(fo.get("subject", True)),
                                          sections=secs, removals=rems,
                                          progress=lambda f, m: self._bar("frames", f, m),
                                          should_stop=self._stop.is_set)
                paths, boxes = list(vf.paths), dict(vf.boxes)
                res["frames_info"] = {"how": "smart", "kept": len(paths), "in_video": vf.frames_in_video,
                                      "mode": vf.info.get("mode"), "blurry": vf.skipped_blurry}
            if len(paths) < 3:
                raise ValueError(f"Only {len(paths)} frame{'s' if len(paths) != 1 else ''} came out of the video; "
                                 "at least 3 are needed. Use more of the video or ask for more frames.")
            res["paths"], res["boxes"] = paths, boxes
            self._end("frames", t0)
            self._check()

            # ── 2. line up
            t0 = self._begin("align", f"Lining up {len(paths)} frames…")
            from .sfm import IncrementalSfM, export_colmap
            al = dict(o.get("align") or {})
            sfm = IncrementalSfM(progress=lambda f, m: self._bar("align", f, m), **al)
            rec = sfm.run(paths)
            s = rec.stats()
            res["rec"], res["stats"] = rec, s
            if s.get("registered", 0) < 3:
                raise ValueError(f"Only {s.get('registered', 0)} of {len(paths)} frames could be placed. The video "
                                 "may not move round the subject enough, or the frames are too far apart: "
                                 "ask for more frames, or use a part where the camera moves slowly.")
            self._end("align", t0)
            self._check()

            # ── 3. Brush-ready folder
            t0 = self._begin("export", "Writing the Brush-ready folder…")
            ex = o.get("export") or {}
            out_dir = work / "colmap"
            shutil.rmtree(out_dir, ignore_errors=True)
            extra, binfo = None, None
            dense, dense_note = None, None
            if int(ex.get("brush_points") or 0) > 0:
                from .dense import brush_cloud
                if ex.get("dense", True):
                    dense, dense_note = _dense_cloud(rec, ex.get("dense", True),
                                                     lambda f, m: self._bar("export", 0.8 * f, m))
                try:
                    bp, bc, binfo = brush_cloud(rec, dense, target=int(ex["brush_points"]))
                    extra = (bp, bc)
                except ValueError:
                    extra, binfo = None, None
            corr, cinfo = None, None
            if ex.get("even_colour", True):
                from .color import estimate_color_correction, recolor_points
                import copy
                rec_c = copy.deepcopy(rec)
                corr, cinfo = estimate_color_correction(rec_c)
                if not cinfo.get("applied") or cinfo.get("gain_spread_p90", 0) < 0.02:
                    corr = None
                else:
                    recolor_points(rec_c, corr)
                    rec = rec_c
            info = export_colmap(rec, str(out_dir), extra_points=extra, color_correction=corr)
            if binfo:
                import numpy as np
                from .dense import DenseCloud, write_ply
                if dense is not None:
                    write_ply(str(out_dir / "dense_points.ply"), dense, rec=rec)
                write_ply(str(out_dir / "brush_points.ply"),
                          DenseCloud(points=extra[0], colors=extra[1], support=np.zeros(len(extra[0]), np.int32),
                                     pairs_used=0), rec=rec, source=dense)
                info["brush"] = binfo
                if dense_note:
                    info["dense_note"] = dense_note
            if corr:
                info["colour"] = cinfo
            report = {**rec.stats(), **info, "made_from_video": Path(self.video_path).name,
                      "frames": res.get("frames_info")}
            (out_dir / "alignner_report.json").write_text(json.dumps(report, indent=2, default=float))
            res["out_dir"], res["export_info"] = str(out_dir), info
            self._end("export", t0)
            self._check()

            # ── 4 + 5. Brush, then clean
            bo = o.get("brush")
            if bo:
                from . import brush_job, brush_run
                from .splat_clean import _settings as clean_settings
                from .splat_live import Live
                busy = brush_job.running()
                if busy is not None:
                    raise brush_run.BrushError("Brush is already training something else. Stop it first.")
                t0 = self._begin("brush", "Starting Brush…")
                live = Live(self.live_id, needle_ratio=clean_settings(brush_job.CLEAN_STRENGTH)["needle_ratio"]
                            if bo.get("clean") else None)
                live.reset()
                live.update({"state": "starting", "iter": 0, "steps": bo["steps"]})
                run_dir = work / "brush_run"
                try:
                    r = brush_run.train(str(out_dir), str(run_dir), exe=bo.get("exe"), steps=int(bo["steps"]),
                                        max_resolution=int(bo.get("max_resolution", 1920)), hold_out=False,
                                        progress=lambda f, m: self._bar("brush", f, m),
                                        should_stop=self._stop.is_set, live=live.update,
                                        grow=bool(bo.get("grow", True)), plan=bo.get("plan"))
                    halted = False
                except brush_run.BrushStopped as e:
                    if not e.ply:
                        raise StopJob("Stopped.")
                    # stopped part way: Brush's last save is kept as the result
                    final = run_dir / "brush_splat.ply"
                    shutil.copy2(e.ply, final)
                    r = brush_run.BrushResult(ply=str(final), steps=e.step, seconds=e.seconds,
                                              splats=brush_run._count(final), version=e.version, log=e.log,
                                              note=e.note)
                    halted = True
                stopped = halted or r.steps < int(r.planned or bo["steps"])
                self._end("brush", t0)
                if stopped:
                    self.state["clean"] = "skipped"
                    bo = dict(bo, clean=False)
                if bo.get("clean"):
                    t0 = self._begin("clean", "Cleaning the splat…")
                b = brush_job.finish(out_dir, run_dir, r, {"clean": bo.get("clean"), "hold_out": False},
                                     progress=lambda f, m: self._bar("clean" if bo.get("clean") else "brush", f, m))
                if bo.get("clean"):
                    self._end("clean", t0)
                b["stopped"] = stopped
                if r.note:
                    b["note"] = r.note
                res["brush"] = b
                live.update({"state": "done", "iter": r.steps, "steps": r.steps, "seconds": r.seconds, "left": 0,
                             "splats": b.get("splats_clean") or r.splats, "psnr": r.psnr,
                             "label": "stopped" if stopped else ("cleaned" if b.get("clean") else "")},
                            ply=b["ply"], force=True)
            self.fraction, self.message = 1.0, "Done"
            self.result = res
        except (StopJob, InterruptedError):
            self.error = "Stopped."
            if res.get("out_dir"):
                self.result = res                       # what was made before Stop is kept
        except Exception as e:  # noqa: BLE001 — shown on the page, never lost in a thread
            from . import brush_run
            from .ffmpeg_tools import Stopped
            if isinstance(e, Stopped):
                self.error = "Stopped."
                return
            msg = str(e) if isinstance(e, (ValueError, brush_run.BrushError)) else f"{type(e).__name__}: {e}"
            self.error = msg
            self.state[self.stage] = "failed"
            if res.get("out_dir"):
                self.result = res
        finally:
            for k, v in self.state.items():
                if v == "running":
                    self.state[k] = "failed" if self.error and self.error != "Stopped." else "stopped"
            self.seconds["total"] = time.time() - self.started
            self.finished = time.time()


def start(live_id: str, video_path: str, work_dir: str, opts: dict) -> VideoSplatJob:
    with _LOCK:
        if running() is not None:
            raise RuntimeError("A video is already being made into a splat. Stop it first, or wait for it.")
        if opts.get("brush"):
            from . import brush_job
            if brush_job.running() is not None:
                raise RuntimeError("Brush is already training. Stop it first, or wait for it to finish.")
        job = _JOBS[live_id] = VideoSplatJob(live_id, video_path, work_dir, opts)
        job.thread.start()
        return job


def get(live_id: str) -> Optional[VideoSplatJob]:
    return _JOBS.get(live_id)


def running() -> Optional[VideoSplatJob]:
    return next((j for j in _JOBS.values() if j.running), None)


def in_brush() -> bool:
    """True while a video-to-splat run has Brush training (one Brush at a time)."""
    return any(j.in_brush for j in _JOBS.values())


def forget(live_id: str) -> None:
    with _LOCK:
        j = _JOBS.get(live_id)
        if j is not None and not j.running:
            _JOBS.pop(live_id, None)


@atexit.register
def _stop_all() -> None:
    for j in list(_JOBS.values()):
        j.stop()


# A lighter dense build than the Normal preset: enough to seed from without holding up the one-click run.
VIDEO_DENSE = {"max_side": 800, "per_image": 2, "step": 2, "voxels_across": 600, "refine": False}


def _dense_cloud(rec, how, progress):
    """(DenseCloud, None), or (None, why) when the frames give no usable surface."""
    from . import dense as D
    kw = dict(VIDEO_DENSE, **(how if isinstance(how, dict) else {}))
    try:
        from .sfm import IncrementalSfM
        if "voxel" not in kw and sum(1 for v in rec.views if IncrementalSfM._shot_of(v.path)) >= 0.5 * len(rec.views):
            try:
                from .quick_preview import _orbit_frame
                kw["voxel"] = 0.55 * _orbit_frame(rec)[3] * 2 / (0.7 * kw["voxels_across"])
            except Exception:
                pass
        cloud = D.densify(rec, progress=progress, **kw)
        if len(cloud) < 100:
            return None, "The dense cloud came out nearly empty, so only sparse points were used."
        return cloud, None
    except Exception as e:  # noqa: BLE001 — carry on from sparse points, as before
        return None, f"No dense cloud ({e}); only sparse points were used."
