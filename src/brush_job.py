"""
Brush training that keeps going whatever happens on the page.

Streamlit runs the page as a script and stops it each time something on the page is pressed, so
training can't live inside the script. A BrushJob runs Brush (and the cleaning and comparison
pictures after it) on a thread of its own in the Alignner server. The page only looks at it: the
studio's live view reads the files it writes, a small part of the page refreshes the progress every
couple of seconds, and only the Stop button (or closing Alignner) ends it.

One Brush at a time: they would share the same graphics.
"""
from __future__ import annotations

import atexit
import shutil
import threading
import time
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

from . import brush_run, pc_guard
from .splat_live import Live

CLEAN_STRENGTH = 70          # how hard "Clean the splat afterwards" cleans (0–100, see splat_clean)

_JOBS: Dict[str, "BrushJob"] = {}
_LOCK = threading.Lock()


class BrushJob:
    def __init__(self, live_id: str, export_dir: str, run_dir: str, opts: dict):
        self.live_id, self.export_dir, self.run_dir, self.opts = live_id, export_dir, run_dir, dict(opts)
        self.fraction, self.message = 0.0, "Starting Brush…"
        self.result: Optional[dict] = None
        self.error: Optional[str] = None
        self.started, self.finished = time.time(), None
        self._stop = threading.Event()
        self._pause = threading.Event()
        self.thread = threading.Thread(target=self._run, name=f"brush-{live_id}", daemon=True)

    # ── what the page reads
    @property
    def running(self) -> bool:
        return self.thread.is_alive()

    def stop(self) -> None:
        self._stop.set()

    def pause(self, on: bool) -> None:
        """Hold Brush still where it is, or let it go on. The graphics card rests meanwhile."""
        (self._pause.set if on else self._pause.clear)()

    @property
    def paused(self) -> bool:
        return self._pause.is_set()

    # ── the work
    def _progress(self, f: float, m: str) -> None:
        self.fraction, self.message = min(1.0, max(0.0, f)), m

    def _run(self) -> None:
        o = self.opts
        from .splat_clean import _settings as clean_settings
        # with Clean on, the view trims spikes as the clean step will, so what you watch is what you get
        live = Live(self.live_id, needle_ratio=clean_settings(CLEAN_STRENGTH)["needle_ratio"] if o.get("clean") else None)
        live.reset()
        live.update({"state": "starting", "iter": 0, "steps": o["steps"]})
        out_dir, run_dir = Path(self.export_dir), Path(self.run_dir)
        before = o.get("before")                  # carrying on: the result the run starts from
        resume = None
        try:
            if before:
                # keep the splat it starts from, so it can be looked at (or kept) after carrying on
                run_dir.mkdir(parents=True, exist_ok=True)
                resume = run_dir / f"brush_splat_step{int(before['steps'])}.ply"
                if Path(before["raw"]).resolve() != resume.resolve():
                    shutil.copy2(before["raw"], resume)
            own = out_dir / "alignner_splats.ply"
            start_ply = str(own) if o.get("own") and own.exists() and not resume else None
            notes: list = []
            if o.get("seed") and not start_ply and not resume:
                start_ply = _seed(out_dir, run_dir, o, self._progress, notes)
            try:
                kw = dict(exe=o["exe"], steps=o["steps"], max_resolution=o["max_resolution"],
                          hold_out=o["hold_out"], progress=self._progress, should_stop=self._stop.is_set,
                          start_ply=start_ply, viewer=o.get("viewer", False), extra=o.get("extra"),
                          live=live.update, resume_ply=str(resume) if resume else None,
                          start_iter=int(before["steps"]) if before else 0,
                          grow=o.get("grow", True), hot=o.get("hot", pc_guard.HOT),
                          paused=self._pause.is_set, plan=o.get("plan"))
                r = train_adapted(str(out_dir), str(run_dir), kw, o.get("auto"), notes,
                                  keep_sh=bool(resume))
                stopped = None
            except brush_run.BrushStopped as e:
                if not e.ply or (before and e.step <= int(before["steps"])):
                    raise
                # stopped part way: Brush's last save is kept as the result, so it can be looked at
                # and carried on from
                final = run_dir / "brush_splat.ply"
                shutil.copy2(e.ply, final)
                r = brush_run.BrushResult(ply=str(final), steps=e.step, seconds=e.seconds,
                                          splats=brush_run._count(final), version=e.version, log=e.log,
                                          note=e.note)
                stopped = e.step
            res = finish(out_dir, run_dir, r, o, self._progress)
            res["planned"] = int(r.planned or o["steps"])
            if r.note:
                res["note"] = r.note
            if notes:
                res["adapt_notes"] = notes
            if stopped:
                res["stopped_at"] = stopped
            if before:
                res["before"] = {"steps": int(before["steps"]), "raw": str(resume), "psnr": before.get("psnr"),
                                 "splats": before.get("splats"), "pictures": before.get("pictures") or [],
                                 "seconds": before.get("seconds", 0)}
                res["seconds_total"] = float(before.get("seconds_total") or before.get("seconds") or 0) + r.seconds
            live.update({"state": "done", "iter": r.steps, "steps": r.steps, "seconds": r.seconds, "left": 0,
                         "splats": res.get("splats_clean") or r.splats, "psnr": r.psnr,
                         "label": "stopped" if stopped else ("cleaned" if res.get("clean") else "")},
                        ply=res["ply"], force=True)
            self.result = res
        except brush_run.BrushError as e:
            self.error = str(e)
            live.update({"state": "stopped"})
        except Exception as e:  # noqa: BLE001 — shown on the page, never lost in a thread
            self.error = f"Something went wrong after Brush: {type(e).__name__}: {e}"
            live.update({"state": "stopped"})
        finally:
            self.finished = time.time()


def _seed(out_dir: Path, run_dir: Path, o: dict, progress, notes: list) -> Optional[str]:
    """Starting discs made from the export's dense cloud, or None to start from the points as usual."""
    from . import hw_adapt, splat_seed
    if not splat_seed.has_seed_cloud(out_dir):
        notes.append("No dense cloud in this export, so Brush started from the points.")
        return None
    budget = hw_adapt.brush_kwargs(o["auto"])["seed_budget"] if o.get("auto") else 80_000
    try:
        path = str(run_dir / "seed_discs.ply")
        n = splat_seed.seed_discs(str(out_dir), path, budget, hold_out=bool(o.get("hold_out")),
                                  progress=lambda f, m: progress(0.0, f"Seeding from the dense cloud: {m}"))
        notes.append(f"Started from {n:,} surface discs seeded from the dense cloud.")
        return path
    except Exception as e:  # noqa: BLE001 — seeding is optional
        notes.append(f"Couldn't seed from the dense cloud ({e}), so Brush started from the points.")
        return None


def train_adapted(export_dir: str, run_dir: str, kw: dict, cfg: Optional[dict], notes: list,
                  keep_sh: bool = False) -> "brush_run.BrushResult":
    """brush_run.train with Auto limits. Out of memory: try again one level lighter, same step count."""
    if not cfg:
        return brush_run.train(export_dir, run_dir, **kw)
    from . import hw_adapt, hw_detect

    def go(c):
        b = hw_adapt.brush_kwargs(c)
        more = {"max_splats": b["max_splats"], "sh_degree": None if keep_sh else b["sh_degree"]}
        return brush_run.train(export_dir, run_dir, **{**kw, "max_resolution": b["max_resolution"]}, **more)
    try:
        total = hw_detect.memory()[0]
    except Exception:  # noqa: BLE001
        total = None
    r, _, more_notes = hw_adapt.run_adaptive(go, cfg, total_gb=total, thermal=lambda: None)
    notes.extend(more_notes)
    return r


def finish(out_dir: Path, run_dir: Path, r: "brush_run.BrushResult", opts: dict, progress=None) -> dict:
    """After Brush: clean the splat (when asked) and make side-by-side pictures with the photos."""
    from .splat_make import load_colmap, split_views
    from .splat_eval import load_splats, render
    pr = progress or (lambda f, m: None)
    out = {"raw": r.ply, "ply": r.ply, "steps": r.steps, "seconds": r.seconds, "splats": r.splats,
           "psnr": r.psnr, "ssim": r.ssim, "version": r.version, "clean": None, "pictures": []}
    if opts.get("clean"):
        from . import splat_clean as SC
        pr(1.0, "Cleaning the splat…")
        data, head = SC.read_splat_ply(r.ply)
        cleaned, rep_ = SC.clean_splats(data, strength=CLEAN_STRENGTH, remove_floaters=True)
        cp = run_dir / "brush_splat_clean.ply"
        SC.write_splat_ply(str(cp), cleaned, head)
        out.update(ply=str(cp), clean=rep_.as_text(), splats_clean=len(cleaned))
    pr(1.0, "Comparing the splat with your photos…")
    try:
        scene = load_colmap(str(out_dir))
        n = len(scene.names)
        views = split_views(n, 8)[1] if opts.get("hold_out") else sorted({round(k * (n - 1) / 2) for k in range(3)})
        sp = load_splats(out["ply"])
        for i in views[:3]:
            w0, h0 = scene.size[i]
            w, h = 480, round(h0 * 480 / w0)
            K = scene.K[i].copy(); K[:2] *= 480 / w0
            ren = (np.clip(render(sp, K, scene.R[i], scene.t[i], w, h), 0, 1) * 255).astype(np.uint8)[:, :, ::-1]
            gt = cv2.resize(cv2.imread(scene.paths[i]), (w, h), interpolation=cv2.INTER_AREA)
            pic = run_dir / f"compare_step{r.steps}_{i:03d}.jpg"
            cv2.imwrite(str(pic), np.hstack([gt, ren]))
            out["pictures"].append((str(pic), scene.names[i]))
    except Exception as e:  # noqa: BLE001 — pictures are a bonus; the splat is already made
        out["pictures_error"] = str(e)
    return out


def start(live_id: str, export_dir: str, run_dir: str, opts: dict) -> BrushJob:
    with _LOCK:
        busy = running()
        from . import video_splat
        if busy is not None or video_splat.in_brush():
            raise brush_run.BrushError("Brush is already training. Stop it first, or wait for it to finish.")
        job = _JOBS[live_id] = BrushJob(live_id, export_dir, run_dir, opts)
        job.thread.start()
        return job


def get(live_id: str) -> Optional[BrushJob]:
    return _JOBS.get(live_id)


def running() -> Optional[BrushJob]:
    """The Brush training now, from any page (Alignner runs on one computer for one person)."""
    return next((j for j in _JOBS.values() if j.running), None)


def forget(live_id: str) -> None:
    with _LOCK:
        j = _JOBS.get(live_id)
        if j is not None and not j.running:
            _JOBS.pop(live_id, None)


@atexit.register
def _stop_all() -> None:                          # closing Alignner ends Brush with it
    for j in list(_JOBS.values()):
        j.stop()
    for j in list(_JOBS.values()):
        j.thread.join(15)
