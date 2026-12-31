"""
Find the main subject in footage you didn't shoot (car reviews, product videos): the
frames that match each other *across many shots* are the subject; the dashcam road,
interior close-ups, website screenshots and other cars only match within their own
shot, or not at all, and are dropped.

Two passes: a quick look finds which shots show the subject, then many more frames are
taken from just those shots (shiny, plain subjects such as white cars need many angles).
"""
from __future__ import annotations

import collections
import shutil
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np

from .sfm import IncrementalSfM
from . import ignore
from .video import smart_frames, VideoFrames


def _shot(path: str) -> Optional[str]:
    return IncrementalSfM._shot_of(path)


def match_groups(paths: List[str], *, max_features: int = 3000, min_inliers: int = 40,
                 progress: Optional[Callable[[float, str], None]] = None) -> List[List[str]]:
    """Groups of frames that really match each other (verified geometry), biggest first."""
    sfm = IncrementalSfM(max_features=max_features, feature_max_side=1280, affine=False, guided=False,
                         complete=False, rescue=False, local_contrast=False, min_inliers=25, progress=progress)
    cams, views = sfm.extract(paths)
    pairs = sfm.match(cams, views)
    parent = list(range(len(views)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for g in pairs:
        if g.inliers >= min_inliers:
            parent[find(g.i)] = find(g.j)
    comp = collections.defaultdict(list)
    for v in views:
        comp[find(v.id)].append(v.path)
    # biggest = most shots, then most frames (a long single shot isn't "the subject")
    return sorted(comp.values(), key=lambda c: (len({_shot(p) for p in c}), len(c)), reverse=True)


def _thin(paths: List[str], keep_max: int) -> List[str]:
    """At most keep_max frames, evenly spread over all of them, so every shot keeps its share.
    (Taking every n-th frame for a whole n and then cutting the list off dropped the last
    shots altogether whenever there were between keep_max and twice as many frames.)"""
    paths = sorted(paths)
    if len(paths) <= keep_max:
        return paths
    at = np.linspace(0, len(paths) - 1, keep_max)
    return [paths[i] for i in sorted({int(round(x)) for x in at})]


def subject_frames(video_path: str, out_dir: str, *, first: int = 120, dense: int = 320, keep_max: int = 140,
                   first_look: Optional[VideoFrames] = None, removals=None,
                   progress: Optional[Callable[[float, str], None]] = None, should_stop=None) -> dict:
    """Edited video → frames of its main subject only, many of them. first_look: a
    smart_frames result already made for this video (saves reading it again)."""
    pr = progress or (lambda f, m: None)
    out = Path(out_dir)
    look = out / "_look"
    r1 = first_look or smart_frames(video_path, str(look), target=first, mode="footage", removals=removals,
                                    progress=lambda f, m: pr(0.25 * f, "Quick look: " + m),
                                    should_stop=should_stop)
    if r1.info.get("mode") != "footage" or r1.info.get("shots", 1) < 2:
        return {"paths": r1.paths, "info": r1.info, "subject_shots": None}
    groups = match_groups(r1.paths, progress=lambda f, m: pr(0.25 + 0.2 * min(1.0, f / 0.5), "Finding the subject: " + m))
    main = groups[0] if groups else []
    shots = {_shot(p) for p in main}
    if len(shots) < 2:
        return {"paths": r1.paths, "info": r1.info, "subject_shots": None}
    r2 = smart_frames(video_path, str(out / "_more"), target=dense, mode="footage", removals=removals,
                      progress=lambda f, m: pr(0.45 + 0.25 * f, "More frames of the subject: " + m),
                      should_stop=should_stop)
    cand = [p for p in r2.paths if _shot(p) in shots]
    groups2 = match_groups(cand, progress=lambda f, m: pr(0.7 + 0.28 * min(1.0, f / 0.5), "Checking: " + m))
    keep = groups2[0] if groups2 else cand
    keep = _thin(keep, keep_max)
    final = out / "frames"
    final.mkdir(parents=True, exist_ok=True)
    paths = []
    for p in sorted(keep):
        if should_stop and should_stop():
            raise InterruptedError("Video processing stopped.")
        dst = final / Path(p).name
        shutil.copy2(p, dst); paths.append(str(dst))
        if not ignore.copy_mask(p, str(dst)):
            ignore.mask_path(str(dst)).unlink(missing_ok=True)
    shutil.rmtree(look, ignore_errors=True); shutil.rmtree(out / "_more", ignore_errors=True)
    pr(1.0, f"{len(paths)} frames of the subject from {len(shots)} shots")
    return {"paths": paths, "info": r2.info, "subject_shots": sorted(shots),
            "dropped": len(r2.paths) - len(paths), "first_look": len(r1.paths)}
