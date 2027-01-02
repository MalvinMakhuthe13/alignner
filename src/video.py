"""
Video → the best frames for alignment and splatting (CPU, no AI).

Two kinds of footage are handled:

* **Walk-around / drone / handheld video** – the camera moves. Frames are
  picked by *how far the view has moved*, not by a fixed frame step: the
  motion of tracked features is accumulated and the clip is cut into equal
  steps of motion; in each step the sharpest frame wins. Pauses produce no
  duplicates, fast sweeps still get enough frames, blurry frames are skipped.

* **Turntable video** – the camera stands still and the object spins. The
  static background would tell the aligner "nothing moved", so it is detected
  (most tracked features don't move while others do) and masked out: a
  temporal-median background is built, every frame gets a foreground mask,
  and frames are written as PNGs with the background transparent. The
  aligner only uses features inside the mask, dense stereo sees black there,
  and Brush trains on the object alone.

Either kind can be limited to **subject sections**: stretches of the video you marked
because they really show the subject (see ``src/sections.py``). Frames are then only
taken from inside them; the rest of the video is only glanced at to tell whether it
is edited footage (cuts between shots).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import ignore
from .safe_names import short_stem
from .sections import Section, clean_sections


@dataclass
class VideoFrames:
    paths: List[str]
    turntable: bool
    frames_in_video: int
    fps: float
    picked: List[int]                       # source frame numbers
    skipped_blurry: int = 0
    info: dict = field(default_factory=dict)
    # subject sections: {frame path: (x0, y0, x1, y1) in that frame's own pixels} for the
    # frame each section's box was drawn on (feeds "Line up the object only")
    boxes: Dict[str, Tuple[float, float, float, float]] = field(default_factory=dict)
    sections: List[Section] = field(default_factory=list)


def _sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def _analyse(path: str, max_frames: int, side: int, progress, sections: Optional[Sequence[Section]] = None,
             glance_frames: int = 300, should_stop=None):
    """Small grey + colour copies of evenly spaced frames, with their sharpness.
    With sections: the frames are spread over the sections only (sec_of says which one),
    and a separate glance over the whole video (every part, sections or not) is returned
    for telling whether the video is edited footage."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video {Path(path).name}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    ranges = None
    if sections:
        ranges = [(int(round(sc.start * fps)), int(round(sc.end * fps))) for sc in sections]
        if total:
            ranges = [(min(a, total - 1), min(b, total - 1)) for a, b in ranges]
        ranges = [(a, b) for a, b in ranges if b > a]
        if not ranges:
            cap.release()
            raise ValueError(f"{Path(path).name}: none of the marked sections are inside the video")
        stride = max(1, math.ceil(sum(b - a + 1 for a, b in ranges) / max_frames))
        gstride = max(1, math.ceil(total / glance_frames)) if total else stride
        end = ranges[-1][1] if not total else total - 1
    else:
        stride = max(1, math.ceil(total / max_frames)) if total else 1
        gstride, end = 0, None
    grays, colors, idx, sharp, sec = [], [], [], [], []
    glance = ([], [], []) if ranges else None                # grays, colours, frame numbers
    r = 0
    i = 0
    while True:
        if should_stop and should_stop():
            cap.release()
            raise InterruptedError("Video processing stopped.")
        if end is not None and i > end:
            break
        ok = cap.grab()
        if not ok:
            break
        if ranges:
            while r < len(ranges) and i > ranges[r][1]:
                r += 1
            take = r < len(ranges) and ranges[r][0] <= i and (i - ranges[r][0]) % stride == 0
            look = i % gstride == 0
        else:
            take, look = i % stride == 0, False
        if take or look:
            ok, fr = cap.retrieve()
            if not ok:
                break
            h, w = fr.shape[:2]
            s = min(1.0, side / max(h, w))
            sm = cv2.resize(fr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else fr
            g = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
            if take:
                grays.append(g); colors.append(sm); idx.append(i); sharp.append(_sharpness(g))
                sec.append(r if ranges else 0)
            if look:
                glance[0].append(g); glance[1].append(sm); glance[2].append(i)
            if progress and total:
                progress(0.4 * i / (end or total), f"Reading video {i}/{total}")
        i += 1
    cap.release()
    if len(grays) < 3:
        raise ValueError(f"{Path(path).name}: too few readable frames"
                         + (" in the marked sections (make them longer)" if ranges else ""))
    return (grays, colors, idx, np.array(sharp), max(total, i), fps, stride,
            np.array(sec) if ranges else None, glance)


def _motion(grays: List[np.ndarray], should_stop=None):
    """Per step: median displacement of all tracked features, of the moving
    ones, and the share of features that didn't move."""
    n = len(grays)
    allm, movm, static = np.zeros(n), np.zeros(n), np.zeros(n)
    h, w = grays[0].shape
    for k in range(1, n):
        if should_stop and should_stop():
            raise InterruptedError("Video processing stopped.")
        p0 = cv2.goodFeaturesToTrack(grays[k - 1], 600, 0.01, max(4, w // 80))
        if p0 is None or len(p0) < 10:
            continue
        p1, st, _ = cv2.calcOpticalFlowPyrLK(grays[k - 1], grays[k], p0, None, winSize=(21, 21), maxLevel=3)
        ok = st.ravel() == 1
        if ok.sum() < 10:
            continue
        d = np.linalg.norm((p1 - p0).reshape(-1, 2)[ok], axis=1)
        allm[k] = np.median(d)
        still = d < 0.35
        static[k] = still.mean()
        movm[k] = np.median(d[~still]) if (~still).sum() >= 8 else 0.0
    return allm, movm, static


def _is_turntable(allm, movm, static) -> bool:
    moving = movm > 0.8                                   # steps where something moves
    if moving.sum() < max(3, 0.25 * len(movm)):
        return False
    # camera still (much of the picture static) while part of it moves
    return float(np.median(static[moving])) > 0.3


def _foreground_masks(colors: List[np.ndarray], thresh: float = 28.0, should_stop=None) -> List[np.ndarray]:
    k = max(1, len(colors) // 60)
    stack = np.stack(colors[::k]).astype(np.int16)
    bg = np.median(stack, axis=0).astype(np.int16)
    masks = []
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    for c in colors:
        if should_stop and should_stop():
            raise InterruptedError("Video processing stopped.")
        diff = np.abs(c.astype(np.int16) - bg).max(axis=2).astype(np.uint8)
        m = (cv2.GaussianBlur(diff, (5, 5), 0) > thresh).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ker)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker, iterations=3)
        # keep the big blobs (the object), fill its holes
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
        if n > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            keep = 1 + np.nonzero(areas >= 0.15 * areas.max())[0]
            m = np.isin(lab, keep).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(m)
        cv2.drawContours(filled, cnts, -1, 1, -1)
        masks.append(cv2.dilate(filled, ker))
    return masks


# ─────────────────────────────────────────────── edited footage (reviews, ads)


def _carried_over(g0: np.ndarray, g1: np.ndarray) -> float:
    """Share of features tracked from g0 to g1 that come back to where they started when
    tracked back. Within a shot this stays high even when the camera moves fast (0.7 or
    more on real footage); across a cut almost nothing comes back (0.1 or less)."""
    h, w = g0.shape
    p0 = cv2.goodFeaturesToTrack(g0, 600, 0.01, max(4, w // 80))
    if p0 is None or len(p0) < 30:
        return 1.0
    p1, s1, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, winSize=(21, 21), maxLevel=3)
    p2, s2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, winSize=(21, 21), maxLevel=3)
    back = np.linalg.norm((p2 - p0).reshape(-1, 2), axis=1)
    return float(np.mean((s1.ravel() == 1) & (s2.ravel() == 1) & (back < 1.0)))


def _shots(grays: List[np.ndarray], colors: List[np.ndarray], allm: np.ndarray, should_stop=None) -> List[tuple]:
    """Hard cuts: the picture changes all at once (colour histogram and pixels) and the
    tracked features don't carry over. Returns [(start, end)) ranges of analysis frames."""
    n = len(grays)
    pix = np.zeros(n); corr = np.ones(n)
    prev_h = None
    for k, c in enumerate(colors):
        if should_stop and should_stop():
            raise InterruptedError("Video processing stopped.")
        hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
        hst = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
        cv2.normalize(hst, hst)
        if prev_h is not None:
            corr[k] = cv2.compareHist(prev_h, hst, cv2.HISTCMP_CORREL)
            pix[k] = float(np.mean(cv2.absdiff(grays[k], grays[k - 1])))
        prev_h = hst
    sharp_cache: dict = {}

    def sharp_of(j: int) -> float:
        if j not in sharp_cache:
            sharp_cache[j] = _sharpness(grays[j])
        return sharp_cache[j]

    cuts = [0]
    for k in range(1, n):
        near = np.r_[pix[max(1, k - 6):k], pix[k + 1:k + 7]]
        base = float(np.median(near)) if len(near) else 0.0
        m_near = float(np.median(np.r_[allm[max(1, k - 6):k], allm[k + 1:k + 7]] + 1e-6))
        jump = allm[k] > max(15.0, 6 * m_near)
        # a cut: the picture jumps at once, far more than just before and after it
        cut = (pix[k] > max(15.0, 2.5 * base) and (jump or corr[k] < 0.8 or pix[k] > 3.5 * base)) or \
            (corr[k] < 0.55 and pix[k] > 18)
        # Two shots that look alike (the same object in two places with the same kind of
        # floor, a busy texture filmed on the move): colours and pixel change hardly differ
        # from the frames around the cut. What gives the cut away is that almost nothing
        # tracked across it comes back to where it started when tracked back.
        # A blurred frame (a fast jerk of the camera) loses the features too, so both frames
        # must be about as sharp as the frames around them.
        if not cut and pix[k] > 8 and (pix[k] > 1.15 * base or allm[k] > max(6.0, 3 * m_near)):
            sh = [sharp_of(j) for j in range(max(0, k - 6), min(n, k + 7))]
            if min(sharp_of(k - 1), sharp_of(k)) >= 0.5 * float(np.median(sh)):
                cut = _carried_over(grays[k - 1], grays[k]) < 0.3
        if cut and k - cuts[-1] >= 2:
            cuts.append(k)
    cuts.append(len(grays))
    return [(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]


def _overlay_mask(grays: List[np.ndarray], allm: np.ndarray, shots, win: int = 6, static_px: float = 6.0,
                  should_stop=None):
    """Burned-in overlays (channel logo, watermark, frames, black bars) stay put on screen
    for *the whole shot* and look the same in shot after shot while the picture moves under
    them. A subject the camera follows (a car in a tracking shot, an orbit that keeps the car
    centred) also stays put on screen for a few frames, but it turns as the camera goes round,
    so over the whole shot it changes, and it is never taken for an overlay. (Checking only a
    few frames at a time hid parts of the subject itself in walk-round clips.)
    Returns a 0/1 mask (1 = overlay) at analysis size, or None."""
    h, w = grays[0].shape
    per_shot = []                                      # (still map, look) of each moving shot
    for a, b in shots:
        if should_stop and should_stop():
            raise InterruptedError("Video processing stopped.")
        if b - a < win or sum(1 for k in range(a + 1, b) if allm[k] >= 1.0) < win // 2:
            continue                                   # camera not moving: says nothing
        s1 = np.zeros((h, w), np.float64); s2 = np.zeros((h, w), np.float64)
        for k in range(a, b):
            if should_stop and should_stop():
                raise InterruptedError("Video processing stopped.")
            g = grays[k].astype(np.float64); s1 += g; s2 += g * g
        n = b - a
        std = np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 0))
        per_shot.append((std < static_px, np.median(np.stack(grays[a:b]), axis=0).astype(np.float32)))
    if len(per_shot) < 3:
        return None
    still_share = np.mean([m for m, _ in per_shot], axis=0)
    looks = np.stack([g for _, g in per_shot])
    # same look wherever it is still: compare each shot's look with the typical look
    typical = np.median(looks, axis=0)
    same = np.mean([(np.abs(g - typical) < 14) & m for m, g in per_shot], axis=0)
    ref = typical
    edge = cv2.magnitude(cv2.Sobel(ref, cv2.CV_32F, 1, 0), cv2.Sobel(ref, cv2.CV_32F, 0, 1)) > 40
    edge = cv2.dilate(edge.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    m = ((still_share > 0.4) & (same > 0.35) & edge).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # thin text (a small watermark, a handle) is only a pixel or two wide at this size, so the
    # opening above erases it: keep what is still and identical in nearly every shot anyway
    # text is sharp strokes with corners (high min-eigenvalue); the still outline of a slowly
    # turning subject is a smooth curve with hardly any
    sure = ((still_share > 0.8) & (same > 0.8) & edge).astype(np.uint8)
    sure = cv2.morphologyEx(sure, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n_, lab, stats, _ = cv2.connectedComponentsWithStats(sure, connectivity=8)
    if n_ > 1:
        mev = cv2.cornerMinEigenVal(np.clip(ref, 0, 255).astype(np.float32), 3)
        for j in range(1, n_):
            if stats[j, cv2.CC_STAT_AREA] > 0.02 * h * w or np.percentile(mev[lab == j], 90) < 50:
                sure[lab == j] = 0
    m = cv2.morphologyEx(m | sure, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    m = cv2.dilate(m, np.ones((9, 9), np.uint8))
    if m.mean() > 0.4 or not m.any():                       # whole frame "still": not overlays
        return None
    return m


def _pick(motion: np.ndarray, sharp: np.ndarray, target: int, min_rel_sharp: float):
    cum = np.cumsum(motion)
    total = float(cum[-1])
    if total <= 0:
        return [int(np.argmax(sharp))], 0
    bins = np.minimum((cum / total * target).astype(int), target - 1)
    floor = min_rel_sharp * float(np.median(sharp))
    picked, skipped = [], 0
    for b in range(target):
        cand = np.nonzero(bins == b)[0]
        if not len(cand):
            continue
        # among the nearly-sharpest frames of this step, the one nearest its
        # centre (keeps the spacing even instead of clumping at step edges)
        ok = cand[sharp[cand] >= 0.8 * sharp[cand].max()]
        centre = (b + 0.5) / target * total
        best = ok[np.argmin(np.abs(cum[ok] - centre))]
        if sharp[best] < floor:
            skipped += 1
            continue
        picked.append(int(best))
    return picked, skipped


def smart_frames(video_path: str, out_dir: str, *, target: int = 80, mode: str = "auto",
                 analysis_frames: int = 1200, analysis_side: int = 480, min_rel_sharp: float = 0.35,
                 sections: Optional[Sequence[Section]] = None,
                 removals: Optional[Sequence["ignore.Removal"]] = None,
                 progress: Optional[Callable[[float, str], None]] = None, should_stop=None) -> VideoFrames:
    """Pick about `target` sharp frames, evenly spread by camera/object motion.
    mode: "auto" | "orbit" (camera moves) | "turntable" (object spins) | "footage" (edited).
    sections: only take frames from these stretches of the video (start/end in seconds),
    as many as you like; a section's box marks the subject on one of its frames.
    removals: things to leave out (a presenter walking round the car, a logo), each a box on
    one frame; followed through its shot and marked in the kept frames (see ignore.py)."""
    pr = progress or (lambda f, m: None)
    secs: List[Section] = []
    if sections:
        cap = cv2.VideoCapture(video_path)
        n_, fps_ = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0), float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        cap.release()
        secs = clean_sections(sections, n_ / fps_ if n_ else None)
        if not secs:
            raise ValueError(f"{Path(video_path).name}: none of the marked sections are inside the video")
    (grays, colors, idx, sharp, total, fps, stride, sec_of,
     glance) = _analyse(video_path, analysis_frames, analysis_side, pr, secs or None,
                        should_stop=should_stop)
    pr(0.45, "Measuring motion")
    allm, movm, static = _motion(grays, should_stop=should_stop)
    if sec_of is not None:
        # from one section to the next the picture jumps: that's not camera motion
        jump = np.r_[False, sec_of[1:] != sec_of[:-1]]
        allm[jump] = 0.0; movm[jump] = 0.0; static[jump] = 0.0
        shots = []
        for si in np.unique(sec_of):
            a = int(np.argmax(sec_of == si)); b = a + int((sec_of == si).sum())
            shots += [(a + x, a + y) for x, y in _shots(grays[a:b], colors[a:b], allm[a:b], should_stop=should_stop)]
        cuts_inside = len(shots) - len(np.unique(sec_of))
        g_shots = []
        if glance and len(glance[0]) >= 3:
            g_allm = _motion(glance[0], should_stop=should_stop)[0]
            g_shots = _shots(glance[0], glance[1], g_allm, should_stop=should_stop)
        edited = cuts_inside > 0 or len(g_shots) >= 2
    else:
        shots = _shots(grays, colors, allm, should_stop=should_stop)
        edited = len(shots) >= 2
    footage = mode == "footage" or (mode == "auto" and edited)
    tt = (not footage) and (_is_turntable(allm, movm, static) if mode == "auto" else (mode == "turntable"))
    masks = _foreground_masks(colors, should_stop=should_stop) if tt else None
    overlay = None
    if footage:
        if sec_of is not None and len(g_shots) >= 3:
            # the whole video, not just your sections: overlays are what stays the same across
            # *all* its shots; across only the subject's shots the subject itself can look alike
            overlay = _overlay_mask(glance[0], g_allm, g_shots, should_stop=should_stop)
        else:
            overlay = _overlay_mask(grays, allm, shots, should_stop=should_stop)
    shot_of = np.zeros(len(grays), int)
    if footage:
        # frames go to the shots where the camera really moves; still shots (talking
        # heads, static beauty shots) get at most one; each cut starts afresh
        picked, skipped = [], 0
        mot = allm.copy()
        for si, (a, b) in enumerate(shots):
            if should_stop and should_stop():
                raise InterruptedError("Video processing stopped.")
            shot_of[a:b] = si
            mot[a] = 0.0
        total_motion = float(sum(mot[a:b].sum() for a, b in shots)) or 1.0
        per_frame = (1.0 / stride) if sec_of is not None else len(grays) / max(1, total)
        min_len = max(2, int(0.6 * per_frame * fps))                      # ~0.6 s
        for si, (a, b) in enumerate(shots):
            m = mot[a:b]
            if b - a < min_len:
                continue
            share = m.sum() / total_motion
            want_n = int(round(target * share))
            if want_n < 2 or float(np.median(m[1:] if len(m) > 1 else m)) < 0.5:
                k = a + int(np.argmax(sharp[a:b]))
                if sharp[k] >= min_rel_sharp * float(np.median(sharp)):
                    picked.append(k)
                continue
            pk, sk = _pick(m, sharp[a:b], want_n, min_rel_sharp)
            picked += [a + k for k in pk]; skipped += sk
    else:
        motion = movm if tt else allm
        picked, skipped = _pick(motion, sharp, target, min_rel_sharp)
    # the frame each section's box was drawn on is always kept (the box is for that frame)
    box_k: Dict[int, int] = {}
    if sec_of is not None:
        for si, sc in enumerate(secs):
            if sc.box is None:
                continue
            ks = np.nonzero(sec_of == si)[0]
            if not len(ks):
                continue
            at = sc.box_at if sc.box_at is not None else 0.5 * (sc.start + sc.end)
            k = int(ks[np.argmin(np.abs(np.array(idx)[ks] / fps - at))])
            box_k[k] = si
            if k not in picked:
                picked.append(k)
    want = {idx[k]: k for k in picked}
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    stem = short_stem(Path(video_path).name)       # frame names stay short whatever the video is called
    for old in (out / ignore.DIR).glob(f"{stem}_*.png"):
        old.unlink()                                  # what an earlier run left out
    cap = cv2.VideoCapture(video_path)
    paths, i = [], 0
    frame_of: Dict[str, int] = {}
    boxes: Dict[str, Tuple[float, float, float, float]] = {}
    last = max(want) if want else -1
    while i <= last:
        if should_stop and should_stop():
            cap.release()
            raise InterruptedError("Video processing stopped.")
        ok = cap.grab()
        if not ok:
            break
        if i in want:
            ok, fr = cap.retrieve()
            if ok:
                k = want[i]
                h, w = fr.shape[:2]
                if footage:
                    tag = f"{stem}_s{shot_of[k]:02d}_{len(paths):04d}"
                    if overlay is not None:
                        # overlays hidden (transparent): no features there, nothing to train on
                        m = cv2.resize((1 - overlay) * 255, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.uint8)
                        fr = fr.copy(); fr[m < 128] = 0
                        p = out / f"{tag}.png"
                        cv2.imwrite(str(p), np.dstack([fr, m]))
                    else:
                        p = out / f"{tag}.jpg"
                        cv2.imwrite(str(p), fr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                elif tt:
                    m = cv2.resize(masks[k] * 255, (w, h), interpolation=cv2.INTER_LINEAR)
                    m = cv2.GaussianBlur(m, (5, 5), 0)
                    fr = fr.copy(); fr[m < 128] = 0
                    p = out / f"{stem}_{len(paths):04d}.png"
                    cv2.imwrite(str(p), np.dstack([fr, m]))
                else:
                    p = out / f"{stem}_{len(paths):04d}.jpg"
                    cv2.imwrite(str(p), fr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                paths.append(str(p))
                frame_of[str(p)] = i
                if k in box_k:
                    x0, y0, x1, y1 = secs[box_k[k]].box
                    boxes[str(p)] = (x0 * w, y0 * h, x1 * w, y1 * h)
                pr(0.5 + 0.5 * len(paths) / max(1, len(want)), f"Saving frame {len(paths)}/{len(want)}")
        i += 1
    cap.release()
    left_out = 0
    if removals:
        left_out = ignore.apply_removals(video_path, removals, frame_of,
                                         progress=lambda f, m: pr(0.97 + 0.03 * f, m))
    info = {"mode": "footage" if footage else "turntable" if tt else "orbit",
            "shots": len(shots), "shots_used": len({int(shot_of[k]) for k in picked}) if footage else 1,
            "overlay_share": float(overlay.mean()) if overlay is not None else 0.0,
            "static_share": float(np.median(static[movm > 0.8])) if (movm > 0.8).any() else 0.0}
    if removals:
        info["left_out"] = {"marked": len(removals), "frames": left_out}
    if secs:
        used = [int(sec_of[k]) for k in picked]
        info["sections"] = [{"start": sc.start, "end": sc.end, "frames": used.count(si), "box": sc.box is not None}
                            for si, sc in enumerate(secs)]
    return VideoFrames(paths=paths, turntable=tt, frames_in_video=total, fps=fps,
                       picked=sorted(want), skipped_blurry=skipped, info=info, boxes=boxes, sections=secs)
