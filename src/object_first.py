"""
Line up the object, not the room (CPU, no AI).

One object shot in several setups — walked round in one car park and again in another,
a shoe upright and then flipped, a product on two tables, the cuts of a review video —
doesn't line up as one scene: the backgrounds differ (or stay put while the object
moved), so whole-photo matching either can't join the setups or joins them wrongly.

This runs *before* alignment and cuts the object out of every photo, so alignment only
ever sees the object and every setup lands in one model:

1. Setups. Each photo's setup is found from what you already have: the shot of an
   edited video, its folder, its name ("front_01", "back_01"), or a gap in capture time.
2. Seeds. Either your box on one photo (one per setup is best), or automatically: the
   parts of the photos that match into *other setups* are the object. When the
   background stayed put and the object moved, matches between setups follow two
   different motions; the one in the middle of the frames is the object.
3. Following. The object is followed from the seeds into every other photo (matches
   that follow the object's motion), and GrabCut cuts it out there.
4. Cut-outs. Transparent PNGs (lens data kept). Alignner's features, dense cloud, splats
   and Brush export only use the object in them.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .masking import _Feat, _features, grabcut_seeds, grabcut_shape, write_cutouts

Progress = Optional[Callable[[float, str], None]]


# ─────────────────────────────────────────────── setups


def _exif_time(path: str) -> Optional[float]:
    try:
        from PIL import Image
        import datetime as dt
        with Image.open(path) as im:
            ex = im.getexif()
            raw = ex.get_ifd(0x8769).get(36867) or ex.get(306)
        if not raw:
            return None
        return dt.datetime.strptime(str(raw).strip("\x00 "), "%Y:%m:%d %H:%M:%S").timestamp()
    except Exception:  # noqa: BLE001
        return None


def _name_group(path: str) -> str:
    stem = Path(path).stem
    m = re.match(r"^(.*?)[_\-\s.]?\d+$", stem)
    return (m.group(1) if m else stem).lower()


def setups_of(paths: Sequence[str], *, gap_minutes: float = 15.0) -> Dict[str, str]:
    """Which setup (session) each photo belongs to. First that splits the set wins:
    edited-video shot tag, folder, file name group, capture-time gap. One setup otherwise."""
    from .sfm import IncrementalSfM
    paths = list(paths)

    def usable(groups: Dict[str, str]) -> bool:
        vals = list(groups.values())
        n = {g: vals.count(g) for g in set(vals)}
        return len(n) >= 2 and sum(1 for c in n.values() if c >= 2) >= 2

    shots = {p: IncrementalSfM._shot_of(p) for p in paths}
    if any(shots.values()):
        # Frames from edited videos: each shot of each video is its own setup ("a_s00_…" and
        # "b_s00_…" are different videos). Frames without a tag group by their video's name.
        def shot_group(p: str) -> str:
            if not shots[p]:
                return _name_group(p)
            video = re.sub(r"_s\d{2}_\d{4}$", "", Path(p).stem)
            return f"{video} shot {shots[p]}"
        tagged = {p: shot_group(p) for p in paths}
        if usable(tagged):
            if len({re.sub(r" shot \d{2}$", "", g) for g in tagged.values()}) == 1:
                return {p: "shot " + shots[p] if shots[p] else g for p, g in tagged.items()}
            return tagged
    folders = {p: str(Path(p).parent) for p in paths}
    if usable(folders):
        return {p: Path(f).name for p, f in folders.items()}
    names = {p: _name_group(p) for p in paths}
    if usable(names):
        return names
    times = {p: _exif_time(p) for p in paths}
    if all(t is not None for t in times.values()):
        order = sorted(paths, key=lambda p: times[p])
        out, k = {}, 0
        for i, p in enumerate(order):
            if i and times[p] - times[order[i - 1]] > gap_minutes * 60:
                k += 1
            out[p] = f"session {k + 1}"
        if usable(out):
            return out
    return {p: "one setup" for p in paths}


# ─────────────────────────────────────────────── matching with two motions


def _ratio_matches(a: _Feat, b: _Feat, ratio: float = 0.8) -> Tuple[np.ndarray, np.ndarray]:
    """Index pairs (ia, ib) that pass the ratio test both ways."""
    if len(a.desc) < 8 or len(b.desc) < 8:
        return np.zeros(0, int), np.zeros(0, int)
    fl = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=48))
    ab = fl.knnMatch(a.desc, b.desc, k=2)
    fwd = {m[0].queryIdx: m[0].trainIdx for m in ab if len(m) == 2 and m[0].distance < ratio * m[1].distance}
    if len(fwd) < 12:
        return np.zeros(0, int), np.zeros(0, int)
    ba = fl.knnMatch(b.desc, a.desc, k=1)
    back = {m[0].queryIdx: m[0].trainIdx for m in ba if m}
    pairs = [(i, j) for i, j in fwd.items() if back.get(j) == i]
    if not pairs:
        return np.zeros(0, int), np.zeros(0, int)
    ia, ib = np.array(pairs).T
    return ia, ib


def motion_groups(pa: np.ndarray, pb: np.ndarray, *, min_inliers: int = 15, max_groups: int = 2,
                  thresh: float = 2.5) -> List[np.ndarray]:
    """Matches split by how they move between the two photos (one rigid scene = one
    fundamental matrix). An object moved against a background that stayed put gives two."""
    left = np.arange(len(pa))
    groups = []
    for _ in range(max_groups):
        if len(left) < max(min_inliers, 8):
            break
        try:
            F, inl = cv2.findFundamentalMat(pa[left].astype(np.float32), pb[left].astype(np.float32),
                                            cv2.USAC_MAGSAC, thresh, 0.999, 4000)
        except cv2.error:
            break
        if F is None or inl is None:
            break
        inl = inl.ravel().astype(bool)
        if inl.sum() < min_inliers:
            break
        groups.append(left[inl])
        left = left[~inl]
    return groups


def _generous(m: Optional[np.ndarray], fg: np.ndarray, grow: float = 0.025) -> Optional[np.ndarray]:
    """GrabCut on a busy object often keeps only part of it. For lining up, a little
    background round the object costs nothing, a missing piece of object costs matches:
    add the outline of the object's matches and grow the mask a few percent."""
    if m is None:
        return None
    h, w = m.shape
    out = m.copy()
    fg = _robust(fg)
    if len(fg) >= 3:
        hull = cv2.convexHull(fg.astype(np.float32)).astype(np.int32)
        cv2.fillConvexPoly(out, hull, 1)
    r = max(3, int(grow * max(h, w)))
    return cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))


def _robust(fg: np.ndarray) -> np.ndarray:
    """Object matches minus strays far from the rest."""
    if len(fg) < 8:
        return fg
    med = np.median(fg, 0)
    d = np.linalg.norm(fg - med, axis=1)
    return fg[d <= 2.5 * np.median(d) + 1e-6]


def _core(m: Optional[np.ndarray], fg: np.ndarray) -> Optional[np.ndarray]:
    """The confident part of the object, used to follow it into the next photo: GrabCut
    kept close to the outline of the object's own matches (it can spill onto a floor of
    the same colours), and never smaller than that outline (it can also shrink a busy
    object photo after photo)."""
    if m is None or len(fg) < 3:
        return m
    fg = _robust(fg)
    h, w = m.shape
    hull = np.zeros_like(m)
    cv2.fillConvexPoly(hull, cv2.convexHull(fg.astype(np.float32)).astype(np.int32), 1)
    r = max(3, int(0.03 * max(h, w)))
    near = cv2.dilate(hull, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    return (m & near) | hull


def _centrality(pts: np.ndarray, w: int, h: int) -> float:
    """Lower = more like the object: near the middle of the frame and compact."""
    c = np.array([w / 2.0, h / 2.0]); s = float(max(w, h))
    off = np.linalg.norm(pts.mean(0) - c) / s
    spread = float(np.sqrt(np.mean(np.sum((pts - pts.mean(0)) ** 2, 1)))) / s
    return off + 0.5 * spread


def _spread(pts: np.ndarray, w: int, h: int) -> float:
    return float(np.sqrt(np.mean(np.sum((pts - pts.mean(0)) ** 2, 1)))) / float(max(w, h))


def _object_group(groups: List[np.ndarray], pa, pb, fa: _Feat, fb: _Feat,
                  max_spread: float = 0.27) -> Optional[np.ndarray]:
    """The matches that follow the object. Matches spread evenly over the whole frame
    (spread ≈ 0.36) are a room or a street that stayed put, not the object, even when
    they are the only motion found; the object is a compact lump near the middle."""
    ha, wa = fa.img.shape[:2]; hb, wb = fb.img.shape[:2]
    ok = [g for g in groups if max(_spread(pa[g], wa, ha), _spread(pb[g], wb, hb)) < max_spread]
    if not ok:
        return None
    score = [_centrality(pa[g], wa, ha) + _centrality(pb[g], wb, hb) for g in ok]
    return ok[int(np.argmin(score))]


# ─────────────────────────────────────────────── seeds


def auto_seeds(paths: List[str], setups: Dict[str, str], feats: Dict[str, _Feat], *,
               per_setup: int = 8, min_hits: int = 2, progress: Progress = None) -> Dict[str, np.ndarray]:
    """Seed masks where the object is clear: features that match into photos of *other*
    setups, following the object's motion."""
    pr = progress or (lambda f, m: None)
    by_setup: Dict[str, List[str]] = {}
    for p in paths:
        by_setup.setdefault(setups[p], []).append(p)
    pick = {s: [ps[i] for i in np.linspace(0, len(ps) - 1, min(per_setup, len(ps))).round().astype(int)]
            for s, ps in by_setup.items()}
    hits = {p: np.zeros(len(feats[p].pts), np.int32) for p in paths}
    names = sorted(pick)
    pairs = [(a, b) for i, s in enumerate(names) for t in names[i + 1:] for a in pick[s] for b in pick[t]]
    for k, (a, b) in enumerate(pairs):
        ia, ib = _ratio_matches(feats[a], feats[b])
        if len(ia) >= 15:
            pa, pb = feats[a].pts[ia], feats[b].pts[ib]
            g = _object_group(motion_groups(pa, pb), pa, pb, feats[a], feats[b])
            if g is not None:
                hits[a][ia[g]] += 1; hits[b][ib[g]] += 1
        if k % 10 == 0 or k == len(pairs) - 1:
            pr((k + 1) / max(1, len(pairs)), f"Matching across setups {k + 1}/{len(pairs)}")
    seeds = {}
    for p in paths:
        f = feats[p]
        fg = f.pts[hits[p] >= min_hits]
        if len(fg) >= 25:
            m = _core(grabcut_seeds(f.img, fg, f.pts[hits[p] == 0]), fg)
            if m is not None and 0.005 < m.mean() < 0.7:
                seeds[p] = m
    return seeds


def box_seeds(boxes: Dict[str, Tuple[float, float, float, float]], feats: Dict[str, _Feat]) -> Dict[str, np.ndarray]:
    """Your boxes (x0, y0, x1, y1 in the photo's own pixels) or lassos ([(x, y), …], same pixels)."""
    out = {}
    for p, b in boxes.items():
        f = feats[p]
        try:
            m = grabcut_shape(f.img, b, f.scale)
        except (ValueError, cv2.error):
            continue
        if m.any():
            out[p] = m
    return out


# ─────────────────────────────────────────────── following the object


def follow(paths: List[str], seeds: Dict[str, np.ndarray], feats: Dict[str, _Feat], setups: Dict[str, str], *,
           min_matches: int = 14, refs_per_setup: int = 4, progress: Progress = None):
    """Masks for every photo: matches from masked photos that follow the object's motion
    outline it; GrabCut cuts it out. Each new mask becomes a reference."""
    pr = progress or (lambda f, m: None)
    masks = dict(seeds)
    found = {p: -1 for p in seeds}
    fgs: Dict[str, np.ndarray] = {}

    def on_mask(p, idx):
        m = masks[p]; h, w = m.shape
        xy = feats[p].pts[idx]
        return m[np.clip(xy[:, 1].astype(int), 0, h - 1), np.clip(xy[:, 0].astype(int), 0, w - 1)] > 0

    for _ in range(6):
        todo = [p for p in paths if p not in masks]
        if not todo:
            break
        progressed = False
        for p in todo:
            # references: the closest photos of its own setup first, then a few of each other setup
            same = [r for r in masks if setups[r] == setups[p]]
            same.sort(key=lambda r: abs(paths.index(r) - paths.index(p)))
            other = {}
            for r in masks:
                if setups[r] != setups[p]:
                    other.setdefault(setups[r], []).append(r)
            refs = same[:refs_per_setup] + [r for rs in other.values() for r in rs[:2]]
            best, fg, bg = 0, None, None
            for r in refs:
                ir, ip = _ratio_matches(feats[r], feats[p])
                if len(ir) < 12:
                    continue
                pr_, pp = feats[r].pts[ir], feats[p].pts[ip]
                groups = motion_groups(pr_, pp, min_inliers=12)
                if not groups:
                    continue
                inside = on_mask(r, ir)
                g = max(groups, key=lambda g_: inside[g_].sum())          # the motion the object follows
                obj = g[inside[g]]
                if len(obj) > best:
                    rest = np.setdiff1d(np.arange(len(ir)), obj)
                    best, fg, bg = len(obj), pp[np.isin(np.arange(len(ir)), obj)], pp[rest]
            if best < min_matches:
                continue
            m = _core(grabcut_seeds(feats[p].img, fg, bg), fg)
            if m is None or not (0.005 < m.mean() < 0.75):
                continue
            masks[p] = m; found[p] = best; fgs[p] = fg; progressed = True
            pr(len(masks) / len(paths), f"Found the object in {len(masks)}/{len(paths)} photos")
        if not progressed:
            break
    return masks, found, fgs


# ─────────────────────────────────────────────── the object in 3D, setup by setup


def _bbox(m: np.ndarray, scale: float) -> Optional[Tuple[float, float, float, float]]:
    ys, xs = np.nonzero(m)
    if len(xs) < 20:
        return None
    return (xs.min() / scale, ys.min() / scale, (xs.max() + 1) / scale, (ys.max() + 1) / scale)


def _grow_object(P: np.ndarray, seed_idx: np.ndarray, up: np.ndarray) -> np.ndarray:
    """The object's 3D points: start from the points the seed photos see on it, drop the
    level surface it stands on, and grow through neighbouring points (round its back),
    no further than a sensible size."""
    from scipy.spatial import cKDTree
    from .masking import _plane_ransac
    S = P[seed_idx]
    if len(S) < 8:
        return seed_idx
    tree = cKDTree(P)
    dd, _ = tree.query(S, k=min(6, len(P)))
    step = 2.5 * float(np.median(dd[:, -1]))
    c = np.median(S, 0)
    ext = float(np.percentile(np.linalg.norm(S - c, axis=1), 90)) + 1e-9
    near = np.nonzero(np.linalg.norm(P - c, axis=1) < 4.0 * ext)[0]
    keep = np.ones(len(P), bool)
    if len(near) > 100:
        pl, n_in = _plane_ransac(P[near], 0.05 * ext, iters=600, up=up)
        if pl is not None and n_in > 0.1 * len(near):
            n, d = pl
            if n @ up < 0:
                n, d = -n, -d
            if np.median(S @ n + d) > 0:            # the seed stands on it, not under it
                keep = (P @ n + d) > 0.06 * ext
    limit = 2.5 * ext
    inside = np.zeros(len(P), bool)
    frontier = [i for i in seed_idx if keep[i]]
    inside[frontier] = True
    while frontier:
        nxt = []
        for nb in tree.query_ball_point(P[frontier], step):
            for j in nb:
                if not inside[j] and keep[j] and np.linalg.norm(P[j] - c) < limit:
                    inside[j] = True; nxt.append(j)
        frontier = nxt
    return np.nonzero(inside)[0]


def _look_at(Cs: np.ndarray, Ds: np.ndarray) -> Tuple[Optional[np.ndarray], float]:
    """The point every camera looks at, and how well the views pin it down (0 = their
    lines of sight are parallel, as in a tracking shot; 1 = from all round)."""
    A = np.zeros((3, 3)); b = np.zeros(3)
    for C, d in zip(Cs, Ds):
        Pm = np.eye(3) - np.outer(d, d)
        A += Pm; b += Pm @ C
    ev = np.linalg.eigvalsh(A / max(1, len(Cs)))
    c = np.linalg.lstsq(A, b, rcond=None)[0]
    in_front = np.mean([(c - C) @ d > 0 for C, d in zip(Cs, Ds)])
    return (c if in_front > 0.8 else None), float(ev[0])


def masks_3d(paths: List[str], seeds: Optional[Dict[str, np.ndarray]], feats: Dict[str, _Feat], *,
             progress: Progress = None, diagnostics: Optional[List[str]] = None) -> Dict[str, np.ndarray]:
    """Within one setup the object and its surroundings don't move, so photos can't tell
    them apart, but 3D can. The setup is lined up on its own (quickly); the object is
    started from what your box (or the photos matched across setups) shows, or, with
    nothing given, from what every camera looks at; then the surface it stands on is
    dropped, the object is grown round its back, and its outline drawn in every photo."""
    from .sfm import IncrementalSfM
    from .masking import views_of, silhouette, _load
    pr = progress or (lambda f, m: None)
    rec = IncrementalSfM(max_features=5000, feature_max_side=1600, affine="auto", guided=True, complete=False, rescue=False, local_contrast=False,
                         progress=lambda f, m: pr(0.7 * f, "Lining up the setup: " + m)).run(paths)
    tracks = rec.points
    vs = views_of(rec)
    if len(tracks) < 200 or len(vs.paths) < 3:
        if diagnostics is not None:
            diagnostics.append(
                f"3D masking skipped: this setup has {len(tracks)} triangulated tracks and "
                f"{len(vs.paths)} registered views; it needs at least 200 tracks and 3 views."
            )
        return {}
    P = np.array([t.xyz for t in tracks], float)
    seed_idx: List[int] = []
    for k, t in enumerate(tracks):
        for vid, kp in t.obs.items():
            v = rec.views[vid]
            m = (seeds or {}).get(v.path)
            if m is None or not v.registered:
                continue
            x, y = v.keypoints[kp] * feats[v.path].scale
            if 0 <= int(y) < m.shape[0] and 0 <= int(x) < m.shape[1] and m[int(y), int(x)]:
                seed_idx.append(k); break
    if len(seed_idx) < 12:
        Cs = np.array([-R.T @ t for R, t in zip(vs.R, vs.t)]); Ds = np.array([R[2] for R in vs.R])
        c, spread = _look_at(Cs, Ds)
        if c is None or spread < 0.08:
            if diagnostics is not None:
                diagnostics.append(
                    "3D masking could not infer a stable object centre from the camera paths "
                    "(tracking-shot or weak-parallax geometry); provide an object box or improve "
                    "the views around the object."
                )
            return {}                     # tracking shot / no clear centre: can't tell without a seed
        d = np.linalg.norm(P - c, axis=1)
        seed_idx = list(np.argsort(d)[: max(30, len(P) // 25)])
    up = np.mean([-R[1] for R in vs.R], axis=0); up /= np.linalg.norm(up) + 1e-12
    obj = _grow_object(P, np.array(seed_idx), up)
    pts = P[obj]
    out = {}
    for i, p in enumerate(vs.paths):
        img, s_ = _load(p)
        h, w = img.shape[:2]
        K = vs.K[i].copy(); K[:2] *= s_
        m = silhouette(pts, K, vs.R[i], vs.t[i], w, h, img)
        if 0.003 < m.mean() < 0.8:
            out[p] = m
        pr(0.7 + 0.3 * (i + 1) / len(vs.paths), f"Object outline {i + 1}/{len(vs.paths)}")
    if diagnostics is not None:
        if out:
            diagnostics.append(f"3D masking produced conservative silhouettes for {len(out)}/{len(vs.paths)} registered views.")
        else:
            diagnostics.append("3D masking produced no conservative silhouettes; no missing geometry was invented.")
    return out


# ─────────────────────────────────────────────── the whole step


@dataclass
class ObjectFirstResult:
    paths: List[str]                     # cut-outs to align, in the input order
    cutout_of: Dict[str, str]            # original → cut-out
    setups: Dict[str, str]
    seeds: List[str]
    missing: List[str]                   # photos where the object wasn't found (left out)
    how: str
    masks: Dict[str, np.ndarray] = field(default_factory=dict)   # work-size masks as written
    diagnostics: List[str] = field(default_factory=list)  # why optional 3D/follow stages were skipped

    def summary(self) -> str:
        n_setups = len(set(self.setups.values()))
        s = (f"Object cut out of {len(self.paths)}/{len(self.paths) + len(self.missing)} photos "
             f"from {n_setups} setup{'s' if n_setups != 1 else ''} ({self.how})")
        if self.missing:
            s += f"; left out {len(self.missing)} where it wasn't found"
        if self.diagnostics:
            s += "; diagnostics: " + " | ".join(self.diagnostics[:2])
            if len(self.diagnostics) > 2:
                s += f" | and {len(self.diagnostics) - 2} more"
        return s


def object_first(paths: Sequence[str], out_dir: str, *,
                 boxes: Optional[Dict[str, Tuple[float, float, float, float]]] = None,
                 setups: Optional[Dict[str, str]] = None, use_3d: bool = True,
                 fixed: Optional[Dict[str, np.ndarray]] = None,
                 progress: Progress = None) -> ObjectFirstResult:
    """Cut the object out of every photo before alignment. boxes: {photo: (x0, y0, x1, y1)}
    drawn by you (one per setup is best); without boxes the object is found automatically:
    what the cameras of each setup look at, or, for setups too short for that (the shots of
    a review video), what matches across setups.
    fixed: {photo: mask} cut-outs you finished (with the brush, or the automatic cut-out): used
    exactly as they are, and the object is followed from them into the other photos."""
    pr = progress or (lambda f, m: None)
    paths = list(paths)
    if len(paths) < 2:
        raise ValueError("Need at least two photos.")
    st = setups or setups_of(paths)
    if not set(paths).issubset(st):
        missing_setup = [Path(p).name for p in paths if p not in st]
        raise ValueError("Missing setup assignments for: " + ", ".join(missing_setup[:8]))
    fixed = {p: (np.asarray(m) > 0).astype(np.uint8) for p, m in (fixed or {}).items() if p in set(paths) and np.any(m)}
    if fixed and all(p in fixed for p in paths):
        cut = write_cutouts(fixed, out_dir)
        pr(1.0, "Cut-outs ready")
        return ObjectFirstResult(paths=[cut[p] for p in paths if p in cut], cutout_of=cut, setups=st,
                                 seeds=sorted(fixed), missing=[p for p in paths if p not in cut],
                                 how="your finished cut-outs", masks=fixed, diagnostics=[])
    feats = {}
    for k, p in enumerate(paths):
        feats[p] = _features(p)
        pr(0.25 * (k + 1) / len(paths), f"Features {k + 1}/{len(paths)}")
    by_setup: Dict[str, List[str]] = {}
    for p in paths:
        by_setup.setdefault(st[p], []).append(p)
    seeds: Dict[str, np.ndarray] = {}
    if boxes:
        seeds = box_seeds({p: b for p, b in boxes.items() if p in feats}, feats)
        how = "from your box" if len(seeds) == 1 else f"from your {len(seeds)} boxes"
    else:
        how = "found automatically"
    # 3D, setup by setup: the whole object, also the sides only one setup sees
    found3d: Dict[str, np.ndarray] = {}
    diagnostics: List[str] = []
    if not use_3d:
        diagnostics.append("3D masking was disabled; masks rely on supplied seeds and 2D feature-following.")
    todo = [(s_, ps) for s_, ps in by_setup.items() if use_3d and len(ps) >= 4]
    if use_3d:
        for s_, ps in by_setup.items():
            if len(ps) < 4:
                diagnostics.append(f"{s_}: only {len(ps)} photos; 3D masking needs at least 4, so this setup relies on feature-following.")
    for k, (s_, ps) in enumerate(todo):
        own = {p: seeds[p] for p in ps if p in seeds}
        if boxes and not own and len(seeds):
            diagnostics.append(f"{s_}: 3D masking not run because the manual seed belongs to another setup; this setup will be followed from that seed.")
            continue                      # boxes elsewhere: this setup is followed from them below
        setup_diagnostics: List[str] = []
        try:
            found3d.update(masks_3d(ps, own or None, feats,
                                    progress=lambda f, m, k=k, s_=s_: pr(0.25 + 0.5 * (k + f) / len(todo), f"{s_}: {m}"),
                                    diagnostics=setup_diagnostics))
            diagnostics.extend(f"{s_}: {message}" for message in setup_diagnostics)
        except (ValueError, RuntimeError, np.linalg.LinAlgError, cv2.error) as exc:
            diagnostics.append(f"{s_}: 3D masking failed ({type(exc).__name__}: {exc}); falling back to feature-following without inventing geometry.")
    refs = {**seeds, **found3d}
    for p, m in fixed.items():                   # yours are certain: follow the object from them too
        wh = feats[p].img.shape[1::-1]
        refs[p] = (cv2.resize(m * 255, wh, interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)
    if fixed:
        how += f", {len(fixed)} finished by you"
    if not boxes and len(set(st.values())) >= 2 and not {st[p] for p in found3d} >= set(st.values()):
        # setups 3D couldn't settle (too few photos, tracking shots): what matches across setups
        try:
            automatic = auto_seeds(paths, st, feats, progress=lambda f, m: pr(0.75 + 0.1 * f, m))
            refs = {**automatic, **refs}
            if not automatic:
                diagnostics.append("Cross-setup feature matching found no reliable object seed; capture overlapping views of the same object or provide a manual box.")
        except (ValueError, RuntimeError, np.linalg.LinAlgError, cv2.error) as exc:
            diagnostics.append(f"Cross-setup seed discovery failed ({type(exc).__name__}: {exc}); provide a manual object box or stronger overlap.")
    if not refs:
        detail = " ".join(diagnostics[:3])
        raise ValueError("Couldn't find the object on its own. Draw a box round it on one photo (one per "
                         "setup is best), or walk round it so the photos all look at it."
                         + (f" Diagnostics: {detail}" if detail else ""))
    # the rest (setups too small to line up on their own, photos that weren't placed): followed in 2D
    masks, _, fgs = follow(paths, refs, feats, st, progress=lambda f, m: pr(0.85 + 0.13 * f, m))
    full = {p: (_generous(m, np.zeros((0, 2)), grow=0.012) if p in found3d
                else _generous(m, fgs.get(p, np.zeros((0, 2))))) for p, m in masks.items()}
    full.update(fixed)                           # yours are used exactly as they are
    cut = write_cutouts(full, out_dir)
    pr(1.0, "Cut-outs ready")
    kept = [cut[p] for p in paths if p in cut]
    return ObjectFirstResult(paths=kept, cutout_of=cut, setups=st, seeds=list(seeds) or sorted(found3d),
                             missing=[p for p in paths if p not in cut], how=how, masks=full,
                             diagnostics=diagnostics)


def contact_sheet(res: ObjectFirstResult, path: str, side: int = 220, cols: int = 6) -> str:
    """Thumbnails of the cut-outs on a checkerboard, labelled with their setup."""
    tiles = []
    for orig, cp in list(res.cutout_of.items())[: cols * 6]:
        im = cv2.imread(cp, cv2.IMREAD_UNCHANGED)
        if im is None:
            continue
        s = side / max(im.shape[:2])
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        h, w = im.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        board = np.where(((yy // 12 + xx // 12) % 2)[..., None] == 0, 70, 45).astype(np.uint8).repeat(3, 2)
        a = im[:, :, 3:4] / 255.0
        tile = np.full((side, side, 3), 25, np.uint8)
        tile[:h, :w] = (im[:, :, :3] * a + board * (1 - a)).astype(np.uint8)
        cv2.putText(tile, res.setups.get(orig, "")[:18], (6, side - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 255, 0), 1)
        tiles.append(tile)
    if not tiles:
        return ""
    while len(tiles) % cols:
        tiles.append(np.full((side, side, 3), 25, np.uint8))
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(path, sheet)
    return path
