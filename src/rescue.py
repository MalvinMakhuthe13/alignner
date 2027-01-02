"""
Placing the photos the first pass couldn't (CPU only, no AI).

A walk round an object nearly always has a few big jumps: from above to below, round
a plain heel, in close. Ordinary features lose the thread there, and every photo
behind the jump is lost with it, however well those photos fit each other.

Instead of starting over with slow wide-angle features on every pair, this works
outwards from the part that is already solved:

  1. frontier   for each photo still missing, the photos most likely to see the same
                thing: next to it in the sequence, look-alikes, and its best raw matches
  2. wide view  wide-angle (affine-simulated) features, only for those photos
  3. new points the same matching between placed neighbours, whose cameras are known,
                gives 3D points exactly where the missing photos need them
  4. place      each missing photo against the 3D points. Whether a fit is real is
                decided by how unlikely it is to be luck (a-contrario), not by a fixed
                number of matches: 14 agreeing out of 30 is proof, 40 out of 4,000 isn't

Every photo placed moves the frontier on, until nothing more can be added.
"""
from __future__ import annotations

import math
import os
import threading
from .cpu_threads import WorkerPool as ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

import cv2
import numpy as np

from .rescue_parts import PooledStages
from .room import free_gb


# ─────────────────────────────────────────────── is a fit real, or luck?

def _log10_comb(n: int, k: int) -> float:
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) / math.log(10)


def log10_nfa(n: int, k: int, p: float, sample: int, models: int = 1) -> float:
    """log10 of the number of fits this good expected from pure chance (Moisan & Stival).

    n matches, k of them agree; p = chance that one random match agrees; sample = matches
    used up to make the model. Below 0 is better than luck; we ask for much less."""
    if k <= sample or n < k:
        return float("inf")
    return (math.log10(max(1, models) * max(1, n - sample)) + _log10_comb(n, k) + _log10_comb(k, sample)
            + (k - sample) * math.log10(max(p, 1e-12)))


def pose_is_real(n: int, k: int, thr_px: float, w: int, h: int, limit: float = -8.0) -> bool:
    """A camera placed on 3D points: k of n land within thr_px of where they should."""
    return k >= 10 and log10_nfa(n, k, math.pi * thr_px ** 2 / (w * h), 4, 2) < limit


def pair_is_real(n: int, k: int, thr_px: float, w: int, h: int, limit: float = -3.0) -> bool:
    """Two photos joined by epipolar geometry: k of n within thr_px of their line."""
    return k >= 12 and log10_nfa(n, k, 2 * thr_px * math.hypot(w, h) / (w * h), 7, 3) < limit


def cells(px: np.ndarray, w: int, h: int, grid: int = 12) -> int:
    """How much of the photo the points cover: cells of a grid x grid with a point in them."""
    if not len(px):
        return 0
    gx = np.clip((px[:, 0] / w * grid).astype(int), 0, grid - 1)
    gy = np.clip((px[:, 1] / h * grid).astype(int), 0, grid - 1)
    return len(np.unique(gy * grid + gx))


def strong_pair_limits(n_wide_i: int, n_wide_j: int, cover_i: int, cover_j: int) -> Tuple[int, int, int]:
    """Match, inlier and cell floors for a pair the late-placement recheck may treat as strong.

    Well-textured photos keep the old floors (300 matches, 300 inliers, 40 of 144 cells).
    Low-texture photos still grow thousands of wide-angle features, but the verified
    matches sit on the few dull patches and often cover only 22–33 cells, so a fixed
    40-cell floor skipped every neighbour pair and a misplaced camera stayed in.
    The floors follow the wide-feature count and how many cells those features occupy."""
    nwide = max(1, min(int(n_wide_i), int(n_wide_j)))
    cover = max(1, min(int(cover_i), int(cover_j)))
    need_matches = max(40, min(300, int(round(0.12 * nwide))))
    need_inliers = max(30, min(300, int(round(0.10 * nwide))))
    need_cells = 40 if cover >= 90 else max(16, int(round(0.30 * cover)))
    return need_matches, need_inliers, need_cells


def odd_camera_ids(views, tracks, gauge=(), spacing_factor: float = 3.0, obs_ratio: float = 0.4) -> List[int]:
    """Cameras that sit far from every neighbour and hold on by far fewer points.

    A photo in the wrong place can still reproject its own few points at about 1 px.
    What gives it away is the gap to the nearest camera, compared with the usual
    spacing, together with an observation count well below the rest of the set."""
    from .sfm import camera_center
    reg = [v for v in views if v.registered]
    if len(reg) < 6:
        return []
    centres = {v.id: camera_center(v) for v in reg}
    ids = [v.id for v in reg]
    nearest = {i: min(float(np.linalg.norm(centres[i] - centres[j])) for j in ids if j != i) for i in ids}
    typical = float(np.median(list(nearest.values())))
    if typical <= 1e-12:
        return []
    hold = {i: 0 for i in ids}
    for t in tracks:
        if t.xyz is None:
            continue
        for vid in t.obs:
            if vid in hold:
                hold[vid] += 1
    typical_obs = float(np.median(list(hold.values())))
    odd = []
    for i in ids:
        if i in (gauge or ()):
            continue
        far = nearest[i] > spacing_factor * typical
        few = typical_obs > 0 and hold[i] < obs_ratio * typical_obs
        if far and few:
            odd.append(i)
    return odd


def drop_odd_cameras(views, tracks, gauge=()) -> List[int]:
    """Un-place cameras that the spacing and observation check still finds out of place."""
    gone = odd_camera_ids(views, tracks, gauge=gauge)
    for uid in gone:
        views[uid].rvec = views[uid].tvec = None
        for t in tracks:
            t.obs.pop(uid, None)
    if gone:
        tracks[:] = [t for t in tracks if len(t.obs) >= 2]
    return gone


def weak_alignment_warnings(cams, views, pairs, exhaustive_limit: int = 60) -> List[str]:
    """User-facing notes when the match graph or the lens is too thin to trust a full registration."""
    notes = []
    n, verified = len(views), len(pairs)
    if n >= 8 and verified < n:
        candidates = n * (n - 1) // 2 if n <= exhaustive_limit else 0
        of = f" of {candidates}" if candidates else ""
        notes.append(f"warning: only {verified}{of} photo pairs were verified; "
                     "the alignment is weakly linked and a camera can land in the wrong place")
    for cam in cams.values():
        start = cam.f_prior or (1.2 * max(cam.width, cam.height))
        drifted = start > 0 and abs(math.log(cam.f / start)) > math.log(1.25)
        bent = abs(cam.k) + abs(cam.k2) > 0.08
        if drifted or bent:
            bits = []
            if drifted:
                bits.append(f"focal length moved from {start:.0f}px to {cam.f:.0f}px")
            if bent:
                bits.append(f"distortion k={cam.k:.3f}")
            notes.append("warning: " + " and ".join(bits)
                         + "; check that the photos share one lens and have enough overlap")
            break
    return notes


# ─────────────────────────────────────────────── the rescue stage

@dataclass
class _Wide:
    """Wide-angle features of one photo, one level per scale. Levels are matched on their own:
    on a coarse copy the fine texture (fabric, gravel, paint flake) is gone, so the landmarks
    (a seam, a panel edge, a scuff) no longer drown among thousands of look-alikes."""
    pts: np.ndarray                    # all levels, full-size pixels
    desc: np.ndarray
    colors: np.ndarray
    levels: list                       # (start, end, search index or None, pixels per level pixel)
    # descriptors are kept as bytes: a photo's features then fit in about 4 MB

    def floats(self, rows):
        return self.desc[rows].astype(np.float32) / 512.0


class Rescue(PooledStages):
    # (long side of the copy, how much surroundings each feature describes, most features, window the
    # contrast is evened over: wide enough on a small copy to keep whole seams and panels)
    LEVELS = ((800, 1.0, 8000, 15), (800, 2.0, 8000, 15), (1200, 1.0, 12000, 30))
    RATIO = 0.85
    AT_ONCE = 8            # missing photos looked at per round: the ones nearest the solved part
    KEEP = 2               # two indices are enough to match one pair; never force a larger cache
    LEAVE_GB = 4.0         # memory that is never taken for this: the rest of the line-up and the PC need it
    INDEX_GB = 0.04        # … and more when there is room (a photo's three take about 40 MB with their numbers)

    def __init__(self, sfm, cams, views, tracks, pairs, only=None):
        self.s, self.cams, self.views, self.tracks, self.pairs = sfm, cams, views, tracks, pairs
        self.only = only                                 # work on these photos only (a part of the scan)
        self.raw: Dict[Tuple[int, int], np.ndarray] = {} # (a, b) -> pixels in a and b (n, 4), not yet checked
        self.hint: Dict[Tuple[int, int], np.ndarray] = {} # which of those agree within their own pair
        self._pooled: Dict[int, int] = {}
        self._doubt: dict = {}                           # joins with a rival that does nearly as well
        self.false_poses: Dict[int, list] = {}           # positions proven wrong, not to be tried again
        self.wide: Dict[int, _Wide] = {}
        self.found: Dict[Tuple[int, int], np.ndarray] = {}   # matches per pair, remembered
        self.done: Set[Tuple[int, int]] = set()
        self.linked: Dict[int, Dict[int, int]] = {}      # photo -> {photo: verified matches}
        for g in pairs:
            self._link(g.i, g.j, len(g.matches))
        self.of: Dict[Tuple[int, int], object] = {}      # (photo, feature) -> its track
        for t in tracks:
            for o in t.obs.items():
                self.of[o] = t
        self._locks: Dict[Tuple[int, int], threading.Lock] = {}   # one search index is built once, by one worker
        self.first: Dict[Tuple[int, int], np.ndarray] = {}       # a first look's matches (coarse level only)
        self.looked: Dict[int, int] = {}                 # rounds spent on each missing photo
        self.near = self._look_alikes()

    def _link(self, i, j, n):
        self.linked.setdefault(i, {})[j] = n
        self.linked.setdefault(j, {})[i] = n

    def _look_alikes(self) -> Dict[int, List[int]]:
        near: Dict[int, List[int]] = {}
        for i, j in self.s.retrieval_pairs(self.views, k=min(16, len(self.views) - 1)):
            near.setdefault(i, []).append(j)
        return near

    def missing(self):
        return [v.id for v in self.views if not v.registered and (self.only is None or v.id in self.only)]

    # -- which pairs are worth the slow matching
    def frontier(self, reach: int, per_photo: int) -> List[Tuple[int, int]]:
        placed = {v.id for v in self.views if v.registered}
        missing = self.missing()
        # nearest the solved part first; those further out get easier once these are in
        def hold(u):
            near = sum(1.0 / d for d in range(1, reach + 1) for p in (u - d, u + d) if p in placed)
            return near + sum(min(1.5, n / 60) for p, n in self.linked.get(u, {}).items() if p in placed)
        missing = sorted(missing, key=lambda u: (self.looked.get(u, 0), -hold(u)))[:self.AT_ONCE]
        for u in missing:
            self.looked[u] = self.looked.get(u, 0) + 1
        out: List[Tuple[int, int]] = []
        touched: Set[int] = set()

        def add(a, b):
            k = (min(a, b), max(a, b))
            if a != b and k not in self.done:
                self.done.add(k)
                out.append(k)
        for u in missing:
            score: Dict[int, float] = {}
            for d in range(1, reach + 1):
                for p in (u - d, u + d):
                    if 0 <= p < len(self.views):
                        score[p] = score.get(p, 0) + 1.0 / d
            for r, p in enumerate(self.near.get(u, [])):
                score[p] = score.get(p, 0) + 0.8 / (1 + 0.3 * r)
            for p, n in self.linked.get(u, {}).items():
                score[p] = score.get(p, 0) + min(1.5, n / 60)
            best = [p for p in sorted(score, key=lambda k: -score[k]) if self.only is None or p in self.only]
            anchors = [p for p in best if p in placed][:per_photo]
            if not anchors:
                continue
            for p in anchors:
                add(u, p)
            touched.update(anchors)
            # the missing photos next to it: they carry the thread on once it is placed
            for p in [p for p in best if p not in placed][:max(2, per_photo // 3)]:
                add(u, p)
        # placed photos near the gap, with each other: their cameras are known, so these
        # matches turn straight into the 3D points the missing photos can hold on to
        for p in touched:
            mates = [q for q in sorted(self.linked.get(p, {}), key=lambda q: -self.linked[p][q]) if q in placed]
            close = [q for q in (p - 1, p + 1, p - 2, p + 2) if q in placed]
            for q in dict.fromkeys(close + mates[:3]):
                add(p, q)
        return out

    def _room(self, held: int = 0) -> int:
        """How many resident indices can remain without breaching the free-RAM reserve.

        free_gb() already reflects memory occupied by cached indices. Adjust the
        current count by the amount of memory above/below the reserve; do not treat
        free memory as a total-cache size. A small minimum keeps a pair match possible.
        """
        delta = int((free_gb() - self.LEAVE_GB) / self.INDEX_GB)
        return max(self.KEEP, held + delta)

    @staticmethod
    def _feature_workers(available_gb: float, cpu_count: int | None = None) -> int:
        """Bound simultaneous wide-feature extraction by spare RAM and logical CPUs."""
        cpus = max(1, int(cpu_count or os.cpu_count() or 1))
        # Each worker creates sizeable temporary image/descriptor arrays. On a 16 GB
        # machine with ~4.7 GB free, run one worker; add workers only with real headroom.
        memory_workers = 1 if available_gb < 8.0 else 2 if available_gb < 10.0 else 3
        return max(1, min(memory_workers, cpus, 3))

    def _wide_features(self, ids):
        s = self.s
        # features stay; the bulky search indices go when their photo isn't in use, and are rebuilt
        ready = [i for i, w in self.wide.items() if w is not None and i not in ids and any(l and l[2] for l in w.levels)]
        for i in ready[:max(0, len(ready) + len(ids) - self._room(len(ready)))]:
            self.wide[i].levels = [l and (l[0], l[1], None, l[3]) for l in self.wide[i].levels]
        todo = [i for i in ids if i not in self.wide]

        def one(i):
            cv2.setRNGSeed(1 + i)
            P, D, C, levels, at, shared = [], [], [], [], 0, {}
            for n, (side, scope, budget, window) in enumerate(self.LEVELS):
                if n and (side, budget, window) != (self.LEVELS[n - 1][0],) + self.LEVELS[n - 1][2:]:
                    shared = {}                          # another copy of the photo: find its features afresh
                r = s._features_one(self.views[i].path, affine=True, max_side=side, budget=budget, scope=scope,
                                    window=window, faint=0.02, shared=shared)
                if isinstance(r, str):
                    levels.append(None)
                    continue
                d = np.clip(np.round(r["desc"] * 512.0), 0, 255).astype(np.uint8)
                levels.append((at, at + len(d), None, max(1.0, max(r["w"], r["h"]) / side)))
                at += len(d)
                P.append(r["pts"]); D.append(d); C.append(r["colors"])
            if not P:
                return i, None
            points = np.vstack(P).astype(np.float32, copy=False)
            descriptors = np.vstack(D)
            # The wide rescue descriptors are the largest retained per-photo arrays.
            # On scalable runs, put them in the same disk-backed store as the first-pass
            # features so the OS can page them in only while matching a pair.
            store = getattr(s, "_store", None)
            if store is not None:
                descriptors = store.put(descriptors)
            return i, _Wide(points, descriptors, np.vstack(C), levels)
        workers = self._feature_workers(free_gb(), os.cpu_count())
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for i, w in ex.map(one, todo):
                self.wide[i] = w

    def _index(self, i: int, n: int):
        """(descriptors, search index) of one level of a photo, built when first needed."""
        w = self.wide[i]
        l = w.levels[n]
        if l[2] is None:
            with self._locks.setdefault((i, n), threading.Lock()):
                l = w.levels[n]                          # another worker may just have built it
                if l[2] is None:
                    d = w.floats(slice(l[0], l[1]))
                    cv2.setRNGSeed(1 + i)
                    l = (l[0], l[1], (cv2.flann_Index(d, dict(algorithm=1, trees=4)), d), l[3])
                    w.levels[n] = l
        return l[2][1], l[2][0]

    def tidy_indices(self) -> None:
        """Let go of the search indices only if memory is getting short."""
        held = sum(w is not None and any(l and l[2] for l in w.levels) for w in self.wide.values())
        if held > self._room(held):
            self.drop_indices()

    def level_matches(self, i: int, j: int, n: int) -> np.ndarray:
        """Matches of two photos at one scale, counted from the start of that scale's features."""
        if n == 0 and (i, j) in self.first:
            return self.first[(i, j)].astype(np.int64)
        a, b = self.wide[i], self.wide[j]
        la, lb = a.levels[n], b.levels[n]
        (da, ia), (db, ib) = self._index(i, n), self._index(j, n)
        return self.s._flann_matches_spatial(ib, da, ia, db, a.pts[la[0]:la[1]], b.pts[lb[0]:lb[1]],
                                             near=2.5 * max(la[3], lb[3]), ratio=self.RATIO)

    def drop_indices(self) -> None:
        """Let go of the search indices; they are rebuilt if a photo is matched again."""
        for w in self.wide.values():
            if w is not None:
                w.levels = [l and (l[0], l[1], None, l[3]) for l in w.levels]

    def wide_matches(self, i: int, j: int) -> np.ndarray:
        """Matches of two photos over all scales (indices into their wide features). Found once,
        then remembered: they are needed for placing, for tying in and for joining parts."""
        if (i, j) in self.found:
            return self.found[(i, j)].astype(np.int64)
        a, b, out = self.wide.get(i), self.wide.get(j), []
        if a is None or b is None:
            return np.zeros((0, 2), np.int64)
        for n, (la, lb) in enumerate(zip(a.levels, b.levels)):
            if la is None or lb is None:
                continue
            m = self.level_matches(i, j, n)
            if len(m):
                out.append(m + [[la[0], lb[0]]])
        m = np.vstack(out) if out else np.zeros((0, 2), np.int64)
        self.found[(i, j)] = m.astype(np.int32)
        self.first.pop((i, j), None)
        return m

    def _match(self, pair):
        i, j = pair
        a, b = self.wide.get(i), self.wide.get(j)
        if a is None or b is None:
            return None
        cv2.setRNGSeed(1 + i * 100003 + j)
        s, vi, vj = self.s, self.views[i], self.views[j]
        ci, cj = self.cams[vi.camera_id], self.cams[vj.camera_id]
        try:
            m = self.wide_matches(i, j)
            if len(m) < 12:
                return None
            p1, p2 = a.pts[m[:, 0]], b.pts[m[:, 1]]
            if not (vi.registered and vj.registered):
                self.raw[pair] = np.c_[p1, p2].astype(np.float32)    # for the pooled placement
                self.hint[pair] = np.zeros(len(m), bool)
            if vi.registered and vj.registered:
                keep = self._on_known_lines(vi, vj, p1, p2)      # the cameras are known: use them
            else:
                row = np.arange(len(m))
                moved = np.linalg.norm(p1 - p2, axis=1)
                if np.median(moved) > 0.1 * ci.width:            # stamps and logos stay put
                    ok = moved >= 0.012 * ci.width
                    m, p1, p2, row = m[ok], p1[ok], p2[ok], row[ok]
                if len(m) < 12:
                    return None
                thr = 1.5 + max(ci.width, ci.height) / 1000
                F, mask = cv2.findFundamentalMat(p1, p2, cv2.USAC_MAGSAC, thr, 0.9999, 20000)
                if F is None or mask is None or F.shape != (3, 3):
                    return None
                keep = mask.ravel().astype(bool)
                self.hint[pair][row[keep]] = True
                if not pair_is_real(len(m), int(keep.sum()), thr, ci.width, ci.height):
                    # not proof on its own. The pose test against 3D points decides, so hand the
                    # best agreeing matches on only if there's at least a hint of a fit
                    if keep.sum() < 10 or len(m) > 40 * keep.sum():
                        return None
            m = m[keep]
        except cv2.error:
            return None
        return (i, j, m) if len(m) >= 8 else None

    def _on_known_lines(self, vi, vj, p1, p2, px: float = 4.0):
        from .sfm import undistort_points
        ci, cj = self.cams[vi.camera_id], self.cams[vj.camera_id]
        Ri, Rj = cv2.Rodrigues(vi.rvec)[0], cv2.Rodrigues(vj.rvec)[0]
        R = Rj @ Ri.T
        t = vj.tvec.reshape(3) - R @ vi.tvec.reshape(3)
        E = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ R
        a = np.c_[undistort_points(ci, p1), np.ones(len(p1))]
        b = np.c_[undistort_points(cj, p2), np.ones(len(p2))]
        la, lb = a @ E.T, b @ E
        num = np.abs(np.einsum("ij,ij->i", b, la))
        den = np.sqrt(la[:, 0] ** 2 + la[:, 1] ** 2 + lb[:, 0] ** 2 + lb[:, 1] ** 2) + 1e-15
        return num / den * (ci.f + cj.f) / 2 < px

    # -- new matches into the tracks
    def _adopt(self, results):
        """Features that take part in a match join their photo's feature list (or are the same
        as one already there), and the matches extend, join or start tracks."""
        from scipy.spatial import cKDTree
        from .sfm import Track
        need: Dict[int, Set[int]] = {}
        for i, j, m in results:
            need.setdefault(i, set()).update(m[:, 0].tolist())
            need.setdefault(j, set()).update(m[:, 1].tolist())
        idx: Dict[int, Dict[int, int]] = {}
        for vid, ks in need.items():
            v, w = self.views[vid], self.wide[vid]
            ks = np.array(sorted(ks), np.int64)
            snap = max(1.0, max(self.cams[v.camera_id].width, self.cams[v.camera_id].height) / 4000)
            d, nn = cKDTree(v.keypoints).query(w.pts[ks])
            # wide-angle copies of one spot become one feature too
            out, newp, newk = {}, [], []
            grid: Dict[Tuple[int, int], int] = {}
            base = len(v.keypoints)
            if v.base is None:
                v.base = base                        # features after this one came from the rescue
            for k, dd, n in zip(ks.tolist(), d, nn):
                if dd <= snap:
                    out[k] = int(n)
                    continue
                p = w.pts[k]
                g = (int(p[0] // (2 * snap)), int(p[1] // (2 * snap)))
                if g not in grid:
                    grid[g] = base + len(newp)
                    newp.append(p); newk.append(k)
                out[k] = grid[g]
            if newp:
                v.keypoints = np.vstack([v.keypoints, np.array(newp)])
                more = w.floats(newk)
                if v.descriptors.dtype == np.uint8:          # big set: kept as bytes, 0..1 in steps of 1/255
                    more = np.clip(np.rint(more * 255.0), 0, 255).astype(np.uint8)
                v.descriptors = np.vstack([v.descriptors, more])
                v.colors = np.vstack([v.colors, w.colors[newk]])
            idx[vid] = out
        fresh = 0
        for i, j, m in sorted(results, key=lambda r: -len(r[2])):
            for a, b in m.tolist():
                ka, kb = (i, idx[i][a]), (j, idx[j][b])
                ta, tb = self.of.get(ka), self.of.get(kb)
                if ta is None and tb is None:
                    t = Track(obs={ka[0]: ka[1], kb[0]: kb[1]})
                    self.tracks.append(t)
                    self.of[ka] = self.of[kb] = t
                    fresh += 1
                elif ta is None or tb is None:
                    t, k = (tb, ka) if ta is None else (ta, kb)
                    if k[0] not in t.obs:
                        t.obs[k[0]] = k[1]
                        self.of[k] = t
                        fresh += 1
                elif ta is not tb:
                    if any(v in tb.obs for v in ta.obs):
                        continue
                    if len(ta.obs) < len(tb.obs):
                        ta, tb = tb, ta
                    if ta.xyz is not None and tb.xyz is not None:
                        continue                     # two solved points: leave the final completion to it
                    ta.xyz = ta.xyz if ta.xyz is not None else tb.xyz
                    for o in tb.obs.items():
                        ta.obs[o[0]] = o[1]
                        self.of[o] = ta
                    tb.obs = {}
                    tb.xyz = None
                    fresh += 1
        self.tracks[:] = [t for t in self.tracks if t.obs]
        return fresh

    def _audit(self) -> int:
        poses = {v.id: v.rvec for v in self.views if v.registered}
        cut = self.s.split_false_joins(self.cams, self.views, self.tracks)
        gone = [u for u in poses if not self.views[u].registered]
        for u in gone:
            self.remember_false(u, poses[u])
            self._pooled.pop(u, None)
        if gone:
            self.s.log_debug(f"cross-check took out {gone}")
        return cut

    def run(self, grow, rounds: int = 200, parts: bool = True) -> int:
        s, n = self.s, len(self.views)
        start = sum(v.registered for v in self.views)
        reach, per = 3, 5
        idle = 0
        for r in range(rounds):
            have = sum(v.registered for v in self.views)
            if not self.missing():
                break
            # tracks lose observations to the outlier filter: index them afresh
            self.of = {o: t for t in self.tracks for o in t.obs.items()}
            todo = self.frontier(reach, per)
            if todo:
                s._p(0.8 + 0.12 * have / n, f"Rescue {r + 1}: {len(self.missing())} photos left, "
                                            f"looking closer at {len(todo)} pairs")
                self._wide_features(sorted({k for p in todo if p not in self.found for k in p}))
                res = [x for _, x in self._check_all(todo) if x is not None]
                for i, j, m in res:
                    self._link(i, j, len(m))
                self._adopt(res)
                s.triangulate(self.cams, self.views, self.tracks)
                grow()
                while self.place_by_surface():
                    grow()
                self._audit()
            now = sum(v.registered for v in self.views)
            if now > have:
                idle = 0
                self.looked.clear()                      # the solved part grew: the front has moved
            else:
                idle += self.AT_ONCE
                if idle >= len(self.missing()):                      # every missing photo had its turn
                    if parts or per >= 10:               # on to whole parts: they reach further
                        break
                    idle = 0
                    reach, per = reach * 2, per * 2      # look further afield
        if parts and self.join_leftovers(grow):
            s.split_false_joins(self.cams, self.views, self.tracks)
            self.looked.clear(); self.done.clear(); self._pooled.clear()
            if self.missing():                           # the join may open the way to the rest
                self.run(grow, rounds, parts=False)
        return sum(v.registered for v in self.views) - start
