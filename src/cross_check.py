"""
Do the cameras agree on what they can see? (CPU only, no AI)

Look-alike parts (a car's left and right side, four matching wheels, rows of bricks, a
striped sole) can put a photo in the wrong place with hundreds of matches and a tiny
pixel error: the error only measures the matches that fit, never the ones that should
be there and aren't.

So this asks the opposite question. If photo B really was taken from where the model says,
then everything a nearby photo A sees from almost the same direction must be in B as well,
at the spot where it lands. Count how often it is:

    cameras that truly stand close together   about 10-95 % is found
    a camera put on the wrong side            about 0-5 %

`share_seen` tests one camera before it is accepted. `false_joins` tests the whole model and
finds groups of photos that were folded on top of each other, which no single-photo test sees.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np
from scipy.spatial import cKDTree

NEAR_DEG = 20.0          # "almost the same direction" at the point
SCALE = 1.6              # and from a similar distance
ENOUGH = 80              # points that should be seen before a verdict is given
REAL = 0.07              # the least two cameras have to agree (chance already taken off); a clear scan asks more
HELD = 15                # common points two groups of photos need to count as one
ALIKE = 0.55             # RootSIFT distance that still counts as the same detail


def _f32(d: np.ndarray) -> np.ndarray:
    """Descriptors as floats: big sets keep them as bytes (see IncrementalSfM._compact)."""
    return d.astype(np.float32) / 255.0 if d.dtype == np.uint8 else d


class CrossCheck:
    def __init__(self, cams, views, tracks, real: float = REAL):
        self.cams, self.views, self.real = cams, views, real
        pts = [t for t in tracks if t.xyz is not None]
        # only first-pass features: every photo has those, the rescue adds its own just here and there
        self.base = {v.id: v.base or len(v.keypoints) for v in views}
        self.X = np.array([t.xyz for t in pts]) if pts else np.zeros((0, 3))
        self.see: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        raw: Dict[int, Tuple[list, list]] = {}
        self.points: Dict[int, set] = {}                # photo -> every solved point it sees
        for n, t in enumerate(pts):
            for vid, k in t.obs.items():
                if views[vid].registered:
                    self.points.setdefault(vid, set()).add(n)
                if views[vid].registered and k < self.base[vid]:
                    a = raw.setdefault(vid, ([], []))
                    a[0].append(n); a[1].append(k)
        for vid, (n, k) in raw.items():
            self.see[vid] = (np.array(n, np.int64), np.array(k, np.int64))
        self.centre = {vid: self._centre(views[vid].rvec, views[vid].tvec) for vid in self.see}
        self._tree: Dict[int, cKDTree] = {}

    @staticmethod
    def _centre(rvec, tvec):
        return -cv2.Rodrigues(np.asarray(rvec, np.float64))[0].T @ np.asarray(tvec, np.float64).reshape(3)

    def _expected(self, a: int, b: int, rvec, tvec, C):
        """Points photo a sees that photo b, at this pose, must see too: their features in a,
        and where each should land in b."""
        from .sfm import project
        n, k = self.see[a]
        if len(n) > 1500:                                   # plenty for a verdict
            pick = np.linspace(0, len(n) - 1, 1500).astype(int)
            n, k = n[pick], k[pick]
        X = self.X[n]
        va, vb = self.centre[a] - X, C - X
        da, db = np.linalg.norm(va, axis=1) + 1e-12, np.linalg.norm(vb, axis=1) + 1e-12
        ok = (np.einsum("ij,ij->i", va, vb) > np.cos(np.radians(NEAR_DEG)) * da * db) \
            & (db < SCALE * da) & (da < SCALE * db)
        if ok.sum() < 10:
            return k[:0], np.zeros((0, 2))
        cam = self.cams[self.views[b].camera_id]
        px, z = project(cam, rvec, tvec, X)
        m = 0.01 * max(cam.width, cam.height)
        ok &= (z > 0) & (px[:, 0] > m) & (px[:, 1] > m) & (px[:, 0] < cam.width - m) & (px[:, 1] < cam.height - m)
        return k[ok], px[ok]

    def _found(self, a: int, b: int, k, px, slack: float = 1.0) -> Tuple[int, float]:
        """(points with any feature of b where they land, those that look the same there).

        Spots where b has no feature at all say nothing: the photo may be blurred or dark there.
        On repeating texture (ribs, weave, bricks) some details look the same wherever you land,
        so the count is repeated a little to each side of the right spots, and what turns up
        there by chance is taken off."""
        v = self.views[b]
        cam = self.cams[v.camera_id]
        if b not in self._tree:
            self._tree[b] = cKDTree(v.keypoints[:self.base[b]])
        r = (1.0 + 0.004 * max(cam.width, cam.height)) * slack
        want = _f32(self.views[a].descriptors[k])

        def count(at):
            d, nn = self._tree[b].query(at, k=min(6, self.base[b]), distance_upper_bound=r)
            d, nn = d.reshape(len(at), -1), nn.reshape(len(at), -1)
            hit = np.zeros(len(at), bool)
            for c in range(d.shape[1]):
                g = np.flatnonzero(np.isfinite(d[:, c]) & ~hit)
                if len(g):
                    hit[g] = np.linalg.norm(_f32(v.descriptors[nn[g, c]]) - want[g], axis=1) < ALIKE
            return int(np.isfinite(d[:, 0]).sum()), int(hit.sum())
        n, h = count(px)
        if not h:
            return n, 0.0
        off = [count(px + np.array(s_) * 3.0 * r) for s_ in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        luck = max((b_ / a_ for a_, b_ in off if a_ >= 20), default=0.0)
        return n, max(0.0, (h - luck * n) / (1.0 - min(luck, 0.9)))

    def share_seen(self, b: int, rvec, tvec, slack: float = 1.0) -> Tuple[int, float]:
        """(points photo b should see if it stood here, how many of them it does).
        slack: how many times further off a point may land (a rough position, not refined yet)."""
        C = self._centre(rvec, tvec)
        n = hit = 0
        for a in self.see:
            if a == b:
                continue
            k, px = self._expected(a, b, rvec, tvec, C)
            if len(k) >= 10:
                c, h = self._found(a, b, k, px, slack)
                n += c; hit += h
        return n, hit

    def contradicts(self, b: int, rvec, tvec) -> bool:
        n, hit = self.share_seen(b, rvec, tvec)
        return n >= ENOUGH and hit < self.real * n

    def set_bar(self, table) -> float:
        """How much must two cameras agree in this scan? Measured from the scan itself: for every photo
        the neighbour it agrees with best, and the middle one of those. Sharp daylight photos of a car
        agree on 85 % of the points, so 18 % there is a look-alike. A plain, flash-lit shoe in a
        dark room agrees on half of that at best, and 18 % can be genuine."""
        best: Dict[int, float] = {}
        for pair, (n, h) in table.items():
            if n >= ENOUGH:
                for v in pair:
                    best[v] = max(best.get(v, 0.0), h / n)
        if len(best) >= 6:
            self.real = float(np.clip(0.27 * np.median(list(best.values())), REAL, 0.3))
        return self.real

    def table(self) -> Dict[Tuple[int, int], Tuple[int, int]]:
        """(should see, does see) for every two placed photos close enough to compare."""
        out: Dict[Tuple[int, int], List[int]] = {}
        for a in self.see:
            for b in self.see:
                if a == b:
                    continue
                v = self.views[b]
                k, px = self._expected(a, b, v.rvec, v.tvec, self.centre[b])
                if len(k) >= 10:
                    e = out.setdefault((min(a, b), max(a, b)), [0, 0])
                    c, h = self._found(a, b, k, px)
                    e[0] += c; e[1] += h
        return {k: (n, h) for k, (n, h) in out.items()}

    def _compare(self, a: int, b: int, slack: float) -> Tuple[int, float]:
        n = h = 0
        for p, q in ((a, b), (b, a)):
            v = self.views[q]
            k, px = self._expected(p, q, v.rvec, v.tvec, self.centre[q])
            if len(k) >= 10:
                c, g = self._found(p, q, k, px, slack)
                n += c; h += g
        return n, h

    def false_joins(self, strict: bool = False) -> List[List[int]]:
        """Photos in groups that don't contradict each other, biggest first. One group means
        the model holds together; more mean parts of it were folded onto each other.
        strict: for a part built in one go; parts joined together get some room where they meet."""
        table = self.table()
        real = self.set_bar(table)
        shared: Dict[Tuple[int, int], int] = {}
        for a in self.see:
            for b in self.see:
                if a < b:
                    c = len(self.points[a] & self.points[b])
                    if c:
                        shared[(a, b)] = c
        size = {v: max(1, len(self.points[v])) for v in self.see}

        def trust(k):                        # joined first: many common points, and seen by both
            n, h = table.get(k, (0, 0))
            return shared[k] / min(size[k[0]], size[k[1]]) * (h / n if n >= 30 else 0.3)
        group = {v: v for v in self.see}
        members = {v: [v] for v in self.see}

        def clash(A, B):
            n = h = 0
            for a in A:
                for b in B:
                    e = table.get((min(a, b), max(a, b)))
                    if e:
                        n += e[0]; h += e[1]
            if n < (ENOUGH // 2 if strict else ENOUGH) or h >= real * n:
                return False
            if strict:
                return True
            # parts joined a moment ago can still be some pixels apart where they meet. Look again with
            # more room (chance hits are taken off either way) before calling it a contradiction
            n = h = 0
            for a in A:
                for b in B:
                    if (min(a, b), max(a, b)) in table:
                        e, g = self._compare(a, b, slack=3.0)
                        n += e; h += g
            if h >= max(0.12, real) * n:
                return False
            # what speaks against (points that should be there and aren't) has to outweigh what speaks
            # for it (solved points both groups see): a solid join isn't undone by a few odd spots
            common = len(set().union(*(self.points[a] for a in A)) & set().union(*(self.points[b] for b in B)))
            return n - h > 2 * common

        def held(A, B):                      # enough points in common to hold the two together at all
            n = 0
            for a in A:
                for b in B:
                    n += shared.get((min(a, b), max(a, b)), 0)
                    if n >= HELD:
                        return True
            return False
        order = sorted(shared, key=trust, reverse=True)
        changed = True
        while changed:                       # groups held by too little at first may be held well once grown
            changed = False
            for k in order:
                ga, gb = group[k[0]], group[k[1]]
                if ga == gb or not held(members[ga], members[gb]) or clash(members[ga], members[gb]):
                    continue
                for v in members[gb]:
                    group[v] = ga
                members[ga] += members.pop(gb)
                changed = True
        return sorted(members.values(), key=lambda m: (-len(m), -sum(size[v] for v in m)))
