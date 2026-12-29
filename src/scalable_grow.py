"""
Growing a big model in batches.

The classic loop places one photo, then walks or refines a good part of the model. Here
several well-supported photos on the frontier are placed together (PnP side by side),
only the tracks they touch are triangulated, and one local refinement covers the batch.
The whole model is refined each time it has grown by a fixed factor.
Acceptance tests are those of IncrementalSfM.register_next.
"""
from __future__ import annotations

from typing import Dict, List

import cv2
import numpy as np

from .cpu_threads import WorkerPool
from .cross_check import ENOUGH, REAL, CrossCheck
from .join_parts import pose_from_points
from .track_index import TrackIndex


class NearCheck(CrossCheck):
    """CrossCheck that compares each camera with its nearest few cameras only."""
    limit = 8

    def _nearest(self, C, rows):
        if len(rows) <= self.limit:
            return rows
        mids = self._mid[rows]
        return rows[np.argsort(np.linalg.norm(mids - C, axis=1), kind="stable")[:self.limit]]

    def share_seen(self, b, rvec, tvec, slack=1.0):
        C = self._centre(rvec, tvec)
        n = hit = 0
        for r in self._nearest(C, np.flatnonzero(self._maybe(C))).tolist():
            a = self._ids[r]
            if a == b:
                continue
            k, px = self._expected(a, b, rvec, tvec, C)
            if len(k) >= 10:
                c, h = self._found(a, b, k, px, slack)
                n += c; hit += h
        return n, hit

    def table(self):
        out: Dict = {}
        for r, a in enumerate(self._ids):
            rows = np.flatnonzero(self._maybe(self.centre[a]))
            rows = self._nearest(self._mid[r], rows[rows != r])
            for q in rows.tolist():
                b = self._ids[q]
                v = self.views[b]
                k, px = self._expected(a, b, v.rvec, v.tvec, self.centre[b])
                if len(k) >= 10:
                    e = out.setdefault((min(a, b), max(a, b)), [0, 0])
                    c, h = self._found(a, b, k, px)
                    e[0] += c; e[1] += h
        return {k: (n, h) for k, (n, h) in out.items()}

    def false_joins(self, strict=False):
        """Same verdict as CrossCheck.false_joins, with the bookkeeping kept per group so
        it doesn't grow with the square of the number of photos."""
        from .cross_check import HELD
        table = self.table()
        real = self.set_bar(table)
        owner: Dict[int, list] = {}
        for a in self.see:
            for p in self.points[a]:
                owner.setdefault(p, []).append(a)
        shared: Dict = {}
        for vs in owner.values():
            if len(vs) > 24:
                vs = vs[::len(vs) // 24 + 1]
            vs = sorted(vs)
            for x in range(len(vs)):
                for y in range(x + 1, len(vs)):
                    k = (vs[x], vs[y])
                    shared[k] = shared.get(k, 0) + 1
        size = {v: max(1, len(self.points[v])) for v in self.see}
        near: Dict[int, list] = {v: [] for v in self.see}
        for (a, b), e in table.items():
            near[a].append((b, (a, b), e)); near[b].append((a, (a, b), e))
        link: Dict[int, list] = {v: [] for v in self.see}
        for (a, b), c in shared.items():
            link[a].append((b, c)); link[b].append((a, c))

        def trust(k):
            n, h = table.get(k, (0, 0))
            return shared[k] / min(size[k[0]], size[k[1]]) * (h / n if n >= 30 else 0.3)
        group = {v: v for v in self.see}
        members = {v: [v] for v in self.see}

        def between(small, other):
            return [(k, e) for a in members[small] for b, k, e in near[a] if group[b] == other]

        def held(small, other):
            n = 0
            for a in members[small]:
                for b, c in link[a]:
                    if group[b] == other:
                        n += c
                        if n >= HELD:
                            return True
            return False

        def clash(small, other):
            es = between(small, other)
            n = sum(e[0] for _, e in es); h = sum(e[1] for _, e in es)
            if n < (ENOUGH // 2 if strict else ENOUGH) or h >= real * n:
                return False
            if strict:
                return True
            n = h = 0
            for (a, b), _ in es:
                e, g = self._compare(a, b, slack=3.0)
                n += e; h += g
            if h >= max(0.12, real) * n:
                return False
            mine = set().union(*(self.points[a] for a in members[small]))
            common = sum(1 for p in mine if any(group[v] == other for v in owner[p]))
            return n - h > 2 * common

        changed = True
        order = sorted(shared, key=trust, reverse=True)
        while changed:
            changed = False
            for k in order:
                ga, gb = group[k[0]], group[k[1]]
                if ga == gb:
                    continue
                if len(members[ga]) < len(members[gb]):
                    ga, gb = gb, ga
                if not held(gb, ga) or clash(gb, ga):
                    continue
                for v in members[gb]:
                    group[v] = ga
                members[ga] += members.pop(gb)
                changed = True
        return sorted(members.values(), key=lambda m: (-len(m), -sum(size[v] for v in m)))


def solve_pose(s, cam, v, obj, kps):
    """(rvec, tvec) when the photo sits convincingly on these points, else None."""
    from .rescue import cells, pose_is_real
    from .sfm import project, undistort_points
    img = undistort_points(cam, kps)
    if not s.rescue:                         # the quick way of _register_plain
        need = max(12, s.min_inliers // 2)
        if len(obj) < need:
            return None
        try:
            cv2.setRNGSeed(1 + v.id)
            ok, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, np.eye(3), None, iterationsCount=2000,
                                                     reprojectionError=s.max_reproj_px / cam.f,
                                                     confidence=0.9999, flags=cv2.SOLVEPNP_SQPNP)
            if not ok or inl is None or len(inl) < need:
                return None
            inl = inl.ravel()
            rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img[inl], np.eye(3), None, rvec, tvec)
        except cv2.error:
            return None
        return rvec.reshape(3), tvec.reshape(3)
    try:
        cv2.setRNGSeed(1 + v.id)
        got = pose_from_points(obj, img, s.max_reproj_px / cam.f)
    except cv2.error:
        return None
    if got is None or len(got[2]) < 10:
        return None
    rvec, tvec, _, own = got

    def fits(r, t):
        if not (np.all(np.isfinite(r)) and np.all(np.isfinite(t))):
            return None
        px, z = project(cam, r, t, obj)
        return (z > 0) & (np.linalg.norm(px - kps, axis=1) <= s.max_reproj_px)
    fit = fits(rvec, tvec)
    if fit is None:
        return None
    if fit.mean() < 0.5:
        rvec, tvec = own
        fit = fits(rvec, tvec)
        if fit is None:
            return None
    if not pose_is_real(len(obj), int(fit.sum()), s.max_reproj_px, cam.width, cam.height) \
            or cells(kps[fit], cam.width, cam.height) < 5:
        return None
    return np.asarray(rvec).reshape(3), np.asarray(tvec).reshape(3)


def grow(s, cams, views, tracks, plan, workers: int = 1) -> int:
    from .rescue import cells
    n = len(views)
    tried = s.__dict__.setdefault("_pnp_tried", {})
    trees: dict = {}
    st = {}

    def rebuild():
        ix = TrackIndex(tracks, n)
        st["ix"] = ix
        if not ix.usable:
            return False
        st["solved"] = ix.solved()
        live = st["solved"][ix.ti]
        st["count"] = np.bincount(ix.vid[live], minlength=n).astype(np.int64)
        st["score"] = {}
        ix.trees = trees
        return True

    def mark(tids):
        ix = st["ix"]
        new = np.array([t for t in tids if not st["solved"][t] and tracks[t].xyz is not None], np.int64)
        if len(new):
            st["solved"][new] = True
            touched = ix.vid[ix._spans(new)]
            np.add.at(st["count"], touched, 1)
            for u in np.unique(touched).tolist():
                st["score"].pop(u, None)

    def corr(u):
        ix = st["ix"]
        o = ix.of(u)
        o = o[st["solved"][ix.ti[o]]]
        return ix.kp[o], ix.ti[o]

    if not rebuild():
        return 0
    nreg = sum(v.registered for v in views)
    last, placed, idle = nreg, 0, False
    pool = WorkerPool(max_workers=workers) if workers > 1 else None
    if pool:
        pool.__enter__()
    try:
        while True:
            ix = st["ix"]
            cand = [u for u in np.flatnonzero(st["count"] >= 10).tolist()
                    if views[u].rvec is None and st["count"][u] >= 1.1 * tried.get(u, 0)]
            for u in cand:
                if u not in st["score"]:
                    kp, _ = corr(u)
                    cam = cams[views[u].camera_id]
                    st["score"][u] = cells(views[u].keypoints[kp], cam.width, cam.height) * min(len(kp), 200)
            cand.sort(key=lambda u: (-st["score"][u], u))
            size = 1 if nreg < 8 else int(max(2, min(plan.batch, nreg // 6)))
            new: List[int] = []
            check = None
            at = 0
            while cand[at:] and len(new) < size:
                top = st["score"][cand[0]]
                batch = []
                while at < len(cand) and len(batch) < size - len(new):
                    u = cand[at]
                    if new and st["score"][u] < 0.5 * top:
                        break                    # weaker photos wait until these have added points
                    batch.append(u); at += 1
                if not batch:
                    break
                jobs = []
                for u in batch:
                    s._borrow_lens(cams, views, u)
                    kp, ti = corr(u)
                    tried[u] = len(kp)
                    obj = np.array([tracks[t].xyz for t in ti.tolist()])
                    jobs.append((u, obj, views[u].keypoints[kp]))
                f = lambda j: solve_pose(s, cams[views[j[0]].camera_id], views[j[0]], j[1], j[2])
                sols = list(pool.map(f, jobs)) if pool and len(jobs) > 1 else [f(j) for j in jobs]
                for (u, _, _), sol in zip(jobs, sols):
                    if sol is None:
                        continue
                    if s.rescue:
                        if check is None:
                            check = _local_check(s, cams, views, tracks, st, [j[0] for j in jobs])
                        if check is not None and check.contradicts(u, *sol):
                            continue
                    views[u].rvec, views[u].tvec = sol
                    tried.pop(u, None)
                    new.append(u)
                if new and len(batch) and at < len(cand) and st["score"][cand[at]] < 0.5 * top:
                    break
            if not new:
                if nreg == last or idle:
                    break
                s._refine_all(cams, views, tracks)
                last, idle = nreg, True
                tried.clear()
                if not rebuild():
                    break
                continue
            idle = False
            placed += len(new); nreg += len(new)
            tids = np.unique(np.concatenate([ix.ti[ix.of(u)] for u in new]))
            todo = [t for t in tids.tolist() if not st["solved"][t]]
            s.triangulate(cams, views, [tracks[t] for t in todo])
            mark(todo)
            window = list(new)
            for u in new:
                for w in ix.neighbours(views, u, 6 if len(new) == 1 else 3):
                    if w not in window:
                        window.append(w)
            window = window[:max(len(new), 24)]
            local = ix.seen_by(window)
            s.bundle_adjust(cams, views, local, view_ids=window, refine_intrinsics=False,
                            max_nfev=20, max_points=min(12000, 3000 + 800 * len(new)))
            if nreg >= max(last + 5, last * (1.3 if nreg < 40 else plan.grow_ratio)):
                s._refine_all(cams, views, tracks)
                last = nreg
                if not rebuild():
                    break
            s._p(0.5 + 0.3 * nreg / n, f"Registered {nreg}/{n} images")
    finally:
        if pool:
            pool.__exit__(None, None, None)
    return placed


def _local_check(s, cams, views, tracks, st, ids, reach: int = 16):
    """A cross-check over the placed photos around these candidates only."""
    ix = st["ix"]
    ti = np.unique(np.concatenate([ix.ti[ix.of(u)] for u in ids]))
    ti = ti[st["solved"][ti]]
    o = ix.vid[ix._spans(ti)]
    cnt = np.bincount(o, minlength=len(views))
    around = [u for u in np.argsort(-cnt, kind="stable").tolist() if cnt[u] and views[u].rvec is not None]
    around = around[:reach + 2 * len(ids)]
    if not around:
        return None
    sub = ix.seen_by(around)
    sub_ix = TrackIndex(sub, len(views))
    sub_ix.trees = ix.trees
    return NearCheck(cams, views, sub, getattr(s, "_bar", None) or REAL, index=sub_ix)
