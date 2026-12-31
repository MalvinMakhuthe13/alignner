"""The pooled half of the rescue stage (see src/rescue.py and src/join_parts.py): one photo placed
against all its neighbours at once, and leftover photos solved as a part and joined on whole."""
from __future__ import annotations

import os
from .cpu_threads import WorkerPool as ThreadPoolExecutor
from dataclasses import replace
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .cross_check import ENOUGH
from .join_parts import Surface, fit_parts, move_camera, place_pooled


def _contradiction_degree(bad_pairs):
    """Count how many independent strong-pair contradictions implicate each camera."""
    degree = {}
    for pair in bad_pairs:
        for view_id in pair:
            degree[view_id] = degree.get(view_id, 0) + 1
    return degree


class PooledStages:
    # -- one photo against all its neighbours at once
    ANCHORS = 14             # placed photos whose matches are pooled: the ones that look most alike
    MODES = 5                # positions tried per photo before giving up on it for now

    def _pool(self, u, surf):
        """Where the matches of photo u land in 3D: (pixels in u, positions)."""
        seen = []
        for (a, b), m in self.raw.items():
            if u in (a, b) and self.views[b if a == u else a].registered:
                seen.append((self.linked.get(u, {}).get(b if a == u else a, 0), len(m), a, b))
        seen.sort(reverse=True)
        px, X, H = [], [], []
        for _, _, a, b in seen[:self.ANCHORS]:
            m = self.raw[(a, b)].astype(np.float64)
            p, mine, its = (b, m[:, :2], m[:, 2:]) if a == u else (a, m[:, 2:], m[:, :2])
            x, ok = surf.lift(p, its)
            h = self.hint.get((a, b))
            px.append(mine[ok]); X.append(x[ok]); H.append(h[ok] if h is not None else np.ones(int(ok.sum()), bool))
        if not px:
            return np.zeros((0, 2)), np.zeros((0, 3)), np.zeros(0, bool)
        return np.concatenate(px), np.concatenate(X), np.concatenate(H)

    def _known_false(self, u, rvec, tvec) -> bool:
        """Was this photo already put (nearly) here and proven wrong?"""
        R = cv2.Rodrigues(np.asarray(rvec, np.float64))[0]
        return any(np.trace(R @ Q.T) > 1 + 2 * np.cos(np.radians(12)) for Q in self.false_poses.get(u, []))

    def remember_false(self, u, rvec) -> None:
        self.false_poses.setdefault(u, []).append(cv2.Rodrigues(np.asarray(rvec, np.float64))[0])

    def _best_place(self, u, surf, check):
        """The most convincing position for photo u: (score, rvec, tvec, how many agree, of), or None.
        Repeating parts give several positions that each gather matches, and the right one isn't
        always the one with the most, so the runners-up are tried as well."""
        px, X, hint = self._pool(u, surf)
        if len(px) < 12:
            return None
        self.s._borrow_lens(self.cams, self.views, u)
        from .sfm import project
        cam = self.cams[self.views[u].camera_id]
        thr = 0.003 * max(cam.width, cam.height)
        # one match per spot and position is enough; more only slow the search down
        key = np.c_[np.round(px / thr), np.round(X / (np.std(X, 0).mean() * 0.02 + 1e-12))].astype(np.int64)
        keep = np.sort(np.unique(key, axis=0, return_index=True)[1])
        px, X, hint = px[keep], X[keep], hint[keep]
        total, best = len(px), None
        # first among the matches that already agree within their own pair of photos (far fewer wrong
        # ones to sift through), then among all of them
        for pool in (np.flatnonzero(hint), np.arange(total)):
            for mode in range(self.MODES):
                r = place_pooled(cam, px[pool], X[pool], thr, seed=1 + u * 10 + mode)
                if r is None:
                    break
                rvec, tvec, fit = r
                p, z = project(cam, rvec, tvec, X)
                agree = int(((z > 0) & (np.linalg.norm(p - px, axis=1) < thr)).sum())
                n, hit = check.share_seen(u, rvec, tvec)
                real = hit >= max(0.10, check.real) * n if n >= ENOUGH else agree >= 0.06 * total
                if real and not self._known_false(u, rvec, tvec):
                    score = agree * (agree / total) ** 0.5 * (1 + min(1.0, 3 * hit / max(n, ENOUGH)))
                    if best is None or score > best[0]:
                        best = (score, rvec, tvec, agree, total)
                pool = pool[~fit]
            if best is not None and best[3] >= 0.15 * total:
                break                                    # beyond doubt already
        return best

    def place_by_surface(self) -> List[int]:
        """Pool every match a missing photo has with placed photos, read their 3D positions off
        the solved surface, and place the photo with the strongest case first: it makes the next
        one easier, where a weak one placed early would mislead all that follow."""
        s, got, ask = self.s, [], {}
        while self.missing():
            surf, check = Surface(self.cams, self.views, self.tracks), self.s.cross_check(self.cams, self.views, self.tracks)
            may = getattr(s, "_may_place", None)
            for u in self.missing():
                if may is not None and not may(self.views, u):
                    continue
                size = sum(len(m) for (a, b), m in self.raw.items()
                           if u in (a, b) and self.views[b if a == u else a].registered)
                if not size or self._pooled.get(u) == size:
                    continue                             # nothing new to go on since the last try
                self._pooled[u] = size
                ask[u] = self._best_place(u, surf, check)
            ready = [(r[0], u) for u, r in ask.items() if r is not None and not self.views[u].registered]
            if not ready:
                break
            _, u = max(ready)
            _, rvec, tvec, agree, total = ask.pop(u)
            n, hit = check.share_seen(u, rvec, tvec)
            if n >= ENOUGH and hit < max(0.10, check.real) * n:   # the model has grown since: it no longer fits in
                self.remember_false(u, rvec)
                self._pooled.pop(u, None)
                continue
            v = self.views[u]
            v.rvec, v.tvec = rvec, tvec
            s.log_debug(f"photo {u}: placed by surface, {agree} of {total} agree, sees {hit:.0f} of {n} nearby points")
            got.append(u)
            self._tie_in([u])
            s.register_ready(self.cams, self.views, self.tracks)
        return got

    def _tie_in(self, ids) -> None:
        """Photos just placed: their cameras are known now, so keep the matches that fit them,
        solve those into points and refine."""
        ids, res = set(ids), []
        for (a, b) in list(self.raw):
            if not (a in ids or b in ids) or not (self.views[a].registered and self.views[b].registered):
                continue
            wa, wb = self.wide.get(a), self.wide.get(b)
            if wa is None or wb is None or (a, b) not in self.found:
                continue
            m = self.wide_matches(a, b)
            if not len(m):
                continue
            p1, p2 = wa.pts[m[:, 0]], wb.pts[m[:, 1]]
            keep = self._on_known_lines(self.views[a], self.views[b], p1, p2, px=8.0)
            own = self.hint.get((a, b))
            if own is not None and len(own) == len(m) and own.sum() >= 80 and own.sum() > 0.08 * len(m) \
                    and keep[own].mean() < 0.5 and self._on_known_lines(self.views[a], self.views[b], p1, p2, px=80.0)[own].mean() > 0.7:
                keep = own                               # strong matches, slightly off: they close the loop
            if keep.sum() >= 8:
                res.append((a, b, m[keep]))
                self._link(a, b, int(keep.sum()))
        self.of = {o: t for t in self.tracks for o in t.obs.items()}
        if res:
            self._adopt(res)
        s = self.s
        s.triangulate(self.cams, self.views, self.tracks)
        s.bundle_adjust(self.cams, self.views, self.tracks, view_ids=sorted(ids), refine_intrinsics=False, max_nfev=40)
        s.filter_points(self.cams, self.views, self.tracks)
        s.triangulate(self.cams, self.views, self.tracks)

    # -- a photo standing where its best match says it can't
    def recheck(self, ids) -> Tuple[int, int]:
        """Photos placed late whose position contradicts a match that can't be chance.

        Two neighbouring photos share matches all over the picture. When a photo has such a match and
        the two cameras don't fit it, one of them is wrong: usually it was placed on look-alike parts
        (a front wheel for a rear one). The one with less to hold on to is taken out and placed again
        from the strong match, using the depth of the surface in the other photo. If that doesn't
        work out either it stays out: a photo in the wrong place harms a model more than a missing one.
        Photos still missing are placed the same way. Returns (photos moved or placed, photos left out)."""
        from .rescue import cells, pair_is_real, strong_pair_limits
        s, views, cams = self.s, self.views, self.cams
        placed = {v.id for v in views if v.registered}
        pairs = set()
        for i in list(ids) + self.missing():
            near = [j for j in self.near.get(i, [])[:6]] + [i - 1, i + 1]
            pairs.update((min(i, j), max(i, j)) for j in near if j in placed and j != i)
        if not pairs:
            return 0, 0
        s._p(0.93, f"Checking the photos placed last against their best matches ({len(pairs)} pairs)")
        self._match_all(pairs)
        self._wide_features(sorted({k for p in pairs for k in p}))
        strong = {}
        for i, j in sorted(pairs):
            if self.wide.get(i) is None or self.wide.get(j) is None:
                continue
            m = self.wide_matches(i, j)
            ci, cj = cams[views[i].camera_id], cams[views[j].camera_id]
            need_m, need_k, need_cells = strong_pair_limits(
                len(self.wide[i].pts), len(self.wide[j].pts),
                cells(self.wide[i].pts, ci.width, ci.height),
                cells(self.wide[j].pts, cj.width, cj.height))
            if len(m) < need_m:
                continue
            a, b = self.wide[i].pts[m[:, 0]], self.wide[j].pts[m[:, 1]]
            cv2.setRNGSeed(1 + i * 100003 + j)
            thr = 1.5 + max(ci.width, ci.height) / 1000
            try:
                F, k = cv2.findFundamentalMat(a, b, cv2.USAC_MAGSAC, thr, 0.9999, 20000)
            except cv2.error:
                continue
            if F is None or k is None:
                continue
            k = k.ravel() > 0
            # matches spread over the picture: a third of them, and enough cells for this texture
            if k.sum() >= need_k and k.mean() >= 0.33 and pair_is_real(len(m), int(k.sum()), thr, ci.width, ci.height) \
                    and min(cells(a[k], ci.width, ci.height), cells(b[k], cj.width, cj.height)) >= need_cells:
                strong[(i, j)] = (m[k], a[k], b[k])
        self.tidy_indices()

        def off(p):
            """Share of a strong pair's matches that the two cameras, as they stand, don't fit."""
            _, a, b = strong[p]
            cam = cams[views[p[0]].camera_id]
            fit = self._on_known_lines(views[p[0]], views[p[1]], a, b, px=max(12.0, 0.012 * max(cam.width, cam.height)))
            return 1.0 - float(fit.mean())
        hold = {v: 0 for v in placed}
        for t in self.tracks:
            if t.xyz is not None:
                for v in t.obs:
                    if v in hold:
                        hold[v] += 1
        def others(u):
            return [p for p in strong if u in p and views[p[0] if p[1] == u else p[1]].registered]

        def stand(u) -> bool:
            """Place u from its strong matches, on the depth of the surface in the other photos."""
            v = views[u]
            taken = [(t, t.obs.pop(u)) for t in self.tracks if u in t.obs]    # what tied it to the wrong place
            before, v.rvec, v.tvec = (v.rvec, v.tvec), None, None
            surf = Surface(cams, views, self.tracks)
            cam = cams[v.camera_id]
            mine = sorted(others(u), key=lambda p: -len(strong[p][0]))
            for use in ([mine] if len(mine) < 2 else [mine, mine[:1]]):      # all together, then the best alone
                px, X = [], []
                for p in use:
                    _, a, b = strong[p]
                    o, po, pu = (p[1], b, a) if p[0] == u else (p[0], a, b)
                    x, ok = surf.lift(o, po, reach=0.04, rough=0.15)
                    px.append(pu[ok]); X.append(x[ok])
                got = place_pooled(cam, np.vstack(px), np.vstack(X), 0.006 * max(cam.width, cam.height))
                if got is None:
                    continue
                v.rvec, v.tvec = got[0], got[1]
                fit = [p for p in mine if off(p) <= 0.4]
                # The strongest must fit, and most of the matches. One it still contradicts may be with a
                # photo that is itself in the wrong place: that one has its turn next.
                if mine[0] not in fit or 2 * sum(len(strong[p][0]) for p in fit) < sum(len(strong[p][0]) for p in mine):
                    continue
                self.tracks[:] = [t for t in self.tracks if len(t.obs) >= 2]
                self.of = {o: t for t in self.tracks for o in t.obs.items()}
                self._adopt([(p[0], p[1], strong[p][0]) for p in fit])
                s.triangulate(cams, views, self.tracks)
                s.bundle_adjust(cams, views, self.tracks, view_ids=[u], refine_intrinsics=False, max_nfev=40)
                s.filter_points(cams, views, self.tracks)
                s.triangulate(cams, views, self.tracks)
                return True
            v.rvec, v.tvec = before
            for t, k in taken:
                t.obs[u] = k
            return False
        moved, out, seen = 0, 0, set()
        while True:
            bad = [p for p in sorted(strong, key=lambda q: -len(strong[q][0]))
                   if all(views[u].registered for u in p) and off(p) >= 0.6]
            # each photo is moved once at most, so this comes to an end
            degree = _contradiction_degree(bad)
            p, free = next(((p, f) for p in bad if (f := [
                u for u in sorted(p, key=lambda v: (-degree.get(v, 0), hold.get(v, 0)))
                if u in ids and u not in seen])), (None, []))
            if p is None:
                break
            done = next((u for u in free if stand(u)), None)     # the weaker one first, then the other
            if done is None:
                u = free[0]
                views[u].rvec = views[u].tvec = None
                for t in self.tracks:
                    t.obs.pop(u, None)
                self.tracks[:] = [t for t in self.tracks if len(t.obs) >= 2]
                out += 1
            seen.add(free[0] if done is None else done)
            moved += done is not None
            s.log_debug(f"photos {p} contradicted their match: "
                        + (f"moved {done}" if done is not None else f"left out {free[0]}"))
        # and photos still missing that have such a match with one that is in place
        for u in sorted(self.missing()):
            if others(u) and stand(u):
                moved += 1
                s.log_debug(f"photo {u} placed from its strong match")
        self.of = {o: t for t in self.tracks for o in t.obs.items()}
        if moved or out:
            s._refine_all(cams, views, self.tracks)
        return moved, out

    # -- once everything is placed: pull the joints tight
    def settle(self, ids, rounds: int = 2, near: int = 12, wide: float = 50.0) -> int:
        """Match the photos placed late (`ids`) with the photos that look from nearby, without
        trusting where they stand now, and refine with the links that turn up.

        A part joined on by a few weak links can be a few degrees off as a whole. From then on only
        matches that agree with that slightly wrong position were taken in (4-8 px), so the right
        links between the parts, 20-40 px off, were refused and the error kept itself alive.
        Here a pair's matches are judged by their own two-view geometry; the pair counts when that is
        clearly real and turns the cameras nearly the way they stand. Returns how many links it used."""
        from .rescue import cells, pair_is_real
        from .sfm import Track, undistort_points
        s, views, cams = self.s, self.views, self.cams
        ids = [i for i in ids if views[i].registered]
        placed = [v.id for v in views if v.registered]
        if not ids or len(placed) < 4:
            return 0
        fits: Dict[Tuple[int, int], Optional[tuple]] = {}
        used = 0

        def look(p):
            i, j = p
            m = self.wide_matches(i, j)
            if len(m) < 20:
                return p, None
            a, b = self.wide[i].pts[m[:, 0]], self.wide[j].pts[m[:, 1]]
            ci, cj = cams[views[i].camera_id], cams[views[j].camera_id]
            na, nb = undistort_points(ci, a), undistort_points(cj, b)
            cv2.setRNGSeed(1 + i * 100003 + j)
            try:
                E, k = cv2.findEssentialMat(na, nb, np.eye(3), cv2.USAC_MAGSAC, 0.9999, 4.0 / min(ci.f, cj.f))
                if E is None or E.shape != (3, 3):
                    return p, None
                _, R, _, _ = cv2.recoverPose(E, na, nb, np.eye(3), mask=k.copy())
            except cv2.error:
                return p, None
            k = k.ravel() > 0
            if k.sum() < 50 or cells(a[k], ci.width, ci.height) < 6 or cells(b[k], cj.width, cj.height) < 6 \
                    or not pair_is_real(len(m), int(k.sum()), 4.0, ci.width, ci.height):
                return p, None
            return p, (m[k], a[k], b[k], na[k], nb[k], R)
        for r in range(rounds):
            Rs = {i: cv2.Rodrigues(np.asarray(views[i].rvec, np.float64))[0] for i in placed}
            C = {i: -Rs[i].T @ np.asarray(views[i].tvec).reshape(3) for i in placed}
            P = np.array([t.xyz for t in self.tracks if t.xyz is not None and len(t.obs) >= 3]
                         or [t.xyz for t in self.tracks if t.xyz is not None])
            if len(P) < 20:
                return used
            mid = np.median(P, 0)
            D = np.array([(C[i] - mid) / (np.linalg.norm(C[i] - mid) + 1e-12) for i in placed])
            pairs = set()
            for i in ids:
                q = D @ D[placed.index(i)]
                for k in np.argsort(-q)[1:near + 1]:
                    if q[k] > np.cos(np.radians(wide)):
                        pairs.add((min(i, placed[k]), max(i, placed[k])))
            todo = sorted(p for p in pairs if p not in fits)
            s._p(0.94, f"Pulling the joints tight: {len(todo)} neighbouring pairs")
            for c in range(0, len(todo), 40):
                some = todo[c:c + 40]
                self._wide_features(sorted({k for p in some for k in p}))
                ready = [p for p in some if self.wide.get(p[0]) is not None and self.wide.get(p[1]) is not None]
                with ThreadPoolExecutor(max_workers=max(1, min(8, os.cpu_count() or 2))) as ex:
                    fits.update(ex.map(look, ready))
                self.tidy_indices()
            # links used for the refinement only: a point of their own for each match
            links, extra = [], []
            for (i, j), f in sorted(fits.items()):
                if f is None:
                    continue
                m, a, b, na, nb, R = f
                turn = np.degrees(np.arccos(np.clip((np.trace(R @ (Rs[j] @ Rs[i].T).T) - 1) / 2, -1, 1)))
                if turn > 15.0:
                    continue                             # a look-alike, or too shaky to tell
                links.append((i, j, m))
                pick = np.random.default_rng(i * 1009 + j).permutation(len(m))[:150]
                x = np.c_[na[pick], np.ones(len(pick))] @ Rs[i]
                y = np.c_[nb[pick], np.ones(len(pick))] @ Rs[j]
                w = C[j] - C[i]
                xx, yy, xy = (x * x).sum(1), (y * y).sum(1), (x * y).sum(1)
                det = xx * yy - xy * xy
                u, v = ((x @ w) * yy - (y @ w) * xy) / det, ((x @ w) * xy - (y @ w) * xx) / det
                ok = (det > 0.0009 * xx * yy) & (u > 0) & (v > 0)      # rays at least about 1.7 degrees apart
                X = (C[i] + x * u[:, None] + C[j] + y * v[:, None]) / 2
                for q in np.flatnonzero(ok):
                    extra.append((i, j, a[pick[q]], b[pick[q]], X[q]))
            if not extra:
                return used
            # they need features of their own while the refinement runs
            keep = {i: (views[i].keypoints, []) for e in extra for i in e[:2]}
            own = []
            for i, j, a, b, X in extra:
                t = Track(obs={})
                for k, px in ((i, a), (j, b)):
                    t.obs[k] = len(keep[k][0]) + len(keep[k][1])
                    keep[k][1].append(px)
                t.xyz = X
                own.append(t)
            for i, (kp, new) in keep.items():
                views[i].keypoints = np.vstack([kp, np.array(new)])
            # the solved points hold each part together; a fair sample of them is enough
            solid = [t for t in self.tracks if t.xyz is not None]
            solid.sort(key=lambda t: -len(t.obs))
            rest = solid[10000:]
            some = solid[:10000] + [rest[k] for k in
                                    np.random.default_rng(r).permutation(len(rest))[:20000]]
            try:
                for d in ((30.0, 10.0, 3.0) if r == 0 else (10.0, 3.0)):
                    s.bundle_adjust(cams, views, some + own, refine_intrinsics=False, max_nfev=40, delta=d)
            finally:
                for i, (kp, _) in keep.items():
                    views[i].keypoints = kp
            used = len(links)
            # every point again from the refined cameras, then the links that fit them now
            for t in self.tracks:
                t.xyz = None
            s.triangulate(cams, views, self.tracks)
            s.filter_points(cams, views, self.tracks)
            res = []
            for i, j, m in links:
                k = self._on_known_lines(views[i], views[j], self.wide[i].pts[m[:, 0]], self.wide[j].pts[m[:, 1]])
                if k.sum() >= 8:
                    res.append((i, j, m[k]))
            self.of = {o: t for t in self.tracks for o in t.obs.items()}
            self._adopt(res)
            s.triangulate(cams, views, self.tracks)
            s._refine_all(cams, views, self.tracks)
        return used

    # -- the photos still left, as parts of their own
    def join_leftovers(self, grow) -> int:
        """Solve the missing photos among themselves, then put the solid parts together, the most
        certain join first: part onto part as well as part onto the main model. Every join gives the
        next one more to hold on to, so what was doubtful at first is often clear later."""
        s, start = self.s, len(self.missing())
        if start < 2:
            return 0
        parts = self._solve_parts(set(self.missing()))
        for q in parts:
            s._note(f"photos {q.ids()} fit together as a part of their own")
        fits: dict = {}
        false: dict = {}                                 # per pair of parts: places tried and proven wrong
        while parts:
            best = None
            # Onto the main model first: it has the most to hold a part in place. Two small parts that only
            # touch are glued together only when none fits there yet, so they aren't even compared before.
            for onto_main in (True, False):
                for x, B in enumerate(parts):
                    for A in ([self] if onto_main else parts[:x]):
                        key = (tuple(A.ids()), tuple(B.ids()))
                        if key not in fits:
                            s._p(0.93, f"Joining parts: {len(key[1])} photos onto {len(key[0])}")
                            fits[key] = A._fit_onto(B, false.get(key, []))
                        f = fits[key]
                        if f is not None and (best is None or f[0] > best[0]):
                            best = (f[0], A, B, key, f[1])
                    if onto_main and best is not None and best[0] >= 15:
                        break                            # beyond doubt: no need to place the others first
                if best is not None:
                    break
            if best is None:
                if self._clear_up(parts, fits, false):
                    continue
                break
            _, A, B, key, fit = best
            keep = s._gauge
            if A is not self:
                s._gauge = (A.ids()[0], A.ids()[1])
            s._hold_lens = A is not self
            joined = A._attach(B, fit)
            s._gauge, s._hold_lens = keep, False
            if not joined:
                false.setdefault(key, []).append(fit[:3])
                if len(false[key]) < 6:
                    del fits[key]                        # look for the next best place
                else:
                    fits[key] = None
                continue
            parts.remove(B)
            if A is self:
                # parts whose place was beyond doubt keep it: no need to search for it again
                sure = {tuple(q.ids()): f for q in parts
                        if (f := fits.get((key[0], tuple(q.ids())))) is not None and f[0] >= 4}
                if not sure:
                    grow()
                    while self.place_by_surface():
                        grow()
                    self._audit()
                for b, f in sure.items():
                    if not any(self.views[u].registered for u in b):
                        fits[(tuple(self.ids()), b)] = f
                for q in list(parts):                    # photos that got in on their own leave their part
                    for b in q.ids():
                        if self.views[b].registered:
                            q.views[b].rvec = q.views[b].tvec = None
                    if len(q.ids()) < 2:
                        parts.remove(q)
        return start - len(self.missing())

    def _clear_up(self, parts, fits, false) -> bool:
        """Nothing joins for certain any more. Where a part has one good place and a rival that does
        nearly as well, put it at each of the two for a moment: if it proves wrong at one, the
        doubt is gone. True if it cleared something up."""
        for B in parts:
            key = (tuple(self.ids()), tuple(B.ids()))
            first = self._doubt.pop(key, None)
            if first is None or len(false.get(key, [])) >= 6:
                continue
            # the rival first, then the favourite itself: look-alike sides often gather more matches
            for fit in ((*first[3]["rival"], first[3]), first):
                if not self._attach(B, fit, test=True):
                    false.setdefault(key, []).append(fit[:3])
                    fits.pop(key, None)
                    return True
            # both hold up: it really is undecided
        return False

    def ids(self) -> List[int]:
        return [v.id for v in self.views if v.registered]

    def _promising(self, pairs, keep: int) -> set:
        """The pairs worth matching in full. Most photos of a big set can't see what a part sees, and
        matching at every scale takes four to five times as long as a look at the coarsest one. So the
        coarsest scale goes first, and only the pairs whose matches there agree best go on."""
        done = {p for p in pairs if p in self.found}
        new = sorted(pairs - done)
        if len(new) <= keep:
            return set(pairs)
        looked = self.__dict__.setdefault("_glimpse", {})
        todo = [p for p in new if p not in looked]

        def look(p):
            i, j = p
            a, b = self.wide.get(i), self.wide.get(j)
            if a is None or b is None or a.levels[0] is None or b.levels[0] is None:
                return 0
            la, lb = a.levels[0], b.levels[0]
            m = self.level_matches(i, j, 0)
            self.first[(i, j)] = m.astype(np.int32)      # not found again if the pair is matched in full
            if len(m) < 12:
                return 0
            cv2.setRNGSeed(1 + i * 100003 + j)
            cam = self.cams[self.views[i].camera_id]
            try:
                _, k = cv2.findFundamentalMat(a.pts[la[0]:la[1]][m[:, 0]], b.pts[lb[0]:lb[1]][m[:, 1]], cv2.USAC_MAGSAC,
                                              1.5 + max(cam.width, cam.height) / 1000, 0.999, 2000)
            except cv2.error:
                return 0
            return 0 if k is None else int(k.sum())
        for c in range(0, len(todo), 96):
            some = todo[c:c + 96]
            self._wide_features(sorted({k for p in some for k in p}))
            with ThreadPoolExecutor(max_workers=max(1, min(8, os.cpu_count() or 2))) as ex:
                looked.update(zip(some, ex.map(look, some)))
        return done | set(sorted(new, key=lambda p: -looked[p])[:keep])

    def _match_all(self, pairs) -> None:
        """Match many pairs, a block of photos at a time so few search indices are open at once."""
        pairs = sorted(p for p in pairs if p not in self.found)
        for c in range(0, len(pairs), 48):
            chunk = pairs[c:c + 48]
            self._wide_features(sorted({k for p in chunk for k in p}))
            with ThreadPoolExecutor(max_workers=max(1, min(8, os.cpu_count() or 2))) as ex:
                list(ex.map(lambda p: self.wide_matches(*p), chunk))

    def _check_all(self, pairs) -> list:
        """[(pair, its checked matches or None)] in the order given, worked out side by side.

        self.raw and self.hint are put in that order too, not in the order the workers happened to finish:
        joining parts draws its samples from them, so a scan would come out differently on each computer."""
        pairs = list(pairs)
        new = [p for p in pairs if p not in self.raw]
        with ThreadPoolExecutor(max_workers=max(1, min(8, os.cpu_count() or 2))) as ex:
            got = list(ex.map(self._match, pairs))
        for kept in (self.raw, self.hint):               # as if done one after the other: later stages go by order
            for p in new:
                if p in kept:
                    kept[p] = kept.pop(p)
        return list(zip(pairs, got))

    def _solve_parts(self, left):
        """The photos left, solved among themselves: from the strongest link outwards, and again with
        what remains. Returns the solid parts, biggest first."""
        from .rescue import cells
        s = self.s
        ids = sorted(left)
        want = {(a, b) for x, a in enumerate(ids) for b in ids[x + 1:]
                if len(ids) <= 32 or b - a <= 6 or b in self.near.get(a, [])[:10] or a in self.near.get(b, [])[:10]}
        s._p(0.9, f"Looking how the {len(ids)} photos left fit together")
        self._match_all(want)
        keep = (s._gauge, s._pnp_tried, s._progress)
        links = []
        for (a, b), g in self._check_all(want):
            if g is None:
                continue
            w, h = (lambda c: (c.width, c.height))(self.cams[self.views[a].camera_id])
            p1, p2 = self.wide[a].pts[g[2][:, 0]], self.wide[b].pts[g[2][:, 1]]
            spots = min(len(np.unique(np.round(p / (0.005 * max(w, h))) @ [1, 100003])) for p in (p1, p2))
            links.append((spots * spots / max(1.0, len(self.found[(a, b)])) ** 0.5
                          * min(1.0, min(cells(p1, w, h), cells(p2, w, h)) / 15), g))
        links.sort(key=lambda x: -x[0])
        pull: dict = {}
        for q, (a, b, _) in links:
            pull.setdefault(a, {})[b] = q
            pull.setdefault(b, {})[a] = q

        def may_place(views, u):
            """A photo only joins the part that has its strong links. A weak one to the wrong part
            (the opposite side, say) would mix two parts that can't be told apart again later."""
            p = pull.get(u, {})
            return not p or max((q for v, q in p.items() if views[v].registered), default=0) >= 0.25 * max(p.values())
        parts, used = [], set()
        known = sum(v.registered for v in self.views) >= 12   # the main model knows the lens better
        try:
            s._progress = None
            s._hold_lens, s._may_place = known, may_place
            for _, (a, b, m) in links[:60]:
                if a in used or b in used:
                    continue                             # an earlier part already took it in
                if len(parts) >= 12 or len(left - used) < 2:
                    break
                free = left - used
                views = [replace(v, rvec=None, tvec=None) for v in self.views]
                cams = {c: replace(cam) for c, cam in self.cams.items()}
                tracks: list = []
                sub = type(self)(s, cams, views, tracks, [], only=free)
                sub.wide, sub.found, sub.near = self.wide, self.found, self.near
                sub.first, sub._locks = self.first, self._locks
                sub.raw, sub.hint = self.raw, self.hint
                s._gauge, s._pnp_tried = None, {}
                base = [g for g in s._verified if g.i in free and g.j in free]
                tracks += s.build_tracks(views, base)
                sub.of = {o: t for t in tracks for o in t.obs.items()}
                strong = [g for q, g in links if q >= 4 and g[0] in free and g[1] in free]
                sub._adopt(strong if (a, b, m) in strong else [(a, b, m)] + strong)
                for g in strong:
                    sub._link(g[0], g[1], len(g[2]))
                if not s.start_from(cams, views, tracks, a, b):
                    continue
                s.register_ready(cams, views, tracks)
                sub.place_by_surface()
                s._refine_all(cams, views, tracks)
                s.split_false_joins(cams, views, tracks, strict=True)
                sub._pooled.clear()
                if sub.place_by_surface():
                    s._refine_all(cams, views, tracks)
                    s.split_false_joins(cams, views, tracks, strict=True)
                got = [v.id for v in views if v.registered]
                s.log_debug(f"part from {a}-{b}: {got}")
                if len(got) >= 2:
                    parts.append(sub)
                    used |= set(got)
            return sorted(parts, key=lambda q: -len(q.ids()))
        finally:
            s._gauge, s._pnp_tried, s._progress = keep
            s._hold_lens, s._may_place = False, None

    def _links_across(self, ids) -> None:
        """Raw wide-angle matches between a part and the placed photos most likely to see it."""
        n = len(self.views)
        placed = [v.id for v in self.views if v.registered]
        todo = set()
        for b in ids:
            score = {}
            for a in placed:
                q = 1.0 / (1 + abs(a - b)) + (0.5 if a in self.near.get(b, []) or b in self.near.get(a, []) else 0)
                for d in (-1, 0, 1):                     # what its neighbours matched counts too
                    if 0 <= a + d < n:
                        m = self.raw.get((min(a + d, b), max(a + d, b)))
                        q += 0 if m is None else min(1.0, len(m) / 300)
                score[a] = q
            todo.update((b, a) for a in sorted(placed, key=lambda a: -score[a])[:max(10, 240 // len(ids))])
        todo = sorted(todo)
        self.s._p(0.93, f"Joining a part of {len(ids)} photos: {len(todo)} pairs across")
        todo = self._promising({(min(p), max(p)) for p in todo}, max(48, 12 * len(ids)))
        self._match_all(todo)
        self._check_all([p for p in todo if p not in self.raw])
        self.tidy_indices()

    def _fit_onto(self, other, false=()):
        """Where part `other` goes on this one: (how sure, (scale, R, t)), or None if it isn't clear.

        Sure means the best position clearly beats the best one that is really different. The number
        of matches alone doesn't tell: ribs and weave can give a wrong place more of them than the
        right one has, but then several wrong places do about equally well."""
        s = self.s
        ids = other.ids()
        self._links_across(ids)
        sa, sb = Surface(self.cams, self.views, self.tracks), Surface(other.cams, other.views, other.tracks)
        links, Xa, Xb, hints = [], [], [], []
        inside = set(ids)
        for (i, j), m in self.raw.items():
            m = m.astype(np.float64)
            if j in inside and self.views[i].registered:
                a, b, pa, pb = i, j, m[:, :2], m[:, 2:]
            elif i in inside and self.views[j].registered:
                a, b, pa, pb = j, i, m[:, 2:], m[:, :2]
            else:
                continue
            xa, oa = sa.lift(a, pa)
            xb, ob = sb.lift(b, pb)
            xa[~oa] = np.nan; xb[~ob] = np.nan
            hints.append(self.hint.get((i, j), np.zeros(len(m), bool)))
            links.append((a, b, pa, pb)); Xa.append(xa); Xb.append(xb)
        check = self.s.cross_check(self.cams, self.views, self.tracks)

        def refuted(sc, R, t):
            if any(np.trace(R @ q[1].T) > 1 + 2 * np.cos(np.radians(8)) and 0.85 < sc / q[0] < 1.18 for q in false):
                return True                              # tried before, and proven wrong
            n = hit = 0
            for b in ids:
                e, h = check.share_seen(b, *move_camera(other.views[b].rvec, other.views[b].tvec, sc, R, t), slack=2.5)
                n += e; hit += h
            return n >= 2 * ENOUGH and hit < 0.05 * n
        fit = fit_parts(self.cams, self.views, other.views, links, Xa, Xb, hints, refuted=refuted) if links else None
        if fit is None:
            return None
        rep = fit[3]
        sure = rep["agree"] / max(rep["second"], 15)
        s.log_debug(f"join {ids} onto {len(self.ids())} photos: {rep['agree']} of {rep['of']} agree, next best "
                    f"{rep['second']}, over {rep['pairs']} pairs, {rep['struck']} false places struck out; "
                    + " ".join(f"{a}-{b}:{c}" for (a, b), c in sorted(rep["fit"].items(), key=lambda x: -x[1])[:6]))
        if rep["rival"] is not None and rep["agree"] >= 60 and rep["pairs"] >= 5 and sure < 1.8:
            self._doubt[(tuple(self.ids()), tuple(ids))] = fit
        if sure < 1.8 or rep["agree"] < rep["second"] + 25 or rep["pairs"] < 3 or rep["luck"] > -15:
            return None
        return sure, fit

    def _attach(self, other, fit, test: bool = False) -> bool:
        s = self.s
        sc, R, t, rep = fit
        ids, views_b, tracks_b = other.ids(), other.views, other.tracks
        inside = set(ids)
        what = f"photos {ids}: {rep['agree']} matches over {rep['pairs']} pairs agree on where they go " \
               f"(next best place {rep['second']})"
        poses = {b: move_camera(views_b[b].rvec, views_b[b].tvec, sc, R, t) for b in ids}
        # everything as it is now, to go back to if the join turns out wrong
        before = ([(tr, dict(tr.obs), tr.xyz) for tr in self.tracks],
                  [(v.keypoints, v.descriptors, v.colors, v.base, v.rvec, v.tvec) for v in self.views],
                  {c: (cam.f, cam.k, cam.k2) for c, cam in self.cams.items()})
        old = set(self.ids())
        theirs = [(tr, dict(tr.obs), tr.xyz) for tr in tracks_b]
        for tr in self.tracks:                           # the part brings its own features and points
            for b in ids:
                tr.obs.pop(b, None)
        self.tracks[:] = [tr for tr in self.tracks if len(tr.obs) >= 2]
        for b in ids:
            v, w = self.views[b], views_b[b]
            v.keypoints, v.descriptors, v.colors, v.base = w.keypoints, w.descriptors, w.colors, w.base
            v.rvec, v.tvec = poses[b]
        for tr in tracks_b:
            tr.obs = {k: o for k, o in tr.obs.items() if k in inside}
            if len(tr.obs) >= 2:
                if tr.xyz is not None:
                    tr.xyz = sc * R @ tr.xyz + t
                self.tracks.append(tr)
        # real matches across the join, then refine everything together
        for c in range(0, len(ids), 8):
            some = ids[c:c + 8]
            mates = sorted({a for (i, j) in self.raw for a, b in ((i, j), (j, i))
                            if b in some and a not in inside and self.views[a].registered})
            for d in range(0, len(mates), 24):
                self._tie_in(some)
        s._refine_all(self.cams, self.views, self.tracks)
        # only now is the position exact enough to ask whether the photos see what they should
        n = hit = 0
        both = sum(1 for tr in self.tracks if tr.xyz is not None and any(k in inside for k in tr.obs)
                   and any(k in old for k in tr.obs))
        check = self.s.cross_check(self.cams, self.views, self.tracks)
        for (a, b), (e, h) in check.table().items():
            if (a in inside and b in old) or (b in inside and a in old):
                n += e; hit += h
        wrong = n >= ENOUGH and hit < max(0.10, check.real) * n and n - hit > 2 * both   # as in the audit
        if wrong or test:
            for tr, obs, xyz in theirs + before[0]:
                tr.obs, tr.xyz = obs, xyz
            self.tracks[:] = [tr for tr, _, _ in before[0]]
            for v, (k, d, c, base, rv, tv) in zip(self.views, before[1]):
                v.keypoints, v.descriptors, v.colors, v.base, v.rvec, v.tvec = k, d, c, base, rv, tv
            for c, (f, k, k2) in before[2].items():
                self.cams[c].f, self.cams[c].k, self.cams[c].k2 = f, k, k2
            if test:
                s.log_debug(f"photos {ids} at the rival place: {both} points shared, {hit:.0f} of {n} nearby seen: "
                            + ("wrong" if wrong else "could be"))
                return not wrong
            s._note(f"{what}, but there they share {both} points and see only {hit:.0f} of {n} nearby ones: taken out again")
            return False
        s._note(f"{what}; {both} points shared, they see {hit:.0f} of {n} nearby ones: joined")
        return True
