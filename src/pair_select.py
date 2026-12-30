"""
Choosing which photo pairs to match in big sets, and going back for weakly linked photos.

  look-alikes   one VLAD vector per photo (residuals to a small vocabulary), trained on a
                bounded sample; neighbours are found block by block, never as an N x N table
  order         photos taken in order (file order, or EXIF capture time) are matched with a
                few neighbours along the way plus some look-alikes further off
  place         EXIF GPS positions add the nearest photos on the ground
  safety net    after matching, photos with few verified links and groups that don't touch
                get more candidates, in rounds
"""
from __future__ import annotations

import math
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

Pair = Tuple[int, int]


def key(i: int, j: int) -> Pair:
    return (i, j) if i < j else (j, i)


def _f32(d: np.ndarray) -> np.ndarray:
    if d.dtype == np.uint8:
        return d.astype(np.float32) * np.float32(1.0 / 255.0)
    return np.ascontiguousarray(d, dtype=np.float32)


def _some(d: np.ndarray, m: int) -> np.ndarray:
    if len(d) <= m:
        return _f32(np.asarray(d))
    return _f32(np.asarray(d[np.linspace(0, len(d) - 1, m).astype(np.int64)]))


def global_vectors(descs: Sequence[np.ndarray], words: int = 48, per_photo: int = 2000,
                   train: int = 24000) -> np.ndarray:
    """(N, words*128) unit-length VLAD vectors."""
    n = len(descs)
    each = max(8, min(200, train // max(1, n)))
    step = max(1, n * each // (2 * train))
    sample = np.concatenate([_some(d, each) for d in descs[::step] if len(d)])
    words = int(max(4, min(words, len(sample) // 20)))
    cv2.setRNGSeed(0)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1e-3)
    _, _, C = cv2.kmeans(sample, words, None, crit, 1, cv2.KMEANS_PP_CENTERS)
    dim = C.shape[1]
    out = np.zeros((n, words * dim), np.float32)
    cc = (C * C).sum(1)
    for i, d in enumerate(descs):
        if not len(d):
            continue
        x = _some(d, per_photo)
        a = np.argmin(cc[None, :] - 2.0 * (x @ C.T), axis=1)
        order = np.argsort(a, kind="stable")
        a_s = a[order]
        cut = np.flatnonzero(np.r_[True, a_s[1:] != a_s[:-1]])
        v = np.add.reduceat((x - C[a])[order], cut, axis=0)
        v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
        full = out[i].reshape(words, dim)
        full[a_s[cut]] = v
        r = np.sign(out[i]) * np.sqrt(np.abs(out[i]))
        out[i] = r / (np.linalg.norm(r) + 1e-9)
    return out


class LookAlikes:
    """Ranked look-alike neighbours of every photo."""

    def __init__(self, vec: np.ndarray, keep: int = 48):
        self.vec = vec
        n = len(vec)
        keep = max(0, min(keep, n - 1))
        self.nb = np.zeros((n, keep), np.int32)
        self.sim = np.zeros((n, keep), np.float32)
        if not keep:
            return
        block = max(16, min(512, 4_000_000 // max(1, n)))
        for s in range(0, n, block):
            S = vec[s:s + block] @ vec.T
            r = np.arange(len(S))
            S[r, r + s] = -np.inf
            top = np.argpartition(-S, keep - 1, axis=1)[:, :keep] if keep < n else np.tile(np.arange(n), (len(S), 1))
            val = np.take_along_axis(S, top, 1)
            o = np.lexsort((top, -val), axis=1)
            self.nb[s:s + block] = np.take_along_axis(top, o, 1)
            self.sim[s:s + block] = np.take_along_axis(val, o, 1)

    def of(self, i: int) -> List[int]:
        return self.nb[i].tolist()

    def between(self, i: int, j: int) -> float:
        return float(self.vec[i] @ self.vec[j])


def exif_meta(path: str) -> Tuple[Optional[float], Optional[Tuple[float, float]]]:
    """(capture time in seconds, (latitude, longitude)) from EXIF; None where missing."""
    when = where = None
    try:
        from PIL import Image
        with Image.open(path) as im:
            exif = im.getexif()
            if not exif:
                return None, None
            sub = exif.get_ifd(0x8769)
            stamp = sub.get(0x9003) or exif.get(0x0132)
            if stamp:
                try:
                    when = (datetime.strptime(str(stamp).strip("\x00 ")[:19], "%Y:%m:%d %H:%M:%S")
                            - datetime(1970, 1, 1)).total_seconds()
                except ValueError:
                    pass
            g = exif.get_ifd(0x8825)
            if g and 2 in g and 4 in g:
                def deg(v, ref):
                    x = float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
                    return -x if str(ref).upper().startswith(("S", "W")) else x
                lat, lon = deg(g[2], g.get(1, "N")), deg(g[4], g.get(3, "E"))
                if (lat or lon) and abs(lat) <= 90 and abs(lon) <= 180:
                    where = (lat, lon)
    except Exception:  # noqa: BLE001 - EXIF is best effort
        pass
    return when, where


def looks_ordered(look: LookAlikes, order: Sequence[int], reach: int = 10) -> bool:
    """Are photos next to each other in `order` usually look-alikes?"""
    if len(order) < 3:
        return False
    hits = sum(1 for a, b in zip(order[:-1], order[1:]) if b in look.nb[a, :reach] or a in look.nb[b, :reach])
    return hits >= 0.4 * (len(order) - 1)


def components(n: int, edges: Iterable[Pair]) -> np.ndarray:
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(n)], np.int64)


def needs_guidance(links: Dict[Pair, int], n_feat: Sequence[int], rich: float = 0.12,
                   floor: int = 150, core: int = 1, thin: int = 6) -> List[Pair]:
    """Pairs worth the slow guided matching: every pair that isn't rich in matches already,
    all pairs of thinly linked photos, and each photo's strongest pair."""
    adj: Dict[int, List[Tuple[int, Pair]]] = {}
    for p, w in links.items():
        for v in p:
            adj.setdefault(v, []).append((w, p))
    out = set()
    for v, ps in adj.items():
        if len(ps) < thin:
            out.update(p for _, p in ps)
        else:
            out.update(p for _, p in sorted(ps, reverse=True)[:core])
    for (i, j), w in links.items():
        if w < min(400, max(floor, rich * min(n_feat[i], n_feat[j]))):
            out.add((i, j))
    return sorted(out)


class PairChooser:
    def __init__(self, look: LookAlikes, plan, meta=None, shots=None):
        self.look, self.plan = look, plan
        n = self.n = len(look.vec)
        meta = meta or [(None, None)] * n
        self.shots = shots or [None] * n
        self.order = list(range(n))
        times = [m[0] for m in meta]
        if sum(t is not None for t in times) >= 0.9 * n:
            self.order.sort(key=lambda i: (times[i] is None, times[i] or 0.0, i))
        self.pos = np.empty(n, np.int64)
        self.pos[self.order] = np.arange(n)
        self.ordered = looks_ordered(look, self.order)
        self.gps = self._gps([m[1] for m in meta])
        self.tried: Set[Pair] = set()

    def _gps(self, where, k: int = 6) -> Dict[int, List[int]]:
        ids = [i for i, w in enumerate(where) if w is not None]
        if len(ids) < 3:
            return {}
        from scipy.spatial import cKDTree
        ll = np.array([where[i] for i in ids], float)
        xy = np.c_[(ll[:, 1] - ll[:, 1].mean()) * math.cos(math.radians(ll[:, 0].mean())), ll[:, 0] - ll[:, 0].mean()] * 111320
        _, nn = cKDTree(xy).query(xy, k=min(k + 1, len(ids)))
        return {ids[r]: [ids[c] for c in row if c != r][:k] for r, row in enumerate(nn.tolist())}

    def _along(self, i: int, d: int) -> Optional[int]:
        p = int(self.pos[i]) + d
        if not 0 <= p < self.n:
            return None
        j = self.order[p]
        a, b = self.shots[i], self.shots[j]
        if a is not None and b is not None and a != b and abs(d) > 1:
            return None                      # across a cut in an edited video: look-alikes decide
        return j

    def _take(self, pairs: Iterable[Pair]) -> List[Pair]:
        new = sorted({key(i, j) for i, j in pairs if i != j} - self.tried)
        self.tried.update(new)
        return new

    def first(self) -> List[Pair]:
        p, out = self.plan, []
        for i in range(self.n):
            nb = self.look.of(i)
            if self.ordered:
                for d in p.near:
                    j = self._along(i, d)
                    if j is not None:
                        out.append((i, j))
                reach = max(p.near)
                far = [j for j in nb if abs(int(self.pos[i]) - int(self.pos[j])) > reach
                       or (self.shots[i] != self.shots[j])]
                # the closest look-alikes overall, in case the way along is broken, then far ones
                out += [(i, j) for j in nb[:2]]
                out += [(i, j) for j in far[:p.far_k]]
            else:
                out += [(i, j) for j in nb[:p.k]]
                j = self._along(i, 1)
                if j is not None:
                    out.append((i, j))
            out += [(i, j) for j in self.gps.get(i, [])]
        return self._take(out)

    # Adaptive budget. first() tries about 12 pairs per photo. When nearly all of them verify,
    # overlap is denser than that (a flyover grid, a slow walk): every photo sees many more
    # than 12 others, and leaving those pairs out makes the camera positions less exact. Then
    # denser() adds each photo's next look-alikes, round after round, while a round still
    # verifies at least keep_rate; it starts only when the first rounds verified dense_rate.
    dense_rate = 0.85
    keep_rate = 0.5
    dense_k = 4
    dense_rounds = 6

    def denser(self, rnd: int = 0) -> List[Pair]:
        """The next dense_k untried look-alikes of every photo (most alike first)."""
        out: List[Pair] = []
        for i in range(self.n):
            got = 0
            for j in self.look.of(i):
                if got >= self.dense_k:
                    break
                if j != i and key(i, j) not in self.tried:
                    out.append((i, j)); got += 1
        return self._take(out)

    def more(self, links: Dict[Pair, int], rnd: int = 0) -> List[Pair]:
        """Extra candidates for weakly linked photos and for groups that don't touch."""
        p, n = self.plan, self.n
        adj: Dict[int, Dict[int, int]] = {i: {} for i in range(n)}
        for (a, b), w in links.items():
            adj[a][b] = w; adj[b][a] = w
        out: List[Pair] = []
        fresh = lambda i, j: i != j and key(i, j) not in self.tried

        def pick(i, cands, m):
            got = []
            for j in cands:
                if len(got) >= m:
                    break
                if fresh(i, j) and j not in got:
                    got.append(j)
            out.extend((i, j) for j in got)

        for i in range(n):
            if len(adj[i]) >= p.min_degree:
                continue
            via: Dict[int, float] = {}
            for a in adj[i]:
                for b, w in adj[a].items():
                    if b != i and b not in adj[i]:
                        via[b] = via.get(b, 0) + w
            cands = sorted(via, key=lambda b: -via[b])[:p.extra_k // 2]
            if self.ordered:
                cands += [j for d in (1, 2, 3, 5) for j in (self._along(i, d), self._along(i, -d)) if j is not None]
            pick(i, cands + self.look.of(i), p.extra_k)

        comp = components(n, links)
        sizes = np.bincount(comp, minlength=n)
        groups = [c for c in np.argsort(-sizes, kind="stable").tolist() if sizes[c] >= 2]
        if len(groups) > 1:
            budget = 12 * (rnd + 1)
            for c in groups[1:]:
                members = np.flatnonzero(comp == c).tolist()
                found = [(float(s), i, int(j)) for i in members for j, s in zip(self.look.nb[i], self.look.sim[i])
                         if comp[j] != c and sizes[comp[j]] >= 2 and fresh(i, int(j))]
                found.sort(reverse=True)
                out += [(i, j) for _, i, j in found[:budget]]
                if self.ordered:
                    edge = [i for i in members if any(
                        (j := self._along(i, d)) is not None and comp[j] != c for d in (-1, 1))]
                    for i in edge[:6]:
                        pick(i, [j for d in range(1, 13) for j in (self._along(i, d), self._along(i, -d))
                                 if j is not None and comp[j] != c], 4)
        return self._take(out)
