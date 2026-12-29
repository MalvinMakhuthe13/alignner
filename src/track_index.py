"""Which tracks each photo sees, worked out once while the model grows.

Without it every step of the growth (choosing the next photo, the cross-check, finding
neighbours, local refinement) walks through every track in Python. The index keeps the
observations as flat arrays, in the same order those loops met them, so every answer
comes out in exactly the same order. Whether a track has a 3D point and whether a photo
is placed is read afresh on each call.

It is only valid while the observations themselves stay as they are: IncrementalSfM
keeps one for the length of one growth loop and drops it when observations are removed.
"""
from __future__ import annotations

from itertools import chain
from typing import Dict, List, Tuple

import numpy as np


class Seen:
    """The (keypoint, 3D point) pairs one photo has, read only when needed."""
    __slots__ = ("kps", "ti", "tracks")

    def __init__(self, kps, ti, tracks):
        self.kps, self.ti, self.tracks = kps, ti, tracks

    def __len__(self):
        return len(self.kps)

    def xyz(self) -> np.ndarray:
        tr = self.tracks
        return np.array([tr[i].xyz for i in self.ti.tolist()], dtype=np.float64)

    def __iter__(self):
        return ((k, self.tracks[i].xyz) for k, i in zip(self.kps.tolist(), self.ti.tolist()))


def kps_of(items):
    return items.kps if isinstance(items, Seen) else [k for k, _ in items]


def xyz_of(items) -> np.ndarray:
    return items.xyz() if isinstance(items, Seen) else np.array([x for _, x in items], dtype=np.float64)


class TrackIndex:
    def __init__(self, tracks, n_views: int):
        self.tracks, self.n_views = tracks, n_views
        lens = np.fromiter((len(t.obs) for t in tracks), np.int64, len(tracks))
        total = int(lens.sum())
        self.start = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        self.ti = np.repeat(np.arange(len(tracks), dtype=np.int64), lens)          # track of each observation
        self.vid = np.fromiter(chain.from_iterable(t.obs for t in tracks), np.int64, total)
        self.kp = np.fromiter(chain.from_iterable(t.obs.values() for t in tracks), np.int64, total)
        self.usable = total > 0 and int(self.vid.min()) >= 0 and int(self.vid.max()) < n_views
        if not self.usable:
            return
        self.by_view = np.argsort(self.vid, kind="stable")                          # track order kept per photo
        self.vstart = np.searchsorted(self.vid[self.by_view], np.arange(n_views + 1))
        self.trees: dict = {}                                                       # cross-check search trees

    def of(self, vid: int) -> np.ndarray:
        """Observation numbers of one photo, in track order."""
        return self.by_view[self.vstart[vid]:self.vstart[vid + 1]]

    def solved(self) -> np.ndarray:
        return np.fromiter((t.xyz is not None for t in self.tracks), bool, len(self.tracks))

    def placed(self, views) -> np.ndarray:
        return np.fromiter((v.rvec is not None for v in views), bool, len(views))

    @staticmethod
    def groups(vid: np.ndarray) -> List[Tuple[int, np.ndarray]]:
        """[(photo, positions in vid)] in the order the photos first appear."""
        if not len(vid):
            return []
        order = np.argsort(vid, kind="stable")
        sv = vid[order]
        cut = np.flatnonzero(np.r_[True, sv[1:] != sv[:-1]])
        parts = np.split(order, cut[1:])
        first = np.argsort(order[cut], kind="stable")
        ids = sv[cut].tolist()
        return [(ids[g], parts[g]) for g in first.tolist()]

    def correspondences(self, views) -> Dict[int, Seen]:
        """photo not placed yet -> its keypoints on solved tracks."""
        sel = np.flatnonzero(self.solved()[self.ti] & ~self.placed(views)[self.vid])
        sel_v, sel_k, sel_t = self.vid[sel], self.kp[sel], self.ti[sel]
        return {v: Seen(sel_k[g], sel_t[g], self.tracks) for v, g in self.groups(sel_v)}

    def _spans(self, ti: np.ndarray) -> np.ndarray:
        """All observation numbers of the given tracks, track after track."""
        a = self.start[ti]
        n = self.start[ti + 1] - a
        if not len(ti):
            return a
        shift = np.repeat(a - (np.cumsum(n) - n), n)
        return shift + np.arange(int(n.sum()))

    def neighbours(self, views, vid: int, k: int) -> List[int]:
        if not 0 <= vid < self.n_views:
            return []
        ti = self.ti[self.of(vid)]
        ti = ti[np.fromiter((self.tracks[i].xyz is not None for i in ti.tolist()), bool, len(ti))]
        o = self.vid[self._spans(ti)]
        o = o[(o != vid) & self.placed(views)[o]]
        count = [(v, len(g)) for v, g in self.groups(o)]
        return [v for v, _ in sorted(count, key=lambda kv: -kv[1])[:k]]

    def seen_by(self, vids) -> list:
        """Solved tracks that any of these photos sees, in track order."""
        parts = [self.ti[self.of(v)] for v in vids if 0 <= v < self.n_views]
        if not parts:
            return []
        ti = np.unique(np.concatenate(parts))
        tr = self.tracks
        return [tr[i] for i in ti.tolist() if tr[i].xyz is not None]
