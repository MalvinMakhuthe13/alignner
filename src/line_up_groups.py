"""Fill in shot angles from the photos that do line up.

When Align leaves photos out, the photos usually still line up in groups that share nothing with
each other: the front of a car in one group, the side and rear in another, joined only by
look-alike paving. Inside a group the cameras' turn round the object is known from the line-up.
So the person gives one photo's angle per group and every other photo of that group gets its
angle from the group's line-up, ready for *Place photos by their shot angle*.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np


@dataclass
class Group:
    paths: List[str]
    yaw: Dict[str, float]                 # degrees, counterclockwise round "up", seen from above
    height: Dict[str, float] = field(default_factory=dict)   # camera height above the object, degrees


def _centre(R: Sequence[np.ndarray], t: Sequence[np.ndarray]) -> np.ndarray:
    """The point nearest every camera's line of sight (what they all look at)."""
    A = np.zeros((3, 3)); b = np.zeros(3)
    for Ri, ti in zip(R, t):
        Ri = np.asarray(Ri, float)
        C = -Ri.T @ np.asarray(ti, float).ravel()
        d = Ri[2] / np.linalg.norm(Ri[2])
        P = np.eye(3) - np.outer(d, d)
        A += P; b += P @ C
    return np.linalg.lstsq(A, b, rcond=None)[0]


def _up(R: Sequence[np.ndarray]) -> np.ndarray:
    """Up: square to every photo's sideways direction (cameras are held level, so their x axes lie
    flat even when they look down), on the side the photos' tops point to."""
    tops = np.mean([-r[1] for r in R], 0)
    X = np.array([r[0] for r in R])
    _, s, vt = np.linalg.svd(X)
    if len(R) < 2 or s[1] < 0.15 * s[0]:          # every camera faces the same way: only the tops say
        return tops / np.linalg.norm(tops)
    up = vt[-1]
    return up if up @ tops > 0 else -up


def turn_round(paths: Sequence[str], R: Sequence[np.ndarray], t: Sequence[np.ndarray]) -> Group:
    """Each camera's turn round what the cameras look at, relative to the first camera.

    Up is square to the cameras' sideways directions (cameras are held roughly level). Angles go
    counterclockwise seen from above, as shot angles do (0 front, 90 side, 180 rear).
    """
    R = [np.asarray(r, float) for r in R]
    C = np.array([-r.T @ np.asarray(tt, float).ravel() for r, tt in zip(R, t)])
    up = _up(R)
    rel = C - _centre(R, t)
    flat = rel - np.outer(rel @ up, up)
    k = int(np.argmax(np.linalg.norm(flat, axis=1) > 1e-9))
    a = flat[k] / np.linalg.norm(flat[k]); b = np.cross(up, a)
    yaw = np.degrees(np.arctan2(flat @ b, flat @ a))
    yaw = (yaw - yaw[0] + 180.0) % 360.0 - 180.0
    hgt = np.degrees(np.arcsin(np.clip((rel @ up) / np.maximum(np.linalg.norm(rel, axis=1), 1e-12), -1, 1)))
    return Group(list(paths), {p: float(y) for p, y in zip(paths, yaw)}, {p: float(h) for p, h in zip(paths, hgt)})


def _observations(rec) -> Dict[int, int]:
    n = {v.id: 0 for v in rec.views}
    for tr in rec.tracks:
        if tr.xyz is None:
            continue
        for v in tr.obs:
            if rec.views[v].registered:
                n[v] += 1
    return n


def groups_of(rec, weak: float = 0.05, min_obs: int = 50) -> List[str]:
    """The photos a line-up placed firmly. A photo held by a handful of points (often look-alike
    paving or a fence) is left for another group rather than trusted where it landed."""
    n = _observations(rec)
    reg = [v for v in rec.views if v.registered]
    if not reg:
        return []
    med = float(np.median([n[v.id] for v in reg]))
    return [v.path for v in reg if n[v.id] >= max(min_obs, weak * med)]


def line_up_groups(paths: Sequence[str], make_sfm: Callable[[], object],
                   progress: Optional[Callable[[float, str], None]] = None, first=None) -> List[Group]:
    """Line up the photos, then line up what was left out, again and again: one group each time.
    A photo in no group (it shares nothing with the others) is left out of every group.
    first: a line-up of these photos already made (Align's), used as the first group."""
    from src.masking import views_of
    left, out = list(paths), []
    if first is not None and {v.path for v in first.views} != set(paths):
        first = None
    while len(left) >= 2:
        if progress:
            progress(1 - len(left) / max(1, len(paths)), f"Lining up {len(left)} photos")
        if first is not None:
            rec, first = first, None
        else:
            try:
                rec = make_sfm().run(left)
            except ValueError:
                break
        firm = set(groups_of(rec))
        if len(firm) < 2:
            break
        vs = views_of(rec)
        keep = [i for i, p in enumerate(vs.paths) if p in firm]
        out.append(turn_round([vs.paths[i] for i in keep], [vs.R[i] for i in keep], [vs.t[i] for i in keep]))
        left = [p for p in left if p not in firm]
    if progress:
        progress(1.0, f"{len(out)} group{'s' if len(out) != 1 else ''}")
    return out


def fill_angles(groups: Sequence[Group], given: Dict[str, float]) -> Dict[str, float]:
    """Every photo's angle in a group where at least one photo has an angle given.

    The given angles fix how the group sits round the object (their average, if more than one);
    the line-up fixes the rest. Given angles are kept as they are."""
    out = dict(given)
    for g in groups:
        anchors = [p for p in g.paths if p in given]
        if not anchors:
            continue
        off = np.radians([given[p] - g.yaw[p] for p in anchors])
        o = np.degrees(np.arctan2(np.sin(off).mean(), np.cos(off).mean()))
        for p in g.paths:
            if p not in given:
                out[p] = float(round((o + g.yaw[p]) % 360.0))
    return out
