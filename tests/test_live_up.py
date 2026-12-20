"""Which way is up on the dome: photos taken from one side, looking down, must land in the
ring they were taken from, not a lower one (the photos' own up leans back as they tilt)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.live import Shot, _up_direction, coverage  # noqa: E402
from tests.test_live_underside import GOOD, _cam  # noqa: E402


def _arc(el, azs, roll_deg=0.0, seed=0):
    rng = np.random.default_rng(seed)
    shots, views = [], []
    for k, az in enumerate(azs):
        rvec, tvec = _cam(az, el)
        if roll_deg:                                  # a hand-held phone is never quite level
            import cv2
            R = cv2.Rodrigues(rvec)[0]
            a = np.radians(rng.uniform(-roll_deg, roll_deg))
            Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
            c = -R.T @ tvec
            R = Rz @ R
            rvec, tvec = cv2.Rodrigues(R)[0], -R @ c
        p = f"p{k:03d}"
        shots.append(Shot(p, "outside", dict(GOOD)))
        views.append(SimpleNamespace(path=p, rvec=rvec, tvec=tvec))
    return shots, SimpleNamespace(registered_views=views, points=[])


def _ring_counts(cov):
    return [sum(b["sectors"]) for b in cov["dome"]]


def test_photos_from_behind_looking_down_count_as_middle_ring():
    # 16 photos over the back third of an object (like a quad bike shot from behind), 40° up
    shots, rec = _arc(40, np.linspace(-60, 60, 16), roll_deg=3)
    cov = coverage(shots, rec, False)
    low, mid, top = _ring_counts(cov)
    assert mid == 16 and low == 0, _ring_counts(cov)
    assert "Go higher" not in cov["next"]


def test_low_photos_from_one_side_stay_low():
    shots, rec = _arc(10, np.linspace(-60, 60, 10), roll_deg=3)
    low, mid, top = _ring_counts(coverage(shots, rec, False))
    assert low == 10


def test_photos_all_facing_one_way_fall_back_to_their_own_up():
    ups = np.tile([0.0, 0.0, 1.0], (5, 1))
    sides = np.tile([1.0, 0.0, 0.0], (5, 1))
    assert np.allclose(_up_direction(ups, sides), [0, 0, 1])
