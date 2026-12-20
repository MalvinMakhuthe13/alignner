"""Underside pass: a fourth, "underneath" ring for objects whose base should show
(a shoe's sole), in the dome, the score and the next-step guidance."""
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.live import MODES, Shot, coverage  # noqa: E402

GOOD = {"ok": True, "issues": [], "sharpness": 200.0}


def _cam(az, el, r=3.0):
    """A camera at azimuth/elevation (degrees) looking at the origin, world up = +z."""
    a, e = np.radians(az), np.radians(el)
    c = r * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    z = -c / np.linalg.norm(c)
    x = np.cross(z, [0.0, 0.0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.array([x, y, z])
    return cv2.Rodrigues(R)[0], -R @ c


def _set(rings, under_mode=None):
    """rings: list of (elevation, count, mode). Returns shots and a fake reconstruction.
    Close-ups are taken at half the distance."""
    shots, views = [], []
    for el, n, mode in rings:
        for k in range(n):
            p = f"p{len(shots):03d}_{mode}"
            rvec, tvec = _cam(k * 360 / n + (17 if mode == "detail" else 5), el, 1.5 if mode == "detail" else 3.0)
            shots.append(Shot(p, mode, dict(GOOD)))
            views.append(SimpleNamespace(path=p, rvec=rvec, tvec=tvec))
    return shots, SimpleNamespace(registered_views=views, points=[])


# the first photo sets the reference direction: a close-up off the ring grid, so ring
# photos sit mid-sector rather than on sector edges
RINGS = [(10, 4, "detail"), (0, 12, "outside"), (35, 12, "outside"), (70, 6, "outside")]


def test_under_is_a_capture_mode():
    assert "under" in MODES


def test_without_underside_nothing_changes():
    shots, rec = _set(RINGS + [(-40, 6, "outside")])
    cov = coverage(shots, rec, has_inside=False)
    assert len(cov["dome"]) == 3 and "underside" not in cov["parts"]
    assert sum(cov["dome"][0]["sectors"]) == 4 + 12 + 6   # close-ups, low ring and below-horizon photos all count here, as before


def test_underside_asked_for_until_the_base_is_shot():
    shots, rec = _set(RINGS)
    before = coverage(shots, rec, has_inside=False)
    after = coverage(shots, rec, has_inside=False, has_under=True)
    assert before["next"].startswith("Coverage complete")
    assert len(after["dome"]) == 4 and after["dome"][3]["under"]
    assert after["parts"]["underside"]["value"] == 0
    assert "underneath" in after["next"].lower() and after["score"] < before["score"]

    shots2, rec2 = _set(RINGS + [(-45, 6, "under")])
    done = coverage(shots2, rec2, has_inside=False, has_under=True)
    assert done["parts"]["underside"]["value"] == 1.0
    assert done["next"].startswith("Coverage complete") and done["score"] > after["score"]


def test_underneath_mode_turns_the_ring_on():
    shots, rec = _set(RINGS + [(-45, 3, "under")])
    cov = coverage(shots, rec, has_inside=False)                     # has_under not set
    assert cov["has_under"] and len(cov["dome"]) == 4
    assert 0 < cov["parts"]["underside"]["value"] < 1
    assert "underneath" in cov["next"].lower()


def test_underneath_photos_that_dont_connect_say_how_to_bridge():
    shots, rec = _set(RINGS)
    for k in range(4):                                                # shot from below, but not placed
        shots.append(Shot(f"sole{k}", "under", dict(GOOD)))
    cov = coverage(shots, rec, has_inside=False)
    assert cov["under_unplaced"] == 4
    assert "don't connect" in cov["next"] and "small steps" in cov["next"]
