"""Scan path: the ring to work on, its percentage and the next gap, for the phone to draw
over the camera view; and the phone's own drawing code, run in Node when it's installed."""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.live import coverage  # noqa: E402
from tests.test_live_underside import _set  # noqa: E402

PAGE = Path(__file__).resolve().parents[1] / "docs" / "capture" / "index.html"


def test_path_targets_the_ring_the_guidance_is_about():
    # close-ups, a full low ring and 5 of 12 middle photos: the middle ring is the one to work on
    shots, rec = _set([(10, 4, "detail"), (0, 12, "outside"), (35, 5, "outside")])
    cov = coverage(shots, rec, has_inside=False)
    p = cov["path"]
    assert [r["name"] for r in p["rings"]] == ["Low ring", "Middle ring", "Top ring"]
    assert p["target"] == 1
    mid = p["rings"][1]
    assert mid["pct"] == round(100 * 5 / 12) and p["rings"][0]["pct"] == 100
    k = int(p["next_az"] // 30)
    assert mid["sectors"][k] == 0                                     # the next gap is a real gap
    assert cov["last"]["i"] == len(shots) - 1                          # the phone tracks from this photo
    assert "gap" in cov["next"] or "Middle" in cov["next"] or "middle" in cov["next"]


def test_path_moves_on_to_underneath_then_ends():
    rings = [(10, 4, "detail"), (0, 12, "outside"), (35, 12, "outside"), (70, 6, "outside")]
    shots, rec = _set(rings)
    p = coverage(shots, rec, has_inside=False, has_under=True)["path"]
    assert p["target"] == 3 and p["rings"][3]["name"] == "Underneath" and p["rings"][3]["pct"] == 0
    shots, rec = _set(rings + [(-45, 6, "under")])
    p = coverage(shots, rec, has_inside=False, has_under=True)["path"]
    assert p["target"] is None and p["next_az"] is None


def _overlay_js() -> str:
    src = PAGE.read_text(encoding="utf-8")
    return re.search(r"// ---- path overlay \(pure\)(.*?)// ---- end path overlay", src, re.S).group(1)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
def test_phone_draws_the_path_and_says_which_way_to_go():
    shots, rec = _set([(10, 4, "detail"), (0, 12, "outside"), (35, 5, "outside")])
    cov = coverage(shots, rec, has_inside=False)
    js = _overlay_js() + """
const s=JSON.parse(process.argv[1]);const p=s.path;const ring=p.rings.find(r=>r.band===p.target);
const azNow=liveAz(s.last,100,100);                         // heading unchanged since the last photo
const out={text:pathText(ring,p.next_az,azNow),svg:pathSvg(ring,p.next_az,azNow,360),
  moved:liveAz(s.last,70,100),hgt:hgtSvg(p.rings,p.target,10)};
console.log(JSON.stringify(out));"""
    r = subprocess.run(["node", "-e", js, json.dumps(cov)], capture_output=True, text=True, check=True)
    out = json.loads(r.stdout)
    assert out["text"][0] == "Middle ring 42%"
    assert out["text"][1].startswith(("Go right", "Go left", "Shoot here"))
    assert out["svg"].count("<rect") >= 12 + 1                         # 12 sectors, the gap outline, the marker
    # turning the phone 30° left (heading down) means you walked right: azimuth up by 30°
    assert abs(((out["moved"] - cov["last"]["az"]) % 360) - 30) < 1e-6
    assert "higher" in out["hgt"]                                       # at 10° up, the middle ring is higher
