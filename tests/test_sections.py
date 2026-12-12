"""Subject sections: frames only from the parts of a video you marked."""
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sections import (Section, clean_sections, fmt_time, parse_sections, parse_time,  # noqa: E402
                          sections_text, timeline_strip)
from src.sfm import IncrementalSfM  # noqa: E402
from src.video import smart_frames  # noqa: E402
from tests.synthetic_scene import make_edited_video, make_video  # noqa: E402


def test_times_and_sections_are_read_like_people_write_them():
    assert parse_time("1:05") == 65 and parse_time("65.5") == 65.5 and parse_time("0:01:05") == 65
    assert parse_time("1m5s") == 65 and parse_time("12s") == 12
    with pytest.raises(ValueError):
        parse_time("soon")
    secs = parse_sections("0:12-0:30, 1:05 to 1:20; 3:40–4:02\n5-6")
    assert [(s.start, s.end) for s in secs] == [(12, 30), (65, 80), (220, 242), (5, 6)]
    with pytest.raises(ValueError):
        parse_sections("0:12")
    assert fmt_time(65.5) == "1:05.5" and fmt_time(3725) == "1:02:05"
    assert parse_sections(sections_text(secs))[0].start == 12


def test_sections_are_sorted_clipped_and_joined():
    secs = clean_sections([Section(30, 20), Section(5, 12, box=(0.6, 0.2, 0.1, 0.9), box_at=99),
                           Section(10, 15), Section(40, 40.1), Section(50, 80)], duration=60)
    assert [(s.start, s.end) for s in secs] == [(5, 15), (20, 30), (50, 60)]
    assert secs[0].box == (0.1, 0.2, 0.6, 0.9)          # corners in order
    assert secs[0].box_at == 15                         # box frame kept inside its section


def test_orbit_video_frames_only_from_the_sections():
    """A walk-round where the middle isn't wanted: no frame comes from it, the frames are
    still spread by motion inside each section, and one lens is kept (no shot tags)."""
    with tempfile.TemporaryDirectory() as td:
        vp, gt, _ = make_video(td + "/orbit.mp4", "orbit")          # 150 frames at 30 fps
        secs = [Section(0.0, 1.4), Section(3.6, 5.0, box=(0.3, 0.25, 0.7, 0.75), box_at=4.2)]
        vf = smart_frames(vp, td + "/f", target=30, sections=secs)
        print(vf.info, vf.picked)
        assert vf.info["mode"] == "orbit"
        assert all(f <= 42 or f >= 108 for f in vf.picked), "nothing from outside the sections"
        assert all(not IncrementalSfM._shot_of(p) for p in vf.paths)
        per = [s["frames"] for s in vf.info["sections"]]
        assert len(per) == 2 and min(per) >= 10 and sum(per) == len(vf.paths)
        # without sections the middle is used
        everything = smart_frames(vp, td + "/all", target=30)
        assert any(42 < f < 108 for f in everything.picked)
        # the frame the box was drawn on is kept, with the box in its own pixels
        assert len(vf.boxes) == 1
        (p, b), = vf.boxes.items()
        k = vf.paths.index(p)
        assert abs(vf.picked[k] - 4.2 * 30) <= 2
        h, w = cv2.imread(p).shape[:2]
        assert np.allclose(b, (0.3 * w, 0.25 * h, 0.7 * w, 0.75 * h))


def test_edited_video_sections_keep_shots_lenses_and_hidden_logo():
    """A review video, one section in the first shot and one in the last: still treated as
    edited footage (the whole video shows its cuts), each section is its own shot with its
    own lens, the channel logo is still hidden, and the presenter never gets in."""
    with tempfile.TemporaryDirectory() as td:
        make_edited_video(td + "/review.mp4")                      # 25 fps: 0-60 car, 60-100 talk, ...
        vf = smart_frames(td + "/review.mp4", td + "/f", target=40, sections=parse_sections("0-2, 6.6-8.6"))
        print(vf.info, vf.picked)
        assert vf.info["mode"] == "footage"
        assert all(f <= 50 or 165 <= f <= 215 for f in vf.picked)
        assert {IncrementalSfM._shot_of(p) for p in vf.paths} == {"00", "01"}
        im = cv2.imread(vf.paths[0], cv2.IMREAD_UNCHANGED)
        h, w = im.shape[:2]
        assert im.shape[2] == 4 and (im[25:65, w - 180:w - 30, 3] == 0).mean() > 0.9     # logo hidden
        assert len(vf.paths) >= 30


def test_sections_outside_the_video_are_refused():
    with tempfile.TemporaryDirectory() as td:
        vp, _, _ = make_video(td + "/o.mp4", "orbit", n=40)
        with pytest.raises(ValueError, match="sections"):
            smart_frames(vp, td + "/f", target=10, sections=[Section(30, 40)])


def test_timeline_strip_shows_the_sections():
    with tempfile.TemporaryDirectory() as td:
        vp, _, _ = make_video(td + "/o.mp4", "orbit")
        img = timeline_strip(vp, [Section(0, 1.0)], n=10, thumb_h=40)
        assert img.shape[0] == 40 + 14
        bar = img[-7]
        W = img.shape[1]
        assert bar[W // 10][1] > 150 and bar[-W // 10][1] < 100     # green under the section only
        left, right = img[:40, :W // 6].astype(float), img[:40, -W // 6:].astype(float)
        sat = lambda a: np.abs(a - a.mean(axis=2, keepdims=True)).mean()
        assert sat(right) < 1.0 <= sat(left) or right.mean() < 0.6 * left.mean()


@pytest.mark.parametrize("use_ffmpeg", [True, False])
def test_sections_are_cut_out_as_clips(monkeypatch, use_ffmpeg):
    """Each marked section becomes its own clip of the right length (with ffmpeg, and
    without it through OpenCV)."""
    import shutil as _sh
    from src import sections as S
    if use_ffmpeg and not _sh.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    if not use_ffmpeg:
        monkeypatch.setattr(_sh, "which", lambda *_a, **_k: None)
    with tempfile.TemporaryDirectory() as td:
        vp, _, _ = make_video(td + "/orbit.mp4", "orbit", n=90, w=320, h=240)   # 3 s at 30 fps
        paths = S.cut_clips(vp, [Section(2.0, 2.8), Section(0.2, 1.0)], td + "/clips")
        assert [Path(p).name for p in paths] == ["orbit_01_0:00.2-0:01.mp4".replace(":", "m"),
                                                  "orbit_02_0:02-0:02.8".replace(":", "m") + ".mp4"]
        for p in paths:
            info = S.video_info(p)
            assert 0.6 <= info["duration"] <= 1.0, (p, info)
            assert S.frame_at(p, 0.1) is not None
