"""Video tools: frames, clips and cuts, with FFmpeg and with the built-in reader (no FFmpeg)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import ffmpeg_tools as F  # noqa: E402
from tests.synthetic_scene import make_video, texture  # noqa: E402

FF = F.find_ffmpeg()
ENGINES = ["builtin"] + (["ffmpeg"] if FF else [])


def _ff(engine):
    return FF if engine == "ffmpeg" else ""


@pytest.fixture(scope="module")
def orbit(tmp_path_factory):
    d = tmp_path_factory.mktemp("orbit")
    vp, gt, _ = make_video(str(d / "YTSave.to_YouTube_Media_Some_very_long_video_name_that_goes_on.mp4"), "orbit")
    return vp


@pytest.fixture(scope="module")
def two_shots(tmp_path_factory):
    """2 s of one scene, then a hard cut to another for 2 s."""
    d = tmp_path_factory.mktemp("cut")
    vp = str(d / "cut.mp4")
    a = texture(1, 1024)
    b = cv2.applyColorMap(cv2.cvtColor(texture(7, 1024), cv2.COLOR_BGR2GRAY), cv2.COLORMAP_OCEAN)
    vw = cv2.VideoWriter(vp, cv2.VideoWriter_fourcc(*"mp4v"), 30, (480, 360))
    for i in range(120):
        src = a if i < 60 else b
        x = 4 * (i % 60)
        vw.write(np.ascontiguousarray(src[60:420, x:x + 480]))
    vw.release()
    return vp


def test_short_names_and_times():
    assert F.short_name("YTSave.to_YouTube_Media_2024 Toyota Hilux Legend RS review｜walkaround") == "2024_Toyota_Hilux_Legend"
    assert len(F.short_name("x" * 200)) == 24
    assert F.tname(72.5) == "1m12.50s" and F.clock(72.5) == "1:12.5"


@pytest.mark.parametrize("engine", ENGINES)
def test_probe(orbit, engine):
    info = F.probe(orbit, _ff(engine))
    assert info.width == 960 and info.height == 720
    assert abs(info.fps - 30) < 0.5 and abs(info.duration - 5.0) < 0.2


def test_estimates_follow_the_pick(orbit):
    info = F.probe(orbit, "")
    est = lambda **k: F.estimate(info, F.FrameRecipe(**k))  # noqa: E731
    assert est(pick="per_second", per_second=2) == 10
    assert est(pick="every", every=10) == 15
    assert est(pick="total", total=40) == 40
    assert est(pick="all") == info.frames_between(0, info.duration)
    assert est(pick="per_second", per_second=2, start=1, end=3) == 4


@pytest.mark.parametrize("engine", ENGINES)
def test_frames_over_two_parts_with_the_look(orbit, tmp_path, engine):
    r = F.FrameRecipe(pick="total", total=20, best_of=True, size=480, turn=90, fmt="jpg",
                      name=F.short_name(Path(orbit).stem))
    got = F.pull_parts(orbit, r, [(0.0, 2.0), (3.0, 5.0)], str(tmp_path), ff=_ff(engine))
    paths = got["paths"]
    assert 18 <= len(paths) <= 20
    names = [Path(p).name for p in paths]
    assert all(len(n) < 60 for n in names), names                 # short enough for any Windows folder
    assert any("_s1_" in n for n in names) and any("_s2_" in n for n in names)
    img = cv2.imread(paths[0])
    assert img.shape[:2] == (480, 360)                             # turned on its side, longest side 480
    if engine == "ffmpeg":
        assert got["command"].startswith("ffmpeg ") and "select=" in got["command"]


@pytest.mark.parametrize("engine", ENGINES)
def test_blurry_frames_are_skipped(orbit, engine):
    rng = np.random.default_rng(5)                                 # the same draw as make_video
    blur_at = set(rng.choice(np.arange(10, 140), 6, replace=False).tolist())
    info = F.probe(orbit, _ff(engine))
    plan = F.plan_frames(orbit, F.FrameRecipe(pick="every", every=2, best_of=False, skip_blurry=60),
                         info=info, ff=_ff(engine))
    assert plan.skipped_blurry >= 1
    assert not (set(plan.seq) & blur_at), sorted(set(plan.seq) & blur_at)


@pytest.mark.parametrize("engine", ENGINES)
def test_finds_the_cut(two_shots, engine):
    cuts = F.find_cuts(two_shots, sensitivity=50, ff=_ff(engine))
    assert len(cuts) == 1 and abs(cuts[0] - 2.0) < 0.1, cuts
    info = F.probe(two_shots, _ff(engine))
    assert F.estimate(info, F.FrameRecipe(pick="per_shot"), cuts) == 2


@pytest.mark.parametrize("engine", ENGINES)
def test_clips_every_two_seconds(orbit, tmp_path, engine):
    r = F.ClipRecipe(split="every", every_s=2.0, size=320, name="hilux")
    got = F.make_clips(orbit, r, str(tmp_path), ff=_ff(engine))
    assert [Path(p).name for p in got] == ["hilux_01_0m00.00s-0m02.00s.mp4", "hilux_02_0m02.00s-0m04.00s.mp4",
                                           "hilux_03_0m04.00s-0m05.00s.mp4"]
    i = F.probe(got[0], _ff(engine))
    assert max(i.width, i.height) == 320 and abs(i.duration - 2.0) < 0.2


@pytest.mark.parametrize("engine", ENGINES)
def test_clips_at_the_cuts_and_sped_up(two_shots, tmp_path, engine):
    r = F.ClipRecipe(split="cuts", speed=2.0, name="shot")
    got = F.make_clips(two_shots, r, str(tmp_path), ff=_ff(engine))
    assert len(got) == 2
    assert abs(F.probe(got[0], _ff(engine)).duration - 1.0) < 0.2       # 2 s at double speed


@pytest.mark.skipif(not FF, reason="needs FFmpeg")
def test_webm_and_gif(orbit, tmp_path):
    for fmt in ("webm", "gif"):
        got = F.make_clips(orbit, F.ClipRecipe(start=1, end=2, fmt=fmt, name="c"), str(tmp_path / fmt), ff=FF)
        assert got[0].endswith("." + fmt) and Path(got[0]).stat().st_size > 1000


def test_filmstrip_and_command_text(orbit, two_shots):
    img = F.filmstrip(orbit, n=6, thumb_h=40, start=1, end=3, cuts=[2.5])
    assert img is not None and img.shape[0] > 40
    cmd = ["/usr/bin/ffmpeg", "-i", "/some/long/folder/video.mp4", "-vf",
           "select='eq(n\\,1)+eq(n\\,2)+eq(n\\,3)+eq(n\\,4)+eq(n\\,5)+eq(n\\,6)'", "/out/dir/f_%04d.jpg"]
    s = F.describe(cmd)
    assert s.startswith("ffmpeg -i video.mp4") and "(6 frames)" in s and "f_%04d.jpg" in s
