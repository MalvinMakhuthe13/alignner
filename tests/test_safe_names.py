"""Downloads stay short enough for Windows' own zip opener, whatever the video is called."""
import io
import sys
import tempfile
import zipfile
from pathlib import Path, PureWindowsPath

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.safe_names import STEM_LIMIT, WINDOWS_PATH_LIMIT, short_stem  # noqa: E402
from src import sections as S  # noqa: E402
from src.video import smart_frames  # noqa: E402
from tests.synthetic_scene import make_video  # noqa: E402

# the name a YouTube download really came with (the zip of its section clip would not open on Windows)
WEB_NAME = ("YTSave.to_YouTube_Media_IcF5fUhjm5Y_Let-s-drive-across-Namibia-in-the-2026-Toyota-Hilux-"
            "Price-Review-Cost-of-Ownersh_002_720p.mp4")
DOWNLOADS = PureWindowsPath(r"C:\Users\DellUser\Downloads")


def test_long_names_get_short_and_stay_apart():
    s = short_stem(WEB_NAME)
    assert len(s) <= STEM_LIMIT
    assert s.startswith("YouTube_Media_IcF5fUhjm5Y")           # the download site's name is dropped
    assert short_stem(s + ".mp4") == s                          # saving under it gives the same name back
    other = WEB_NAME.replace("_002_", "_003_")
    assert short_stem(other) != s                               # same start, different video: different name
    assert short_stem(WEB_NAME) == s                            # same video: same name every time


@pytest.mark.parametrize("name,want", [("orbit.mp4", "orbit"), ("IMG_1234.MOV", "IMG_1234"),
                                       ("My Car (final).mov", "My_Car_final"), ("???.mp4", "video")])
def test_short_plain_names_stay_as_they_are(name, want):
    assert short_stem(name) == want


def test_section_clip_zip_opens_on_windows():
    """The clip zip from a long-named video: every path, inside the Downloads folder and once
    extracted next to it, stays under Windows' 260-character limit."""
    with tempfile.TemporaryDirectory() as td:
        vp, _, _ = make_video(str(Path(td) / WEB_NAME), "orbit", n=60, w=320, h=240)
        folder = f"{short_stem(WEB_NAME)}_sections"
        clips = S.cut_clips(vp, [S.Section(0.2, 1.0), S.Section(1.2, 1.9)], str(Path(td) / folder))
        assert len(clips) == 2 and len(set(clips)) == 2
        data = S.clips_zip(clips, folder)
        names = zipfile.ZipFile(io.BytesIO(data)).namelist()
    assert len(names) == 2 and all(n.startswith(folder + "/") for n in names)
    zip_name = f"{folder} (1).zip"                              # what the save dialog offers the second time
    for n in names:
        inside = DOWNLOADS / zip_name / n
        extracted = DOWNLOADS / Path(zip_name).stem / n
        assert len(str(inside)) < WINDOWS_PATH_LIMIT - 60, (len(str(inside)), str(inside))
        assert len(str(extracted)) < WINDOWS_PATH_LIMIT - 60


def test_frames_from_a_long_named_video_get_short_names():
    with tempfile.TemporaryDirectory() as td:
        vp, _, _ = make_video(str(Path(td) / WEB_NAME), "orbit", n=60, w=320, h=240)
        r = smart_frames(vp, str(Path(td) / "frames"), target=6, mode="orbit")
    assert r.paths
    for p in r.paths:
        assert Path(p).name.startswith(short_stem(WEB_NAME) + "_")
        assert len(Path(p).name) <= STEM_LIMIT + 20
