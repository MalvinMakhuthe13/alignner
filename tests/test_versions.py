import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.versions import library_versions  # noqa: E402
from tests.synthetic_scene import make_scene  # noqa: E402


def test_line_names_the_opencv_in_use():
    line = library_versions()
    assert f"OpenCV {cv2.__version__}" in line and "NumPy" in line and "Python" in line


def test_alignment_log_starts_with_the_versions(tmp_path):
    from src.sfm import IncrementalSfM
    paths, _, _ = make_scene(str(tmp_path / "img"), n=8, w=640, h=480, f=560.0)
    rec = IncrementalSfM(max_features=3000).run(paths)
    assert any(f"OpenCV {cv2.__version__}" in line for line in rec.log[:3])
