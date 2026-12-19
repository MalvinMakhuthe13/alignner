"""Real size from the printed scale sheet: the sheet itself, and measuring a box of
known size end to end (render → align → find the sheet → centimetres)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import measure as M  # noqa: E402
from src.sfm import IncrementalSfM, camera_center  # noqa: E402
from tests import sheet_scene as S  # noqa: E402


def test_sheet_prints_at_a4_and_its_markers_are_found():
    img = M.make_sheet(150)
    assert img.shape == (round(297 * 150 / 25.4), round(210 * 150 / 25.4))
    corners, ids, _ = M._detector().detectMarkers(img)
    assert sorted(ids.ravel().tolist()) == [0, 1, 2, 3]
    px = 150 / 25.4
    for c, i in zip(corners, ids.ravel()):                     # where the layout says, to a pixel
        want = M.sheet_corners()[int(i)][:, :2] * 1000 * [1, -1] * px
        assert np.abs(c.reshape(4, 2) - want).max() < 1.5
    pdf = M.sheet_pdf()
    assert pdf.startswith(b"%PDF") and b"/MediaBox [ 0 0 595.2 841.92 ]" in pdf   # A4 in points


@pytest.fixture(scope="module")
def aligned(tmp_path_factory):
    d = tmp_path_factory.mktemp("sheet")
    paths, centres, _ = S.make(str(d), n=16)
    rec = IncrementalSfM().run(paths)
    assert len(rec.registered_views) >= 14
    return rec, centres


def test_box_of_known_size_measures_right(aligned):
    import copy
    rec, centres = aligned
    rec = copy.deepcopy(rec)
    m = M.scale_from_sheet(rec)
    assert m.markers == 4 and m.photos_with_sheet >= 8 and m.error_mm < 2.0
    # real size: the distance between two cameras matches the scene's, in metres, to 0.5 %
    reg = rec.registered_views
    idx = lambda v: int(Path(v.path).stem.split("_")[-1])
    a, b = reg[0], reg[len(reg) // 2]
    true = np.linalg.norm(centres[idx(a)] - centres[idx(b)]) * S.UNIT_M
    assert abs(np.linalg.norm(camera_center(a) - camera_center(b)) / true - 1) < 0.005
    # standing on the sheet's surface: every camera is above it
    assert all(camera_center(v)[2] > 0 for v in reg)
    # the 40 × 40 × 30 cm box, to within 3 %
    for got, want in zip((m.length_cm, m.width_cm, m.height_cm), S.BOX_CM):
        assert abs(got / want - 1) < 0.03, (got, want)
    assert "Object: " in m.summary() and rec.log[-1] == m.summary()


def test_no_sheet_says_how_to_fix_it(aligned, monkeypatch):
    import copy
    rec = copy.deepcopy(aligned[0])
    monkeypatch.setattr(M, "detect", lambda path: {})
    with pytest.raises(M.SheetNotFound, match="Print it at 100%"):
        M.scale_from_sheet(rec)
