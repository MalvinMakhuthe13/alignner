"""The photo grid on ① Inputs stays light however many photos are loaded.

714 photos drawn as 714 separate pieces of the page kept the page busy for minutes
after "714 images ready", so ② Align went on saying "Add photos in ① Inputs first".
The grid is one block of at most 48 pictures, with a page picker, and thumbnails are
made in parallel from a quarter-size decode."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.thumb_grid import PER_PAGE, grid_html, page_slice, pages, thumb_b64, thumbs_for  # noqa: E402


@pytest.fixture(scope="module")
def photos(tmp_path_factory):
    d = tmp_path_factory.mktemp("grid")
    rng = np.random.default_rng(0)
    out = []
    for k in range(3):
        p = d / f"IMG_{k:04d}.jpg"
        cv2.imwrite(str(p), rng.integers(0, 255, (1500, 2000, 3), dtype=np.uint8))
        out.append(str(p))
    return out


def test_thumbnails_are_small_and_made_for_every_photo(photos):
    import base64
    t = thumbs_for(photos + ["missing.jpg"])
    assert set(t) == set(photos) | {"missing.jpg"} and t["missing.jpg"] == ""
    img = cv2.imdecode(np.frombuffer(base64.b64decode(t[photos[0]]), np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[1] == 240 and abs(img.shape[0] - 180) <= 1


def test_small_photos_still_get_a_thumbnail(tmp_path):
    p = tmp_path / "small.png"
    cv2.imwrite(str(p), np.full((300, 400, 3), 128, np.uint8))     # a quarter decode would be 100 px wide
    assert thumb_b64(str(p))


def test_pages_cover_every_photo_once():
    for n in (0, 1, 47, 48, 49, 714, 1500):
        seen = []
        for page in range(1, pages(n) + 1):
            a, b = page_slice(n, page)
            assert b - a <= PER_PAGE
            seen += list(range(a, b))
        assert seen == list(range(n))
    assert page_slice(714, 99) == page_slice(714, pages(714))      # past the end: the last page


def test_grid_is_one_block_with_names_escaped():
    html = grid_html([("AAAA", "a<b>.jpg", "ok", "✓ 12"), ("BBBB", "c.jpg", "", "")])
    assert html.count("<img") == 2 and "a&lt;b&gt;.jpg" in html and "✓ 12" in html


def test_inputs_page_draws_one_page_of_a_big_set_and_align_is_ready(tmp_path, photos, monkeypatch):
    st_ = pytest.importorskip("streamlit")  # noqa: F841
    from streamlit.testing.v1 import AppTest
    monkeypatch.chdir(ROOT)
    many = [photos[k % 3] for k in range(700)]
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.session_state["inputs"] = many
    at.session_state["thumbs"] = thumbs_for(photos)
    at.session_state["workdir"] = str(tmp_path)
    at.run()
    assert not at.exception
    blocks = [m for m in at.markdown if "data:image/jpeg" in m.value]
    assert len(blocks) == 1 and blocks[0].value.count("<img") == PER_PAGE
    assert any(b.label == "🚀 Align 700 images" for b in at.button)  # ② Align has its controls
    page = [n for n in at.number_input if n.label.startswith("Page")][0]
    page.set_value(pages(700)).run()
    blocks = [m for m in at.markdown if "data:image/jpeg" in m.value]
    assert blocks[0].value.count("<img") == 700 - (pages(700) - 1) * PER_PAGE
