"""Boxes drawn round the object on plain photos (src/photo_boxes.py)."""
import cv2
import numpy as np

from src import photo_boxes as pb


def test_a_photo_is_shrunk_to_fit_and_the_box_comes_back_in_its_own_pixels(tmp_path):
    p = tmp_path / "car.png"
    cv2.imwrite(str(p), np.zeros((1000, 1800, 3), np.uint8))
    img, s = pb.shown(str(p), side=900)
    assert img.shape[:2] == (500, 900) and abs(s - 0.5) < 1e-9
    box = pb.from_selection([100, 400], [50, 250], s, (1800, 1000))
    assert box == (200.0, 100.0, 800.0, 500.0)


def test_a_lasso_becomes_the_box_round_it_and_stays_inside_the_photo():
    box = pb.from_selection([-20, 300, 950, 120], [40, 10, 200, 520], 0.5, (1800, 1000))
    assert box == (0.0, 20.0, 1800.0, 1000.0)


def test_a_tiny_or_broken_selection_is_ignored():
    assert pb.from_selection([10, 12], [10, 300], 1.0, (800, 600)) is None
    assert pb.from_selection([10], [10], 1.0, (800, 600)) is None
    assert pb.from_selection([], [], 1.0, (800, 600)) is None


def test_small_photos_are_not_blown_up(tmp_path):
    p = tmp_path / "small.jpg"
    cv2.imwrite(str(p), np.zeros((300, 400, 3), np.uint8))
    img, s = pb.shown(str(p), side=900)
    assert img.shape[:2] == (300, 400) and s == 1.0
    assert pb.shown(str(tmp_path / "missing.jpg"))[0] is None


def test_your_boxes_join_the_video_ones_and_win_on_the_same_photo():
    video = {"a.png": (0, 0, 10, 10), "b.png": (1, 1, 5, 5), "gone.png": (0, 0, 3, 3)}
    drawn = {"b.png": (2, 2, 8, 8), "c.png": (3, 3, 9, 9), "left_out.png": (0, 0, 4, 4)}
    got = pb.for_alignment(drawn, video, ["a.png", "b.png", "c.png"])
    assert got == {"a.png": (0, 0, 10, 10), "b.png": (2, 2, 8, 8), "c.png": (3, 3, 9, 9)}


def test_a_lasso_is_kept_as_its_own_shape_in_photo_pixels():
    xs, ys = [100, 300, 300, 100], [100, 100, 250, 250]
    poly = pb.lasso_from_selection(xs, ys, 0.5, (1800, 1000))
    assert poly == [(200.0, 200.0), (600.0, 200.0), (600.0, 500.0), (200.0, 500.0)]
    assert pb.bbox_of(poly) == (200.0, 200.0, 600.0, 500.0)
    assert pb.lasso_from_selection([10, 11, 12], [10, 300, 10], 1.0, (800, 600)) is None   # a line, not a shape


def test_a_long_lasso_is_thinned():
    t = np.linspace(0, 2 * np.pi, 1000, endpoint=False)
    poly = pb.lasso_from_selection(400 + 200 * np.cos(t), 300 + 200 * np.sin(t), 1.0, (800, 600), max_points=100)
    assert len(poly) == 100


def _two_things(tmp_path):
    img = np.full((300, 400, 3), 235, np.uint8)
    cv2.circle(img, (120, 150), 60, (40, 40, 200), -1)       # the part you want
    cv2.rectangle(img, (250, 90), (360, 210), (200, 60, 40), -1)  # something else next to it
    p = tmp_path / "two.png"
    cv2.imwrite(str(p), img)
    return str(p)


def test_the_cut_out_keeps_the_object_and_drops_the_rest(tmp_path):
    p = _two_things(tmp_path)
    rgba = pb.cutout(p, (40, 70, 200, 230))
    assert rgba.shape == (300, 400, 4)
    a = rgba[:, :, 3] > 0
    assert a[150, 120] and not a[10, 10] and not a[150, 300]
    assert 0.06 < a.mean() < 0.12                       # the circle, not the box
    assert pb.png_bytes(rgba)[:4] == b"\x89PNG"
    assert pb.on_checks(rgba).shape == (300, 400, 3)


def test_a_lasso_only_keeps_what_is_inside_it(tmp_path):
    p = _two_things(tmp_path)
    # a lasso round the circle that also clips into the rectangle: nothing outside the line is kept
    lasso = [(50, 80), (270, 80), (270, 220), (50, 220)]
    a = pb.cutout(p, lasso)[:, :, 3] > 0
    assert a[150, 120] and not a[150, 330] and not a[10, 10]
    assert not a[:, 275:].any()


def test_nothing_to_cut_gives_none(tmp_path):
    p = tmp_path / "flat.png"
    cv2.imwrite(str(p), np.full((200, 200, 3), 128, np.uint8))
    assert pb.cutout(str(p), (0, 0, 3, 3)) is None
    assert pb.cutout(str(tmp_path / "missing.png"), (0, 0, 50, 50)) is None


def test_lassos_go_to_the_alignment_as_lassos():
    got = pb.for_alignment({"a.png": [(1, 1), (9, 1), (9, 9)]}, {"b.png": (0, 0, 4, 4)}, ["a.png", "b.png"])
    assert got == {"a.png": [(1, 1), (9, 1), (9, 9)], "b.png": (0, 0, 4, 4)}


def test_red_strokes_take_out_what_the_box_let_in(tmp_path):
    p = _two_things(tmp_path)
    box = (40, 60, 380, 240)                                   # round both things
    before = pb.cutout(p, box)[:, :, 3] > 0
    assert before[150, 300]                                    # the rectangle came along
    red = [{"keep": False, "r": 12, "pts": [[270, 120], [340, 120], [340, 180], [270, 180]]}]
    after = pb.cutout(p, box, strokes=red)[:, :, 3] > 0
    assert not after[150, 300] and after[150, 120]             # rectangle gone, circle kept


def test_green_strokes_alone_cut_the_object_out(tmp_path):
    p = _two_things(tmp_path)
    green = [{"keep": True, "r": 10, "pts": [[90, 150], [150, 150], [120, 120], [120, 180]]}]
    a = pb.cutout(p, None, strokes=green)[:, :, 3] > 0
    assert a[150, 120] and not a[150, 300] and not a[10, 10]


def test_strokes_come_back_in_the_photos_own_pixels():
    s = pb.strokes_to_photo([{"keep": True, "r": 8, "pts": [[50, 100]]}, {"keep": False, "pts": []}], 0.5)
    assert s == [{"keep": True, "r": 16.0, "pts": [[100.0, 200.0]]}]


def test_a_photo_cut_out_with_the_brush_alone_is_left_to_the_strokes():
    assert pb.for_alignment({"a.png": None, "b.png": (0, 0, 4, 4)}, {}, ["a.png", "b.png"]) == {"b.png": (0, 0, 4, 4)}


def test_keep_exactly_what_you_paint():
    """Only your paint decides: green always stays, red always goes, nothing is trimmed by
    itself, and a part you ring with green is kept inside too."""
    from src import photo_boxes as pb
    h, w = 200, 300
    base = np.zeros((h, w), np.uint8); base[60:140, 60:160] = 1          # a cut-out that missed a part
    keep_line = {"keep": True, "r": 6, "pts": [[170, 100], [240, 100]]}  # paint the missed part green
    ring = {"keep": True, "r": 4, "pts": [[200, 20], [260, 20], [260, 50], [200, 50], [200, 20]]}
    red = {"keep": False, "r": 5, "pts": [[80, 100], [100, 100]]}       # a hole you want
    out = pb.exact_with_strokes(base, [keep_line, ring, red], (w, h))
    keep, drop = pb.paint([keep_line, ring, red], (w, h))
    assert out[keep & ~drop].all()                                       # everything painted green stays
    assert not out[drop].any()                                           # everything painted red goes
    assert out[base.astype(bool) & ~drop].all()                          # the rest of the cut-out isn't trimmed
    assert out[35, 230]                                                  # inside the green ring is kept
    assert not out[180, 20] and not out[100, 280]                        # nothing grows by itself
    # a ring with red painted inside keeps the red as a hole
    out2 = pb.exact_with_strokes(None, [ring, {"keep": False, "r": 3, "pts": [[230, 35], [231, 35]]}], (w, h))
    assert not out2[35, 230]


def test_cutout_exact_keeps_green_that_grabcut_would_drop(tmp_path):
    """A thin green stroke over background-coloured paint stays when only your paint decides."""
    from src import photo_boxes as pb
    img = np.full((200, 300, 3), 230, np.uint8)
    cv2.rectangle(img, (60, 60), (160, 140), (40, 40, 200), -1)
    p = tmp_path / "car.png"; cv2.imwrite(str(p), img)
    base = np.zeros((200, 300), np.uint8); base[60:141, 60:161] = 1
    strokes = [{"keep": True, "r": 5, "pts": [[170, 100], [250, 100]]}]   # over plain background
    rgba = pb.cutout(str(p), None, side=300, strokes=strokes, base=base, exact=True)
    a = rgba[..., 3] > 127
    keep, _ = pb.paint(strokes, (300, 200))
    assert a[keep].all() and a[base > 0].all()
    assert a.sum() <= (base.astype(bool) | keep).sum() + 5


def test_highlight_keeps_the_whole_photo():
    from src.photo_boxes import highlight
    rgba = np.zeros((60, 80, 4), np.uint8); rgba[..., :3] = 200; rgba[20:40, 20:60, 3] = 255
    out = highlight(rgba)
    assert out.shape == (60, 80, 3)
    assert out[30, 40].tolist() == [200, 200, 200]                  # the selection as it was
    assert 0 < out[5, 5].max() < 200                                 # the rest dimmed, not cut away


def test_brush_strokes_alone_select_the_object():
    from src.photo_boxes import refine_with_strokes
    img = np.full((120, 160, 3), (60, 140, 200), np.uint8)
    img[40:90, 40:120] = (150, 40, 20)                               # the object
    strokes = [{"keep": True, "r": 4, "pts": [[50, 46], [110, 46]]},     # rough strokes, top and bottom
               {"keep": True, "r": 4, "pts": [[50, 84], [110, 84]]},
               {"keep": False, "r": 4, "pts": [[10, 10], [150, 10]]}]
    m = refine_with_strokes(img, None, strokes) > 0
    truth = np.zeros((120, 160), bool); truth[40:90, 40:120] = True
    assert (m & truth).sum() / (m | truth).sum() > 0.9
