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
