"""Tests for compatibility with LightGlue's compact list-based match output."""
from contextlib import nullcontext

import numpy as np

from src.sfm import IncrementalSfM, View


class FakeTensor:
    def __init__(self, array):
        self.array = np.asarray(array)
        self.ndim = self.array.ndim

    def __getitem__(self, index):
        return FakeTensor(self.array[index])

    def to(self, _device):
        return self

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.array


class FakeTorch:
    @staticmethod
    def inference_mode():
        return nullcontext()


class FakeLightGlue:
    def __init__(self, output):
        self.output = output
        self.received = None

    def __call__(self, pair):
        self.received = pair
        return {"matches": self.output}


def make_view(view_id):
    return View(
        id=view_id,
        path=f"image_{view_id}.jpg",
        camera_id=1,
        keypoints=np.zeros((3, 2), dtype=np.float64),
        descriptors=np.zeros((3, 128), dtype=np.float32),
        colors=np.zeros((3, 3), dtype=np.uint8),
        match_features={"keypoints": FakeTensor(np.zeros((1, 3, 2)))},
    )


def test_learned_matches_accepts_current_lightglue_list_output():
    expected = np.array([[0, 2], [1, 0]], dtype=np.int64)
    matcher = FakeLightGlue([FakeTensor(expected)])
    sfm = IncrementalSfM(detector="disk")
    sfm._torch = FakeTorch()
    sfm._device = "cpu"
    sfm._lightglue = matcher

    actual = sfm._learned_matches(make_view(0), make_view(1))

    np.testing.assert_array_equal(actual, expected)
    assert set(matcher.received) == {"image0", "image1"}


def test_learned_matches_accepts_legacy_batched_tensor_output():
    expected = np.array([[[2, 1], [0, 2]]], dtype=np.int64)
    sfm = IncrementalSfM(detector="disk")
    sfm._torch = FakeTorch()
    sfm._device = "cpu"
    sfm._lightglue = FakeLightGlue(FakeTensor(expected))

    actual = sfm._learned_matches(make_view(0), make_view(1))

    np.testing.assert_array_equal(actual, expected[0])


def test_learned_matches_accepts_empty_list_output():
    sfm = IncrementalSfM(detector="disk")
    sfm._torch = FakeTorch()
    sfm._device = "cpu"
    sfm._lightglue = FakeLightGlue([])

    actual = sfm._learned_matches(make_view(0), make_view(1))

    assert actual.shape == (0, 2)
    assert actual.dtype == np.int64
