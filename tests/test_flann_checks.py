"""The FLANN search effort is a setting; by default it stays as it was."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import sfm  # noqa: E402
from src.sfm import IncrementalSfM  # noqa: E402


class Spy:
    def __init__(self):
        self.seen = []

    def knnSearch(self, d, k, params):
        self.seen.append(params["checks"])
        n = len(d)
        return np.tile(np.arange(k), (n, 1)), np.tile(np.arange(1, k + 1) * 10.0, (n, 1)) - np.r_[9.0, np.zeros(k - 1)]


def test_defaults_argument_and_environment(monkeypatch):
    monkeypatch.delenv("ALIGNNER_FLANN_CHECKS", raising=False)
    monkeypatch.delenv("ALIGNNER_GUIDED_CHECKS", raising=False)
    s = IncrementalSfM()
    assert (s.flann_checks, s.guided_checks) == (sfm.FLANN_CHECKS, sfm.GUIDED_CHECKS)
    monkeypatch.setenv("ALIGNNER_FLANN_CHECKS", "24")
    monkeypatch.setenv("ALIGNNER_GUIDED_CHECKS", "nonsense")
    s = IncrementalSfM()
    assert (s.flann_checks, s.guided_checks) == (24, sfm.GUIDED_CHECKS)
    assert IncrementalSfM(flann_checks=32, guided_checks=40).guided_checks == 40
    assert IncrementalSfM(flann_checks=32).flann_checks == 32


def test_matching_uses_the_setting():
    a, b, d = Spy(), Spy(), np.zeros((5, 128), np.float32)
    IncrementalSfM(flann_checks=17)._flann_matches(a, d, b, d)
    assert a.seen == [17] and b.seen == [17]
