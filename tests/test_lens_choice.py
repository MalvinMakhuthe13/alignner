"""Choosing the lens: a wrecked model with more photos must not beat one that fits."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sfm import IncrementalSfM  # noqa: E402


def test_a_lens_that_wrecks_the_model_is_not_chosen():
    s = IncrementalSfM()
    assert s._best_lens([(4, 0.17, 0.55, {}), (2, 0.12, 0.85, {}), (5, 77.08, 1.45, {})])[2] == 0.55
    assert s._best_lens([(3, 9.0, 0.55, {}), (4, 30.0, 1.0, {})])[2] == 1.0       # none fits: most photos, as before
