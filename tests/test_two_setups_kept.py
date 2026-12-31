"""A false join must not throw away the photos it splits off.

Two sessions of one object, each with its own floor and walls, can register together
and then be taken apart by the look-alike check. The split-off session has to stay:
joined through the object, or kept and exported as its own component.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sfm import IncrementalSfM, camera_center, export_colmap  # noqa: E402
from tests.synthetic_scene import make_two_setups  # noqa: E402
from tests.test_object_first import _umeyama_err  # noqa: E402


def test_two_sessions_are_kept_joined_or_as_separate_components(tmp_path):
    paths, gt, K = make_two_setups(str(tmp_path / "photos"), n_per=8, w=640, h=480, f=560.0,
                                   same_room=False)
    rec = IncrementalSfM(max_features=4000, focal_px=560.0, affine=False).run(paths)
    kept = {Path(p).name for p in rec.placed_paths()}
    names = {Path(p).name for p in paths}
    assert kept == names, (sorted(names - kept), rec.stats(), rec.log[-12:])
    assert rec.stats()["registered"] == len(paths)
    assert rec.placed_count() == len(paths)

    truth = {Path(p).name: g for p, g in zip(paths, gt)}
    models = [rec] + list(rec.extra)
    for model in models:
        sess = {}
        for v in model.registered_views:
            sess.setdefault(Path(v.path).name[:5], []).append(v)
        for group in sess.values():
            if len(group) < 3:
                continue
            err = _umeyama_err(np.array([camera_center(v) for v in group]),
                               np.array([truth[Path(v.path).name] for v in group]))
            assert np.median(err) < 0.25, (Path(group[0].path).name, err)

    if rec.extra:
        assert rec.stats()["components"] == 1 + len(rec.extra)
        assert any("separate component" in line for line in rec.log)
        out = tmp_path / "colmap"
        info = export_colmap(rec, str(out))
        assert info["components"] == rec.stats()["components"]
        assert info["images"] == len(paths)
        assert (out / "sparse" / "0" / "images.txt").exists()
        assert (out / "sparse" / "1" / "images.txt").exists()
        exported = set()
        for k in range(info["components"]):
            text = (out / "sparse" / str(k) / "images.txt").read_text().splitlines()
            # COLMAP images.txt: pose line has 10 fields ending in the file name; the next line is POINTS2D
            exported.update(parts[9] for line in text if line and not line.startswith("#")
                            for parts in [line.split()] if len(parts) == 10)
        assert exported == names
    else:
        # joined into one model: both sessions present, and the joint fit holds
        assert {Path(v.path).name[:5] for v in rec.registered_views} == {"sess0", "sess1"}
        err = _umeyama_err(np.array([camera_center(v) for v in rec.registered_views]),
                           np.array([truth[Path(v.path).name] for v in rec.registered_views]))
        assert np.median(err) < 0.25, err



def test_auto_affine_retries_partial_small_rescue_capture(monkeypatch):
    """A 14/20 first pass must get the wide-angle retry on a small capture."""
    from types import SimpleNamespace

    sfm = IncrementalSfM(affine="auto", rescue=True)
    first = SimpleNamespace(views=[object() for _ in range(20)],
                            registered_views=[object() for _ in range(14)], log=[])
    second = SimpleNamespace(views=[object() for _ in range(20)],
                             registered_views=[object() for _ in range(19)], log=[])
    attempts = []

    def fake_run(paths):
        attempts.append(len(paths))
        return (first, second)[len(attempts) - 1]

    monkeypatch.setattr(sfm, "_run", fake_run)
    monkeypatch.setattr(sfm, "_retry_plan", lambda paths, rec: (set(), set(), set()))

    result = sfm._run_sets([f"photo_{i:02d}.jpg" for i in range(20)])

    assert attempts == [20, 20]
    assert result is second
    assert any("retried with wide-angle features" in line for line in result.log)
