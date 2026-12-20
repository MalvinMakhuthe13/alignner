"""The wide-angle retry only redoes the photos the first try left out (and their
neighbours): the others keep their features, and the retry starts where the first did."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sfm import IncrementalSfM, TwoViewGeometry, View  # noqa: E402


def _feat(n=60):
    rng = np.random.default_rng(n)
    return dict(w=100, h=80, pts=rng.random((n, 2)) * 80, desc=rng.random((n, 128)).astype(np.float32),
                colors=np.zeros((n, 3), np.uint8), known=None)


def test_retry_plan_picks_left_out_photos_and_neighbours():
    paths = [f"p{i}.jpg" for i in range(10)]
    s = IncrementalSfM()
    s._features_of = {p: _feat() for p in paths}
    s._features_of["p9.jpg"] = "skipped p9.jpg: only 3 features"
    placed = [p for p in paths if p not in ("p6.jpg", "p8.jpg", "p9.jpg")]
    first = SimpleNamespace(registered_views=[SimpleNamespace(path=p) for p in placed])
    wide, keep, start = s._retry_plan(paths, first)
    assert wide == {"p5.jpg", "p6.jpg", "p7.jpg", "p8.jpg", "p9.jpg"}
    assert set(keep) == {f"p{i}.jpg" for i in range(5)}
    assert start == set(placed)


def test_retry_plan_redoes_everything_without_a_first_try():
    s = IncrementalSfM()
    s._features_of = {"a.jpg": _feat()}
    assert s._retry_plan(["a.jpg"], None) == (None, None, None)
    nothing = SimpleNamespace(registered_views=[])
    assert s._retry_plan(["a.jpg"], nothing) == (None, None, None)


def test_extract_reuses_kept_features_and_widens_only_the_rest(monkeypatch):
    paths = [f"p{i}.jpg" for i in range(4)]
    asked = {}

    def fake_features(self, path, wide=None):
        asked[path] = wide
        return _feat()

    monkeypatch.setattr(IncrementalSfM, "_features_one", fake_features)
    s = IncrementalSfM()
    s.affine = True
    kept = {"p0.jpg": _feat(70), "p1.jpg": _feat(71)}
    s._reuse_features, s._wide_only = kept, {"p2.jpg", "p3.jpg"}
    cams, views = s.extract(paths)
    assert asked == {"p2.jpg": True, "p3.jpg": True}            # the kept two weren't read again
    assert views[0].descriptors is kept["p0.jpg"]["desc"]
    assert len(views) == 4


def test_spread_budget_follows_each_photos_setting():
    import cv2
    s = IncrementalSfM(max_features=1000)
    rng = np.random.default_rng(1)
    kps = [cv2.KeyPoint(float(x), float(y), 3, 0, float(r)) for x, y, r in rng.random((5000, 3)) * [400, 300, 1]]
    desc = np.zeros((5000, 128), np.float32)
    assert len(s._spread(kps, desc, 400, 300, wide=False)[0]) == 1000
    assert len(s._spread(kps, desc, 400, 300, wide=True)[0]) == 2000


def test_start_pair_comes_from_photos_already_placed(monkeypatch):
    import src.sfm as sfm_mod
    # photos 0-1 were placed by the first try; 2-3 are a side group with a stronger pair
    views = [View(id=i, path=f"p{i}.jpg", camera_id=1, keypoints=np.full((40, 2), float(i)),
                  descriptors=np.zeros((40, 128), np.float32), colors=np.zeros((40, 3), np.uint8))
             for i in range(4)]
    m = np.c_[np.arange(40), np.arange(40)]
    side = TwoViewGeometry(2, 3, m, 900, 0.1, None, None)
    main = TwoViewGeometry(0, 1, m, 100, 0.1, None, None)
    cams = {1: sfm_mod.Camera(id=1, width=100, height=80, f=100.0, cx=50, cy=40)}
    looked = []

    class Stop(Exception):
        pass

    def first_look(cam, px):
        looked.append(float(px[0, 0]))
        raise Stop
    monkeypatch.setattr(sfm_mod, "undistort_points", first_look)

    def first_pair(start_in):
        looked.clear()
        s = IncrementalSfM()
        s._start_in = start_in
        try:
            s.initialize(cams, views, [side, main], [])
        except Stop:
            pass
        return looked[0]
    assert first_pair(None) == 2.0                       # normally the strongest pair goes first
    assert first_pair({"p0.jpg", "p1.jpg"}) == 0.0        # the retry starts among the placed photos
