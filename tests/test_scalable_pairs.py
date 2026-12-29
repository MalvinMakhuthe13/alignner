import numpy as np
import pytest

from src.disk_store import DiskStore
from src.pair_select import LookAlikes, PairChooser, components, exif_meta, global_vectors, key
from src.scale_plan import ScalePlan, make_plan
from src.sfm import IncrementalSfM


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ("SCALABLE", "SCALE_FROM", "FEATURE_CAP", "DISK_FEATURES", "CLUSTERS", "RAM_GB"):
        monkeypatch.delenv("ALIGNNER_" + k, raising=False)


def test_small_sets_keep_the_classic_route():
    assert make_plan(24) is None and make_plan(99) is None
    assert make_plan(120, exhaustive_limit=150) is None
    assert make_plan(500, scalable=False) is None
    assert make_plan(20, scalable=True) is not None
    assert IncrementalSfM()._scale_plan(30) is None


def test_plan_adapts_to_the_pc():
    i5 = make_plan(1000, cores=4, ram=(16, 10))
    big = make_plan(1000, cores=16, ram=(64, 50))
    small = make_plan(1000, cores=2, ram=(4, 2))
    assert i5.disk and i5.feature_cap == 8000
    assert make_plan(1000, max_features=24000, cores=4, ram=(16, 10)).feature_cap == 0
    assert small.ba_obs < i5.ba_obs <= big.ba_obs
    assert small.index_bytes < i5.index_bytes and small.cluster_workers <= i5.cluster_workers
    assert make_plan(1000, feature_cap=0, cores=4, ram=(16, 10)).feature_cap == 0
    assert make_plan(1000, feature_cap=3000, cores=4, ram=(16, 10)).feature_cap == 3000
    assert not make_plan(1000, disk_features=False, cores=4, ram=(16, 10)).disk


def _world(n=60, per=150, seed=0):
    """Descriptors of a walk: photo i sees a window of a long strip of points."""
    rng = np.random.default_rng(seed)
    pts = rng.random((n * 20 + per, 128)).astype(np.float32) ** 4
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    return [pts[i * 20:i * 20 + per] for i in range(n)]


def _plan(n):
    return ScalePlan(n=n, cores=4, ram_total=16, ram_free=10)


def test_retrieval_finds_neighbours_and_order():
    d = _world()
    look = LookAlikes(global_vectors(d, words=32))
    assert np.mean([abs(i - look.nb[i, 0]) <= 2 for i in range(60)]) > 0.9
    ch = PairChooser(look, _plan(60))
    assert ch.ordered
    pairs = ch.first()
    assert len(pairs) < 12 * 60 and all((i, i + 1) in pairs for i in range(59))

    perm = np.random.default_rng(1).permutation(60)
    look2 = LookAlikes(global_vectors([d[i] for i in perm], words=32))
    ch2 = PairChooser(look2, _plan(60))
    assert not ch2.ordered
    pairs2 = ch2.first()
    assert np.mean([abs(int(perm[i]) - int(perm[j])) <= 8 for i, j in pairs2]) > 0.8


def test_exif_time_restores_order_and_gps_adds_pairs():
    d = _world()
    perm = np.random.default_rng(1).permutation(60)
    look = LookAlikes(global_vectors([d[i] for i in perm], words=32))
    ch = PairChooser(look, _plan(60), meta=[(float(p), None) for p in perm])
    assert ch.ordered and [int(perm[i]) for i in ch.order] == list(range(60))
    # two photos far apart on the walk but at the same place
    meta = [(None, (10.0 + i * 0.01, 20.0)) for i in range(60)]
    a, b = int(np.argmin(perm)), int(np.argmax(perm))
    meta[b] = (None, (meta[a][1][0] + 1e-6, 20.0))
    assert key(a, b) in PairChooser(look, _plan(60), meta=meta).first()


def test_exif_meta_reads_time_and_gps(tmp_path):
    from PIL import Image
    p = tmp_path / "a.jpg"
    im = Image.new("RGB", (16, 16))
    ex = Image.Exif()
    ex[0x0132] = "2026:01:02 03:04:05"
    ex.get_ifd(0x8825).update({1: "S", 2: (26.0, 12.0, 0.0), 3: "E", 4: (28.0, 3.0, 0.0)})
    im.save(p, exif=ex)
    when, where = exif_meta(str(p))
    assert when is not None
    assert where == pytest.approx((-26.2, 28.05))
    assert exif_meta(str(tmp_path / "missing.jpg")) == (None, None)


def test_weak_photos_and_split_groups_get_more_candidates():
    look = LookAlikes(global_vectors(_world(), words=32))
    ch = PairChooser(look, _plan(60))
    first = set(ch.first())
    links = {p: 100 for p in first if (p[1] < 30 or p[0] >= 30) and 10 not in p}
    more = ch.more(links)
    assert more and not (set(more) & first)
    assert any(10 in p for p in more)
    assert any(i < 30 <= j for i, j in more)
    assert ch.more({p: 100 for p in first}) == []
    assert len(set(components(4, [(0, 1), (2, 3)]).tolist())) == 2


def test_disk_store_round_trip(tmp_path):
    s = DiskStore(root=str(tmp_path), chunk=1000)
    arrs = [np.random.default_rng(i).integers(0, 255, (5 + i, 128), dtype=np.uint8) for i in range(6)]
    got = [s.put(a) for a in arrs]
    big = np.arange(5000, dtype=np.int64).reshape(-1, 2)
    g = s.put(big)
    del s
    assert all(np.array_equal(a, b) and b.dtype == a.dtype for a, b in zip(arrs, got))
    assert np.array_equal(g, big) and not g.flags.writeable


def test_disk_store_falls_back_to_ram(tmp_path, monkeypatch):
    s = DiskStore(root=str(tmp_path))

    def full(n):
        raise OSError("no space")
    monkeypatch.setattr(s, "_grow", full)
    a = np.ones((4, 4))
    assert s.put(a) is a


def test_guidance_goes_to_weak_pairs_and_each_photos_best():
    from src.pair_select import needs_guidance
    links = {(i, j): 500 + i + j for i in range(10) for j in range(i + 1, 10)}
    links[(0, 1)] = 40
    links[(9, 10)] = 600
    got = set(needs_guidance(links, [2000] * 11))
    assert (0, 1) in got and (9, 10) in got and (8, 9) in got
    assert (2, 3) not in got and len(got) < len(links) / 2
