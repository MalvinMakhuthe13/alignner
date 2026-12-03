"""Splat cleaner: spikes trimmed, haze and floaters removed, the surface kept."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.splat_clean import clean_file, read_splat_ply, write_splat_ply, clean_splats  # noqa: E402


def make_splats(rng):
    props = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"] + [f"f_rest_{i}" for i in range(45)] + \
            ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    groups = {}
    # a box surface drawn with flat discs
    n = 20000
    face = rng.integers(0, 5, n); u, v = rng.uniform(-1, 1, (2, n))
    P = np.zeros((n, 3))
    P[face == 0] = np.c_[u, v, np.ones(n)][face == 0]
    for k, (ax, sg) in enumerate(((0, 1), (0, -1), (1, 1), (1, -1)), start=1):
        q = np.zeros((n, 3)); q[:, ax] = sg; q[:, 1 - ax] = u; q[:, 2] = (v + 1) / 2
        P[face == k] = q[face == k]
    S = np.c_[np.full(n, 0.03), np.full(n, 0.025), np.full(n, 0.002)] * rng.uniform(0.7, 1.3, (n, 1))
    A = np.full(n, 0.9)
    groups["surface"] = (P, S, A)
    i = rng.choice(n, 300, replace=False)                       # needles on the surface
    groups["needle"] = (P[i] + 0.002, np.c_[np.full(300, 0.5), np.full(300, 0.02), np.full(300, 0.015)], np.full(300, 0.8))
    i = rng.choice(n, 100, replace=False)                       # blown-up halos
    groups["oversized"] = (P[i] + 0.002, np.full((100, 3), 0.4), np.full(100, 0.5))
    i = rng.choice(n, 500, replace=False)
    groups["faint"] = (P[i] + 0.003, np.full((500, 3), 0.01), np.full(500, 0.001))
    groups["floater"] = (rng.uniform(-3, 3, (200, 3)) + [0, 0, 4], np.full((200, 3), 0.02), np.full(200, 0.7))
    groups["cluster"] = (rng.normal([2.5, 2.5, 3.0], 0.01, (40, 3)), np.full((40, 3), 0.01), np.full(40, 0.8))
    rows, tags = [], []
    for name, (P, S, A) in groups.items():
        m = len(P)
        r = np.zeros(m, dtype=[(p, "<f4") for p in props])
        r["x"], r["y"], r["z"] = P.T
        r["opacity"] = np.log(A / (1 - A))
        r["scale_0"], r["scale_1"], r["scale_2"] = np.log(S).T
        r["rot_0"] = 1.0
        for j in range(45):
            r[f"f_rest_{j}"] = rng.normal(0, 0.1, m)
        r["f_dc_0"] = rng.normal(0, 1, m)
        rows.append(r); tags += [name] * m
    data = np.concatenate(rows)
    head = ["ply", "format binary_little_endian 1.0", f"element vertex {len(data)}"] + \
           [f"property float {p}" for p in props] + ["end_header"]
    return data, head, np.array(tags)


def test_clean_splats_removes_spikes_and_floaters(tmp_path):
    rng = np.random.default_rng(0)
    data, head, tags = make_splats(rng)
    data["f_dc_1"] = np.arange(len(data), dtype=np.float32)              # row id survives the round trip
    src, dst = tmp_path / "in.ply", tmp_path / "out.ply"
    write_splat_ply(str(src), data, head)
    rep = clean_file(str(src), str(dst), strength=60)
    print(rep.as_text())
    out, _ = read_splat_ply(str(dst))
    ids = out["f_dc_1"].astype(int)
    kept = np.zeros(len(data), bool); kept[ids] = True
    frac = lambda name: kept[tags == name].mean()
    assert frac("surface") > 0.99, "the real surface stays"
    assert frac("faint") == 0, "invisible haze goes"
    assert frac("floater") < 0.05 and frac("cluster") == 0, "floaters go"
    S = np.exp(np.stack([out["scale_0"], out["scale_1"], out["scale_2"]], 1))
    Ss = np.sort(S, 1)
    ratio = Ss[:, 2] / Ss[:, 1]
    assert ratio.max() <= 6.61, "no spikes left (strength 60 allows long ≤ 6.6 × middle axis)"
    # oversized halos shrunk to the neighbourhood's size
    assert Ss[:, 2].max() < 0.2
    # everything else untouched
    for p in ("f_rest_7", "f_rest_44", "rot_0", "opacity"):
        np.testing.assert_array_equal(out[p], data[p][ids])
    surf = (tags[ids] == "surface")
    np.testing.assert_allclose(out["scale_0"][surf], data["scale_0"][ids][surf], rtol=1e-6)


def test_strength_zero_changes_almost_nothing():
    rng = np.random.default_rng(1)
    data, _, tags = make_splats(rng)
    out, rep = clean_splats(data, strength=0, remove_floaters=False)
    assert rep.kept >= len(data) - (tags == "faint").sum()


def test_max_strength_still_keeps_the_surface():
    rng = np.random.default_rng(3)
    data, _, tags = make_splats(rng)
    data["f_dc_1"] = np.arange(len(data), dtype=np.float32)
    out, _ = clean_splats(data, strength=100)
    kept = np.zeros(len(data), bool); kept[out["f_dc_1"].astype(int)] = True
    assert kept[tags == "surface"].mean() > 0.995
    assert kept[tags == "floater"].mean() == 0 and kept[tags == "cluster"].mean() == 0
    S = np.sort(np.exp(np.stack([out["scale_0"], out["scale_1"], out["scale_2"]], 1)), 1)
    assert (S[:, 2] / S[:, 1]).max() <= 3.01            # strongest: long ≤ 3 × middle axis
