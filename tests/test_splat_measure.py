"""Scale math, units, measurements, snapping, uncertainty, persistence and export round-trip."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import hw_tier as H  # noqa: E402
from src import pick_index as PI  # noqa: E402
from src import splat_measure as SM  # noqa: E402
from src.dense import DenseCloud, write_ply  # noqa: E402
from src.sfm import Camera, Reconstruction, Track, View  # noqa: E402
from src.splat_clean import read_splat_ply, write_splat_ply  # noqa: E402


def _plane(n=40, z=0.0, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    xs = np.linspace(-1, 1, n)
    xx, yy = np.meshgrid(xs, xs)
    P = np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, z)])
    if noise:
        P = P + rng.normal(0, noise, P.shape)
    N = np.tile([0.0, 0.0, 1.0], (len(P), 1))
    return P, N


def test_unit_conversion_round_trip():
    assert SM.to_metres(10, "cm") == pytest.approx(0.1)
    assert SM.from_metres(0.0254, "in") == pytest.approx(1.0)
    assert SM.convert_length(1, "ft", "in") == pytest.approx(12.0)
    assert SM.convert_length(1000, "mm", "m") == pytest.approx(1.0)
    with pytest.raises(ValueError, match="Unknown unit"):
        SM.unit_metres("furlong")


def test_distance_polyline_height_angle_area_bbox():
    a, b, c = [0, 0, 0], [3, 0, 0], [3, 4, 0]
    assert SM.distance(a, b) == pytest.approx(3)
    assert SM.polyline_length([a, b, c]) == pytest.approx(7)
    assert SM.height_diff([0, 0, 0], [0, 0, 2.5], "z") == pytest.approx(2.5)
    assert SM.height_diff([0, 1, 0], [0, 4, 0], "y") == pytest.approx(3)
    assert SM.angle_deg([1, 0, 0], [0, 0, 0], [0, 1, 0]) == pytest.approx(90)
    square = [[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]]
    assert SM.polygon_area(square) == pytest.approx(4)
    assert SM.bbox_dims(square) == pytest.approx((2, 2, 0))
    ob = SM.oriented_bbox(square, "z")
    assert ob["length"] == pytest.approx(2) and ob["width"] == pytest.approx(2) and ob["height"] == pytest.approx(0)


def test_unscaled_banner_and_format():
    s = SM.ScaleRecord()
    assert "no real-world scale" in s.banner()
    assert SM.format_length(1.5, s, "cm").endswith(" u")
    s2 = SM.ScaleRecord(scaled=True, metres_per_unit=1.0, source="two_point")
    assert SM.format_length(0.12, s2, "cm") == "12.00 cm"
    assert "cm²" in SM.format_area(0.0001, s2, "cm")


def test_measure_points_reports_uncertainty():
    scale = SM.ScaleRecord(scaled=True, metres_per_unit=1.0, uncertainty_rel=0.01, source="two_point")
    item = SM.measure_points("distance", [[0, 0, 0], [1, 0, 0]], scale, pick_sigmas=[0.002, 0.002])
    assert item.value == pytest.approx(1)
    assert item.uncertainty == pytest.approx(np.sqrt(0.002 ** 2 + 0.002 ** 2 + 0.01 ** 2), rel=1e-6)
    ang = SM.measure_points("angle", [[1, 0, 0], [0, 0, 0], [0, 1, 0]], scale, pick_sigmas=[0.01, 0.01, 0.01])
    assert ang.value == pytest.approx(90) and ang.unit_kind == "angle"


def test_snap_ray_hits_plane_and_uses_normal():
    P, N = _plane(30)
    idx = PI.build_index(P, N, source="dense", budget=10_000, cache=False)
    hit = idx.snap_ray([0.1, -0.05, 2.0], [0.0, 0.0, -1.0], snap_px=20, focal=600)
    assert hit is not None
    assert hit.xyz[2] == pytest.approx(0.0, abs=0.03)
    assert hit.source == "dense"
    assert hit.uncertainty() < 0.2


def test_snap_prefers_front_surface():
    front, Nf = _plane(20, z=0.0)
    back, Nb = _plane(20, z=-1.0)
    P = np.vstack([front, back])
    N = np.vstack([Nf, Nb])
    idx = PI.build_index(P, N, budget=10_000, cache=False)
    hit = idx.snap_ray([0, 0, 2], [0, 0, -1], snap_px=30, focal=500)
    assert hit is not None and hit.xyz[2] == pytest.approx(0.0, abs=0.05)


def test_snap_misses_empty_space():
    P, N = _plane(12)
    idx = PI.build_index(P, N, budget=1000, cache=False)
    # ray far to the side, looking away
    hit = idx.snap_ray([50, 50, 2], [0, 0, -1], snap_px=4, focal=800)
    assert hit is None


def test_index_thins_to_budget_and_caches():
    P, N = _plane(50)
    PI.clear_cache()
    a = PI.build_index(P, N, budget=200, cache=True)
    b = PI.build_index(P, N, budget=200, cache=True)
    assert a is b and len(a) <= 200
    c = PI.build_index(P, N, budget=200, cache=False)
    assert c is not a and len(c) <= 200


def test_local_spread_grows_with_noise():
    P0, N0 = _plane(25, noise=0.0)
    P1, N1 = _plane(25, noise=0.02, seed=1)
    i0 = PI.build_index(P0, N0, budget=5000, cache=False)
    i1 = PI.build_index(P1, N1, budget=5000, cache=False)
    s0, _ = i0.local_spread([0, 0, 0])
    s1, _ = i1.local_spread([0, 0, 0])
    assert s1 > s0


def test_cpu_mid_pick_budget_from_table():
    """i5-7500 + HD 630 is hw_tier igpu; it keeps the old cpu_mid 80 000-point budget."""
    hd630 = H.Hardware([H.adapter("Intel(R) HD Graphics 630", "Intel", 0.125)], 15.9, 10.0, 4,
                       100.0, "C:/Temp", "I5-7500")
    cfg = PI.pick_settings(hd630)
    assert H.choose_tier(hd630) == "igpu"
    assert cfg["hw_tier"] == "igpu"
    assert cfg["pick_points"] == 80000
    assert cfg["pick_snap_px"] == 14
    assert PI.pick_budget(cfg=cfg) == 80000

    low = H.Hardware([H.adapter("Microsoft Basic Render Driver", "Microsoft", 0)], 8.0, 4.0, 2,
                     100.0, "C:/Temp", "LOW-PC")
    low_cfg = PI.pick_settings(low)
    assert H.choose_tier(low) == "cpu"
    assert low_cfg["tier"] == "cpu_low"
    assert low_cfg["pick_points"] == 40000
    assert low_cfg["pick_snap_px"] == 16

    mid_cpu = H.Hardware([], 16.0, 10.0, 8, 100.0, "C:/Temp", "MID-CPU")
    mid_cfg = PI.pick_settings(mid_cpu)
    assert H.choose_tier(mid_cpu) == "cpu"
    assert mid_cfg["pick_points"] == 80000

    high = H.Hardware([H.adapter("NVIDIA GeForce RTX 4070", "NVIDIA", 11.99)], 32.0, 20.0, 16,
                      100.0, "C:/Temp", "HIGH-PC")
    high_cfg = PI.pick_settings(high)
    assert H.choose_tier(high) == "high"
    assert high_cfg["pick_points"] == 300000
    assert high_cfg["pick_snap_px"] == 10


def _tiny_rec():
    rec = Reconstruction(cameras={0: Camera(0, 640, 480, 500.0, 320.0, 240.0)}, views=[], tracks=[])
    v = View(0, "a.jpg", 0, np.zeros((0, 2)), np.zeros((0, 128)), np.zeros((0, 3), np.uint8),
             rvec=np.zeros(3), tvec=np.array([0.0, 0.0, 2.0]))
    rec.views = [v]
    rec.tracks = [Track(obs={}, xyz=np.array([0.0, 0.0, 0.0]))]
    return rec


def test_two_point_scale_changes_model_and_dense():
    rec = _tiny_rec()
    dense = DenseCloud(points=np.array([[0, 0, 0], [2, 0, 0]], np.float32),
                       colors=np.zeros((2, 3), np.uint8), support=np.ones(2, np.int32), pairs_used=1,
                       normals=np.array([[0, 0, 1], [0, 0, 1]], np.float32))
    factor, record = SM.apply_two_point_scale(rec, [0, 0, 0], [2, 0, 0], 50, "cm", dense=dense,
                                              pick_sigmas=[0.01, 0.01], known_uncertainty=0.001)
    assert factor == pytest.approx(0.25)          # 2 model units → 0.5 m
    assert rec.tracks[0].xyz[0] == pytest.approx(0)
    assert dense.points[1, 0] == pytest.approx(0.5)
    assert record.scaled and record.source == "two_point" and record.metres_per_unit == 1.0
    assert record.uncertainty_rel > 0


def test_scale_persistence_and_export_round_trip(tmp_path):
    rec = SM.ScaleRecord(scaled=True, metres_per_unit=1.0, source="sheet", uncertainty_rel=0.003,
                         up_axis="z", note="sheet")
    SM.save_scale(tmp_path, rec)
    back = SM.load_scale(tmp_path)
    assert back.scaled and back.source == "sheet" and back.up_axis == "z"
    item = SM.measure_points("distance", [[0, 0, 0], [0.1, 0, 0]], back)
    SM.write_export_sidecars(tmp_path, back, [item])
    scale2, items = SM.load_measurements(tmp_path)
    assert scale2.source == "sheet" and len(items) == 1
    csv_ = SM.measurements_csv(items, scale2, "cm")
    assert "distance" in csv_ and "cm" in csv_
    js = json.loads(SM.measurements_json(items, scale2, "mm"))
    assert js["measurements"][0]["display"]


def test_scale_splat_and_point_ply_round_trip(tmp_path):
    P = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], np.float32)
    C = np.array([[10, 20, 30], [1, 2, 3]], np.uint8)
    N = np.array([[0, 0, 1], [0, 1, 0]], np.float32)
    cloud = DenseCloud(points=P, colors=C, support=np.ones(2, np.int32), pairs_used=1, normals=N)
    ply = tmp_path / "dense_points.ply"
    write_ply(str(ply), cloud, normals=True)
    SM.scale_xyz_ply(ply, 2.0)
    from src.splat_make import read_point_ply_full
    P2, _, N2 = read_point_ply_full(str(ply))
    assert P2[0] == pytest.approx([2, 4, 6])
    assert N2[0] == pytest.approx([0, 0, 1], abs=1e-5)

    n = 4
    props = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
             "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    head = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"] + \
           [f"property float {p}" for p in props] + ["end_header"]
    data = np.zeros(n, dtype=[(p, "<f4") for p in props])
    data["x"], data["y"], data["z"] = 1.0, 0.5, -0.25
    data["scale_0"] = data["scale_1"] = data["scale_2"] = np.log(0.1)
    data["rot_0"] = 1.0
    sp = tmp_path / "a.ply"
    write_splat_ply(str(sp), data, head)
    SM.scale_splat_ply(sp, 3.0)
    out, _ = read_splat_ply(str(sp))
    assert out["x"][0] == pytest.approx(3.0)
    assert np.exp(out["scale_0"][0]) == pytest.approx(0.3, rel=1e-5)


def test_saved_measurements_scale_with_model():
    scale = SM.ScaleRecord(scaled=True, metres_per_unit=1.0)
    item = SM.measure_points("distance", [[0, 0, 0], [2, 0, 0]], scale).as_dict()
    area = SM.measure_points("area", [[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]], scale).as_dict()
    out = SM.scale_saved_measurements([item, area], 0.5)
    assert out[0]["value"] == pytest.approx(1.0)
    assert out[1]["value"] == pytest.approx(1.0)     # 4 * 0.5²
    assert out[0]["points"][1][0] == pytest.approx(1.0)


def test_sheet_and_gps_records_mark_metres():
    sh = SM.scale_from_sheet_result(1.5)
    assert sh.scaled and sh.up_axis == "z" and sh.uncertainty_m == pytest.approx(0.0015)
    g = SM.scale_from_gps(0.4, 20.0)
    assert g.source == "gps" and g.uncertainty_rel == pytest.approx(0.02)
