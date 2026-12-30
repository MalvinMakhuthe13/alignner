"""Dense-cloud seeding: saved normals, even thinning to a budget, and the video and Brush paths."""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import dense as D, splat_seed as S, splat_make as M  # noqa: E402

# hw_adapt (CPU/GPU preset tiers) was superseded by hw_tier and is no longer shipped. The tests
# of its Brush auto-limits run only where it is still present; everything else here runs always.
try:
    from src import hw_adapt as A  # type: ignore[attr-defined]  # noqa: E402
except ImportError:
    A = None
needs_hw_adapt = pytest.mark.skipif(A is None, reason="src/hw_adapt.py (superseded by hw_tier) is not shipped")

FAKE = str(Path(__file__).with_name("fake_brush.py"))


def plane(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    P = np.c_[rng.uniform(-1, 1, (n, 2)), np.full(n, 5.0)].astype(np.float32)
    C = rng.integers(0, 255, (n, 3)).astype(np.uint8)
    return P, C


def cloud(P, C, N=None):
    return D.DenseCloud(points=P, colors=C, support=np.ones(len(P), np.int32), pairs_used=1, normals=N)


@pytest.fixture
def export(tmp_path):
    """A tiny COLMAP text export: four cameras looking at a plane."""
    root = tmp_path / "colmap"
    sp = root / "sparse" / "0"
    sp.mkdir(parents=True)
    (root / "images").mkdir()
    (sp / "cameras.txt").write_text("1 PINHOLE 96 72 100 100 48 36\n")
    lines = []
    for i in range(4):
        cv2.imwrite(str(root / "images" / f"{i}.png"), np.full((72, 96, 3), (60, 120, 200), np.uint8))
        lines.append(f"{i + 1} 1 0 0 0 {0.1 * i - 0.15} 0 0 1 {i}.png\n10 10 -1")
    (sp / "images.txt").write_text("\n".join(lines) + "\n")
    (sp / "points3D.txt").write_text("1 0 0 5 10 20 30 0.5\n")
    P, C = plane()
    D.write_ply(str(root / "dense_points.ply"), cloud(P, C))
    return root


# ── PLY
def test_ply_normals_round_trip(tmp_path):
    P, C = plane(500)
    N = np.random.default_rng(1).normal(size=(500, 3)).astype(np.float32)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    f = str(tmp_path / "a.ply")
    D.write_ply(f, cloud(P, C, N))
    head = Path(f).read_bytes().split(b"end_header")[0]
    assert all(f"property float n{a}".encode() in head for a in "xyz")
    P2, C2, N2 = M.read_point_ply_full(f)
    assert np.array_equal(P2, P) and np.array_equal(C2, C) and np.allclose(N2, N)
    P3, C3 = M.read_point_ply(f)
    assert np.array_equal(P3, P) and np.array_equal(C3, C)


def test_ply_computes_normals_and_old_layout_still_loads(tmp_path):
    P, C = plane(500)
    f = str(tmp_path / "a.ply")
    c = cloud(P, C)
    D.write_ply(f, c)
    N = M.read_point_ply_full(f)[2]
    assert np.all(np.abs(N[:, 2]) > 0.99) and c.normals is not None
    D.write_ply(f, cloud(P, C), normals=False)
    P2, C2, N2 = M.read_point_ply_full(f)
    assert N2 is None and np.array_equal(P2, P) and np.array_equal(C2, C)
    D.write_ply(f, cloud(P[:5], C[:5]))                       # too few for normals
    assert M.read_point_ply_full(f)[2] is None


def test_thinned_cloud_borrows_normals():
    P, C = plane(3000)
    tilt = np.tile(np.array([[0.6, 0, -0.8]], np.float32), (3000, 1))
    N = D.cloud_normals(P[::3], source=cloud(P, C, tilt))
    assert np.allclose(N, tilt[0], atol=1e-5)


# ── using normals
def test_saved_normals_orient_discs(export):
    from scipy.spatial.transform import Rotation
    P, C = plane()
    tilt = np.tile([0.6, 0.0, -0.8], (len(P), 1)).astype(np.float32)
    tilt[:10] = 0                                             # unknown ones are worked out
    D.write_ply(str(export / "dense_points.ply"), cloud(P, C, tilt))
    sp, info = M.splats_from_export(str(export), hold_out=False, clean=False, surroundings=False)
    assert info["normals"] == "saved"
    axis = Rotation.from_quat(sp["rot"][:, [1, 2, 3, 0]]).as_matrix()[:, :, 2]
    assert np.mean(np.abs(axis @ tilt[20]) > 0.99) > 0.98
    assert np.isfinite(sp["rot"]).all()
    sp, info = M.splats_from_export(str(export), hold_out=False, clean=False, surroundings=False, use_normals=False)
    assert "normals" not in info and np.all(np.abs(sp["normal"][:, 2]) > 0.99)


def test_normals_reach_points3d(export):
    P, C = plane(2000)
    (export / "dense_points.ply").unlink()
    D.write_ply(str(export / "brush_points.ply"), cloud(P, C, np.tile([[0.6, 0, -0.8]], (2000, 1))))
    (export / "sparse" / "0" / "points3D.txt").write_text(
        "".join(f"{i + 1} {p[0]} {p[1]} {p[2]} 9 9 9 1.0\n" for i, p in enumerate(P)))
    sp, info = M.splats_from_export(str(export), hold_out=False, clean=False, surroundings=False)
    assert info["source"] == "points3D" and info["normals"] == "saved"
    assert np.allclose(np.abs(sp["normal"][:, 0]), 0.6, atol=1e-3)


# ── budget and coverage
@pytest.mark.parametrize("budget", [100, 777, 5000])
def test_thinning_respects_budget(budget):
    P, _ = plane(20000)
    i = S.even_indices(P, budget)
    assert len(i) == budget == len(set(i.tolist()))
    assert len(S.even_indices(P, 50000)) == 20000


def test_thinning_keeps_coverage_even():
    rng = np.random.default_rng(0)
    even = rng.uniform(0, 10, (6000, 2))
    clump = rng.uniform(0, 2, (30000, 2))                     # one crowded corner
    P = np.c_[np.r_[even, clump], np.zeros(36000)]
    Q = P[S.even_indices(P, 2000)]
    grid = np.histogram2d(Q[:, 0], Q[:, 1], bins=10, range=[[0, 10], [0, 10]])[0]
    assert grid.min() > 0
    assert (Q[:, :2] < 2).all(1).mean() < 0.15                # random sampling would keep ~84% there
    assert grid.std() / grid.mean() < 0.5


def test_thinning_survives_duplicates_and_strays():
    P, _ = plane(3000)
    P[0] = 1e6
    assert len(S.even_indices(P, 500)) == 500
    assert len(S.even_indices(np.zeros((300, 3)), 100)) == 100


def test_export_pipeline_stays_in_budget(export):
    # what a 2-thread / 16 GB PC is given: a 1500-splat budget, 80% of it for the seed cloud
    sp, info = M.splats_from_export(str(export), hold_out=False, clean=False, surroundings=False,
                                    polish_steps=4, polish_width=96, polish_crop=0, max_growth=1.6,
                                    splat_budget=1500, sh_degree=0, threads=2, seed_share=0.8)
    assert info["points"] == 4000 and info["seed_points"] == 1200 and 0 < len(sp["xyz"]) <= 1500
    assert "f_rest" not in sp
    both = S.cap_with_background(sp, 800, 600)
    assert len(both["xyz"]) == 600 and both["scale"].mean() > sp["scale"].mean()


def test_guard_stops_polish_early(export):
    scene = M.load_colmap(str(export))
    scene.xyz, scene.rgb, scene.normals = M.read_point_ply_full(str(export / "dense_points.ply"))
    sp = M.make_splats(scene, [0, 1])
    from src.splat_polish import polish
    calls = []
    out = polish(scene, sp, [0, 1], steps=40, width=64, guard=lambda s: calls.append(s) or "memory")
    assert len(calls) == 11 and len(out["xyz"]) > 0


# ── Brush and video
@needs_hw_adapt
@pytest.mark.skipif(os.name == "nt", reason="the stand-in Brush is a script with a #! line")
def test_brush_gets_auto_limits_and_seed(export, tmp_path, monkeypatch):
    from src import brush_job, brush_run, pc_guard
    monkeypatch.setattr(brush_run, "BRUSH_DIR", tmp_path / "home")
    monkeypatch.setattr(pc_guard, "read_card", lambda *a, **k: None)
    monkeypatch.setattr(A.hw_detect, "available_ram_gb", lambda: 32.0)
    monkeypatch.setenv("ALIGNNER_HW_PRESETS", str(A.TABLE))
    rec = tmp_path / "rec.json"
    monkeypatch.setenv("FAKE_BRUSH_RECORD", str(rec))
    cfg = A.choose({"threads": 8, "ram_gb": 16, "ram_avail_gb": 12, "gpus": []}, A.load_table(A.TABLE),
                   tier="dgpu_entry", override={"steps": 1000})
    job = brush_job.BrushJob("seedtest", str(export), str(tmp_path / "run"),
                             {"exe": FAKE, "steps": 1000, "max_resolution": cfg["resolution"], "hold_out": False,
                              "grow": False, "auto": cfg, "seed": True})
    job._run()
    assert job.error is None, job.error
    r = json.loads(rec.read_text())
    a = r["args"]
    assert a[a.index("--max-splats") + 1] == str(cfg["splat_budget"])
    assert a[a.index("--sh-degree") + 1] == str(cfg["sh_degree"])
    assert a[a.index("--max-resolution") + 1] == str(cfg["resolution"])
    assert (tmp_path / "run" / "data" / "start.ply").exists()
    import shutil
    shutil.rmtree(Path(A.ROOT) / "static" / "live" / "seedtest", ignore_errors=True)


@needs_hw_adapt
def test_brush_retries_lighter_after_oom(monkeypatch):
    from src import brush_job, brush_run
    monkeypatch.setattr(A.hw_detect, "available_ram_gb", lambda: 32.0)
    monkeypatch.setenv("ALIGNNER_HW_PRESETS", str(A.TABLE))
    cfg = A.choose({"threads": 8, "ram_gb": 32, "ram_avail_gb": 24}, A.load_table(A.TABLE), tier="dgpu_mainstream")
    seen = []

    def fake(e, r, **kw):
        seen.append(kw)
        if len(seen) == 1:
            raise brush_run.BrushError("Brush stopped before finishing (exit code 1).\nOut of memory")
        return "done"
    monkeypatch.setattr(brush_run, "train", fake)
    notes = []
    assert brush_job.train_adapted("e", "r", {"steps": 5000}, cfg, notes) == "done"
    assert seen[1]["max_splats"] < seen[0]["max_splats"] and seen[1]["steps"] == 5000 and notes


def _video_job(tmp_path, monkeypatch, densify):
    from src import sfm, video_splat as VS
    P, C = plane(2000)
    rec = SimpleNamespace(views=[SimpleNamespace(path="a.jpg")], points=[], registered_views=[],
                          stats=lambda: {"registered": 5})
    monkeypatch.setattr(VS, "extract_video_frames", lambda *a, **k: SimpleNamespace(
        paths=list("abcde"), boxes={}, info={}, frames_in_video=5, skipped_blurry=0))
    monkeypatch.setattr(sfm, "IncrementalSfM", type("F", (), {
        "__init__": lambda s, **k: None, "run": lambda s, p: rec, "_shot_of": staticmethod(lambda p: None)}))
    got = {}

    def export_colmap(r, out, extra_points=None, color_correction=None):
        Path(out).mkdir(parents=True)
        got["extra"] = extra_points
        return {}
    monkeypatch.setattr(sfm, "export_colmap", export_colmap)
    monkeypatch.setattr(D, "densify", densify)
    real = D.brush_cloud

    def bc(r, dense=None, target=0):
        got["dense"] = dense
        return real(r, dense if dense is not None else cloud(P, C), target=target)
    monkeypatch.setattr(D, "brush_cloud", bc)
    job = VS.VideoSplatJob("v", "v.mp4", str(tmp_path / "w"),
                           {"export": {"brush_points": 1000, "even_colour": False}, "brush": None})
    job._run()
    assert job.error is None, job.error
    return job, got, Path(job.result["out_dir"])


def test_video_path_uses_dense_cloud(tmp_path, monkeypatch):
    c = cloud(*plane(3000))
    job, got, out = _video_job(tmp_path, monkeypatch, lambda rec, **k: c)
    assert got["dense"] is c and job.result["export_info"]["brush"]["dense_used"] == 3000
    for f in ("dense_points.ply", "brush_points.ply"):
        assert M.read_point_ply_full(str(out / f))[2] is not None


def test_video_path_falls_back_without_dense(tmp_path, monkeypatch):
    def fail(rec, **k):
        raise ValueError("no texture")
    job, got, out = _video_job(tmp_path, monkeypatch, fail)
    assert got["dense"] is None and "no texture" in job.result["export_info"]["dense_note"]
