"""End-to-end benchmark for object-first multi-session reconstruction."""
import json
from pathlib import Path

import numpy as np

from src import bench
from src.quality_gate import evaluate_evidence
from src.splat_measure import ScaleRecord


def test_object_first_bench_runs_cutouts_sfm_and_held_out_splats(tmp_path, monkeypatch):
    images = tmp_path / "photos"
    images.mkdir()
    originals = []
    for i in range(16):
        path = images / f"photo_{i:02d}.jpg"
        path.write_bytes(b"photo")
        originals.append(str(path))
    calls = {}

    cutout_paths = [str(tmp_path / "cutouts" / f"cutout_{i:02d}.png") for i in range(16)]
    cutout_map = {original: cutout for original, cutout in zip(originals, cutout_paths)}
    setup_map = {original: ("day1" if i < 8 else "day2") for i, original in enumerate(originals)}

    class FakeResult:
        paths = cutout_paths
        cutout_of = cutout_map
        setups = setup_map
        seeds = [originals[0], originals[8]]
        missing = []
        how = "test masks"
        masks = {}
        diagnostics = []

        def summary(self):
            return "Object cut out of 16/16 photos from 2 setups"

    def fake_object_first(paths, out_dir, **kwargs):
        calls["object_first"] = (list(paths), kwargs)
        return FakeResult()

    class FakeRec:
        views = []
        registered_views = [object() for _ in range(16)]

        def stats(self):
            return {"registered": 16, "mean_reprojection_error_px": 0.8,
                    "mean_track_length": 3.2, "points": 1234}

    class FakeSfM:
        def __init__(self, **kwargs):
            calls["sfm_options"] = kwargs

        def run(self, paths):
            calls["sfm_paths"] = list(paths)
            return FakeRec()

    def fake_export(rec, out):
        sparse = Path(out) / "sparse" / "0"
        sparse.mkdir(parents=True, exist_ok=True)
        for name in ("cameras.bin", "images.bin", "points3D.bin"):
            (sparse / name).write_bytes(b"fixture")
        return {"components": 1}

    class FakeScene:
        names = [f"cutout_{i:02d}.png" for i in range(16)]
        R = [np.eye(3) for _ in range(16)]
        t = [np.zeros(3) for _ in range(16)]
        xyz = np.zeros((1, 3))
        rgb = np.zeros((1, 3))

    def fake_splats(*args, **kwargs):
        calls["splats"] = True
        return {"xyz": np.zeros((3, 3))}, {"source": "fixture", "train": 14, "test": 2}

    def fake_write_splat(path, splats):
        Path(path).write_bytes(b"fixture")

    def fake_load_splats(path):
        return {"xyz": np.zeros((3, 3)), "scale": np.ones((3, 3)),
                "rot": np.ones((3, 4)), "alpha": np.ones(3), "sh": np.ones((3, 16))}

    def fake_score(*args, **kwargs):
        return {"alignner": {"psnr": 24.0, "psnr_min": 21.0, "psnr_covered": 25.0,
                             "ssim": 0.82, "ssim_min": 0.74, "coverage": 0.9,
                             "splats": 3, "views": 2, "per_view": []}}

    monkeypatch.setattr("src.object_first.object_first", fake_object_first)
    monkeypatch.setattr("src.reconstruction_advisor.diagnose", lambda rec: {
        "diagnosis": "well_supported", "evidence_gap": "no_obvious_gap", "confidence": 90.0,
        "angular_coverage": 0.9, "pose_outliers": 0, "components": 1,
        "next_photo_direction": None, "recommendations": [],
        "image_quality": {"inspected": 16, "poor": 0, "poor_fraction": 0.0, "poor_images": []},
    })
    monkeypatch.setattr("src.reconstruction_advisor.inspect_input_images", lambda paths: {
        "inspected": len(paths), "poor": 0, "poor_fraction": 0.0, "poor_images": [],
    })
    monkeypatch.setattr("src.sfm.IncrementalSfM", FakeSfM)
    monkeypatch.setattr("src.sfm.export_colmap", fake_export)
    monkeypatch.setattr("src.splat_make.load_colmap", lambda path: FakeScene())
    monkeypatch.setattr("src.splat_make.splats_from_export", fake_splats)
    monkeypatch.setattr("src.splat_make.write_splat_ply", fake_write_splat)
    monkeypatch.setattr("src.splat_eval.load_splats", fake_load_splats)
    monkeypatch.setattr("src.splat_eval.score", fake_score)
    monkeypatch.setattr("src.bench._camera_picture", lambda *args, **kwargs: None)

    work = tmp_path / "run"
    work.mkdir()
    (tmp_path / "scale.json").write_text(json.dumps(
        ScaleRecord(scaled=True, source="sheet", uncertainty_rel=0.018).as_dict()
    ))

    result = bench.run_object_first(
        {"images": "photos", "use_3d": True, "splats": {"polish": 0, "width": 240},
         "scale_record": "scale.json", "advanced": {"underside_coverage": 0.85}},
        tmp_path, work, None, lambda *_: None
    )

    assert calls["object_first"][0] == originals
    assert calls["object_first"][1]["use_3d"] is True
    assert calls["sfm_paths"] == FakeResult.paths
    assert result["photos"] == 16
    assert result["reconstruction"]["photos"] == 16
    assert result["setups"] == 2
    assert result["cutouts"] == 16
    assert result["failed_cutouts"] == 0
    assert result["registration_rate"] == 1.0
    assert result["reprojection_px"] == 0.8
    assert result["mask_iou"] is None
    assert result["reconstruction"]["registered"] == 16
    assert result["reconstruction"]["poor_images"] == 0
    assert result["exports"]["colmap"] is True
    assert result["exports"]["gaussian_ply"] is True
    assert result["exports"]["verified_round_trip"] is True
    assert result["splats"]["held_out"] == 2
    assert result["advanced"] == {
        "session_count": 2, "scale_uncertainty": 0.018,
        "held_out_views": 2, "underside_coverage": 0.85,
    }
    assert evaluate_evidence({"advanced": result["advanced"]})["checks"][6]["status"] == "pass"
    assert calls["splats"] is True
    assert result["advisor"]["diagnosis"] == "well_supported"
