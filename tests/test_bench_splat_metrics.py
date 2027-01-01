"""Splat benchmarks retain full held-out quality, coverage and per-view diagnostics."""
from pathlib import Path

import numpy as np
import pytest

from src import bench, sfm, splat_make, splat_eval


@pytest.mark.parametrize("held_out_available", [0, 2])
def test_photo_benchmark_preserves_metrics_only_with_genuine_held_out_views(tmp_path, monkeypatch, held_out_available):
    images = tmp_path / "photos"
    images.mkdir()
    for i in range(16):
        (images / f"view_{i:02d}.jpg").write_bytes(b"not decoded by the fake pipeline")

    class FakeRec:
        registered_views = [object() for _ in range(16)]

        def stats(self):
            return {"registered": 16, "points": 5000, "mean_reprojection_error_px": 0.7,
                    "mean_track_length": 3.0}

    class FakeSfM:
        def __init__(self, **kwargs):
            pass

        def run(self, paths):
            assert len(paths) == 16
            return FakeRec()

    def fake_export(rec, folder):
        model = Path(folder) / "sparse" / "0"
        model.mkdir(parents=True, exist_ok=True)
        for name in ("cameras.bin", "images.bin", "points3D.bin"):
            (model / name).write_bytes(b"fake")
        return {"components": 1}

    def fake_splats(folder, **kwargs):
        return {"xyz": [[0, 0, 0]]}, {"train": 16 - held_out_available, "test": held_out_available}

    def fake_write(path, splats):
        Path(path).write_bytes(b"ply")

    def fake_load(folder):
        class Scene:
            names = ["a.jpg"] * 16
            R = [np.eye(3)] * 16
        return Scene()

    def fake_load_splats(path):
        return {"xyz": np.zeros((1, 3)), "scale": np.ones((1, 3)),
                "rot": np.ones((1, 4)), "alpha": np.ones(1), "sh": np.zeros((1, 1, 3))}

    def fake_score(scene, paths, **kwargs):
        return {"alignner": {
            "psnr": 23.4, "psnr_min": 17.8, "psnr_covered": 26.1,
            "ssim": 0.79, "ssim_min": 0.61, "coverage": 0.93,
            "splats": 12345, "views": held_out_available,
            "per_view": ([{"image": "view_00.jpg", "psnr": 17.8, "coverage": 0.93},
                          {"image": "view_08.jpg", "psnr": 19.0, "coverage": 0.91}]
                         if held_out_available >= 2 else []),
        }}

    monkeypatch.setattr(sfm, "IncrementalSfM", FakeSfM)
    monkeypatch.setattr(sfm, "export_colmap", fake_export)
    monkeypatch.setattr("src.reconstruction_advisor.diagnose", lambda rec: {
        "diagnosis": "well_supported", "evidence_gap": "no_obvious_gap", "confidence": 90.0,
        "angular_coverage": 0.9, "pose_outliers": 0, "components": 1,
        "next_photo_direction": None, "recommendations": [],
        "image_quality": {"inspected": 16, "poor": 0, "poor_fraction": 0.0, "poor_images": []},
    })
    monkeypatch.setattr(splat_make, "splats_from_export", fake_splats)
    monkeypatch.setattr(splat_make, "write_splat_ply", fake_write)
    monkeypatch.setattr(splat_make, "load_colmap", fake_load)
    monkeypatch.setattr(splat_eval, "load_splats", fake_load_splats)
    monkeypatch.setattr(splat_eval, "score", fake_score)
    monkeypatch.setattr(bench, "_camera_picture", lambda *args, **kwargs: None)

    work = tmp_path / "run"
    work.mkdir()
    result = bench.run_photos(
        {"name": "sample", "images": "photos", "splats": {"polish": 0, "dense": false}},
        tmp_path, work, None, lambda *_: None,
    )
    assert result["exports"]["colmap"] is True
    assert result["exports"]["gaussian_ply"] is True
    assert result["exports"]["verified_round_trip"] is True
    if held_out_available >= 2:
        assert result["splats"]["coverage"] == 0.93
        assert result["splats"]["psnr_min"] == 17.8
        assert result["splats"]["ssim_min"] == 0.61
        assert result["splats_per_view"][0]["image"] == "view_00.jpg"
    else:
        assert "splats" not in result
        assert "genuinely held-out" in result["splats_error"]
    assert "report" not in result["exports"]  # added by the complete bench runner
