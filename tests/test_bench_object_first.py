"""End-to-end benchmark for object-first multi-session reconstruction."""
from pathlib import Path

from src import bench


def test_object_first_bench_runs_cutouts_then_sfm(tmp_path, monkeypatch):
    images = tmp_path / "photos"
    images.mkdir()
    originals = []
    for name in ("day1_01.jpg", "day1_02.jpg", "day2_01.jpg"):
        path = images / name
        path.write_bytes(b"photo")
        originals.append(str(path))
    calls = {}

    class FakeResult:
        paths = [str(tmp_path / "cutouts" / "a.png"), str(tmp_path / "cutouts" / "b.png")]
        cutout_of = {}
        setups = {originals[0]: "day1", originals[1]: "day1", originals[2]: "day2"}
        seeds = [originals[0], originals[2]]
        missing = [originals[2]]
        how = "test masks"
        masks = {}
        diagnostics = []

        def summary(self):
            return "Object cut out of 2/3 photos from 2 setups"

    def fake_object_first(paths, out_dir, **kwargs):
        calls["object_first"] = (list(paths), kwargs)
        return FakeResult()

    class FakeRec:
        def stats(self):
            return {"registered": 2, "mean_reprojection_error_px": 0.8, "points": 1234}

    class FakeSfM:
        def __init__(self, **kwargs):
            calls["sfm_options"] = kwargs

        def run(self, paths):
            calls["sfm_paths"] = list(paths)
            return FakeRec()

    def fake_export(rec, out):
        Path(out).mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr("src.object_first.object_first", fake_object_first)
    monkeypatch.setattr("src.reconstruction_advisor.diagnose", lambda rec: {
        "diagnosis": "well_supported", "evidence_gap": "no_obvious_gap", "confidence": 90.0,
        "angular_coverage": 0.9, "pose_outliers": 0, "components": 1,
        "next_photo_direction": None, "recommendations": [],
        "image_quality": {"inspected": 3, "poor": 0, "poor_fraction": 0.0, "poor_images": []},
    })
    monkeypatch.setattr("src.sfm.IncrementalSfM", FakeSfM)
    monkeypatch.setattr("src.sfm.export_colmap", fake_export)
    work = tmp_path / "run"
    work.mkdir()

    result = bench.run_object_first(
        {"images": "photos", "use_3d": True}, tmp_path, work, None, lambda *_: None
    )
    assert calls["object_first"][1]["use_3d"] is True
    assert calls["sfm_paths"] == FakeResult.paths
    assert result["setups"] == 2
    assert result["cutouts"] == 2
    assert result["failed_cutouts"] == 1
    assert result["registration_rate"] == 1.0
    assert result["reprojection_px"] == 0.8
    assert result["mask_iou"] is None
    assert result["reconstruction"]["registered"] == 2
    assert result["reconstruction"]["poor_images"] == 0
    assert result["exports"]["colmap"] is False
    assert result["advisor"]["diagnosis"] == "well_supported"
