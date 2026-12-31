"""Six-workstream creation QA gate plus cross-cutting export checks."""
from src.quality_gate import evaluate_evidence


def test_empty_evidence_is_incomplete_not_a_false_pass():
    report = evaluate_evidence({})
    assert report["overall"] == "incomplete"
    assert len(report["checks"]) == 7
    assert all(c["status"] == "unknown" for c in report["checks"])
    assert report["scope"] == "reconstruction_and_3d_creation_only"


def test_complete_healthy_evidence_passes_all_workstreams_and_export_checks():
    evidence = {
        "reconstruction": {"photos": 100, "registered": 99, "reprojection_px": 0.7,
                           "mean_track_length": 3.2, "components": 1,
                           "angular_coverage": 0.85, "confidence": 90, "pose_outliers": 0,
                           "poor_images": 0, "input_images_inspected": 100, "poor_image_fraction": 0.0},
        "splat": {"psnr": 24.1, "psnr_min": 21.0, "psnr_covered": 25.4,
                 "ssim": 0.81, "ssim_min": 0.74, "coverage": 0.98,
                 "held_out_views": 12, "count": 250000},
        "object_centric": {"photos": 100, "setups": 3, "cutouts": 100, "failed_cutouts": 0,
                           "registration_rate": 0.98, "mask_iou": 0.91},
        "live_capture": {"score": 91, "photos": 80, "placed": 79, "coverage": 0.94,
                        "capture_quality_rate": 0.98, "solve_ok": True},
        "performance": {"elapsed_seconds": 420, "peak_ram_gb": 7.2, "ram_budget_gb": 8.0},
        "exports": {"colmap": True, "gaussian_ply": True, "report": True, "verified_round_trip": True},
        "advanced": {"scale_uncertainty": 0.01, "session_count": 3,
                     "underside_coverage": 0.9, "held_out_views": 12},
    }
    report = evaluate_evidence(evidence)
    assert report["overall"] == "pass"
    assert all(c["status"] == "pass" for c in report["checks"])


def test_failed_geometry_and_splat_coverage_are_not_hidden():
    report = evaluate_evidence({
        "reconstruction": {"photos": 20, "registered": 11, "reprojection_px": 3.5},
        "splat": {"psnr": 19, "psnr_min": 16, "ssim": 0.7, "ssim_min": 0.55,
                 "coverage": 0.2, "held_out_views": 3},
    })
    assert report["overall"] == "fail"
    assert report["checks"][0]["status"] == "fail"
    assert report["checks"][1]["status"] == "warn"


def test_missing_optional_metrics_remain_unknown_and_do_not_fake_scores():
    report = evaluate_evidence({"reconstruction": {"photos": 10, "registered": 10}})
    assert report["checks"][0]["status"] == "unknown"
    assert "reprojection_px" in report["checks"][0]["summary"]
    assert report["checks"][1]["status"] == "unknown"
    assert report["checks"][2]["status"] == "unknown"


def test_invalid_numbers_and_resource_budget_violation():
    report = evaluate_evidence({
        "performance": {"elapsed_seconds": "not-a-number", "peak_ram_gb": 9, "ram_budget_gb": 8},
        "advanced": {"scale_uncertainty": -0.1, "underside_coverage": 1.4},
    })
    assert report["checks"][4]["status"] == "fail"
    assert report["checks"][6]["status"] == "fail"

def test_quality_gate_cli_writes_json_report(tmp_path):
    import json
    from src.quality_gate import main

    evidence = tmp_path / "evidence.json"
    output = tmp_path / "quality.json"
    evidence.write_text(json.dumps({"reconstruction": {
        "photos": 10, "registered": 10, "reprojection_px": 0.5
    }}))
    assert main([str(evidence), "--out", str(output)]) == 2
    report = json.loads(output.read_text())
    assert report["overall"] == "incomplete"
    assert len(report["checks"]) == 7


def test_quality_gate_warns_when_reconstruction_components_remain_disconnected():
    report = evaluate_evidence({"reconstruction": {
        "photos": 20, "registered": 20, "reprojection_px": 0.6, "mean_track_length": 4.2,
        "components": 2, "angular_coverage": 0.8, "confidence": 90, "pose_outliers": 0,
        "poor_images": 0, "input_images_inspected": 20, "poor_image_fraction": 0.0}})
    check = next(x for x in report["checks"] if x["pillar"] == "reconstruction")
    assert check["status"] == "warn"
    assert "disconnected reconstruction components" in check["summary"]


def test_quality_gate_uses_reconstruction_advisor_evidence():
    report = evaluate_evidence({"reconstruction": {
        "photos": 20, "registered": 20, "reprojection_px": 0.6, "mean_track_length": 4.2,
        "angular_coverage": 0.33, "confidence": 42.0, "pose_outliers": 1,
        "components": 1, "poor_images": 0, "input_images_inspected": 20,
        "poor_image_fraction": 0.0, "evidence_gap": "visual_information_missing"}})
    check = next(x for x in report["checks"] if x["pillar"] == "reconstruction")
    assert check["status"] == "warn"
    assert check["measurements"]["angular_coverage"] == 0.33
    assert check["measurements"]["pose_outliers"] == 1


def test_quality_gate_rejects_out_of_range_image_metrics():
    report = evaluate_evidence({
        "splat": {"psnr": 20, "ssim": 1.2, "coverage": 1.1, "held_out_views": 4},
        "object_centric": {"photos": 5, "setups": 2, "cutouts": 5, "failed_cutouts": 0,
                           "registration_rate": 1.4, "mask_iou": 1.1},
    })
    assert report["checks"][1]["status"] == "fail"
    assert report["checks"][2]["status"] == "fail"


def test_unknown_pillar_cannot_be_hidden_by_a_warning_elsewhere():
    report = evaluate_evidence({
        "reconstruction": {"photos": 100, "registered": 95, "reprojection_px": 1.5,
                           "mean_track_length": 3.2, "components": 1, "angular_coverage": 0.8,
                           "confidence": 90, "pose_outliers": 0, "poor_images": 0,
                           "input_images_inspected": 100, "poor_image_fraction": 0.0},
    })
    assert report["checks"][0]["status"] == "warn"
    assert report["overall"] == "incomplete"


def test_quality_gate_rejects_string_booleans_and_impossible_counts():
    report = evaluate_evidence({
        "reconstruction": {"photos": 0, "registered": 4, "reprojection_px": -0.2},
        "exports": {"colmap": "false", "gaussian_ply": True, "report": True,
                    "verified_round_trip": True},
        "advanced": {"session_count": "three", "held_out_views": 2},
    })
    assert report["checks"][0]["status"] == "fail"
    assert report["checks"][5]["status"] == "fail"
    assert report["checks"][6]["status"] == "fail"


def test_live_capture_requires_a_successful_solve_measurement():
    report = evaluate_evidence({
        "live_capture": {"score": 90, "photos": 10, "placed": 10, "coverage": 0.95},
    })
    assert report["checks"][3]["status"] == "unknown"


def test_live_capture_failed_solve_is_a_failure():
    report = evaluate_evidence({
        "live_capture": {"score": 5, "photos": 10, "placed": 0, "coverage": 0,
                         "solve_ok": False},
    })
    assert report["checks"][3]["status"] == "fail"


def test_quality_gate_rejects_non_object_sections_without_crashing():
    report = evaluate_evidence({
        "reconstruction": ["not", "an", "object"],
        "splat": "not an object",
    })
    assert report["checks"][0]["status"] == "fail"
    assert report["checks"][1]["status"] == "fail"


def test_live_capture_low_quality_photo_rate_is_reported():
    report = evaluate_evidence({
        "live_capture": {"score": 85, "photos": 10, "placed": 10, "coverage": 0.95,
                         "capture_quality_rate": 0.5, "solve_ok": True},
    })
    assert report["checks"][3]["status"] == "warn"


def test_worst_view_quality_is_not_hidden_by_a_strong_average():
    report = evaluate_evidence({
        "splat": {"psnr": 24.0, "psnr_min": 11.0, "ssim": 0.82, "ssim_min": 0.32,
                  "coverage": 0.98, "held_out_views": 12},
    })
    assert report["checks"][1]["status"] == "warn"
    assert "worst held-out view" in report["checks"][1]["summary"]


def test_live_capture_counts_and_score_must_be_integers():
    report = evaluate_evidence({
        "live_capture": {"score": 90.5, "photos": 10.5, "placed": 10,
                         "coverage": 0.95, "capture_quality_rate": 1.0, "solve_ok": True},
    })
    assert report["checks"][3]["status"] == "fail"


def test_low_pixel_occupancy_is_a_warning_not_a_universal_splat_failure():
    report = evaluate_evidence({
        "splat": {"psnr": 24, "psnr_min": 20, "ssim": 0.8, "ssim_min": 0.7,
                  "coverage": 0.2, "held_out_views": 5},
    })
    assert report["checks"][1]["status"] == "warn"

def test_advanced_pillar_does_not_pass_when_capabilities_are_unavailable():
    report = evaluate_evidence({"advanced": {
        "scale_uncertainty": 0.02,
        "session_count": 1,
        "underside_coverage": 0.6,
        "held_out_views": 0,
    }})
    check = report["checks"][6]
    assert check["status"] == "warn"
    assert "at least two measured capture sessions" in check["summary"]
    assert "at least two held-out views" in check["summary"]


def test_advanced_pillar_remains_unknown_when_coverage_evidence_is_missing():
    report = evaluate_evidence({"advanced": {
        "scale_uncertainty": 0.02,
        "session_count": 2,
        "held_out_views": 2,
    }})
    check = report["checks"][6]
    assert check["status"] == "unknown"
    assert "underside_coverage" in check["summary"]
    assert "held_out_views" not in check["summary"]
    assert report["overall"] == "incomplete"



def test_advanced_pillar_warns_on_poor_measured_coverage_and_scale():
    report = evaluate_evidence({"advanced": {
        "scale_uncertainty": 0.12,
        "session_count": 3,
        "underside_coverage": 0.0,
        "held_out_views": 8,
    }})
    check = report["checks"][6]
    assert check["status"] == "warn"
    assert "scale uncertainty exceeds 5%" in check["summary"]
    assert "underside coverage is below 50%" in check["summary"]


def test_quality_gate_accepts_the_benchmarks_emitted_live_and_held_out_field_names():
    report = evaluate_evidence({
        "splat": {"psnr": 24.0, "psnr_min": 20.0, "ssim": 0.8, "ssim_min": 0.7,
                  "coverage": 0.95, "held_out": 4, "count": 1000},
        "live_capture": {"capture_score": 85, "photos": 10, "placed": 10,
                         "coverage": 0.9, "capture_quality_rate": 1.0, "solve_ok": True},
    })
    assert report["checks"][1]["status"] == "pass"
    assert report["checks"][1]["measurements"]["held_out_views"] == 4
    assert report["checks"][3]["status"] == "pass"
    assert report["checks"][3]["measurements"]["capture_score"] == 85


def test_quality_gate_consumes_raw_benchmark_result_shapes():
    photos = evaluate_evidence({
        "reconstruction": {"photos": 100, "registered": 100, "reprojection_px": 0.7,
                           "mean_track_length": 3.5, "components": 1,
                           "angular_coverage": 0.9, "confidence": 90, "pose_outliers": 0,
                           "poor_images": 0, "input_images_inspected": 100, "poor_image_fraction": 0.0},
        "splats": {"psnr": 24, "psnr_min": 20, "ssim": 0.8, "ssim_min": 0.7,
                   "coverage": 0.95, "held_out": 8, "count": 10000},
        "exports": {"colmap": True, "gaussian_ply": True, "report": True, "verified_round_trip": True},
        "elapsed_seconds": 20, "peak_ram_gb": 3.0, "ram_budget_gb": 4.0,
    })
    assert photos["checks"][1]["status"] == "pass"
    assert photos["checks"][4]["status"] == "pass"

    object_first = evaluate_evidence({
        "photos": 12, "setups": 2, "cutouts": 12, "failed_cutouts": 0,
        "registration_rate": 1.0, "mask_iou": 0.92,
        "elapsed_seconds": 30, "peak_ram_gb": 2.5, "ram_budget_gb": 4.0,
    })
    assert object_first["checks"][2]["status"] == "pass"
    assert object_first["checks"][4]["status"] == "pass"

    live = evaluate_evidence({
        "photos": 12, "placed": 12, "capture_score": 91, "coverage": 0.95,
        "capture_quality_rate": 1.0, "solve_ok": True,
        "elapsed_seconds": 40, "peak_ram_gb": 3.5, "ram_budget_gb": 4.0,
    })
    assert live["checks"][3]["status"] == "pass"
    assert live["checks"][4]["status"] == "pass"


def test_reconstruction_gate_warns_when_source_photo_quality_is_poor():
    report = evaluate_evidence({"reconstruction": {
        "photos": 12, "registered": 12, "reprojection_px": 0.7, "mean_track_length": 4.0,
        "angular_coverage": 0.95, "confidence": 90, "pose_outliers": 0, "components": 1,
        "poor_images": 3, "input_images_inspected": 12, "poor_image_fraction": 0.25,
    }})
    check = report["checks"][0]
    assert check["status"] == "warn"
    assert check["measurements"]["poor_image_fraction"] == 0.25
    assert "source-photo quality is weak" in check["summary"]


def test_reconstruction_gate_rejects_inconsistent_source_photo_quality_counts():
    report = evaluate_evidence({"reconstruction": {
        "photos": 12, "registered": 12, "poor_images": 13, "input_images_inspected": 12,
        "poor_image_fraction": 1.1,
    }})
    check = report["checks"][0]
    assert check["status"] == "fail"
    assert "poor image count exceeds" in check["summary"]
    assert "poor image fraction must be between 0 and 1" in check["summary"]


def test_object_first_failed_cutouts_are_counted_against_source_photos():
    report = evaluate_evidence({"object_centric": {
        "photos": 10, "setups": 2, "cutouts": 2, "failed_cutouts": 8,
        "registration_rate": 1.0, "mask_iou": 0.9,
    }})
    check = report["checks"][2]
    assert check["status"] == "warn"
    assert "some photos did not produce object cut-outs" in check["summary"]


def test_object_first_cutout_accounting_cannot_exceed_source_photos():
    report = evaluate_evidence({"object_centric": {
        "photos": 10, "setups": 2, "cutouts": 8, "failed_cutouts": 5,
        "registration_rate": 1.0, "mask_iou": 0.9,
    }})
    check = report["checks"][2]
    assert check["status"] == "fail"
    assert "generated and failed cut-outs exceed" in check["summary"]


def test_advanced_pillar_does_not_treat_zero_scale_uncertainty_as_perfect_measurement():
    report = evaluate_evidence({"advanced": {
        "scale_uncertainty": 0.0, "session_count": 2,
        "underside_coverage": 0.9, "held_out_views": 8,
    }})
    check = report["checks"][6]
    assert check["status"] == "warn"
    assert "scale uncertainty is zero" in check["summary"]



def test_reconstruction_cannot_pass_without_track_coverage_and_source_health_evidence():
    report = evaluate_evidence({"reconstruction": {
        "photos": 100, "registered": 100, "reprojection_px": 0.5,
    }})
    check = report["checks"][0]
    assert check["status"] == "unknown"
    for field in ("mean_track_length", "components", "angular_coverage",
                  "poor_images", "input_images_inspected", "poor_image_fraction"):
        assert field in check["summary"]


def test_performance_gate_rejects_gpu_vram_over_budget():
    report = evaluate_evidence({"performance": {
        "elapsed_seconds": 30, "peak_ram_gb": 4.0, "ram_budget_gb": 8.0,
        "peak_vram_gb": 5.5, "vram_budget_gb": 4.0,
    }})
    check = report["checks"][4]
    assert check["status"] == "fail"
    assert check["measurements"]["peak_vram_gb"] == 5.5
    assert "measured peak VRAM exceeds" in check["summary"]


def test_performance_gate_reads_gpu_vram_metrics_from_benchmark_root():
    report = evaluate_evidence({
        "elapsed_seconds": 30, "peak_ram_gb": 4.0, "ram_budget_gb": 8.0,
        "peak_vram_gb": 5.5, "vram_budget_gb": 4.0,
    })
    check = report["checks"][4]
    assert check["status"] == "fail"
    assert "measured peak VRAM exceeds" in check["summary"]
