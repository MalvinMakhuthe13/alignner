"""Evidence-based, non-destructive acceptance checks for Alignner's six workstreams.

Export interoperability is checked across the workstreams. This evaluates Alignner's
creation pipeline only; it never edits, cleans, repairs or rewrites a reconstruction or
Gaussian splat. Missing evidence remains unknown.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, Optional


@dataclass(frozen=True)
class Check:
    pillar: str
    status: str
    summary: str
    measurements: Dict[str, Any]


def _number(data: dict, key: str) -> Optional[float]:
    value = data.get(key)
    if value is None or isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if value == value and abs(value) != float("inf") else None


def _section(evidence: dict, key: str) -> dict:
    value = evidence.get(key)
    return value if isinstance(value, dict) else {}


def _numeric_issues(data: dict, keys: Iterable[str]) -> list[str]:
    return [f"{key} must be a finite number" for key in keys
            if key in data and data[key] is not None and _number(data, key) is None]


def _integer(data: dict, key: str) -> Optional[int]:
    value = _number(data, key)
    if value is None or not value.is_integer():
        return None
    return int(value)


def _count_issues(data: dict, keys: Iterable[str]) -> list[str]:
    issues = []
    for key in keys:
        if key not in data or data[key] is None:
            continue
        value = _integer(data, key)
        if value is None:
            issues.append(f"{key} must be a non-negative integer")
        elif value < 0:
            issues.append(f"{key} cannot be negative")
    return issues


def _check(pillar: str, measurements: dict, failures: Iterable[str],
           warnings: Iterable[str], passed: str, required: Iterable[str] = ()) -> Check:
    failures, warnings = list(failures), list(warnings)
    if failures:
        return Check(pillar, "fail", "; ".join(failures), measurements)
    missing = sorted(set(required) - set(measurements))
    if not measurements:
        return Check(pillar, "unknown", "No evidence supplied; this pillar was not measured.", {})
    if missing:
        notes = warnings + ["Missing required evidence: " + ", ".join(missing)]
        return Check(pillar, "unknown", "; ".join(notes), measurements)
    if warnings:
        return Check(pillar, "warn", "; ".join(warnings), measurements)
    return Check(pillar, "pass", passed, measurements)


def evaluate_evidence(evidence: dict) -> dict:
    """Evaluate six Alignner workstreams plus cross-cutting export evidence.

    Sections: reconstruction, splat, object_centric, live_capture, performance,
    exports and advanced. Thresholds are conservative guardrails, not competitor claims.
    """
    e = evidence if isinstance(evidence, dict) else {}
    checks = []

    # 1. Camera registration and geometric consistency.
    r = _section(e, "reconstruction")
    photos, registered = _number(r, "photos"), _number(r, "registered")
    reproj, tracks = _number(r, "reprojection_px"), _number(r, "mean_track_length")
    angular, confidence, pose_outliers = (_number(r, k) for k in ("angular_coverage", "confidence", "pose_outliers"))
    poor_images, inspected_images = (_number(r, k) for k in ("poor_images", "input_images_inspected"))
    poor_fraction = _number(r, "poor_image_fraction")
    rate = registered / photos if photos is not None and photos > 0 and registered is not None else None
    rm = {k: v for k, v in {
        "photos": photos, "registered": registered, "registration_rate": rate,
        "reprojection_px": reproj, "mean_track_length": tracks,
        "angular_coverage": angular, "confidence": confidence, "pose_outliers": pose_outliers,
        "poor_images": poor_images, "input_images_inspected": inspected_images,
        "poor_image_fraction": poor_fraction,
        "evidence_gap": r.get("evidence_gap"), "components": r.get("components"),
    }.items() if v is not None}
    rf, rw = ([] if "reconstruction" not in e or isinstance(e.get("reconstruction"), dict) else ["reconstruction evidence must be an object"]), []
    rf += _numeric_issues(r, ("photos", "registered", "reprojection_px", "mean_track_length",
                               "angular_coverage", "confidence", "pose_outliers", "poor_images",
                               "input_images_inspected", "poor_image_fraction"))
    rf += _count_issues(r, ("photos", "registered", "components", "pose_outliers",
                            "poor_images", "input_images_inspected"))
    if photos is not None and photos <= 0:
        rf.append("photos must be greater than zero")
    if registered is not None and photos is not None and registered > photos:
        rf.append("registered photo count exceeds the input count")
    if reproj is not None and reproj < 0:
        rf.append("reprojection error cannot be negative")
    if tracks is not None and tracks < 0:
        rf.append("mean track length cannot be negative")
    if rate is not None and rate < 0.90:
        rf.append("fewer than 90% of input photos registered")
    elif rate is not None and rate < 0.98:
        rw.append("some input photos remain unregistered; inspect per-photo rejection reasons")
    if reproj is not None and reproj > 2.0:
        rf.append("mean reprojection error exceeds 2 px")
    elif reproj is not None and reproj > 1.0:
        rw.append("reprojection error is elevated; inspect residuals and camera geometry")
    if tracks is not None and tracks < 2.0:
        rw.append("short average tracks may indicate weak multi-view support")
    components = _number(r, "components")
    if components is not None and components > 1:
        rw.append("multiple disconnected reconstruction components remain; inspect or capture bridging views")
    if angular is not None and not 0 <= angular <= 1:
        rf.append("angular coverage must be between 0 and 1")
    elif angular is not None and angular < 0.50:
        rw.append("camera coverage is incomplete; capture additional overlapping viewing directions")
    if confidence is not None and not 0 <= confidence <= 100:
        rf.append("reconstruction evidence confidence must be between 0 and 100")
    elif confidence is not None and confidence < 50:
        rw.append("reconstruction evidence confidence is low; do not treat the result as fully validated")
    if pose_outliers is not None and pose_outliers > 0:
        rw.append("camera-pose or track outliers were detected; inspect flagged views before export")
    if poor_images is not None and inspected_images is not None and poor_images > inspected_images:
        rf.append("poor image count exceeds the number of inspected source images")
    if poor_fraction is not None and not 0 <= poor_fraction <= 1:
        rf.append("poor image fraction must be between 0 and 1")
    elif poor_fraction is not None and poor_fraction >= 0.20:
        rw.append("source-photo quality is weak; retake or exclude blurry, dark or overexposed inputs")
    checks.append(_check("reconstruction", rm, rf, rw,
        "Registration and geometric residual checks are within the default guardrails.",
        ("registration_rate", "reprojection_px", "mean_track_length", "components",
         "angular_coverage", "confidence", "pose_outliers", "poor_images",
         "input_images_inspected", "poor_image_fraction")))

    # 2. Gaussian-splat render quality on held-out views.
    s = _section(e, "splat") or _section(e, "splats")
    psnr, ssim, cov = (_number(s, k) for k in ("psnr", "ssim", "coverage"))
    psnr_min, ssim_min = (_number(s, k) for k in ("psnr_min", "ssim_min"))
    psnr_covered = _number(s, "psnr_covered")
    views, count = _number(s, "held_out_views"), _number(s, "count")
    if views is None:
        views = _number(s, "held_out")
    sm = {k: v for k, v in {
        "psnr_db": psnr, "psnr_min_db": psnr_min, "psnr_covered_db": psnr_covered,
        "ssim": ssim, "ssim_min": ssim_min, "coverage": cov,
        "held_out_views": views, "count": count,
    }.items() if v is not None}
    sf = ([] if "splat" not in e or isinstance(e.get("splat"), dict) else ["splat evidence must be an object"])
    sf += _numeric_issues(s, ("psnr", "psnr_min", "psnr_covered", "ssim", "ssim_min", "coverage", "held_out_views", "held_out", "count"))
    sw = []
    sf += _count_issues(s, ("held_out_views", "held_out", "count"))
    if views is not None and views < 2:
        sf.append("at least two held-out views are required")
    for key, value in (("PSNR", psnr), ("minimum PSNR", psnr_min), ("covered-region PSNR", psnr_covered)):
        if value is not None and value < 0:
            sf.append(f"{key} cannot be negative for normalized image values")
    if count is not None and count <= 0:
        sf.append("splat count must be greater than zero")
    if ssim is not None and not 0 <= ssim <= 1:
        sf.append("SSIM must be between 0 and 1")
    if ssim_min is not None and not 0 <= ssim_min <= 1:
        sf.append("minimum per-view SSIM must be between 0 and 1")
    if psnr_min is not None and psnr is not None and psnr_min > psnr:
        sf.append("minimum per-view PSNR cannot exceed mean PSNR")
    if ssim_min is not None and ssim is not None and ssim_min > ssim:
        sf.append("minimum per-view SSIM cannot exceed mean SSIM")
    if cov is not None and not 0 <= cov <= 1:
        sf.append("splat coverage must be between 0 and 1")
    if cov is not None and 0 <= cov < 0.50:
        sw.append("rendered pixel coverage is below 50%; inspect framing and holes before judging object completeness")
    if psnr is not None and psnr < 18:
        sw.append("mean held-out PSNR is below 18 dB; inspect renders and capture coverage")
    if psnr_min is not None and psnr_min < 15:
        sw.append("worst held-out view is below 15 dB; inspect view-specific failures")
    if ssim is not None and 0 <= ssim < 0.60:
        sw.append("mean held-out SSIM is below 0.60")
    if ssim_min is not None and 0 <= ssim_min < 0.45:
        sw.append("worst held-out view SSIM is below 0.45")
    checks.append(_check("splat_quality", sm, sf, sw,
        "Held-out splat quality and image coverage meet the default checks.",
        ("psnr_db", "psnr_min_db", "ssim", "ssim_min", "coverage", "held_out_views")))

    # 3. Multi-setup object extraction and registration.
    o = _section(e, "object_centric")
    if not o and "setups" in e and "cutouts" in e:
        o = e
    source_photos, setups, cutouts, failed = (_number(o, k) for k in ("photos", "setups", "cutouts", "failed_cutouts"))
    rate_o, mask_iou = (_number(o, k) for k in ("registration_rate", "mask_iou"))
    om = {k: v for k, v in {
        "photos": source_photos, "setups": setups, "cutouts": cutouts, "failed_cutouts": failed,
        "registration_rate": rate_o, "mask_iou": mask_iou,
    }.items() if v is not None}
    of = ([] if "object_centric" not in e or isinstance(e.get("object_centric"), dict) else ["object_centric evidence must be an object"])
    of += _numeric_issues(o, ("photos", "setups", "cutouts", "failed_cutouts", "registration_rate", "mask_iou"))
    ow = []
    of += _count_issues(o, ("photos", "setups", "cutouts", "failed_cutouts"))
    if setups is not None and setups <= 0:
        of.append("at least one setup is required")
    if cutouts is not None and cutouts <= 0:
        of.append("at least one object cut-out is required")
    if source_photos is not None and cutouts is not None and failed is not None:
        accounted = cutouts + failed
        if accounted > source_photos:
            of.append("generated and failed cut-outs exceed the source-photo count")
        elif accounted < source_photos:
            ow.append("some source photos are not accounted for by generated or failed cut-outs")
    if rate_o is not None and not 0 <= rate_o <= 1:
        of.append("object-centric registration rate must be between 0 and 1")
    if setups is not None and setups > 1 and rate_o is not None and 0 <= rate_o < 0.90:
        of.append("multi-setup object registration is below 90%")
    if mask_iou is not None and not 0 <= mask_iou <= 1:
        of.append("object-mask IoU must be between 0 and 1")
    if mask_iou is not None and 0 <= mask_iou < 0.75:
        ow.append("object-mask overlap is below 0.75; review masks before alignment")
    if failed is not None and failed > 0:
        ow.append("some photos did not produce object cut-outs; inspect the missing-photo list")
    checks.append(_check("object_centric_alignment", om, of, ow,
        "Object-centric evidence is within the default checks.",
        ("photos", "setups", "cutouts", "failed_cutouts", "registration_rate", "mask_iou")))

    # 4. Live capture quality and successful solve.
    l = _section(e, "live_capture")
    if not l and any(key in e for key in ("capture_score", "solve_ok", "capture_quality_rate")):
        l = e
    score = _number(l, "capture_score")
    if score is None:
        score = _number(l, "score")
    live_photos, placed, live_cov, quality_rate = (_number(l, k) for k in ("photos", "placed", "coverage", "capture_quality_rate"))
    lm = {k: v for k, v in {
        "capture_score": score, "photos": live_photos, "placed": placed, "coverage": live_cov,
        "capture_quality_rate": quality_rate,
        "solve_ok": l.get("solve_ok"),
    }.items() if v is not None}
    lf = ([] if "live_capture" not in e or isinstance(e.get("live_capture"), dict) else ["live_capture evidence must be an object"])
    lf += _numeric_issues(l, ("score", "capture_score", "photos", "placed", "coverage", "capture_quality_rate"))
    lf += _count_issues(l, ("score", "photos", "placed"))
    lw = []
    if "solve_ok" in l and not isinstance(l["solve_ok"], bool):
        lf.append("solve_ok must be a boolean")
    if l.get("solve_ok") is False:
        lf.append("live capture reconstruction solve failed")
    if score is not None and not 0 <= score <= 100:
        lf.append("live capture score must be between 0 and 100")
    if live_photos is not None and live_photos <= 0:
        lf.append("live capture photos must be greater than zero")
    if placed is not None and placed < 0:
        lf.append("placed camera count cannot be negative")
    if live_photos is not None and placed is not None and placed > live_photos:
        lf.append("placed camera count exceeds submitted photos")
    if live_photos is not None and live_photos > 0 and placed is not None and placed / live_photos < 0.90:
        lf.append("fewer than 90% of live-captured photos registered")
    if quality_rate is not None and not 0 <= quality_rate <= 1:
        lf.append("live capture quality rate must be between 0 and 1")
    if quality_rate is not None and 0 <= quality_rate < 0.80:
        lw.append("fewer than 80% of submitted photos passed capture-quality checks")
    if live_cov is not None and not 0 <= live_cov <= 1:
        lf.append("live capture coverage must be between 0 and 1")
    if score is not None and 0 <= score < 70:
        lw.append("live capture guidance reports incomplete coverage")
    if live_cov is not None and 0 <= live_cov < 0.80:
        lw.append("live capture angular coverage is below 80%")
    checks.append(_check("live_capture", lm, lf, lw,
        "Live-capture registration and coverage checks are within the default guardrails.",
        ("capture_score", "photos", "placed", "coverage", "solve_ok", "capture_quality_rate")))

    # 5. Runtime and process memory budget.
    p = _section(e, "performance")
    if not p and any(key in e for key in ("elapsed_seconds", "peak_ram_gb", "ram_budget_gb", "peak_vram_gb", "vram_budget_gb")):
        p = e
    elapsed, peak, budget, peak_vram, vram_budget = (
        _number(p, k) for k in ("elapsed_seconds", "peak_ram_gb", "ram_budget_gb", "peak_vram_gb", "vram_budget_gb"))
    pm = {k: v for k, v in {
        "elapsed_seconds": elapsed, "peak_ram_gb": peak, "ram_budget_gb": budget,
        "peak_vram_gb": peak_vram, "vram_budget_gb": vram_budget,
    }.items() if v is not None}
    pf = ([] if "performance" not in e or isinstance(e.get("performance"), dict) else ["performance evidence must be an object"])
    pf += _numeric_issues(p, ("elapsed_seconds", "peak_ram_gb", "ram_budget_gb", "peak_vram_gb", "vram_budget_gb"))
    pw = []
    if peak is not None and peak <= 0:
        pf.append("peak RAM measurement must be greater than zero")
    if budget is not None and budget <= 0:
        pf.append("RAM budget must be greater than zero")
    if peak is not None and budget is not None and peak > budget:
        pf.append("measured peak RAM exceeds the declared run budget")
    if peak_vram is not None and peak_vram <= 0:
        pf.append("peak VRAM measurement must be greater than zero")
    if vram_budget is not None and vram_budget <= 0:
        pf.append("VRAM budget must be greater than zero")
    if peak_vram is not None and vram_budget is not None and peak_vram > vram_budget:
        pf.append("measured peak VRAM exceeds the declared device budget")
    if elapsed is not None and elapsed < 0:
        pf.append("elapsed time cannot be negative")
    checks.append(_check("performance", pm, pf, pw,
        "Measured resource use is inside the declared budget.",
        ("elapsed_seconds", "peak_ram_gb", "ram_budget_gb")))

    # 6. Creation export and round-trip evidence. Strings such as "false" are not booleans.
    x = _section(e, "exports")
    export_keys = ("colmap", "gaussian_ply", "report", "verified_round_trip")
    xm = {k: x[k] for k in export_keys if k in x}
    xf, xw = [], []
    if "exports" in e and not isinstance(e.get("exports"), dict):
        xf.append("exports evidence must be an object")
    for key in export_keys:
        if key in x and not isinstance(x[key], bool):
            xf.append(f"{key} must be a boolean measurement")
        elif key in x and x[key] is False:
            xf.append(f"{key} is missing, invalid or failed round-trip validation")
    checks.append(_check("export_interoperability", xm, xf, xw,
        "Requested creation exports are present and round-trip checks passed.", export_keys))

    # 7. Advanced capture and held-out validation evidence.
    a = _section(e, "advanced")
    advanced_keys = ("scale_uncertainty", "session_count", "underside_coverage", "held_out_views")
    am = {k: a[k] for k in advanced_keys if k in a}
    af = ([] if "advanced" not in e or isinstance(e.get("advanced"), dict) else ["advanced evidence must be an object"])
    af += _numeric_issues(a, ("scale_uncertainty", "session_count", "underside_coverage", "held_out_views"))
    af += _count_issues(a, ("session_count", "held_out_views"))
    aw = []
    uncertainty = _number(a, "scale_uncertainty")
    sessions = _integer(a, "session_count")
    underside = _number(a, "underside_coverage")
    held_out = _integer(a, "held_out_views")
    if uncertainty is not None and uncertainty < 0:
        af.append("scale uncertainty cannot be negative")
    elif uncertainty is not None and uncertainty > 1.0:
        af.append("scale uncertainty cannot exceed 100%")
    elif uncertainty == 0:
        aw.append("scale uncertainty is zero; provide a measured uncertainty instead of assuming perfect scale")
    elif uncertainty is not None and uncertainty > 0.05:
        aw.append("multi-session scale uncertainty exceeds 5%; review scale consistency before accepting fusion")
    if sessions is not None and sessions < 2:
        aw.append("multi-session reconstruction requires at least two measured capture sessions")
    if underside is not None and not 0 <= underside <= 1:
        af.append("underside coverage must be between 0 and 1")
    elif underside is not None and underside < 0.50:
        aw.append("underside coverage is below 50%; capture and validate the underside where the object requires it")
    if held_out is not None and held_out < 2:
        aw.append("at least two held-out views are required to validate advanced reconstruction")
    checks.append(_check("advanced_reconstruction", am, af, aw,
        "Advanced reconstruction has measured multi-session count, scale consistency, underside coverage and held-out views.",
        advanced_keys))

    statuses = [check.status for check in checks]
    overall = ("fail" if "fail" in statuses else
               "incomplete" if "unknown" in statuses else
               "warn" if "warn" in statuses else "pass")
    return {
        "schema_version": 1,
        "scope": "reconstruction_and_3d_creation_only",
        "overall": overall,
        "checks": [asdict(check) for check in checks],
        "notes": [
            "Unknown means evidence was not supplied; it is not a pass.",
            "Thresholds are engineering guardrails, not a competitor ranking.",
            "This report does not modify source images, reconstructions, point clouds or splats.",
            "FUMOCA editing is intentionally outside this report and outside Alignner's creation scope.",
        ],
    }


def main(argv=None) -> int:
    """Evaluate a JSON evidence file and write a machine-readable quality report."""
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", help="JSON file containing measured pipeline evidence")
    parser.add_argument("--out", help="report path (default: quality_report.json)")
    args = parser.parse_args(argv)
    evidence_path = Path(args.evidence)
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    report = evaluate_evidence(evidence)
    out = Path(args.out) if args.out else evidence_path.with_name("quality_report.json")
    out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Alignner creation QA: {report['overall']} — {out}")
    return 1 if report["overall"] == "fail" else 2 if report["overall"] == "incomplete" else 0


if __name__ == "__main__":
    raise SystemExit(main())
