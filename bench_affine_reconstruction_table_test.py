import argparse
import json
import math
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np
from src.sfm import IncrementalSfM


ROOT = Path(__file__).resolve().parent
DATASET = Path(r"C:\Users\DellUser\Desktop\table_test\New folder\images")

VARIANTS = {
    "A": {"name": "A_original_sift", "affine": False, "max_features": 16000, "cap": None},
    "B": {"name": "B_existing_affine", "affine": True, "max_features": 8000, "cap": None},
    "C": {"name": "C_affine_spatial_cap2", "affine": True, "max_features": 8000, "cap": 2},
    "D": {"name": "D_affine_spatial_cap3", "affine": True, "max_features": 8000, "cap": 3},
    "E": {"name": "E_affine_spatial_cap4", "affine": True, "max_features": 8000, "cap": 4},
}


def apply_spatial_cap(kps, desc, radius, cap):
    """Greedy response-prioritised spatial cap; returns selected features."""
    if not kps or desc is None:
        return kps, desc, {"before": len(kps), "after": len(kps)}

    pts = np.asarray([kp.pt for kp in kps], dtype=np.float64)
    responses = np.asarray([kp.response for kp in kps])
    order = np.argsort(-responses)

    cell_size = radius
    buckets = defaultdict(list)
    kept = []

    for idx in order:
        x, y = pts[idx]
        cx, cy = math.floor(x / cell_size), math.floor(y / cell_size)

        nearby = []
        for yy in range(cy - 1, cy + 2):
            for xx in range(cx - 1, cx + 2):
                nearby.extend(buckets[(xx, yy)])

        close_count = sum(
            1 for j in nearby
            if np.sum((pts[j] - pts[idx]) ** 2) <= radius ** 2
        )

        if close_count < cap:
            kept.append(int(idx))
            buckets[(cx, cy)].append(int(idx))

    kept.sort()
    return (
        [kps[i] for i in kept],
        desc[kept],
        {"before": len(kps), "after": len(kept)},
    )


def run_variant(key, output_root):
    cfg = VARIANTS[key]
    outdir = output_root / cfg["name"]

    # Each variant gets a unique directory. Never reuse existing results.
    outdir.mkdir(parents=True, exist_ok=False)
    diagnostics_dir = outdir / "diagnostics"

    paths = sorted(
        p for p in DATASET.iterdir()
        if p.is_file() and p.suffix.lower() in {
            ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"
        }
    )

    if len(paths) != 82:
        raise RuntimeError(
            f"Expected 82 dataset images, found {len(paths)} in {DATASET}"
        )

    runner = IncrementalSfM(
        detector="sift",
        max_features=cfg["max_features"],
        feature_max_side=2400,
        ratio=0.8,
        min_inliers=30,
        max_reproj_px=4.0,
        min_tri_angle_deg=1.5,
        exhaustive_limit=60,
        sequential_window=12,
        affine=cfg["affine"],
        guided=True,
        complete=True,
        diagnostics_dir=str(diagnostics_dir),
    )

    # Explicitly hold the selected affine mode; do not use automatic retry.
    runner.affine = cfg["affine"]

    cap_stats = []

    if cfg["cap"] is not None:
        original_spread = runner._spread

        def capped_spread(kps, desc, w, h):
            capped_kps, capped_desc, stats = apply_spatial_cap(
                kps, desc, radius=2.0, cap=cfg["cap"]
            )
            cap_stats.append(stats)
            return original_spread(capped_kps, capped_desc, w, h)

        runner._spread = capped_spread

    print(f"\nStarting {cfg['name']}")
    print(f"Images: {len(paths)}")
    print(f"Affine: {cfg['affine']}, spatial cap: {cfg['cap']}")
    print(f"Output: {outdir}")

    try:
        # Controlled full reconstruction path; deliberately bypasses run()
        # so that affine='auto' cannot trigger a second feature-extraction pass.
        rec = runner._run([str(p) for p in paths])

        stats = rec.stats()
        feature_counts = [
            len(view.descriptors)
            for view in rec.views
            if getattr(view, "descriptors", None) is not None
        ]

        errors = [
            float(track.error)
            for track in rec.points
            if getattr(track, "error", None) is not None
            and np.isfinite(track.error)
        ]

        registered = stats["registered"]
        image_count = stats["images"]

        result = {
            "variant": key,
            "name": cfg["name"],
            "configuration": cfg,
            "status": "completed",
            "reconstruction_stats": stats,
            "registered_fraction": (
                registered / image_count if image_count else None
            ),
            "track_count": len(rec.tracks),
            "feature_counts": {
                "min": min(feature_counts) if feature_counts else None,
                "median": float(np.median(feature_counts)) if feature_counts else None,
                "max": max(feature_counts) if feature_counts else None,
                "total": int(sum(feature_counts)),
            },
            "spatial_cap_stats": {
                "images_capped": len(cap_stats),
                "features_before": sum(x["before"] for x in cap_stats),
                "features_after": sum(x["after"] for x in cap_stats),
            },
            "reprojection_error_px": {
                "count": len(errors),
                "mean": float(np.mean(errors)) if errors else None,
                "median": float(np.median(errors)) if errors else None,
                "p90": float(np.percentile(errors, 90)) if errors else None,
                "p95": float(np.percentile(errors, 95)) if errors else None,
            },
            "run_log": list(rec.log),
        }

        result_path = outdir / "reconstruction_result.json"
        result_path.write_text(
            json.dumps(result, indent=2, default=str),
            encoding="utf-8",
        )

        print("\nRESULT")
        print(json.dumps(result["reconstruction_stats"], indent=2))
        print(f"Saved: {result_path}")
        return result

    except Exception as exc:
        result = {
            "variant": key,
            "name": cfg["name"],
            "configuration": cfg,
            "status": "failed",
            "error": repr(exc),
            "traceback": traceback.format_exc(),
            "run_log": list(getattr(runner, "log", [])),
        }

        (outdir / "reconstruction_result.json").write_text(
            json.dumps(result, indent=2, default=str),
            encoding="utf-8",
        )

        print(f"\nFAILED: {cfg['name']}: {exc}")
        print(traceback.format_exc())

        # Close diagnostic handles if _run failed before finalize().
        diag = getattr(runner, "_diagnostics", None)
        if diag is not None:
            for attr in ("_lifecycle_file", "_reject_file", "_accepted_file"):
                handle = getattr(diag, attr, None)
                if handle is not None and not handle.closed:
                    handle.close()

        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=list(VARIANTS), required=True)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()

    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=False)

    result = run_variant(args.variant, output_root)

    summary_path = output_root / "summary.json"
    summary_path.write_text(
        json.dumps([result], indent=2, default=str),
        encoding="utf-8",
    )

    if result["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

