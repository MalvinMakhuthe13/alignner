import argparse
import json
import math
import os
from pathlib import Path
from collections import defaultdict
from types import MethodType

import numpy as np

from src.sfm import IncrementalSfM
from src.track_diagnostics import TrackDiagnostics

ROOT = Path(__file__).resolve().parent
DATASET = ROOT.parent / "real_photo_tests" / "object_01"

EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}

paths = sorted(
    p for p in DATASET.iterdir()
    if p.is_file() and p.suffix.lower() in EXTS
)

if len(paths) != 40:
    raise RuntimeError(f"Expected 40 images, found {len(paths)}")

def spatial_groups(kps, radius=2.0):
    """Response-prioritised, non-chain spatial grouping."""
    pts = np.array([kp.pt for kp in kps], dtype=np.float64)
    responses = np.array([kp.response for kp in kps], dtype=np.float64)

    order = np.argsort(-responses)
    buckets = defaultdict(list)
    centers = []
    groups = []

    for idx in order:
        x, y = pts[idx]
        bx = int(math.floor(x / radius))
        by = int(math.floor(y / radius))

        best = -1
        best_d2 = radius * radius

        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for gid in buckets[(bx + dx, by + dy)]:
                    cx, cy = centers[gid]
                    d2 = (x - cx) ** 2 + (y - cy) ** 2
                    if d2 <= best_d2:
                        best = gid
                        best_d2 = d2

        if best < 0:
            best = len(centers)
            centers.append((float(x), float(y)))
            groups.append([])
            buckets[(bx, by)].append(best)

        groups[best].append(int(idx))

    return groups

def apply_spatial_cap(kps, desc, cap=2):
    groups = spatial_groups(kps, radius=2.0)
    responses = np.array([kp.response for kp in kps], dtype=np.float64)

    selected = []
    for group in groups:
        selected.extend(
            sorted(group, key=lambda i: responses[i], reverse=True)[:cap]
        )

    selected = np.asarray(selected, dtype=np.int64)
    return [kps[i] for i in selected], desc[selected], len(groups)

def run_variant(name, affine, max_features, output_root, spatial_cap=None):
    outdir = output_root / name
    outdir.mkdir(parents=True, exist_ok=False)

    runner = IncrementalSfM(
        detector="sift",
        max_features=max_features,
        feature_max_side=2400,
        ratio=0.8,
        min_inliers=30,
        max_reproj_px=4.0,
        min_tri_angle_deg=1.5,
        exhaustive_limit=60,
        sequential_window=12,
        affine=affine,
        guided=True,
        complete=True,
    )
    runner.affine = affine

    cap_stats = []

    if spatial_cap is not None:
        original_spread = runner._spread

        def capped_spread(self, kps, desc, w, h):
            selected_k, selected_d, group_count = apply_spatial_cap(
                kps, desc, cap=spatial_cap
            )
            cap_stats.append({
                "candidates": len(kps),
                "spatial_groups": group_count,
                "after_cap": len(selected_k),
            })
            return original_spread(selected_k, selected_d, w, h)

        runner._spread = MethodType(capped_spread, runner)

    diagnostics = TrackDiagnostics(
        str(outdir / "diagnostics"),
        [str(p) for p in paths],
        runner,
    )

    print("\n" + "=" * 76)
    print("RUN:", name)
    print("Affine:", affine)
    print("max_features:", max_features)
    print("Effective feature budget:", max_features * (2 if affine else 1))
    print("Spatial cap:", spatial_cap)
    print("Output:", outdir)

    cams, views = runner.extract([str(p) for p in paths])

    if len(views) != 40:
        raise RuntimeError(
            f"{name}: expected 40 extracted views, got {len(views)}"
        )

    feature_counts = [len(v.keypoints) for v in views]
    print("Extracted views:", len(views))
    print("Feature counts: min", min(feature_counts),
          "median", int(np.median(feature_counts)),
          "max", max(feature_counts))

    pairs = runner.match(cams, views)
    print("Verified pairs:", len(pairs))

    tracks = runner.build_tracks(views, pairs, diagnostics=diagnostics)
    stats = dict(IncrementalSfM._last_track_build_stats)

    diagnostics.stage_snapshot("after_track_build", tracks, views, cams)

    result = {
        "mode": name,
        "affine": affine,
        "max_features": max_features,
        "effective_feature_budget": max_features * (2 if affine else 1),
        "spatial_cap": spatial_cap,
        "images": len(paths),
        "extracted_views": len(views),
        "feature_counts": {
            "min": min(feature_counts),
            "median": int(np.median(feature_counts)),
            "max": max(feature_counts),
            "total": int(sum(feature_counts)),
        },
        "verified_pairs": len(pairs),
        "tracks": len(tracks),
        "track_builder_stats": stats,
        "spatial_cap_stats": cap_stats,
        "image_order": [p.name for p in paths],
    }

    (outdir / "preflight_result.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print("\nTRACK BUILDER COUNTERS")
    print(json.dumps(stats, indent=2))
    print("Tracks:", len(tracks))
    print("Saved:", outdir / "preflight_result.json")

    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()

    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=False)

    results = []

    # Equal effective budget: 16,000 features per image.
    results.append(run_variant(
        "A_original_sift",
        affine=False,
        max_features=16000,
        output_root=output_root,
    ))

    results.append(run_variant(
        "B_existing_affine",
        affine=True,
        max_features=8000,
        output_root=output_root,
    ))

    results.append(run_variant(
        "C_affine_spatial_cap2",
        affine=True,
        max_features=8000,
        output_root=output_root,
        spatial_cap=2,
    ))

    summary = {
        "dataset": str(DATASET),
        "images": len(paths),
        "equal_effective_feature_budget": 16000,
        "runs": results,
    }

    (output_root / "ablation_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 76)
    print("A/B/C SUMMARY")
    for r in results:
        s = r["track_builder_stats"]
        print(
            f'{r["mode"]:25s} '
            f'pairs={r["verified_pairs"]:4d} '
            f'tracks={r["tracks"]:7d} '
            f'accepted={s.get("accepted_merges", "n/a")} '
            f'rejected={s.get("rejected_conflicting_merges", "n/a")} '
            f'redundant={s.get("redundant_connections", "n/a")}'
        )

    print("\nSummary:", output_root / "ablation_summary.json")

if __name__ == "__main__":
    main()
