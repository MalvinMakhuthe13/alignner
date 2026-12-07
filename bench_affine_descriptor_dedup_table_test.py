import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import bench_affine_reconstruction_table_test as bench


def selective_deduplicate(kps, desc, radius, threshold):
    if not kps or desc is None or len(kps) != len(desc):
        return kps, desc, {"before": len(kps), "after": len(kps), "removed": 0}

    pts = [kp.pt for kp in kps]
    responses = [kp.response for kp in kps]

    # Match the RootSIFT representation used by the descriptor audit.
    raw = desc.astype("float32", copy=False)
    rootsift = raw / (abs(raw).sum(axis=1, keepdims=True) + 1e-7)
    rootsift = rootsift ** 0.5

    order = sorted(range(len(kps)), key=lambda i: responses[i], reverse=True)
    buckets = defaultdict(list)
    kept = []

    radius_sq = radius * radius

    for idx in order:
        x, y = pts[idx]
        cx = math.floor(x / radius)
        cy = math.floor(y / radius)

        duplicate = False

        for yy in range(cy - 1, cy + 2):
            if duplicate:
                break
            for xx in range(cx - 1, cx + 2):
                for j in buckets[(xx, yy)]:
                    dx = pts[j][0] - x
                    dy = pts[j][1] - y

                    if dx * dx + dy * dy > radius_sq:
                        continue

                    distance = float(
                        ((rootsift[j] - rootsift[idx]) ** 2).sum() ** 0.5
                    )

                    if distance <= threshold:
                        duplicate = True
                        break

                if duplicate:
                    break

        if not duplicate:
            kept.append(idx)
            buckets[(cx, cy)].append(idx)

    # Preserve the original feature ordering for downstream stages.
    kept.sort()
    return (
        [kps[i] for i in kept],
        desc[kept],
        {
            "before": len(kps),
            "after": len(kept),
            "removed": len(kps) - len(kept),
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--radius", type=float, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()

    if args.radius <= 0 or args.threshold < 0:
        raise ValueError("Radius must be positive and threshold non-negative.")

    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=False)

    original = bench.IncrementalSfM._affine_features
    dedup_stats = []

    def wrapped(self, det, gray, fmask, kps, desc):
        kps, desc = original(self, det, gray, fmask, kps, desc)
        kps, desc, stats = selective_deduplicate(
            kps, desc, args.radius, args.threshold
        )
        dedup_stats.append(stats)
        return kps, desc

    bench.IncrementalSfM._affine_features = wrapped

    print("Selective affine descriptor deduplication")
    print(f"Spatial radius: {args.radius} px")
    print(f"RootSIFT distance threshold: {args.threshold}")
    print(f"Output root: {output_root}")
    print("Production source files will not be modified.")

    result = bench.run_variant("B", output_root)

    before = sum(x["before"] for x in dedup_stats)
    after = sum(x["after"] for x in dedup_stats)
    removed = sum(x["removed"] for x in dedup_stats)

    result["descriptor_deduplication"] = {
        "radius_px": args.radius,
        "rootsift_distance_threshold": args.threshold,
        "images_processed": len(dedup_stats),
        "features_before": before,
        "features_after": after,
        "features_removed": removed,
        "removal_fraction": removed / before if before else 0.0,
    }

    result_dir = output_root / "B_existing_affine"
    result_path = result_dir / "reconstruction_result.json"
    result_path.write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8"
    )

    (output_root / "summary.json").write_text(
        json.dumps([result], indent=2, default=str), encoding="utf-8"
    )

    print("\n=== DEDUPLICATION RESULT ===")
    print(json.dumps(result["descriptor_deduplication"], indent=2))
    print("\n=== RECONSTRUCTION RESULT ===")
    print(json.dumps(result.get("reconstruction_stats", {}), indent=2))
    print("\nSaved:", result_path)


if __name__ == "__main__":
    main()
