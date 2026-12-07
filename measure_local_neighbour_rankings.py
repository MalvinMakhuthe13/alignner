from pathlib import Path
from collections import defaultdict
import csv
import json

import numpy as np
from scipy.spatial import cKDTree

from src.sfm import IncrementalSfM

ROOT = Path(__file__).resolve().parent
RUN = ROOT.parent / "alignner_benchmark" / "results" / "track-preflight-B-component-trace-20261206"
DIAG = RUN / "diagnostics"

OUT = DIAG / "local-neighbour-ranking-20261206"
OUT.mkdir(parents=True, exist_ok=False)

RADIUS = 4.0
SEED = 20261207

manifest = json.loads(
    (DIAG / "manifest.json").read_text(encoding="utf-8")
)
paths = [Path(p) for p in manifest["dataset_images"]]

runner = IncrementalSfM(
    detector="sift",
    max_features=16000,
    feature_max_side=2400,
    ratio=0.8,
    min_inliers=30,
    max_reproj_px=4.0,
    min_tri_angle_deg=1.5,
    exhaustive_limit=60,
    sequential_window=12,
    affine="auto",
    guided=True,
    complete=True,
)
runner.affine = True

print("Extracting features with affine SIFT...")
_, views = runner.extract([str(p) for p in paths])

# Deduplicate conflict pairs by view and keypoint indices.
unique_pairs = set()
raw_conflict_count = 0

with (DIAG / "rejected_merges.jsonl").open(encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue

        event = json.loads(line)

        for c in event.get("conflicts", []):
            raw_conflict_count += 1

            vid = int(c["view_id"])
            a = int(c["keypoint_a"])
            b = int(c["keypoint_b"])

            if a == b:
                continue

            unique_pairs.add((vid, min(a, b), max(a, b)))

print("Raw conflict observations:", raw_conflict_count)
print("Unique view/keypoint pairs:", len(unique_pairs))

trees = {
    vid: cKDTree(np.asarray(view.keypoints))
    for vid, view in enumerate(views)
}

# Cache directed local rankings. A directed ranking asks:
# "How highly does target rank among the local neighbours of anchor?"
rank_cache = {}

def directed_rank(vid, anchor, target):
    cache_key = (vid, anchor, target)

    if cache_key in rank_cache:
        return rank_cache[cache_key]

    view = views[vid]
    kp = np.asarray(view.keypoints)
    desc = np.asarray(view.descriptors, dtype=np.float64)

    neighbours = trees[vid].query_ball_point(
        kp[anchor], r=RADIUS
    )
    neighbours = [int(x) for x in neighbours if int(x) != anchor]

    if target not in neighbours:
        result = None
    else:
        candidate_ids = np.asarray(neighbours, dtype=int)

        distances = np.linalg.norm(
            desc[candidate_ids] - desc[anchor],
            axis=1,
        )

        target_position = neighbours.index(target)
        target_distance = float(distances[target_position])

        other_distances = np.delete(distances, target_position)

        # Competition rank: number of candidates strictly better
        # than the target, plus one.
        rank = 1 + int(np.sum(other_distances < target_distance - 1e-12))

        best_other = (
            float(np.min(other_distances))
            if len(other_distances)
            else None
        )

        margin = (
            target_distance - best_other
            if best_other is not None
            else None
        )

        result = {
            "rank": rank,
            "candidate_count": len(neighbours),
            "target_descriptor_distance": target_distance,
            "best_alternative_distance": best_other,
            "margin_over_best_alternative": margin,
        }

    rank_cache[cache_key] = result
    return result


rows = []
skipped = 0

print("Ranking local descriptor neighbours...")

for index, (vid, a, b) in enumerate(sorted(unique_pairs), start=1):
    view = views[vid]

    spatial = float(np.linalg.norm(
        view.keypoints[a] - view.keypoints[b]
    ))

    if spatial > RADIUS:
        skipped += 1
        continue

    ab = directed_rank(vid, a, b)
    ba = directed_rank(vid, b, a)

    if ab is None or ba is None:
        skipped += 1
        continue

    rows.append({
        "view_id": vid,
        "keypoint_a": a,
        "keypoint_b": b,
        "spatial_distance_px": spatial,
        "a_to_b_rank": ab["rank"],
        "b_to_a_rank": ba["rank"],
        "a_to_b_candidates": ab["candidate_count"],
        "b_to_a_candidates": ba["candidate_count"],
        "a_to_b_descriptor_distance": ab["target_descriptor_distance"],
        "b_to_a_descriptor_distance": ba["target_descriptor_distance"],
        "a_to_b_best_alternative": ab["best_alternative_distance"],
        "b_to_a_best_alternative": ba["best_alternative_distance"],
        "a_to_b_margin": ab["margin_over_best_alternative"],
        "b_to_a_margin": ba["margin_over_best_alternative"],
    })

    if index % 10000 == 0:
        print(
            f"Processed {index:,}/{len(unique_pairs):,} unique pairs; "
            f"ranked {len(rows):,}"
        )

if not rows:
    raise RuntimeError("No conflict pairs could be ranked.")

def pct(mask):
    return float(np.mean(mask) * 100.0)

rank_a = np.asarray([r["a_to_b_rank"] for r in rows])
rank_b = np.asarray([r["b_to_a_rank"] for r in rows])

mutual_top1 = (rank_a == 1) & (rank_b == 1)
mutual_top3 = (rank_a <= 3) & (rank_b <= 3)

summary = {
    "raw_conflict_observations": raw_conflict_count,
    "unique_conflict_pairs": len(unique_pairs),
    "ranked_unique_pairs": len(rows),
    "skipped_pairs": skipped,
    "spatial_radius_px": RADIUS,
    "mutual_top1_count": int(np.sum(mutual_top1)),
    "mutual_top1_percent": pct(mutual_top1),
    "mutual_top3_count": int(np.sum(mutual_top3)),
    "mutual_top3_percent": pct(mutual_top3),
    "a_to_b_top1_percent": pct(rank_a == 1),
    "b_to_a_top1_percent": pct(rank_b == 1),
    "a_to_b_top3_percent": pct(rank_a <= 3),
    "b_to_a_top3_percent": pct(rank_b <= 3),
    "a_to_b_rank_median": float(np.median(rank_a)),
    "b_to_a_rank_median": float(np.median(rank_b)),
}

csv_path = OUT / "local_neighbour_rankings.csv"

with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8",
)

print("\n=== LOCAL NEIGHBOUR RANKING ===")
print("Raw conflict observations:", raw_conflict_count)
print("Unique conflict pairs:", len(unique_pairs))
print("Successfully ranked:", len(rows))
print("Skipped:", skipped)
print("Spatial radius:", RADIUS, "pixels")

print("\n=== DIRECTIONAL RANKINGS ===")
print(f"A -> B top 1: {summary['a_to_b_top1_percent']:.2f}%")
print(f"B -> A top 1: {summary['b_to_a_top1_percent']:.2f}%")
print(f"A -> B top 3: {summary['a_to_b_top3_percent']:.2f}%")
print(f"B -> A top 3: {summary['b_to_a_top3_percent']:.2f}%")

print("\n=== MUTUAL RANKINGS ===")
print(
    f"Mutual top 1: {summary['mutual_top1_count']:,} "
    f"({summary['mutual_top1_percent']:.2f}%)"
)
print(
    f"Mutual top 3: {summary['mutual_top3_count']:,} "
    f"({summary['mutual_top3_percent']:.2f}%)"
)

print("\n=== RANK DISTRIBUTION ===")
for limit in [1, 2, 3, 5, 10]:
    print(
        f"Both directions rank <= {limit}: "
        f"{pct((rank_a <= limit) & (rank_b <= limit)):.2f}%"
    )

print("\n=== OUTPUT FILES ===")
print(csv_path)
print(OUT / "summary.json")
print("\nDiagnostic complete. No source files modified.")
