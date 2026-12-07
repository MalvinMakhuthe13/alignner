from pathlib import Path
from collections import defaultdict, Counter
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
RUN = ROOT.parent / "alignner_benchmark" / "results" / "track-preflight-B-component-trace-20261206"
DIAG = RUN / "diagnostics"

RANK_FILE = DIAG / "local-neighbour-ranking-20261206" / "local_neighbour_rankings.csv"
REJECT_FILE = DIAG / "rejected_merges.jsonl"

rankings = {}

with RANK_FILE.open(encoding="utf-8", newline="") as f:
    for r in csv.DictReader(f):
        vid = int(r["view_id"])
        a = int(r["keypoint_a"])
        b = int(r["keypoint_b"])
        key = (vid, min(a, b), max(a, b))
        rankings[key] = r

events = []

with REJECT_FILE.open(encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        events.append(json.loads(line))

stats = Counter()
candidates = []
view_candidate_counts = Counter()

for event in events:
    conflicts = event.get("conflicts", [])
    ranked = []

    for c in conflicts:
        vid = int(c["view_id"])
        a = int(c["keypoint_a"])
        b = int(c["keypoint_b"])
        key = (vid, min(a, b), max(a, b))

        r = rankings.get(key)
        if r is None:
            continue

        spatial = float(np.linalg.norm(
            np.asarray([
                float(r["spatial_distance_px"])
            ])
        ))

        rank_ab = int(r["a_to_b_rank"])
        rank_ba = int(r["b_to_a_rank"])

        # CSV keypoint order is normalized, so rankings are only
        # directly comparable when the original direction matches.
        # The ranking script stored normalized pair IDs, but its
        # A/B direction is not guaranteed to match event direction.
        # Use mutual rank, which is direction-order invariant.
        mutual_top3 = rank_ab <= 3 and rank_ba <= 3

        ranked.append({
            "view_id": vid,
            "key": key,
            "spatial": spatial,
            "rank_ab": rank_ab,
            "rank_ba": rank_ba,
            "mutual_top3": mutual_top3,
        })

    if not ranked:
        continue

    stats["events_with_ranked_conflicts"] += 1

    close = [x for x in ranked if x["spatial"] <= 2.0]
    strong = [
        x for x in close
        if x["mutual_top3"]
    ]

    if len(strong) >= 2:
        stats["events_with_two_or_more_strong_views"] += 1

    if len(strong) >= 3:
        stats["events_with_three_or_more_strong_views"] += 1

    if strong:
        stats["strong_conflict_observations"] += len(strong)
        for x in strong:
            view_candidate_counts[x["view_id"]] += 1

    if len(strong) >= 2:
        candidates.append({
            "image_i": event.get("image_i"),
            "image_j": event.get("image_j"),
            "pair_inliers": event.get("pair_inliers"),
            "homography_ratio": event.get("pair_homography_ratio"),
            "component_size_a": event.get("component_size_a"),
            "component_size_b": event.get("component_size_b"),
            "component_a_multiview": event.get("component_a_multiview"),
            "component_b_multiview": event.get("component_b_multiview"),
            "strong_views": [x["view_id"] for x in strong],
            "strong_count": len(strong),
            "ranked_conflict_count": len(ranked),
        })

candidates.sort(
    key=lambda x: (
        x["strong_count"],
        x["pair_inliers"] or 0
    ),
    reverse=True
)

print("\n=== MULTI-VIEW CONFLICT SUMMARY ===")
for key, value in stats.items():
    print(f"{key}: {value}")

print("\n=== TOP CANDIDATE EVENTS ===")
for item in candidates[:25]:
    print(json.dumps(item))

print("\n=== VIEWS WITH MOST STRONG CONFLICTS ===")
for vid, count in view_candidate_counts.most_common(15):
    print(f"View {vid}: {count}")

out = DIAG / "multi-view-candidate-analysis-20261206.json"
out.write_text(
    json.dumps({
        "summary": dict(stats),
        "candidate_events": candidates,
        "strong_conflicts_by_view": dict(view_candidate_counts),
    }, indent=2),
    encoding="utf-8",
)

print("\nSaved:", out)
print("No source files modified.")
