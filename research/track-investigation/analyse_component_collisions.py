from pathlib import Path
from collections import defaultdict, Counter
import csv
import json

ROOT = Path(__file__).resolve().parent
RUN = ROOT.parent / "alignner_benchmark" / "results" / "track-preflight-B-component-trace-20261206"
DIAG = RUN / "diagnostics"

RANK_FILE = DIAG / "local-neighbour-ranking-20261206" / "local_neighbour_rankings.csv"
REJECT_FILE = DIAG / "rejected_merges.jsonl"

OUT = DIAG / "component-collision-analysis-20261206"
OUT.mkdir(parents=True, exist_ok=False)

rankings = {}

with RANK_FILE.open(encoding="utf-8", newline="") as f:
    for r in csv.DictReader(f):
        vid = int(r["view_id"])
        a = int(r["keypoint_a"])
        b = int(r["keypoint_b"])
        rankings[(vid, min(a, b), max(a, b))] = r

groups = defaultdict(lambda: {
    "events": 0,
    "image_pairs": set(),
    "conflict_views": set(),
    "strong_views": set(),
    "conflict_observations": 0,
    "strong_observations": 0,
    "component_sizes": set(),
    "multiview_flags": set(),
    "pair_inliers": [],
    "roots": None,
})

total_events = 0
unranked = 0

with REJECT_FILE.open(encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue

        event = json.loads(line)
        total_events += 1

        ra = int(event["root_a_before"])
        rb = int(event["root_b_before"])
        root_key = (min(ra, rb), max(ra, rb))

        g = groups[root_key]
        g["events"] += 1
        g["roots"] = root_key

        pair = (
            event.get("image_i"),
            event.get("image_j"),
        )
        g["image_pairs"].add(pair)

        g["component_sizes"].add((
            int(event.get("component_size_a", 0)),
            int(event.get("component_size_b", 0)),
        ))

        g["multiview_flags"].add((
            bool(event.get("component_a_multiview")),
            bool(event.get("component_b_multiview")),
        ))

        if event.get("pair_inliers") is not None:
            g["pair_inliers"].append(int(event["pair_inliers"]))

        for c in event.get("conflicts", []):
            vid = int(c["view_id"])
            a = int(c["keypoint_a"])
            b = int(c["keypoint_b"])

            g["conflict_views"].add(vid)
            g["conflict_observations"] += 1

            key = (vid, min(a, b), max(a, b))
            r = rankings.get(key)

            if r is None:
                unranked += 1
                continue

            rank_ab = int(r["a_to_b_rank"])
            rank_ba = int(r["b_to_a_rank"])
            spatial = float(r["spatial_distance_px"])

            if spatial <= 2.0 and rank_ab <= 3 and rank_ba <= 3:
                g["strong_views"].add(vid)
                g["strong_observations"] += 1

summary = []

for roots, g in groups.items():
    summary.append({
        "root_a": roots[0],
        "root_b": roots[1],
        "events": g["events"],
        "distinct_image_pairs": len(g["image_pairs"]),
        "distinct_conflict_views": len(g["conflict_views"]),
        "strong_view_count": len(g["strong_views"]),
        "strong_views": sorted(g["strong_views"]),
        "conflict_observations": g["conflict_observations"],
        "strong_observations": g["strong_observations"],
        "component_sizes": sorted(g["component_sizes"]),
        "multiview_flags": sorted(g["multiview_flags"]),
        "max_pair_inliers": max(g["pair_inliers"], default=0),
        "image_pairs": sorted(
            [f"{a} <-> {b}" for a, b in g["image_pairs"]]
        ),
    })

summary.sort(
    key=lambda x: (
        x["strong_view_count"],
        x["distinct_conflict_views"],
        x["events"],
    ),
    reverse=True,
)

print("\n=== COMPONENT COLLISION SUMMARY ===")
print("Rejected events:", total_events)
print("Distinct component pairs:", len(summary))
print("Conflict observations without ranking:", unranked)

print("\n=== TOP COMPONENT PAIRS ===")
for item in summary[:25]:
    print(json.dumps(item))

print("\n=== COLLISION DISTRIBUTION ===")
print("Component pairs with 1 event:", sum(x["events"] == 1 for x in summary))
print("Component pairs with 2-5 events:", sum(2 <= x["events"] <= 5 for x in summary))
print("Component pairs with 6-20 events:", sum(6 <= x["events"] <= 20 for x in summary))
print("Component pairs with >20 events:", sum(x["events"] > 20 for x in summary))

out = OUT / "component_collision_groups.json"
out.write_text(
    json.dumps({
        "rejected_events": total_events,
        "distinct_component_pairs": len(summary),
        "unranked_conflict_observations": unranked,
        "groups": summary,
    }, indent=2),
    encoding="utf-8",
)

print("\nSaved:", out)
print("No source files modified.")
