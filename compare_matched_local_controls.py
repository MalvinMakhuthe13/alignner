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
SOURCE = DIAG / "local-neighbour-ranking-20261206" / "local_neighbour_rankings.csv"

OUT = DIAG / "matched-local-controls-20261206"
OUT.mkdir(parents=True, exist_ok=False)

RADIUS = 4.0
SEED = 20261208
rng = np.random.default_rng(SEED)

EDGES = [0.25, 0.5, 1.0, 2.0, 4.0]

def spatial_bin(d):
    if not (EDGES[0] < d <= EDGES[-1]):
        return None
    return int(np.searchsorted(EDGES[1:], d, side="left"))

print("Loading ranked conflict pairs...")
with SOURCE.open(encoding="utf-8", newline="") as f:
    conflicts = list(csv.DictReader(f))

print("Ranked pairs:", len(conflicts))

print("Loading all known conflict partners...")
known = defaultdict(set)

with (DIAG / "rejected_merges.jsonl").open(encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        event = json.loads(line)
        for c in event.get("conflicts", []):
            vid = int(c["view_id"])
            a = int(c["keypoint_a"])
            b = int(c["keypoint_b"])
            if a != b:
                known[(vid, a)].add(b)
                known[(vid, b)].add(a)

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

print("Extracting features...")
_, views = runner.extract([str(p) for p in paths])

trees = {
    vid: cKDTree(np.asarray(view.keypoints))
    for vid, view in enumerate(views)
}

def local_rank(vid, anchor, target):
    view = views[vid]
    kp = np.asarray(view.keypoints)
    desc = np.asarray(view.descriptors, dtype=np.float64)

    neighbours = trees[vid].query_ball_point(kp[anchor], r=RADIUS)
    neighbours = [int(x) for x in neighbours if int(x) != anchor]

    if target not in neighbours:
        return None

    ids = np.asarray(neighbours, dtype=int)
    distances = np.linalg.norm(desc[ids] - desc[anchor], axis=1)

    target_distance = float(
        np.linalg.norm(desc[target] - desc[anchor])
    )
    rank = 1 + int(np.sum(distances < target_distance - 1e-12))

    return rank

results = []
unmatched = 0

print("Sampling controls matched to each conflict anchor and distance band...")

for i, row in enumerate(conflicts, start=1):
    vid = int(row["view_id"])
    a = int(row["keypoint_a"])
    b = int(row["keypoint_b"])
    spatial = float(row["spatial_distance_px"])

    band = spatial_bin(spatial)
    if band is None:
        continue

    view = views[vid]
    kp = np.asarray(view.keypoints)

    # The conflict's rank, calculated from the same anchor.
    conflict_rank_ab = local_rank(vid, a, b)
    conflict_rank_ba = local_rank(vid, b, a)

    if conflict_rank_ab is None or conflict_rank_ba is None:
        continue

    # Find non-conflicting candidates from the same anchor,
    # in the same spatial-distance band.
    def choose_control(anchor, target):
        neighbours = trees[vid].query_ball_point(
            kp[anchor], r=RADIUS
        )

        candidates = []
        forbidden = known[(vid, anchor)]
        forbidden.add(anchor)

        for candidate in neighbours:
            candidate = int(candidate)

            if candidate == target or candidate in forbidden:
                continue

            d = float(np.linalg.norm(kp[anchor] - kp[candidate]))

            if spatial_bin(d) == band:
                candidates.append(candidate)

        if not candidates:
            return None

        return int(rng.choice(candidates))

    control_b = choose_control(a, b)
    control_a = choose_control(b, a)

    if control_a is None or control_b is None:
        unmatched += 1
        continue

    control_rank_ab = local_rank(vid, a, control_b)
    control_rank_ba = local_rank(vid, b, control_a)

    if control_rank_ab is None or control_rank_ba is None:
        unmatched += 1
        continue

    results.append({
        "view_id": vid,
        "spatial_band": band,
        "conflict_rank_ab": conflict_rank_ab,
        "control_rank_ab": control_rank_ab,
        "conflict_rank_ba": conflict_rank_ba,
        "control_rank_ba": control_rank_ba,
    })

    if i % 5000 == 0:
        print(f"Processed {i:,}/{len(conflicts):,}")

if not results:
    raise RuntimeError("No matched controls were produced.")

csv_path = OUT / "matched_local_rankings.csv"

with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
    writer.writeheader()
    writer.writerows(results)

print("\n=== MATCHED SAMPLE ===")
print("Conflict pairs:", len(conflicts))
print("Matched control comparisons:", len(results))
print("Unmatched:", unmatched)

print("\n=== RANK COMPARISON ===")

for direction in ["ab", "ba"]:
    cr = np.asarray([r[f"conflict_rank_{direction}"] for r in results])
    rr = np.asarray([r[f"control_rank_{direction}"] for r in results])

    print(f"\nDirection {direction.upper()}")
    print("Conflict median rank:", float(np.median(cr)))
    print("Control median rank:", float(np.median(rr)))

    for limit in [1, 2, 3, 5, 10]:
        print(
            f"Rank <= {limit}: "
            f"conflicts {np.mean(cr <= limit) * 100:.2f}% | "
            f"controls {np.mean(rr <= limit) * 100:.2f}%"
        )

print("\n=== MUTUAL RANK COMPARISON ===")
for limit in [1, 2, 3, 5, 10]:
    conflict_rate = np.mean(
        (np.asarray([r["conflict_rank_ab"] for r in results]) <= limit) &
        (np.asarray([r["conflict_rank_ba"] for r in results]) <= limit)
    ) * 100

    control_rate = np.mean(
        (np.asarray([r["control_rank_ab"] for r in results]) <= limit) &
        (np.asarray([r["control_rank_ba"] for r in results]) <= limit)
    ) * 100

    print(
        f"Both directions <= {limit}: "
        f"conflicts {conflict_rate:.2f}% | controls {control_rate:.2f}%"
    )

print("\n=== OUTPUT ===")
print(csv_path)
print("\nDiagnostic complete. No source files modified.")
