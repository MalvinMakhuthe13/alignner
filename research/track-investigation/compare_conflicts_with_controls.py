from pathlib import Path
from collections import defaultdict
import json

import numpy as np
from scipy.spatial import cKDTree

from src.sfm import IncrementalSfM

ROOT = Path(__file__).resolve().parent
RUN = ROOT.parent / "alignner_benchmark" / "results" / "track-preflight-B-component-trace-20261206"
DIAG = RUN / "diagnostics"

TARGET_CONTROLS = 10_000
ANCHORS_PER_VIEW = 8_000
SEED = 20261207

# Spatial-distance strata. Both populations will be compared within
# the same bands, and controls will be allocated by view and band.
EDGES = [0.25, 0.5, 1.0, 2.0, 4.0]
BIN_LABELS = ["0.25-0.5", "0.5-1", "1-2", "2-4"]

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

# Load conflict observations and retain their keypoint-pair identities.
conflicts = []
conflict_pairs = defaultdict(set)

with (DIAG / "rejected_merges.jsonl").open(encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue

        event = json.loads(line)

        for c in event.get("conflicts", []):
            vid = int(c["view_id"])
            a = int(c["keypoint_a"])
            b = int(c["keypoint_b"])

            if a == b:
                continue

            pair = (min(a, b), max(a, b))
            conflict_pairs[vid].add(pair)

            v = views[vid]
            spatial = float(np.linalg.norm(v.keypoints[a] - v.keypoints[b]))
            desc = float(np.linalg.norm(
                v.descriptors[a].astype(np.float64)
                - v.descriptors[b].astype(np.float64)
            ))

            conflicts.append((vid, spatial, desc))

def distance_bin(distance):
    if not (EDGES[0] < distance <= EDGES[-1]):
        return None
    return int(np.searchsorted(EDGES[1:], distance, side="left"))

# Keep only conflicts in the distance range used for controls.
eligible = []
conflict_counts = defaultdict(int)

for vid, spatial, desc in conflicts:
    b = distance_bin(spatial)
    if b is None:
        continue
    eligible.append((vid, b, spatial, desc))
    conflict_counts[(vid, b)] += 1

print("All conflict observations:", len(conflicts))
print("Spatially eligible conflict observations:", len(eligible))
print("Building local-neighbour controls...")

rng = np.random.default_rng(SEED)
candidate_controls = defaultdict(list)

# Generate nearby controls using a spatial index rather than random
# pairs across the entire image. Exclude known conflict pairs.
for vid in sorted(set(x[0] for x in eligible)):
    v = views[vid]
    kp = np.asarray(v.keypoints)
    desc = np.asarray(v.descriptors, dtype=np.float64)

    tree = cKDTree(kp)
    anchor_count = min(ANCHORS_PER_VIEW, len(kp))
    anchors = rng.choice(len(kp), size=anchor_count, replace=False)

    excluded = conflict_pairs[vid]
    seen = set()
    accepted = 0

    for a in anchors:
        neighbours = tree.query_ball_point(kp[a], r=4.0)
        if len(neighbours) <= 1:
            continue

        # Randomize neighbour order so the first valid candidate
        # is not systematically the closest one.
        rng.shuffle(neighbours)

        for b in neighbours:
            if a == b:
                continue

            pair = (min(int(a), int(b)), max(int(a), int(b)))

            if pair in excluded or pair in seen:
                continue

            spatial = float(np.linalg.norm(kp[a] - kp[b]))
            bin_id = distance_bin(spatial)

            if bin_id is None:
                continue

            seen.add(pair)

            descriptor_distance = float(np.linalg.norm(desc[a] - desc[b]))

            candidate_controls[(vid, bin_id)].append(
                (spatial, descriptor_distance)
            )
            accepted += 1
            break

    print(
        f"View {vid}: {accepted} local controls generated "
        f"from {anchor_count} anchors"
    )

# Allocate the 10,000 controls proportionally to the conflict
# population in each (view, distance-band) stratum.
total_eligible = len(eligible)
allocations = {}

for key, count in conflict_counts.items():
    allocations[key] = int(round(TARGET_CONTROLS * count / total_eligible))

# Correct rounding so the requested total is exactly 10,000.
allocation_difference = TARGET_CONTROLS - sum(allocations.values())

if allocations and allocation_difference:
    largest = max(allocations, key=lambda k: conflict_counts[k])
    allocations[largest] += allocation_difference

controls = []
shortfalls = []

for key, desired in allocations.items():
    pool = candidate_controls.get(key, [])

    take = min(desired, len(pool))

    if take:
        chosen = rng.choice(len(pool), size=take, replace=False)
        controls.extend(
            (key[0], key[1], pool[int(i)][0], pool[int(i)][1])
            for i in chosen
        )

    if take < desired:
        shortfalls.append((key, desired, len(pool)))

conf = np.asarray(
    [(x[0], x[1], x[2], x[3]) for x in eligible],
    dtype=float,
)
ctrl = np.asarray(controls, dtype=float)

print("\n=== SAMPLE COUNTS ===")
print("Eligible conflict observations:", len(conf))
print("Target controls:", TARGET_CONTROLS)
print("Actual controls:", len(ctrl))
print("Strata with control shortfalls:", len(shortfalls))

if len(ctrl) == 0:
    raise RuntimeError(
        "No valid controls were generated. Do not interpret this run."
    )

print("\n=== SPATIAL MATCHING BY DISTANCE BAND ===")
for b, label in enumerate(BIN_LABELS):
    c = conf[conf[:, 1] == b]
    r = ctrl[ctrl[:, 1] == b]

    print(
        f"{label:>9} px | "
        f"conflicts={len(c):7d} | controls={len(r):7d}"
    )

print("\n=== OVERALL DESCRIPTOR COMPARISON ===")
print("Conflict descriptor median:", float(np.median(conf[:, 3])))
print("Control descriptor median:", float(np.median(ctrl[:, 3])))

for threshold in [0.10, 0.20, 0.30, 0.40, 0.50, 0.75, 1.00]:
    cp = np.mean(conf[:, 3] <= threshold) * 100
    rp = np.mean(ctrl[:, 3] <= threshold) * 100

    print(
        f"Distance <= {threshold:.2f}: "
        f"conflicts {cp:.2f}% | controls {rp:.2f}%"
    )

print("\n=== DESCRIPTOR COMPARISON WITHIN SPATIAL BANDS ===")
for b, label in enumerate(BIN_LABELS):
    c = conf[conf[:, 1] == b]
    r = ctrl[ctrl[:, 1] == b]

    if len(c) == 0 or len(r) == 0:
        print(f"{label} px: insufficient sample")
        continue

    print(
        f"{label} px | "
        f"conflict n={len(c)}, median={np.median(c[:, 3]):.4f} | "
        f"control n={len(r)}, median={np.median(r[:, 3]):.4f}"
    )

    for threshold in [0.20, 0.30, 0.40, 0.50]:
        cp = np.mean(c[:, 3] <= threshold) * 100
        rp = np.mean(r[:, 3] <= threshold) * 100
        print(
            f"  <= {threshold:.2f}: "
            f"conflicts {cp:.2f}% | controls {rp:.2f}%"
        )

print("\n=== PER-VIEW SUMMARY ===")
for vid in sorted(set(int(x[0]) for x in conf)):
    c = conf[conf[:, 0] == vid]
    r = ctrl[ctrl[:, 0] == vid]

    if len(r) == 0:
        continue

    print(
        f"View {vid:2d}: "
        f"conflicts={len(c):5d}, controls={len(r):4d}, "
        f"descriptor medians={np.median(c[:, 3]):.4f}/"
        f"{np.median(r[:, 3]):.4f}"
    )

if shortfalls:
    print("\n=== CONTROL SHORTFALLS ===")
    for (vid, b), desired, available in shortfalls[:30]:
        print(
            f"View {vid}, band {BIN_LABELS[b]} px: "
            f"wanted {desired}, available {available}"
        )

print("\nDiagnostic complete. No source files modified.")
