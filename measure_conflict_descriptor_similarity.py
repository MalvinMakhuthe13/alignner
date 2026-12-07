from pathlib import Path
from collections import defaultdict
import json
import numpy as np

from src.sfm import IncrementalSfM

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / "alignner_benchmark" / "results"
RUN = RESULTS / "track-preflight-B-component-trace-20261206"
DIAG = RUN / "diagnostics"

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

print("Extracting original affine features...")
_, views = runner.extract([str(p) for p in paths])

spatial = []
descriptor = []
joint = []

with (DIAG / "rejected_merges.jsonl").open(
    "r", encoding="utf-8"
) as f:
    for line in f:
        if not line.strip():
            continue

        event = json.loads(line)

        for conflict in event.get("conflicts", []):
            vid = conflict["view_id"]
            ia = conflict["keypoint_a"]
            ib = conflict["keypoint_b"]

            view = views[vid]
            if ia >= len(view.keypoints) or ib >= len(view.keypoints):
                raise RuntimeError("Unexpected invalid keypoint index")

            pa = view.keypoints[ia]
            pb = view.keypoints[ib]

            da = view.descriptors[ia].astype(np.float64)
            db = view.descriptors[ib].astype(np.float64)

            sd = float(np.linalg.norm(pa - pb))
            dd = float(np.linalg.norm(da - db))

            spatial.append(sd)
            descriptor.append(dd)
            joint.append((sd, dd))

s = np.asarray(spatial)
d = np.asarray(descriptor)
j = np.asarray(joint)

print("\n=== DESCRIPTOR SIMILARITY ===")
print("Measured pairs:", len(d))
print("Descriptor distance median:", np.median(d))
print("Descriptor distance p10:", np.percentile(d, 10))
print("Descriptor distance p90:", np.percentile(d, 90))
print("Descriptor distance maximum:", np.max(d))

print("\n=== SPATIAL / DESCRIPTOR GROUPS ===")
for threshold in [0.5, 1.0, 2.0, 4.0]:
    mask = j[:, 0] <= threshold
    if mask.any():
        print(
            f"\nSpatial <= {threshold}px: {mask.sum()} pairs"
        )
        print("  Descriptor median:", np.median(j[mask, 1]))
        print("  Descriptor p25:", np.percentile(j[mask, 1], 25))
        print("  Descriptor p75:", np.percentile(j[mask, 1], 75))

print("\n=== DESCRIPTOR DISTANCE BANDS ===")
for threshold in [0.1, 0.2, 0.3, 0.5, 0.75, 1.0]:
    count = int(np.sum(d <= threshold))
    print(
        f"<= {threshold:.2f}: {count} "
        f"({100*count/len(d):.2f}%)"
    )

print("\nAnalysis complete. No source files modified.")
