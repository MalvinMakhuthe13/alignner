from pathlib import Path
from collections import Counter
import json
import numpy as np

from src.sfm import IncrementalSfM

ROOT = Path(__file__).resolve().parent
RUN = ROOT.parent / "alignner_benchmark" / "results" / "track-preflight-B-component-trace-20261206"
DIAG = RUN / "diagnostics"
MANIFEST_PATH = DIAG / "manifest.json"
REJECTED_PATH = DIAG / "rejected_merges.jsonl"

manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
paths = [Path(p) for p in manifest["dataset_images"]]
settings = manifest["settings"]

if len(paths) != manifest["image_count_requested"]:
    raise RuntimeError("Manifest image count does not match its image list.")

runner = IncrementalSfM(
    detector=settings["detector"],
    max_features=settings["max_features"],
    feature_max_side=settings["feature_max_side"],
    ratio=settings["ratio"],
    min_inliers=settings["min_inliers"],
    max_reproj_px=settings["max_reproj_px"],
    min_tri_angle_deg=settings["min_tri_angle_deg"],
    exhaustive_limit=settings["exhaustive_limit"],
    sequential_window=settings["sequential_window"],
    focal_px=settings.get("focal_override"),
    affine=settings["affine_mode"],
    guided=settings["guided"],
    complete=settings["complete"],
)

# The original preflight B run explicitly forced affine ON.
runner.affine = True

print("Manifest:", MANIFEST_PATH)
print("Branch:", manifest.get("git_branch"))
print("HEAD:", manifest.get("git_head"))
print("Images:", len(paths))
print("max_features:", settings["max_features"])
print("Affine:", runner.affine)
print("Expected effective feature budget:", settings["max_features"] * 2)
print("\nRe-extracting features in the exact manifest image order...")

_, views = runner.extract([str(p) for p in paths])

if len(views) != len(paths):
    raise RuntimeError(
        f"View count mismatch: expected {len(paths)}, got {len(views)}"
    )

feature_counts = [len(v.keypoints) for v in views]
print("\nEXTRACTION CHECK")
print("Views:", len(views))
print("Feature counts min/median/max:",
      min(feature_counts), int(np.median(feature_counts)), max(feature_counts))
print("Total features:", sum(feature_counts))

spatial = []
descriptor = []
valid_pairs = 0
invalid_pairs = 0
invalid_reasons = Counter()
per_view = Counter()
descriptor_bands = Counter()
distance_bands = Counter()
examples = []

print("\nReading conflict records...")

with REJECTED_PATH.open("r", encoding="utf-8") as f:
    for line_number, line in enumerate(f, 1):
        if not line.strip():
            continue

        event = json.loads(line)

        for conflict in event.get("conflicts", []):
            vid = int(conflict["view_id"])
            ia = int(conflict["keypoint_a"])
            ib = int(conflict["keypoint_b"])

            if vid < 0 or vid >= len(views):
                invalid_pairs += 1
                invalid_reasons["view_id_out_of_range"] += 1
                continue

            view = views[vid]
            count = len(view.keypoints)

            if ia < 0 or ib < 0 or ia >= count or ib >= count:
                invalid_pairs += 1
                invalid_reasons["keypoint_index_out_of_range"] += 1
                continue

            if view.descriptors is None or len(view.descriptors) != count:
                invalid_pairs += 1
                invalid_reasons["descriptor_count_mismatch"] += 1
                continue

            pa = np.asarray(view.keypoints[ia], dtype=np.float64)
            pb = np.asarray(view.keypoints[ib], dtype=np.float64)
            da = np.asarray(view.descriptors[ia], dtype=np.float64)
            db = np.asarray(view.descriptors[ib], dtype=np.float64)

            if not (np.isfinite(pa).all() and np.isfinite(pb).all()
                    and np.isfinite(da).all() and np.isfinite(db).all()):
                invalid_pairs += 1
                invalid_reasons["non_finite_values"] += 1
                continue

            sd = float(np.linalg.norm(pa - pb))
            dd = float(np.linalg.norm(da - db))

            spatial.append(sd)
            descriptor.append(dd)
            valid_pairs += 1
            per_view[vid] += 1

            if sd <= 0.5:
                distance_bands["spatial_le_0.5px"] += 1
            if sd <= 1.0:
                distance_bands["spatial_le_1px"] += 1
            if sd <= 2.0:
                distance_bands["spatial_le_2px"] += 1
            if sd <= 4.0:
                distance_bands["spatial_le_4px"] += 1

            if dd <= 0.1:
                descriptor_bands["descriptor_le_0.1"] += 1
            if dd <= 0.2:
                descriptor_bands["descriptor_le_0.2"] += 1
            if dd <= 0.3:
                descriptor_bands["descriptor_le_0.3"] += 1
            if dd <= 0.5:
                descriptor_bands["descriptor_le_0.5"] += 1
            if dd <= 0.75:
                descriptor_bands["descriptor_le_0.75"] += 1
            if dd <= 1.0:
                descriptor_bands["descriptor_le_1.0"] += 1

            if len(examples) < 20:
                examples.append({
                    "line": line_number,
                    "view_id": vid,
                    "keypoint_a": ia,
                    "keypoint_b": ib,
                    "spatial_distance_px": sd,
                    "rootsift_distance": dd,
                })

s = np.asarray(spatial, dtype=np.float64)
d = np.asarray(descriptor, dtype=np.float64)

def distribution(values):
    if len(values) == 0:
        return None
    return {
        "count": int(len(values)),
        "min": float(np.min(values)),
        "p10": float(np.percentile(values, 10)),
        "p25": float(np.percentile(values, 25)),
        "median": float(np.median(values)),
        "p75": float(np.percentile(values, 75)),
        "p90": float(np.percentile(values, 90)),
        "p99": float(np.percentile(values, 99)),
        "max": float(np.max(values)),
    }

spatial_descriptor_groups = {}
for threshold in [0.5, 1.0, 2.0, 4.0]:
    mask = s <= threshold
    spatial_descriptor_groups[str(threshold)] = {
        "pairs": int(mask.sum()),
        "descriptor_distribution": distribution(d[mask]),
    }

result = {
    "manifest": str(MANIFEST_PATH),
    "manifest_git_head": manifest.get("git_head"),
    "manifest_source_file_sha256": manifest.get("source_file_sha256"),
    "settings": settings,
    "affine_forced": True,
    "image_count": len(paths),
    "image_order": [p.name for p in paths],
    "feature_counts": {
        "min": int(min(feature_counts)),
        "median": int(np.median(feature_counts)),
        "max": int(max(feature_counts)),
        "total": int(sum(feature_counts)),
    },
    "conflict_pairs": {
        "valid": valid_pairs,
        "invalid": invalid_pairs,
        "invalid_reasons": dict(invalid_reasons),
    },
    "spatial_distance_px": distribution(s),
    "rootsift_descriptor_distance": distribution(d),
    "spatial_descriptor_groups": spatial_descriptor_groups,
    "spatial_bands": dict(distance_bands),
    "descriptor_bands": dict(descriptor_bands),
    "conflicts_by_view": dict(per_view),
    "examples": examples,
    "descriptor_note": "Distances are measured on view.descriptors after RootSIFT normalisation, not raw SIFT descriptors."
}

print("\n========== INDEX VALIDATION ==========")
print("Valid conflict pairs:", valid_pairs)
print("Invalid conflict pairs:", invalid_pairs)
print("Invalid reasons:", dict(invalid_reasons))

print("\n========== SPATIAL DISTANCE (PIXELS) ==========")
print(json.dumps(result["spatial_distance_px"], indent=2))

print("\n========== ROOTSIFT DESCRIPTOR DISTANCE ==========")
print(json.dumps(result["rootsift_descriptor_distance"], indent=2))

print("\n========== DESCRIPTOR DISTANCE BY SPATIAL PROXIMITY ==========")
print(json.dumps(spatial_descriptor_groups, indent=2))

print("\n========== DISTANCE BANDS ==========")
print("Spatial:", dict(distance_bands))
print("RootSIFT:", dict(descriptor_bands))

print("\n========== RESULT EXAMPLES ==========")
print(json.dumps(examples[:10], indent=2))

output = Path(__file__).resolve().parent.parent / "alignner_benchmark" / "results"
output = output / ("descriptor-audit-exact-" + Path(__file__).stem.rsplit("_", 1)[-1])
output.mkdir(parents=True, exist_ok=False)
result_path = output / "descriptor_audit.json"
result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

print("\nSaved:", result_path)
print("Audit complete. No production source files modified.")
