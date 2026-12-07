from pathlib import Path
from datetime import datetime
import cv2
import numpy as np

from src.sfm import IncrementalSfM

ROOT = Path(__file__).resolve().parent
DATASET = ROOT.parent / "real_photo_tests" / "object_01"

paths = sorted(DATASET.glob("*.jpg"))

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

print("Re-extracting original affine features...")
_, views = runner.extract([str(p) for p in paths])

targets = {
    10: [("A", 15257), ("B", 5866)],
    11: [("A", 11252), ("B", 6517)],
    37: [("A", 295), ("B", 31953)],
    38: [("B", 20377)],
}

outdir = ROOT.parent / "alignner_benchmark" / "results" / (
    "keypoint-conflict-visuals-" + datetime.now().strftime("%Y%m%d-%H%M%S")
)
outdir.mkdir(parents=True, exist_ok=False)

for view_id, observations in targets.items():
    view = views[view_id]
    image_path = Path(view.path)
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

    if image is None:
        raise RuntimeError(f"Could not read {image_path}")

    points = []
    for label, index in observations:
        if index >= len(view.keypoints):
            raise RuntimeError(
                f"Index {index} out of range in view {view_id}"
            )
        x, y = view.keypoints[index]
        points.append((label, index, float(x), float(y)))

    annotated = image.copy()

    for label, index, x, y in points:
        color = (0, 0, 255) if label == "A" else (255, 255, 0)
        center = (round(x), round(y))
        cv2.drawMarker(
            annotated, center, color,
            markerType=cv2.MARKER_CROSS,
            markerSize=35, thickness=3
        )
        cv2.circle(annotated, center, 18, color, 2)
        cv2.putText(
            annotated, f"{label}: kp {index}",
            (center[0] + 22, center[1] - 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2,
            cv2.LINE_AA
        )

    full_path = outdir / f"view_{view_id}_full.jpg"
    cv2.imwrite(str(full_path), annotated)

    # Crop around all target points, with enough context to compare locations.
    h, w = image.shape[:2]
    xs = [p[2] for p in points]
    ys = [p[3] for p in points]
    cx = round(sum(xs) / len(xs))
    cy = round(sum(ys) / len(ys))
    radius = 180

    x1, x2 = max(0, cx-radius), min(w, cx+radius)
    y1, y2 = max(0, cy-radius), min(h, cy+radius)
    crop = image[y1:y2, x1:x2].copy()

    for label, index, x, y in points:
        local = (round(x-x1), round(y-y1))
        color = (0, 0, 255) if label == "A" else (255, 255, 0)
        cv2.drawMarker(
            crop, local, color,
            markerType=cv2.MARKER_CROSS,
            markerSize=30, thickness=2
        )
        cv2.circle(crop, local, 12, color, 2)
        cv2.putText(
            crop, f"{label}:{index}",
            (local[0]+12, local[1]-12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2,
            cv2.LINE_AA
        )

    crop_path = outdir / f"view_{view_id}_crop.jpg"
    cv2.imwrite(str(crop_path), crop)

    print(f"\nView {view_id}: {image_path.name}")
    for label, index, x, y in points:
        print(f"  {label} keypoint {index}: ({x:.3f}, {y:.3f})")
    print("  Full:", full_path)
    print("  Crop:", crop_path)

print("\nVisual inspection files created:", outdir)
