from pathlib import Path
import cv2
import json

from src.sfm import IncrementalSfM

ROOT = Path(__file__).resolve().parent
DATASET = ROOT.parent / "real_photo_tests" / "object_01"
RESULTS = ROOT.parent / "alignner_benchmark" / "results"
OUT = RESULTS / "keypoint-inspection-20261206"

OUT.mkdir(parents=True, exist_ok=False)

paths = sorted(
    p for p in DATASET.iterdir()
    if p.is_file() and p.suffix.lower() in {
        ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"
    }
)

if len(paths) != 40:
    raise RuntimeError(f"Expected 40 images, found {len(paths)}")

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

print("Re-extracting SIFT features using preflight settings...")
cams, views = runner.extract([str(p) for p in paths])

if len(views) != 40:
    raise RuntimeError(f"Expected 40 views, got {len(views)}")

# Keypoint IDs captured from the rejected component merge.
targets = {
    10: [(15257, "A"), (5866, "B")],
    11: [(11252, "A"), (6517, "B")],
    37: [(295, "A"), (31953, "B")],
    38: [(20377, "B")],
}

manifest = []
errors = []

for view_id, entries in targets.items():
    path = paths[view_id]
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)

    if image is None:
        raise RuntimeError(f"Could not read image: {path}")

    keypoints = views[view_id].keypoints
    height, width = image.shape[:2]
    annotated = image.copy()

    print(f"\nView {view_id}: {path.name}")
    print(f"Extracted keypoints: {len(keypoints)}")

    for kp_id, component in entries:
        if kp_id < 0 or kp_id >= len(keypoints):
            message = (
                f"View {view_id}, keypoint {kp_id}: "
                f"OUT OF RANGE (only {len(keypoints)} keypoints)"
            )
            print("ERROR:", message)
            errors.append(message)
            continue

        kp = keypoints[kp_id]
        x, y = kp.pt
        x, y = int(round(x)), int(round(y))

        color = (0, 165, 255) if component == "A" else (255, 180, 0)

        cv2.circle(annotated, (x, y), 24, color, 3)
        cv2.drawMarker(
            annotated, (x, y), color,
            cv2.MARKER_CROSS, 30, 2
        )
        cv2.putText(
            annotated, f"{component}:{kp_id}",
            (x + 25, y - 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2,
            cv2.LINE_AA
        )

        # Save a separate zoomed crop around this exact keypoint.
        radius = 180
        x1, y1 = max(0, x-radius), max(0, y-radius)
        x2, y2 = min(width, x+radius), min(height, y+radius)

        crop = image[y1:y2, x1:x2].copy()
        cx, cy = x-x1, y-y1

        cv2.circle(crop, (cx, cy), 18, color, 3)
        cv2.drawMarker(
            crop, (cx, cy), color,
            cv2.MARKER_CROSS, 25, 2
        )
        cv2.putText(
            crop, f"{component}:{kp_id}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
            0.8, color, 2, cv2.LINE_AA
        )

        crop = cv2.resize(
            crop, None, fx=2, fy=2,
            interpolation=cv2.INTER_CUBIC
        )

        crop_name = f"view{view_id}_{component}_{kp_id}_crop.jpg"
        cv2.imwrite(str(OUT / crop_name), crop)

        manifest.append({
            "view_id": view_id,
            "image": path.name,
            "component": component,
            "keypoint_id": kp_id,
            "x": float(kp.pt[0]),
            "y": float(kp.pt[1]),
            "response": float(kp.response),
            "size": float(kp.size),
            "angle": float(kp.angle),
            "crop": crop_name,
        })

        print(
            f"  {component}:{kp_id} "
            f"position=({x},{y}) "
            f"response={kp.response:.4f}"
        )

    annotated_name = f"view{view_id}_annotated.jpg"
    cv2.imwrite(str(OUT / annotated_name), annotated)

    print("  Saved:", annotated_name)

(OUT / "keypoint_manifest.json").write_text(
    json.dumps({
        "feature_settings": {
            "detector": "sift",
            "max_features": 16000,
            "feature_max_side": 2400,
        },
        "targets": manifest,
        "errors": errors,
    }, indent=2),
    encoding="utf-8"
)

print("\nInspection output:", OUT)
print("Successfully located:", len(manifest), "of 7 keypoints")

if errors:
    print("\nWARNING: Some keypoint IDs could not be reproduced.")
    print("Do not interpret the visualisations as a complete trace.")
else:
    print("\nAll seven keypoint indices were found.")
