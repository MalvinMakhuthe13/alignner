from pathlib import Path
import json
import cv2
import numpy as np

from src.sfm import IncrementalSfM

BASE = Path("..") / "alignner_benchmark" / "results"
PREFLIGHT = BASE / "track-preflight-B-component-trace-20261206"
DIAG = PREFLIGHT / "diagnostics"

DATASET = Path("..") / "real_photo_tests" / "object_01"
OUTPUT = DIAG / "collision-4016-26312-visuals"
OUTPUT.mkdir(parents=True, exist_ok=True)

events = json.loads(
    (DIAG / "collision-4016-26312-events.json").read_text(
        encoding="utf-8"
    )
)["events"]

conflicts = events[0]["conflicts"]

# Verify the original 40-image sorted ordering.
paths = sorted(
    p for p in DATASET.iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
)

if len(paths) != 40:
    raise RuntimeError(f"Expected 40 images, found {len(paths)}")

expected_views = {
    0: "20261028_144101.jpg",
    12: "20261028_144221.jpg",
    14: "20261028_144238.jpg",
    16: "20261028_144244(0).jpg",
    17: "20261028_144248(0).jpg",
    18: "20261028_144249(1).jpg",
    23: "20261028_144311.jpg",
    24: "20261028_144318(0).jpg",
    25: "20261028_144323.jpg",
    39: "20261028_144533(0).jpg",
}

for vid, expected in expected_views.items():
    actual = paths[vid].name
    if actual != expected:
        raise RuntimeError(
            f"View ordering mismatch at {vid}: {actual} != {expected}"
        )

# Match the original B preflight extraction settings.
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
    affine=True,
    guided=True,
    complete=True,
)

report = []
sheets = []

for c in conflicts:
    vid = int(c["view_id"])
    ia = int(c["keypoint_a"])
    ib = int(c["keypoint_b"])
    path = paths[vid]

    print(f"Extracting view {vid}: {path.name}")

    result = runner._features_one(path)

    if isinstance(result, str):
        raise RuntimeError(result)

    pts = result["pts"]

    if max(ia, ib) >= len(pts):
        raise RuntimeError(
            f"Keypoint index out of range in view {vid}: "
            f"{ia}, {ib}; recovered {len(pts)}"
        )

    pa = pts[ia]
    pb = pts[ib]
    distance = float(np.linalg.norm(pa - pb))

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Could not read {path}")

    # Full-resolution comparison image.
    marked = img.copy()

    xa, ya = np.round(pa).astype(int)
    xb, yb = np.round(pb).astype(int)

    cv2.drawMarker(
        marked, (xa, ya), (0, 255, 0),
        cv2.MARKER_CROSS, 35, 3
    )
    cv2.drawMarker(
        marked, (xb, yb), (0, 0, 255),
        cv2.MARKER_TILTED_CROSS, 35, 3
    )

    cv2.putText(
        marked, f"A: {ia}", (xa + 12, ya - 12),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2
    )
    cv2.putText(
        marked, f"B: {ib}", (xb + 12, yb + 28),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2
    )

    # Crop around both detections.
    radius = 180
    cx = int(round((xa + xb) / 2))
    cy = int(round((ya + yb) / 2))

    x1 = max(0, cx - radius)
    y1 = max(0, cy - radius)
    x2 = min(img.shape[1], cx + radius)
    y2 = min(img.shape[0], cy + radius)

    crop = img[y1:y2, x1:x2].copy()

    ca = (xa - x1, ya - y1)
    cb = (xb - x1, yb - y1)

    cv2.drawMarker(
        crop, ca, (0, 255, 0),
        cv2.MARKER_CROSS, 30, 2
    )
    cv2.drawMarker(
        crop, cb, (0, 0, 255),
        cv2.MARKER_TILTED_CROSS, 30, 2
    )

    crop = cv2.resize(
        crop, None, fx=2, fy=2,
        interpolation=cv2.INTER_CUBIC
    )

    label = (
        f"VIEW {vid} | A={ia} | B={ib} | "
        f"distance={distance:.3f}px"
    )

    cv2.putText(
        crop, label, (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
        (255, 255, 255), 2
    )

    stem = f"view-{vid:02d}"

    cv2.imwrite(str(OUTPUT / f"{stem}-full.jpg"), marked)
    cv2.imwrite(str(OUTPUT / f"{stem}-crop.jpg"), crop)

    sheets.append((vid, crop))

    report.append({
        "view_id": vid,
        "image": path.name,
        "keypoint_a": ia,
        "keypoint_b": ib,
        "coordinate_a": pa.tolist(),
        "coordinate_b": pb.tolist(),
        "distance_px": distance,
        "feature_count": len(pts),
        "coordinate_verification": "re-extracted; compare with original logs"
    })

# Contact sheet.
thumbs = []

for vid, crop in sheets:
    thumb = cv2.resize(crop, (480, 480))
    cv2.putText(
        thumb, f"VIEW {vid}", (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
        (255, 255, 255), 2
    )
    thumbs.append(thumb)

cell_w, cell_h = 480, 480
cols = 2
rows = (len(thumbs) + cols - 1) // cols

sheet = np.zeros(
    (rows * cell_h, cols * cell_w, 3),
    dtype=np.uint8
)

for i, thumb in enumerate(thumbs):
    y = (i // cols) * cell_h
    x = (i % cols) * cell_w
    sheet[y:y+cell_h, x:x+cell_w] = thumb

cv2.imwrite(str(OUTPUT / "contact-sheet.jpg"), sheet)

(OUTPUT / "keypoint-report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nCompleted.")
print("Output:", OUTPUT.resolve())
print("Views:", len(report))
print("Maximum recovered keypoint count:", max(
    r["feature_count"] for r in report
))
print("Contact sheet:", OUTPUT / "contact-sheet.jpg")
