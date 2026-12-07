from pathlib import Path
from src.sfm import IncrementalSfM

ROOT = Path(__file__).resolve().parent
DATASET = ROOT.parent / "real_photo_tests" / "object_01"

paths = sorted(DATASET.glob("*.jpg"))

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

# Match the original December 6 preflight configuration.
runner.affine = True

print("Affine enabled:", runner.affine)
print("Extracting features using original preflight settings...")

cams, views = runner.extract([str(p) for p in paths])

targets = {
    10: [15257, 5866],
    11: [11252, 6517],
    37: [295, 31953],
    38: [20377],
}

for view_id, indices in targets.items():
    view = views[view_id]
    kp = view.keypoints

    print(f"\nVIEW {view_id}: {Path(view.path).name}")
    print("Keypoints:", len(kp))
    print("Descriptors:", view.descriptors.shape)

    for index in indices:
        if index < len(kp):
            print(f"  Keypoint {index}: {kp[index]}")
        else:
            print(f"  Keypoint {index}: OUT OF RANGE")

print("\nFeature inspection complete.")
