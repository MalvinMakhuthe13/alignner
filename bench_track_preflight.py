import argparse
import json
from pathlib import Path

from src.sfm import IncrementalSfM
from src.track_diagnostics import TrackDiagnostics

ROOT = Path(__file__).resolve().parent
DATASET = ROOT.parent / "real_photo_tests" / "object_01"
RESULTS = ROOT.parent / "alignner_benchmark" / "results"

EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}

# Match the exact December benchmark image discovery and ordering.
paths = sorted(
    p for p in DATASET.iterdir()
    if p.is_file() and p.suffix.lower() in EXTS
)

if len(paths) != 40:
    raise RuntimeError(f"Expected 40 images, found {len(paths)}")

parser = argparse.ArgumentParser()
parser.add_argument("--output-dir", required=True)
args = parser.parse_args()

outdir = Path(args.output_dir)
if not outdir.is_absolute():
    outdir = ROOT / outdir

outdir.mkdir(parents=True, exist_ok=False)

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

# December B's statistics came from the affine=True retry.
runner.affine = True

diagnostics = TrackDiagnostics(str(outdir / "diagnostics"), [str(p) for p in paths], runner)

print("TRACK-ONLY PREFLIGHT")
print("Images:", len(paths))
print("Dataset:", DATASET)
print("Affine retry:", runner.affine)
print("Output:", outdir)

cams, views = runner.extract([str(p) for p in paths])

if len(views) != 40:
    raise RuntimeError(f"Expected 40 extracted views, got {len(views)}")

print("Extracted views:", len(views))

pairs = runner.match(cams, views)
print("Verified pairs:", len(pairs))

tracks = runner.build_tracks(views, pairs, diagnostics=diagnostics)

stats = dict(IncrementalSfM._last_track_build_stats)

result = {
    "mode": "track_builder_only",
    "affine": True,
    "images": len(paths),
    "extracted_views": len(views),
    "verified_pairs": len(pairs),
    "track_builder_stats": stats,
    "image_order": [p.name for p in paths],
}

(outdir / "preflight_result.json").write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)

diagnostics.stage_snapshot("after_track_build", tracks, views, cams)

print("\nTRACK BUILDER COUNTERS")
print(json.dumps(stats, indent=2))
print("\nSaved:", outdir / "preflight_result.json")

