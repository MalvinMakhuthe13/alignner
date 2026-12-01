"""Compare classical and learned feature backends on one real photo set.

Example:
    python scripts/compare_matchers.py photos/ --detectors sift disk --features 4000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sfm import IncrementalSfM

EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", help="folder containing one capture")
    parser.add_argument("--detectors", nargs="+", choices=["sift", "orb", "disk"],
                        default=["sift", "disk"])
    parser.add_argument("--features", type=int, default=4000)
    parser.add_argument("--max-side", type=int, default=1600)
    parser.add_argument("--out", default="alignner_matcher_comparison.json")
    args = parser.parse_args(argv)

    folder = Path(args.images).expanduser()
    if not folder.is_dir():
        parser.error(f"Photo folder not found: {folder}")
    paths = sorted(str(p) for p in folder.iterdir() if p.suffix.lower() in EXTS)
    if len(paths) < 2:
        parser.error(f"Need at least two readable image files; found {len(paths)}.")

    results = {
        "images": len(paths),
        "features_per_image_requested": args.features,
        "feature_max_side": args.max_side,
        "backends": {},
    }
    for detector in args.detectors:
        started = time.perf_counter()
        try:
            def report_progress(fraction, message):
                print(f"  [{detector}] {fraction:5.1%} {message}")

            sfm = IncrementalSfM(
                detector=detector,
                max_features=args.features,
                feature_max_side=args.max_side,
                progress=report_progress,
            )
            rec = sfm.run(paths)
            item = {
                "status": "ok",
                "runtime_seconds": round(time.perf_counter() - started, 3),
                **rec.stats(),
                "registered_images": [Path(v.path).name for v in rec.registered_views],
                "unregistered_images": [
                    Path(v.path).name for v in rec.views if not v.registered
                ],
                "log": rec.log,
            }
        except Exception as exc:  # report one backend failure without hiding the other
            item = {
                "status": "error",
                "runtime_seconds": round(time.perf_counter() - started, 3),
                "error": f"{type(exc).__name__}: {exc}",
            }
        results["backends"][detector] = item
        print(f"{detector}: {item['status']} · {item['runtime_seconds']:.1f}s")
        if item["status"] == "ok":
            print(
                f"  registered {item['registered']}/{item['images']} · "
                f"{item['points']:,} points · "
                f"{item['mean_reprojection_error_px'] or 0:.2f}px mean reprojection"
            )
        else:
            print(f"  {item['error']}")

    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Comparison report: {out.resolve()}")
    return 0 if any(x["status"] == "ok" for x in results["backends"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
