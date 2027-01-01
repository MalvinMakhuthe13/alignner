"""Inspect COLMAP input clouds and generated Gaussian-splat geometry.

Run from the repository root:
    python tools/diagnostics/inspect_splat_geometry.py PATH/TO/COLMAP_DIR \
        --splats baseline.ply candidate.ply
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

# Make direct execution from the repository root reliable.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.splat_make as splat_make
from src.splat_eval import load_splats


def describe_array(label: str, values: np.ndarray) -> None:
    values = np.asarray(values)
    finite = np.isfinite(values)
    print(f"{label}: shape={values.shape}, dtype={values.dtype}")
    if values.size and finite.any():
        clean = values[finite]
        print(
            "  min/median/p95/max:",
            np.array2string(
                np.percentile(clean, [0, 50, 95, 100]), precision=6
            ),
        )
    if not finite.all():
        print(f"  non-finite values: {int((~finite).sum()):,}")


def inspect_clouds(export_dir: Path) -> None:
    print("\n=== INPUT CLOUDS ===")
    scene = splat_make.load_colmap(str(export_dir))
    print(f"Registered images: {len(scene.names):,}")
    print(f"COLMAP points3D: {len(scene.xyz):,}")
    describe_array("COLMAP XYZ", scene.xyz)

    for filename in ("dense_points.ply", "brush_points.ply"):
        path = export_dir / filename
        print(f"\n{filename}: {'present' if path.is_file() else 'missing'}")
        if not path.is_file():
            continue
        print(f"  file size: {path.stat().st_size / 1e6:.2f} MB")
        try:
            points, colours, normals = splat_make.read_point_ply_full(str(path))
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"  read failed: {exc}")
            continue
        print(f"  point count: {len(points):,}")
        describe_array("  XYZ", points)
        if colours is not None:
            describe_array("  RGB", colours)
        if normals is not None:
            describe_array("  normals", normals)
        print(
            "  denser than COLMAP:",
            len(points) > len(scene.xyz),
        )


def inspect_splats(paths: list[Path]) -> None:
    print("\n=== GENERATED SPLATS ===")
    for path in paths:
        print(f"\n--- {path} ---")
        if not path.is_file():
            print("MISSING")
            continue
        print(f"File size: {path.stat().st_size / 1e6:.2f} MB")
        splats = load_splats(str(path))
        xyz = np.asarray(splats["xyz"])
        scales = np.asarray(splats["scale"])  # loader returns linear scales
        alpha = np.asarray(splats["alpha"])

        print(f"Splat count: {len(xyz):,}")
        describe_array("XYZ", xyz)
        describe_array("Linear scales", scales)
        describe_array("Opacity alpha", alpha)

        if len(xyz):
            print("XYZ bounding box extent:", np.ptp(xyz, axis=0))
            print(
                "Splats with any scale > 10x median:",
                int(
                    np.any(
                        scales > 10.0 * np.maximum(np.median(scales, axis=0), 1e-12),
                        axis=1,
                    ).sum()
                ),
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("colmap_dir", type=Path, help="Exported COLMAP directory")
    parser.add_argument(
        "--splats", nargs="*", type=Path, default=[],
        help="Generated PLY files to inspect",
    )
    args = parser.parse_args()

    if not args.colmap_dir.is_dir():
        parser.error(f"COLMAP directory does not exist: {args.colmap_dir}")

    inspect_clouds(args.colmap_dir)
    inspect_splats(args.splats)


if __name__ == "__main__":
    main()
