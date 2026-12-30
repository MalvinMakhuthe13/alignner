"""
Command-line alignment: a folder of photos → a COLMAP folder for Brush.

    python align.py photos/ out/
    python align.py photos/ out/ --features 12000 --focal 3100
    python align.py drone/ out/ --gps --level z --clean
    python align.py photos/ out/ --dense        # dense, object-shaped cloud for Brush
    python align.py photos/ out/ --dense --brush 300000   # even, gap-filled start for Brush
    python align.py photos/ out/ --dense --fill-hidden     # + fill the side nobody filmed (symmetric objects)

The output folder contains images/ and sparse/0/ (binary + text) and
sparse_points.ply. Open it in Brush to train the splat.
"""
import argparse
import json
import logging
import sys
from pathlib import Path

from src.sfm import IncrementalSfM, export_colmap

EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", help="folder of photos")
    ap.add_argument("out", help="output COLMAP folder")
    ap.add_argument("--detector", default="sift", choices=["sift", "orb"])
    ap.add_argument("--features", type=int, default=16000)
    ap.add_argument("--ratio", type=float, default=0.8)
    ap.add_argument("--min-inliers", type=int, default=30)
    ap.add_argument("--focal", type=float, default=None, help="focal length in pixels (default: EXIF, then refined)")
    ap.add_argument("--exhaustive-limit", type=int, default=60)
    ap.add_argument("--window", type=int, default=12)
    ap.add_argument("--scalable", choices=["auto", "on", "off"], default=None,
                    help="scalable route for big sets (auto: from 100 photos)")
    ap.add_argument("--feature-cap", type=int, default=None,
                    help="features per photo on the scalable route (default: chosen automatically, 0: no cap)")
    ap.add_argument("--disk-features", choices=["auto", "on", "off"], default=None,
                    help="keep features on disk on the scalable route")
    ap.add_argument("--clusters", choices=["auto", "on", "off"], default=None,
                    help="build the model in overlapping parts and join them")
    ap.add_argument("--level", choices=["y", "z"], help="level the scene: y-up (Fumoca/Brush) or z-up (RealityScan/Blender), and centre it")
    ap.add_argument("--gps", action="store_true", help="scale to metres and orient east-north-up from photo GPS")
    ap.add_argument("--clean", action="store_true", help="drop stray sparse points (statistical outliers)")
    ap.add_argument("--dense", action="store_true", help="build a dense cloud (looks like the object) and start Brush from it")
    ap.add_argument("--brush", type=int, default=0, metavar="N",
                    help="start Brush from an even, cleaned, gap-filled cloud of about N points (uses --dense if given)")
    ap.add_argument("--fill-hidden", action="store_true",
                    help="symmetric objects (cars, bottles…): fill the side nobody filmed with mirrored cameras; "
                         "writes an object-only, Brush-ready folder next to OUT (OUT_filled)")
    ap.add_argument("--object-first", action="store_true",
                    help="photos of one object from different setups (days, places, distances, zoom; put each "
                         "setup in its own subfolder or name group): cut the object out of every photo first, "
                         "then line up only the object, so the setups join on it and not on the room")
    ap.add_argument("--diagnostics", metavar="DIR", help="save matching/track diagnostics to DIR (results unchanged)")
    ap.add_argument("-q", "--quiet", action="store_true")
    a = ap.parse_args(argv)

    logging.basicConfig(level=logging.WARNING if a.quiet else logging.INFO, format="%(message)s")
    folder = Path(a.images).expanduser()
    if not folder.is_dir():
        print(f"Photo folder not found: {folder}\n"
              "Tip: in File Explorer, open your photo folder, click the address bar, copy the path "
              "and paste it here in quotes.", file=sys.stderr)
        return 2
    paths = sorted(str(p) for p in folder.iterdir() if p.suffix.lower() in EXTS)
    if a.object_first:      # one subfolder per setup is the clearest way to say which is which
        paths += sorted(str(p) for d in sorted(folder.iterdir()) if d.is_dir()
                        for p in d.iterdir() if p.suffix.lower() in EXTS)
    if len(paths) < 2:
        print(f"Found {len(paths)} photo(s) in {folder}; need at least two (.jpg, .png, .tif, .webp).", file=sys.stderr)
        return 2
    if a.object_first:
        from src.object_first import contact_sheet, object_first
        cut_dir = Path(str(Path(a.out).expanduser()).rstrip("/\\") + "_cutouts")
        print(f"Cutting the object out of {len(paths)} photos ...")
        try:
            of = object_first(paths, str(cut_dir), progress=None if a.quiet else
                              (lambda f, m: print(f"\r{m[:70]:70s}", end="", flush=True)))
        except ValueError as e:
            print("\n" + str(e), file=sys.stderr)
            return 1
        contact_sheet(of, str(cut_dir / "_cutouts.jpg"))
        print("\n" + of.summary() + f" -> {cut_dir}")
        paths = of.paths
    print(f"Aligning {len(paths)} photos from {folder} ...")
    sfm = IncrementalSfM(detector=a.detector, max_features=a.features, ratio=a.ratio, min_inliers=a.min_inliers,
                         focal_px=a.focal, exhaustive_limit=a.exhaustive_limit, sequential_window=a.window,
                         diagnostics_dir=a.diagnostics, scalable=a.scalable, feature_cap=a.feature_cap,
                         disk_features=a.disk_features, clusters=a.clusters)
    try:
        rec = sfm.run(paths)
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 1
    from src import scene_tools as T
    if a.gps:
        try:
            print("GPS:", T.georeference_from_gps(rec))
        except ValueError as e:
            print(f"GPS skipped: {e}", file=sys.stderr)
    if a.level:
        T.level_scene(rec, up_axis=a.level)
    if a.clean:
        print(f"Removed {T.clean_points(rec):,} stray points")
    extra = None
    # save the alignment first: the dense and Brush steps are the heavy ones, and if
    # one of them runs out of memory the finished alignment must not be lost with it
    info = export_colmap(rec, a.out)
    n_comp = info.get("components", 1)
    where = "sparse/0" if n_comp == 1 else f"sparse/0 … sparse/{n_comp - 1}"
    print(f"Saved the alignment to {a.out} ({where}, {info.get('points', len(rec.points)):,} points)", flush=True)
    if a.dense:
        from src.dense import densify, write_ply
        cloud = densify(rec)
        extra = (cloud.points, cloud.colors)
        Path(a.out).mkdir(parents=True, exist_ok=True)
        write_ply(str(Path(a.out) / "dense_points.ply"), cloud, rec=rec)
        print(f"Dense cloud: {len(cloud):,} points from {cloud.pairs_used} photo pairs")
    if a.brush:
        from src.dense import brush_cloud, write_ply, DenseCloud
        import numpy as np
        P, C, binfo = brush_cloud(rec, cloud if a.dense else None, target=a.brush)
        extra = (P, C)
        Path(a.out).mkdir(parents=True, exist_ok=True)
        write_ply(str(Path(a.out) / "brush_points.ply"), DenseCloud(points=P, colors=C, support=np.zeros(len(P), np.int32), pairs_used=0),
                  rec=rec, source=cloud if a.dense else None)
        print(f"Brush-ready cloud: {binfo['points']:,} points ({binfo['gaps_filled']:,} gaps filled)")
    if extra is not None:   # add the dense/Brush points; the photos are already there
        info = export_colmap(rec, a.out, extra_points=extra, copy_images=False)
    if a.fill_hidden:
        from src.complete import fill_hidden_side, preview
        dst = str(Path(a.out).resolve()) + "_filled"
        try:
            fr = fill_hidden_side(a.out, dst, progress=None if a.quiet else (lambda f, m: print(f"\r{m:60s}", end="", flush=True)))
            if fr.out:
                preview(dst, str(Path(dst) / "fill_preview.jpg"))
            print()
            if fr.skipped:
                print(fr.skipped)
            else:
                print(f"Hidden side filled → {dst}: {fr.mirrored} mirrored cameras, seen all round "
                      f"{fr.coverage_before * 100:.0f}% → {fr.coverage_after * 100:.0f}% (open this folder in Brush)")
            info["fill"] = {k: v for k, v in fr.__dict__.items() if k != "info"}
        except ValueError as e:
            print(f"Couldn't fill the hidden side: {e}")
    print(json.dumps({**rec.stats(), **info}, indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
