#!/usr/bin/env python3
"""Make Gaussian splats from a COLMAP folder (images/ + sparse/0/) — CPU, no training.

    python make_splats.py path/to/colmap_folder splats.ply [--all-views]

By default every 8th photo is held out so score_splats.py can test the result
fairly against other trainers (Brush, gsplat, Postshot …) on the same folder.
"""
import argparse, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.splat_make import load_colmap, make_splats, split_views, write_splat_ply  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("colmap"); ap.add_argument("out")
ap.add_argument("--all-views", action="store_true", help="use every photo (no held-out scoring views)")
ap.add_argument("--polish", type=int, default=0, metavar="STEPS",
                help="polish colour/opacity/size against the training photos (CPU; ~5 s per step for 1M splats)")
ap.add_argument("--polish-width", type=int, default=480)
ap.add_argument("--polish-crop", type=int, default=200, help="train on random crops this size (0 = whole photo)")
a = ap.parse_args()
t = time.time()
scene = load_colmap(a.colmap)
train, test = split_views(len(scene.names), 0 if a.all_views else 8)
sp = make_splats(scene, train, progress=lambda f, m: print(f"\r{m:60s}", end="", flush=True))
if a.polish:
    from src.splat_polish import polish  # noqa: E402
    sp = polish(scene, sp, train, steps=a.polish, width=a.polish_width, crop=a.polish_crop,
                progress=lambda f, m: print(f"\r{m:60s}", end="", flush=True))
write_splat_ply(a.out, sp)
print(f"\n{len(sp['xyz']):,} splats from {len(train)} photos ({len(test)} held out) in {time.time() - t:.0f} s → {a.out}")
