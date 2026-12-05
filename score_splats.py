#!/usr/bin/env python3
"""Score splat files on the photos held out from training (every 8th, the 3DGS standard).

    python score_splats.py path/to/colmap_folder alignner=ours.ply brush=brush.ply [--save compare_dir]

Prints PSNR (dB, higher is better) and SSIM (0-1, higher is better) per file,
and optionally saves photo | render | render … images for each held-out view.
"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.splat_make import load_colmap  # noqa: E402
from src.splat_eval import score  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("colmap"); ap.add_argument("splats", nargs="+", help="name=path.ply (or just path.ply)")
ap.add_argument("--save"); ap.add_argument("--width", type=int, default=640)
a = ap.parse_args()
files = {}
for s in a.splats:
    name, _, path = s.partition("=") if "=" in s else (Path(s).stem, "", s)
    files[name] = path
res = score(load_colmap(a.colmap), files, save_dir=a.save, width=a.width)
print(f"{'splat':20s} {'PSNR dB':>8s} {'SSIM':>6s} {'covered PSNR':>13s} {'coverage':>9s} {'splats':>10s}")
for n, r in sorted(res.items(), key=lambda x: -x[1]["psnr"]):
    print(f"{n:20s} {r['psnr']:8.2f} {r['ssim']:6.3f} {r['psnr_covered']:13.2f} {r['coverage']:9.1%} {r['splats']:>10,}")
print("PSNR / SSIM: whole photo (standard). covered PSNR: only where the splats draw; coverage: how much they draw.")
