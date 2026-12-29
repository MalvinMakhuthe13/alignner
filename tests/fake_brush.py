#!/usr/bin/env python3
"""Stand-in for Brush in tests: same command line and log lines, no graphics card.

FAKE_BRUSH_STYLE=old   → Brush 0.3 flag names (--total-steps), else newer (--total-train-iters)
FAKE_BRUSH_FAIL=1      → stops with an error halfway
FAKE_BRUSH_SLOW=s      → seconds per logged step (to test stopping)
FAKE_BRUSH_NO_RESUME=1 → a Brush without --start-iter (can't count on from an earlier run)
FAKE_BRUSH_OOM_ABOVE=px → runs out of memory when asked for photos larger than px
FAKE_BRUSH_HANG=1      → stops moving after the first logged step
FAKE_BRUSH_MORE=1      → also offers --growth-stop-iter and --subsample-points
Writes what it was given to FAKE_BRUSH_RECORD (json) if set. Exports small but real
splat .ply files (one splat per starting point) so Alignner can read them back.
"""
import json
import os
import struct
import sys
import time
from pathlib import Path

OLD = os.environ.get("FAKE_BRUSH_STYLE") == "old"
STEPS = "--total-steps" if OLD else "--total-train-iters"
FLAGS = [STEPS, "--max-resolution", "--eval-split-every", "--eval-every", "--export-every", "--export-path",
         "--export-name", "--with-viewer"]
RESUME = not os.environ.get("FAKE_BRUSH_NO_RESUME")
if RESUME:
    FLAGS.append("--start-iter")
if os.environ.get("FAKE_BRUSH_MORE"):
    FLAGS += ["--growth-stop-iter", "--subsample-points"]


def points(data: Path):
    pts = []
    txt = data / "sparse" / "0" / "points3D.txt"
    if txt.exists():
        for line in txt.read_text().splitlines():
            if line and not line.startswith("#"):
                v = line.split()
                pts.append(tuple(float(x) for x in v[1:4]) + tuple(int(x) for x in v[4:7]))
    return pts or [(0.0, 0.0, 0.0, 128, 128, 128)]


def write_ply(path: Path, pts):
    props = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
             "rot_0", "rot_1", "rot_2", "rot_3"]
    head = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(pts)}\n" + \
        "".join(f"property float {p}\n" for p in props) + "end_header\n"
    with open(path, "wb") as f:
        f.write(head.encode())
        for x, y, z, r, g, b in pts:
            dc = [(c / 255 - 0.5) / 0.28209479 for c in (r, g, b)]
            f.write(struct.pack("<14f", x, y, z, *dc, 2.0, -3.5, -3.5, -3.5, 1, 0, 0, 0))


def main(a):
    if "--help" in a:
        print("Brush - universal splats\n\nUsage: brush_app [OPTIONS] [PATH_OR_URL]\n\nOptions:")
        for f in FLAGS:
            print(f"      {f} <VALUE>")
        print("\nModel Options:\n      --sh-degree <SH_DEGREE>\n          SH degree of splats\n\n"
              "          [default: 3]\n\nRefine options:\n      --max-splats <MAX_SPLATS>\n"
              "          Max nr. of splats\n\n          [default: 10000000]\n\nTraining options:\n"
              "      --lr-mean <LR_MEAN>\n          Start learning rate for the mean parameters\n\n"
              "          [default: 2e-5]\n\n"
              "      --lr-mean-end <LR_MEAN_END>\n          End learning rate for the mean parameters\n\n"
              "          [default: 1e-6]\n\n"
              "      --lr-scale <LR_SCALE>\n          Learning rate for the scale parameters\n\n"
              "          [default: 1e-2]\n\n"
              "      --lr-scale-end <LR_SCALE_END>\n          End learning rate for the scale parameters\n\n"
              "          [default: 6e-3]\n")
        return 0
    if "--version" in a:
        print("brush_app 0.3.0" if OLD else "brush_app 1.0.0")
        return 0
    if not a:                                   # the app with its window, nothing loaded
        if os.environ.get("FAKE_BRUSH_RECORD"):
            Path(os.environ["FAKE_BRUSH_RECORD"]).write_text(json.dumps({"args": a, "cwd": os.getcwd()}))
        time.sleep(30)
        return 0
    opt = {a[i]: a[i + 1] for i in range(1, len(a) - 1) if a[i].startswith("--") and not a[i + 1].startswith("--")}
    if STEPS not in opt:
        print("error: unexpected argument found", file=sys.stderr)
        return 2
    data = Path(a[0])
    steps, every = int(opt[STEPS]), int(opt.get("--export-every", 5000))
    out = Path(opt["--export-path"])
    if os.environ.get("FAKE_BRUSH_RECORD"):
        Path(os.environ["FAKE_BRUSH_RECORD"]).write_text(json.dumps(
            {"args": a, "files": sorted(str(p.relative_to(data)) for p in data.rglob("*") if p.is_file()),
             "cwd": os.getcwd()}))
    print("[INFO  brush_cli] Starting up", flush=True)
    print("[INFO  brush_cli] Completed loading.", flush=True)
    pts = points(data)
    slow = float(os.environ.get("FAKE_BRUSH_SLOW", "0"))
    start = int(opt.get("--start-iter", 0))
    if start and not RESUME:
        print("error: unexpected argument '--start-iter' found", file=sys.stderr)
        return 2
    for it in range(start + 1, steps + 1):
        if it % 200 == 0:
            print(f"[INFO  brush_cli] Refine iter {it}, {len(pts) * (1 + it // 1000)} splats.", flush=True)
            if slow:
                time.sleep(slow)
            if os.environ.get("FAKE_BRUSH_HANG"):
                time.sleep(60)
        oom = int(os.environ.get("FAKE_BRUSH_OOM_ABOVE") or 0)
        if oom and int(opt.get("--max-resolution", 0)) > oom and it == start + 450:
            print("thread 'main' panicked at cubecl-wgpu: Out of Memory", flush=True)
            return 101
        if os.environ.get("FAKE_BRUSH_FAIL") and it == steps // 2:
            print("❌ Encountered an error", flush=True)
            print("Error: out of graphics memory", flush=True)
            return 1
        if it % every == 0 or it == steps:
            out.mkdir(parents=True, exist_ok=True)
            write_ply(out / opt.get("--export-name", "export_{iter}.ply").replace("{iter}", f"{it:0{len(str(steps))}d}"), pts)
    if "--eval-split-every" in opt:
        print(f"[INFO  brush_cli] Eval iter {steps}: PSNR 27.5, ssim 0.91", flush=True)
    print("[INFO  brush_cli] Done training! Took 1s.", flush=True)
    if "--with-viewer" in a:                    # the window stays open until the person closes it
        time.sleep(30)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
