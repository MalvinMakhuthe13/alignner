"""
Run Brush (the open-source splat trainer) from inside Alignner.

Brush trains on this computer's graphics, exactly as when you open the folder in
Brush yourself. Alignner only starts it without its window, hands it the export
folder, follows its progress and brings the finished splat back. Nothing is
faster than running Brush by hand; the gain is that nothing has to be exported,
unzipped or opened in between.

    python -m src.brush_run EXPORT_FOLDER [--steps 30000] [--brush PATH]

Brush versions differ in their command-line names (0.3 has --total-steps, newer
builds --total-train-iters), so the flags are read from `brush --help` each time.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import queue
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

HOME = Path(os.environ.get("ALIGNNER_HOME", Path.home() / ".alignner"))
SETTINGS = HOME / "settings.json"
BRUSH_DIR = HOME / "brush"                      # where "Get Brush" puts it
RELEASES = "https://github.com/ArthurBrussee/brush/releases"
NAMES = ["brush_app", "brush", "brush-app", "brush-cli"]   # release binary, cargo builds, newer headless build
IS_WIN = os.name == "nt"

Progress = Callable[[float, str], None]


class BrushError(RuntimeError):
    """Brush couldn't be found, didn't start, or stopped with an error."""


# ───────────────────────────────────────────── finding Brush
def _settings() -> dict:
    try:
        return json.loads(SETTINGS.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def remember(path: str) -> None:
    """Keep the Brush you picked for next time."""
    s = _settings()
    s["brush_path"] = str(path)
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS.write_text(json.dumps(s, indent=2), encoding="utf-8")


def _is_exe(p: Path) -> bool:
    return p.is_file() and (IS_WIN or os.access(p, os.X_OK))


def _exe_in(folder: Path, depth: int, any_folder: bool = False) -> Optional[Path]:
    """A Brush program somewhere in folder (a few levels down: unzipped releases nest).
    Only folders with "brush" in their name are searched, unless any_folder (Alignner's own)."""
    if not folder.is_dir():
        return None
    want = {n + (".exe" if IS_WIN else "") for n in NAMES}
    try:
        for p in sorted(folder.iterdir()):
            if p.name.lower() in want and _is_exe(p):
                return p
        if depth > 0:
            for p in sorted(folder.iterdir()):
                if p.is_dir() and (any_folder or "brush" in p.name.lower()):
                    hit = _exe_in(p, depth - 1, any_folder)
                    if hit:
                        return hit
    except OSError:
        pass
    return None


def candidates() -> Iterable[Path]:
    """Where Brush usually ends up, most likely first."""
    env = os.environ.get("ALIGNNER_BRUSH")
    if env:
        yield Path(env)
    saved = _settings().get("brush_path")
    if saved:
        yield Path(saved)
    for n in NAMES:
        w = shutil.which(n)
        if w:
            yield Path(w)
    hit = _exe_in(BRUSH_DIR, 3, any_folder=True)
    if hit:
        yield hit
    home = Path.home()
    places = [home / "Downloads", home / "Desktop", home / "Documents", home / "Applications", home / ".cargo" / "bin"]
    if IS_WIN:
        places += [Path(os.environ.get(k, "")) for k in ("LOCALAPPDATA", "ProgramFiles")]
        places += [Path(os.environ.get("LOCALAPPDATA", "")) / "Programs"]
    for pl in places:
        hit = _exe_in(pl, 2) if str(pl) not in ("", ".") else None
        if hit:
            yield hit


def find_brush() -> Optional[str]:
    for p in candidates():
        if p.is_dir():
            p = _exe_in(p, 3, any_folder=True) or p
        if _is_exe(p):
            return str(p)
    return None


# ───────────────────────────────────────────── what this Brush understands
@dataclass
class BrushInfo:
    exe: str
    version: str
    flags: set

    @property
    def steps_flag(self) -> str:
        return "--total-train-iters" if "--total-train-iters" in self.flags else "--total-steps"


def _run_quiet(cmd: List[str], timeout: float = 30) -> str:
    kw = {"creationflags": 0x08000000} if IS_WIN else {}   # CREATE_NO_WINDOW: no console flashing up
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, errors="replace", **kw)
    return (r.stdout or "") + (r.stderr or "")


def inspect(exe: str) -> BrushInfo:
    if not exe or not _is_exe(Path(exe)):
        raise BrushError(f"Brush wasn't found at {exe!r}.")
    try:
        help_text = _run_quiet([exe, "--help"])
        version = _run_quiet([exe, "--version"]).strip().splitlines()
    except (OSError, subprocess.TimeoutExpired) as e:
        raise BrushError(f"Brush didn't start ({e}).") from e
    flags = set(re.findall(r"(--[a-z][a-z0-9-]+)", help_text))
    if "--export-path" not in flags or not ({"--total-steps", "--total-train-iters"} & flags):
        raise BrushError("That program doesn't look like Brush (its help has no training options). "
                         "Pick brush_app from Brush's release download.")
    return BrushInfo(exe=exe, version=version[0] if version else "Brush", flags=flags)


# ───────────────────────────────────────────── the folder Brush trains on
def start_from_splats(splat_ply: str, out_ply: str, keep: int = 80_000) -> int:
    """A starting cloud for Brush from Alignner's own splats: the shape they already hold, thinned to `keep`
    (picked by opacity, the kept ones grown to cover the same surface). Brush then sharpens rather than guesses."""
    import numpy as np
    with open(splat_ply, "rb") as f:
        head = b""
        while True:
            line = f.readline()
            if not line:
                raise BrushError("Alignner's splat file looks cut short.")
            head += line
            if line.strip() == b"end_header":
                break
        lines = head.decode("ascii", "replace").splitlines()
        n = int(next(l for l in lines if l.startswith("element vertex")).split()[-1])
        props = [l.split()[-1] for l in lines if l.startswith("property")]
        if any(l.startswith("property") and l.split()[1] not in ("float", "float32") for l in lines):
            raise BrushError("Alignner's splat file isn't in the usual layout.")
        data = np.frombuffer(f.read(n * 4 * len(props)), np.float32).reshape(n, len(props)).copy()
    if n > keep and "opacity" in props:
        w = 1.0 / (1.0 + np.exp(-data[:, props.index("opacity")].astype(np.float64)))
        idx = np.random.default_rng(0).choice(n, keep, replace=False, p=w / w.sum())
        data = data[np.sort(idx)]
        for s in ("scale_0", "scale_1", "scale_2"):
            if s in props:
                data[:, props.index(s)] += 0.5 * np.log(n / keep)
    out = "\n".join(f"element vertex {len(data)}" if l.startswith("element vertex") else l for l in lines) + "\n"
    Path(out_ply).write_bytes(out.encode("ascii") + data.astype("<f4").tobytes())
    return len(data)


def stage(export_dir: str, run_dir: str, start_ply: Optional[str] = None) -> Path:
    """A clean copy of the export for Brush: images/, sparse/ and masks/ only.

    Brush treats any .ply in the folder as its starting cloud (newer builds pick the
    last one by name, which would be sparse_points.ply, not the Brush-ready cloud).
    Without them it starts from sparse/0/points3D, where Alignner already put the
    starting points chosen in ⑤. With start_ply (Alignner's own splats) it starts from those instead.
    Photos are linked, not copied, where the disk allows.
    """
    src, dst = Path(export_dir), Path(run_dir) / "data"
    if not (src / "sparse" / "0").is_dir() or not (src / "images").is_dir():
        raise BrushError("Prepare the export in ⑤ first (it needs images/ and sparse/0/).")
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    shutil.copytree(src / "sparse", dst / "sparse")
    for sub in ("images", "masks"):
        if not (src / sub).is_dir():
            continue
        for f in (src / sub).rglob("*"):
            if f.is_file():
                out = dst / sub / f.relative_to(src / sub)
                out.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(f, out)
                except OSError:
                    shutil.copy2(f, out)
    if start_ply:
        start_from_splats(start_ply, str(dst / "start.ply"))
    return dst


def build_command(info: BrushInfo, data_dir: str, out_dir: str, *, steps: int, max_resolution: int = 1920,
                  eval_every_nth_photo: int = 0, export_every: int = 0, extra: Optional[List[str]] = None) -> List[str]:
    cmd = [info.exe, str(data_dir), info.steps_flag, str(int(steps)),
           "--export-path", str(Path(out_dir).resolve()), "--export-name", "export_{iter}.ply",
           "--export-every", str(int(export_every or max(500, steps // 10)))]
    if "--max-resolution" in info.flags:
        cmd += ["--max-resolution", str(int(max_resolution))]
    if eval_every_nth_photo and "--eval-split-every" in info.flags:
        # same photos Alignner keeps out when scoring (every 8th by name), checked once at the end
        cmd += ["--eval-split-every", str(int(eval_every_nth_photo)), "--eval-every", str(int(steps))]
    return cmd + list(extra or [])


# ───────────────────────────────────────────── training
@dataclass
class BrushResult:
    ply: str
    steps: int
    seconds: float
    splats: int = 0
    psnr: Optional[float] = None
    ssim: Optional[float] = None
    version: str = ""
    log: List[str] = field(default_factory=list)


_REFINE = re.compile(r"Refine iter (\d+), (\d+) splats")
_EVAL = re.compile(r"Eval iter (\d+): PSNR ([\d.]+), ssim ([\d.]+)")
_EXPORT = re.compile(r"export_(\d+)\.ply$")


def _exports(out_dir: Path) -> Dict[int, Path]:
    return {int(m.group(1)): p for p in out_dir.glob("export_*.ply") if (m := _EXPORT.search(p.name))}


def _fmt(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600}h {sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m {sec % 60:02d}s"


def train(export_dir: str, run_dir: str, *, exe: Optional[str] = None, steps: int = 30_000,
          max_resolution: int = 1920, hold_out: bool = False, progress: Optional[Progress] = None,
          should_stop: Optional[Callable[[], bool]] = None, poll: float = 0.5,
          start_ply: Optional[str] = None) -> BrushResult:
    """Train the export in Brush, without its window, and return the finished splat."""
    p = progress or (lambda f, m: None)
    exe = exe or find_brush()
    if not exe:
        raise BrushError("Brush isn't installed on this computer yet. Use “Get Brush”, or pick brush_app yourself.")
    info = inspect(exe)
    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    out = run / "exports"
    if out.exists():
        shutil.rmtree(out)
    p(0.0, "Getting the photos ready for Brush…")
    data = stage(export_dir, str(run), start_ply=start_ply)
    cmd = build_command(info, str(data), str(out), steps=steps, max_resolution=max_resolution,
                        eval_every_nth_photo=8 if hold_out else 0)
    env = dict(os.environ, RUST_LOG="warn,brush_cli=info,brush_process=info,brush_dataset=info", NO_COLOR="1")
    kw = {"creationflags": 0x08000000} if IS_WIN else {}
    BRUSH_DIR.mkdir(parents=True, exist_ok=True)   # Brush keeps its graphics tuning here, so later runs start sooner
    t0 = time.time()
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                text=True, errors="replace", bufsize=1, env=env, cwd=str(BRUSH_DIR), **kw)
    except OSError as e:
        raise BrushError(f"Brush didn't start ({e}).") from e
    lines: "queue.Queue[str]" = queue.Queue()
    reader = threading.Thread(target=lambda: [lines.put(l.rstrip()) for l in proc.stdout], daemon=True)
    reader.start()
    st = {"iter": 0, "splats": 0, "psnr": None, "ssim": None, "loading": True}
    log: List[str] = []

    def take() -> None:
        while True:
            try:
                line = re.sub(r"\x1b\[[0-9;]*m", "", lines.get_nowait())
            except queue.Empty:
                return
            if not line.strip() or "cubecl" in line:
                continue
            log.append(line)
            del log[:-300]
            if (m := _REFINE.search(line)):
                st["iter"], st["splats"] = max(st["iter"], int(m.group(1))), int(m.group(2))
            elif (m := _EVAL.search(line)):
                st["psnr"], st["ssim"] = float(m.group(2)), float(m.group(3))
            elif "Completed loading" in line or "Start training loop" in line:
                st["loading"] = False

    stopped = False
    first = None                                  # (time, step) when steps started: loading isn't counted
    try:
        p(0.01, f"Starting {info.version} on your graphics…")
        while True:
            take()
            ex = _exports(out) if out.exists() else {}
            if ex:
                st["iter"] = max(st["iter"], max(ex))
            done = proc.poll() is not None
            if should_stop and should_stop() and not done:
                stopped = True
                break
            now, it = time.time(), st["iter"]
            if it and first is None:
                first = (now, it)
            if it:
                msg = f"Brush: step {it:,} of {steps:,}" + (f" · {st['splats']:,} splats" if st["splats"] else "")
                msg += f" · {_fmt(now - t0)} so far"
                if first and it > first[1] and now - first[0] > 5:
                    msg += f", about {_fmt((now - first[0]) / (it - first[1]) * max(0, steps - it))} to go"
                p(0.02 + 0.96 * min(1.0, it / steps), msg)
            else:
                p(0.02, ("Brush is loading the photos…" if st["loading"] else "Brush is warming up the graphics…")
                  + f" ({_fmt(now - t0)})")
            if done:
                break
            time.sleep(poll)
    finally:
        # stopped, or the page was left or changed (Streamlit ends this script mid-run): don't leave Brush running
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
    proc.wait()
    reader.join(5)
    take()
    ex = _exports(out) if out.exists() else {}
    if stopped:
        raise BrushError("Stopped." + (f" The last saved splat (step {max(ex):,}) is in {out}." if ex else ""))
    if proc.returncode != 0 or not ex:
        tail = "\n".join(log)[-1500:]
        raise BrushError(f"Brush stopped before finishing (exit code {proc.returncode}).\n{tail}")
    final_iter = max(ex)
    final = run / "brush_splat.ply"
    shutil.copy2(ex[final_iter], final)
    for it, f in ex.items():                     # in-between saves are only for progress
        if it != final_iter:
            f.unlink(missing_ok=True)
    p(1.0, f"Brush finished {final_iter:,} steps in {_fmt(time.time() - t0)}")
    return BrushResult(ply=str(final), steps=final_iter, seconds=time.time() - t0, splats=_count(final) or st["splats"],
                       psnr=st["psnr"], ssim=st["ssim"], version=info.version, log=log)


def _count(ply: Path) -> int:
    with open(ply, "rb") as f:
        head = f.read(4096).decode("latin-1")
    m = re.search(r"element vertex (\d+)", head)
    return int(m.group(1)) if m else 0


# ───────────────────────────────────────────── getting Brush
def release_asset(system: Optional[str] = None, machine: Optional[str] = None) -> str:
    system = (system or platform.system()).lower()
    machine = (machine or platform.machine()).lower()
    if system.startswith("win"):
        return "brush-app-x86_64-pc-windows-msvc.zip"
    if system == "darwin":
        return "brush-app-aarch64-apple-darwin.tar.xz"
    if system == "linux" and machine in ("x86_64", "amd64"):
        return "brush-app-x86_64-unknown-linux-gnu.tar.xz"
    raise BrushError(f"Brush has no ready-made download for {system} {machine}. Get it from {RELEASES}.")


def download_brush(progress: Optional[Progress] = None, dest: Path = BRUSH_DIR) -> str:
    """Fetch the latest official Brush release from its GitHub page into Alignner's folder."""
    import urllib.request
    p = progress or (lambda f, m: None)
    asset = release_asset()
    url = f"{RELEASES}/latest/download/{asset}"
    dest.mkdir(parents=True, exist_ok=True)
    arch = dest / asset
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(arch, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            got = 0
            while chunk := r.read(1 << 20):
                f.write(chunk)
                got += len(chunk)
                p(0.9 * got / total if total else 0.5, f"Downloading Brush… {got / 1e6:.0f} MB")
    except Exception as e:  # noqa: BLE001
        raise BrushError(f"Couldn't download Brush ({e}). Get it from {RELEASES} and pick brush_app.") from e
    p(0.95, "Unpacking Brush…")
    unpack = dest / "app"
    if unpack.exists():
        shutil.rmtree(unpack)
    unpack.mkdir()
    if asset.endswith(".zip"):
        with zipfile.ZipFile(arch) as z:
            z.extractall(unpack)
    else:
        with tarfile.open(arch) as t:
            t.extractall(unpack, filter="data") if sys.version_info >= (3, 12) else t.extractall(unpack)  # noqa: S202
    arch.unlink(missing_ok=True)
    exe = _exe_in(unpack, 3, any_folder=True)
    if not exe:
        raise BrushError(f"The Brush download had no program in it. Get it from {RELEASES}.")
    if not IS_WIN:
        exe.chmod(exe.stat().st_mode | 0o755)
    remember(str(exe))
    p(1.0, "Brush is ready")
    return str(exe)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", help="Alignner export folder (images/ and sparse/0/)")
    ap.add_argument("--steps", type=int, default=30_000)
    ap.add_argument("--max-resolution", type=int, default=1920)
    ap.add_argument("--hold-out", action="store_true", help="keep every 8th photo out and score it at the end")
    ap.add_argument("--brush", help="path to brush_app (default: found automatically)")
    ap.add_argument("--run-dir", help="where Brush works (default: EXPORT_brush)")
    a = ap.parse_args(argv)
    run = a.run_dir or str(Path(a.export).resolve()) + "_brush"
    last = [0.0]

    def say(f, m):
        if time.time() - last[0] > 5 or f >= 1:
            last[0] = time.time()
            print(f"{f * 100:5.1f}%  {m}", flush=True)
    try:
        r = train(a.export, run, exe=a.brush, steps=a.steps, max_resolution=a.max_resolution,
                  hold_out=a.hold_out, progress=say)
    except BrushError as e:
        print(e, file=sys.stderr)
        return 1
    print(f"Splat: {r.ply} ({r.splats:,} splats, {r.steps:,} steps, {_fmt(r.seconds)})"
          + (f" · unseen photos PSNR {r.psnr:.2f}" if r.psnr else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
