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
import struct
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from . import hw_tier, pc_guard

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
    help: str = ""

    @property
    def viewer(self) -> bool:
        """This Brush can show its own window while it trains (--with-viewer)."""
        return "--with-viewer" in self.flags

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
    return BrushInfo(exe=exe, version=version[0] if version else "Brush", flags=flags, help=help_text)


# ───────────────────────────────────────────── every setting Brush has
@dataclass
class BrushOption:
    flag: str
    group: str
    default: Optional[str]          # None: Brush has no default (off / not set)
    help: str
    takes_value: bool


# set by Alignner itself from its own controls, so not offered twice
HANDLED = {"--total-steps", "--total-train-iters", "--export-path", "--export-name", "--export-every",
           "--max-resolution", "--eval-split-every", "--eval-every", "--with-viewer", "--help", "--version",
           "--start-iter", "--eval-save-to-disk"}


def options(info: BrushInfo) -> List[BrushOption]:
    """Brush's own settings, read from its --help (names, groups, defaults and help), so whatever this Brush
    version has can be set from Alignner too. Rerun logging and the ones Alignner sets itself are left out."""
    out: List[BrushOption] = []
    group, cur = "", None
    for line in info.help.splitlines():
        if re.match(r"^[A-Z][A-Za-z ]+:\s*$", line):
            group = line.strip().rstrip(":")
            cur = None
            continue
        m = re.match(r"^\s+(?:-\w, )?(--[a-z][a-z0-9-]+)(?:\s+<([A-Z_]+)>)?\s*$", line)
        if m:
            cur = BrushOption(m.group(1), group, None, "", bool(m.group(2)))
            if group.lower().startswith(("training", "refine", "model", "dataset", "process")) \
                    and cur.flag not in HANDLED:
                out.append(cur)
            continue
        if cur is None or not line.strip():
            continue
        d = re.search(r"\[default: ([^\]]*)\]", line)
        if d:
            cur.default = d.group(1).strip()
        elif not cur.help:
            cur.help = line.strip()
    return out


def changed_args(opts: List[BrushOption], values: Dict[str, object]) -> List[str]:
    """Command-line arguments for the settings that differ from Brush's own defaults."""
    args: List[str] = []
    by = {o.flag: o for o in opts}
    for flag, v in values.items():
        o = by.get(flag)
        if o is None or v is None or v == "":
            continue
        if not o.takes_value:
            if v is True:
                args.append(flag)
            continue
        if o.default is not None:
            try:
                if float(v) == float(o.default):
                    continue
            except (TypeError, ValueError):
                if str(v) == o.default:
                    continue
        args += [flag, str(v)]
    return args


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


def stage(export_dir: str, run_dir: str, start_ply: Optional[str] = None,
          resume_ply: Optional[str] = None) -> Path:
    """A clean copy of the export for Brush: images/, sparse/ and masks/ only.

    Brush treats any .ply in the folder as its starting cloud (newer builds pick the
    last one by name, which would be sparse_points.ply, not the Brush-ready cloud).
    Without them it starts from sparse/0/points3D, where Alignner already put the
    starting points chosen in ⑤. With start_ply (Alignner's own splats) it starts from those instead.
    With resume_ply (a splat Brush made earlier) it carries on from that splat exactly as it is, saved
    as init.ply, the name Brush looks for. Photos are linked, not copied, where the disk allows.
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
    if resume_ply:
        if not Path(resume_ply).exists():
            raise BrushError("The splat to carry on from isn't there any more. Build it again first.")
        shutil.copy2(resume_ply, dst / "init.ply")
    elif start_ply:
        start_from_splats(start_ply, str(dst / "start.ply"))
    return dst


def resume_args(info: BrushInfo, start_iter: int, steps: int, extra: Optional[List[str]] = None,
                planned: Optional[int] = None) -> List[str]:
    """Brush settings to carry on training a splat from step start_iter up to steps.

    Brush counts on from start_iter (--start-iter), so the splat keeps its place in Brush's own
    schedule (when splats stop growing, how much SH colour is used). Brush starts its two shrinking
    learning rates (positions and sizes) from the top again on every run, so they're set to where a run
    planned for `steps` from the start would be at start_iter, and to shrink from there to Brush's usual
    end value by the last step. A rate you set yourself in "Set every Brush setting myself" is kept.

    planned: this run is one part of a longer one of that many steps (see small_to_large): the rates then end
    where the longer run would be at `steps`, and the first part (start_iter 0) gets rates too."""
    whole = int(planned or steps)
    if "--start-iter" not in info.flags or steps <= start_iter or (start_iter <= 0 and whole <= steps):
        return []
    args = ["--start-iter", str(int(start_iter))] if start_iter > 0 else []
    given = set(extra or [])
    defaults = {o.flag: o.default for o in options(info)}
    for a, b in (("--lr-mean", "--lr-mean-end"), ("--lr-scale", "--lr-scale-end")):
        if a not in info.flags or b not in info.flags or a in given or b in given:
            continue
        try:
            lr0, lr1 = float(defaults.get(a) or ""), float(defaults.get(b) or "")
        except ValueError:
            continue
        if lr0 <= 0 or lr1 <= 0:
            continue
        here = lr0 * (lr1 / lr0) ** (max(0, start_iter) / whole)   # where the planned schedule is now
        last = lr0 * (lr1 / lr0) ** (steps / whole)                # … and where it is when this run ends
        # Brush shrinks from --lr-x to --lr-x-end over all `steps`, but only steps - start_iter are run:
        # pick the end value so the last step lands on it.
        end = here * (last / here) ** (steps / (steps - max(0, start_iter)))
        args += [a, f"{here:.6g}", b, f"{end:.6g}"]
    return args


# Small photos first: (size as a share of the full size, share of the steps)
PARTS = ((0.25, 0.20), (0.5, 0.30), (1.0, 0.50))
SMALLEST = 160                                     # px: smaller photos show too little to learn from


def small_to_large(steps: int, max_resolution: int, widest: int = 0, split=None) -> List[Tuple[int, int]]:
    """[(last step, photo size)]: train on small photos first, then on larger ones.

    Small photos train many times faster and settle where everything is and what colour it has; the large ones
    then only add the fine detail. widest: the photos' own longest side, when it is under max_resolution."""
    full = min(max_resolution, widest) if widest else max_resolution
    parts: List[Tuple[int, int]] = []
    done = 0.0
    round_to = 100 if steps >= 2000 else 1
    for size, share in split or PARTS:
        done += share
        px = max_resolution if size == 1.0 else int(round(full * size))
        end = steps if size == 1.0 else int(round(steps * done / round_to)) * round_to
        if px >= SMALLEST and end > (parts[-1][0] if parts else 0):
            parts.append((end, px))
    return parts


def _widest(export_dir: str) -> int:
    """The longest side of the export's photos, from the cameras file (0 when it can't be read)."""
    try:
        rows = [l.split() for l in (Path(export_dir) / "sparse" / "0" / "cameras.txt").read_text().splitlines()
                if l.strip() and not l.startswith("#")]
        return max(max(int(r[2]), int(r[3])) for r in rows)
    except (OSError, ValueError, IndexError):
        return 0


def preview_every(steps: int, saves: int = 60) -> int:
    """How often Brush saves when the splat is watched live: about 60 saves a run, never under 100 steps,
    and a whole number of times into the steps so the last step is saved too."""
    target = max(100, steps // max(1, saves))
    for e in range(target, max(99, target // 2), -1):
        if steps % e == 0:
            return e
    return steps // 10 if steps % 10 == 0 else max(500, steps // 10)


def build_command(info: BrushInfo, data_dir: str, out_dir: str, *, steps: int, max_resolution: int = 1920,
                  eval_every_nth_photo: int = 0, export_every: int = 0, extra: Optional[List[str]] = None,
                  score: bool = True) -> List[str]:
    cmd = [info.exe, str(data_dir), info.steps_flag, str(int(steps)),
           "--export-path", str(Path(out_dir).resolve()), "--export-name", "export_{iter}.ply",
           "--export-every", str(int(export_every or (steps // 10 if steps % 10 == 0 else max(500, steps // 10))))]
    if "--max-resolution" in info.flags:
        cmd += ["--max-resolution", str(int(max_resolution))]
    if eval_every_nth_photo and "--eval-split-every" in info.flags:
        # same photos Alignner keeps out when scoring (every 8th by name), checked once at the end
        cmd += ["--eval-split-every", str(int(eval_every_nth_photo)), "--eval-every",
                str(int(steps) if score else int(steps) * 10)]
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
    planned: int = 0                # steps the run that finished was aiming for (lower after a retry)
    note: str = ""                  # what changed along the way, in plain words


class BrushStopped(BrushError):
    """Training was stopped before its last step; `ply` is Brush's last save (None if it saved nothing yet)."""

    def __init__(self, msg: str, step: int = 0, ply: Optional[str] = None, seconds: float = 0.0,
                 version: str = "", log: Optional[List[str]] = None):
        super().__init__(msg)
        self.step, self.ply, self.seconds, self.version, self.log = step, ply, seconds, version, log or []
        self.note = ""


class BrushFailed(BrushError):
    """Brush ended with an error. kind: 'memory' when lighter settings may help (see hw_tier.failure_kind)."""

    def __init__(self, msg: str, kind: str = "", step: int = 0, ply: Optional[str] = None, seconds: float = 0.0,
                 version: str = "", log: Optional[List[str]] = None, why: str = ""):
        super().__init__(msg)
        self.kind, self.step, self.ply, self.seconds = kind, step, ply, seconds
        self.version, self.log, self.why = version, log or [], why


_REFINE = re.compile(r"Refine iter (\d+), (\d+) splats")
_EVAL = re.compile(r"Eval iter (\d+): PSNR ([\d.]+), ssim ([\d.]+)")
_EXPORT = re.compile(r"export_(\d+)\.ply$")


def _exports(out_dir: Path) -> Dict[int, Path]:
    return {int(m.group(1)): p for p in out_dir.glob("export_*.ply") if (m := _EXPORT.search(p.name))}


def _whole(ply: Path) -> bool:
    """Is this save complete? A splat file says at its top how many splats follow, four bytes a number."""
    try:
        with open(ply, "rb") as f:
            n = props = 0
            for _ in range(400):
                line = f.readline()
                if line.startswith(b"element vertex"):
                    n = int(line.split()[-1])
                elif line.startswith(b"property float"):
                    props += 1
                elif line.strip() == b"end_header":
                    return n > 0 and ply.stat().st_size - f.tell() >= n * props * 4
                elif not line:
                    return False
    except (OSError, ValueError):
        pass
    return False


def _fmt(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600}h {sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m {sec % 60:02d}s"


def train(export_dir: str, run_dir: str, *, exe: Optional[str] = None, steps: int = 30_000,
          max_resolution: int = 1920, hold_out: bool = False, progress: Optional[Progress] = None,
          should_stop: Optional[Callable[[], bool]] = None, poll: float = 0.5,
          start_ply: Optional[str] = None, viewer: bool = False,
          extra: Optional[List[str]] = None, live: Optional[Callable[[dict], None]] = None,
          resume_ply: Optional[str] = None, start_iter: int = 0, grow: bool = False,
          hot: Optional[float] = pc_guard.HOT, paused: Optional[Callable[[], bool]] = None,
          _part: Optional[dict] = None, plan: Optional[dict] = None,
          max_splats: Optional[int] = None, sh_degree: Optional[int] = None) -> BrushResult:
    """Train the export in Brush and return the finished splat.

    viewer: also open Brush's own window, so the splat can be watched forming step by step (orbit,
    zoom, look at the photos) exactly as in the Brush app. The window stays open when training ends;
    close it whenever you like. extra: more Brush settings (see options / changed_args).
    live: called about twice a second with where training stands and Brush's newest save (for the
    studio's live view); Brush then saves more often so the splat can be watched forming.
    resume_ply, start_iter: carry on training a splat Brush made earlier, from the step it reached
    (start_iter) up to `steps`, instead of starting over.
    grow: train on small photos first and larger ones after (see small_to_large). Left out when Brush can't
    count on from an earlier step, when its own window is open, when carrying on, or when you set the
    learning rates yourself.
    hot: pause while the graphics card is above this temperature (None: don't). paused: returns True while
    the person wants training to stand still.
    plan: settings fitted to this computer (hw_tier.plan). Adds SH degree, a splat ceiling and a growth
    window, watches for hangs and low memory, and tries again with lighter settings when Brush runs out.
    _part: used by small_to_large runs for each part: {"planned", "before" (seconds), "last", "ahead"}."""
    p = progress or (lambda f, m: None)
    exe = exe or find_brush()
    if not exe:
        raise BrushError("Brush isn't installed on this computer yet. Use “Get Brush”, or pick brush_app yourself.")
    info = inspect(exe)
    if plan is not None and _part is None and not plan.get("_inner"):
        return _train_planned(plan, info, export_dir, run_dir, steps=steps, max_resolution=max_resolution,
                              exe=exe, hold_out=hold_out, progress=progress, should_stop=should_stop, poll=poll,
                              start_ply=start_ply, viewer=viewer, extra=extra, live=live, resume_ply=resume_ply,
                              start_iter=start_iter, grow=grow, hot=hot, paused=paused)
    extra = list(extra or [])
    if max_splats is not None and "--max-splats" in info.flags and "--max-splats" not in extra:
        extra += ["--max-splats", str(max(1, int(max_splats)))]
    if sh_degree is not None and "--sh-degree" in info.flags and "--sh-degree" not in extra:
        extra += ["--sh-degree", str(max(0, int(sh_degree)))]
    if _part is None and "--max-splats" in info.flags and "--max-splats" not in (extra or []):
        top = pc_guard.splat_ceiling(pc_guard.read_card())     # don't let a long run fill the card's memory
        if not top:                                            # no NVIDIA card: a ceiling all the same
            top = max(_fallback_cap(), _start_count(export_dir, start_ply, resume_ply))
        extra = list(extra or []) + ["--max-splats", str(top)]
    if grow and _part is None and not resume_ply and not (viewer and info.viewer) and "--start-iter" in info.flags \
            and "--max-resolution" in info.flags and not any(str(e).startswith("--lr-") for e in extra or []):
        parts = small_to_large(steps, max_resolution, _widest(export_dir), (plan or {}).get("small_first"))
        if len(parts) > 1:
            return _train_parts(parts, export_dir, run_dir, exe=exe, hold_out=hold_out, progress=progress,
                                should_stop=should_stop, poll=poll, start_ply=start_ply, extra=extra, live=live,
                                hot=hot, paused=paused, plan=plan)
    part = _part or {}
    planned, before = int(part.get("planned") or steps), float(part.get("before") or 0.0)
    run = Path(run_dir).resolve()          # Brush runs in its own folder, so its paths must be whole
    run.mkdir(parents=True, exist_ok=True)
    out = run / "exports"
    if out.exists():
        shutil.rmtree(out)
    p(0.0, "Getting the photos ready for Brush…")
    if resume_ply and steps <= start_iter:
        raise BrushError(f"Carrying on needs more steps than the {start_iter:,} already done.")
    data = stage(export_dir, str(run), start_ply=start_ply, resume_ply=resume_ply)
    start_iter = int(start_iter) if resume_ply else 0
    more = resume_args(info, start_iter, steps, extra, planned) if resume_ply or planned > steps else []
    # offset: a Brush that can't count on from start_iter trains the splat for the extra steps as a run of
    # its own; its step numbers are then shifted so the page still shows the splat's whole count.
    offset = start_iter if resume_ply and not more else 0
    cmd = build_command(info, str(data), str(out), steps=steps - offset,
                        max_resolution=max_resolution, eval_every_nth_photo=8 if hold_out else 0,
                        extra=more + list(extra or []), score=bool(part.get("last", True)),
                        export_every=preview_every(steps - start_iter, _saves(plan, steps - start_iter, planned))
                        if live else 0)
    viewer = bool(viewer and info.viewer)
    if viewer:
        cmd.append("--with-viewer")
    env = dict(os.environ, RUST_LOG="warn,brush_cli=info,brush_process=info,brush_dataset=info", NO_COLOR="1")
    low = (plan or {}).get("low_priority", True)
    kw = pc_guard.start_kwargs() if low else pc_guard.start_kwargs(low=False)
    BRUSH_DIR.mkdir(parents=True, exist_ok=True)   # Brush keeps its graphics tuning here, so later runs start sooner
    t0 = time.time()
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                text=True, errors="replace", bufsize=1, env=env, cwd=str(BRUSH_DIR), **kw)
    except OSError as e:
        raise BrushError(f"Brush didn't start ({e}).") from e
    if low:
        pc_guard.step_back(proc.pid)
    watch = None
    if plan is not None:
        # with its own window open the person may be holding Brush there, so only memory is watched
        watch = hw_tier.Watch(0.0 if viewer else plan.get("stall_seconds", 0.0), plan.get("critical_ram_gb", 0.0),
                              plan.get("critical_seconds", 30.0))
    raw: List[str] = []                           # the last lines, cubecl's too, to tell why Brush failed
    guard = pc_guard.Guard(proc, hot, paused)
    lines: "queue.Queue[str]" = queue.Queue()
    reader = threading.Thread(target=lambda: [lines.put(l.rstrip()) for l in proc.stdout], daemon=True)
    reader.start()
    st = {"iter": 0, "splats": 0, "psnr": None, "ssim": None, "loading": True}
    log: List[str] = []

    def exports() -> Dict[int, Path]:
        return {k + offset: v for k, v in _exports(out).items()} if out.exists() else {}

    def take() -> None:
        while True:
            try:
                line = re.sub(r"\x1b\[[0-9;]*m", "", lines.get_nowait())
            except queue.Empty:
                return
            if line.strip():
                raw.append(line[-500:])
                del raw[:-60]
            if not line.strip() or "cubecl" in line:
                continue
            log.append(line)
            del log[:-300]
            if (m := _REFINE.search(line)):
                st["iter"], st["splats"] = max(st["iter"], int(m.group(1)) + offset), int(m.group(2))
            elif (m := _EVAL.search(line)):
                st["psnr"], st["ssim"] = float(m.group(2)), float(m.group(3))
            elif "Completed loading" in line or "Start training loop" in line:
                st["loading"] = False

    offset0 = 0 if _part else start_iter          # where the progress bar starts
    stopped, trouble = False, ""
    first = None                                  # (time, step) when steps started: loading isn't counted
    try:
        p(0.01, f"Starting {info.version} on your graphics…")
        while True:
            take()
            ex = exports()
            if ex:
                st["iter"] = max(st["iter"], max(ex))
            done = proc.poll() is not None
            # with its window open Brush keeps running after the last step, so the last save is the end
            if viewer and ex and max(ex) >= steps:
                done = True
            if should_stop and should_stop() and not done:
                stopped = True
                break
            still = guard.check() if not done else False
            now, it = time.time() - guard.rested, st["iter"]       # time standing still isn't training time
            if watch is not None and not done and not still:
                trouble = watch.update(now, (it, len(ex)))
                if trouble:
                    break
            if it and first is None:
                first = (now, it)
            left = None
            if first and it > first[1] and now - first[0] > 5:
                rate = (now - first[0]) / (it - first[1])
                left = rate * (max(0, steps - it) + float(part.get("ahead") or 0))
            heat = f" · card {guard.card.temp:.0f} °C" if guard.card else ""
            if watch is not None and watch.free is not None:
                heat += f" · {watch.free:.1f} GB memory free"
            if it:
                msg = f"Brush: step {it:,} of {planned:,}" + (f" · {st['splats']:,} splats" if st["splats"] else "")
                msg += f" · {_fmt(before + now - t0)} so far"
                if left is not None:
                    msg += f", about {_fmt(left)} to go"
                p(0.02 + 0.96 * min(1.0, max(0, it - offset0) / max(1, planned - offset0)),
                  (f"{guard.why}. " if still else "") + msg + heat)
            else:
                p(0.02 + 0.96 * max(0, start_iter - offset0) / max(1, planned - offset0),
                  (f"{guard.why}. " if still else "")
                  + ("Brush is loading the photos…" if st["loading"] else "Brush is warming up the graphics…")
                  + f" ({_fmt(before + now - t0)})")
            if live:
                try:
                    live({"state": "training" if it else ("loading" if st["loading"] else "starting"),
                          "iter": max(it, start_iter if _part else 0), "steps": planned,
                          "splats": st["splats"] or int(part.get("splats") or 0),
                          "seconds": before + now - t0, "left": left, "psnr": st["psnr"],
                          "latest": str(ex[max(ex)]) if ex else (str(resume_ply) if _part and resume_ply else None)})
                except Exception:  # noqa: BLE001 — the live view must never stop training
                    pass
            if done:
                break
            time.sleep(poll)
    finally:
        guard.end()
        # stopped, or the page was left or changed (Streamlit ends this script mid-run): don't leave Brush running.
        # A finished run with its window open is left open for looking at the splat; the person closes it.
        finished = viewer and not stopped and bool(exports()) and max(exports()) >= steps
        if proc.poll() is None and not finished:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
    if proc.poll() is None:                      # window left open on a finished run
        take()
    else:
        proc.wait()
        reader.join(5)
        take()
    ex = exports()
    if stopped:
        # Brush may have been stopped in the middle of writing a save: go back to the last whole one
        ex = {k: f for k, f in ex.items() if _whole(f)}
        last = max(ex) if ex else 0
        raise BrushStopped("Stopped." + (f" The last saved splat (step {last:,}) is in {out}." if ex else ""),
                           step=last, ply=str(ex[last]) if ex else None, seconds=time.time() - t0,
                           version=info.version, log=log)
    if trouble or (proc.returncode not in (0, None)) or not ex:
        tail = "\n".join(log)[-1500:]
        msg = (f"Brush was stopped: {trouble}." if trouble else
               f"Brush stopped before finishing (exit code {proc.returncode}).") + f"\n{tail}"
        if plan is None:
            raise BrushError(msg)
        # -9 is the system ending a program that took too much memory
        kind = "memory" if trouble or proc.returncode == -9 else hw_tier.failure_kind("\n".join(raw[-25:]))
        whole = {k: f for k, f in ex.items() if _whole(f)}
        last = max(whole) if whole else 0
        raise BrushFailed(msg, kind, last, str(whole[last]) if whole else None, time.time() - t0,
                          info.version, log, trouble or "Brush ran out of memory or lost the graphics")
    final_iter = max(ex)
    final = run / "brush_splat.ply"
    shutil.copy2(ex[final_iter], final)
    for it, f in ex.items():                     # in-between saves are only for progress
        if it != final_iter:
            f.unlink(missing_ok=True)
    if part.get("last", True):
        p(1.0, f"Brush finished {final_iter:,} steps in {_fmt(before + time.time() - t0)}")
    return BrushResult(ply=str(final), steps=final_iter, seconds=time.time() - t0, splats=_count(final) or st["splats"],
                       psnr=st["psnr"], ssim=st["ssim"], version=info.version, log=log)


def _train_parts(parts: List[Tuple[int, int]], export_dir: str, run_dir: str, **kw) -> BrushResult:
    """Train one splat in parts, small photos first. To the page it is one run: one step count, one bar."""
    run = Path(run_dir).resolve()
    run.mkdir(parents=True, exist_ok=True)
    keep = run / "brush_splat_so_far.ply"         # where the last finished part ended
    planned, start_ply = parts[-1][0], kw.pop("start_ply", None)
    t0, done, r = time.time(), 0, None
    say, far = kw.pop("progress", None), [0.0]

    def progress(f: float, m: str) -> None:        # each part starts Brush afresh; the bar never goes back
        far[0] = max(far[0], f)
        if say:
            say(far[0], m)
    try:
        for k, (end, px) in enumerate(parts):
            # the parts still to come, counted in steps of this part's size: a photo twice as wide costs up to 4 times
            ahead = sum((e - parts[k + j][0]) * (w / px) ** 1.5 for j, (e, w) in enumerate(parts[k + 1:]))
            try:
                r = train(export_dir, run_dir, steps=end, max_resolution=px, start_ply=None if k else start_ply,
                          resume_ply=str(keep) if k else None, start_iter=done, progress=progress,
                          _part={"planned": planned, "before": time.time() - t0, "last": k == len(parts) - 1,
                                 "ahead": ahead, "splats": r.splats if r else 0}, **kw)
            except BrushFailed as e:
                if not e.ply and k:
                    e.step, e.ply = done, str(keep)
                raise
            except BrushStopped as e:
                if e.ply or not k:
                    e.seconds = time.time() - t0
                    raise
                # stopped before this part's first save: the part before it is the last save
                raise BrushStopped(f"Stopped. The last saved splat is from step {done:,}.", step=done, ply=str(keep),
                                   seconds=time.time() - t0, version=e.version, log=e.log) from e
            done = end
            if k < len(parts) - 1:
                shutil.copy2(r.ply, keep)
        r.seconds = time.time() - t0
        keep.unlink(missing_ok=True)
        return r
    except BrushStopped as e:
        if e.ply != str(keep):
            keep.unlink(missing_ok=True)
        raise


def _saves(plan: Optional[dict], steps: int, planned: int) -> int:
    """How many in-between saves this stretch gets, so a whole run in parts gets about the plan's number."""
    if plan is None or plan.get("preview_saves", 60) >= 60:
        return 60
    return max(2, round(plan["preview_saves"] * steps / max(1, planned)))


def _fallback_cap() -> int:
    try:
        return int(hw_tier.plan(hw_tier.detect())["max_splats"])
    except Exception:  # noqa: BLE001
        return 350_000


def _start_count(export_dir: str, start_ply: Optional[str], resume_ply: Optional[str]) -> int:
    """About how many splats Brush will start with (0 when unknown)."""
    sp = Path(export_dir) / "sparse" / "0"
    try:
        if resume_ply:
            return _count(Path(resume_ply))
        if start_ply:
            return min(80_000, _count(Path(start_ply)))
        if (sp / "points3D.bin").exists():
            with open(sp / "points3D.bin", "rb") as f:
                return struct.unpack("<Q", f.read(8))[0]
        with open(sp / "points3D.txt", "rb") as f:
            return sum(1 for line in f if line.strip() and not line.startswith(b"#"))
    except (OSError, struct.error):
        return 0


def _fitted(plan: dict, info: BrushInfo, export_dir: str, steps: int, extra, card_cap, start_ply, resume_ply,
            start_iter: int) -> List[str]:
    given = list(extra or [])
    n = _start_count(export_dir, start_ply, resume_ply)
    cap = card_cap if card_cap and plan.get("use_card_ceiling") else min(plan["max_splats"], card_cap or 10 ** 9)
    if not resume_ply and n > cap and "--subsample-points" in info.flags \
            and not {"--subsample-points", "--max-splats"} & set(given):
        every = -(-n // max(1, cap // 2))             # start with at most half the ceiling, leaving room to grow
        given += ["--subsample-points", str(every)]
        n = -(-n // every)
    offset = start_iter if resume_ply and "--start-iter" not in info.flags else 0
    return given + hw_tier.brush_args(plan, steps, info.flags, given, card_cap, n, offset)


def _train_planned(plan: dict, info: BrushInfo, export_dir: str, run_dir: str, *, steps: int,
                   max_resolution: int, **kw) -> BrushResult:
    """train() with fitted settings: checks free memory first, tries again lighter when Brush runs out of
    memory, loses the graphics or hangs, and remembers what worked."""
    safety = hw_tier.config()["safety"]
    say = kw.pop("progress", None) or (lambda f, m: None)
    extra, resume = kw.pop("extra", None), kw.get("resume_ply")
    run = Path(run_dir).resolve()
    run.mkdir(parents=True, exist_ok=True)
    spare = run / "brush_splat_spare.ply"             # the best save of an earlier try
    spare.unlink(missing_ok=True)
    card_cap = pc_guard.splat_ceiling(pc_guard.read_card())
    first, note, tries, t0 = plan, "", 0, time.time()
    kept: Optional[BrushFailed] = None

    def step_down(why: str) -> bool:
        nonlocal plan, steps, max_resolution, note
        nxt = hw_tier.lighter(plan)
        if nxt is None:
            return False
        plan = nxt
        max_resolution = min(max_resolution, plan["max_resolution"])
        if not resume:
            steps = min(steps, plan["steps"])
        note = f"{why[0].upper()}{why[1:]}, so Alignner used lighter settings: {plan['label']}, {plan['preset_label']}."
        return True

    free = hw_tier.free_ram_gb() if plan.get("critical_ram_gb") else None
    if free is not None and free < safety.get("lower_below_free_ram_gb", 0):
        step_down(f"Only {free:.1f} GB of memory was free")

    def give_back(e, why: str) -> BrushStopped:
        """End with the save kept from an earlier try."""
        out = BrushStopped(str(e), kept.step, kept.ply, time.time() - t0, kept.version, kept.log)
        out.note = why
        return out

    while True:
        args = _fitted(plan, info, export_dir, steps, extra, card_cap, kw.get("start_ply"), resume,
                       kw.get("start_iter", 0))
        try:
            r = train(export_dir, run_dir, steps=steps, max_resolution=max_resolution, extra=args,
                      progress=lambda f, m: say(f, m + (" · " + note if note else "")),
                      plan=dict(plan, _inner=True), **kw)
        except BrushStopped as e:
            if kept is not None and not e.ply:
                raise give_back(e, note) from e
            e.note = note
            raise
        except BrushFailed as e:
            if e.ply and e.kind and (kept is None or e.step >= kept.step):
                shutil.copy2(e.ply, spare)
                e.ply, kept = str(spare), e
            if e.kind == "memory" and tries < safety.get("max_retries", 2) and step_down(e.why):
                tries += 1
                say(0.0, note)
                continue
            if e.kind in ("memory", "unsupported"):
                hint = ("Brush couldn't run on this computer's graphics." if e.kind == "unsupported"
                        else f"Brush couldn't finish: {e.why}.")
                hint += " Updating the graphics driver may help, or make splats without it in ⑥ Make splats."
                if kept is not None:
                    raise give_back(e, hint + " This is the last save.") from e
                raise BrushError(f"{hint}\n{e}") from e
            if kept is not None:
                raise give_back(e, f"{note} That try failed too, so this is the last save.") from e
            raise
        r.planned, r.note, r.seconds = steps, note, time.time() - t0
        spare.unlink(missing_ok=True)
        hw_tier.remember(plan, lowered=tries > 0, lighter_preset=tries > 0 and plan["preset"] != first["preset"])
        return r


def open_app(export_dir: str, run_dir: str, *, exe: Optional[str] = None, start_ply: Optional[str] = None) -> Path:
    """Open the Brush app itself, with its window, for setting everything up by hand.

    The export is staged as for training (images/, sparse/, masks/, and Alignner's own splats as the start when
    given) and also zipped next to it, because Brush's Load button takes a .zip on every system. Brush is left
    running on its own: closing Alignner doesn't close it. Returns the zip to pick in Brush."""
    exe = exe or find_brush()
    if not exe:
        raise BrushError("Brush isn't installed on this computer yet. Use “Get Brush”, or pick brush_app yourself.")
    inspect(exe)
    data = stage(export_dir, run_dir, start_ply=start_ply)
    z = Path(run_dir) / "brush_data.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED) as zf:      # photos are already compressed
        for f in sorted(data.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(data))
    BRUSH_DIR.mkdir(parents=True, exist_ok=True)
    kw = ({"creationflags": 0x00000008 | 0x00000200} if IS_WIN      # DETACHED_PROCESS | NEW_PROCESS_GROUP
          else {"start_new_session": True})
    try:
        subprocess.Popen([exe], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         cwd=str(BRUSH_DIR), **kw)
    except OSError as e:
        raise BrushError(f"Brush didn't start ({e}).") from e
    return z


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
    ap.add_argument("--steps", type=int, help="default: 30000, or fitted to this computer with --tier")
    ap.add_argument("--max-resolution", type=int, help="default: 1920, or fitted to this computer with --tier")
    ap.add_argument("--tier", choices=["auto"] + hw_tier.config()["order"], help="fit the settings to this computer")
    ap.add_argument("--preset", choices=list(hw_tier.config()["presets"]), default="balanced")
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
        fit = hw_tier.plan(hw_tier.detect(run), a.tier, a.preset) if a.tier else None
        if fit:
            print(hw_tier.summary(fit), flush=True)
        r = train(a.export, run, exe=a.brush, steps=a.steps or (fit["steps"] if fit else 30_000),
                  max_resolution=a.max_resolution or (fit["max_resolution"] if fit else 1920),
                  hold_out=a.hold_out, progress=say, plan=fit, grow=bool(fit))
    except BrushError as e:
        print(e, file=sys.stderr)
        return 1
    print(f"Splat: {r.ply} ({r.splats:,} splats, {r.steps:,} steps, {_fmt(r.seconds)})"
          + (f" · unseen photos PSNR {r.psnr:.2f}" if r.psnr else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
