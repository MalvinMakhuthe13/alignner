"""
Video tools: break a video down the way you want, from buttons in Alignner (no terminal).

FFmpeg does the work when it is on the computer (fast, keeps the sound, writes clips that play
everywhere); OpenCV takes over when it isn't, so pulling frames always works.

What it does
------------
* **Look at a video** (`probe`): length, frame rate, size, sound, codec, how it's turned.
* **Find the cuts** (`find_cuts`): where an edited video jumps from one shot to the next.
* **Pull frames** (`plan_frames` + `pull_frames`) with a `FrameRecipe`: every Nth frame, N per
  second, a set number in total, one per shot or every frame; the sharpest frame of each stretch
  instead of the exact one; blurry frames and near-repeats skipped; trimmed, turned, mirrored,
  resized, JPG or PNG.
* **Make clips** (`clip_parts` + `make_clips`) with a `ClipRecipe`: one clip, split at the cuts,
  split every N seconds or one per section; faster or slower, with or without sound, smaller,
  turned or trimmed; MP4 (plays everywhere), WebM, GIF or the sound alone.
* **Contact sheet** (`contact_sheet`): a grid of stills across the video.

Every FFmpeg run is also shown as the command it is (`describe`), for anyone who wants to see it.

File names stay short on purpose: Windows can't open paths over 260 characters, and video names
from download sites are often longer than that on their own.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

Progress = Callable[[float, str], None]
IS_WIN = os.name == "nt"
HOME = Path(os.environ.get("ALIGNNER_HOME", Path.home() / ".alignner"))
SETTINGS = HOME / "settings.json"
FF_DIR = HOME / "ffmpeg"                         # where "Get FFmpeg" puts it
FF_BUILDS = "https://github.com/BtbN/FFmpeg-Builds/releases"
_NO_WINDOW = 0x08000000 if IS_WIN else 0         # no black console window popping up on Windows


class FFmpegError(RuntimeError):
    """FFmpeg couldn't be found, or stopped with an error."""


class Stopped(FFmpegError):
    """You pressed Stop."""


# ───────────────────────────────────────────── finding FFmpeg
def _settings() -> dict:
    try:
        return json.loads(SETTINGS.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def remember(path: str) -> None:
    """Keep the FFmpeg you picked for next time."""
    s = _settings()
    s["ffmpeg_path"] = str(path)
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS.write_text(json.dumps(s, indent=2), encoding="utf-8")


def _exe_name(n: str) -> str:
    return n + ".exe" if IS_WIN else n


def candidates() -> Iterable[Path]:
    """Places FFmpeg is usually found, the one you picked first."""
    s = _settings().get("ffmpeg_path")
    if s:
        yield Path(s)
    w = shutil.which("ffmpeg")
    if w:
        yield Path(w)
    if FF_DIR.is_dir():
        yield from sorted(FF_DIR.rglob(_exe_name("ffmpeg")))
    if IS_WIN:
        la = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        for p in [Path("C:/ffmpeg/bin/ffmpeg.exe"), Path("C:/Program Files/ffmpeg/bin/ffmpeg.exe"),
                  Path("C:/ProgramData/chocolatey/bin/ffmpeg.exe"), Path.home() / "scoop" / "shims" / "ffmpeg.exe",
                  la / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe"]:
            yield p
        pk = la / "Microsoft" / "WinGet" / "Packages"
        if pk.is_dir():
            for d in pk.glob("*FFmpeg*"):
                yield from d.rglob("ffmpeg.exe")
    else:
        for p in ["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"]:
            yield Path(p)


_found: Dict[str, Optional[str]] = {}


def find_ffmpeg(refresh: bool = False) -> Optional[str]:
    """The FFmpeg program to use, or None (then OpenCV does what it can)."""
    if "ff" in _found and not refresh:
        return _found["ff"]
    hit = None
    for p in candidates():
        try:
            if p.is_file() and os.access(p, os.X_OK):
                hit = str(p)
                break
        except OSError:
            continue
    _found["ff"] = hit
    return hit


def ffprobe_for(ff: Optional[str]) -> Optional[str]:
    if not ff:
        return None
    sib = Path(ff).with_name(_exe_name("ffprobe"))
    if sib.is_file():
        return str(sib)
    return shutil.which("ffprobe")


def _run(cmd: List[str], timeout: Optional[float] = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, timeout=timeout, creationflags=_NO_WINDOW)


_caps: Dict[str, dict] = {}


def capabilities(ff: str) -> dict:
    """FFmpeg's version and the parts this needs (cut finder, encoders)."""
    if ff in _caps:
        return _caps[ff]
    cap = {"version": "", "scdet": False, "libx264": False, "libvpx-vp9": False, "aac": True, "libopus": False}
    try:
        v = _run([ff, "-hide_banner", "-version"], 20).stdout.decode("utf-8", "replace")
        m = re.search(r"ffmpeg version (\S+)", v)
        cap["version"] = m.group(1) if m else "unknown"
        f = _run([ff, "-hide_banner", "-filters"], 20).stdout.decode("utf-8", "replace")
        cap["scdet"] = bool(re.search(r"\bscdet\b", f))
        e = _run([ff, "-hide_banner", "-encoders"], 20).stdout.decode("utf-8", "replace")
        for k in ("libx264", "libvpx-vp9", "libopus"):
            cap[k] = bool(re.search(rf"\b{re.escape(k)}\b", e))
    except (OSError, subprocess.SubprocessError):
        pass
    _caps[ff] = cap
    return cap


def ff_release_asset(system: Optional[str] = None, machine: Optional[str] = None) -> str:
    import platform
    system = (system or platform.system()).lower()
    machine = (machine or platform.machine()).lower()
    if system.startswith("win") and machine in ("amd64", "x86_64"):
        return "ffmpeg-master-latest-win64-gpl.zip"
    if system == "linux" and machine in ("x86_64", "amd64"):
        return "ffmpeg-master-latest-linux64-gpl.tar.xz"
    if system == "linux" and machine in ("aarch64", "arm64"):
        return "ffmpeg-master-latest-linuxarm64-gpl.tar.xz"
    raise FFmpegError("There's no ready-made FFmpeg download for this computer here. On a Mac, "
                      "install it with Homebrew (brew install ffmpeg), then press Look again.")


def download_ffmpeg(progress: Optional[Progress] = None, dest: Path = FF_DIR) -> str:
    """Fetch a ready-made FFmpeg build (BtbN's FFmpeg-Builds on GitHub) into Alignner's folder."""
    import urllib.request
    p = progress or (lambda f, m: None)
    asset = ff_release_asset()
    url = f"{FF_BUILDS}/latest/download/{asset}"
    dest.mkdir(parents=True, exist_ok=True)
    arch = dest / asset
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(arch, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            got = 0
            while chunk := r.read(1 << 20):
                f.write(chunk)
                got += len(chunk)
                p(0.9 * got / total if total else 0.5, f"Downloading FFmpeg… {got / 1e6:.0f} MB")
    except Exception as e:  # noqa: BLE001
        raise FFmpegError(f"Couldn't download FFmpeg ({e}). Get it from {FF_BUILDS} and pick ffmpeg yourself.") from e
    p(0.95, "Unpacking FFmpeg…")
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
    hits = sorted(unpack.rglob(_exe_name("ffmpeg")))
    if not hits:
        raise FFmpegError(f"The FFmpeg download had no program in it. Get it from {FF_BUILDS}.")
    exe = hits[0]
    if not IS_WIN:
        for n in ("ffmpeg", "ffprobe"):
            q = exe.with_name(n)
            if q.exists():
                q.chmod(q.stat().st_mode | 0o755)
    remember(str(exe))
    find_ffmpeg(refresh=True)
    p(1.0, "FFmpeg is ready")
    return str(exe)


# ───────────────────────────────────────────── short, safe names
def short_name(stem: str, n: int = 24) -> str:
    """A short, safe start for file names made from a video's name (no path over 260 on Windows)."""
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-") or "video"
    for junk in ("YTSave.to_YouTube_Media_", "YTSave.to_", "y2mate.com_-_", "SnapSave.io-"):
        if s.startswith(junk) and len(s) > len(junk) + 4:
            s = s[len(junk):]
    return s[:n].rstrip("._-") or "video"


def tname(t: float) -> str:
    """12.5 → 0m12.50s (a time that can sit in a file name)."""
    t = max(0.0, float(t))
    return f"{int(t // 60)}m{t % 60:05.2f}s"


def clock(t: float) -> str:
    t = max(0.0, float(t))
    m, s = divmod(t, 60)
    return f"{int(m)}:{s:04.1f}" if m < 60 else f"{int(m // 60)}:{int(m % 60):02d}:{s:04.1f}"


# ───────────────────────────────────────────── looking at a video
@dataclass
class VideoInfo:
    path: str
    duration: float
    fps: float
    frames: int
    width: int                    # as shown (turned the way the phone held it)
    height: int
    rotation: int = 0
    has_audio: bool = False
    codec: str = ""
    size_mb: float = 0.0
    bitrate_kbps: float = 0.0
    engine: str = "opencv"

    def frames_between(self, a: float, b: float) -> int:
        return max(0, int(round((b - a) * self.fps)))


def _fps_of(s: str) -> float:
    try:
        if "/" in s:
            a, b = s.split("/")
            return float(a) / float(b) if float(b) else 0.0
        return float(s)
    except (ValueError, ZeroDivisionError):
        return 0.0


def probe(path: str, ff: Optional[str] = None) -> VideoInfo:
    """What's in a video: length, frame rate, size, sound."""
    size_mb = Path(path).stat().st_size / 1e6 if Path(path).exists() else 0.0
    fp = ffprobe_for(ff if ff is not None else find_ffmpeg())
    if fp:
        try:
            r = _run([fp, "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)], 60)
            j = json.loads(r.stdout.decode("utf-8", "replace") or "{}")
            vs = [s for s in j.get("streams", []) if s.get("codec_type") == "video"
                  and not (s.get("disposition") or {}).get("attached_pic")]
            if vs:
                v = vs[0]
                rot = 0
                for sd in v.get("side_data_list") or []:
                    if "rotation" in sd:
                        rot = int(round(float(sd["rotation"])))
                if not rot and (v.get("tags") or {}).get("rotate"):
                    rot = int(float(v["tags"]["rotate"]))
                rot = (-rot) % 360           # side data is counter-clockwise; say it clockwise
                w, h = int(v.get("width") or 0), int(v.get("height") or 0)
                if rot in (90, 270):
                    w, h = h, w
                fps = _fps_of(v.get("avg_frame_rate") or "") or _fps_of(v.get("r_frame_rate") or "") or 30.0
                dur = float(v.get("duration") or (j.get("format") or {}).get("duration") or 0.0)
                nf = int(v.get("nb_frames") or 0) or int(round(dur * fps))
                br = float((j.get("format") or {}).get("bit_rate") or 0) / 1000.0
                return VideoInfo(str(path), dur, fps, nf, w, h, rot,
                                 any(s.get("codec_type") == "audio" for s in j.get("streams", [])),
                                 str(v.get("codec_name") or ""), size_mb, br, "ffmpeg")
        except (OSError, subprocess.SubprocessError, ValueError, KeyError):
            pass
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FFmpegError(f"Couldn't open {Path(path).name} as a video.")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    ok, fr = cap.read()
    if ok and fr is not None:
        h, w = fr.shape[:2]
    cap.release()
    return VideoInfo(str(path), n / fps if n else 0.0, fps, n, w, h, 0, False, "", size_mb, 0.0, "opencv")


def frame_at(path: str, t: float, side: int = 480) -> Optional[np.ndarray]:
    """The picture at time t (s), longest side at most `side` (BGR)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000.0)
    ok, fr = cap.read()
    cap.release()
    if not ok or fr is None:
        return None
    h, w = fr.shape[:2]
    s = min(1.0, side / max(h, w))
    return cv2.resize(fr, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else fr


# ───────────────────────────────────────────── cuts between shots
def _sens_to_threshold(sensitivity: float) -> float:
    """0 (only hard cuts) … 100 (every big change) → scdet's threshold (its default is 10)."""
    s = min(100.0, max(0.0, float(sensitivity))) / 100.0
    # 0 → 25 (only very hard cuts), 50 → 10 (FFmpeg's own default), 100 → 3
    return float(round(25.0 - 30.0 * s if s <= 0.5 else 10.0 - 14.0 * (s - 0.5), 2))


def find_cuts(path: str, *, start: float = 0.0, end: Optional[float] = None, sensitivity: float = 50,
              ff: Optional[str] = None, progress: Optional[Progress] = None) -> List[float]:
    """Times (s) where the video cuts to another shot, between start and end."""
    pr = progress or (lambda f, m: None)
    ff = ff if ff is not None else find_ffmpeg()
    info = probe(path, ff)
    end = info.duration if end is None or end <= 0 else min(end, info.duration or end)
    thr = _sens_to_threshold(sensitivity)
    if ff and capabilities(ff)["scdet"]:
        cmd = [ff, "-hide_banner", "-nostdin", "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", str(path),
               "-an", "-sn", "-vf", f"scale=320:-2,scdet=threshold={thr}", "-f", "null", "-"]
        pr(0.0, "Looking for cuts…")
        r = _run(cmd, None)
        txt = r.stderr.decode("utf-8", "replace")
        ts = sorted({round(start + float(m), 3) for m in re.findall(r"lavfi\.scd\.time:\s*([0-9.]+)", txt)})
        pr(1.0, f"{len(ts)} cut{'s' if len(ts) != 1 else ''} found")
        return [t for t in ts if start + 0.05 < t < end - 0.05]
    # OpenCV: colour histograms of ~10 frames a second, a cut is a big jump between neighbours
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
    step = max(1, int(round(fps / 10)))
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    i, prev, out, recent = 0, None, [], []
    lim = 0.10 + 0.45 * (1 - min(100, max(0, sensitivity)) / 100)
    total = max(1, int((end - start) * fps))
    while True:
        ok = cap.grab()
        if not ok:
            break
        t = start + i / fps
        if t > end:
            break
        if i % step == 0:
            ok, fr = cap.retrieve()
            if ok:
                hsv = cv2.cvtColor(cv2.resize(fr, (160, 90)), cv2.COLOR_BGR2HSV)
                hst = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
                cv2.normalize(hst, hst, 1, 0, cv2.NORM_L1)
                if prev is not None:
                    d = cv2.compareHist(prev, hst, cv2.HISTCMP_BHATTACHARYYA)
                    calm = float(np.median(recent)) if len(recent) >= 3 else 0.0
                    # a cut: a big jump, and far bigger than the frame-to-frame change just before it
                    if d > lim and d > 3.0 * calm + 0.05 and (not out or t - out[-1] > 0.3):
                        out.append(round(t, 3))
                    recent = (recent + [d])[-10:]
                prev = hst
            pr(i / total, "Looking for cuts…")
        i += 1
    cap.release()
    return [t for t in out if start + 0.05 < t < end - 0.05]


def shots_between(start: float, end: float, cuts: Sequence[float]) -> List[Tuple[float, float]]:
    pts = [start] + [c for c in sorted(cuts) if start < c < end] + [end]
    return [(a, b) for a, b in zip(pts[:-1], pts[1:]) if b - a > 1e-3]


# ───────────────────────────────────────────── the filmstrip
def filmstrip(path: str, *, n: int = 12, thumb_h: int = 72, start: float = 0.0, end: Optional[float] = None,
              duration: Optional[float] = None, cuts: Sequence[float] = (),
              marks: Sequence[Tuple[float, float]] = ()) -> Optional[np.ndarray]:
    """Stills along the whole video, with a bar under them: the part you're using bright, the rest
    dimmed, cuts as red ticks and your sections in green (BGR)."""
    dur = float(duration or probe(path).duration or 0.0)
    if dur <= 0:
        return None
    thumbs = []
    for k in range(n):
        t = (k + 0.5) * dur / n
        fr = frame_at(path, t, side=4 * thumb_h)
        if fr is None:
            fr = np.zeros((thumb_h, int(thumb_h * 16 / 9), 3), np.uint8)
        h, w = fr.shape[:2]
        fr = cv2.resize(fr, (max(1, round(w * thumb_h / h)), thumb_h), interpolation=cv2.INTER_AREA)
        thumbs.append(fr)
    tw = int(np.median([t.shape[1] for t in thumbs]))
    strip = np.hstack([cv2.resize(t, (tw, thumb_h)) for t in thumbs])
    W = strip.shape[1]
    end = dur if end is None or end <= 0 else min(end, dur)
    x0, x1 = int(round(start / dur * W)), int(round(end / dur * W))
    dim = strip.copy()
    dim[:, :x0] = (dim[:, :x0] * 0.28).astype(np.uint8)
    dim[:, x1:] = (dim[:, x1:] * 0.28).astype(np.uint8)
    bar = np.full((14, W, 3), (40, 36, 33), np.uint8)
    bar[3:11, x0:x1] = (0, 255, 200)                      # the part in use (accent)
    for a, b in marks:
        bar[9:13, int(a / dur * W):max(int(a / dur * W) + 1, int(b / dur * W))] = (108, 164, 48)
    out = np.vstack([dim, bar])
    for c in cuts:
        x = int(round(c / dur * W))
        cv2.line(out, (x, 0), (x, out.shape[0] - 1), (77, 72, 229), 2)
    for x in (x0, min(W - 1, x1)):
        cv2.line(out, (x, 0), (x, thumb_h - 1), (0, 255, 200), 2)
    return out


def contact_sheet(path: str, *, start: float = 0.0, end: Optional[float] = None, cols: int = 5, rows: int = 4,
                  width: int = 1600, label: bool = True) -> Optional[np.ndarray]:
    """A grid of stills evenly spread from start to end, each with its time (BGR)."""
    info = probe(path)
    end = info.duration if end is None or end <= 0 else min(end, info.duration)
    n = cols * rows
    tw = width // cols
    tiles = []
    for k in range(n):
        t = start + (k + 0.5) * (end - start) / n
        fr = frame_at(path, t, side=2 * tw)
        if fr is None:
            continue
        h, w = fr.shape[:2]
        th = max(1, round(h * tw / w))
        fr = cv2.resize(fr, (tw, th), interpolation=cv2.INTER_AREA)
        if label:
            txt = clock(t)
            cv2.rectangle(fr, (4, th - 24), (8 + 9 * len(txt), th - 4), (0, 0, 0), -1)
            cv2.putText(fr, txt, (7, th - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(fr)
    if not tiles:
        return None
    th = int(np.median([t.shape[0] for t in tiles]))
    tiles = [cv2.resize(t, (tw, th)) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(len(tiles) // cols)])


# ───────────────────────────────────────────── the look of the output (shared by frames and clips)
def _look_filters(crop: Sequence[float], turn: int, mirror: bool, size: int, w: int, h: int) -> List[str]:
    """crop = % trimmed off (left, top, right, bottom); turn clockwise; size = longest side (0 = as filmed)."""
    f = []
    l, t, r, b = [min(45.0, max(0.0, float(x))) / 100.0 for x in (list(crop) + [0, 0, 0, 0])[:4]]
    if l or t or r or b:
        f.append(f"crop=trunc(iw*{1 - l - r:.4f}/2)*2:trunc(ih*{1 - t - b:.4f}/2)*2:trunc(iw*{l:.4f}):trunc(ih*{t:.4f})")
        w, h = int(w * (1 - l - r)), int(h * (1 - t - b))
    if mirror:
        f.append("hflip")
    turn = int(turn) % 360
    if turn == 90:
        f.append("transpose=1"); w, h = h, w
    elif turn == 180:
        f += ["hflip", "vflip"]
    elif turn == 270:
        f.append("transpose=2"); w, h = h, w
    if size and max(w, h) > size:
        f.append(f"scale={size}:{size}:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos")
    return f


def _look_cv2(fr: np.ndarray, crop: Sequence[float], turn: int, mirror: bool, size: int) -> np.ndarray:
    h, w = fr.shape[:2]
    l, t, r, b = [min(45.0, max(0.0, float(x))) / 100.0 for x in (list(crop) + [0, 0, 0, 0])[:4]]
    if l or t or r or b:
        fr = fr[int(h * t):h - int(h * b), int(w * l):w - int(w * r)]
    if mirror:
        fr = cv2.flip(fr, 1)
    turn = int(turn) % 360
    if turn == 90:
        fr = cv2.rotate(fr, cv2.ROTATE_90_CLOCKWISE)
    elif turn == 180:
        fr = cv2.rotate(fr, cv2.ROTATE_180)
    elif turn == 270:
        fr = cv2.rotate(fr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    h, w = fr.shape[:2]
    if size and max(h, w) > size:
        s = size / max(h, w)
        fr = cv2.resize(fr, (max(2, round(w * s)), max(2, round(h * s))), interpolation=cv2.INTER_AREA)
    return fr


def output_size(info: VideoInfo, crop: Sequence[float], turn: int, size: int) -> Tuple[int, int]:
    w, h = info.width, info.height
    l, t, r, b = [min(45.0, max(0.0, float(x))) / 100.0 for x in (list(crop) + [0, 0, 0, 0])[:4]]
    w, h = int(w * (1 - l - r)), int(h * (1 - t - b))
    if int(turn) % 180 == 90:
        w, h = h, w
    if size and max(w, h) > size:
        s = size / max(w, h)
        w, h = int(round(w * s)), int(round(h * s))
    return max(1, w), max(1, h)


# ───────────────────────────────────────────── frames
PICKS = {
    "per_second": "Frames per second",
    "every": "Every Nth frame",
    "total": "A set number",
    "per_shot": "One per shot",
    "all": "Every frame",
}


@dataclass
class FrameRecipe:
    start: float = 0.0
    end: float = 0.0                 # 0 = to the end
    pick: str = "per_second"
    every: int = 10                  # every Nth frame
    per_second: float = 2.0
    total: int = 80
    best_of: bool = True             # the sharpest frame of each stretch, not the exact one
    skip_blurry: int = 0             # 0 = off … 100 = strict
    skip_repeats: int = 0            # 0 = off … 100 = strict
    size: int = 0                    # longest side in pixels (0 = as filmed)
    turn: int = 0                    # 0 / 90 / 180 / 270, clockwise
    mirror: bool = False
    crop: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)   # % off left, top, right, bottom
    fmt: str = "jpg"
    quality: int = 95
    name: str = "frame"
    cut_sensitivity: float = 50.0    # for "One per shot"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "FrameRecipe":
        k = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        r = cls(**{a: b for a, b in (d or {}).items() if a in k})
        r.crop = tuple(r.crop)  # type: ignore[assignment]
        return r

    def needs_analysis(self) -> bool:
        return bool(self.best_of and self.pick not in ("all",)) or self.skip_blurry > 0 or self.skip_repeats > 0


def _range(info: VideoInfo, start: float, end: float) -> Tuple[float, float]:
    dur = info.duration or 0.0
    a = min(max(0.0, float(start or 0.0)), dur)
    b = dur if not end or end <= 0 else min(float(end), dur)
    if b - a < 1.0 / max(1.0, info.fps):
        raise FFmpegError("The part to use is too short: pick a start and an end further apart.")
    return a, b


def _windows(info: VideoInfo, r: FrameRecipe, a: float, b: float, cuts: Sequence[float]) -> List[Tuple[int, int]]:
    """The stretches (frame numbers counted from the start of the part in use, end not included)
    that each give one frame."""
    n = info.frames_between(a, b)
    if n <= 0:
        return []
    if r.pick == "all":
        return [(i, i + 1) for i in range(n)]
    if r.pick == "per_shot":
        return [(int(round((x - a) * info.fps)), max(int(round((x - a) * info.fps)) + 1, int(round((y - a) * info.fps))))
                for x, y in shots_between(a, b, cuts)]
    if r.pick == "every":
        step = max(1.0, float(r.every))
    elif r.pick == "per_second":
        step = max(1.0, info.fps / max(0.01, float(r.per_second)))
    else:                                                      # total
        step = max(1.0, n / max(1, int(r.total)))
    k = int(math.floor(n / step + 1e-9)) or 1
    return [(int(round(i * step)), max(int(round(i * step)) + 1, int(round((i + 1) * step)))) for i in range(k)]


def estimate(info: VideoInfo, r: FrameRecipe, cuts: Sequence[float] = ()) -> int:
    """How many frames the recipe gives before blurry ones and repeats are skipped."""
    try:
        a, b = _range(info, r.start, r.end)
    except FFmpegError:
        return 0
    return len(_windows(info, r, a, b, cuts))


@dataclass
class FramePlan:
    start: float                    # the part in use, seconds
    end: float
    seq: List[int]                  # frame numbers counted from `start` (what FFmpeg calls n)
    times: List[float]              # roughly when each is in the video
    sharp: List[float] = field(default_factory=list)
    skipped_blurry: int = 0
    skipped_repeats: int = 0
    asked: int = 0                  # frames the pick asked for, before skipping
    analysed: int = 0               # frames looked at to choose
    seconds: float = 0.0
    engine: str = "ffmpeg"


def _seek_args(a: float, b: float) -> List[str]:
    return ["-ss", f"{a:.4f}", "-to", f"{b:.4f}"]


class _Proc:
    """An FFmpeg run that can be stopped, with its error text kept."""

    def __init__(self, cmd: List[str], stdout=subprocess.PIPE):
        self.p = subprocess.Popen(cmd, stdout=stdout, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                                  creationflags=_NO_WINDOW)
        self.err: List[bytes] = []
        self._t = threading.Thread(target=self._drain, daemon=True)
        self._t.start()

    def _drain(self):
        for line in self.p.stderr:  # type: ignore[union-attr]
            self.err.append(line)
            if len(self.err) > 400:
                del self.err[:200]

    def kill(self):
        try:
            self.p.kill()
        except OSError:
            pass

    def wait(self) -> int:
        rc = self.p.wait()
        self._t.join(timeout=2)
        return rc

    def error_text(self) -> str:
        return b"".join(self.err[-12:]).decode("utf-8", "replace").strip()


def _analyse(info: VideoInfo, a: float, b: float, k: int, ff: Optional[str], pr: Progress,
             should_stop: Callable[[], bool]) -> Tuple[List[int], np.ndarray, List[np.ndarray]]:
    """Sharpness and a tiny grey copy of every kth frame of the part in use."""
    W = 320
    ow, oh = W, max(2, int(round(info.height * W / max(1, info.width) / 2)) * 2)
    expect = max(1, info.frames_between(a, b) // k)
    seq, sharp, tiny = [], [], []

    def take(i: int, g: np.ndarray):
        seq.append(i)
        sharp.append(float(cv2.Laplacian(g, cv2.CV_32F).var()))
        tiny.append(cv2.GaussianBlur(cv2.resize(g, (96, max(2, round(96 * g.shape[0] / g.shape[1]))),
                                                interpolation=cv2.INTER_AREA), (3, 3), 0))
        if len(seq) % 25 == 0:
            pr(min(0.99, len(seq) / expect), f"Looking at the frames… {len(seq):,} of about {expect:,}")

    if ff:
        sel = f"select='not(mod(n\\,{k}))'," if k > 1 else ""
        cmd = [ff, "-hide_banner", "-nostdin", "-v", "error", *_seek_args(a, b), "-i", str(info.path),
               "-an", "-sn", "-vf", f"{sel}scale={ow}:{oh},format=gray", "-fps_mode", "passthrough",
               "-f", "rawvideo", "pipe:1"]
        proc = _Proc(cmd)
        size = ow * oh
        m = 0
        try:
            while True:
                if should_stop():
                    proc.kill()
                    raise Stopped("Stopped.")
                buf = proc.p.stdout.read(size)  # type: ignore[union-attr]
                if not buf or len(buf) < size:
                    break
                take(m * k, np.frombuffer(buf, np.uint8).reshape(oh, ow))
                m += 1
        finally:
            rc = proc.wait()
        if rc not in (0, None) and not seq:
            raise FFmpegError(f"FFmpeg couldn't read the video: {proc.error_text()}")
    else:
        cap = cv2.VideoCapture(str(info.path))
        cap.set(cv2.CAP_PROP_POS_MSEC, a * 1000.0)
        n = info.frames_between(a, b)
        i = 0
        while i < n:
            if should_stop():
                cap.release()
                raise Stopped("Stopped.")
            if not cap.grab():
                break
            if i % k == 0:
                ok, fr = cap.retrieve()
                if ok:
                    g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
                    take(i, cv2.resize(g, (ow, oh), interpolation=cv2.INTER_AREA))
            i += 1
        cap.release()
    return seq, np.array(sharp, np.float64), tiny


def plan_frames(path: str, r: FrameRecipe, *, info: Optional[VideoInfo] = None, cuts: Optional[Sequence[float]] = None,
                ff: Optional[str] = None, progress: Optional[Progress] = None,
                should_stop: Optional[Callable[[], bool]] = None) -> FramePlan:
    """Which frames the recipe takes: looks at the video first when it should pick the sharpest
    frame of each stretch or skip blurry frames and repeats."""
    t0 = time.time()
    pr = progress or (lambda f, m: None)
    stop = should_stop or (lambda: False)
    ff = ff if ff is not None else find_ffmpeg()
    info = info or probe(path, ff)
    a, b = _range(info, r.start, r.end)
    if r.pick == "per_shot" and cuts is None:
        cuts = find_cuts(path, start=a, end=b, sensitivity=r.cut_sensitivity, ff=ff)
    wins = _windows(info, r, a, b, cuts or ())
    if not wins:
        raise FFmpegError("No frames in that part of the video.")
    plan = FramePlan(a, b, [], [], asked=len(wins), engine="ffmpeg" if ff else "opencv")
    if not r.needs_analysis():
        if r.pick == "per_shot":
            plan.seq = [(x + y) // 2 for x, y in wins]
        else:
            plan.seq = [x for x, _ in wins]
    else:
        # look at enough frames to choose well, at most ~6,000 (a 3 min 30 fps video is read whole)
        n = info.frames_between(a, b)
        mean_win = n / max(1, len(wins))
        k = max(1, int(min(mean_win / 4, math.ceil(n / 6000))))
        seq, sharp, tiny = _analyse(info, a, b, k, ff, pr, stop)
        plan.analysed = len(seq)
        if not seq:
            raise FFmpegError("Couldn't read any frames from that part of the video.")
        arr = np.array(seq)
        med = float(np.median(sharp)) or 1.0
        blur_lim = (min(100, max(0, r.skip_blurry)) / 100.0) * 0.8 * med if r.skip_blurry > 0 else -1.0
        rep_lim = (0.004 + 0.05 * min(100, max(0, r.skip_repeats)) / 100.0) if r.skip_repeats > 0 else -1.0
        chosen: List[int] = []
        last_tiny = None
        for x, y in wins:
            lo, hi = int(np.searchsorted(arr, x)), int(np.searchsorted(arr, y))
            if hi <= lo:                                   # nothing looked at in there: nearest one
                lo = min(len(arr) - 1, lo); hi = lo + 1
            if r.best_of:
                j = lo + int(np.argmax(sharp[lo:hi]))
            else:
                j = lo
            if blur_lim > 0 and sharp[j] < blur_lim:
                plan.skipped_blurry += 1
                continue
            if rep_lim > 0 and last_tiny is not None:
                d = float(np.mean(cv2.absdiff(tiny[j], last_tiny))) / 255.0
                if d < rep_lim:
                    plan.skipped_repeats += 1
                    continue
            chosen.append(j)
            last_tiny = tiny[j]
        plan.seq = [int(arr[j]) for j in chosen]
        plan.sharp = [float(sharp[j] / med) for j in chosen]
    plan.times = [a + s / info.fps for s in plan.seq]
    plan.seconds = time.time() - t0
    pr(1.0, f"{len(plan.seq)} frames chosen")
    return plan


def _select_expr(seq: Sequence[int]) -> str:
    return "+".join(f"eq(n\\,{s})" for s in seq)


def frames_command(ff: str, info: VideoInfo, plan: FramePlan, r: FrameRecipe, out_pattern: str,
                   seq: Optional[Sequence[int]] = None) -> List[str]:
    seq = plan.seq if seq is None else seq
    vf = [f"select='{_select_expr(seq)}'"] + _look_filters(r.crop, r.turn, r.mirror, r.size, info.width, info.height)
    cmd = [ff, "-hide_banner", "-nostdin", "-v", "error", *_seek_args(plan.start, plan.end), "-i", str(info.path),
           "-an", "-sn", "-vf", ",".join(vf), "-fps_mode", "passthrough"]
    if r.fmt == "png":
        cmd += ["-compression_level", "3"]
    else:
        cmd += ["-q:v", str(int(round(2 + (100 - min(100, max(1, r.quality))) / 100 * 29)))]
    return cmd + ["-progress", "pipe:1", "-nostats", "-y", out_pattern]


def pull_frames(path: str, plan: FramePlan, r: FrameRecipe, out_dir: str, *, info: Optional[VideoInfo] = None,
                ff: Optional[str] = None, progress: Optional[Progress] = None,
                should_stop: Optional[Callable[[], bool]] = None) -> List[str]:
    """Write the planned frames to out_dir as name_0001_0m12.50s.jpg …"""
    pr = progress or (lambda f, m: None)
    stop = should_stop or (lambda: False)
    ff = ff if ff is not None else find_ffmpeg()
    info = info or probe(path, ff)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ext = "png" if r.fmt == "png" else "jpg"
    name = short_name(r.name or "frame", 24)
    want = list(plan.seq)
    final: List[str] = []
    if not want:
        return final

    def final_name(k: int) -> Path:
        return out / f"{name}_{k + 1:04d}_{tname(plan.times[k])}.{ext}"

    if ff:
        tmp = out / "_ffmpeg_tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        done = 0
        for c0 in range(0, len(want), 500):                     # keeps the command line short
            chunk = want[c0:c0 + 500]
            pat = str(tmp / f"c{c0:06d}_%05d.{ext}")
            proc = _Proc(frames_command(ff, info, plan, r, pat, chunk))
            got = 0
            for line in proc.p.stdout:  # type: ignore[union-attr]
                if stop():
                    proc.kill()
                    proc.wait()
                    shutil.rmtree(tmp, ignore_errors=True)
                    raise Stopped("Stopped.")
                ln = line.decode("utf-8", "replace").strip()
                if ln.startswith("frame="):
                    try:
                        got = int(ln.split("=", 1)[1])
                    except ValueError:
                        pass
                    pr(min(0.99, (done + got) / len(want)), f"Saving frame {done + got:,} of {len(want):,}")
            rc = proc.wait()
            files = sorted(tmp.glob(f"c{c0:06d}_*.{ext}"))
            if rc != 0 and not files:
                shutil.rmtree(tmp, ignore_errors=True)
                raise FFmpegError(f"FFmpeg stopped with an error: {proc.error_text() or rc}")
            for j, f in enumerate(files):
                dst = final_name(c0 + j)
                os.replace(f, dst)
                final.append(str(dst))
            done += len(chunk)
        shutil.rmtree(tmp, ignore_errors=True)
    else:
        cap = cv2.VideoCapture(str(info.path))
        cap.set(cv2.CAP_PROP_POS_MSEC, plan.start * 1000.0)
        wanted = {s: k for k, s in enumerate(want)}
        last, i = max(want), 0
        while i <= last:
            if stop():
                cap.release()
                raise Stopped("Stopped.")
            if not cap.grab():
                break
            if i in wanted:
                ok, fr = cap.retrieve()
                if ok:
                    fr = _look_cv2(fr, r.crop, r.turn, r.mirror, r.size)
                    dst = final_name(wanted[i])
                    if ext == "png":
                        cv2.imwrite(str(dst), fr, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
                    else:
                        cv2.imwrite(str(dst), fr, [int(cv2.IMWRITE_JPEG_QUALITY), int(r.quality)])
                    final.append(str(dst))
                    pr(min(0.99, len(final) / len(want)), f"Saving frame {len(final):,} of {len(want):,}")
            i += 1
        cap.release()
    pr(1.0, f"{len(final)} frames saved")
    return final


def pull_parts(path: str, r: FrameRecipe, parts: Sequence[Tuple[float, float]], out_dir: str, *,
               info: Optional[VideoInfo] = None, cuts: Optional[Sequence[float]] = None, ff: Optional[str] = None,
               progress: Optional[Progress] = None, should_stop: Optional[Callable[[], bool]] = None) -> dict:
    """The recipe over one or more parts of the video (your sections), all into one folder.
    "A set number" is shared between the parts by their length. Returns
    {"paths", "asked", "blurry", "repeats", "analysed", "command"}."""
    pr = progress or (lambda f, m: None)
    ff = ff if ff is not None else find_ffmpeg()
    info = info or probe(path, ff)
    parts = [(float(a), float(b)) for a, b in parts if float(b) - float(a) > 0.05] or [(0.0, info.duration)]
    total_len = sum(b - a for a, b in parts) or 1.0
    if r.pick == "per_shot" and cuts is None:
        cuts = find_cuts(path, start=min(a for a, _ in parts), end=max(b for _, b in parts),
                         sensitivity=r.cut_sensitivity, ff=ff)
    out = {"paths": [], "asked": 0, "blurry": 0, "repeats": 0, "analysed": 0, "command": ""}
    n = len(parts)
    for i, (a, b) in enumerate(parts):
        ri = FrameRecipe.from_dict(r.to_dict())
        ri.start, ri.end = a, b
        if n > 1:
            ri.name = f"{short_name(r.name or 'frame', 20)}_s{i + 1}"
        if r.pick == "total":
            ri.total = max(1, int(round(r.total * (b - a) / total_len)))
        cut_i = [c for c in (cuts or ()) if a < c < b]
        lo, hi = i / n, (i + 1) / n

        def sub(f0, f1, tag=f" (part {i + 1} of {n})" if n > 1 else ""):
            return lambda f, m: pr(lo + (hi - lo) * (f0 + (f1 - f0) * f), m + tag)
        plan = plan_frames(path, ri, info=info, cuts=cut_i, ff=ff, progress=sub(0.0, 0.5), should_stop=should_stop)
        got = pull_frames(path, plan, ri, out_dir, info=info, ff=ff, progress=sub(0.5, 1.0), should_stop=should_stop)
        out["paths"] += got
        out["asked"] += plan.asked
        out["blurry"] += plan.skipped_blurry
        out["repeats"] += plan.skipped_repeats
        out["analysed"] += plan.analysed
        if ff and not out["command"]:
            ext = "png" if ri.fmt == "png" else "jpg"
            out["command"] = describe(frames_command(ff, info, plan, ri, str(Path(out_dir) / f"{ri.name}_%04d.{ext}")))
    pr(1.0, f"{len(out['paths'])} frames saved")
    return out


# ───────────────────────────────────────────── clips
SPLITS = {
    "one": "One clip",
    "cuts": "Split at the cuts",
    "every": "Split every N seconds",
    "sections": "One per section",
}
FORMATS = {
    "mp4": "MP4 (plays everywhere)",
    "webm": "WebM (small, for the web)",
    "gif": "GIF (no sound)",
    "m4a": "Sound only (.m4a)",
}


@dataclass
class ClipRecipe:
    start: float = 0.0
    end: float = 0.0                 # 0 = to the end
    split: str = "one"
    every_s: float = 10.0
    sections: List[Tuple[float, float]] = field(default_factory=list)
    speed: float = 1.0
    sound: bool = True
    size: int = 0
    turn: int = 0
    mirror: bool = False
    crop: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    fmt: str = "mp4"
    quality: int = 70                # 0 = smallest file … 100 = best picture
    fps_cap: int = 0                 # 0 = as filmed
    name: str = "clip"
    cut_sensitivity: float = 50.0


def clip_parts(info: VideoInfo, r: ClipRecipe, cuts: Sequence[float] = ()) -> List[Tuple[float, float]]:
    a, b = _range(info, r.start, r.end)
    if r.split == "sections" and r.sections:
        parts = [(max(a, x), min(b, y)) for x, y in r.sections]
    elif r.split == "cuts":
        parts = shots_between(a, b, cuts)
    elif r.split == "every":
        s = max(0.5, float(r.every_s))
        parts = [(a + i * s, min(b, a + (i + 1) * s)) for i in range(int(math.ceil((b - a) / s - 1e-9)))]
    else:
        parts = [(a, b)]
    return [(x, y) for x, y in parts if y - x >= 0.1]


def _atempo(speed: float) -> List[str]:
    out, s = [], float(speed)
    while s > 2.0:
        out.append("atempo=2.0"); s /= 2.0
    while s < 0.5:
        out.append("atempo=0.5"); s /= 0.5
    if abs(s - 1.0) > 1e-6:
        out.append(f"atempo={s:.4f}")
    return out


def clip_ext(fmt: str) -> str:
    return {"mp4": "mp4", "webm": "webm", "gif": "gif", "m4a": "m4a"}.get(fmt, "mp4")


def clip_command(ff: str, info: VideoInfo, a: float, b: float, r: ClipRecipe, dst: str) -> List[str]:
    caps = capabilities(ff)
    q = min(100, max(0, int(r.quality))) / 100.0
    cmd = [ff, "-hide_banner", "-nostdin", "-v", "error", *_seek_args(a, b), "-i", str(info.path)]
    if r.fmt == "m4a":
        if not info.has_audio:
            raise FFmpegError("This video has no sound to keep.")
        af = _atempo(r.speed)
        return cmd + ["-vn", "-sn"] + (["-af", ",".join(af)] if af else []) + \
            ["-c:a", "aac", "-b:a", f"{int(96 + 160 * q)}k", "-progress", "pipe:1", "-nostats", "-y", dst]
    vf = _look_filters(r.crop, r.turn, r.mirror, r.size, info.width, info.height)
    if abs(r.speed - 1.0) > 1e-6:
        vf.append(f"setpts=PTS/{float(r.speed):.4f}")
    if r.fmt == "gif":
        fps = r.fps_cap or 12
        size = r.size or 480
        look = _look_filters(r.crop, r.turn, r.mirror, size, info.width, info.height)
        chain = ",".join(look + ([f"setpts=PTS/{float(r.speed):.4f}"] if abs(r.speed - 1.0) > 1e-6 else []) + [f"fps={fps}"])
        fc = f"[0:v]{chain},split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=sierra2_4a"
        return cmd + ["-an", "-sn", "-filter_complex", fc, "-loop", "0", "-progress", "pipe:1", "-nostats", "-y", dst]
    if r.fps_cap and r.fps_cap < info.fps:
        vf.append(f"fps={int(r.fps_cap)}")
    if r.fmt == "mp4" and not caps.get("libx264"):
        vf.append("format=yuv420p")
    if vf:
        cmd += ["-vf", ",".join(vf)]
    keep_sound = r.sound and info.has_audio
    if r.fmt == "webm":
        if caps.get("libvpx-vp9"):
            cmd += ["-c:v", "libvpx-vp9", "-crf", str(int(round(44 - 20 * q))), "-b:v", "0", "-row-mt", "1",
                    "-deadline", "realtime", "-cpu-used", "6"]
        else:
            cmd += ["-c:v", "libvpx", "-crf", str(int(round(40 - 20 * q))), "-b:v", "2M"]
        if keep_sound:
            cmd += ["-c:a", "libopus" if caps.get("libopus") else "libvorbis", "-b:a", "128k"]
    else:
        if caps.get("libx264"):
            cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(int(round(32 - 16 * q))), "-pix_fmt", "yuv420p"]
        else:
            cmd += ["-c:v", "mpeg4", "-q:v", str(int(round(12 - 10 * q)))]
        if keep_sound:
            cmd += ["-c:a", "aac", "-b:a", "160k"]
        cmd += ["-movflags", "+faststart"]
    if keep_sound:
        af = _atempo(r.speed)
        if af:
            cmd += ["-af", ",".join(af)]
    else:
        cmd += ["-an"]
    return cmd + ["-sn", "-progress", "pipe:1", "-nostats", "-y", dst]


def make_clips(path: str, r: ClipRecipe, out_dir: str, *, info: Optional[VideoInfo] = None,
               cuts: Optional[Sequence[float]] = None, ff: Optional[str] = None, progress: Optional[Progress] = None,
               should_stop: Optional[Callable[[], bool]] = None) -> List[str]:
    """Write each part as its own clip, named name_01_0m12.00s-0m30.00s.mp4 …"""
    pr = progress or (lambda f, m: None)
    stop = should_stop or (lambda: False)
    ff = ff if ff is not None else find_ffmpeg()
    info = info or probe(path, ff)
    if r.split == "cuts" and cuts is None:
        a, b = _range(info, r.start, r.end)
        cuts = find_cuts(path, start=a, end=b, sensitivity=r.cut_sensitivity, ff=ff)
    parts = clip_parts(info, r, cuts or ())
    if not parts:
        raise FFmpegError("Nothing to cut: the parts are too short.")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = short_name(r.name or "clip", 24)
    ext = clip_ext(r.fmt)
    total = sum(y - x for x, y in parts) or 1.0
    done_s, paths = 0.0, []
    for k, (a, b) in enumerate(parts):
        dst = out / f"{name}_{k + 1:02d}_{tname(a)}-{tname(b)}.{ext}"
        if ff:
            proc = _Proc(clip_command(ff, info, a, b, r, str(dst)))
            for line in proc.p.stdout:  # type: ignore[union-attr]
                if stop():
                    proc.kill(); proc.wait()
                    dst.unlink(missing_ok=True)
                    raise Stopped("Stopped.")
                ln = line.decode("utf-8", "replace").strip()
                if ln.startswith("out_time_us=") or ln.startswith("out_time_ms="):
                    try:
                        t = float(ln.split("=", 1)[1]) / 1e6 * float(r.speed)
                    except ValueError:
                        continue
                    pr(min(0.99, (done_s + min(t, b - a)) / total), f"Clip {k + 1} of {len(parts)}")
            rc = proc.wait()
            if rc != 0 or not dst.exists() or dst.stat().st_size == 0:
                raise FFmpegError(f"FFmpeg couldn't make clip {k + 1}: {proc.error_text() or rc}")
        else:
            if r.fmt != "mp4":
                raise FFmpegError("Without FFmpeg only MP4 clips (picture only) can be made. Get FFmpeg for the rest.")
            _clip_cv2(info, a, b, r, str(dst))
        paths.append(str(dst))
        done_s += b - a
        pr(min(0.99, done_s / total), f"Clip {k + 1} of {len(parts)} ready")
    pr(1.0, f"{len(paths)} clip{'s' if len(paths) != 1 else ''} ready")
    return paths


def _clip_cv2(info: VideoInfo, a: float, b: float, r: ClipRecipe, dst: str) -> None:
    cap = cv2.VideoCapture(str(info.path))
    cap.set(cv2.CAP_PROP_POS_MSEC, a * 1000.0)
    fps = info.fps * float(r.speed)
    n = info.frames_between(a, b)
    vw = None
    for _ in range(n):
        ok, fr = cap.read()
        if not ok:
            break
        fr = _look_cv2(fr, r.crop, r.turn, r.mirror, r.size)
        if vw is None:
            h, w = fr.shape[:2]
            vw = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        vw.write(fr)
    cap.release()
    if vw is None:
        raise FFmpegError(f"Couldn't read {clock(a)}–{clock(b)} from the video.")
    vw.release()


# ───────────────────────────────────────────── showing a command
def describe(cmd: Sequence[str], max_select: int = 4) -> str:
    """A command as you'd type it, with file paths cut to their names and long frame lists shortened."""
    out = []
    for i, c in enumerate(cmd):
        s = str(c)
        if i == 0:
            s = Path(s).stem
        elif "select='" in s and "eq(n" in s:
            m = re.search(r"select='([^']*)'", s)
            if m:
                parts = m.group(1).split("+")
                if len(parts) > max_select:
                    short = "+".join(parts[:max_select]) + f"+… ({len(parts)} frames)"
                    s = s.replace(m.group(1), short)
        elif os.sep in s or "/" in s:
            if Path(s).suffix or s.endswith("%05d"):
                s = Path(s).name
        if re.search(r"[\s'\"(),;]", s):
            s = '"' + s.replace('"', '\\"') + '"'
        out.append(s)
    return " ".join(out)
