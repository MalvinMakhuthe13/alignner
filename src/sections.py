"""
Subject sections: the parts of a video that really show the subject.

A car review jumps from the car to the presenter, the road, the dashboard and the
price list; a walk-round on your phone points at the ground or the street while you
step round a pole. You mark as many stretches of each video as you like (start and
end time), and frames are only ever taken from those stretches.

Each section can also carry a box round the subject on one of its frames. That frame
is always kept, and the box is handed to *Line up the object only*, which cuts the
subject out starting from your box instead of guessing where it is.

Times are in seconds; "1:05.5", "65.5" and "0:01:05" all mean the same thing.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, asdict
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

Box = Tuple[float, float, float, float]          # x0, y0, x1, y1 as fractions of the frame (0..1)


@dataclass
class Section:
    start: float                                  # seconds
    end: float                                    # seconds
    box: Optional[Box] = None                     # round the subject, fractions of the frame
    box_at: Optional[float] = None                # time (s) of the frame the box was drawn on

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Section":
        box = d.get("box")
        return Section(float(d["start"]), float(d["end"]), tuple(float(v) for v in box) if box else None,
                       None if d.get("box_at") is None else float(d["box_at"]))


# ─────────────────────────────────────────────── times


def parse_time(text: str) -> float:
    """'1:05.5' / '65.5' / '0:01:05' / '1m5s' → seconds."""
    s = str(text).strip().lower()
    if not s:
        raise ValueError("empty time")
    m = re.fullmatch(r"(?:(\d+(?:\.\d+)?)h)?\s*(?:(\d+(?:\.\d+)?)m)?\s*(?:(\d+(?:\.\d+)?)s?)?", s)
    if m and any(m.groups()) and not re.fullmatch(r"\d+(?:\.\d+)?", s):
        h, mi, se = (float(g) if g else 0.0 for g in m.groups())
        return h * 3600 + mi * 60 + se
    parts = s.split(":")
    if not 1 <= len(parts) <= 3 or not all(re.fullmatch(r"\d+(?:\.\d+)?", p) for p in parts):
        raise ValueError(f"Can't read the time '{text}' (use 1:05 or 65)")
    t = 0.0
    for p in parts:
        t = t * 60 + float(p)
    return t


def fmt_time(t: float) -> str:
    """65.5 → '1:05.5' (tenths only when needed)."""
    t = max(0.0, float(t))
    m, s = divmod(t, 60.0)
    h, m = divmod(int(m), 60)
    ss = f"{s:04.1f}" if abs(s - round(s)) > 0.05 else f"{int(round(s)):02d}"
    if ss.startswith("60"):
        ss = "59.9"
    return f"{h}:{m:02d}:{ss}" if h else f"{m}:{ss}"


def parse_sections(text: str) -> List[Section]:
    """'0:05-0:20, 1:10-1:30' (also ';' or new lines between sections, and 'to' or '–')."""
    out = []
    for chunk in re.split(r"[;,\n]", text or ""):
        chunk = chunk.strip()
        if not chunk:
            continue
        m = re.fullmatch(r"(.+?)\s*(?:-|–|—|\bto\b)\s*(.+)", chunk)
        if not m:
            raise ValueError(f"Can't read the section '{chunk}' (use start-end, e.g. 0:05-0:20)")
        out.append(Section(parse_time(m.group(1)), parse_time(m.group(2))))
    return out


def sections_text(sections: Iterable[Section]) -> str:
    return ", ".join(f"{fmt_time(s.start)}-{fmt_time(s.end)}" for s in sections)


def clean_sections(sections: Sequence[Section], duration: Optional[float] = None,
                   min_len: float = 0.2) -> List[Section]:
    """Sorted, inside the video, start before end, overlaps joined (the first box wins),
    too-short ones dropped."""
    secs = []
    for s in sections:
        a, b = sorted((float(s.start), float(s.end)))
        if duration:
            a, b = max(0.0, min(a, duration)), max(0.0, min(b, duration))
        if b - a < min_len:
            continue
        secs.append(Section(a, b, s.box, s.box_at))
    secs.sort(key=lambda s: s.start)
    out: List[Section] = []
    for s in secs:
        if out and s.start <= out[-1].end:
            last = out[-1]
            box, at = (last.box, last.box_at) if last.box else (s.box, s.box_at)
            out[-1] = Section(last.start, max(last.end, s.end), box, at)
        else:
            out.append(s)
    for s in out:                                   # a box drawn outside its section: on its nearest frame
        if s.box is not None:
            s.box = _clean_box(s.box)
            if s.box_at is not None:
                s.box_at = min(max(s.box_at, s.start), s.end)
    return out


def _clean_box(b: Box) -> Optional[Box]:
    x0, x1 = sorted((min(max(b[0], 0.0), 1.0), min(max(b[2], 0.0), 1.0)))
    y0, y1 = sorted((min(max(b[1], 0.0), 1.0), min(max(b[3], 0.0), 1.0)))
    if x1 - x0 < 0.01 or y1 - y0 < 0.01:
        return None
    return (x0, y0, x1, y1)


def covered(sections: Sequence[Section]) -> float:
    return float(sum(s.end - s.start for s in sections))


# ─────────────────────────────────────────────── reading the video


def video_info(path: str) -> dict:
    """Duration (s), fps, frame count and size of a video."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Could not open the video")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {"fps": fps, "frames": n, "duration": n / fps if n else 0.0, "width": w, "height": h}


def frame_at(path: str, t: float, side: int = 960) -> Optional[np.ndarray]:
    """The frame shown at time t (s), longest side at most `side` (BGR)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    i = int(round(t * fps))
    if n:
        i = min(max(0, i), n - 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, fr = cap.read()
    cap.release()
    if not ok or fr is None:
        return None
    h, w = fr.shape[:2]
    s = min(1.0, side / max(h, w))
    return cv2.resize(fr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else fr


def timeline_strip(path: str, sections: Sequence[Section], n: int = 12, thumb_h: int = 72,
                   marks: Sequence[float] = ()) -> Optional[np.ndarray]:
    """A strip of `n` frames across the whole video: the marked sections in colour with a
    green bar under them, the rest dimmed and grey. `marks`: times to tick (the frames used)."""
    info = video_info(path)
    dur = info["duration"]
    if dur <= 0:
        return None
    thumbs = []
    for k in range(n):
        fr = frame_at(path, (k + 0.5) / n * dur, side=thumb_h * 3)
        if fr is None:
            fr = np.zeros((thumb_h, int(thumb_h * 16 / 9), 3), np.uint8)
        h, w = fr.shape[:2]
        thumbs.append(cv2.resize(fr, (max(1, round(w * thumb_h / h)), thumb_h), interpolation=cv2.INTER_AREA))
    strip = np.concatenate(thumbs, axis=1)
    W = strip.shape[1]
    inside = np.zeros(W, bool) if sections else np.ones(W, bool)    # no sections: all of it is used
    for s in sections:
        inside[int(s.start / dur * W):max(int(s.start / dur * W) + 1, int(math.ceil(s.end / dur * W)))] = True
    grey = cv2.cvtColor(cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    dim = (0.45 * grey).astype(np.uint8)
    out = np.where(inside[None, :, None], strip, dim)
    bar = np.full((14, W, 3), 40, np.uint8)
    if sections:
        bar[:, inside] = (80, 200, 60)
    for t in marks:
        x = min(W - 1, int(t / dur * W))
        bar[2:12, max(0, x - 1):x + 1] = (255, 255, 255)
    for s in sections:
        if s.box:
            x = min(W - 1, int(((s.box_at if s.box_at is not None else (s.start + s.end) / 2)) / dur * W))
            cv2.circle(bar, (x, 7), 5, (0, 200, 255), -1)
    return np.concatenate([out, bar], axis=0)


def cut_clips(video_path: str, sections: Sequence[Section], out_dir: str, *,
              progress=None) -> List[str]:
    """Each section as its own video clip (MP4), named by its times. Uses ffmpeg when it is
    installed (keeps the sound, plays everywhere); otherwise OpenCV (picture only)."""
    import shutil
    import subprocess
    from pathlib import Path
    pr = progress or (lambda f, m: None)
    from .safe_names import short_stem
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    stem = short_stem(Path(video_path).name)       # a long web-download name made Windows refuse the zip
    secs = clean_sections(sections, video_info(video_path)["duration"] or None)
    ff = shutil.which("ffmpeg")
    paths = []
    for k, sc in enumerate(secs):
        name = f"{stem}_{k + 1:02d}_{fmt_time(sc.start).replace(':', 'm')}-{fmt_time(sc.end).replace(':', 'm')}.mp4"
        dst = out / name
        pr(k / max(1, len(secs)), f"Clip {k + 1}/{len(secs)}")
        done = False
        if ff:
            r = subprocess.run([ff, "-y", "-loglevel", "error", "-ss", f"{sc.start:.3f}", "-i", str(video_path),
                                "-t", f"{sc.end - sc.start:.3f}", "-c:v", "libx264", "-preset", "veryfast",
                                "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(dst)],
                               capture_output=True)
            done = r.returncode == 0 and dst.exists() and dst.stat().st_size > 0
        if not done:
            _cut_cv2(video_path, sc, str(dst))
        paths.append(str(dst))
    pr(1.0, f"{len(paths)} clips ready")
    return paths


def clips_zip(paths: Sequence[str], folder: str) -> bytes:
    """The clips in one zip, inside one folder called ``folder`` (kept short, so Windows'
    own zip opener can open it from the Downloads folder)."""
    import io
    import zipfile
    from pathlib import Path
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:   # mp4 is already packed
        for p in paths:
            if Path(p).is_file():
                z.write(p, f"{folder}/{Path(p).name}")
    return buf.getvalue()


def _cut_cv2(video_path: str, sc: Section, dst: str) -> None:
    cap = cv2.VideoCapture(video_path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
    a, b = int(round(sc.start * fps)), int(round(sc.end * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, a)
    vw = None
    i = a
    while i <= b:
        ok, fr = cap.read()
        if not ok:
            break
        if vw is None:
            h, w = fr.shape[:2]
            vw = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        vw.write(fr)
        i += 1
    cap.release()
    if vw is None:
        raise ValueError(f"Couldn't read {fmt_time(sc.start)}-{fmt_time(sc.end)} from the video")
    vw.release()


def main(argv=None) -> None:
    """python -m src.sections clip.mp4 frames_out --sections "0:12-0:30, 1:05-1:20" """
    import argparse
    from .video import smart_frames
    ap = argparse.ArgumentParser(description="Frames from only the parts of a video that show the subject.")
    ap.add_argument("video")
    ap.add_argument("out", help="folder for the frames")
    ap.add_argument("--sections", required=True, help='start-end, comma between sections: "0:12-0:30, 1:05-1:20"')
    ap.add_argument("--frames", type=int, default=80, help="about how many frames in all")
    ap.add_argument("--mode", default="auto", choices=["auto", "orbit", "turntable", "footage"])
    ap.add_argument("--clips", metavar="DIR", help="also save each section as its own video clip in DIR")
    a = ap.parse_args(argv)
    if a.clips:
        for p in cut_clips(a.video, parse_sections(a.sections), a.clips):
            print("clip", p)
    r = smart_frames(a.video, a.out, target=a.frames, mode=a.mode, sections=parse_sections(a.sections))
    print(f"{len(r.paths)} frames ({r.info['mode']}) → {a.out}")
    for s in r.info.get("sections", []):
        print(f"  {fmt_time(s['start'])}-{fmt_time(s['end'])}: {s['frames']} frames")


if __name__ == "__main__":
    main()
