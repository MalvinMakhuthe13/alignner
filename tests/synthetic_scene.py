"""Render a textured box on a textured ground plane from an orbit of cameras.

Planar faces are drawn with exact homographies, so ground-truth poses are
known precisely. Used to check the SfM end to end without real photos.
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np


def texture(seed: int, size: int = 1024) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), np.uint8)
    for scale in (4, 16, 64, 256):
        noise = rng.integers(0, 255, (scale, scale, 3), dtype=np.uint8)
        img = cv2.addWeighted(img, 1.0, cv2.resize(noise, (size, size), interpolation=cv2.INTER_CUBIC), 0.35, 0)
    for _ in range(120):
        c = tuple(int(x) for x in rng.integers(0, 255, 3))
        p = tuple(int(x) for x in rng.integers(0, size, 2))
        cv2.circle(img, p, int(rng.integers(6, 40)), c, -1)
    if seed >= 100:      # floors and walls of the two-setup scenes: duller than the object
        img = cv2.GaussianBlur(img, (0, 0), 2.5)
        g = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        img = cv2.addWeighted(img, 0.35, g, 0.65, 0)
    return img


def look_at(C, target, up=(0, 0, 1)):
    f = np.asarray(target, float) - C
    f /= np.linalg.norm(f)
    r = np.cross(f, up); r /= np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.stack([r, d, f])        # rows: camera x (right), y (down), z (forward)
    return R, -R @ C


def faces(ground: float = 3.0, ground_seed: int = 1):
    """(corners 4×3 world, texture seed) — ground plane then box faces (z up)."""
    g = ground
    out = [(np.array([[-g, -g, 0], [g, -g, 0], [g, g, 0], [-g, g, 0]], float), ground_seed)]
    b, h = 0.8, 1.2
    P = lambda x, y, z: [x, y, z]
    out += [
        (np.array([P(-b, -b, h), P(b, -b, h), P(b, b, h), P(-b, b, h)], float), 2),      # top
        (np.array([P(-b, -b, 0), P(b, -b, 0), P(b, -b, h), P(-b, -b, h)], float), 3),    # -y
        (np.array([P(b, -b, 0), P(b, b, 0), P(b, b, h), P(b, -b, h)], float), 4),        # +x
        (np.array([P(b, b, 0), P(-b, b, 0), P(-b, b, h), P(b, b, h)], float), 5),        # +y
        (np.array([P(-b, b, 0), P(-b, -b, 0), P(-b, -b, h), P(-b, b, h)], float), 6),    # -x
    ]
    return out


def render(R, t, K, w, h, k1=0.0, k2=0.0, face_list=None, background=None):
    img = np.full((h, w, 3), 30, np.uint8) if background is None else background.copy()
    tex_cache = {}
    for corners, seed in (face_list or faces()):
        Xc = corners @ R.T + t
        if np.any(Xc[:, 2] <= 0.05):
            continue
        normal = np.cross(corners[1] - corners[0], corners[3] - corners[0])
        C = -R.T @ t
        if seed not in (1, 7) and np.dot(normal, C - corners.mean(0)) <= 0:
            continue                    # back face
        px = (Xc @ K.T)
        px = px[:, :2] / px[:, 2:3]
        tex = tex_cache.setdefault(seed, texture(seed))
        s = tex.shape[0]
        src = np.float32([[0, 0], [s, 0], [s, s], [0, s]])
        H = cv2.getPerspectiveTransform(src, np.float32(px))
        warped = cv2.warpPerspective(tex, H, (w, h), flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(np.full((s, s), 255, np.uint8), H, (w, h), flags=cv2.INTER_NEAREST)
        img[mask > 0] = warped[mask > 0]
    if k1 or k2:
        # apply radial (k1, k2) distortion: sample undistorted image at inverse map
        f, cx, cy = K[0, 0], K[0, 2], K[1, 2]
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        u, v = (xs - cx) / f, (ys - cy) / f
        uu, vv = u.copy(), v.copy()
        for _ in range(10):
            r2 = uu * uu + vv * vv
            d = 1 + k1 * r2 + k2 * r2 * r2
            uu, vv = u / d, v / d
        img = cv2.remap(img, (uu * f + cx).astype(np.float32), (vv * f + cy).astype(np.float32), cv2.INTER_LINEAR)
    return img


def make_scene(out_dir: str, n: int = 24, w: int = 1280, h: int = 960, f: float = 1100.0, k1: float = 0.0, k2: float = 0.0,
               radius: float = 5.0, height: float = 3.0):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    gt = []
    for i in range(n):
        a = 2 * math.pi * i / n
        C = np.array([radius * math.cos(a), radius * math.sin(a), height + 0.4 * math.sin(3 * a)])
        R, t = look_at(C, (0, 0, 0.5))
        cv2.imwrite(str(out / f"img_{i:03d}.jpg"), render(R, t, K, w, h, k1, k2), [cv2.IMWRITE_JPEG_QUALITY, 95])
        gt.append(C)
    return [str(out / f"img_{i:03d}.jpg") for i in range(n)], np.array(gt), K


def make_flyover(out_dir: str, rows: int = 4, cols: int = 6, w: int = 1280, h: int = 960, f: float = 1000.0,
                 altitude: float = 5.0, spacing: float = 0.9):
    """Nadir-ish grid flight (lawn-mower order) over the ground and box."""
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    paths, gt = [], []
    n = 0
    for r in range(rows):
        cs = range(cols) if r % 2 == 0 else reversed(range(cols))
        for c in cs:
            C = np.array([(c - (cols - 1) / 2) * spacing, (r - (rows - 1) / 2) * spacing, altitude])
            target = C + np.array([0.15, 0.1, -1.0])
            R, t = look_at(C, target, up=(0, 1, 0))
            p = out / f"fly_{n:03d}.jpg"
            cv2.imwrite(str(p), render(R, t, K, w, h), [cv2.IMWRITE_JPEG_QUALITY, 95])
            paths.append(str(p)); gt.append(C); n += 1
    return paths, np.array(gt), K


def make_video(path: str, kind: str = "orbit", n: int = 150, w: int = 960, h: int = 720, f: float = 850.0,
               fps: int = 30, pause: int = 25, blurry: int = 6):
    """A synthetic phone video. kind="orbit": the camera walks round the scene.
    kind="turntable": the camera stands still and the object spins on a
    turntable in front of a static background (camera poses below are in the
    object's frame). Includes a pause (camera/table not moving) and a few
    motion-blurred frames, like real footage. Returns (path, gt centres per
    frame, K)."""
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    rng = np.random.default_rng(5)
    blur_at = set(rng.choice(np.arange(10, n - 10), blurry, replace=False).tolist())
    if kind == "turntable":
        fl = faces(ground=1.4, ground_seed=7)
        bg = cv2.resize(texture(9), (w, h))
        radius, height = 4.2, 2.4
    else:
        fl, bg, radius, height = faces(), None, 5.0, 3.0
    gt = []
    for i in range(n):
        a = 2 * math.pi * (max(0, i - pause) if i >= n // 3 + pause else min(i, n // 3)) / (n - pause)
        C = np.array([radius * math.cos(a), radius * math.sin(a), height])
        R, t = look_at(C, (0, 0, 0.5))
        img = render(R, t, K, w, h, face_list=fl, background=bg)
        if i in blur_at:
            k = np.zeros((1, 25), np.float32); k[0, :] = 1 / 25
            img = cv2.filter2D(img, -1, k)
        img = cv2.add(img, rng.integers(0, 4, img.shape, dtype=np.uint8))       # sensor noise
        vw.write(img); gt.append(C)
    vw.release()
    return path, np.array(gt), K


def make_edited_video(path: str, w: int = 960, h: int = 540, fps: int = 25):
    """An 'edited review video' of the test object: three moving shots at different
    zooms, a static talking-head shot in between, hard cuts, a burned-in channel logo
    and changing subtitles. Returns the shots' ground-truth camera centres."""
    shots = [  # (start angle, end angle, frames, focal) ; None = static unrelated shot
        (0.0, 80.0, 60, 800.0), None, (130.0, 220.0, 60, 1100.0), (250.0, 340.0, 60, 650.0)]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    rng = np.random.default_rng(5)
    talk = cv2.GaussianBlur((rng.random((h, w, 3)) * 255).astype(np.uint8), (0, 0), 25)
    cv2.circle(talk, (w // 2, h // 2), h // 4, (90, 120, 200), -1)
    gt, n = [], 0
    subs = ["this car feels fast", "look at the wheels", "the interior is nice", "lets talk price"]
    for s in shots:
        frames = 40 if s is None else s[2]
        for k in range(frames):
            if s is None:
                img = talk.copy()
            else:
                a0, a1, _, f = s
                a = math.radians(a0 + (a1 - a0) * k / (frames - 1))
                C = np.array([5.0 * math.cos(a), 5.0 * math.sin(a), 2.6])
                R, t = look_at(C, (0, 0, 0.5))
                K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
                img = render(R, t, K, w, h)
                gt.append(C)
            # burned-in overlays: channel logo (static) + subtitles (change every 30 frames)
            cv2.rectangle(img, (w - 190, 18), (w - 22, 70), (255, 255, 255), -1)
            cv2.putText(img, "CARTV", (w - 178, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (20, 20, 220), 4)
            cv2.putText(img, subs[(n // 30) % 4], (w // 2 - 200, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (255, 255, 255), 3)
            vw.write(img); n += 1
    vw.release()
    return np.array(gt)


def _tiles(seed, g=9.0, cx=0.0, cy=0.0, n=6):
    out, s = [], 2 * g / n
    for i in range(n):
        for j in range(n):
            x0, y0 = cx - g + i * s, cy - g + j * s
            out.append((np.array([[x0, y0, 0], [x0 + s, y0, 0], [x0 + s, y0 + s, 0], [x0, y0 + s, 0]], float),
                        seed + i * n + j))
    return out


def _walls(seed, g=9.0, hgt=5.0, cx=0.0, cy=0.0):
    c = [(cx - g, cy - g), (cx + g, cy - g), (cx + g, cy + g), (cx - g, cy + g)]
    out = []
    for k in range(4):
        (x0, y0), (x1, y1) = c[k], c[(k + 1) % 4]
        for m in range(6):
            a0, a1 = m / 6, (m + 1) / 6
            xa, ya, xb, yb = x0 + (x1 - x0) * a0, y0 + (y1 - y0) * a0, x0 + (x1 - x0) * a1, y0 + (y1 - y0) * a1
            q = np.array([[xa, ya, 0], [xb, yb, 0], [xb, yb, hgt], [xa, ya, hgt]], float)
            out += [(q, seed + k * 6 + m), (q[::-1].copy(), seed + k * 6 + m)]
    return out


def make_two_setups(out_dir: str, n_per: int = 14, w: int = 960, h: int = 720, f: float = 820.0,
                    same_room: bool = True, spans=((0, 200), (150, 360))):
    """The same box filmed in two setups: between them it was turned 90 degrees and moved,
    and the camera ring changed (radius 5, then 6.5). same_room: the room around it stayed
    put, so lining up the room puts the two halves of the box in the wrong place, which is
    what happens with a car filmed in one car park from two days. Otherwise each setup has
    its own floor and walls. Returns the photos, the true camera centres in the BOX's own
    frame, and K."""
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    setups = [(0.0, np.array([0.0, 0.0, 0.0]), 100, 300, 5.0),
              (90.0, np.array([1.5, -0.7, 0.0]), 100 if same_room else 200, 300 if same_room else 400, 6.5)]
    paths, gt = [], []
    for s, ((yaw, T, gseed, wseed, rad), (a0, a1)) in enumerate(zip(setups, spans)):
        c, sn = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        Ro = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]])
        cx, cy = (0.0, 0.0) if same_room else (T[0], T[1])
        fl = _tiles(gseed, cx=cx, cy=cy) + _walls(wseed, cx=cx, cy=cy) + \
            [(cor @ Ro.T + T, sd) for cor, sd in faces()[1:]]
        for i in range(n_per):
            a = math.radians(a0 + (a1 - a0) * i / (n_per - 1))
            Co = np.array([rad * math.cos(a), rad * math.sin(a), 2.6 + 0.3 * math.sin(3 * a)])
            R, t = look_at(Ro @ Co + T, Ro @ np.array([0, 0, 0.5]) + T)
            p = out / f"sess{s}_{i:03d}.jpg"
            cv2.imwrite(str(p), render(R, t, K, w, h, face_list=fl), [cv2.IMWRITE_JPEG_QUALITY, 94])
            paths.append(str(p)); gt.append(Co)
    return paths, np.array(gt), K
