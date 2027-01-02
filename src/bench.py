"""
The test bench: the same sets, the same settings, every time, so a change is judged by
numbers and pictures and not by eye on one lucky set.

A bench file (JSON) lists the sets. Five kinds:

  photos       a folder of photos → full alignment (align.py's pipeline), then optionally
               Alignner's own splats scored on held-out photos (every 8th).
               Measures: photos placed, reprojection error, time, and how far each camera
               moved compared with the baseline run (rotation in degrees, position as a
               share of the camera spread). That last one is what says the alignment still
               makes sense after a change, not just that it ran.
  shot_angles  cut-out photos + the angle each was shot from → shot-angle placement.
               Measures: outline match per photo, fitted angles, time. With "reference"
               cut-outs (clean ones) it also builds from those and reports how far the
               cameras placed from your cut-outs are from the ones placed from clean ones.
               "mirror": false turns off the mirrored copies (for a car that isn't the same on
               both sides, or one that moved between photos); it is on when left out.
               Instead of "cutouts", "photos" (the whole photos) + "strokes" (a JSON of brush
               strokes per photo, as painted in the app) selects the object with the brush,
               with no cut-out drawn first. "keep_whole": true exports the whole photos
               (with masks/ saying which part is the object) instead of cut-outs.
  cutouts      photos or frames + true masks → automatic cut-outs (see src/auto_cut.py).
               Measures: overlap with the truth (IoU) per photo, time.
  object_first multiple setups of one object → automatic object masks, then a real SfM solve.
               Measures: setup count, mask overlap where truth is supplied, failed masks,
               registered photos, reprojection error and time.
  live_capture photos replayed through LiveCapture.add() and its final incremental solve.
               Measures: acceptance, registered cameras, capture score, angular coverage,
               reprojection error, solve time and next capture guidance.

    {"sets": [
      {"name": "polo", "kind": "photos", "images": "sets/polo/images", "splats": {"polish": 0}},
      {"name": "bmw", "kind": "shot_angles", "cutouts": "sets/bmw/cutouts_yours",
       "reference": "sets/bmw/cutouts_clean", "angles": "sets/bmw/angles.json"},
      {"name": "stillcam", "kind": "cutouts", "method": "still_camera",
       "images": "sets/stillcam/frames", "truth": "sets/stillcam/truth"}
    ]}

Paths are relative to the bench file. Each run writes results.json, results.md and
pictures to its own folder; with a baseline folder every number is compared and anything
that got worse beyond its tolerance is flagged (and the command exits with 1).
CPU-first, no learned AI matcher; optional CUDA splat refinement is benchmarked when installed.
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def _images(folder: Path) -> List[str]:
    return sorted(str(p) for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXT)


def _scale_uncertainty(spec: dict, root: Path) -> Optional[float]:
    """Read measured relative scale uncertainty from an explicit scale-record sidecar."""
    record = spec.get("scale_record")
    folder = spec.get("scale_folder")
    if record:
        path = root / record
    elif folder:
        path = root / folder / "alignner_scale.json"
    else:
        return None
    if not path.is_file():
        return None
    from .splat_measure import ScaleRecord
    scale = ScaleRecord.from_dict(json.loads(path.read_text(encoding="utf-8")))
    if not scale.scaled:
        return None
    uncertainty = float(scale.uncertainty_rel)
    if not np.isfinite(uncertainty) or uncertainty < 0:
        raise ValueError(f"{path.name}: scale uncertainty must be a finite non-negative value")
    return round(uncertainty, 6)


# ─────────────────────────────────────────────── comparing two sets of cameras


def similarity(A: np.ndarray, B: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Scale s, rotation R and shift t with s·R·A + t ≈ B (Umeyama), for A, B of shape (n, 3)."""
    mA, mB = A.mean(0), B.mean(0)
    a, b = A - mA, B - mB
    U, S, Vt = np.linalg.svd(b.T @ a / len(A))
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    va = (a ** 2).sum() / len(A)
    s = float(np.trace(np.diag(S) @ D) / va) if va > 0 else 1.0
    return s, R, mB - s * R @ mA


def compare_cameras(ref: Dict[str, Tuple[np.ndarray, np.ndarray]],
                    new: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> dict:
    """How far the cameras in `new` are from those in `ref` (both {name: (R, t)}, world→camera),
    after the best similarity (alignments are only defined up to scale, turn and shift).
    position: distance as a share of the reference cameras' spread; rotation: degrees."""
    names = sorted(set(ref) & set(new))
    out = {"common": len(names), "missing": sorted(set(ref) - set(new)), "extra": sorted(set(new) - set(ref))}
    if len(names) < 3:
        out.update(position_median=None, position_max=None, rotation_median=None, rotation_max=None)
        return out
    C_ref = np.array([-ref[n][0].T @ ref[n][1] for n in names])
    C_new = np.array([-new[n][0].T @ new[n][1] for n in names])
    s, Rs, t = similarity(C_new, C_ref)
    moved = C_new @ (s * Rs).T + t
    spread = float(np.sqrt(((C_ref - C_ref.mean(0)) ** 2).sum(1).mean())) or 1.0
    pos = np.linalg.norm(moved - C_ref, axis=1) / spread
    rot = []
    for n in names:
        # camera-to-world of the new one, taken into the reference frame
        Rn = new[n][0] @ Rs.T
        dR = Rn @ ref[n][0].T
        rot.append(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))
    rot = np.array(rot)
    out.update(position_median=float(np.median(pos)), position_max=float(pos.max()),
               rotation_median=float(np.median(rot)), rotation_max=float(rot.max()),
               per_photo={n: {"position": float(p), "rotation": float(r)} for n, p, r in zip(names, pos, rot)})
    return out


def cameras_of(colmap_folder: str) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    from .splat_make import load_colmap
    sc = load_colmap(colmap_folder)
    return {Path(n).name: (np.asarray(R, float), np.asarray(t, float).ravel()) for n, R, t in zip(sc.names, sc.R, sc.t)}


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def _alpha(path: str) -> Optional[np.ndarray]:
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        return None
    if im.ndim == 3 and im.shape[2] == 4:
        return im[..., 3] > 127
    g = im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return g > 127


# ─────────────────────────────────────────────── the three kinds of set


def run_photos(spec: dict, root: Path, work: Path, base: Optional[Path], pr) -> dict:
    from .sfm import IncrementalSfM, export_colmap
    from .splat_make import load_colmap
    imgs = _images(root / spec["images"])
    t0 = time.time()
    sfm = IncrementalSfM(progress=lambda f, m: pr(0.6 * f, m), **spec.get("align", {}))
    rec = sfm.run(imgs)
    secs = time.time() - t0
    out = work / "colmap"
    shutil.rmtree(out, ignore_errors=True)
    export_info = export_colmap(rec, str(out))
    # Re-open the actual export through Alignner's importer; file existence alone
    # is not enough to call a COLMAP export interoperable.
    colmap_ok = False
    try:
        exported_scene = load_colmap(str(out))
        expected_primary = len(rec.registered_views)
        components = int(export_info.get("components", 1))
        component_files = all(
            all((out / "sparse" / str(i) / name).is_file()
                for name in ("cameras.bin", "images.bin", "points3D.bin"))
            for i in range(components)
        )
        colmap_ok = (bool(exported_scene.names)
                     and len(exported_scene.names) == len(exported_scene.R) == expected_primary
                     and component_files)
    except Exception:  # noqa: BLE001 — record failed export validation in the report
        colmap_ok = False
    st = rec.stats()
    err = st.get("mean_reprojection_error_px")
    from .reconstruction_advisor import diagnose
    advisor = diagnose(rec)
    res = {"photos": len(imgs), "placed": st["registered"], "seconds": round(secs, 1), "points": st["points"],
           "reprojection_px": round(float(err), 3) if err is not None else None,
           "track_length": round(float(st["mean_track_length"] or 0), 2),
           "advisor": {k: advisor[k] for k in ("diagnosis", "evidence_gap", "confidence",
                                                "angular_coverage", "pose_outliers", "components",
                                                "next_photo_direction", "recommendations", "image_quality")},
           "reconstruction": {"photos": len(imgs), "registered": st["registered"],
                              "reprojection_px": round(float(err), 3) if err is not None else None,
                              "mean_track_length": round(float(st["mean_track_length"] or 0), 2),
                              "angular_coverage": advisor["angular_coverage"],
                              "confidence": advisor["confidence"], "pose_outliers": advisor["pose_outliers"],
                              "components": advisor["components"],
                              "poor_images": advisor["image_quality"]["poor"],
                              "input_images_inspected": advisor["image_quality"]["inspected"],
                              "poor_image_fraction": advisor["image_quality"]["poor_fraction"]},
           "exports": {"colmap": colmap_ok, "verified_round_trip": colmap_ok}}
    ref = None
    if spec.get("reference"):
        ref = root / spec["reference"]
    elif base is not None and (base / spec["name"] / "colmap" / "sparse").exists():
        ref = base / spec["name"] / "colmap"
    if ref is not None:
        cmp_ = compare_cameras(cameras_of(str(ref)), cameras_of(str(out)))
        res["vs_baseline"] = {k: v for k, v in cmp_.items() if k != "per_photo"}
        res["vs_baseline_per_photo"] = cmp_.get("per_photo", {})
    if spec.get("splats") is not None:
        from .splat_make import splats_from_export, write_splat_ply, load_colmap
        from .splat_eval import load_splats, score
        sp_opts = dict(spec["splats"])
        t1 = time.time()
        ply = work / "splats.ply"
        try:
            # Preserve the historical benchmark path unless dense reconstruction is
            # explicitly requested. Dense stereo is an expensive, materially different
            # input to splat generation; enabling it implicitly changes old benchmark
            # configurations and makes before/after results incomparable.
            # Use "dense": true (or a dense-options object) to measure that path.
            dense_opt = sp_opts.get("dense", False)
            if dense_opt:
                from .dense import densify, write_ply
                dense_opts = {} if dense_opt is True else dict(dense_opt)
                dense_opts.setdefault("max_side", 1000)
                dense_opts.setdefault("per_image", 3)
                dense_opts.setdefault("step", 1)
                dense_opts.setdefault("voxels_across", 1000)
                dense_opts.setdefault("refine", True)
                dense_opts.setdefault("min_views", 2)
                try:
                    dense = densify(
                        rec, **dense_opts,
                        progress=lambda f, m: pr(0.6 + 0.2 * f, m),
                    )
                    if len(dense) == 0:
                        raise ValueError("Dense reconstruction returned an empty cloud.")
                    dense_path = out / "dense_points.ply"
                    write_ply(str(dense_path), dense, rec=rec)
                    if not dense_path.is_file() or dense_path.stat().st_size <= 0:
                        raise IOError("Dense cloud PLY was not written.")
                    res["dense_cloud"] = {
                        "status": "built", "points": len(dense),
                        "pairs_used": int(dense.pairs_used),
                        "support_median": float(np.median(dense.support)) if len(dense.support) else 0.0,
                        "exported": True,
                    }
                except Exception as exc:
                    res["dense_cloud"] = {
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    raise
            else:
                res["dense_cloud"] = {"status": "disabled", "reason": "splats.dense=false"}
            sp, info = splats_from_export(
                str(out),
                polish_steps=int(sp_opts.get("polish", 0)),
                polish_backend=str(sp_opts.get("polish_backend", "cpu")),
                polish_width=int(sp_opts.get("polish_width", 480)),
                structure=float(sp_opts.get("structure", 0.2)),
                view_colour=sp_opts.get("view_colour"),
                exposure_balance=sp_opts.get("exposure_balance"),
                surroundings=bool(sp_opts.get("surroundings", False)),
                progress=lambda f, m: pr(0.8 + 0.15 * f, m),
            )
            res["splat_build_info"] = info
            write_splat_ply(str(ply), sp)
            # Read the emitted Gaussian PLY back through the standard 3DGS loader.
            # Validate finite geometry, opacity, scale and quaternion data before scoring.
            loaded = load_splats(str(ply))
            required = ("xyz", "scale", "rot", "alpha", "sh")
            gaussian_ok = (all(k in loaded for k in required)
                           and len(loaded["xyz"]) > 0
                           and len(loaded["xyz"]) == len(sp["xyz"])
                           and all(np.isfinite(np.asarray(loaded[k])).all() for k in required))
            res["exports"]["gaussian_ply"] = bool(gaussian_ok)
            res["exports"]["verified_round_trip"] = bool(res["exports"]["colmap"] and gaussian_ok)
        except Exception as exc:  # noqa: BLE001 — preserve reconstruction evidence if splat export fails
            res["exports"]["gaussian_ply"] = False
            res["exports"]["verified_round_trip"] = False
            res["splats_error"] = f"{type(exc).__name__}: {exc}"
        else:
            held_out_available = int(info.get("test", 0)) if isinstance(info, dict) else 0
            if not (res["exports"]["colmap"] and res["exports"]["gaussian_ply"]):
                res["splats_error"] = "Held-out scoring skipped because a required export round-trip check failed."
            elif held_out_available < 2:
                res["splats_error"] = (
                    f"Only {held_out_available} genuinely held-out view(s) are available; "
                    "at least 2 are required. Training views are never relabelled as held out."
                )
            else:
                try:
                    sc = score(load_colmap(str(out)), {"alignner": str(ply)},
                               width=int(sp_opts.get("width", 480)),
                               save_dir=str(work / "pictures"))["alignner"]
                    if int(sc.get("views", 0)) < 2:
                        res["splats_error"] = (
                            f"Only {int(sc.get('views', 0))} actually scored held-out view(s); "
                            "at least 2 are required for acceptance."
                        )
                    else:
                        res["splats"] = {
                            "psnr": round(sc["psnr"], 2), "psnr_min": round(sc["psnr_min"], 2),
                            "psnr_covered": round(sc["psnr_covered"], 2),
                            "ssim": round(sc["ssim"], 3), "ssim_min": round(sc["ssim_min"], 3),
                            "coverage": round(sc["coverage"], 4), "count": sc["splats"],
                            "held_out": sc["views"], "seconds": round(time.time() - t1, 1),
                        }
                        res["splats_per_view"] = sc.get("per_view", [])
                except Exception as exc:  # noqa: BLE001 — export remains valid even if scoring dependencies fail
                    res["splats_error"] = f"held-out scoring failed: {type(exc).__name__}: {exc}"
        finally:
            ply.unlink(missing_ok=True)
    _camera_picture(out, work / "pictures" / "cameras_from_above.jpg")
    return res


def run_shot_angles(spec: dict, root: Path, work: Path, base: Optional[Path], pr) -> dict:
    from .shot_angles import build_from_angles
    ang = json.loads((root / spec["angles"]).read_text())
    names, angles = ang["photos"], ang["angles"]

    whole = [str(root / spec["photos"] / n) for n in names] if spec.get("photos") else None

    def build(folder: str, tag: str):
        t0 = time.time()
        b = build_from_angles([str(root / folder / n) for n in names], angles, str(work / tag),
                              symmetric=bool(spec.get("mirror", True)),
                              progress=lambda f, m: pr(0.5 * f if tag == "yours" else 0.5 + 0.5 * f, m))
        return b, time.time() - t0

    if spec.get("strokes"):
        # brush strokes painted on the whole photos select the object (no cut-out drawn first)
        from .photo_boxes import cutout
        strokes = json.loads((root / spec["strokes"]).read_text())
        sel = work / "selected"
        sel.mkdir(parents=True, exist_ok=True)
        for n, w_ in zip(names, whole):
            rgba = cutout(w_, None, side=100_000, strokes=strokes.get(n) or None,
                          exact=bool(spec.get("exact", False)))
            if rgba is None:
                raise ValueError(f"The brush strokes on {n} select nothing.")
            cv2.imwrite(str(sel / n), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
        t0 = time.time()
        b = build_from_angles([str(sel / n) for n in names], angles, str(work / "yours"),
                              symmetric=bool(spec.get("mirror", True)),
                              progress=lambda f, m: pr(0.5 * f, m))
        secs = time.time() - t0
    else:
        b, secs = build(spec["cutouts"], "yours")
    if spec.get("keep_whole") and whole:
        from .shot_angles import keep_whole_photos
        keep_whole_photos(str(work / "yours"), whole)
    res = {"photos": len(names), "seconds": round(secs, 1),
           "outline_match": [round(float(m), 3) for m in b.match],
           "outline_match_mean": round(float(np.mean(b.match)), 3),
           "outline_match_min": round(float(np.min(b.match)), 3),
           "angles": [round(float(a) % 360, 1) for a in b.angles],
           "heights": [round(float(h), 1) for h in b.heights]}
    _camera_picture(work / "yours", work / "pictures" / "cameras_from_above.jpg")
    if spec.get("strokes") and spec.get("reference"):
        ious = []
        for n in names:
            a, t = _alpha(str(work / "selected" / n)), _alpha(str(root / spec["reference"] / n))
            ious.append(None if a is None or t is None or a.shape != t.shape
                        else round(float((a & t).sum() / max((a | t).sum(), 1)), 3))
        res["brush_selection_vs_reference"] = ious
    if spec.get("reference"):
        r, _ = build(spec["reference"], "clean")
        da = [abs((float(x) - float(y) + 180) % 360 - 180) for x, y in zip(b.angles, r.angles)]
        dh = [abs(float(x) - float(y)) for x, y in zip(b.heights, r.heights)]
        res["vs_clean_cutouts"] = {"angle_off_mean": round(float(np.mean(da)), 1),
                                   "angle_off_max": round(float(np.max(da)), 1),
                                   "height_off_mean": round(float(np.mean(dh)), 1),
                                   "outline_match_clean": [round(float(m), 3) for m in r.match]}
        # the real test of placement: the cameras placed from your cut-outs, scored on the
        # clean outlines (does the shape they make fit the car itself?)
        try:
            res["fit_on_clean_outlines"] = _fit_on(work / "yours", [str(root / spec["reference"] / n) for n in names])
        except Exception as e:  # noqa: BLE001 — a bonus number
            res["fit_on_clean_outlines_error"] = str(e)
    return res


def _fit_on(colmap_dir: Path, truth_paths: Sequence[str]) -> List[float]:
    """IoU of the exported sparse shape's outline (from the placed cameras) with true masks."""
    from .splat_make import load_colmap
    sc = load_colmap(str(colmap_dir))
    by_name = {}
    for i, n in enumerate(sc.names):
        if n.startswith("mirror_") or n.startswith("closeup_"):
            continue
        by_name[n.split("_", 1)[1] if n[:2].isdigit() else n] = i
    P = sc.xyz
    out = []
    for tp in truth_paths:
        tm = _alpha(tp)
        i = by_name.get(Path(tp).name)
        if tm is None or i is None:
            out.append(None)
            continue
        h, w = tm.shape
        w0, h0 = sc.size[i]
        K = sc.K[i].copy(); K[0] *= w / w0; K[1] *= h / h0
        X = P @ np.asarray(sc.R[i]).T + np.asarray(sc.t[i]).ravel()
        X = X[X[:, 2] > 1e-6]
        uv = X @ K.T
        u = np.round(uv[:, 0] / uv[:, 2]).astype(int); v = np.round(uv[:, 1] / uv[:, 2]).astype(int)
        ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        m = np.zeros((h, w), np.uint8)
        m[v[ok], u[ok]] = 1
        k = max(3, int(0.012 * max(w, h))) | 1
        m = cv2.morphologyEx(cv2.dilate(m, np.ones((3, 3), np.uint8)), cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        f = np.zeros_like(m); cv2.drawContours(f, cnts, -1, 1, -1)
        out.append(round(iou(f, tm), 3))
    return out


def run_cutouts(spec: dict, root: Path, work: Path, base: Optional[Path], pr) -> dict:
    from . import auto_cut
    imgs = _images(root / spec["images"])
    truth_dir = root / spec["truth"]
    t0 = time.time()
    method = spec.get("method", "still_camera")
    opts = dict(spec.get("options", {}))
    if opts.get("background"):
        opts["background"] = str(root / opts["background"])
    if method == "still_camera":
        masks = auto_cut.still_camera(imgs, progress=pr, **opts)
    elif method == "walk_around":
        masks = auto_cut.walk_around(imgs, progress=pr, **opts)
    else:
        raise ValueError(f"unknown cut-out method {method!r}")
    secs = time.time() - t0
    scores, pics = [], []
    for p in imgs:
        tm = _alpha(str(truth_dir / (Path(p).stem + ".png")))
        m = masks.get(p)
        if tm is None or m is None:
            scores.append(0.0 if tm is not None else None)
            continue
        if m.shape != tm.shape:
            m = cv2.resize(m.astype(np.uint8), (tm.shape[1], tm.shape[0]), interpolation=cv2.INTER_NEAREST)
        scores.append(round(iou(m, tm), 3))
        pics.append(_mask_picture(cv2.imread(p), m > 0, tm))
    if pics:
        (work / "pictures").mkdir(parents=True, exist_ok=True)
        _grid(pics, str(work / "pictures" / "cutouts.jpg"))
    got = [s for s in scores if s is not None]
    return {"photos": len(imgs), "seconds": round(secs, 1), "iou": scores,
            "iou_mean": round(float(np.mean(got)), 3) if got else None,
            "iou_min": round(float(np.min(got)), 3) if got else None}




def run_object_first(spec: dict, root: Path, work: Path, base: Optional[Path], pr) -> dict:
    """Benchmark object-first multi-setup masking followed by a real SfM solve."""
    from .object_first import object_first
    from .sfm import IncrementalSfM, export_colmap
    from .reconstruction_advisor import diagnose, inspect_input_images

    imgs = _images(root / spec["images"])
    if len(imgs) < 2:
        raise ValueError("object_first benchmark needs at least two photos")
    setups = None
    if spec.get("setups"):
        raw = spec["setups"]
        setups = json.loads((root / raw).read_text()) if isinstance(raw, str) else dict(raw)
    boxes = None
    if spec.get("boxes"):
        boxes = json.loads((root / spec["boxes"]).read_text())
    t0 = time.time()
    result = object_first(
        imgs, str(work / "cutouts"), setups=setups, boxes=boxes,
        use_3d=bool(spec.get("use_3d", True)),
        progress=lambda f, m: pr(0.45 * f, m),
    )
    if len(result.paths) < 2:
        raise ValueError(f"object-first found only {len(result.paths)} usable cut-outs")
    sfm = IncrementalSfM(progress=lambda f, m: pr(0.45 + 0.45 * f, m), **spec.get("align", {}))
    rec = sfm.run(result.paths)
    out = work / "colmap"
    shutil.rmtree(out, ignore_errors=True)
    export_info = export_colmap(rec, str(out)) or {}
    stats = rec.stats()
    # The SfM solve uses transparent cut-outs, but source-photo health must be
    # measured on the original captures, not on their intentionally dark alpha areas.
    cut_to_original = {cut: original for original, cut in result.cutout_of.items()}
    for view in getattr(rec, "views", []):
        view.path = cut_to_original.get(view.path, view.path)
    advisor = diagnose(rec)
    advisor["image_quality"] = inspect_input_images(imgs)
    colmap_ok = False
    try:
        from .splat_make import load_colmap
        exported_scene = load_colmap(str(out))
        expected_primary = len(rec.registered_views)
        components = int(export_info.get("components", 1))
        component_files = all(
            all((out / "sparse" / str(i) / name).is_file()
                for name in ("cameras.bin", "images.bin", "points3D.bin"))
            for i in range(components)
        )
        colmap_ok = (bool(exported_scene.names)
                     and len(exported_scene.names) == len(exported_scene.R) == expected_primary
                     and component_files)
    except Exception:  # noqa: BLE001 — record failed export validation in the report
        colmap_ok = False
    truth_dir = root / spec["truth"] if spec.get("truth") else None
    mask_scores = []
    if truth_dir is not None:
        for original in imgs:
            truth = _alpha(str(truth_dir / (Path(original).stem + ".png")))
            mask = result.masks.get(original)
            if truth is None or mask is None:
                continue
            if mask.shape != truth.shape:
                mask = cv2.resize(mask.astype(np.uint8), (truth.shape[1], truth.shape[0]),
                                  interpolation=cv2.INTER_NEAREST) > 0
            mask_scores.append(iou(mask, truth))
    elapsed = time.time() - t0
    placed = int(stats.get("registered", 0))
    res = {
        "photos": len(imgs),
        "setups": len(set(result.setups.values())),
        "cutouts": len(result.paths),
        "failed_cutouts": len(result.missing),
        "missing_photos": [Path(p).name for p in result.missing],
        "method": result.how,
        "seeds": [Path(p).name for p in result.seeds],
        "placed": placed,
        "registration_rate": round(placed / len(result.paths), 4) if result.paths else 0.0,
        "reprojection_px": round(float(stats["mean_reprojection_error_px"]), 3)
            if stats.get("mean_reprojection_error_px") is not None else None,
        "mask_iou": round(float(np.mean(mask_scores)), 4) if mask_scores else None,
        "mask_iou_per_photo": [round(float(v), 4) for v in mask_scores],
        "diagnostics": list(result.diagnostics),
        "points": int(stats.get("points", 0)),
        "seconds": round(elapsed, 1),
        "summary": result.summary(),
        "advisor": {k: advisor[k] for k in ("diagnosis", "evidence_gap", "confidence",
                                             "angular_coverage", "pose_outliers", "components",
                                             "next_photo_direction", "recommendations", "image_quality")},
        "reconstruction": {
            "photos": len(result.paths), "registered": placed,
            "reprojection_px": round(float(stats["mean_reprojection_error_px"]), 3)
                if stats.get("mean_reprojection_error_px") is not None else None,
            "mean_track_length": round(float(stats.get("mean_track_length") or 0), 2),
            "angular_coverage": advisor["angular_coverage"], "confidence": advisor["confidence"],
            "pose_outliers": advisor["pose_outliers"], "components": advisor["components"],
            "poor_images": advisor["image_quality"]["poor"],
            "input_images_inspected": advisor["image_quality"]["inspected"],
            "poor_image_fraction": advisor["image_quality"]["poor_fraction"],
        },
        "exports": {"colmap": bool(colmap_ok), "verified_round_trip": bool(colmap_ok)},
    }

    if spec.get("splats") is not None:
        from .splat_make import splats_from_export, write_splat_ply, load_colmap
        from .splat_eval import load_splats, score
        sp_opts = dict(spec["splats"])
        ply = work / "splats.ply"
        try:
            sp, info = splats_from_export(
                str(out), polish_steps=int(sp_opts.get("polish", 0)),
                polish_backend=str(sp_opts.get("polish_backend", "cpu")),
                polish_width=int(sp_opts.get("width", 480)),
                structure=float(sp_opts.get("structure", 0.2)),
                exposure_balance=sp_opts.get("exposure_balance"),
                view_colour=sp_opts.get("view_colour"),
                progress=lambda f, m: pr(0.9 + 0.1 * f, m))
            res["splat_build_info"] = info
            gpu_metrics = info.get("gpu_refinement") if isinstance(info, dict) else None
            if isinstance(gpu_metrics, dict):
                res["peak_vram_gb"] = gpu_metrics.get("peak_vram_gb")
                res["vram_budget_gb"] = gpu_metrics.get("vram_budget_gb")
                res["gpu_backend"] = gpu_metrics.get("backend")
            write_splat_ply(str(ply), sp)
            loaded = load_splats(str(ply))
            required = ("xyz", "scale", "rot", "alpha", "sh")
            gaussian_ok = (all(k in loaded for k in required)
                           and len(loaded["xyz"]) > 0
                           and len(loaded["xyz"]) == len(sp["xyz"])
                           and all(np.isfinite(np.asarray(loaded[k])).all() for k in required))
            res["exports"]["gaussian_ply"] = bool(gaussian_ok)
            res["exports"]["verified_round_trip"] = bool(res["exports"]["colmap"] and gaussian_ok)
        except Exception as exc:  # noqa: BLE001 — preserve reconstruction evidence if splat export fails
            res["exports"]["gaussian_ply"] = False
            res["exports"]["verified_round_trip"] = False
            res["splats_error"] = f"{type(exc).__name__}: {exc}"
        else:
            held_out_available = int(info.get("test", 0)) if isinstance(info, dict) else 0
            if not (res["exports"]["colmap"] and res["exports"]["gaussian_ply"]):
                res["splats_error"] = "Held-out scoring skipped because a required export round-trip check failed."
            elif held_out_available < 2:
                res["splats_error"] = (
                    f"Only {held_out_available} genuinely held-out view(s) are available; "
                    "at least 2 are required. Training views are never relabelled as held out."
                )
            else:
                try:
                    sc = score(load_colmap(str(out)), {"alignner": str(ply)},
                               width=int(sp_opts.get("width", 480)),
                               save_dir=str(work / "pictures"))["alignner"]
                    if int(sc.get("views", 0)) < 2:
                        res["splats_error"] = (
                            f"Only {int(sc.get('views', 0))} actually scored held-out view(s); "
                            "at least 2 are required for acceptance."
                        )
                    else:
                        res["splats"] = {
                            "psnr": round(sc["psnr"], 2), "psnr_min": round(sc["psnr_min"], 2),
                            "psnr_covered": round(sc["psnr_covered"], 2),
                            "ssim": round(sc["ssim"], 3), "ssim_min": round(sc["ssim_min"], 3),
                            "coverage": round(sc["coverage"], 4), "count": sc["splats"],
                            "held_out": sc["views"], "seconds": round(time.time() - t0, 1),
                        }
                        res["splats_per_view"] = sc.get("per_view", [])
                except Exception as exc:  # noqa: BLE001 — export remains valid even if scoring dependencies fail
                    res["splats_error"] = f"held-out scoring failed: {type(exc).__name__}: {exc}"
        finally:
            ply.unlink(missing_ok=True)

    scale_uncertainty = _scale_uncertainty(spec, root)
    advanced = {"session_count": res["setups"]}
    if scale_uncertainty is not None:
        advanced["scale_uncertainty"] = scale_uncertainty
    if "splats" in res:
        advanced["held_out_views"] = int(res["splats"]["held_out"])
    if isinstance(spec.get("advanced"), dict) and "underside_coverage" in spec["advanced"]:
        advanced["underside_coverage"] = float(spec["advanced"]["underside_coverage"])
    res["advanced"] = advanced

    res["seconds"] = round(time.time() - t0, 1)
    _camera_picture(out, work / "pictures" / "cameras_from_above.jpg")
    return res

def run_live_capture(spec: dict, root: Path, work: Path, base: Optional[Path], pr) -> dict:
    """Replay original photos through the phone's LiveCapture path and measure the solve."""
    from .live import LiveCapture

    imgs = _images(root / spec["images"])
    if not imgs:
        raise ValueError("live_capture benchmark has no input photos")
    opts = dict(spec.get("capture", {}))
    session = LiveCapture(
        str(work / "session"),
        has_inside=bool(opts.get("has_inside", False)),
        has_under=bool(opts.get("has_under", False)),
        span=float(opts.get("span", 360)),
        max_features=int(opts.get("max_features", 6000)),
        feature_max_side=int(opts.get("feature_max_side", 1600)),
        min_new=int(opts.get("min_new", 1)),
    )
    try:
        modes = dict(spec.get("modes", {}))
        submitted, flagged = 0, []
        started = time.time()
        for i, path in enumerate(imgs):
            try:
                feedback = session.add(Path(path).read_bytes(), mode=modes.get(Path(path).name, "outside"),
                                       name=Path(path).name)
                submitted += 1
                if feedback.get("issues"):
                    flagged.append({"photo": Path(path).name, "issues": list(feedback["issues"])})
            except (OSError, ValueError) as exc:
                flagged.append({"photo": Path(path).name, "issues": [str(exc)]})
            pr(0.45 * (i + 1) / len(imgs), f"capture replay: {i + 1}/{len(imgs)} photos")
        if submitted < 3:
            raise ValueError(f"live capture replay submitted only {submitted} usable image files; at least 3 are needed")
        session.solve()
        elapsed = time.time() - started
        status = session.status()
        total = int(status.get("photos", submitted))
        placed = int(status.get("placed", 0))
        shots = status.get("shots") or []
        accepted = sum(1 for shot in shots if shot.get("ok") is True)
        parts = status.get("parts") or {}
        part_coverage = {}
        for part_name in ("outside", "inside", "underside"):
            part = parts.get(part_name)
            if isinstance(part, dict) and part.get("value") is not None:
                value = float(part["value"])
                if np.isfinite(value):
                    part_coverage[part_name] = round(value, 4)
        stats = session.rec.stats() if session.rec is not None else {}
        solve_ok = session.rec is not None and not status.get("error")
        advisor = None
        advisor_error = None
        if session.rec is not None:
            try:
                from .reconstruction_advisor import diagnose
                advisor = diagnose(session.rec)
            except Exception as exc:  # noqa: BLE001 — retain live-capture metrics if advisor inspection fails
                advisor_error = f"{type(exc).__name__}: {exc}"
        reconstruction_photos = len(getattr(session.rec, "views", [])) if session.rec is not None else total
        if not reconstruction_photos:
            reconstruction_photos = total
        result = {
            "photos": total,
            "submitted": submitted,
            "accepted": accepted,
            "flagged_count": len(flagged),
            "placed": placed,
            "registration_rate": round(placed / total, 4) if total else 0.0,
            "capture_quality_rate": round(accepted / total, 4) if total else 0.0,
            "solve_ok": solve_ok,
            "capture_score": int(status.get("score", 0)),
            "coverage": round(float((parts.get("coverage") or {}).get("value", 0.0)), 4),
            "part_coverage": part_coverage,
            "underside_coverage": part_coverage.get("underside"),
            "dome": status.get("dome", []),
            "next_instruction": status.get("next"),
            "solve_seconds": round(float(status.get("solve_seconds", elapsed)), 2),
            "total_seconds": round(elapsed, 2),
            "reprojection_px": round(float(stats["mean_reprojection_error_px"]), 3)
                if stats.get("mean_reprojection_error_px") is not None else None,
            "advisor": ({k: advisor[k] for k in ("diagnosis", "evidence_gap", "confidence",
                                                   "angular_coverage", "pose_outliers", "components",
                                                   "next_photo_direction", "recommendations", "image_quality")}
                        if advisor is not None else None),
            "advisor_error": advisor_error,
            "reconstruction": {
                "photos": reconstruction_photos, "registered": placed,
                "reprojection_px": round(float(stats["mean_reprojection_error_px"]), 3)
                    if stats.get("mean_reprojection_error_px") is not None else None,
                "mean_track_length": (round(float(stats["mean_track_length"]), 2)
                                      if stats.get("mean_track_length") is not None else None),
                "angular_coverage": advisor["angular_coverage"] if advisor is not None else None,
                "confidence": advisor["confidence"] if advisor is not None else None,
                "pose_outliers": advisor["pose_outliers"] if advisor is not None else None,
                "components": advisor["components"] if advisor is not None else None,
                "poor_images": advisor["image_quality"]["poor"] if advisor is not None else None,
                "input_images_inspected": advisor["image_quality"]["inspected"] if advisor is not None else None,
                "poor_image_fraction": advisor["image_quality"]["poor_fraction"] if advisor is not None else None,
            },
            "rejected_or_flagged": flagged,
            "solve_error": status.get("error"),
        }
        pr(1.0, f"capture replay complete: {placed}/{total} registered, "
                 f"{accepted}/{total} capture-quality photos, score {result['capture_score']}/100")
        return result

    finally:
        stop = getattr(session, "stop", None)
        if callable(stop):
            stop()

KINDS: Dict[str, Callable] = {"photos": run_photos, "shot_angles": run_shot_angles, "cutouts": run_cutouts, "object_first": run_object_first, "live_capture": run_live_capture}


# ─────────────────────────────────────────────── pictures


def _mask_picture(img: np.ndarray, m: np.ndarray, truth: Optional[np.ndarray], side: int = 360) -> np.ndarray:
    """The photo with the cut-out: kept = clear, left out = dimmed; red = kept but not the
    object (background left in), yellow = the object but left out (missed)."""
    out = img.astype(np.float32)
    out[~m] *= 0.3
    if truth is not None:
        out[m & ~truth] = 0.4 * out[m & ~truth] + 0.6 * np.array([40, 40, 255])
        out[~m & truth] = 0.4 * out[~m & truth] + 0.6 * np.array([0, 220, 255])
    out = out.astype(np.uint8)
    s = side / max(out.shape[:2])
    return cv2.resize(out, (round(out.shape[1] * s), round(out.shape[0] * s)), interpolation=cv2.INTER_AREA)


def _grid(pics: List[np.ndarray], path: str, cols: int = 4) -> None:
    h = max(p.shape[0] for p in pics); w = max(p.shape[1] for p in pics)
    tiles = [cv2.copyMakeBorder(p, 0, h - p.shape[0], 0, w - p.shape[1], cv2.BORDER_CONSTANT) for p in pics]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(path, np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]),
                [cv2.IMWRITE_JPEG_QUALITY, 88])


def _camera_picture(colmap_dir: Path, path: Path, side: int = 520) -> None:
    """Cameras and points seen from above (the main ground plane), to see at a glance that
    the cameras circle the object and nothing is flipped."""
    try:
        from .splat_make import load_colmap
        sc = load_colmap(str(colmap_dir))
    except Exception:  # noqa: BLE001
        return
    C = np.array([-np.asarray(R).T @ np.asarray(t).ravel() for R, t in zip(sc.R, sc.t)])
    up = np.mean([-np.asarray(R)[1] for R in sc.R], 0); up /= np.linalg.norm(up) + 1e-12
    a = np.cross(up, [1, 0, 0]) if abs(up[0]) < 0.9 else np.cross(up, [0, 1, 0]); a /= np.linalg.norm(a)
    b = np.cross(up, a)
    P = sc.xyz[np.random.default_rng(0).choice(len(sc.xyz), min(len(sc.xyz), 20000), replace=False)] if len(sc.xyz) else np.zeros((0, 3))
    pts2 = np.c_[P @ a, P @ b]; cam2 = np.c_[C @ a, C @ b]
    allp = np.r_[cam2, pts2] if len(pts2) else cam2
    lo, hi = np.percentile(allp, 1, 0), np.percentile(allp, 99, 0)
    lo, hi = np.minimum(lo, cam2.min(0)), np.maximum(hi, cam2.max(0))
    sc_ = (side - 40) / max(hi - lo)
    img = np.full((side, side, 3), 24, np.uint8)
    to = lambda q: (int(20 + (q[0] - lo[0]) * sc_), int(20 + (q[1] - lo[1]) * sc_))
    cols = (np.clip(sc.rgb[: len(P)], 0, 255) if len(sc.rgb) >= len(P) else np.full((len(P), 3), 160)).astype(int)
    for q, c in zip(pts2, cols):
        x, y = to(q)
        if 0 <= x < side and 0 <= y < side:
            img[y, x] = c[::-1]
    for i, (q, R) in enumerate(zip(cam2, sc.R)):
        f = np.asarray(R)[2]; d = np.array([f @ a, f @ b]); d /= np.linalg.norm(d) + 1e-12
        x, y = to(q)
        cv2.circle(img, (x, y), 5, (0, 200, 255), -1)
        cv2.line(img, (x, y), (int(x + 22 * d[0]), int(y + 22 * d[1])), (0, 200, 255), 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)



class _PeakMemory:
    """Sample this process's resident memory while one benchmark set runs."""

    def __init__(self, interval: float = 0.25):
        self.interval = interval
        self.peak = 0
        self._stop = threading.Event()
        self._thread = None

    @staticmethod
    def _rss_bytes() -> int:
        try:
            import psutil
            return int(psutil.Process(os.getpid()).memory_info().rss)
        except Exception:  # noqa: BLE001 — psutil is optional
            pass
        if os.name == "nt":
            try:
                import ctypes

                class Counters(ctypes.Structure):
                    _fields_ = [
                        ("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                    ]

                counters = Counters()
                counters.cb = ctypes.sizeof(counters)
                psapi = ctypes.WinDLL("psapi")
                kernel32 = ctypes.WinDLL("kernel32")
                kernel32.GetCurrentProcess.restype = ctypes.c_void_p
                psapi.GetProcessMemoryInfo.argtypes = [
                    ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong
                ]
                psapi.GetProcessMemoryInfo.restype = ctypes.c_int
                if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
                    return int(counters.WorkingSetSize)
            except Exception:  # noqa: BLE001 — optional Windows API
                pass
        try:
            with open("/proc/self/status", encoding="ascii") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            pass
        try:
            import resource
            value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            return value if os.uname().sysname == "Darwin" else value * 1024
        except Exception:  # noqa: BLE001 — no portable resource API
            return 0

    def _sample(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self._rss_bytes())
            self._stop.wait(self.interval)

    def start(self):
        self.peak = self._rss_bytes()
        self._thread = threading.Thread(target=self._sample, name="alignner-bench-memory", daemon=True)
        self._thread.start()

    def stop(self) -> Optional[float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.interval * 4))
        self.peak = max(self.peak, self._rss_bytes())
        return round(self.peak / 1e9, 3) if self.peak > 0 else None


# ─────────────────────────────────────────────── comparing with a baseline

# metric → (higher is better?, tolerance before it counts as worse)
CHECKS = {
    "placed": (True, 0), "reprojection_px": (False, 0.05), "seconds": (False, None),
    "vs_baseline.position_median": (False, 0.02), "vs_baseline.position_max": (False, 0.05),
    "vs_baseline.rotation_median": (False, 0.5), "vs_baseline.rotation_max": (False, 2.0),
    "splats.psnr": (True, 0.2), "splats.psnr_min": (True, 0.2),
    "splats.psnr_covered": (True, 0.2), "splats.ssim": (True, 0.005),
    "splats.ssim_min": (True, 0.005), "splats.coverage": (True, 0.005),
    "outline_match_mean": (True, 0.005), "outline_match_min": (True, 0.01),
    "vs_clean_cutouts.angle_off_mean": (False, 1.0),
    "iou_mean": (True, 0.005), "iou_min": (True, 0.01),
    "registration_rate": (True, 0.0), "capture_score": (True, 1),
    "coverage": (True, 0.005), "mask_iou": (True, 0.005),
    "failed_cutouts": (False, 0), "total_seconds": (False, None),
    "peak_ram_gb": (False, 0.25), "elapsed_seconds": (False, None),
}


def _get(d: dict, key: str):
    for k in key.split("."):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def compare(new: dict, old: dict) -> List[dict]:
    """Every checked number of every set, new against old: better / same / worse."""
    rows = []
    for name, r in new.items():
        o = old.get(name)
        if not isinstance(r, dict) or o is None or "error" in r or r.get("solve_ok") is False:
            continue
        for key, (higher, tol) in CHECKS.items():
            a, b = _get(r, key), _get(o, key)
            if a is None or b is None:
                continue
            if tol is None:                         # time: reported, never a failure
                verdict = "slower" if a >= 1.25 * b + 2 else ("faster" if a <= 0.8 * b else "same")
            else:
                d = (a - b) if higher else (b - a)
                verdict = "better" if d > tol else ("worse" if d < -tol else "same")
            rows.append({"set": name, "metric": key, "before": b, "after": a, "verdict": verdict})
    return rows


def _md(results: dict, rows: List[dict]) -> str:
    lines = ["# Alignner test bench", ""]
    for name, r in results.items():
        lines.append(f"## {name}")
        if "error" in r:
            lines += [f"Failed: {r['error']}", ""]
            continue
        for k, v in r.items():
            if k.endswith("per_photo") or k.endswith("_per_view") or k == "quality_gate":
                continue
            lines.append(f"- {k}: {v}")
        gate = r.get("quality_gate")
        if isinstance(gate, dict):
            lines.append(f"- Quality gate: {gate.get('overall', 'unknown')}")
            for check in gate.get("checks", []):
                lines.append(f"  - {check.get('pillar', 'check')}: {check.get('status', 'unknown')} — {check.get('summary', '')}")
        lines.append("")
    if rows:
        lines += ["## Against the baseline", "", "| Set | Metric | Before | After | |", "|---|---|---|---|---|"]
        for x in rows:
            lines.append(f"| {x['set']} | {x['metric']} | {x['before']} | {x['after']} | {x['verdict']} |")
    return "\n".join(lines) + "\n"


@dataclass
class BenchRun:
    results: dict
    rows: List[dict]
    out_dir: str

    @property
    def worse(self) -> List[dict]:
        return [x for x in self.rows if x["verdict"] == "worse"]


def run(bench_file: str, out_dir: str, *, baseline: Optional[str] = None, only: Optional[Sequence[str]] = None,
        progress: Optional[Callable[[float, str], None]] = None) -> BenchRun:
    pr = progress or (lambda f, m: None)
    bench_file = Path(bench_file).resolve()
    root = bench_file.parent
    spec = json.loads(bench_file.read_text())
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    base = Path(baseline) if baseline else None
    sets = [s for s in spec["sets"] if not only or s["name"] in only]
    results = {}
    for k, s in enumerate(sets):
        work = out / s["name"]
        work.mkdir(parents=True, exist_ok=True)
        step = lambda f, m, k=k, s=s: pr((k + min(1.0, max(0.0, f))) / len(sets), f"{s['name']}: {m}")
        meter = _PeakMemory()
        meter.start()
        try:
            result = KINDS[s["kind"]](s, root, work, base, step)
        except Exception as e:  # noqa: BLE001 — one broken set mustn't hide the others
            result = {"error": f"{type(e).__name__}: {e}"}
        finally:
            peak_ram = meter.stop()
        if "error" not in result:
            if peak_ram is not None:
                result["peak_ram_gb"] = peak_ram
            elapsed = result.get("total_seconds", result.get("seconds", result.get("solve_seconds")))
            if elapsed is not None:
                result["elapsed_seconds"] = elapsed
            budget = (s.get("performance") or {}).get("ram_budget_gb")
            if budget is not None:
                result["ram_budget_gb"] = float(budget)
        results[s["name"]] = result
    old = {}
    if base is not None and (base / "results.json").exists():
        old = json.loads((base / "results.json").read_text())
    rows = compare(results, old)
    results_json, results_md = out / "results.json", out / "results.md"
    results_json.write_text(json.dumps(results, indent=1, default=float))
    results_md.write_text(_md(results, rows))
    # Report evidence is true only after both machine-readable and human-readable
    # artifacts have actually been written.
    report_ok = results_json.is_file() and results_json.stat().st_size > 0 and results_md.is_file() and results_md.stat().st_size > 0
    for result in results.values():
        if isinstance(result, dict) and isinstance(result.get("exports"), dict):
            result["exports"]["report"] = bool(report_ok)
    # Every benchmark set receives the same six-workstream acceptance evaluation.
    # Missing evidence stays "unknown"/"incomplete"; a benchmark must never infer a pass.
    from .quality_gate import evaluate_evidence
    for result in results.values():
        if isinstance(result, dict) and "error" not in result:
            result["quality_gate"] = evaluate_evidence(result)
    results_json.write_text(json.dumps(results, indent=1, default=float))
    results_md.write_text(_md(results, rows))
    return BenchRun(results, rows, str(out))
