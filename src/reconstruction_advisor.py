"""Evidence-based post-alignment diagnosis and next-capture guidance.

The scores are heuristics, not probabilities. The module deliberately separates
missing viewing information from weak 3D support and camera-pose risk.
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from .sfm import camera_center, project


def _unit(v):
    n = float(np.linalg.norm(v))
    return np.asarray(v, dtype=np.float64) / n if n > 1e-12 else np.zeros(3)


def _best_azimuth_bins(angles, sectors: int = 12):
    """Choose a rotation-invariant sector origin, avoiding arbitrary bin-edge losses."""
    width = 360.0 / sectors
    values = np.asarray(angles, dtype=np.float64)
    values = values[np.isfinite(values)] % 360.0
    if not len(values):
        return set(), [0] * sectors, 0.0
    best_score = None
    best_bins, best_counts, best_phase = set(), [0] * sectors, 0.0
    # The sector origin is arbitrary. Search one sector at sub-degree resolution
    # and prefer the phase that maximizes occupied sectors, then edge clearance.
    for phase in np.linspace(0.0, width, 361, endpoint=False):
        relative = (values - phase) % 360.0
        bins = np.floor(relative / width).astype(np.int64) % sectors
        counts = np.bincount(bins, minlength=sectors)
        within = relative % width
        margin = float(np.min(np.minimum(within, width - within)))
        score = (int(np.count_nonzero(counts)), margin, -float(np.std(counts)))
        if best_score is None or score > best_score:
            best_score = score
            best_bins = set(int(x) for x in np.flatnonzero(counts))
            best_counts = counts.tolist()
            best_phase = float(phase)
    return best_bins, best_counts, best_phase


def _largest_azimuth_gap(occupied, counts):
    missing = set(range(12)) - set(occupied)
    if not missing:
        return None
    runs = []
    for start in missing:
        if (start - 1) % 12 in missing:
            continue
        length, k = 0, start
        while k in missing and length < 12:
            length += 1
            k = (k + 1) % 12
        runs.append((length, start))
    if not runs:
        return None
    length, start = max(runs, key=lambda x: (x[0], -counts[x[1]]))
    middle = (start + (length - 1) / 2.0) % 12
    return float((middle + 0.5) * 30.0 % 360.0)


def _inspect_input_image(path: str):
    """Measure capture quality at a consistent ~800px scale; missing synthetic paths are ignored."""
    if not Path(path).is_file():
        return None
    image = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2)
    if image is None:
        return {"available": False, "sharpness": None, "brightness": None,
                "dark_fraction": None, "bright_fraction": None, "issues": ["unreadable"]}
    h, w = image.shape[:2]
    # Reduced decoding keeps 4K inputs memory-bounded. For small photos, reload
    # the original before scaling so the sharpness threshold stays comparable.
    if max(h, w) < 400:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            return {"available": False, "sharpness": None, "brightness": None,
                    "dark_fraction": None, "bright_fraction": None, "issues": ["unreadable"]}
        h, w = image.shape[:2]
    scale = 800.0 / max(h, w)
    if abs(scale - 1.0) > 1e-3:
        image = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                           interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    dark = float((gray < 12).mean())
    bright = float((gray > 245).mean())
    issues = []
    if sharpness < 40.0:
        issues.append("blurry or low-detail")
    if brightness < 45.0 or dark > 0.35:
        issues.append("too dark")
    if bright > 0.20:
        issues.append("overexposed or glare")
    return {"available": True, "sharpness": round(sharpness, 2), "brightness": round(brightness, 2),
            "dark_fraction": round(dark, 4), "bright_fraction": round(bright, 4), "issues": issues}


def inspect_input_images(paths) -> dict:
    """Summarize capture-quality checks for original source photos."""
    checked = [(Path(path), _inspect_input_image(str(path))) for path in paths]
    inspected = [(path, quality) for path, quality in checked if quality is not None]
    poor = [(path, quality) for path, quality in inspected if quality["issues"]]
    return {
        "inspected": len(inspected),
        "poor": len(poor),
        "poor_fraction": round(len(poor) / max(1, len(inspected)), 4),
        "poor_images": [path.name for path, _ in poor],
    }


def _component_count(rec, registered):
    """Count disconnected registered-view groups using shared feature tracks."""
    ids = {v.id for v in registered}
    parent = {vid: vid for vid in ids}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    for track in rec.tracks:
        members = [vid for vid in track.obs if vid in ids]
        if len(members) > 1:
            for vid in members[1:]:
                union(members[0], vid)
    return len({find(vid) for vid in ids}) + len(getattr(rec, "extra", []) or [])


def diagnose(rec, *, max_tracks_per_view: int = 600) -> dict:
    """Return camera/track evidence, likely evidence gap, and a useful next photo direction."""
    if not isinstance(max_tracks_per_view, int) or isinstance(max_tracks_per_view, bool) or max_tracks_per_view < 1:
        raise ValueError("max_tracks_per_view must be a positive integer.")
    views = list(rec.views)
    registered = [v for v in views if v.registered]
    points = list(rec.points)
    point_count = len(points)
    n_images = len(views)
    n_registered = len(registered)
    components = _component_count(rec, registered)
    unregistered = [Path(v.path).name for v in views if not v.registered]
    input_quality = {v.id: _inspect_input_image(v.path) for v in views}
    inspected_quality = [q for q in input_quality.values() if q is not None]
    poor_quality = [v for v in views if input_quality.get(v.id) and input_quality[v.id]["issues"]]
    poor_ratio = len(poor_quality) / max(1, len(inspected_quality))
    if points:
        stride = max(1, point_count // 20000)
        xyz_sample = np.asarray([t.xyz for t in points[::stride]], dtype=np.float64)
        centre = np.median(xyz_sample, axis=0)
        mean_track_length = float(sum(len(t.obs) for t in points) / point_count)
    else:
        centre = np.zeros(3, dtype=np.float64)
        mean_track_length = 0.0

    # Object-relative azimuth/elevation coverage. Use camera image-up to avoid
    # assuming that a scan is aligned to a particular world axis.
    ups = []
    for v in registered:
        R, _ = cv2.Rodrigues(np.asarray(v.rvec, dtype=np.float64))
        ups.append(-R[1])
    up = _unit(np.mean(ups, axis=0)) if ups else np.array([0.0, 1.0, 0.0])
    if np.linalg.norm(up) < 1e-8:
        up = np.array([0.0, 1.0, 0.0])
    ref = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    axis = _unit(np.cross(up, ref))
    side = _unit(np.cross(up, axis))
    azimuths, el_bins = [], set()
    for v in registered:
        direction = camera_center(v) - centre
        length = float(np.linalg.norm(direction))
        if length < 1e-9:
            continue
        az = math.degrees(math.atan2(float(direction @ side), float(direction @ axis))) % 360.0
        el = math.degrees(math.asin(float(np.clip(direction @ up / length, -1.0, 1.0))))
        azimuths.append(az)
        el_bin = int(np.clip(np.digitize(el, [-10.0, 25.0, 55.0]), 0, 3))
        el_bins.add(el_bin)
    az_bins, az_counts, az_phase = _best_azimuth_bins(azimuths)
    angular_coverage = len(az_bins) / 12.0
    elevation_coverage = len(el_bins) / 4.0
    coverage_score = 0.8 * angular_coverage + 0.2 * elevation_coverage
    next_az = _largest_azimuth_gap(az_bins, az_counts)
    if next_az is not None:
        next_az = (next_az + az_phase) % 360.0
    if next_az is None and n_registered:
        # When every azimuth sector is occupied, a horizontal orbit can still
        # leave the top or underside completely unseen. Point toward the least
        # represented azimuth so the missing elevation band remains actionable.
        least_covered = min(range(12), key=lambda idx: (az_counts[idx], idx))
        next_az = float((az_phase + (least_covered + 0.5) * 30.0) % 360.0)
    elevation_counts = [0] * 4
    for v in registered:
        direction = camera_center(v) - centre
        length = float(np.linalg.norm(direction))
        if length:
            el = math.degrees(math.asin(float(np.clip(direction @ up / length, -1.0, 1.0))))
            elevation_counts[int(np.clip(np.digitize(el, [-10.0, 25.0, 55.0]), 0, 3))] += 1
    band_edges = [(-90.0, -10.0), (-10.0, 25.0), (25.0, 55.0), (55.0, 90.0)]
    least_band = min(range(4), key=lambda i: (elevation_counts[i], i))
    next_el = sum(band_edges[least_band]) / 2.0 if n_registered else 0.0
    next_direction = ({"azimuth_deg": round(next_az, 1), "elevation_deg": round(next_el, 1)}
                      if next_az is not None else None)

    # Keep only a bounded deterministic sample per view. A Python tuple for every
    # observation in a 700+ photo reconstruction can itself consume hundreds of MB.
    track_counts = {v.id: 0 for v in views}
    samples = {v.id: [] for v in views}
    # Reservoir sampling keeps the bounded sample representative of the whole track
    # set. Taking the first N tracks biases residuals toward early SfM tracks, which
    # are often the strongest/oldest tracks and can hide weak late-added geometry.
    sample_rng = {v.id: np.random.default_rng(7919 + int(v.id)) for v in views}
    for track in points:
        for vid, kp in track.obs.items():
            if vid not in samples:
                continue
            track_counts[vid] += 1
            sample = samples[vid]
            if len(sample) < max_tracks_per_view:
                sample.append((track.xyz, int(kp)))
            else:
                slot = int(sample_rng[vid].integers(0, track_counts[vid]))
                if slot < max_tracks_per_view:
                    sample[slot] = (track.xyz, int(kp))

    per_view, all_errors, pose_suspects = [], [], []
    frame_coverages = []
    for v in views:
        cam = rec.cameras[v.camera_id]
        matched = samples.get(v.id, [])
        track_count = track_counts.get(v.id, 0)
        feature_count = len(v.keypoints)
        kp_ids = np.asarray([kp for _, kp in matched], dtype=np.int64)
        frame_coverage = 0.0
        if len(kp_ids) and feature_count:
            xy = v.keypoints[kp_ids]
            gx = np.clip((xy[:, 0] / max(1, cam.width) * 4).astype(int), 0, 3)
            gy = np.clip((xy[:, 1] / max(1, cam.height) * 4).astype(int), 0, 3)
            frame_coverage = len(set((gy * 4 + gx).tolist())) / 16.0
        frame_coverages.append(frame_coverage)
        errors = np.empty(0, dtype=np.float64)
        if v.registered and matched:
            X = np.asarray([xyz for xyz, _ in matched], dtype=np.float64)
            kps = np.asarray([kp for _, kp in matched], dtype=np.int64)
            try:
                px, depth = project(cam, v.rvec, v.tvec, X)
                err = np.linalg.norm(px - v.keypoints[kps], axis=1)
                errors = err[np.isfinite(err) & (depth > 0)]
                if len(errors):
                    all_errors.extend(errors.tolist())
            except (ValueError, FloatingPointError, cv2.error):
                errors = np.empty(0, dtype=np.float64)
        median_error = float(np.median(errors)) if len(errors) else None
        p90_error = float(np.percentile(errors, 90)) if len(errors) else None
        suspect = bool(v.registered and track_count >= 20 and median_error is not None
                       and median_error > 3.0 and p90_error is not None and p90_error > 6.0)
        if suspect:
            pose_suspects.append({"image": Path(v.path).name, "median_error_px": round(median_error, 3),
                                  "p90_error_px": round(p90_error, 3), "tracks": track_count})
        per_view.append({
            "image": Path(v.path).name, "registered": bool(v.registered),
            "features": feature_count, "tracks": track_count,
            "frame_coverage": round(frame_coverage, 4),
            "median_error_px": None if median_error is None else round(median_error, 3),
            "p90_error_px": None if p90_error is None else round(p90_error, 3),
            "pose_suspect": suspect,
            "input_quality": input_quality.get(v.id),
        })

    median_reprojection = float(np.median(all_errors)) if all_errors else None
    points_per_view = point_count / max(1, n_registered)
    registration_rate = n_registered / max(1, n_images)
    if n_registered < 3 or point_count < 20:
        diagnosis = "insufficient_evidence"
        evidence_gap = "insufficient_evidence"
    elif components > 1:
        diagnosis = "disconnected_components"
        evidence_gap = "disconnected_components"
    elif coverage_score < 0.48:
        diagnosis = "missing_visual_information"
        evidence_gap = "visual_information_missing"
    elif pose_suspects:
        diagnosis = "camera_pose_or_track_risk"
        evidence_gap = "camera_pose_or_track_risk"
    elif len(inspected_quality) >= 4 and len(poor_quality) >= max(2, math.ceil(0.20 * len(inspected_quality))):
        diagnosis = "poor_input_images"
        evidence_gap = "poor_input_images"
    elif mean_track_length < 2.5 or points_per_view < 40:
        diagnosis = "geometry_underconstrained"
        evidence_gap = "geometry_underconstrained"
    else:
        diagnosis = "well_supported"
        evidence_gap = "no_obvious_gap"

    confidence = 0.0
    if n_registered >= 3 and point_count:
        coverage_term = min(1.0, coverage_score / 0.75)
        track_term = min(1.0, mean_track_length / 4.0)
        density_term = min(1.0, points_per_view / 100.0)
        sample_term = min(1.0, n_registered / 8.0)
        component_term = 1.0 if components <= 1 else max(0.35, 1.0 / components)
        confidence = (100.0 * (0.35 * coverage_term + 0.25 * track_term
                                   + 0.20 * density_term + 0.20 * sample_term) * component_term
                      * (1.0 - 0.5 * poor_ratio if inspected_quality else 1.0))

    recommendations = []
    if components > 1:
        recommendations.append(
            f"The registered views form {components} disconnected component(s). Capture bridging views "
            "that overlap both groups; do not force-merge components based on appearance alone."
        )
    if next_direction is not None and (coverage_score < 0.85 or elevation_coverage < 0.75):
        recommendations.append(
            f"Capture another overlapping view near azimuth {next_direction['azimuth_deg']:.0f}° "
            f"and elevation {next_direction['elevation_deg']:.0f}°."
        )
    if unregistered:
        recommendations.append(f"Review {len(unregistered)} unregistered photo(s); do not force them into the model.")
    if pose_suspects:
        recommendations.append("Inspect the flagged camera poses and their supporting tracks before exporting.")
    if poor_quality:
        examples = []
        for v in poor_quality[:6]:
            issues = ", ".join(input_quality[v.id]["issues"])
            examples.append(f"{Path(v.path).name} ({issues})")
        recommendations.append(
            f"Retake or exclude {len(poor_quality)} low-quality source photo(s): " + "; ".join(examples)
            + ". Check focus, lighting and glare before relying on their geometry."
        )
    if mean_track_length and mean_track_length < 3.0:
        recommendations.append("Increase overlap between views so surface points are supported by more cameras.")
    if diagnosis == "geometry_underconstrained":
        recommendations.append("Add closer, well-lit views of the weakly supported surfaces; angular coverage alone is not enough.")
    if diagnosis == "insufficient_evidence":
        recommendations.append("Capture more overlapping views; this reconstruction does not yet contain enough evidence for a reliable diagnosis.")
    if not recommendations:
        recommendations.append("No major evidence gap was detected. Inspect the splat and held-out views before accepting the result.")

    return {
        "version": 1, "diagnosis": diagnosis, "evidence_gap": evidence_gap,
        "confidence": round(float(confidence), 1),
        "confidence_note": "Heuristic evidence score, not a probability or a guarantee of geometric accuracy.",
        "registered": n_registered, "images": n_images, "unregistered": len(unregistered),
        "components": components,
        "unregistered_images": unregistered, "points": point_count,
        "mean_track_length": round(mean_track_length, 3),
        "median_reprojection_px": None if median_reprojection is None else round(median_reprojection, 3),
        "angular_coverage": round(angular_coverage, 4),
        "elevation_coverage": round(elevation_coverage, 4),
        "coverage_score": round(coverage_score, 4),
        "pose_outliers": len(pose_suspects), "pose_suspects": pose_suspects,
        "mean_frame_coverage": round(float(np.mean(frame_coverages)) if frame_coverages else 0.0, 4),
        "image_quality": {"inspected": len(inspected_quality), "poor": len(poor_quality),
                          "poor_fraction": round(poor_ratio, 4),
                          "poor_images": [Path(v.path).name for v in poor_quality]},
        "next_photo_direction": next_direction, "recommendations": recommendations,
        "per_view": per_view,
    }
