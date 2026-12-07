"""Opt-in, decision-neutral diagnostics for Alignner feature tracks.

This module records observations around the existing SfM decisions. It does not
participate in geometry, matching, track union ordering, or optimization.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def _track_id(obs):
    payload = json.dumps(sorted((int(v), int(k)) for v, k in obs.items()), separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


class TrackDiagnostics:
    def __init__(self, output_dir, paths, sfm):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.paths = [str(Path(p).resolve()) for p in paths]
        self.sfm = sfm
        self._pair_indices_seen = set()
        self._rejection_counts = Counter()
        self._component_size_bins = Counter()
        self._pair_edge_stats = defaultdict(Counter)
        self._rejection_by_pair = Counter()
        self._rejection_by_conflict_view = Counter()
        self._rejection_examples = []
        self._stage_counts = defaultdict(dict)
        self._triangulation_events = []
        self._filter_events = []
        self._ba_events = []
        self._completion_events = []
        self._track_rows = {}
        self._lifecycle_path = self.output_dir / "track_lifecycle.jsonl"
        self._reject_path = self.output_dir / "rejected_merges.jsonl"
        self._lifecycle_file = self._lifecycle_path.open("w", encoding="utf-8")
        self._reject_file = self._reject_path.open("w", encoding="utf-8")
        self._accepted_path = self.output_dir / "accepted_merges.jsonl"
        self._accepted_file = self._accepted_path.open("w", encoding="utf-8")
        self._accepted_merge_count = 0
        self._manifest()

    def _write(self, handle, obj):
        handle.write(json.dumps(obj, default=_json_default, sort_keys=True) + "\n")

    @staticmethod
    def _sha256(path):
        try:
            return hashlib.sha256(path.read_bytes()).hexdigest()
        except Exception:
            return None

    def _manifest(self):
        repo = Path.cwd()
        def git(*args):
            try:
                return subprocess.check_output(["git", *args], cwd=repo, text=True, stderr=subprocess.DEVNULL).strip()
            except Exception:
                return None
        manifest = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "cwd": str(repo),
            "git_branch": git("branch", "--show-current"),
            "git_head": git("rev-parse", "HEAD"),
            "git_status_porcelain": git("status", "--porcelain"),
            "dataset_images": self.paths,
            "source_file_sha256": self._sha256(Path(__file__).with_name("sfm.py")),
            "image_count_requested": len(self.paths),
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "opencv": __import__("cv2").__version__,
            "settings": {
                "detector": self.sfm.detector_name,
                "max_features": self.sfm.max_features,
                "feature_max_side": self.sfm.feature_max_side,
                "ratio": self.sfm.ratio,
                "min_inliers": self.sfm.min_inliers,
                "max_reproj_px": self.sfm.max_reproj_px,
                "min_tri_angle_deg": float(np.degrees(self.sfm.min_tri_angle)),
                "exhaustive_limit": self.sfm.exhaustive_limit,
                "sequential_window": self.sfm.sequential_window,
                "focal_override": self.sfm.focal_override,
                "affine_mode": self.sfm.affine_mode,
                "guided": self.sfm.guided,
                "complete": self.sfm.complete,
            },
            "descriptor_evidence": "Unavailable in TwoViewGeometry; only verified keypoint index pairs, inlier count and homography ratio are retained.",
        }
        (self.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=_json_default), encoding="utf-8")

    def pair_edge_event(self, pair_index, pair, outcome, size_a, size_b):
        key = f"{pair.i}:{pair.j}"
        self._pair_edge_stats[key][outcome] += 1

    def accepted_merge(self, **r):
        pair = r["pair"]
        row = {
            "merge_index": self._accepted_merge_count,
            "pair_index": int(r["pair_index"]),
            "view_i": int(r["view_i"]),
            "view_j": int(r["view_j"]),
            "image_i": Path(self.paths[r["view_i"]]).name if r["view_i"] < len(self.paths) else str(r["view_i"]),
            "image_j": Path(self.paths[r["view_j"]]).name if r["view_j"] < len(self.paths) else str(r["view_j"]),
            "keypoint_i": int(r["keypoint_i"]),
            "keypoint_j": int(r["keypoint_j"]),
            "global_a": int(r["global_a"]),
            "global_b": int(r["global_b"]),
            "root_a_before": int(r["root_a_before"]),
            "root_b_before": int(r["root_b_before"]),
            "size_a_before": int(r["size_a_before"]),
            "size_b_before": int(r["size_b_before"]),
            "root_after": int(r["root_after"]),
            "absorbed_root": int(r["absorbed_root"]),
            "size_after": int(r["size_after"]),
            "observations_after": int(r["observations_after"]),
            "pair_inliers": int(pair.inliers),
            "pair_homography_ratio": float(pair.h_ratio),
        }
        self._write(self._accepted_file, row)
        self._accepted_merge_count += 1

    def rejected_merge(self, **r):
        pair = r["pair"]
        self._pair_indices_seen.add(r["pair_index"])
        conflict_views = sorted({x["view_id"] for x in r["conflicts"]})
        row = {
            "pair_index": r["pair_index"],
            "view_i": r["view_i"], "view_j": r["view_j"],
            "image_i": Path(self.paths[r["view_i"]]).name if r["view_i"] < len(self.paths) else str(r["view_i"]),
            "image_j": Path(self.paths[r["view_j"]]).name if r["view_j"] < len(self.paths) else str(r["view_j"]),
            "keypoint_i": r["keypoint_i"], "keypoint_j": r["keypoint_j"],
            "root_a_before": r["root_a"], "root_b_before": r["root_b"],
            "component_size_a": r["size_a"], "component_size_b": r["size_b"],
            "component_a_multiview": len(r["obs_a"]) > 1,
            "component_b_multiview": len(r["obs_b"]) > 1,
            "conflicts": r["conflicts"],
            "conflicting_view_ids": conflict_views,
            "pair_inliers": int(pair.inliers),
            "pair_homography_ratio": float(pair.h_ratio),
            "descriptor_distance": None,
            "descriptor_ratio": None,
            "descriptor_evidence_available": False,
       }
                # Preserve full component membership for the primary conflict hotspot.
        # Store as [view_id, keypoint_id] pairs to retain integer IDs.
        target_pair = {
            "20261028_144530(0).jpg",
            "20261028_144531.jpg",
        }

        if {row["image_i"], row["image_j"]} == target_pair:
            row["component_a_observations"] = [
                [int(view_id), int(keypoint_id)]
                for view_id, keypoint_id in sorted(r["obs_a"].items())
            ]
            row["component_b_observations"] = [
                [int(view_id), int(keypoint_id)]
                for view_id, keypoint_id in sorted(r["obs_b"].items())
            ]

        self._write(self._reject_file, row)
        self._rejection_counts["total"] += 1
        self._rejection_counts["component_a_multiview"] += int(row["component_a_multiview"])
        self._rejection_counts["component_b_multiview"] += int(row["component_b_multiview"])
        self._rejection_counts["both_components_multiview"] += int(row["component_a_multiview"] and row["component_b_multiview"])
        self._rejection_counts["conflict_views_per_reject"] += len(conflict_views)
        largest = max(row["component_size_a"], row["component_size_b"])
        self._component_size_bins[self._size_bin(largest)] += 1
        for vid in conflict_views:
            self._rejection_by_conflict_view[str(vid)] += 1
        self._rejection_by_pair[f'{row["image_i"]} | {row["image_j"]}'] += 1
        if len(self._rejection_examples) < 500:
            self._rejection_examples.append(row)

    @staticmethod
    def _size_bin(n):
        if n <= 1:
            return "1"
        lo = 2 ** int(np.floor(np.log2(n)))
        hi = lo * 2 - 1
        return f"{lo}-{hi}"

    def track_build_summary(self, stats):
        self._track_build_stats = dict(stats)

    def _track_snapshot(self, track, views):
        reg = [int(v) for v in track.obs if views[v].registered]
        return {
            "track_id": _track_id(track.obs),
            "observations": len(track.obs),
            "distinct_views": len(track.obs),
            "registered_observations": len(reg),
            "registered_views": len(set(reg)),
            "xyz_status": "valid" if track.xyz is not None and np.all(np.isfinite(track.xyz)) else ("invalid" if track.xyz is not None else "not_triangulated"),
            "xyz": track.xyz.tolist() if track.xyz is not None else None,
            "track_error_mean_px": float(track.error) if track.xyz is not None else None,
        }

    def stage_snapshot(self, stage, tracks, views, cams):
        rows = [self._track_snapshot(t, views) for t in tracks]
        counts = Counter((r["xyz_status"], r["observations"], r["registered_observations"]) for r in rows)
        self._stage_counts[stage] = {
            "tracks": len(rows),
            "triangulated_tracks": sum(r["xyz_status"] == "valid" for r in rows),
            "not_triangulated_tracks": sum(r["xyz_status"] == "not_triangulated" for r in rows),
            "registered_views": sum(v.registered for v in views),
            "observations": sum(r["observations"] for r in rows),
        }
        for row in rows:
            row["stage"] = stage
            self._write(self._lifecycle_file, row)
        self._track_rows[stage] = rows

    def triangulation_event(self, stats, tracks, views):
        self._triangulation_events.append(dict(stats))

    def triangulation_track_event(self, track, outcome, registered_obs, good_obs,
                                  nonpositive_depth, reprojection_rejects, best_angle_deg):
        self._write(self._lifecycle_file, {
            "event": "triangulation",
            "track_id": _track_id(track.obs),
            "outcome": outcome,
            "registered_observations_used_for_dlt": int(registered_obs),
            "observations_passing_cheirality_and_reprojection": int(good_obs),
            "nonpositive_depth_observations": int(nonpositive_depth),
            "reprojection_rejected_observations": int(reprojection_rejects),
            "best_pairwise_ray_angle_deg": best_angle_deg,
        })

    def filter_event(self, live_count, removed_observations, removed_points):
        self._filter_events.append({
            "points_before": int(live_count),
            "observations_removed": int(removed_observations),
            "points_invalidated": int(removed_points),
        })

    def bundle_adjust_event(self, point_count, rms):
        self._ba_events.append({"points_optimized": int(point_count), "reported_rms_px": float(rms)})

    def completion_event(self, added, before_observations):
        self._completion_events.append({"added_observations": int(added), "before_observations": int(before_observations)})

    def _final_quality(self, tracks, views, cams):
        rows = []
        for t in tracks:
            if t.xyz is None or not np.all(np.isfinite(t.xyz)):
                continue
            errs, angles, depths = [], [], []
            centers = []
            for vid, kp in t.obs.items():
                v = views[vid]
                if not v.registered:
                    continue
                from src.sfm import project, camera_center
                px, z = project(cams[v.camera_id], v.rvec, v.tvec, t.xyz[None, :])
                errs.append(float(np.linalg.norm(px[0] - v.keypoints[kp])))
                depths.append(bool(z[0] > 0))
                centers.append(camera_center(v))
            for a in range(len(centers)):
                for b in range(a + 1, len(centers)):
                    r1, r2 = centers[a] - t.xyz, centers[b] - t.xyz
                    cosine = np.dot(r1, r2) / (np.linalg.norm(r1) * np.linalg.norm(r2) + 1e-12)
                    angles.append(float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))))
            if not errs:
                continue
            footprint = []
            for vid, kp in t.obs.items():
                v = views[vid]
                if v.registered and v.keypoints.size:
                    h = max(1.0, float(cams[v.camera_id].height))
                    w = max(1.0, float(cams[v.camera_id].width))
                    xy = v.keypoints[kp]
                    footprint.append((float(xy[0] / w), float(xy[1] / h)))
            rows.append({
                "track_id": _track_id(t.obs),
                "observations": len(t.obs),
                "registered_observations": len(errs),
                "reprojection_rmse_px": float(np.sqrt(np.mean(np.square(errs)))),
                "reprojection_median_px": float(np.median(errs)),
                "reprojection_p90_px": float(np.percentile(errs, 90)),
                "reprojection_max_px": float(np.max(errs)),
                "triangulation_angle_min_deg": float(np.min(angles)) if angles else None,
                "triangulation_angle_median_deg": float(np.median(angles)) if angles else None,
                "triangulation_angle_max_deg": float(np.max(angles)) if angles else None,
                "positive_depth_ratio": float(np.mean(depths)),
                "mean_normalized_image_x": float(np.mean([p[0] for p in footprint])) if footprint else None,
                "mean_normalized_image_y": float(np.mean([p[1] for p in footprint])) if footprint else None,
                "normalized_image_bbox_area": float((max(p[0] for p in footprint) - min(p[0] for p in footprint)) *
                                                     (max(p[1] for p in footprint) - min(p[1] for p in footprint))) if len(footprint) > 1 else 0.0,
                "xyz": t.xyz.tolist(),
            })
        return rows

    def finalize(self, tracks, views, cams, pairs, log):
        self._lifecycle_file.close()
        self._reject_file.close()
        self._accepted_file.close()
        summary = {
            "rejected_merges": dict(self._rejection_counts),
            "accepted_merges_recorded": self._accepted_merge_count,
            "top_pairs": self._rejection_by_pair.most_common(50),
            "top_conflicting_views": self._rejection_by_conflict_view.most_common(50),
            "component_size_bins": dict(self._component_size_bins),
            "pair_edge_outcomes": {k: dict(v) for k, v in self._pair_edge_stats.items()},
            "track_build": getattr(self, "_track_build_stats", {}),
            "triangulation_events": self._triangulation_events,
            "filter_events": self._filter_events,
            "bundle_adjust_events": self._ba_events,
            "track_completion_events": self._completion_events,
            "stages": dict(self._stage_counts),
        }
        (self.output_dir / "rejection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (self.output_dir / "rejection_top_examples.json").write_text(json.dumps(self._rejection_examples, indent=2), encoding="utf-8")
        quality = self._final_quality(tracks, views, cams)
        (self.output_dir / "track_quality_summary.json").write_text(json.dumps({
            "final_3d_tracks": len(quality),
            "tracks": quality,
            "caveat": "Reprojection and ray-angle diagnostics do not establish visual surface quality or correspondence correctness.",
        }, indent=2), encoding="utf-8")
        (self.output_dir / "stage_summary.json").write_text(json.dumps(dict(self._stage_counts), indent=2), encoding="utf-8")
        report = {
            "measured": {
                "views": len(views),
                "registered_views": sum(v.registered for v in views),
                "verified_pairs": len(pairs),
                "tracks": len(tracks),
                "final_3d_tracks": sum(t.xyz is not None for t in tracks),
                "final_observations": sum(len(t.obs) for t in tracks),
                "track_build": getattr(self, "_track_build_stats", {}),
            },
            "interpretation_limits": [
                "TwoViewGeometry does not retain per-match descriptor distances or Lowe ratios.",
                "A conflict-free union is not proof of a geometrically correct correspondence.",
                "Reprojection quality and triangulation angle do not alone establish visual surface quality.",
                "The greedy union process is order-dependent; this diagnostic records decisions but does not test alternate orderings.",
            ],
            "log": list(log),
        }
        (self.output_dir / "diagnostic_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (self.output_dir / "run.log").write_text("\n".join(log) + "\n", encoding="utf-8")
