"""Decision-neutral bundle-adjustment diagnostics.

All methods are observational: they summarize arrays already produced by BA and
append JSONL records. Callers must guard every call so diagnostics cannot affect
optimization decisions.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _finite(value):
    try:
        a = np.asarray(value)
        return bool(np.all(np.isfinite(a)))
    except Exception:
        return False


def _norm_stats(value):
    try:
        a = np.asarray(value, dtype=np.float64)
        if a.size == 0:
            return {"max": 0.0, "median": 0.0, "p95": 0.0}
        n = np.linalg.norm(a.reshape(-1, a.shape[-1]), axis=1) if a.ndim > 1 else np.abs(a.ravel())
        return {
            "max": float(np.max(n)), "median": float(np.median(n)),
            "p95": float(np.percentile(n, 95)),
        }
    except Exception:
        return {"error": "unavailable"}


def _huber_data_cost(residual, delta=2.0):
    norms = np.linalg.norm(np.asarray(residual, dtype=np.float64).reshape(-1, 2), axis=1)
    return float(np.where(norms <= delta, norms * norms, 2 * delta * norms - delta * delta).sum())


def _residual_stats(residual, delta=2.0):
    r = np.asarray(residual, dtype=np.float64).reshape(-1, 2)
    norms = np.linalg.norm(r, axis=1)
    finite = np.isfinite(norms)
    good = norms[finite]
    thresholds = (2, 4, 8, 16, 32, 100, 1000)
    result = {
        "observations": int(len(norms)),
        "finite_observations": int(finite.sum()),
        "nonfinite_observations": int((~finite).sum()),
        "ordinary_rms_px": float(np.sqrt(np.mean(np.square(r[finite])))) if finite.any() else None,
        "norm_percentiles_px": {
            f"p{p}": float(np.percentile(good, p)) for p in (50, 90, 95, 99)
        } if good.size else {},
        "max_norm_px": float(np.max(good)) if good.size else None,
        "counts_over_px": {str(t): int(np.count_nonzero(good > t)) for t in thresholds},
    }
    return result


class BundleAdjustmentTrace:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._counts = {}
        self._base_intrinsics = {}

    def _write(self, row):
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")

    @staticmethod
    def _jsonable(value):
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            x = float(value)
            return x if np.isfinite(x) else None
        if isinstance(value, np.ndarray):
            return BundleAdjustmentTrace._jsonable(value.tolist())
        if isinstance(value, dict):
            return {str(k): BundleAdjustmentTrace._jsonable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [BundleAdjustmentTrace._jsonable(v) for v in value]
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    def begin(self, *, invocation_id, stage, registered_views, free_views,
              fixed_view_ids, points, views, cams, max_points, point_cap_applied,
              view_ids, refine_intrinsics):
        lengths = np.asarray([len(t.obs) for t in points], dtype=np.int64)
        grids = {}
        grid_counts = {}
        observation_counts = {}
        # Accumulate directly into 4×4 bins. Do not retain a Python list of
        # every 2D observation: on large captures that duplicates millions of
        # keypoint references and can defeat the memory cap this trace audits.
        for track in points:
            for vid, kp in track.obs.items():
                v = views[vid]
                if not v.registered:
                    continue
                vid = int(vid)
                w = max(1.0, float(cams[v.camera_id].width))
                h = max(1.0, float(cams[v.camera_id].height))
                if vid not in grid_counts:
                    grid_counts[vid] = np.zeros((4, 4), dtype=np.int64)
                    observation_counts[vid] = 0
                x, y = v.keypoints[kp]
                if not np.isfinite(x) or not np.isfinite(y):
                    continue
                ix = int(np.clip(x * 4 / w, 0, 3))
                iy = int(np.clip(y * 4 / h, 0, 3))
                grid_counts[vid][iy, ix] += 1
                observation_counts[vid] += 1
        for vid, grid in grid_counts.items():
            v = views[vid]
            w, h = max(1.0, float(cams[v.camera_id].width)), max(1.0, float(cams[v.camera_id].height))
            grids[str(vid)] = {
                "image": Path(v.path).name, "width": int(w), "height": int(h),
                "counts_4x4": grid.tolist(), "observations": int(observation_counts[vid]),
            }
        free_ids = {v.id for v in free_views}
        fixed_obs = sum(1 for t in points for vid in t.obs if views[vid].registered and vid not in free_ids)
        self._counts[int(invocation_id)] = {"accepted": 0, "rejected": 0, "last_rms": None}
        row = {
            "record": "invocation", "invocation_id": int(invocation_id), "stage": str(stage),
            "registered_views": int(len(registered_views)),
            "free_views": int(len(free_views)),
            "free_cameras": int(len({v.camera_id for v in free_views})),
            "fixed_cameras": int(len({v.camera_id for v in registered_views} - {v.camera_id for v in free_views})),
            "optimized_points": int(len(points)), "observations": int(sum(lengths)) if len(lengths) else 0,
            "fixed_camera_observations": int(fixed_obs),
            "track_length": {
                "min": int(np.min(lengths)) if len(lengths) else 0,
                "median": float(np.median(lengths)) if len(lengths) else 0.0,
                "mean": float(np.mean(lengths)) if len(lengths) else 0.0,
                "p90": float(np.percentile(lengths, 90)) if len(lengths) else 0.0,
                "p95": float(np.percentile(lengths, 95)) if len(lengths) else 0.0,
                "max": int(np.max(lengths)) if len(lengths) else 0,
            },
            "point_cap": {"limit": max_points, "applied": bool(point_cap_applied)},
            "view_ids_restricted": view_ids is not None,
            "refine_intrinsics": bool(refine_intrinsics),
            "spatial_observation_grids": grids,
        }
        self._write(self._jsonable(row))

    def initial(self, invocation_id, residual, robust_cost, intr, cams, cam_ids):
        self._counts.setdefault(int(invocation_id), {"accepted": 0, "rejected": 0, "last_rms": None})["last_rms"] = _residual_stats(residual)["ordinary_rms_px"]
        self._base_intrinsics[int(invocation_id)] = {
            str(c): float(cams[c].f) for c in cam_ids
        }
        self._write(self._jsonable({
            "record": "initial", "invocation_id": int(invocation_id),
            "residuals": _residual_stats(residual),
            "huber_data_cost": _huber_data_cost(residual),
            "objective_cost_including_priors": float(robust_cost),
            "intrinsics": {str(c): {"f": float(cams[c].f), "k": float(cams[c].k),
                                    "k2": float(cams[c].k2)} for c in cam_ids},
            "parameters_finite": {"intrinsics": _finite(intr), "residuals": _finite(residual),
                                  "robust_cost": bool(np.isfinite(robust_cost))},
        }))

    def iteration(self, invocation_id, *, iteration, accepted, lam_before, lam_after,
                  residual, robust_cost, previous_robust_cost, proposed_pose_step,
                  proposed_intrinsics_step, proposed_point_step, current_poses,
                  proposed_poses, current_intrinsics, proposed_intrinsics,
                  current_points, proposed_points, cameras, camera_ids):
        counts = self._counts.setdefault(int(invocation_id), {"accepted": 0, "rejected": 0})
        intr_bounds = {}
        for i, cid in enumerate(camera_ids):
            f, k, k2 = proposed_intrinsics[i]
            base_f = self._base_intrinsics.get(int(invocation_id), {}).get(str(cid), cameras[cid].f)
            intr_bounds[str(cid)] = {
                "f": float(f), "k": float(k), "k2": float(k2),
                "within_existing_bounds": bool(0.3 * base_f < f < 3 * base_f and abs(k) < 0.5 and abs(k2) < 0.5),
            }
        rms = _residual_stats(residual)["ordinary_rms_px"]
        previous_rms = counts.get("last_rms")
        rms_increased = bool(rms is not None and previous_rms is not None and rms > previous_rms)
        row = {
            "record": "iteration", "invocation_id": int(invocation_id),
            "iteration": int(iteration), "accepted": bool(accepted),
            "lambda_before": float(lam_before), "lambda_after": float(lam_after),
            "objective_cost_including_priors_before": float(previous_robust_cost),
            "objective_cost_including_priors_proposed": float(robust_cost),
            "huber_data_cost_proposed": _huber_data_cost(residual),
            "ordinary_rms_proposed_px": rms,
            "residuals_proposed": _residual_stats(residual),
            "previous_ordinary_rms_px": previous_rms,
            "ordinary_rms_increased": rms_increased,
            "accepted_cost_down_rms_up": bool(accepted and rms_increased and
                np.isfinite(previous_robust_cost) and robust_cost < previous_robust_cost),
            "step_norms": {
                "rotation_vector": _norm_stats(np.asarray(proposed_pose_step).reshape(-1, 6)[:, :3]),
                "translation": _norm_stats(np.asarray(proposed_pose_step).reshape(-1, 6)[:, 3:]),
                "intrinsics": _norm_stats(proposed_intrinsics_step),
                "points": _norm_stats(proposed_point_step),
            },
            "parameter_displacements": {
                "pose_rotation": _norm_stats((np.asarray(proposed_poses) - np.asarray(current_poses))[:, :3]),
                "pose_translation": _norm_stats((np.asarray(proposed_poses) - np.asarray(current_poses))[:, 3:]),
                "poses": _norm_stats(np.asarray(proposed_poses) - np.asarray(current_poses)),
                "intrinsics": _norm_stats(np.asarray(proposed_intrinsics) - np.asarray(current_intrinsics)),
                "points": _norm_stats(np.asarray(proposed_points) - np.asarray(current_points)),
            },
            "finite": {
                "proposed_poses": _finite(proposed_poses),
                "proposed_intrinsics": _finite(proposed_intrinsics),
                "proposed_points": _finite(proposed_points),
                "residuals": _finite(residual),
                "robust_cost": bool(np.isfinite(robust_cost)),
            },
            "proposed_intrinsics_bounds": intr_bounds,
        }
        self._write(self._jsonable(row))
        # Count only records successfully appended to the JSONL trace.
        counts["accepted" if accepted else "rejected"] += 1
        if accepted:
            counts["last_rms"] = rms

    def skip(self, invocation_id, *, stage, reason, registered_views, free_views,
             view_ids, refine_intrinsics):
        self._write(self._jsonable({
            "record": "summary", "invocation_id": int(invocation_id), "stage": str(stage),
            "outcome": "skipped", "reason": str(reason),
            "registered_views": int(registered_views), "free_views": int(free_views),
            "view_ids_restricted": view_ids is not None,
            "refine_intrinsics": bool(refine_intrinsics),
            "accepted_iterations": 0, "rejected_iterations": 0,
        }))

    def sparse_finish(self, invocation_id, *, stage, rms, points, observations, remaining_points):
        self._write(self._jsonable({
            "record": "summary", "invocation_id": int(invocation_id), "stage": str(stage),
            "backend": "sparse_bundle_adjust", "outcome": "completed",
            "final_ordinary_rms_px": float(rms), "optimized_points": int(points),
            "observations": int(observations), "remaining_points": int(remaining_points),
        }))

    def finish(self, invocation_id, residual, robust_cost, intr, cams, cam_ids, before, after):
        counts = self._counts.get(int(invocation_id), {"accepted": 0, "rejected": 0})
        self._write(self._jsonable({
            "record": "summary", "invocation_id": int(invocation_id),
            "accepted_steps": counts["accepted"], "rejected_steps": counts["rejected"],
            "initial_ordinary_rms_px": float(before), "final_ordinary_rms_px": float(after),
            "final_objective_cost_including_priors": float(robust_cost),
            "final_huber_data_cost": _huber_data_cost(residual),
            "final_residuals": _residual_stats(residual),
            "final_intrinsics": {str(c): {"f": float(intr[i, 0]), "k": float(intr[i, 1]),
                                          "k2": float(intr[i, 2])} for i, c in enumerate(cam_ids)},
            "final_intrinsics_within_existing_bounds": {
                str(c): bool(0.3 * self._base_intrinsics.get(int(invocation_id), {}).get(str(c), cams[c].f)
                             < intr[i, 0] <
                             3 * self._base_intrinsics.get(int(invocation_id), {}).get(str(c), cams[c].f)
                             and abs(intr[i, 1]) < 0.5 and abs(intr[i, 2]) < 0.5)
                for i, c in enumerate(cam_ids)},
        }))
