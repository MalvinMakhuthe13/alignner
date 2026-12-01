"""Object-centric fusion primitives for independently reconstructed capture sessions.

A learned vision backend (or a human-reviewed matcher) must supply paired 3D
observations. This module robustly estimates the Sim(3) transform and fuses
already registered geometry without averaging incompatible appearance data.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class SimilarityTransform:
    """Similarity transform: target = scale * (source @ rotation.T) + translation."""

    scale: float
    rotation: np.ndarray
    translation: np.ndarray

    def apply(self, points: np.ndarray) -> np.ndarray:
        points = _points3(points, "points")
        return self.scale * (points @ self.rotation.T) + self.translation

    def inverse(self) -> "SimilarityTransform":
        inv_rotation = self.rotation.T
        inv_scale = 1.0 / self.scale
        inv_translation = -inv_scale * (inv_rotation @ self.translation)
        return SimilarityTransform(inv_scale, inv_rotation, inv_translation)


@dataclass
class RegistrationResult:
    transform: SimilarityTransform
    inlier_mask: np.ndarray
    residuals: np.ndarray
    median_inlier_error: float

    @property
    def inlier_count(self) -> int:
        return int(self.inlier_mask.sum())

    @property
    def inlier_ratio(self) -> float:
        return float(self.inlier_mask.mean()) if len(self.inlier_mask) else 0.0


@dataclass
class PointCloudObservation:
    """One session's points in its own local coordinate system."""

    session_id: str
    points: np.ndarray
    colors: np.ndarray
    confidence: np.ndarray


@dataclass
class FusedPointCloud:
    points: np.ndarray
    colors: np.ndarray
    support: np.ndarray
    confidence: np.ndarray


def _points3(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3)")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _fit_similarity(source: np.ndarray, target: np.ndarray,
                    allow_scale: bool) -> SimilarityTransform:
    """Least-squares Umeyama fit for corresponding 3D points."""
    if len(source) < 3:
        raise ValueError("At least three 3D correspondences are required")

    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    src = source - source_mean
    dst = target - target_mean
    variance = float(np.sum(src * src) / len(src))
    if variance <= 1e-12 or np.linalg.matrix_rank(src, tol=1e-8) < 2:
        raise ValueError("Correspondences are degenerate (collinear or coincident)")

    covariance = (dst.T @ src) / len(src)
    u, singular_values, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        correction[2, 2] = -1.0
    rotation = u @ correction @ vt

    if allow_scale:
        scale = float(np.sum(singular_values * np.diag(correction)) / variance)
    else:
        scale = 1.0
    if not np.isfinite(scale) or scale <= 1e-8:
        raise ValueError("Could not estimate a positive similarity scale")

    translation = target_mean - scale * (rotation @ source_mean)
    return SimilarityTransform(scale, rotation, translation)


def estimate_similarity_ransac(
    source_points: np.ndarray,
    target_points: np.ndarray,
    *,
    inlier_threshold: float,
    min_inliers: int = 6,
    max_iterations: int = 2000,
    allow_scale: bool = True,
    random_state: int = 0,
) -> RegistrationResult:
    """Estimate source-to-target Sim(3) from noisy paired 3D correspondences.

    inlier_threshold is an absolute distance in target-coordinate units.
    Correspondence generation is intentionally outside this module.
    """
    source = _points3(source_points, "source_points")
    target = _points3(target_points, "target_points")
    if source.shape != target.shape:
        raise ValueError("Source and target must contain the same number of paired points")
    n = len(source)
    if n < max(3, min_inliers):
        raise ValueError(f"Need at least {max(3, min_inliers)} paired correspondences")
    if not np.isfinite(inlier_threshold) or inlier_threshold <= 0:
        raise ValueError("inlier_threshold must be a positive finite distance")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")

    rng = np.random.default_rng(random_state)
    best_mask = None
    best_count = 0
    best_median = np.inf

    for _ in range(max_iterations):
        sample = rng.choice(n, size=3, replace=False)
        try:
            candidate = _fit_similarity(source[sample], target[sample], allow_scale)
        except (ValueError, np.linalg.LinAlgError):
            continue
        residuals = np.linalg.norm(candidate.apply(source) - target, axis=1)
        mask = residuals <= inlier_threshold
        count = int(mask.sum())
        median = float(np.median(residuals[mask])) if count else np.inf
        if count > best_count or (count == best_count and median < best_median):
            best_mask, best_count, best_median = mask, count, median

    if best_mask is None or best_count < min_inliers:
        raise ValueError(
            f"Insufficient geometric agreement: best model had {best_count} "
            f"inliers; {min_inliers} required"
        )

    transform = _fit_similarity(source[best_mask], target[best_mask], allow_scale)
    residuals = np.linalg.norm(transform.apply(source) - target, axis=1)
    inlier_mask = residuals <= inlier_threshold
    if int(inlier_mask.sum()) < min_inliers:
        raise ValueError("Refined registration failed the minimum inlier requirement")
    transform = _fit_similarity(source[inlier_mask], target[inlier_mask], allow_scale)
    residuals = np.linalg.norm(transform.apply(source) - target, axis=1)
    inlier_mask = residuals <= inlier_threshold
    if int(inlier_mask.sum()) < min_inliers:
        raise ValueError("Final registration failed the minimum inlier requirement")

    return RegistrationResult(
        transform=transform,
        inlier_mask=inlier_mask,
        residuals=residuals,
        median_inlier_error=float(np.median(residuals[inlier_mask])),
    )


def fuse_aligned_point_clouds(
    observations: Sequence[PointCloudObservation],
    transforms: Sequence[SimilarityTransform],
    *,
    voxel_size: float,
) -> FusedPointCloud:
    """Fuse geometry after each session has been transformed into one frame.

    Positions are confidence-weighted within voxels. Colour is taken from the
    highest-confidence observation rather than averaged across sessions:
    averaging differently illuminated captures can create muddy colour.
    This is geometry fusion, not relighting or hidden-surface completion.
    """
    if not observations or len(observations) != len(transforms):
        raise ValueError("Provide one transform for every non-empty session observation")
    if not np.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError("voxel_size must be a positive finite distance")

    all_points, all_colors, all_weights, all_session_ids = [], [], [], []
    for session_index, (observation, transform) in enumerate(zip(observations, transforms)):
        points = _points3(observation.points, f"{observation.session_id}.points")
        colors = np.asarray(observation.colors)
        confidence = np.asarray(observation.confidence, dtype=np.float64).reshape(-1)
        if colors.shape != (len(points), 3):
            raise ValueError(f"{observation.session_id}.colors must have shape (N, 3)")
        if len(confidence) != len(points):
            raise ValueError(f"{observation.session_id}.confidence must have length N")
        if not np.all(np.isfinite(confidence)) or np.any(confidence < 0):
            raise ValueError("Point confidence values must be finite and non-negative")
        if np.any(colors < 0) or np.any(colors > 255):
            raise ValueError("Colours must be in the 0–255 range")

        keep = confidence > 0
        if not np.any(keep):
            continue
        all_points.append(transform.apply(points[keep]))
        all_colors.append(colors[keep].astype(np.uint8))
        all_weights.append(confidence[keep])
        all_session_ids.append(np.full(int(keep.sum()), session_index, dtype=np.int32))

    if not all_points:
        raise ValueError("No positive-confidence points to fuse")

    points = np.concatenate(all_points)
    colors = np.concatenate(all_colors)
    weights = np.concatenate(all_weights)
    session_ids = np.concatenate(all_session_ids)

    voxel_keys = np.floor(points / voxel_size).astype(np.int64)
    _, inverse = np.unique(voxel_keys, axis=0, return_inverse=True)
    voxel_count = int(inverse.max()) + 1

    weighted_positions = np.zeros((voxel_count, 3), dtype=np.float64)
    weight_sum = np.zeros(voxel_count, dtype=np.float64)
    np.add.at(weighted_positions, inverse, points * weights[:, None])
    np.add.at(weight_sum, inverse, weights)
    fused_positions = weighted_positions / np.maximum(weight_sum[:, None], 1e-12)

    order = np.lexsort((-weights, inverse))
    ordered_voxels = inverse[order]
    first = np.r_[True, ordered_voxels[1:] != ordered_voxels[:-1]]
    best_indices = order[first]
    fused_colors = colors[best_indices]

    voxel_session = np.unique(np.column_stack((inverse, session_ids)), axis=0)
    support = np.bincount(voxel_session[:, 0], minlength=voxel_count)
    fused_confidence = weight_sum / np.maximum(
        np.bincount(inverse, weights=np.ones(len(inverse)), minlength=voxel_count), 1
    )

    return FusedPointCloud(
        points=fused_positions.astype(np.float32),
        colors=fused_colors.astype(np.uint8),
        support=support.astype(np.int32),
        confidence=fused_confidence.astype(np.float32),
    )
