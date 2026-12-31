"""Synthetic checks for reconstruction evidence diagnosis."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reconstruction_advisor import diagnose  # noqa: E402
from src.sfm import Camera, Reconstruction, Track, View, project  # noqa: E402


def _look_at(C):
    z = -np.asarray(C, dtype=float)
    z /= np.linalg.norm(z)
    up = np.array([0.0, -1.0, 0.0])
    x = np.cross(z, up); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])


def _reconstruction(angles, bad_view=None):
    rng = np.random.default_rng(24)
    xyz = rng.uniform(-1.2, 1.2, (120, 3))
    cam = Camera(id=1, width=640, height=480, f=500.0, cx=320.0, cy=240.0)
    views = []
    for i, angle in enumerate(angles):
        a = np.radians(angle)
        C = np.array([5.0 * np.cos(a), 0.0, 5.0 * np.sin(a)])
        R = _look_at(C)
        rvec = cv2.Rodrigues(R)[0].reshape(3)
        tvec = -R @ C
        px, _ = project(cam, rvec, tvec, xyz)
        views.append(View(id=i, path=f"view_{i:02d}.jpg", camera_id=1,
                          keypoints=px.copy(), descriptors=np.empty((len(px), 128), np.float32),
                          colors=np.zeros((len(px), 3), np.uint8), rvec=rvec, tvec=tvec))
    if bad_view is not None:
        views[bad_view].tvec = views[bad_view].tvec + np.array([0.8, 0.0, 0.0])
    tracks = [Track(obs={i: k for i in range(len(views))}, xyz=xyz[k].copy())
               for k in range(len(xyz))]
    return Reconstruction(cameras={1: cam}, views=views, tracks=tracks, pairs=[], log=[])


def test_sparse_azimuth_coverage_recommends_a_missing_view_direction():
    result = diagnose(_reconstruction([0, 90, 180, 270]))
    assert result["diagnosis"] == "missing_visual_information"
    assert result["evidence_gap"] == "visual_information_missing"
    assert result["next_photo_direction"] is not None
    assert result["angular_coverage"] < 0.5
    assert any("Capture another overlapping view" in x for x in result["recommendations"])


def test_full_coverage_flags_a_camera_with_inconsistent_reprojection():
    result = diagnose(_reconstruction(list(range(0, 360, 30)), bad_view=0))
    assert result["angular_coverage"] >= 0.9
    assert result["pose_outliers"] >= 1
    assert result["diagnosis"] == "camera_pose_or_track_risk"
    assert any(x["image"] == "view_00.jpg" for x in result["pose_suspects"])


def test_disconnected_camera_groups_are_reported_without_forcing_a_merge():
    rec = _reconstruction(list(range(0, 360, 45)))
    xyz = [t.xyz.copy() for t in rec.tracks]
    rec.tracks = []
    for group in (range(4), range(4, 8)):
        for k, point in enumerate(xyz):
            rec.tracks.append(Track(obs={i: k for i in group}, xyz=point))
    result = diagnose(rec)
    assert result["components"] == 2
    assert result["diagnosis"] == "disconnected_components"
    assert any("bridging views" in x for x in result["recommendations"])


def test_empty_reconstruction_reports_insufficient_evidence():
    result = diagnose(Reconstruction(cameras={}, views=[], tracks=[], pairs=[], log=[]))
    assert result["diagnosis"] == "insufficient_evidence"
    assert result["confidence"] == 0.0
    assert result["next_photo_direction"] is None


def test_advisor_samples_tracks_across_the_full_reconstruction_not_only_the_first_tracks():
    rec = _reconstruction(list(range(0, 360, 30)))
    base_points = [track.xyz.copy() for track in rec.tracks]
    tracks = []
    for i in range(1200):
        xyz = base_points[i % len(base_points)].copy()
        if i >= 300:
            xyz += np.array([0.5, 0.0, 0.0])
        tracks.append(Track(obs={v.id: i % len(base_points) for v in rec.views}, xyz=xyz))
    rec.tracks = tracks

    result = diagnose(rec, max_tracks_per_view=600)

    # The first 600 tracks contain 50% shifted points, while the full set
    # contains 75% shifted points. A first-N sample masks the residual problem.
    assert result["pose_outliers"] >= 1
    assert result["per_view"][0]["median_error_px"] > 3.0


def test_advisor_rejects_a_non_positive_track_sample_limit():
    import pytest
    rec = _reconstruction([0, 90, 180, 270])
    with pytest.raises(ValueError, match="positive integer"):
        diagnose(rec, max_tracks_per_view=0)


def test_advisor_separates_blurry_dark_and_glared_inputs_from_geometry_gaps(tmp_path):
    rec = _reconstruction(list(range(0, 360, 30)))
    rng = np.random.default_rng(4)
    for i, view in enumerate(rec.views):
        if i == 0:
            image = np.zeros((480, 640, 3), np.uint8)
        elif i == 1:
            image = np.full((480, 640, 3), 128, np.uint8)
        elif i == 2:
            image = np.full((480, 640, 3), 255, np.uint8)
        else:
            image = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
        path = tmp_path / f"input_{i:02d}.jpg"
        assert cv2.imwrite(str(path), image)
        view.path = str(path)

    result = diagnose(rec)

    assert result["image_quality"]["inspected"] == 12
    assert result["image_quality"]["poor"] == 3
    assert result["diagnosis"] == "poor_input_images"
    assert result["evidence_gap"] == "poor_input_images"
    assert any("Retake or exclude 3 low-quality source photo(s)" in x for x in result["recommendations"])
    assert all(result["per_view"][i]["input_quality"]["issues"] for i in range(3))



def test_full_azimuth_horizontal_orbit_recommends_missing_elevation():
    """A 360-degree orbit at one height must not hide missing top/underside views."""
    result = diagnose(_reconstruction(list(range(0, 360, 30))))

    assert result["angular_coverage"] == 1.0
    assert result["elevation_coverage"] == 0.25
    assert result["next_photo_direction"] is not None
    assert result["next_photo_direction"]["elevation_deg"] < -10.0
    assert any("Capture another overlapping view" in item for item in result["recommendations"])


def test_angular_coverage_is_rotation_invariant_at_sector_boundaries():
    for offset in (0.0, 7.5, 14.9, 22.5):
        angles = [(a + offset) % 360.0 for a in range(0, 360, 30)]
        result = diagnose(_reconstruction(angles))
        assert result["angular_coverage"] == 1.0, (offset, result["angular_coverage"])
