"""
Tests of the Kannala-Brandt NumPy reference, against OpenCV where OpenCV is valid and against first principles elsewhere.

Run with:

```sh
pixi run uvpy -m pytest tests/python/kannala_brandt
```
"""

from __future__ import annotations

import json
import math
from typing import Any

import cv2
import numpy as np
import pytest

from . import export_vectors
from . import kb_reference as kb
from .calibrations import CALIBRATIONS, REAR_SIDE, SURROUND
from .kb_reference import Calibration, F64Array

ALL_CALIBRATIONS = list(CALIBRATIONS.values())
CALIBRATION_IDS = list(CALIBRATIONS)


def random_directions(rng: np.random.Generator, n: int, theta_max: float) -> F64Array:
    theta = rng.uniform(0.0, theta_max, n)
    phi = rng.uniform(0.0, 2.0 * math.pi, n)
    return np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], axis=-1)


def angle_between(a: F64Array, b: F64Array) -> F64Array:
    return np.asarray(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1)), dtype=np.float64)


def opencv_project(calibration: Calibration, points: F64Array) -> F64Array:
    pixels, _ = cv2.fisheye.projectPoints(
        points.reshape(-1, 1, 3),
        np.zeros(3),
        np.zeros(3),
        calibration.camera_matrix,
        calibration.coefficients.reshape(4, 1),
    )
    return np.asarray(pixels, dtype=np.float64).reshape(-1, 2)


@pytest.mark.parametrize("calibration", ALL_CALIBRATIONS, ids=CALIBRATION_IDS)
def test_projection_matches_opencv(calibration: Calibration) -> None:
    rng = np.random.default_rng(1)
    theta_max = min(kb.valid_theta(calibration.coefficients), math.radians(89.0))
    points = random_directions(rng, 1000, theta_max) * rng.uniform(0.1, 100.0, (1000, 1))

    ours = kb.project(calibration, points)
    assert np.all(np.isfinite(ours))
    np.testing.assert_allclose(ours, opencv_project(calibration, points), rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("calibration", ALL_CALIBRATIONS, ids=CALIBRATION_IDS)
def test_unprojection_matches_opencv(calibration: Calibration) -> None:
    k = calibration.coefficients
    # OpenCV clamps θ_d to π/2, so it is only a reference below that.
    theta_at_clamp = float(kb.theta_from_theta_d(math.pi / 2, k))
    theta_max = min(kb.valid_theta(k), math.radians(85.0), math.pi if math.isnan(theta_at_clamp) else theta_at_clamp)
    rng = np.random.default_rng(2)
    pixels = kb.project(calibration, random_directions(rng, 1000, theta_max))

    rays = kb.unproject(calibration, pixels)
    ours = rays[:, :2] / rays[:, 2:]
    # OpenCV's default (10 iterations) doesn't converge close to the rear_side fold.
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)
    theirs = cv2.fisheye.undistortPoints(
        pixels.reshape(-1, 1, 2),
        calibration.camera_matrix,
        k.reshape(4, 1),
        criteria=criteria,
    ).reshape(-1, 2)
    np.testing.assert_allclose(ours, theirs, rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("calibration", ALL_CALIBRATIONS, ids=CALIBRATION_IDS)
def test_round_trip(calibration: Calibration) -> None:
    rng = np.random.default_rng(3)
    directions = random_directions(rng, 10_000, kb.valid_theta(calibration.coefficients) - 1e-3)

    rays = kb.unproject(calibration, kb.project(calibration, directions))
    assert np.max(angle_between(rays, directions)) < 1e-10


@pytest.mark.parametrize("calibration", ALL_CALIBRATIONS, ids=CALIBRATION_IDS)
def test_ray_warp_matches_kannala_brandt_through_a_pinhole(calibration: Calibration) -> None:
    rng = np.random.default_rng(4)
    k = calibration.coefficients
    points = random_directions(rng, 1000, kb.valid_theta(k) - 1e-6) * rng.uniform(0.1, 100.0, (1000, 1))

    warped = kb.ray_warp(points, k)
    assert np.all(warped[:, 2] > 0.0), "the warped point must be in front of the pinhole camera"
    np.testing.assert_allclose(np.linalg.norm(warped, axis=-1), np.linalg.norm(points, axis=-1), rtol=1e-12)

    pinhole_pixels = calibration.pixel_from_normalized(warped[:, :2] / warped[:, 2:])
    np.testing.assert_allclose(pinhole_pixels, kb.project(calibration, points), rtol=0.0, atol=1e-9)


def derivative_scan_fold(k: F64Array, samples: int = 1_000_000) -> float | None:
    """Brute force: the first sign change of dθ_d/dθ on a dense grid, refined by bisection."""
    theta = np.linspace(0.0, math.pi, samples)
    negative = np.flatnonzero(kb.dtheta_d(theta, k) <= 0.0)
    if len(negative) == 0:
        return None
    lo, hi = theta[negative[0] - 1], theta[negative[0]]
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if kb.dtheta_d(mid, k) > 0.0 else (lo, mid)
    return float(lo)


@pytest.mark.parametrize(
    ("calibration", "expected_degrees"),
    [(CALIBRATIONS["front_wide"], None), (REAR_SIDE, 50.78), (SURROUND, 113.62)],
    ids=CALIBRATION_IDS,
)
def test_fold_angle(calibration: Calibration, expected_degrees: float | None) -> None:
    k = calibration.coefficients
    fold = kb.fold_angle(k)
    scanned = derivative_scan_fold(k)
    if expected_degrees is None:
        assert fold is None
        assert scanned is None
        assert kb.valid_theta(k) == pytest.approx(math.pi - kb.VALID_THETA_MARGIN)
    else:
        assert fold is not None
        assert scanned is not None
        assert abs(fold - scanned) < 1e-6
        assert math.degrees(fold) == pytest.approx(expected_degrees, abs=0.01)
        assert kb.valid_theta(k) == fold


def test_equidistant_closed_form() -> None:
    k = np.zeros(4)
    theta = np.linspace(0.0, 3.0, 100)
    np.testing.assert_array_equal(kb.theta_d(theta, k), theta)
    assert kb.fold_angle(k) is None
    np.testing.assert_allclose(kb.theta_from_theta_d(theta, k), theta, atol=1e-15)


def test_view_theta() -> None:
    front_wide = CALIBRATIONS["front_wide"]
    # front_wide has no fold, so its limit comes from the enlarged image rectangle, and reaches behind the camera.
    assert 90.0 < math.degrees(kb.view_theta(front_wide)) < 110.0
    assert kb.view_theta(front_wide, use_resolution=False) == kb.valid_theta(front_wide.coefficients)
    # The other two fold before the enlarged image corners.
    for calibration in (REAR_SIDE, SURROUND):
        assert kb.view_theta(calibration) == kb.valid_theta(calibration.coefficients)


def test_rear_side_beyond_fold_is_rejected_where_opencv_mirrors() -> None:
    calibration = REAR_SIDE
    k = calibration.coefficients
    fold = kb.fold_angle(k)
    assert fold is not None

    # Points along +x (to the right of the optical axis), from just beyond the fold up to 90°.
    theta = np.linspace(fold + 1e-4, math.radians(89.9), 500)
    points = np.stack([np.sin(theta), np.zeros_like(theta), np.cos(theta)], axis=-1)

    assert np.all(np.isnan(kb.project(calibration, points)))

    # OpenCV happily projects them. Just beyond the fold they land outside the image, then fold back into it,
    # and once θ_d turns negative they appear mirrored on the opposite (left) side of the principal point.
    cv_pixels = opencv_project(calibration, points)
    assert np.all(np.isfinite(cv_pixels))
    in_image = (cv_pixels[:, 0] >= 0) & (cv_pixels[:, 0] < calibration.width)
    mirrored = cv_pixels[:, 0] < calibration.cx
    assert np.any(in_image & ~mirrored), "OpenCV folds some points back into the image"
    assert np.any(in_image & mirrored), "OpenCV mirrors some points into the opposite side of the image"


def test_surround_corner_pixels_have_no_ray() -> None:
    calibration = SURROUND
    w, h = calibration.width, calibration.height
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h], [0.5, 0.5], [w - 0.5, 0.5], [0.5, h - 0.5], [w - 0.5, h - 0.5]])
    assert np.all(np.isnan(kb.unproject(calibration, corners)))

    # A pixel on the image's horizontal edge has a backward-pointing ray.
    ray = kb.unproject(calibration, np.array([[2.0, calibration.cy]]))[0]
    assert np.all(np.isfinite(ray))
    assert ray[2] < 0.0


def test_rear_side_line_is_clipped_at_the_fold() -> None:
    calibration = REAR_SIDE
    fold = kb.fold_angle(calibration.coefficients)
    assert fold is not None

    start = 5.0 * np.array([math.sin(math.radians(30.0)), 0.1, math.cos(math.radians(30.0))])
    end = 5.0 * np.array([math.sin(math.radians(80.0)), 0.1, math.cos(math.radians(80.0))])
    parts = kb.clip_polyline_at_view_limit(kb.subdivide_by_angle([start, end]), kb.view_theta(calibration))

    assert len(parts) == 1
    theta = kb.theta_of(parts[0])
    assert math.degrees(theta[0]) == pytest.approx(math.degrees(float(kb.theta_of(start))))
    assert abs(math.degrees(theta[-1]) - math.degrees(fold)) < 0.01
    assert np.all(theta <= fold)


def test_clip_splits_a_strip_that_leaves_and_reenters() -> None:
    limit = math.radians(60.0)
    # Starts in front, swings out to 80° and comes back.
    strip = [
        [0.0, 0.0, 1.0],
        [math.sin(math.radians(80.0)), 0.0, math.cos(math.radians(80.0))],
        [0.0, 0.5, 1.0],
    ]
    parts = kb.clip_polyline_at_view_limit(kb.subdivide_by_angle(strip), limit)
    assert len(parts) == 2
    for part in parts:
        assert np.all(kb.theta_of(part) <= limit)
    assert kb.theta_of(parts[0][-1]) == pytest.approx(limit)
    assert kb.theta_of(parts[1][0]) == pytest.approx(limit)


def test_reference_polylines_are_dense_and_finite() -> None:
    calibration = CALIBRATIONS["front_wide"]
    # A straight line across the whole field of view, 5 m ahead and 0.5 m below the camera.
    line = np.array([[-30.0, 0.5, 5.0], [30.0, 0.5, 5.0]])
    parts = kb.reference_pixel_polylines(calibration, line)
    assert len(parts) == 1
    assert np.all(np.isfinite(parts[0]))
    assert np.max(np.linalg.norm(np.diff(parts[0], axis=0), axis=-1)) <= 0.25
    # It curves: the ends are well above the middle in the image.
    middle = parts[0][len(parts[0]) // 2]
    assert parts[0][0][1] < middle[1] - 50.0


def assert_json_close(actual: Any, expected: Any, path: str = "") -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict), path
        assert actual.keys() == expected.keys(), path
        for key in expected:
            assert_json_close(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list), path
        assert len(actual) == len(expected), path
        for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
            assert_json_close(a, e, f"{path}[{i}]")
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=1e-9, abs=1e-9), path
    else:
        assert actual == expected, path


def test_committed_reference_vectors_are_up_to_date() -> None:
    committed = json.loads(export_vectors.DEFAULT_OUTPUT.read_text(encoding="utf-8"))
    regenerated = json.loads(json.dumps(export_vectors.reference_vectors()))
    assert_json_close(committed, regenerated)

    for calibration in committed["calibrations"]:
        assert len(calibration["projection"]) >= 500
        assert any(case["pixel"] is None for case in calibration["projection"])
        assert any(case["ray"] is None for case in calibration["unprojection"])
