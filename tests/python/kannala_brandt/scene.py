"""
Synthetic scenes for the Kannala-Brandt harness: one per test calibration.

The world is FLU (x forward, y left, z up) with the ground at z = 0.
Cameras are RDF (x right, y down, z forward).
Each scene contains lane lines, boxes at different yaw angles, long straight lines and marker points,
plus the geometry that exercises its calibration's edge cases (see `README.md`).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
import numpy.typing as npt

from .calibrations import CALIBRATIONS
from .kb_reference import Calibration, F64Array

Color = tuple[int, int, int]

# Columns are the camera's x (right), y (down) and z (forward) axes in the FLU world, for a camera looking along +x.
_WORLD_FROM_RDF = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])

LANE_Y = (-5.25, -1.75, 1.75, 5.25)
LANE_X_RANGE = (-60.0, 60.0)
LANE_HALF_WIDTH = 0.075
CAR_HALF_SIZE = (2.25, 0.9, 0.75)


def _rot_z(angle: float) -> F64Array:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rot_x(angle: float) -> F64Array:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def camera_direction(theta_deg: float, phi_deg: float) -> F64Array:
    """Unit RDF direction at angle θ from the optical axis and azimuth φ, measured from +x (right) towards +y (down)."""
    theta, phi = math.radians(theta_deg), math.radians(phi_deg)
    return np.array([math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta)])


@dataclass(frozen=True)
class Pose:
    """Pose of a camera in the world: its position, its yaw about the world's z axis, and how far it is tilted down."""

    position: tuple[float, float, float]
    yaw_deg: float
    pitch_down_deg: float = 0.0

    @property
    def rotation(self) -> F64Array:
        """The rotation `world_from_camera`."""
        # Tilting down rotates the camera's forward axis towards its +y (down) axis.
        rotation: F64Array = (
            _rot_z(math.radians(self.yaw_deg)) @ _WORLD_FROM_RDF @ _rot_x(-math.radians(self.pitch_down_deg))
        )
        return rotation

    @property
    def translation(self) -> F64Array:
        return np.array(self.position, dtype=np.float64)

    def world_from_camera(self, points: npt.ArrayLike) -> F64Array:
        result: F64Array = np.asarray(points, dtype=np.float64) @ self.rotation.T + self.translation
        return result

    def camera_from_world(self, points: npt.ArrayLike) -> F64Array:
        result: F64Array = (np.asarray(points, dtype=np.float64) - self.translation) @ self.rotation
        return result

    def ground_point(self, azimuth_right_deg: float, distance: float, z: float) -> F64Array:
        """A world point at a horizontal `distance` from the camera, `azimuth_right_deg` to the right of its heading."""
        heading = math.radians(self.yaw_deg - azimuth_right_deg)
        x, y, _ = self.position
        return np.array([x + distance * math.cos(heading), y + distance * math.sin(heading), z])

    def moved(self, offset: npt.ArrayLike) -> Pose:
        x, y, z = (float(v) for v in self.translation + np.asarray(offset, dtype=np.float64))
        return replace(self, position=(x, y, z))


@dataclass(frozen=True)
class Box:
    """An oriented box standing on (or above) the ground, rotated by `yaw_deg` about the world's z axis."""

    label: str
    center: F64Array
    half_size: F64Array
    yaw_deg: float
    color: Color

    @property
    def rotation(self) -> F64Array:
        return _rot_z(math.radians(self.yaw_deg))

    def corners(self) -> F64Array:
        signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64)
        result: F64Array = (signs * self.half_size) @ self.rotation.T + self.center
        return result

    def edges(self) -> list[F64Array]:
        """The 12 edges, each as a `(2, 3)` array of world points."""
        corners = self.corners()
        # Corner index bits are (x, y, z); an edge connects corners that differ in exactly one bit.
        return [corners[[i, i | bit]] for i in range(8) for bit in (1, 2, 4) if not i & bit]


@dataclass(frozen=True)
class Line:
    """A polyline with straight segments in world space."""

    label: str
    points: F64Array
    color: Color


@dataclass(frozen=True)
class Marker:
    """A single 3D point that should appear as a dot and a label."""

    label: str
    position: F64Array
    color: Color


@dataclass(frozen=True)
class Scene:
    calibration: Calibration
    pose: Pose
    boxes: list[Box] = field(default_factory=list)
    lines: list[Line] = field(default_factory=list)
    markers: list[Marker] = field(default_factory=list)
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """World-space velocity of the camera in m/s, for videos."""

    def pose_at(self, time_s: float) -> Pose:
        return self.pose.moved(np.array(self.velocity) * time_s)


# Saturated, mutually distinct colors, so overlays can be told apart from the rendered image and from each other.
PALETTE: list[Color] = [
    (255, 0, 0),
    (0, 200, 255),
    (255, 0, 255),
    (255, 160, 0),
    (0, 255, 0),
    (160, 80, 255),
    (255, 255, 0),
    (0, 120, 255),
    (255, 90, 150),
]
LANE_COLOR: Color = (255, 255, 255)
MARKER_COLOR: Color = (0, 255, 160)


def lane_lines() -> list[Line]:
    x0, x1 = LANE_X_RANGE
    return [
        Line(f"lane_{i}", np.array([[x0, y, 0.0], [x1, y, 0.0]]), LANE_COLOR)
        for i, y in enumerate(LANE_Y)  # (2 points each: long, straight lines)
    ]


def _car(label: str, center_xy: npt.ArrayLike, yaw_deg: float, color: Color) -> Box:
    x, y = (float(v) for v in np.asarray(center_xy)[:2])
    return Box(label, np.array([x, y, CAR_HALF_SIZE[2]]), np.array(CAR_HALF_SIZE), yaw_deg, color)


def _camera_markers(pose: Pose, thetas_deg: list[float], phi_deg: float, distance: float) -> list[Marker]:
    return [
        Marker(
            f"θ={theta:g}° φ={phi_deg:g}°",
            pose.world_from_camera(distance * camera_direction(theta, phi_deg)),
            MARKER_COLOR,
        )
        for theta in thetas_deg
    ]


def front_wide_scene() -> Scene:
    """Forward camera: boxes at both image edges and a straight line across the whole field of view."""
    pose = Pose(position=(0.0, 0.0, 1.5), yaw_deg=0.0)
    boxes = [
        _car("car_ahead", (25.0, 0.0), 0.0, PALETTE[0]),
        _car("car_left_lane", (18.0, 3.5), 10.0, PALETTE[1]),
        Box("truck_right", np.array([40.0, -3.5, 1.5]), np.array([6.0, 1.25, 1.5]), -5.0, PALETTE[2]),
        # Near the left and right image edges, θ ≈ 55–60°:
        _car("edge_left", pose.ground_point(-57.0, 10.0, 0.0), 30.0, PALETTE[3]),
        _car("edge_right", pose.ground_point(56.0, 11.0, 0.0), -20.0, PALETTE[4]),
    ]
    lines = [
        *lane_lines(),
        # 5 m ahead and 0.5 m below the camera, across the whole field of view and beyond.
        Line("crossbar", np.array([[5.0, 30.0, 1.0], [5.0, -30.0, 1.0]]), PALETTE[5]),
    ]
    markers = [
        Marker(
            f"az={azimuth:+d}°",
            pose.world_from_camera(
                12.0
                * np.array([
                    math.sin(math.radians(azimuth)) * math.cos(math.radians(4.0)),
                    math.sin(math.radians(4.0)),
                    math.cos(math.radians(azimuth)) * math.cos(math.radians(4.0)),
                ])
            ),
            MARKER_COLOR,
        )
        for azimuth in (-58, -45, -30, -15, 0, 15, 30, 45, 58)
    ]
    return Scene(CALIBRATIONS["front_wide"], pose, boxes, lines, markers, velocity=(8.0, 0.0, 0.0))


def rear_side_scene() -> Scene:
    """Rear-left camera: θ_d folds at 50.8°, so content beyond it must be cut instead of mirrored into the image."""
    pose = Pose(position=(-0.5, 0.95, 1.0), yaw_deg=160.0, pitch_down_deg=8.0)
    boxes = [
        _car("car_behind", pose.ground_point(-10.0, 10.0, 0.0), 0.0, PALETTE[0]),
        _car("car_far", pose.ground_point(15.0, 22.0, 0.0), 5.0, PALETTE[1]),
        _car("car_close_right", pose.ground_point(28.0, 6.0, 0.0), -15.0, PALETTE[2]),
    ]
    fold_line = np.array([4.0 * camera_direction(30.0, 8.0), 4.0 * camera_direction(80.0, 8.0)])
    lines = [
        *lane_lines(),
        # Straight 3D line from θ = 30° to θ = 80°: must stop at the fold.
        Line("fold_line", pose.world_from_camera(fold_line), PALETTE[5]),
    ]
    markers = _camera_markers(pose, [10.0, 30.0, 45.0, 50.0, 55.0, 65.0, 75.0, 85.0, 90.0], phi_deg=5.0, distance=6.0)
    return Scene(CALIBRATIONS["rear_side"], pose, boxes, lines, markers, velocity=(8.0, 0.0, 0.0))


def surround_scene() -> Scene:
    """Left-looking surround camera: a field of view beyond 180°, with content behind the camera's z = 0 plane."""
    pose = Pose(position=(1.0, 1.0, 1.0), yaw_deg=90.0, pitch_down_deg=35.0)
    behind_plane_center = pose.world_from_camera(np.array([2.2, 0.0, -0.3]))
    boxes = [
        _car("car_left", pose.ground_point(0.0, 3.5, 0.0), 0.0, PALETTE[0]),
        _car("car_front_left", pose.ground_point(-60.0, 6.0, 0.0), 10.0, PALETTE[1]),
        _car("car_rear_left", pose.ground_point(70.0, 5.0, 0.0), -10.0, PALETTE[2]),
        # Straddles the camera's z = 0 plane, beside the camera.
        Box("behind_plane", behind_plane_center, np.array([0.5, 0.5, 0.5]), 0.0, PALETTE[3]),
    ]
    markers = [
        *_camera_markers(pose, [30.0, 60.0, 90.0, 95.0, 100.0, 105.0, 110.0, 118.0, 150.0], phi_deg=0.0, distance=3.0),
        *_camera_markers(pose, [95.0, 105.0], phi_deg=180.0, distance=3.0),
    ]
    return Scene(CALIBRATIONS["surround"], pose, boxes, lane_lines(), markers, velocity=(4.0, 0.0, 0.0))


SCENES: dict[str, Callable[[], Scene]] = {
    "front_wide": front_wide_scene,
    "rear_side": rear_side_scene,
    "surround": surround_scene,
}


def make_scene(name: str) -> Scene:
    return SCENES[name]()
