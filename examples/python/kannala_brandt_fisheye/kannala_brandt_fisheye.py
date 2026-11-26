#!/usr/bin/env python3
"""
A fisheye camera with Kannala-Brandt lens distortion, driving down a street.

The camera images are ray-cast through the Kannala-Brandt model, so they are what a real fisheye camera with these
intrinsics would see.
The 3D scene is logged only once, and the Viewer projects it into the camera view through the same lens model.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

import rerun as rr  # pip install rerun-sdk
import rerun.blueprint as rrb

F64Array = npt.NDArray[np.float64]

# --- The camera ---

WIDTH, HEIGHT = 1024, 640
FX = FY = 300.0
CX, CY = 512.0, 320.0
# `[k1, k2, k3, k4]`, the coefficients `D` of `cv2.fisheye.calibrate`.
KANNALA_BRANDT = (0.03, -0.006, 0.0012, -0.0002)

CAMERA_HEIGHT = 1.5
CAMERA_PITCH_DEG = 10.0
CAMERA_Y = -1.75  # In the middle of the right-hand lane.

SPEED = 8.0
FRAME_RATE = 10.0

# --- The street, in a right-handed, Z-up world with X along the road ---

ROAD_X = (-30.0, 80.0)
LANE_LINE_Y = (-3.5, 0.0, 3.5)
LANE_LINE_HALF_WIDTH = 0.08
DASH_LENGTH, DASH_PERIOD = 3.0, 6.0  # The center line is dashed.
CURB_Y = 5.5


@dataclass(frozen=True)
class Box:
    label: str
    center: tuple[float, float, float]
    half_size: tuple[float, float, float]
    color: tuple[int, int, int]


def parked_cars() -> list[Box]:
    colors = [(230, 80, 60), (70, 140, 230), (240, 190, 50), (90, 190, 110), (180, 90, 200), (240, 240, 240)]
    positions = [(4.0, -4.6), (11.0, -4.6), (24.0, -4.6), (38.0, -4.6), (8.0, 4.6), (19.0, 4.6), (31.0, 4.6)]
    return [
        Box(f"car {i + 1}", (x, y, 0.75), (2.2, 0.9, 0.75), colors[i % len(colors)])
        for i, (x, y) in enumerate(positions)
    ]


def street_lights() -> list[tuple[F64Array, Box, Box]]:
    """For each street light: its center line (pole and arm), and the two boxes that the ray-caster renders for it."""
    lights = []
    for x in range(-5, 61, 15):
        for side in (-1.0, 1.0):
            y = side * 6.5
            arm_end_y = side * 4.5
            line = np.array([[x, y, 0.0], [x, y, 6.0], [x, arm_end_y, 6.0]])
            pole = Box("pole", (x, y, 3.0), (0.1, 0.1, 3.0), (80, 80, 90))
            arm = Box("arm", (x, (y + arm_end_y) / 2, 6.0), (0.06, abs(y - arm_end_y) / 2, 0.06), (80, 80, 90))
            lights.append((line, pole, arm))
    return lights


def lane_line_segments() -> list[F64Array]:
    segments = []
    for y in LANE_LINE_Y:
        if y == 0.0:
            starts = np.arange(ROAD_X[0], ROAD_X[1], DASH_PERIOD)
            segments += [np.array([[x, y, 0.0], [x + DASH_LENGTH, y, 0.0]]) for x in starts]
        else:
            segments.append(np.array([[ROAD_X[0], y, 0.0], [ROAD_X[1], y, 0.0]]))
    return segments


# --- Kannala-Brandt model ---


def theta_d(theta: F64Array) -> F64Array:
    """The distorted angle `θ_d = θ · (1 + k1·θ² + k2·θ⁴ + k3·θ⁶ + k4·θ⁸)`."""
    k1, k2, k3, k4 = KANNALA_BRANDT
    t2 = np.square(theta)
    result: F64Array = theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
    return result


def max_theta() -> float:
    """The largest θ that the model can invert: where `θ_d` stops increasing, or π."""
    k1, k2, k3, k4 = KANNALA_BRANDT
    theta = np.linspace(0.0, math.pi, 100_001)
    t2 = theta * theta
    slope = 1.0 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))
    decreasing = np.nonzero(slope <= 0.0)[0]
    return float(theta[decreasing[0] - 1]) if len(decreasing) else math.pi


def camera_rays() -> F64Array:
    """Unit camera-space (RDF) rays through all pixel centers, `(height, width, 3)`; NaN where a pixel has no ray."""
    u, v = np.meshgrid(np.arange(WIDTH) + 0.5, np.arange(HEIGHT) + 0.5)
    x, y = (u - CX) / FX, (v - CY) / FY
    rho = np.hypot(x, y)

    # Invert `θ_d(θ) = ρ` by bisection: `θ_d` increases on `[0, max_theta]`.
    theta_max = max_theta()
    lo, hi = np.zeros_like(rho), np.full_like(rho, theta_max)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        below = theta_d(mid) < rho
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    theta = 0.5 * (lo + hi)

    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(rho > 0.0, np.sin(theta) / rho, 1.0)
    rays = np.stack([x * scale, y * scale, np.cos(theta)], axis=-1)
    rays[rho > theta_d(np.array(theta_max))] = np.nan
    return rays


# --- Rendering ---


def world_from_camera_rotation() -> F64Array:
    """The camera looks along +X, pitched down, with its RDF axes as columns."""
    pitch = math.radians(CAMERA_PITCH_DEG)
    right = [0.0, -1.0, 0.0]
    down = [-math.sin(pitch), 0.0, -math.cos(pitch)]
    forward = [math.cos(pitch), 0.0, -math.sin(pitch)]
    return np.array([right, down, forward]).T


def camera_position(time_s: float) -> F64Array:
    return np.array([SPEED * time_s, CAMERA_Y, CAMERA_HEIGHT])


def ground_color(points: F64Array) -> F64Array:
    x, y = points[:, 0], points[:, 1]
    color = np.where((np.abs(y) <= CURB_Y)[:, None], [[85.0, 85.0, 90.0]], [[90.0, 140.0, 70.0]])
    # A faint grid on the grass, so that the bending of the ground is visible too.
    grid = (np.abs(x - np.round(x / 5.0) * 5.0) < 0.03) | (np.abs(y - np.round(y / 5.0) * 5.0) < 0.03)
    color[grid & (np.abs(y) > CURB_Y)] *= 0.8
    in_road = (x >= ROAD_X[0]) & (x <= ROAD_X[1])
    for lane_y in LANE_LINE_Y:
        on_line = in_road & (np.abs(y - lane_y) <= LANE_LINE_HALF_WIDTH)
        if lane_y == 0.0:
            on_line &= np.mod(x - ROAD_X[0], DASH_PERIOD) <= DASH_LENGTH
        color[on_line] = 235.0
    return color


def render(directions: F64Array, origin: F64Array, boxes: list[Box]) -> npt.NDArray[np.uint8]:
    """Ray-cast the street from `origin` along the world-space `directions`."""
    has_ray = np.all(np.isfinite(directions), axis=-1)
    d = np.where(has_ray[:, None], directions, 0.0)

    up = np.clip(d[:, 2], 0.0, 1.0)[:, None]
    color = np.array([200.0, 220.0, 240.0]) + up * np.array([-110.0, -80.0, -30.0])
    depth = np.full(len(d), np.inf)

    with np.errstate(divide="ignore", invalid="ignore"):
        t_ground = -origin[2] / d[:, 2]
    hit = has_ray & (d[:, 2] < 0.0)
    depth[hit] = t_ground[hit]
    color[hit] = ground_color(origin + t_ground[hit, None] * d[hit])

    light = np.array([0.4, 0.3, 0.85])
    for box in boxes:
        center, half_size = np.array(box.center), np.array(box.half_size)

        # Only test the rays that pass through the bounding sphere of the box.
        to_center = center - origin
        along = d @ to_center
        candidates = np.nonzero(along**2 >= to_center @ to_center - half_size @ half_size)[0]
        candidates = candidates[along[candidates] > 0.0]
        dc = d[candidates]

        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (to_center - half_size) / dc
            t2 = (to_center + half_size) / dc
        t_near_axes = np.fmin(t1, t2)
        t_near, t_far = t_near_axes.max(axis=-1), np.fmax(t1, t2).min(axis=-1)
        is_hit = (t_near <= t_far) & (t_near > 0.0) & (t_near < depth[candidates])
        hit = candidates[is_hit]
        axis = np.argmax(t_near_axes[is_hit], axis=-1)
        normals = np.zeros((len(axis), 3))
        normals[np.arange(len(axis)), axis] = -np.sign(d[hit, axis])
        shade = 0.55 + 0.45 * np.clip(normals @ light, 0.0, 1.0)
        depth[hit] = t_near[is_hit]
        color[hit] = np.array(box.color, dtype=np.float64) * shade[:, None]

    color[~has_ray] = 0.0
    image: npt.NDArray[np.uint8] = np.clip(np.round(color), 0, 255).astype(np.uint8).reshape(HEIGHT, WIDTH, 3)
    return image


# --- Logging ---


def log_street(cars: list[Box], lights: list[tuple[F64Array, Box, Box]]) -> None:
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log(
        "world/cars",
        rr.Boxes3D(
            centers=[car.center for car in cars],
            half_sizes=[car.half_size for car in cars],
            colors=[car.color for car in cars],
            labels=[car.label for car in cars],
        ),
        static=True,
    )
    # Straight lines are logged with only their end points: the Viewer bends them in the fisheye view.
    rr.log(
        "world/lane_lines",
        rr.LineStrips3D(lane_line_segments(), colors=(255, 255, 255), radii=rr.Radius.ui_points(1.5)),
        static=True,
    )
    rr.log(
        "world/street_lights/poles",
        rr.LineStrips3D([line for line, _, _ in lights], colors=(255, 200, 0), radii=rr.Radius.ui_points(2.0)),
        static=True,
    )
    rr.log(
        "world/street_lights/lamps",
        rr.Points3D([line[-1] for line, _, _ in lights], colors=(255, 240, 120), radii=rr.Radius.ui_points(5.0)),
        static=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num-frames", type=int, default=40, help="How many frames to render")
    parser.add_argument(
        "--pinhole-only",
        action="store_true",
        help="Log the camera without its lens model, to see how far off an ideal pinhole projection is",
    )
    rr.script_add_args(parser)
    args = parser.parse_args()

    blueprint = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(
                name="3D",
                origin="/world",
                eye_controls=rrb.EyeControls3D(position=[-12.0, -14.0, 9.0], look_target=[12.0, 0.0, 0.0]),
            ),
            # The camera view shows the image, and the 3D scene projected through the camera.
            rrb.Spatial2DView(name="Fisheye camera", origin="/world/camera", contents=["/world/**"]),
            column_shares=[2, 3],
        ),
        collapse_panels=True,
    )
    rr.script_setup(args, "rerun_example_kannala_brandt_fisheye", default_blueprint=blueprint)

    cars = parked_cars()
    lights = street_lights()
    log_street(cars, lights)
    rr.log(
        "world/camera",
        rr.Pinhole(
            focal_length=[FX, FY],
            principal_point=[CX, CY],
            width=WIDTH,
            height=HEIGHT,
            camera_xyz=rr.ViewCoordinates.RDF,
            kannala_brandt=None if args.pinhole_only else KANNALA_BRANDT,
            image_plane_distance=1.0,
        ),
        static=True,
    )

    rotation = world_from_camera_rotation()
    directions = camera_rays().reshape(-1, 3) @ rotation.T
    boxes = cars + [box for _, pole, arm in lights for box in (pole, arm)]
    for frame in range(args.num_frames):
        time_s = frame / FRAME_RATE
        position = camera_position(time_s)
        rr.set_time("time", duration=time_s)
        rr.log("world/camera", rr.Transform3D(translation=position, mat3x3=rotation))
        rr.log("world/camera", rr.Image(render(directions, position, boxes)).compress(jpeg_quality=90))

    rr.script_teardown(args)


if __name__ == "__main__":
    main()
