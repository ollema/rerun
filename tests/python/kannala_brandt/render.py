"""
Ray-cast fisheye images of the synthetic scenes, and draw the reference overlays.

For each calibration this writes, into `--out-dir`:

- `<name>_image.png`: the fisheye image, ray-cast through the reference unprojection.
  Pixels with no ray are black.
- `<name>_overlay.png`: the same image with the reference projection of the scene's boxes, lines and markers on top.
- `<name>_reference_polylines.json`: those reference pixel polylines and marker pixels.
  The polylines are clipped at θ_view and sampled at most 0.25 px apart.

```sh
pixi run uvpy -m tests.python.kannala_brandt.render --calib all
```
"""

from __future__ import annotations

import argparse
import functools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from . import kb_reference as kb
from .calibrations import CALIBRATIONS
from .kb_reference import Calibration, F64Array
from .scene import LANE_HALF_WIDTH, LANE_X_RANGE, LANE_Y, Color, Pose, Scene, make_scene

DEFAULT_OUT_DIR = Path(__file__).parent / "out"
MAX_STEP_PX = 0.25

GROUND = -2
SKY = -3
NO_RAY = -4

_LIGHT_DIRECTION = np.array([0.3, 0.5, 0.8]) / np.linalg.norm([0.3, 0.5, 0.8])


@dataclass(frozen=True)
class Rendering:
    rgb: npt.NDArray[np.uint8]
    """`(height, width, 3)` RGB image."""

    object_id: npt.NDArray[np.int32]
    """`(height, width)`: index into `scene.boxes` of the box seen at each pixel, or `GROUND`, `SKY` or `NO_RAY`."""


def pixel_centers(width: int, height: int) -> F64Array:
    u, v = np.meshgrid(np.arange(width, dtype=np.float64) + 0.5, np.arange(height, dtype=np.float64) + 0.5)
    centers: F64Array = np.stack([u, v], axis=-1).reshape(-1, 2)
    return centers


@functools.cache
def camera_rays(calibration: Calibration) -> F64Array:
    """Read-only `(height · width, 3)` camera-space rays through all pixel centers; NaN where there is no ray."""
    rays = kb.unproject(calibration, pixel_centers(calibration.width, calibration.height))
    rays.flags.writeable = False
    return rays


def _ground_color(points: F64Array) -> F64Array:
    x, y = points[:, 0], points[:, 1]
    checker = (np.floor(x).astype(np.int64) + np.floor(y).astype(np.int64)) % 2
    color = np.where(checker[:, None] == 0, 95.0, 120.0) * np.ones((1, 3))
    on_lane = np.zeros(len(points), dtype=bool)
    in_range = (x >= LANE_X_RANGE[0]) & (x <= LANE_X_RANGE[1])
    for lane_y in LANE_Y:
        on_lane |= in_range & (np.abs(y - lane_y) <= LANE_HALF_WIDTH)
    color[on_lane] = 235.0
    return color


def _sky_color(directions: F64Array) -> F64Array:
    up = np.clip(directions[:, 2], 0.0, 1.0)[:, None]
    horizon, zenith = np.array([200.0, 220.0, 240.0]), np.array([90.0, 140.0, 210.0])
    result: F64Array = horizon + up * (zenith - horizon)
    return result


def _face_color(color: Color, normals: F64Array) -> F64Array:
    # Desaturated, so the overlay drawn in the saturated object color stays visible on top of its own faces.
    base = 0.5 * np.array(color, dtype=np.float64) + 0.5 * 128.0
    shade = 0.55 + 0.45 * np.clip(normals @ _LIGHT_DIRECTION, 0.0, 1.0)
    result: F64Array = base[None, :] * shade[:, None]
    return result


def render(scene: Scene, pose: Pose | None = None) -> Rendering:
    """Ray-cast the scene through the reference Kannala-Brandt unprojection."""
    pose = scene.pose if pose is None else pose
    calibration = scene.calibration
    w, h = calibration.width, calibration.height

    rays_camera = camera_rays(calibration)
    has_ray = np.all(np.isfinite(rays_camera), axis=-1)
    directions = np.where(has_ray[:, None], rays_camera, 0.0) @ pose.rotation.T
    origin = pose.translation

    n = len(directions)
    depth = np.full(n, np.inf)
    object_id = np.full(n, SKY, dtype=np.int32)
    color = _sky_color(directions)

    with np.errstate(divide="ignore", invalid="ignore"):
        t_ground = -origin[2] / directions[:, 2]
    hit_ground = has_ray & (directions[:, 2] < 0.0) & (t_ground > 0.0)
    depth[hit_ground] = t_ground[hit_ground]
    object_id[hit_ground] = GROUND
    color[hit_ground] = _ground_color(origin + t_ground[hit_ground, None] * directions[hit_ground])

    for index, box in enumerate(scene.boxes):
        # Slab test in the box's frame.
        o = (origin - box.center) @ box.rotation
        d = directions @ box.rotation
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (-box.half_size - o) / d
            t2 = (box.half_size - o) / d
        t_near_axes = np.minimum(t1, t2)
        t_near = np.max(t_near_axes, axis=-1)
        t_far = np.min(np.maximum(t1, t2), axis=-1)
        hit = has_ray & (t_near <= t_far) & (t_near > 0.0) & (t_near < depth)
        if not np.any(hit):
            continue

        axis = np.argmax(t_near_axes[hit], axis=-1)
        normals_local = np.zeros((int(np.count_nonzero(hit)), 3))
        normals_local[np.arange(len(axis)), axis] = -np.sign(d[hit][np.arange(len(axis)), axis])
        depth[hit] = t_near[hit]
        object_id[hit] = index
        color[hit] = _face_color(box.color, normals_local @ box.rotation.T)

    color[~has_ray] = 0.0
    object_id[~has_ray] = NO_RAY
    rgb = np.clip(np.round(color), 0, 255).astype(np.uint8).reshape(h, w, 3)
    return Rendering(rgb=rgb, object_id=object_id.reshape(h, w))


def reference_overlay(scene: Scene, pose: Pose | None = None, max_step_px: float = MAX_STEP_PX) -> dict[str, Any]:
    """The ground-truth pixels of the scene's boxes, lines and markers, as a JSON-compatible dict."""
    pose = scene.pose if pose is None else pose
    calibration = scene.calibration
    theta_view = kb.view_theta(calibration)

    def polylines(world_points: F64Array) -> list[F64Array]:
        return kb.reference_pixel_polylines(
            calibration, pose.camera_from_world(world_points), theta_view, max_step_px=max_step_px
        )

    objects: list[dict[str, Any]] = [
        {
            "kind": "box",
            "label": box.label,
            "color": list(box.color),
            "polylines": [polyline for edge in box.edges() for polyline in polylines(edge)],
        }
        for box in scene.boxes
    ]
    objects += [
        {"kind": "line", "label": line.label, "color": list(line.color), "polylines": polylines(line.points)}
        for line in scene.lines
    ]

    markers = []
    for marker in scene.markers:
        pixel = kb.project(calibration, pose.camera_from_world(marker.position), theta_view)
        markers.append({
            "label": marker.label,
            "color": list(marker.color),
            "position": [float(v) for v in marker.position],
            "pixel": [float(v) for v in pixel] if np.all(np.isfinite(pixel)) else None,
        })

    return {
        "calibration": {
            "name": calibration.name,
            "width": calibration.width,
            "height": calibration.height,
            "fx": calibration.fx,
            "fy": calibration.fy,
            "cx": calibration.cx,
            "cy": calibration.cy,
            "k": list(calibration.k),
        },
        "theta_view": theta_view,
        "max_step_px": max_step_px,
        "camera_pose": {
            "position": list(pose.position),
            "yaw_deg": pose.yaw_deg,
            "pitch_down_deg": pose.pitch_down_deg,
        },
        "objects": objects,
        "markers": markers,
    }


def draw_overlay(rgb: npt.NDArray[np.uint8], reference: dict[str, Any]) -> npt.NDArray[np.uint8]:
    """Draw the reference polylines and marker crosses onto a copy of the image."""
    shift = 4  # sub-pixel precision: coordinates are in 1/16 px
    scale = float(1 << shift)
    image = np.ascontiguousarray(rgb.copy())
    for obj in reference["objects"]:
        color = tuple(int(c) for c in obj["color"])
        curves = [np.round(np.asarray(p) * scale).astype(np.int32) for p in obj["polylines"]]
        cv2.polylines(image, curves, isClosed=False, color=color, thickness=1, lineType=cv2.LINE_AA, shift=shift)
    for marker in reference["markers"]:
        if marker["pixel"] is None:
            continue
        u, v = marker["pixel"]
        color = tuple(int(c) for c in marker["color"])
        for du, dv in ((6.0, 6.0), (6.0, -6.0)):
            a = (round((u - du) * scale), round((v - dv) * scale))
            b = (round((u + du) * scale), round((v + dv) * scale))
            cv2.line(image, a, b, color, thickness=1, lineType=cv2.LINE_AA, shift=shift)
    return image


def reference_to_json(reference: dict[str, Any]) -> str:
    def encode(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            return np.round(value, 4).tolist()
        if isinstance(value, dict):
            return {k: encode(v) for k, v in value.items()}
        if isinstance(value, list):
            return [encode(v) for v in value]
        return value

    return json.dumps(encode(reference), separators=(",", ":"))


def write_png(path: Path, rgb: npt.NDArray[np.uint8]) -> None:
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Failed to write PNG\nFile path: {path}")


def render_calibration(name: str, out_dir: Path) -> list[Path]:
    scene = make_scene(name)
    rendering = render(scene)
    reference = reference_overlay(scene)

    paths = [
        out_dir / f"{name}_image.png",
        out_dir / f"{name}_overlay.png",
        out_dir / f"{name}_reference_polylines.json",
    ]
    write_png(paths[0], rendering.rgb)
    write_png(paths[1], draw_overlay(rendering.rgb, reference))
    paths[2].write_text(reference_to_json(reference), encoding="utf-8")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calib", choices=[*CALIBRATIONS, "all"], default="all", help="Calibration to render")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    names = list(CALIBRATIONS) if args.calib == "all" else [args.calib]
    for name in names:
        for path in render_calibration(name, args.out_dir):
            print(f"Wrote {path}")


if __name__ == "__main__":
    main()
