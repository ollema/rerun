"""
Log a synthetic fisheye scene to Rerun: the camera, its image or video, the 3D scene, and a 2D oracle.

The 2D oracle is the scene's reference projection (from `kb_reference.py`), logged as dark 2D polylines and crosses in
the camera's image space.
In a correct fisheye view, the projected 3D boxes, lines and points lie exactly on it.

By default the camera is logged with its Kannala-Brandt coefficients, if the Rerun SDK supports them.
With `--pinhole-only` it is logged as a plain pinhole, which is the "before" state: 3D content is drawn in the wrong
places.

Run from the repository root:

```sh
# A still image, written to an .rrd:
pixi run uvpy -m tests.python.kannala_brandt.log_scene --calib rear_side --pinhole-only --out /tmp/kb_rear_before.rrd

# A video with a moving camera, in a viewer (generated with make_video.py if missing):
pixi run uvpy -m tests.python.kannala_brandt.log_scene --calib front_wide --video
```
"""

from __future__ import annotations

import argparse
import inspect
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import rerun as rr
import rerun.blueprint as rrb

from . import make_video
from .calibrations import CALIBRATIONS
from .kb_reference import Calibration, F64Array
from .render import DEFAULT_OUT_DIR, reference_overlay, render
from .scene import Box, Color, Line, Marker, Pose, Scene, make_scene

APP_ID = "rerun_example_kannala_brandt_harness"
CAMERA = "world/camera"
ORACLE = f"{CAMERA}/oracle"
TIMELINE = "video_time"

ORACLE_COLOR = (20, 20, 20)
"""Not used by the scene, so the oracle can be told apart from projected 3D content."""

ORACLE_STEP_PX = 1.0
ORACLE_CROSS_HALF_SIZE_PX = 6.0


def sdk_supports_kannala_brandt() -> bool:
    return "kannala_brandt" in inspect.signature(rr.Pinhole.__init__).parameters


def pinhole(calibration: Calibration, *, kannala_brandt: bool) -> rr.Pinhole:
    kwargs: dict[str, Any] = {
        "focal_length": [calibration.fx, calibration.fy],
        "principal_point": [calibration.cx, calibration.cy],
        "width": calibration.width,
        "height": calibration.height,
        "camera_xyz": rr.ViewCoordinates.RDF,
        "image_plane_distance": 0.5,
    }
    if kannala_brandt:
        kwargs["kannala_brandt"] = list(calibration.k)
    return rr.Pinhole(**kwargs)


def camera_transform(pose: Pose) -> rr.Transform3D:
    return rr.Transform3D(translation=pose.translation, mat3x3=pose.rotation)


def blueprint() -> rrb.Blueprint:
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(name="3D", origin="/world"),
            rrb.Spatial2DView(name="Camera", origin=f"/{CAMERA}", contents=["/world/**"]),
            column_shares=[1, 2],
        ),
        collapse_panels=True,
    )


@dataclass(frozen=True)
class WorldStyle:
    """
    How `log_world` draws the 3D scene.

    The default uses the scene's colors and labels.
    `e2e_check.py` overrides it to draw every edge and every marker in a single color that the image doesn't contain.
    """

    edge_color: Color | None = None
    """The color of all box edges and lines, instead of their own."""

    marker_color: Color | None = None
    """The color of all markers, instead of their own."""

    labels: bool = True
    box_fill_mode: rr.components.FillMode | None = None
    """`None` keeps the Viewer's default, a transparent fill with a wireframe."""

    box_radius_ui: float | None = None
    """`None` keeps the Viewer's default line width for boxes."""

    line_radius_ui: float = 1.5
    marker_radius_ui: float = 4.0


def log_world(rec: rr.RecordingStream, scene: Scene, style: WorldStyle | None = None) -> None:
    """Log the static 3D scene: boxes, lines and markers."""
    style = WorldStyle() if style is None else style

    def labels(items: list[Box] | list[Line] | list[Marker]) -> list[str] | None:
        return [item.label for item in items] if style.labels else None

    rec.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rec.log(
        "world/boxes",
        rr.Boxes3D(
            centers=[box.center for box in scene.boxes],
            half_sizes=[box.half_size for box in scene.boxes],
            rotation_axis_angles=[rr.RotationAxisAngle(axis=[0, 0, 1], degrees=box.yaw_deg) for box in scene.boxes],
            colors=style.edge_color or [box.color for box in scene.boxes],
            labels=labels(scene.boxes),
            radii=None if style.box_radius_ui is None else rr.Radius.ui_points(style.box_radius_ui),
            fill_mode=style.box_fill_mode,
        ),
        static=True,
    )
    # Logged as given (mostly 2 points per line), so a fisheye view has to bend the straight segments itself.
    rec.log(
        "world/lines",
        rr.LineStrips3D(
            [line.points for line in scene.lines],
            colors=style.edge_color or [line.color for line in scene.lines],
            labels=labels(scene.lines),
            radii=rr.Radius.ui_points(style.line_radius_ui),
        ),
        static=True,
    )
    rec.log(
        "world/markers",
        rr.Points3D(
            [marker.position for marker in scene.markers],
            colors=style.marker_color or [marker.color for marker in scene.markers],
            labels=labels(scene.markers),
            radii=rr.Radius.ui_points(style.marker_radius_ui),
        ),
        static=True,
    )


def log_oracle(rec: rr.RecordingStream, scene: Scene, pose: Pose, *, static: bool) -> None:
    """Log the reference projection of the scene from `pose` as 2D polylines and marker crosses."""
    reference = reference_overlay(scene, pose, max_step_px=ORACLE_STEP_PX)
    strips: list[F64Array] = [np.asarray(p) for obj in reference["objects"] for p in obj["polylines"]]
    rec.log(
        f"{ORACLE}/edges",
        rr.LineStrips2D(strips, colors=ORACLE_COLOR, radii=rr.Radius.ui_points(1.0)),
        static=static,
    )

    pixels = [marker["pixel"] for marker in reference["markers"] if marker["pixel"] is not None]
    s = ORACLE_CROSS_HALF_SIZE_PX
    # Two diagonal strokes per marker.
    crosses = [np.array([[u - s, v - dv], [u + s, v + dv]]) for u, v in pixels for dv in (s, -s)]
    rec.log(
        f"{ORACLE}/markers",
        rr.LineStrips2D(crosses, colors=ORACLE_COLOR, radii=rr.Radius.ui_points(1.0)),
        static=static,
    )


def log_scene(
    rec: rr.RecordingStream,
    scene: Scene,
    *,
    kannala_brandt: bool,
    video: Path | None = None,
    oracle: bool = True,
    style: WorldStyle | None = None,
) -> None:
    """
    Log the scene, its camera and (unless `oracle` is false) the 2D oracle.

    Without a `video`, the camera is static and sees the ray-cast image.
    With a `video` made by `make_video.py` for the same scene, the camera moves along with the video's frames.
    """
    calibration = scene.calibration
    log_world(rec, scene, style)
    rec.log(CAMERA, pinhole(calibration, kannala_brandt=kannala_brandt), static=True)

    if video is None:
        rec.log(CAMERA, camera_transform(scene.pose), static=True)
        rec.log(CAMERA, rr.Image(render(scene).rgb), static=True)
        if oracle:
            log_oracle(rec, scene, scene.pose, static=True)
        return

    asset = rr.AssetVideo(path=video)
    rec.log(CAMERA, asset, static=True)
    timestamps_ns = asset.read_frame_timestamps_nanos()
    rec.send_columns(
        CAMERA,
        indexes=[rr.TimeColumn(TIMELINE, duration=1e-9 * timestamps_ns)],
        columns=rr.VideoFrameReference.columns_nanos(timestamps_ns),
    )
    for index, timestamp_ns in enumerate(timestamps_ns):
        # `make_video.py` renders frame `index` at `frame_time(index)`, and encodes no B-frames.
        time_s = make_video.frame_time(index)
        if not math.isclose(1e-9 * float(timestamp_ns), time_s, abs_tol=1e-3):
            raise ValueError(
                f"Frame {index} has timestamp {1e-9 * float(timestamp_ns)} s, expected {time_s} s\nFile path: {video}"
            )
        pose = scene.pose_at(time_s)
        rec.set_time(TIMELINE, duration=time_s)
        rec.log(CAMERA, camera_transform(pose))
        if oracle:
            log_oracle(rec, scene, pose, static=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calib", choices=list(CALIBRATIONS), required=True, help="Calibration and scene to log")
    parser.add_argument(
        "--pinhole-only",
        action="store_true",
        help="Log a plain pinhole camera, without the Kannala-Brandt coefficients",
    )
    parser.add_argument(
        "--video",
        nargs="?",
        type=Path,
        const=True,
        help="Log a video instead of a still image; without a path, use (and if needed make) out/<calib>.mp4",
    )
    parser.add_argument("--no-oracle", action="store_true", help="Don't log the 2D oracle")
    parser.add_argument("--out", type=Path, help="Write an .rrd file instead of spawning a viewer")
    args = parser.parse_args()

    kannala_brandt = not args.pinhole_only
    if kannala_brandt and not sdk_supports_kannala_brandt():
        print(
            "WARNING: this Rerun SDK has no Pinhole(kannala_brandt=…); logging a plain pinhole instead",
            file=sys.stderr,
        )
        kannala_brandt = False

    video: Path | None = None
    if args.video is not None:
        video = DEFAULT_OUT_DIR / f"{args.calib}.mp4" if args.video is True else args.video
        if not video.exists():
            video.parent.mkdir(parents=True, exist_ok=True)
            print(f"Making {video}…")
            make_video.make_video(args.calib, video)
            make_video.check_video(video, args.calib)

    with rr.RecordingStream(APP_ID) as rec:
        if args.out is not None:
            rec.save(args.out, default_blueprint=blueprint())
        else:
            rec.spawn(default_blueprint=blueprint())
        log_scene(rec, make_scene(args.calib), kannala_brandt=kannala_brandt, video=video, oracle=not args.no_oracle)
    if args.out is not None:
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
