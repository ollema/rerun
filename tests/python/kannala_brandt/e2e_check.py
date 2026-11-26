"""
End-to-end check of the Kannala-Brandt overlay in the real Rerun Viewer.

For each calibration, this logs the scene to a headless Viewer, once with the still image and once with the H.264
video, and screenshots the camera's 2D view.
In the screenshot, it finds the projected 3D content by its color and compares it with the reference projection from
`kb_reference.py`:

- **Edges** (box wireframes and lines, drawn in magenta): the symmetric Chamfer distance between the magenta pixels
  and the reference polylines must have a P95 below 1 px and a maximum below 2 px, in image pixels.
- **Markers** (drawn in green): every visible reference marker has one blob within 1 px, and there are no others.
- **Excluded content:** nothing is drawn beyond the view limit θ_view, and nothing where content beyond θ_view would
  land if it were projected anyway (mirrored back by the fold on `rear_side`, or in the no-ray corners of `surround`).
- **Video frame:** the frame on screen is the one whose camera pose the overlay uses.

Four cyan 2D fiducials near the image corners give the mapping from screenshot to image pixels.

Each configuration is also saved to an `.rrd`, reloaded into the Viewer, and screenshotted again: the screenshots must
be pixel-identical.
Finally, the still images are logged with a plain pinhole camera (the "before" state), where the check must fail.

Needs a Viewer built from this repository (`pixi run rerun-build`) and ffmpeg for the videos.
Run from the repository root:

```sh
pixi run uvpy -m tests.python.kannala_brandt.e2e_check
```

Screenshots and a summary are written to `out/e2e/`.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Self

import cv2
import numpy as np
import numpy.typing as npt

import rerun as rr
import rerun.blueprint as rrb
from rerun.experimental import ViewerClient

from . import kb_reference as kb
from . import make_video
from .calibrations import CALIBRATIONS
from .kb_reference import F64Array
from .log_scene import APP_ID, CAMERA, TIMELINE, WorldStyle, log_scene
from .render import DEFAULT_OUT_DIR, reference_overlay, render
from .scene import Color, Pose, Scene, make_scene

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RERUN = REPO_ROOT / "target" / "debug" / "rerun"

WINDOW_SIZE = "2048x1024"
"""Large enough that every calibration is shown at a zoom of at least 1."""

EDGE_COLOR: Color = (255, 0, 255)
MARKER_COLOR: Color = (0, 255, 0)
FIDUCIAL_COLOR: Color = (0, 255, 255)
COLOR_THRESHOLD = 0.55
"""
A pixel has one of the colors above if its weight for it (see `color_weight`) is at least this.

The ray-cast images stay below 0.3, reached by the green box face.
The Viewer blends in linear space, so a pixel that a line covers by `α` weighs at least `α - 0.3 · (1 - α)`, which passes
from `α ≈ 0.65` on any background.
"""

STYLE = WorldStyle(
    edge_color=EDGE_COLOR,
    marker_color=MARKER_COLOR,
    labels=False,
    # Kannala-Brandt views don't draw fills anyway; this keeps the plain pinhole "before" runs comparable.
    box_fill_mode=rr.components.FillMode.MajorWireframe,
    # 1.5 px wide, so that wherever a line falls, some pixel across it is at least 75 % covered, and above
    # `COLOR_THRESHOLD`. A 1 px wide line half-covers two pixels when it falls between them.
    box_radius_ui=0.75,
    line_radius_ui=0.75,
    marker_radius_ui=3.0,
)
FIDUCIAL_RADIUS_UI = 3.0
FIDUCIAL_INSET_PX = 6.0

VIDEO_FRAMES = (0, 10)
FRAME_CHECK_OFFSET = 3
"""The frame on screen must match its own rendering better than the renderings this many frames before and after."""

REFERENCE_STEP_PX = 0.25

CHAMFER_P95_LIMIT_PX = 1.0
CHAMFER_MAX_LIMIT_PX = 2.0
MARKER_LIMIT_PX = 1.0
MATCH_RADIUS_PX = 4.0
"""A marker blob farther than this from every reference marker (or the other way round) is extra (or missing)."""

EXCLUDED_MARGIN_PX = 2.0
"""How far outside θ_view a drawn pixel may be, for line width and anti-aliasing."""

GHOST_STEP_PX = 0.5
GHOST_CLEARANCE_PX = 3.0
"""Content beyond θ_view that would land this close to visible content isn't checked: it can't be told apart."""

GHOST_HIT_PX = 1.0

NEAREST_CAP_PX = 25.0
"""Distances are exact up to this; larger ones are reported as this."""

FIDUCIAL_RESIDUAL_LIMIT_PX = 0.5
STABLE_SCREENSHOT_ATTEMPTS = 30
READY_TIMEOUT_S = 60.0


# --- Geometry helpers ---


def srgb_to_linear(srgb: npt.NDArray[np.uint8]) -> F64Array:
    c = srgb.astype(np.float64) / 255.0
    linear: F64Array = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return linear


def color_weight(rgb: npt.NDArray[np.uint8], color: Color) -> F64Array:
    """
    How strongly each pixel has `color`: its weakest channel that `color` has, minus its strongest that it lacks.

    In linear space, where the Viewer blends, so that the weight of a partly covered pixel depends less on what's behind.
    """
    channels = srgb_to_linear(rgb)
    on = [i for i in range(3) if color[i] > 0]
    off = [i for i in range(3) if color[i] == 0]
    weight: F64Array = channels[..., on].min(axis=-1) - channels[..., off].max(axis=-1)
    return weight


def blob_centroids(weight: F64Array, min_area: int = 3) -> F64Array:
    """Weighted centroids `(x, y)`, in screenshot pixel indices, of the connected regions at or above the threshold."""
    mask = (weight >= COLOR_THRESHOLD).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    centroids = []
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] < min_area:
            continue
        ys, xs = np.nonzero(labels == label)
        w = weight[ys, xs]
        centroids.append([np.dot(xs, w) / w.sum(), np.dot(ys, w) / w.sum()])
    return np.array(centroids, dtype=np.float64).reshape(-1, 2)


def nearest_distances(queries: npt.ArrayLike, points: npt.ArrayLike, cap: float = NEAREST_CAP_PX) -> F64Array:
    """The distance from each query to its nearest point, exact up to `cap`, and `cap` beyond."""
    q = np.asarray(queries, dtype=np.float64).reshape(-1, 2)
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    best = np.full(len(q), cap * cap)
    if len(q) == 0 or len(p) == 0:
        result: F64Array = np.sqrt(best)
        return result

    # Bucket the points into cells of size `cap`: every point within `cap` of a query is in its 3×3 neighbourhood.
    def cell_key(cells: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
        key: npt.NDArray[np.int64] = (cells[:, 0] + (1 << 20)) * (1 << 21) + (cells[:, 1] + (1 << 20))
        return key

    p_cells = np.floor(p / cap).astype(np.int64)
    order = np.argsort(cell_key(p_cells), kind="stable")
    p = p[order]
    keys, starts, counts = np.unique(cell_key(p_cells[order]), return_index=True, return_counts=True)
    q_cells = np.floor(q / cap).astype(np.int64)

    for dx, dy in itertools.product((-1, 0, 1), repeat=2):
        key = cell_key(q_cells + np.array([dx, dy]))
        pos = np.minimum(np.searchsorted(keys, key), len(keys) - 1)
        found = np.flatnonzero(keys[pos] == key)
        # Chunks of queries, so that all query-point pairs fit in memory.
        for chunk in np.array_split(found, max(1, len(found) // 4096)):
            if len(chunk) == 0:
                continue
            n = counts[pos[chunk]]
            group_start = np.cumsum(n) - n
            pair_q = np.repeat(chunk, n)
            pair_p = np.repeat(starts[pos[chunk]] - group_start, n) + np.arange(int(n.sum()))
            d2 = np.sum((q[pair_q] - p[pair_p]) ** 2, axis=-1)
            best[chunk] = np.minimum(best[chunk], np.minimum.reduceat(d2, group_start))
    result = np.minimum(np.sqrt(best), cap)
    return result


@dataclass(frozen=True)
class ScreenMapping:
    """`screen = scale · image + offset`, per axis, from the fiducials; screen coordinates are pixel indices."""

    scale: F64Array
    offset: F64Array
    residual_px: float

    def to_image(self, screen: npt.ArrayLike) -> F64Array:
        result: F64Array = (np.asarray(screen, dtype=np.float64) - self.offset) / self.scale
        return result

    def to_screen(self, image: npt.ArrayLike) -> F64Array:
        result: F64Array = np.asarray(image, dtype=np.float64) * self.scale + self.offset
        return result


def fiducial_positions(scene: Scene) -> F64Array:
    w, h, s = scene.calibration.width, scene.calibration.height, FIDUCIAL_INSET_PX
    return np.array([[s, s], [w - s, s], [s, h - s], [w - s, h - s]], dtype=np.float64)


def fit_mapping(shot: npt.NDArray[np.uint8], scene: Scene) -> ScreenMapping:
    found = blob_centroids(color_weight(shot, FIDUCIAL_COLOR))
    expected = fiducial_positions(scene)
    if len(found) != len(expected):
        raise CheckError(f"Found {len(found)} fiducials instead of {len(expected)}")
    # Pair them up by quadrant.
    center = found.mean(axis=0)
    order = np.argsort((found[:, 1] > center[1]) * 2 + (found[:, 0] > center[0]))
    found = found[order]
    scale, offset = np.zeros(2), np.zeros(2)
    for axis in range(2):
        a = np.stack([expected[:, axis], np.ones(len(expected))], axis=-1)
        (scale[axis], offset[axis]), *_ = np.linalg.lstsq(a, found[:, axis], rcond=None)
    residual = float(np.max(np.linalg.norm(found - (expected * scale + offset), axis=-1)))
    return ScreenMapping(scale, offset, residual)


def beyond_limit_pixels(calibration: kb.Calibration, camera_points: F64Array, theta_view: float) -> F64Array:
    """
    Where the parts of a camera-space polyline beyond `theta_view` would land if the polynomial were used anyway.

    Beyond the fold, `θ_d` decreases again, so these pixels lie back inside the image: that's the mirroring OpenCV does.
    """
    dense = kb.subdivide_by_angle(camera_points, max_angle=math.radians(0.05), max_steps=200_000)
    beyond = kb.theta_of(dense) > theta_view
    pixels = kb.project(calibration, dense, theta_limit=math.pi)
    a, b = pixels[:-1], pixels[1:]
    step = np.linalg.norm(b - a, axis=-1)
    # Interpolate consecutive pixels in screen space; a jump means the polyline passed through the optical axis.
    keep = beyond[:-1] & beyond[1:] & np.isfinite(step) & (step < 50.0)
    a, b, step = a[keep], b[keep], step[keep]
    n = np.maximum(1, np.ceil(step / GHOST_STEP_PX).astype(np.int64))
    t = (np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)) / np.repeat(n, n)
    result: F64Array = np.repeat(a, n, axis=0) + t[:, None] * np.repeat(b - a, n, axis=0)
    return result


# --- Reference ---


@dataclass
class Reference:
    """The expected drawing of a scene from a pose, in image pixels."""

    edges: F64Array
    """Samples along the reference polylines, at most `REFERENCE_STEP_PX` apart."""

    markers: F64Array
    ghost_edges: F64Array
    """Where edge content beyond θ_view would land (see `beyond_limit_pixels`), away from visible content."""

    ghost_markers: F64Array
    theta_view: float


def make_reference(scene: Scene, pose: Pose) -> Reference:
    calibration = scene.calibration
    overlay = reference_overlay(scene, pose, max_step_px=REFERENCE_STEP_PX)
    edges = np.concatenate([p for obj in overlay["objects"] for p in obj["polylines"]])
    markers = np.array([m["pixel"] for m in overlay["markers"] if m["pixel"] is not None]).reshape(-1, 2)
    theta_view = float(overlay["theta_view"])

    world_polylines = [edge for box in scene.boxes for edge in box.edges()] + [line.points for line in scene.lines]
    ghosts = np.concatenate([
        beyond_limit_pixels(calibration, pose.camera_from_world(points), theta_view) for points in world_polylines
    ])
    ghosts = ghosts[nearest_distances(ghosts, edges) > GHOST_CLEARANCE_PX]

    marker_camera = pose.camera_from_world(np.array([m.position for m in scene.markers]))
    hidden = kb.theta_of(marker_camera) > theta_view
    ghost_markers = kb.project(calibration, marker_camera[hidden], theta_limit=math.pi).reshape(-1, 2)
    ghost_markers = ghost_markers[np.all(np.isfinite(ghost_markers), axis=-1)]
    ghost_markers = ghost_markers[nearest_distances(ghost_markers, markers) > MATCH_RADIUS_PX + GHOST_CLEARANCE_PX]
    return Reference(edges, markers, ghosts, ghost_markers, theta_view)


# --- Measurement ---


class CheckError(Exception):
    pass


@dataclass
class Measurement:
    scale: float
    fiducial_residual_px: float
    edge_pixels: int
    chamfer_p95_px: float
    chamfer_max_px: float
    drawn_to_reference_max_px: float
    reference_to_drawn_max_px: float
    markers_expected: int
    markers_occluded: int
    """Markers crossed by a reference edge: only their presence is checked, not their position."""

    markers_missing: int
    markers_extra: int
    marker_max_px: float
    beyond_view_limit_pixels: int
    ghost_edge_samples: int
    ghost_edge_pixels: int
    ghost_markers: int
    ghost_marker_blobs: int
    frame_mad: float | None = None
    """Mean absolute difference between the image on screen and its expected rendering, outside of the overlay."""

    frame_mad_neighbours: float | None = None
    """The same, for the renderings `FRAME_CHECK_OFFSET` frames before and after (the smaller one)."""

    failures: list[str] = field(default_factory=list)


def frame_difference(
    shot: npt.NDArray[np.uint8],
    mapping: ScreenMapping,
    expected_rgb: npt.NDArray[np.uint8],
    overlay_mask: npt.NDArray[np.bool_],
) -> float:
    """Mean absolute difference between the screenshot and `expected_rgb` mapped onto it, inside the image."""
    h, w = shot.shape[:2]
    # Screen index x shows the image at `(x - offset) / scale`, i.e. texel index `(x - offset) / scale - 0.5`.
    inverse = np.array([
        [1.0 / mapping.scale[0], 0.0, -mapping.offset[0] / mapping.scale[0] - 0.5],
        [0.0, 1.0 / mapping.scale[1], -mapping.offset[1] / mapping.scale[1] - 0.5],
    ])
    warped = cv2.warpAffine(
        expected_rgb, inverse, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT
    )
    ih, iw = expected_rgb.shape[:2]
    corners = mapping.to_screen(np.array([[0.0, 0.0], [iw, ih]]))
    inside = np.zeros((h, w), dtype=bool)
    x0, y0 = np.ceil(corners[0] + 2).astype(int)
    x1, y1 = np.floor(corners[1] - 2).astype(int)
    inside[max(y0, 0) : max(y1, 0), max(x0, 0) : max(x1, 0)] = True
    keep = inside & ~cv2.dilate(overlay_mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    return float(np.mean(np.abs(shot[keep].astype(np.float64) - warped[keep].astype(np.float64))))


def measure(
    shot: npt.NDArray[np.uint8],
    scene: Scene,
    reference: Reference,
    expected_rgb: npt.NDArray[np.uint8],
    neighbour_rgbs: list[npt.NDArray[np.uint8]],
    *,
    expect_pass: bool,
) -> Measurement:
    calibration = scene.calibration
    mapping = fit_mapping(shot, scene)
    scale = float(mapping.scale.mean())
    h, w = shot.shape[:2]

    edge_weight = color_weight(shot, EDGE_COLOR)
    marker_weight = color_weight(shot, MARKER_COLOR)
    ys, xs = np.nonzero(edge_weight >= COLOR_THRESHOLD)
    drawn = mapping.to_image(np.stack([xs, ys], axis=-1).astype(np.float64))
    blobs = mapping.to_image(blob_centroids(marker_weight))

    # Only reference samples that are on screen, and not under a marker or a fiducial, can be found in the screenshot.
    screen_edges = mapping.to_screen(reference.edges)
    on_screen = np.all((screen_edges >= 1.0) & (screen_edges <= np.array([w - 2.0, h - 2.0])), axis=-1)
    covered_radius = (max(STYLE.marker_radius_ui, FIDUCIAL_RADIUS_UI) + 2.0) / scale
    covers = np.concatenate([reference.markers, fiducial_positions(scene)])
    uncovered = nearest_distances(reference.edges, covers) > covered_radius
    visible_edges = reference.edges[on_screen & uncovered]

    drawn_to_reference = nearest_distances(drawn, reference.edges)
    reference_to_drawn = nearest_distances(visible_edges, drawn)
    chamfer = np.concatenate([drawn_to_reference, reference_to_drawn])

    screen_markers = mapping.to_screen(reference.markers)
    markers_on_screen = reference.markers[
        np.all((screen_markers >= 0.0) & (screen_markers <= np.array([w - 1.0, h - 1.0])), axis=-1)
    ]
    # Each marker's error is that of the centroid of the marker pixels around it, so a marker split in two by a nearer
    # line still counts once. Where a line crosses a marker, it may hide part of it, so only its presence is checked.
    marker_ys, marker_xs = np.nonzero(marker_weight >= COLOR_THRESHOLD)
    marker_pixels = np.stack([marker_xs, marker_ys], axis=-1).astype(np.float64)
    marker_pixel_weights = marker_weight[marker_ys, marker_xs]
    occluded = nearest_distances(markers_on_screen, reference.edges) <= (STYLE.marker_radius_ui + 1.5) / scale
    marker_errors, missing = [], 0
    for marker, is_occluded in zip(markers_on_screen, occluded, strict=True):
        near = np.linalg.norm(marker_pixels - mapping.to_screen(marker), axis=-1) <= STYLE.marker_radius_ui + 2.0
        if not near.any():
            missing += 1
        elif not is_occluded:
            weights = marker_pixel_weights[near]
            centroid = weights @ marker_pixels[near] / weights.sum()
            marker_errors.append(float(np.linalg.norm(mapping.to_image(centroid) - marker)))
    blob_to_marker = nearest_distances(blobs, markers_on_screen)

    # Pixels drawn beyond θ_view, measured as the distance from its circle in pixels.
    rho = np.linalg.norm(calibration.normalized_from_pixel(np.concatenate([drawn, blobs])), axis=-1)
    rho_view = float(kb.theta_d(reference.theta_view, calibration.coefficients))
    beyond = (rho - rho_view) * min(calibration.fx, calibration.fy) > EXCLUDED_MARGIN_PX

    m = Measurement(
        scale=scale,
        fiducial_residual_px=mapping.residual_px,
        edge_pixels=len(drawn),
        chamfer_p95_px=float(np.percentile(chamfer, 95)) if len(chamfer) else math.inf,
        chamfer_max_px=float(chamfer.max()) if len(chamfer) else math.inf,
        drawn_to_reference_max_px=float(drawn_to_reference.max()) if len(drawn) else 0.0,
        reference_to_drawn_max_px=float(reference_to_drawn.max()) if len(visible_edges) else 0.0,
        markers_expected=len(markers_on_screen),
        markers_occluded=int(occluded.sum()),
        markers_missing=missing,
        markers_extra=int(np.sum(blob_to_marker > MATCH_RADIUS_PX)),
        marker_max_px=max(marker_errors, default=0.0),
        beyond_view_limit_pixels=int(beyond.sum()),
        ghost_edge_samples=len(reference.ghost_edges),
        ghost_edge_pixels=int(np.sum(nearest_distances(drawn, reference.ghost_edges) <= GHOST_HIT_PX)),
        ghost_markers=len(reference.ghost_markers),
        ghost_marker_blobs=int(np.sum(nearest_distances(blobs, reference.ghost_markers) <= MATCH_RADIUS_PX)),
    )

    overlay_mask = (edge_weight >= COLOR_THRESHOLD) | (marker_weight >= COLOR_THRESHOLD)
    overlay_mask |= color_weight(shot, FIDUCIAL_COLOR) >= COLOR_THRESHOLD
    m.frame_mad = frame_difference(shot, mapping, expected_rgb, overlay_mask)
    if neighbour_rgbs:
        m.frame_mad_neighbours = min(frame_difference(shot, mapping, rgb, overlay_mask) for rgb in neighbour_rgbs)

    if not expect_pass:
        return m

    checks = [
        (m.fiducial_residual_px < FIDUCIAL_RESIDUAL_LIMIT_PX, f"fiducial residual {m.fiducial_residual_px:.2f} px"),
        (m.scale >= 1.0, f"zoom {m.scale:.3f} < 1"),
        (m.edge_pixels > 0, "no edge pixels"),
        (m.chamfer_p95_px < CHAMFER_P95_LIMIT_PX, f"Chamfer P95 {m.chamfer_p95_px:.3f} px"),
        (m.chamfer_max_px < CHAMFER_MAX_LIMIT_PX, f"Chamfer max {m.chamfer_max_px:.3f} px"),
        (m.markers_expected > 0, "no markers on screen"),
        (m.markers_missing == 0, f"{m.markers_missing} markers missing"),
        (m.markers_extra == 0, f"{m.markers_extra} extra marker blobs"),
        (m.marker_max_px < MARKER_LIMIT_PX, f"marker error {m.marker_max_px:.3f} px"),
        (m.beyond_view_limit_pixels == 0, f"{m.beyond_view_limit_pixels} pixels beyond θ_view"),
        (m.ghost_edge_pixels == 0, f"{m.ghost_edge_pixels} pixels where content beyond θ_view would land"),
        (m.ghost_marker_blobs == 0, f"{m.ghost_marker_blobs} markers where markers beyond θ_view would land"),
    ]
    if m.frame_mad_neighbours is not None:
        checks.append((
            m.frame_mad < m.frame_mad_neighbours,
            f"wrong video frame: difference {m.frame_mad:.2f} vs {m.frame_mad_neighbours:.2f} for other frames",
        ))
    m.failures = [message for ok, message in checks if not ok]
    return m


# --- Viewer ---


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port: int = s.getsockname()[1]
        return port


class HeadlessViewer:
    """A headless Viewer on a free port, with a fixed window size, stopped on exit."""

    def __init__(self, executable: Path, log_path: Path) -> None:
        self.port = free_port()
        self.url = f"rerun+http://127.0.0.1:{self.port}/proxy"
        self._log = log_path.open("w")
        # Not `--integration-test`: that also points the Viewer at a fake FFmpeg, so videos can't be decoded.
        # Instead, a throwaway home keeps the user's persisted state, settings and credentials out of it.
        self._home = tempfile.TemporaryDirectory(prefix="rerun_kb_e2e_")
        home = Path(self._home.name)
        env = os.environ | {
            "CI": "1",
            "XDG_CACHE_HOME": str(home / "cache"),
            "XDG_CONFIG_HOME": str(home / "config"),
            "XDG_DATA_HOME": str(home / "data"),
        }
        self._process = subprocess.Popen(
            [
                str(executable),
                "--headless",
                "--hide-welcome-screen",
                f"--port={self.port}",
                f"--window-size={WINDOW_SIZE}",
            ],
            stdout=self._log,
            stderr=subprocess.STDOUT,
            env=env,
        )
        deadline = time.monotonic() + READY_TIMEOUT_S
        while True:
            if self._process.poll() is not None:
                raise RuntimeError(f"The Viewer exited with code {self._process.returncode}\nFile path: {log_path}")
            try:
                socket.create_connection(("127.0.0.1", self.port), timeout=0.2).close()
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise RuntimeError(f"The Viewer didn't start listening\nFile path: {log_path}") from None
                time.sleep(0.1)
        self.client = ViewerClient.connect(self.url)
        # Like `--integration-test` does: toasts would cover the view.
        self.client.set_settings({"show_notification_toasts": False})

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self._process.terminate()
        try:
            self._process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        self._log.close()
        self._home.cleanup()


def wait_until_ready(client: ViewerClient, recording_id: str, view_id: uuid.UUID, *, video: bool) -> None:
    deadline = time.monotonic() + READY_TIMEOUT_S
    while True:
        state = client.get_state()
        recording = next((r for r in state.recordings if recording_id in r.store_id), None)
        ready = (
            recording is not None
            and state.active_recording == recording.store_id
            and not state.loading
            and any(view.view_id == view_id for view in state.views)
            and (not video or any(t.name == TIMELINE for t in recording.timelines))
        )
        if ready:
            return
        if time.monotonic() > deadline:
            raise CheckError(f"The recording {recording_id} wasn't shown in time: {state}")
        time.sleep(0.2)


def view_reports(client: ViewerClient, view_id: uuid.UUID) -> list[str]:
    view = next(view for view in client.get_state().views if view.view_id == view_id)
    return [f"{report.severity}: {report.summary}" for report in view.reports]


def stable_screenshot(client: ViewerClient, view_id: uuid.UUID, path: Path) -> npt.NDArray[np.uint8]:
    """Screenshot the view until two screenshots in a row are identical, since images and videos load asynchronously."""
    previous: npt.NDArray[np.uint8] | None = None
    for _ in range(STABLE_SCREENSHOT_ATTEMPTS):
        client.save_screenshot(str(path), view_id)
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise CheckError(f"Failed to read the screenshot\nFile path: {path}")
        shot: npt.NDArray[np.uint8] = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)
        if previous is not None and previous.shape == shot.shape and np.array_equal(previous, shot):
            return shot
        previous = shot
        time.sleep(0.3)
    raise CheckError(f"The screenshot didn't settle after {STABLE_SCREENSHOT_ATTEMPTS} attempts\nFile path: {path}")


# --- Configurations ---


@dataclass
class Result:
    name: str
    expect_pass: bool
    measurement: Measurement | None = None
    reload_identical: bool | None = None
    reports: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failures


def blueprint(scene: Scene) -> tuple[rrb.Blueprint, rrb.Spatial2DView]:
    calibration = scene.calibration
    view = rrb.Spatial2DView(
        name="Camera",
        origin=f"/{CAMERA}",
        contents=["/world/**"],
        visual_bounds=rrb.VisualBounds2D(x_range=[0, calibration.width], y_range=[0, calibration.height]),
    )
    return rrb.Blueprint(view, collapse_panels=True), view


def video_path(calib: str, out_dir: Path) -> Path:
    path = out_dir / f"{calib}.mp4"
    if not path.exists():
        print(f"Making {path}…")
        make_video.make_video(calib, path)
    make_video.check_video(path, calib)
    return path


def run_configuration(
    viewer: HeadlessViewer,
    calib: str,
    *,
    video: Path | None,
    kannala_brandt: bool,
    out_dir: Path,
) -> list[Result]:
    """Log one configuration, check each of its frames live and, unless it's a "before" run, after an `.rrd` reload."""
    client = viewer.client
    scene = make_scene(calib)
    source = "image" if video is None else "video"
    config = f"{calib}_{source}" + ("" if kannala_brandt else "_pinhole_only")
    bp, view = blueprint(scene)
    rrd = out_dir / f"{config}.rrd"
    recording_id = str(uuid.uuid4())

    # A separate application id per configuration, so that each one gets its own blueprint.
    rec = rr.RecordingStream(f"{APP_ID}_{config}", recording_id=recording_id)
    sinks: list[Any] = [rr.GrpcSink(viewer.url)]
    if kannala_brandt:
        sinks.append(rr.FileSink(rrd))
    rec.set_sinks(*sinks, default_blueprint=bp)
    log_scene(rec, scene, kannala_brandt=kannala_brandt, video=video, oracle=False, style=STYLE)
    rec.log(
        f"{CAMERA}/fiducials",
        rr.Points2D(fiducial_positions(scene), colors=FIDUCIAL_COLOR, radii=rr.Radius.ui_points(FIDUCIAL_RADIUS_UI)),
        static=True,
    )
    rec.flush()
    rec.disconnect()

    frames: list[int | None] = [None] if video is None else list(VIDEO_FRAMES)

    def frame_name(frame: int | None) -> str:
        return config if frame is None else f"{config}_frame{frame}"

    def show(frame: int | None, suffix: str) -> npt.NDArray[np.uint8]:
        wait_until_ready(client, recording_id, view.id, video=video is not None)
        if frame is not None:
            client.set_time(TIMELINE, duration=make_video.frame_time(frame), play_state="paused")
        return stable_screenshot(client, view.id, out_dir / f"{frame_name(frame)}{suffix}.png")

    results: list[Result] = []
    live_shots: dict[int | None, npt.NDArray[np.uint8]] = {}
    for frame in frames:
        result = Result(frame_name(frame), expect_pass=kannala_brandt)
        results.append(result)
        try:
            pose = scene.pose if frame is None else scene.pose_at(make_video.frame_time(frame))
            reference = make_reference(scene, pose)
            expected = render(scene, pose).rgb
            neighbours = [
                render(scene, scene.pose_at(make_video.frame_time(other))).rgb
                for other in ([] if frame is None else [frame - FRAME_CHECK_OFFSET, frame + FRAME_CHECK_OFFSET])
                if 0 <= other < make_video.NUM_FRAMES
            ]

            shot = show(frame, "")
            live_shots[frame] = shot
            result.reports = view_reports(client, view.id)
            result.measurement = measure(shot, scene, reference, expected, neighbours, expect_pass=kannala_brandt)
            if kannala_brandt:
                result.failures += result.measurement.failures
                result.failures += [f"view report: {report}" for report in result.reports]
            elif result.measurement.chamfer_max_px <= CHAMFER_MAX_LIMIT_PX:
                result.failures.append(
                    f"the 'before' run passes: Chamfer max {result.measurement.chamfer_max_px:.3f} px"
                )
        except CheckError as err:
            result.failures.append(str(err))

    if kannala_brandt:
        client.close("all")
        client.open(str(rrd))
        for frame, result in zip(frames, results, strict=True):
            if frame not in live_shots:
                continue
            try:
                result.reload_identical = bool(np.array_equal(live_shots[frame], show(frame, "_reload")))
                if not result.reload_identical:
                    result.failures.append("the screenshot after the .rrd reload differs")
            except CheckError as err:
                result.failures.append(f"after the .rrd reload: {err}")

    client.close("all")
    return results


def format_px(value: float) -> str:
    return f"≥{value:.0f}" if value >= NEAREST_CAP_PX else f"{value:.3f}"


def print_table(results: list[Result]) -> None:
    header = (
        f"{'configuration':<38} {'zoom':>5} {'P95':>6} {'max':>6} {'marker':>6} {'markers':>7} "
        f"{'excl':>4} {'frame':>11} {'reload':>6}  result"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        m = r.measurement
        if m is None:
            print(f"{r.name:<38} {'':>5} {'':>6} {'':>6} {'':>6} {'':>7} {'':>4} {'':>11} {'':>6}  FAIL")
            continue
        frame = f"{m.frame_mad:.1f}" if m.frame_mad is not None else ""
        if m.frame_mad_neighbours is not None:
            frame += f"<{m.frame_mad_neighbours:.1f}"
        excluded = m.beyond_view_limit_pixels + m.ghost_edge_pixels + m.ghost_marker_blobs
        reload = "" if r.reload_identical is None else ("same" if r.reload_identical else "DIFF")
        status = "ok" if r.passed else "FAIL"
        if not r.expect_pass:
            status = "fails as expected" if r.passed else "FAIL (the 'before' run passes)"
        found = m.markers_expected - m.markers_missing
        print(
            f"{r.name:<38} {m.scale:>5.2f} {format_px(m.chamfer_p95_px):>6} {format_px(m.chamfer_max_px):>6} "
            f"{m.marker_max_px:>6.3f} {found:>3}/{m.markers_expected:<3} {excluded:>4} {frame:>11} "
            f"{reload:>6}  {status}"
        )
    for r in results:
        for failure in r.failures:
            print(f"{r.name}: {failure}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calib", choices=list(CALIBRATIONS), nargs="+", default=list(CALIBRATIONS))
    parser.add_argument("--rerun", type=Path, default=DEFAULT_RERUN, help="The Viewer executable")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "e2e", help="Where to write screenshots")
    parser.add_argument("--no-video", action="store_true", help="Only check the still images")
    parser.add_argument("--no-before", action="store_true", help="Skip the plain pinhole 'before' runs")
    args = parser.parse_args()

    if not args.rerun.exists():
        sys.exit(f"No Viewer executable; build it with `pixi run rerun-build`\nFile path: {args.rerun}")
    args.out.mkdir(parents=True, exist_ok=True)

    results: list[Result] = []
    with HeadlessViewer(args.rerun, args.out / "viewer.log") as viewer:
        for calib in args.calib:
            videos: list[Path | None] = [None] if args.no_video else [None, video_path(calib, DEFAULT_OUT_DIR)]
            for video in videos:
                print(f"Checking {calib} {'image' if video is None else 'video'}…", flush=True)
                results += run_configuration(viewer, calib, video=video, kannala_brandt=True, out_dir=args.out)
        if not args.no_before:
            for calib in args.calib:
                print(f"Checking {calib} image with a plain pinhole…", flush=True)
                results += run_configuration(viewer, calib, video=None, kannala_brandt=False, out_dir=args.out)

    print()
    print_table(results)
    summary = [{**asdict(r), "passed": r.passed} for r in results]
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    if all(r.passed for r in results):
        print("\nAll checks passed.")
    else:
        sys.exit(f"\n{sum(not r.passed for r in results)} of {len(results)} checks failed.")


if __name__ == "__main__":
    main()
