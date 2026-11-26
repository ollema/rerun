"""
Float64 NumPy reference implementation of the Kannala-Brandt (OpenCV fisheye) camera model.

This is the ground truth for the Rerun Kannala-Brandt support.
It is independent of OpenCV, and valid over the full range θ ∈ [0, π),
including θ ≥ 90° where OpenCV's fisheye functions are wrong.

Conventions:

- Camera space is RDF: x right, y down, z forward.
- θ is the angle between a ray and the optical axis: `θ = atan2(√(x² + y²), z)`.
- `θ_d = θ · (1 + k1·θ² + k2·θ⁴ + k3·θ⁶ + k4·θ⁸)`.
- The normalized image point is `θ_d · (x, y) / r`, and the pixel is `(fx·x_n + cx, fy·y_n + cy)` (no skew).
- Pixel coordinates have their origin at the top-left corner of the top-left pixel, like Rerun.

Every function returns NaN where the model has no answer, instead of raising.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

F64Array: TypeAlias = npt.NDArray[np.float64]

VALID_THETA_MARGIN = 1e-3
"""θ_valid never exceeds π minus this margin, so the warp stays finite."""

VIEW_MARGIN_FRACTION = 0.5
"""The view limit is computed from the image rectangle enlarged by this fraction of its size on each side."""

_NEWTON_MAX_ITERATIONS = 100


@dataclass(frozen=True)
class Calibration:
    """Intrinsics of a Kannala-Brandt camera."""

    name: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    k: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) for v in (self.fx, self.fy, self.cx, self.cy, *self.k)):
            raise ValueError(f"Invalid calibration {self.name!r}: all intrinsics and coefficients must be finite")

    @property
    def camera_matrix(self) -> F64Array:
        """The 3×3 intrinsic matrix K."""
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    @property
    def coefficients(self) -> F64Array:
        """`[k1, k2, k3, k4]` as a float64 array."""
        return np.array(self.k, dtype=np.float64)

    def pixel_from_normalized(self, xy: npt.ArrayLike) -> F64Array:
        xy = np.asarray(xy, dtype=np.float64)
        return np.stack([self.fx * xy[..., 0] + self.cx, self.fy * xy[..., 1] + self.cy], axis=-1)

    def normalized_from_pixel(self, uv: npt.ArrayLike) -> F64Array:
        uv = np.asarray(uv, dtype=np.float64)
        return np.stack([(uv[..., 0] - self.cx) / self.fx, (uv[..., 1] - self.cy) / self.fy], axis=-1)


def _coefficients(k: npt.ArrayLike) -> tuple[float, float, float, float]:
    k1, k2, k3, k4 = (float(v) for v in np.asarray(k, dtype=np.float64).reshape(4))
    return k1, k2, k3, k4


def theta_d(theta: npt.ArrayLike, k: npt.ArrayLike) -> F64Array:
    """Distorted angle `θ_d = θ · (1 + k1·θ² + k2·θ⁴ + k3·θ⁶ + k4·θ⁸)`."""
    k1, k2, k3, k4 = _coefficients(k)
    theta = np.asarray(theta, dtype=np.float64)
    t2 = theta * theta
    result: F64Array = theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
    return result


def dtheta_d(theta: npt.ArrayLike, k: npt.ArrayLike) -> F64Array:
    """Derivative `dθ_d/dθ = 1 + 3·k1·θ² + 5·k2·θ⁴ + 7·k3·θ⁶ + 9·k4·θ⁸`."""
    k1, k2, k3, k4 = _coefficients(k)
    theta = np.asarray(theta, dtype=np.float64)
    t2 = theta * theta
    result: F64Array = 1.0 + t2 * (3.0 * k1 + t2 * (5.0 * k2 + t2 * (7.0 * k3 + t2 * 9.0 * k4)))
    return result


def fold_angle(k: npt.ArrayLike) -> float | None:
    """
    The first θ in (0, π) at which `θ_d` stops increasing, or `None` if it increases on all of (0, π).

    Beyond the fold, several angles map to the same distorted angle, so the model can't be inverted there.
    """
    k1, k2, k3, k4 = _coefficients(k)
    # dθ_d/dθ is a quartic in s = θ².
    poly = np.trim_zeros(np.array([9.0 * k4, 7.0 * k3, 5.0 * k2, 3.0 * k1, 1.0]), "f")
    if len(poly) < 2:
        return None

    candidates = sorted(
        root.real
        for root in np.roots(poly)
        if abs(root.imag) <= 1e-9 * max(1.0, abs(root.real)) and 0.0 < root.real < math.pi**2
    )
    for s in candidates:
        theta = _polish_derivative_root(math.sqrt(s), k)
        # Only a sign change is a fold; a root where the derivative just touches zero keeps θ_d monotonic.
        step = 1e-7 * max(theta, 1.0)
        if float(dtheta_d(theta - step, k)) > 0.0 > float(dtheta_d(theta + step, k)):
            return theta
    return None


def _polish_derivative_root(theta: float, k: npt.ArrayLike) -> float:
    """Refine a root of `dθ_d/dθ` (from `np.roots`) by bisection on a small bracket around it."""
    lo, hi = theta * (1.0 - 1e-6), theta * (1.0 + 1e-6)
    f_lo = float(dtheta_d(lo, k))
    if f_lo * float(dtheta_d(hi, k)) > 0.0:
        return theta
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if mid in {lo, hi}:
            break
        f_mid = float(dtheta_d(mid, k))
        if (f_mid > 0.0) == (f_lo > 0.0):
            lo, f_lo = mid, f_mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def valid_theta(k: npt.ArrayLike) -> float:
    """The largest θ that is projected and unprojected: `min(θ_fold, π − 1e-3)`."""
    fold = fold_angle(k)
    limit = math.pi - VALID_THETA_MARGIN
    return limit if fold is None else min(fold, limit)


def theta_from_theta_d(td: npt.ArrayLike, k: npt.ArrayLike) -> F64Array:
    """
    Invert `θ_d(θ)` on [0, θ_valid] with a safeguarded Newton iteration that falls back to bisection.

    Returns NaN for negative, non-finite or out-of-range (`θ_d > θ_d(θ_valid)`) inputs.
    """
    td = np.asarray(td, dtype=np.float64)
    theta_max = valid_theta(k)
    td_max = float(theta_d(theta_max, k))

    result = np.full(td.shape, np.nan)
    ok = np.isfinite(td) & (td >= 0.0) & (td <= td_max)
    target = td[ok]

    # θ_d is strictly increasing on [0, θ_valid], so [lo, hi] always brackets the root.
    lo = np.zeros_like(target)
    hi = np.full_like(target, theta_max)
    theta = np.clip(target, 0.0, theta_max)
    last_step = hi - lo
    for _ in range(_NEWTON_MAX_ITERATIONS):
        f = theta_d(theta, k) - target
        lo = np.where(f < 0.0, theta, lo)
        hi = np.where(f > 0.0, theta, hi)
        slope = dtheta_d(theta, k)
        with np.errstate(divide="ignore", invalid="ignore"):
            newton_step = f / slope
        newton = theta - newton_step
        # Newton must stay in the bracket and at least halve the step; otherwise it can bounce
        # between both ends of the bracket without converging where θ_d bends strongly (near a fold).
        use_newton = (slope > 0.0) & (newton >= lo) & (newton <= hi) & (2.0 * np.abs(newton_step) <= np.abs(last_step))
        step = np.where(f == 0.0, 0.0, np.where(use_newton, newton_step, theta - 0.5 * (lo + hi)))
        theta = theta - step
        last_step = step
        if bool(np.all(np.abs(step) <= 2e-15)):
            break

    result[ok] = theta
    return result


def theta_of(points: npt.ArrayLike) -> F64Array:
    """Angle between each camera-space point and the optical axis; NaN at the origin."""
    p = np.asarray(points, dtype=np.float64)
    r = np.hypot(p[..., 0], p[..., 1])
    theta = np.arctan2(r, p[..., 2])
    return np.where((r == 0.0) & (p[..., 2] == 0.0), np.nan, theta)


def project_normalized(points: npt.ArrayLike, k: npt.ArrayLike, theta_limit: float | None = None) -> F64Array:
    """
    Project camera-space points to normalized image coordinates `θ_d · (x, y) / r`.

    Points beyond `theta_limit` (default: θ_valid) and the origin give NaN.
    """
    p = np.asarray(points, dtype=np.float64)
    limit = valid_theta(k) if theta_limit is None else theta_limit
    r = np.hypot(p[..., 0], p[..., 1])
    theta = theta_of(p)
    td = theta_d(theta, k)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(r > 0.0, td / r, 0.0)
    xy = np.stack([p[..., 0] * scale, p[..., 1] * scale], axis=-1)
    xy[~(theta <= limit)] = np.nan
    return xy


def project(calibration: Calibration, points: npt.ArrayLike, theta_limit: float | None = None) -> F64Array:
    """Project camera-space points to pixels; NaN beyond `theta_limit` (default: θ_valid)."""
    return calibration.pixel_from_normalized(project_normalized(points, calibration.coefficients, theta_limit))


def unproject_normalized(xy: npt.ArrayLike, k: npt.ArrayLike) -> F64Array:
    """
    Unit camera-space rays for normalized image points.

    The ray may point backwards (z ≤ 0) for θ ≥ 90°.
    Points whose `θ_d` exceeds `θ_d(θ_valid)` have no ray and give NaN.
    """
    xy = np.asarray(xy, dtype=np.float64)
    rho = np.hypot(xy[..., 0], xy[..., 1])
    theta = theta_from_theta_d(rho, k)
    sin_theta = np.sin(theta)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(rho > 0.0, sin_theta / rho, 0.0)
    return np.stack([xy[..., 0] * scale, xy[..., 1] * scale, np.cos(theta)], axis=-1)


def unproject(calibration: Calibration, pixels: npt.ArrayLike) -> F64Array:
    """Unit camera-space rays for pixels; NaN where a pixel has no ray."""
    return unproject_normalized(calibration.normalized_from_pixel(pixels), calibration.coefficients)


def view_theta(calibration: Calibration, *, use_resolution: bool = True) -> float:
    """
    The angle beyond which content is not drawn.

    This is the smaller of θ_valid and the angle that reaches the farthest corner of the image rectangle
    enlarged by 50 % on each side.
    Without a resolution (`use_resolution=False`), it is θ_valid.
    """
    k = calibration.coefficients
    theta_max = valid_theta(k)
    if not use_resolution:
        return theta_max

    mw, mh = VIEW_MARGIN_FRACTION * calibration.width, VIEW_MARGIN_FRACTION * calibration.height
    corners = np.array([
        [-mw, -mh],
        [calibration.width + mw, -mh],
        [-mw, calibration.height + mh],
        [calibration.width + mw, calibration.height + mh],
    ])
    rho = float(np.max(np.linalg.norm(calibration.normalized_from_pixel(corners), axis=-1)))
    theta = float(theta_from_theta_d(rho, k))
    return theta_max if math.isnan(theta) else min(theta, theta_max)


def ray_warp(points: npt.ArrayLike, k: npt.ArrayLike, theta_limit: float | None = None) -> F64Array:
    """
    The exact camera-space ray warp `W(P) = |P| · normalize(θ_d·x/r, θ_d·y/r, 1)`.

    An ideal pinhole camera with any intrinsics K projects `W(P)` to the Kannala-Brandt pixel of `P` with the same K.
    `W` keeps `|P|`, and `W(P).z > 0` for every valid point, including points behind the camera.
    Points beyond `theta_limit` (default: θ_valid) give NaN.
    """
    p = np.asarray(points, dtype=np.float64)
    xy = project_normalized(p, k, theta_limit)
    direction = np.concatenate([xy, np.ones((*xy.shape[:-1], 1))], axis=-1)
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    warped: F64Array = direction * np.linalg.norm(p, axis=-1, keepdims=True)
    return warped


def boundary_crossing(inside: F64Array, outside: F64Array, theta_limit: float) -> F64Array:
    """The point on segment `inside`–`outside` where θ crosses `theta_limit`, found by bisection."""
    lo, hi = 0.0, 1.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if float(theta_of(inside + mid * (outside - inside))) <= theta_limit:
            lo = mid
        else:
            hi = mid
    crossing: F64Array = inside + lo * (outside - inside)
    return crossing


def clip_polyline_at_view_limit(points: npt.ArrayLike, theta_limit: float) -> list[F64Array]:
    """
    Split a camera-space polyline into the parts with `θ ≤ theta_limit`.

    Each part ends exactly at the limit (found by bisection) where the polyline leaves the valid region.
    The input must be sampled densely enough that each segment crosses the limit at most once;
    use `subdivide_by_angle` first.
    """
    p = np.asarray(points, dtype=np.float64)
    inside = theta_of(p) <= theta_limit

    parts: list[F64Array] = []
    current: list[F64Array] = []
    for i in range(len(p)):
        if inside[i]:
            if not current and i > 0:
                current.append(boundary_crossing(p[i], p[i - 1], theta_limit))
            current.append(p[i])
        elif current:
            current.append(boundary_crossing(p[i - 1], p[i], theta_limit))
            parts.append(np.array(current))
            current = []
    if current:
        parts.append(np.array(current))
    return [part for part in parts if len(part) >= 2]


def subdivide_by_angle(
    points: npt.ArrayLike,
    max_angle: float = math.radians(0.25),
    max_steps: int = 10_000,
) -> F64Array:
    """Insert points along each segment so that consecutive points are at most `max_angle` apart, seen from the origin."""
    p = np.asarray(points, dtype=np.float64)
    out = [p[:1]]
    for a, b in itertools.pairwise(p):
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        angle = 0.0 if na == 0.0 or nb == 0.0 else math.acos(float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0)))
        # A segment through the origin covers 180° at once; `max_steps` keeps this bounded.
        steps = min(max_steps, max(1, math.ceil(angle / max_angle)))
        t = np.linspace(0.0, 1.0, steps + 1)[1:, None]
        out.append(a + t * (b - a))
    return np.concatenate(out)


def densify_projected_polyline(
    calibration: Calibration,
    points: npt.ArrayLike,
    max_step_px: float = 0.25,
    max_rounds: int = 40,
) -> F64Array:
    """
    Insert 3D midpoints until consecutive projected pixels are at most `max_step_px` apart.

    All points must be within θ_valid.
    Returns the densified camera-space points.
    """
    p = np.asarray(points, dtype=np.float64)
    for _ in range(max_rounds):
        px = project(calibration, p)
        step = np.linalg.norm(np.diff(px, axis=0), axis=-1)
        too_long = np.flatnonzero(step > max_step_px)
        if len(too_long) == 0:
            break
        midpoints = 0.5 * (p[too_long] + p[too_long + 1])
        p = np.insert(p, too_long + 1, midpoints, axis=0)
    return p


def reference_pixel_polylines(
    calibration: Calibration,
    points: npt.ArrayLike,
    theta_limit: float | None = None,
    max_step_px: float = 0.25,
) -> list[F64Array]:
    """
    Ground-truth pixel polylines of a polyline with straight 3D segments, given in camera space.

    The polyline is clipped at `theta_limit` (default: the view limit θ_view) and sampled so that
    consecutive pixels are at most `max_step_px` apart.
    """
    limit = view_theta(calibration) if theta_limit is None else theta_limit
    dense = subdivide_by_angle(points)
    return [
        project(calibration, densify_projected_polyline(calibration, part, max_step_px))
        for part in clip_polyline_at_view_limit(dense, limit)
    ]
