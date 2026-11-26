"""
Test calibrations for the Kannala-Brandt harness.

They are modelled on real automotive cameras:

| Name       | Image     | Covers                                                 |
|------------|-----------|--------------------------------------------------------|
| front_wide | 1924×304  | 120° HFOV, off-centre principal point, no fold         |
| rear_side  | 962×288   | 71° HFOV, θ_d folds at 50.8° and then turns negative   |
| surround   | 832×576   | 202° HFOV, fold at 113.6°, image corners have no ray   |
"""

from __future__ import annotations

import numpy as np

from .kb_reference import Calibration


def _as_f32(*values: float) -> tuple[float, float, float, float]:
    # Rerun stores the coefficients as f32, so the reference uses exactly the values the viewer sees.
    k1, k2, k3, k4 = (float(np.float32(v)) for v in values)
    return k1, k2, k3, k4


FRONT_WIDE = Calibration(
    name="front_wide",
    width=1924,
    height=304,
    fx=938.0,
    fy=938.0,
    cx=962.0,
    cy=116.0,
    k=_as_f32(-0.035, 0.040, -0.035, 0.010),
)

REAR_SIDE = Calibration(
    name="rear_side",
    width=962,
    height=288,
    fx=800.0,
    fy=800.0,
    cx=485.0,
    cy=147.0,
    k=_as_f32(-0.020, -0.300, 0.800, -0.800),
)

SURROUND = Calibration(
    name="surround",
    width=832,
    height=576,
    fx=198.0,
    fy=198.0,
    cx=416.0,
    cy=288.0,
    k=_as_f32(0.068, 0.002, 0.004, -0.0017),
)

CALIBRATIONS: dict[str, Calibration] = {c.name: c for c in (FRONT_WIDE, REAR_SIDE, SURROUND)}
