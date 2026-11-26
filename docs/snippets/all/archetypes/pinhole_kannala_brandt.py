"""Log a fisheye camera with Kannala-Brandt lens distortion, and a box."""

import rerun as rr

rr.init("rerun_example_pinhole_kannala_brandt", spawn=True)

# `[k1, k2, k3, k4]` are the coefficients `D` of `cv2.fisheye.calibrate`.
# For calibration files with 6 coefficients, pass the first 4.
rr.log(
    "world/camera",
    rr.Pinhole(
        focal_length=400,
        width=1280,
        height=800,
        kannala_brandt=[0.05, -0.01, 0.004, -0.001],
    ),
)
rr.log("world/box", rr.Boxes3D(centers=[0, 0, 3], half_sizes=[2, 1, 1]))
