// Log a fisheye camera with Kannala-Brandt lens distortion, and a box.

#include <rerun.hpp>

int main(int argc, char* argv[]) {
    const auto rec =
        rerun::RecordingStream("rerun_example_pinhole_kannala_brandt");
    rec.spawn().exit_on_failure();

    // `[k1, k2, k3, k4]` are the coefficients `D` of `cv2.fisheye.calibrate`.
    // For calibration files with 6 coefficients, pass the first 4.
    rec.log(
        "world/camera",
        rerun::Pinhole::from_focal_length_and_resolution(
            400.0f,
            {1280.0f, 800.0f}
        )
            .with_kannala_brandt({0.05f, -0.01f, 0.004f, -0.001f})
    );
    rec.log(
        "world/box",
        rerun::Boxes3D::from_centers_and_half_sizes(
            {{0.0f, 0.0f, 3.0f}},
            {{2.0f, 1.0f, 1.0f}}
        )
    );
}
