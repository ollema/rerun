//! Log a fisheye camera with Kannala-Brandt lens distortion, and a box.

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rec = rerun::RecordingStreamBuilder::new(
        "rerun_example_pinhole_kannala_brandt",
    )
    .spawn()?;

    // `[k1, k2, k3, k4]` are the coefficients `D` of `cv2.fisheye.calibrate`.
    // For calibration files with 6 coefficients, pass the first 4.
    rec.log(
        "world/camera",
        &rerun::Pinhole::from_focal_length_and_resolution(
            [400.0, 400.0],
            [1280.0, 800.0],
        )
        .with_kannala_brandt([0.05, -0.01, 0.004, -0.001]),
    )?;
    rec.log(
        "world/box",
        &rerun::Boxes3D::from_centers_and_half_sizes(
            [(0.0, 0.0, 3.0)],
            [(2.0, 1.0, 1.0)],
        ),
    )?;

    Ok(())
}
