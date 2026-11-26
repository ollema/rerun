// This is a Rerun type definition for the SDK, not executable code.
// It is parsed by `re_types_builder` to generate the Rust, Python and C++ bindings.

/// Kannala-Brandt lens distortion coefficients `[k1, k2, k3, k4]`, also known as the OpenCV fisheye model.
///
/// The model maps the angle θ between a ray and the optical axis to the distorted angle
/// `θ_d = θ · (1 + k1·θ² + k2·θ⁴ + k3·θ⁶ + k4·θ⁸)`.
/// A point in camera space at distance `r` from the optical axis is projected to the normalized
/// image coordinates `θ_d · (x, y) / r`, which the intrinsic matrix K then maps to pixels.
///
/// All coefficients zero is the equidistant fisheye model `θ_d = θ`, not an ideal pinhole camera.
#[rerun::rerun_type]
#[rerun(state = "unstable")]
#[rust(derive(Copy, PartialEq, Default))]
#[rust(repr = "transparent")]
pub struct KannalaBrandtCoefficients {
    /// The coefficients `[k1, k2, k3, k4]`.
    pub coefficients: rerun::encodings::Vec4D,
}
