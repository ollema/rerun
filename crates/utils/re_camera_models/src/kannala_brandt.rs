use std::f64::consts::PI;

use glam::{DVec2, DVec3};

use crate::incidence_angle;
use crate::polynomial::sign_changing_roots;

/// `θ_valid` never exceeds π minus this margin, so the ray warp stays finite for rays pointing almost straight back.
const VALID_THETA_MARGIN: f64 = 1e-3;

/// The view limit is computed from the image rectangle enlarged by this fraction of its size on each side,
/// so content just outside the image is still drawn when panning.
const VIEW_MARGIN_FRACTION: f64 = 0.5;

/// Newton converges in a handful of iterations; the bisection fallback needs about 55 to reach `f64` precision on `[0, π)`.
const MAX_INVERSION_ITERATIONS: usize = 100;

/// Returned by [`KannalaBrandt::new`] when a coefficient is NaN or infinite.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NonFiniteCoefficientsError(pub [f32; 4]);

impl std::fmt::Display for NonFiniteCoefficientsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self(coefficients) = self;
        write!(
            f,
            "Kannala-Brandt coefficients must be finite, got {coefficients:?}"
        )
    }
}

impl std::error::Error for NonFiniteCoefficientsError {}

/// The Kannala-Brandt camera model, also known as the `OpenCV` fisheye model.
///
/// A camera-space point (RDF) with incidence angle θ (see [`incidence_angle`]) and distance
/// `r = √(x² + y²)` from the optical axis is projected to the normalized image point
/// `θ_d · (x, y) / r`, where the distorted angle is
///
/// ```text
/// θ_d = θ · (1 + k1·θ² + k2·θ⁴ + k3·θ⁶ + k4·θ⁸)
/// ```
///
/// With all coefficients zero, this is the equidistant fisheye model `θ_d = θ`, not an ideal pinhole.
///
/// Unlike `OpenCV`, the model is evaluated with `θ = atan2(r, z)`, so it also covers points behind the camera
/// (θ > 90°), as seen by cameras with a field of view above 180°.
///
/// The model can only be inverted where `θ_d` increases with θ.
/// The *fold angle* is the first θ at which it stops increasing.
/// Beyond it, `OpenCV` would project points to mirrored pixels, so all projections and unprojections
/// here are limited to [`Self::valid_theta`], which is the fold angle or just below π.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KannalaBrandt {
    /// `[k1, k2, k3, k4]`.
    k: [f64; 4],

    fold_angle: Option<f64>,

    valid_theta: f64,

    /// `θ_d(valid_theta)`.
    max_theta_d: f64,
}

impl KannalaBrandt {
    /// Creates the model from its coefficients `[k1, k2, k3, k4]`, which must be finite.
    pub fn new(coefficients: [f32; 4]) -> Result<Self, NonFiniteCoefficientsError> {
        if !coefficients.iter().all(|c| c.is_finite()) {
            return Err(NonFiniteCoefficientsError(coefficients));
        }

        let k = coefficients.map(f64::from);
        let fold_angle = fold_angle(k);
        let max_valid_theta = PI - VALID_THETA_MARGIN;
        let valid_theta = fold_angle.map_or(max_valid_theta, |fold| fold.min(max_valid_theta));
        let mut model = Self {
            k,
            fold_angle,
            valid_theta,
            max_theta_d: 0.0,
        };
        model.max_theta_d = model.theta_d(valid_theta);
        Ok(model)
    }

    /// The distorted angle `θ_d = θ · (1 + k1·θ² + k2·θ⁴ + k3·θ⁶ + k4·θ⁸)` for an incidence angle θ, in radians.
    ///
    /// This is also the distance of the projected normalized image point from the principal point.
    #[inline]
    pub fn theta_d(&self, theta: f64) -> f64 {
        let [k1, k2, k3, k4] = self.k;
        let t2 = theta * theta;
        theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
    }

    /// `dθ_d/dθ = 1 + 3·k1·θ² + 5·k2·θ⁴ + 7·k3·θ⁶ + 9·k4·θ⁸`.
    #[inline]
    fn dtheta_d(&self, theta: f64) -> f64 {
        let [k1, k2, k3, k4] = self.k;
        let t2 = theta * theta;
        1.0 + t2 * (3.0 * k1 + t2 * (5.0 * k2 + t2 * (7.0 * k3 + t2 * 9.0 * k4)))
    }

    /// The first incidence angle in `(0, π)` at which `θ_d` stops increasing, in radians.
    ///
    /// `None` if `θ_d` increases on all of `(0, π)`.
    pub fn fold_angle(&self) -> Option<f64> {
        self.fold_angle
    }

    /// The largest incidence angle that is projected and unprojected, in radians.
    ///
    /// This is the fold angle, but at most `π − 0.001`.
    pub fn valid_theta(&self) -> f64 {
        self.valid_theta
    }

    /// The incidence angle beyond which content should not be drawn in a view of this camera, in radians.
    ///
    /// This is the angle that reaches the farthest corner of the image rectangle enlarged by 50 % on each side,
    /// but at most [`Self::valid_theta`].
    /// The margin lets the user pan a little beyond the image while keeping far-away content out.
    ///
    /// `focal_length` and `principal_point` are `(fx, fy)` and `(cx, cy)` of the intrinsic matrix K, in pixels.
    /// Without a `resolution` (in pixels), this is [`Self::valid_theta`].
    pub fn view_theta(
        &self,
        focal_length: DVec2,
        principal_point: DVec2,
        resolution: Option<DVec2>,
    ) -> f64 {
        let Some(resolution) = resolution else {
            return self.valid_theta;
        };

        let min_corner = -VIEW_MARGIN_FRACTION * resolution;
        let max_corner = resolution - min_corner;
        let to_min = ((min_corner - principal_point) / focal_length).abs();
        let to_max = ((max_corner - principal_point) / focal_length).abs();

        // The farthest corner is farthest along both axes; NaN intrinsics propagate and give `valid_theta`.
        let max_rho = to_min.max(to_max).length();
        self.theta_from_theta_d(max_rho)
            .map_or(self.valid_theta, |theta| theta.min(self.valid_theta))
    }

    /// Inverts `θ_d(θ)` on `[0, valid_theta]`, in radians.
    ///
    /// Returns `None` for negative or non-finite `theta_d`, and for `theta_d > θ_d(valid_theta)`,
    /// which no valid incidence angle reaches.
    pub fn theta_from_theta_d(&self, theta_d: f64) -> Option<f64> {
        if !(0.0..=self.max_theta_d).contains(&theta_d) {
            return None;
        }

        // θ_d is strictly increasing on [0, valid_theta], so [lo, hi] always brackets the root.
        // A Newton step is only taken if it stays in the bracket and at least halves the previous step.
        // Otherwise the iteration bisects: where θ_d bends strongly (near a fold), plain Newton can bounce
        // between both ends of the bracket without converging.
        let (mut lo, mut hi) = (0.0, self.valid_theta);
        let mut theta = theta_d.clamp(lo, hi);
        let mut last_step = hi - lo;
        for _ in 0..MAX_INVERSION_ITERATIONS {
            let error = self.theta_d(theta) - theta_d;
            if error == 0.0 {
                break;
            } else if error < 0.0 {
                lo = theta;
            } else {
                hi = theta;
            }

            let newton_step = error / self.dtheta_d(theta);
            let newton = theta - newton_step;
            let step = if lo <= newton && newton <= hi && 2.0 * newton_step.abs() <= last_step.abs()
            {
                newton_step
            } else {
                theta - f64::midpoint(lo, hi)
            };
            theta -= step;
            last_step = step;
            if step.abs() <= 2.0 * f64::EPSILON * theta.max(1.0) {
                break;
            }
        }
        Some(theta)
    }

    /// Projects a camera-space point (RDF) to normalized image coordinates `θ_d · (x, y) / r`.
    ///
    /// Returns `None` beyond [`Self::valid_theta`], for the camera centre and for non-finite points.
    pub fn project_normalized(&self, point_in_camera: DVec3) -> Option<DVec2> {
        self.project_normalized_within(point_in_camera, self.valid_theta)
    }

    /// Like [`Self::project_normalized`], but also returns `None` beyond `theta_limit`.
    fn project_normalized_within(&self, point_in_camera: DVec3, theta_limit: f64) -> Option<DVec2> {
        let theta = incidence_angle(point_in_camera)?;
        // `f64::min` ignores a NaN `theta_limit`.
        if theta > theta_limit.min(self.valid_theta) {
            return None;
        }

        let r = point_in_camera.x.hypot(point_in_camera.y);
        let scale = if r > 0.0 {
            self.theta_d(theta) / r
        } else {
            0.0
        };
        let normalized = point_in_camera.truncate() * scale;
        normalized.is_finite().then_some(normalized)
    }

    /// The unit camera-space ray (RDF) of a normalized image point.
    ///
    /// The ray points backwards (z < 0) for incidence angles above 90°.
    /// Returns `None` if no valid incidence angle reaches the point, i.e. beyond `θ_d(valid_theta)`,
    /// and for non-finite points.
    pub fn unproject_normalized(&self, normalized: DVec2) -> Option<DVec3> {
        let rho = normalized.length();
        let theta = self.theta_from_theta_d(rho)?;
        let scale = if rho > 0.0 { theta.sin() / rho } else { 0.0 };
        Some((normalized * scale).extend(theta.cos()))
    }

    /// The camera-space ray warp `W(P) = |P| · normalize(θ_d·x/r, θ_d·y/r, 1)`.
    ///
    /// An ideal pinhole camera with any intrinsic matrix K projects `W(P)` to the same pixel that this
    /// model projects `P` to with the same K.
    /// So drawing warped geometry with a pinhole camera draws it as seen by this camera.
    ///
    /// `W` keeps the distance `|P|`, so depth ordering is preserved,
    /// and `W(P).z > 0` for every warped point, including points behind the camera.
    ///
    /// Returns `None` beyond `theta_limit` or [`Self::valid_theta`], whichever is smaller,
    /// for the camera centre, for non-finite points, and for points so close to or far from the camera
    /// that their distance under- or overflows.
    pub fn warp_camera_point(&self, point_in_camera: DVec3, theta_limit: f64) -> Option<DVec3> {
        let normalized = self.project_normalized_within(point_in_camera, theta_limit)?;
        let direction = normalized.extend(1.0);
        let warped = direction * (point_in_camera.length() / direction.length());
        // `|P|` under- or overflows for extreme points.
        (warped.is_finite() && warped.z > 0.0).then_some(warped)
    }
}

/// The first angle in `(0, π)` at which `dθ_d/dθ` changes sign, see [`KannalaBrandt::fold_angle`].
fn fold_angle(k: [f64; 4]) -> Option<f64> {
    // dθ_d/dθ is a quartic in s = θ², and positive at s = 0,
    // so its first sign change in s is where θ_d starts to decrease.
    let [k1, k2, k3, k4] = k;
    let derivative_in_s = [1.0, 3.0 * k1, 5.0 * k2, 7.0 * k3, 9.0 * k4];
    sign_changing_roots(&derivative_in_s, 0.0, PI * PI)
        .first()
        .map(|s| s.sqrt())
}

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_PI_2;

    use super::*;

    const EQUIDISTANT: [f32; 4] = [0.0; 4];

    /// The test calibrations of `tests/python/kannala_brandt/calibrations.py`.
    const FRONT_WIDE: [f32; 4] = [-0.035, 0.040, -0.035, 0.010];
    const REAR_SIDE: [f32; 4] = [-0.020, -0.300, 0.800, -0.800];
    const SURROUND: [f32; 4] = [0.068, 0.002, 0.004, -0.0017];

    fn model(k: [f32; 4]) -> KannalaBrandt {
        KannalaBrandt::new(k).expect("finite coefficients")
    }

    fn direction(theta: f64, phi: f64) -> DVec3 {
        DVec3::new(
            theta.sin() * phi.cos(),
            theta.sin() * phi.sin(),
            theta.cos(),
        )
    }

    #[test]
    fn rejects_non_finite_coefficients() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(KannalaBrandt::new([0.1, bad, 0.0, 0.0]).is_err());
        }
    }

    #[test]
    fn fold_angle_matches_derivative_scan() {
        // Brute-force scan of dθ_d/dθ for its first sign change, with a step of 1e-7 rad.
        const STEP: f64 = 1e-7;
        for k in [EQUIDISTANT, FRONT_WIDE, REAR_SIDE, SURROUND] {
            let model = model(k);
            let scanned = (1..(PI / STEP) as u64)
                .map(|i| i as f64 * STEP)
                .find(|&theta| model.dtheta_d(theta) <= 0.0);
            match (model.fold_angle(), scanned) {
                (None, None) => {}
                (Some(fold), Some(scanned)) => {
                    assert!((fold - scanned).abs() <= STEP, "{k:?}: {fold} vs {scanned}");
                }
                (fold, scanned) => panic!("{k:?}: {fold:?} vs {scanned:?}"),
            }
        }
    }

    #[test]
    fn fold_and_valid_angles_of_the_test_calibrations() {
        let max_valid = PI - VALID_THETA_MARGIN;
        assert_eq!(model(FRONT_WIDE).fold_angle(), None);
        assert_eq!(model(FRONT_WIDE).valid_theta(), max_valid);

        let rear_side = model(REAR_SIDE);
        assert!((rear_side.valid_theta().to_degrees() - 50.7825).abs() < 1e-4);
        assert_eq!(rear_side.fold_angle(), Some(rear_side.valid_theta()));

        let surround = model(SURROUND);
        assert!((surround.valid_theta().to_degrees() - 113.6249).abs() < 1e-4);
    }

    #[test]
    fn equidistant_closed_form() {
        let model = model(EQUIDISTANT);
        assert_eq!(model.fold_angle(), None);
        assert_eq!(model.valid_theta(), PI - VALID_THETA_MARGIN);

        for (theta, phi) in [
            (0.3, 0.0),
            (1.0, 2.0),
            (FRAC_PI_2, -1.0),
            (2.5, 0.7),
            (3.1, 4.0),
        ] {
            let point = 2.0 * direction(theta, phi);
            let expected = theta * DVec2::new(phi.cos(), phi.sin());
            let projected = model.project_normalized(point).expect("valid");
            assert!(
                projected.distance(expected) < 1e-12,
                "{projected} vs {expected}"
            );

            let ray = model.unproject_normalized(expected).expect("valid");
            assert!(ray.distance(direction(theta, phi)) < 1e-12, "{ray}");
        }
    }

    #[test]
    fn theta_from_theta_d_dense_scan() {
        // Dense enough to hit narrow bands where an unguarded Newton iteration bounces without converging
        // (around θ = 94.807° for surround).
        const NUM_SAMPLES: usize = 2_000_000;
        for k in [EQUIDISTANT, FRONT_WIDE, REAR_SIDE, SURROUND] {
            let model = model(k);
            let max_theta = model.valid_theta() - 1e-3;
            for i in 0..=NUM_SAMPLES {
                let theta = max_theta * i as f64 / NUM_SAMPLES as f64;
                let inverse = model
                    .theta_from_theta_d(model.theta_d(theta))
                    .expect("valid");
                assert!(
                    (inverse - theta).abs() < 1e-12,
                    "{k:?}: {theta} → {inverse}"
                );
            }
        }
    }

    #[test]
    fn near_the_optical_axis() {
        for k in [EQUIDISTANT, FRONT_WIDE, REAR_SIDE, SURROUND] {
            let model = model(k);
            assert_eq!(model.project_normalized(DVec3::Z), Some(DVec2::ZERO));
            assert_eq!(model.unproject_normalized(DVec2::ZERO), Some(DVec3::Z));
            assert_eq!(
                model.warp_camera_point(3.0 * DVec3::Z, PI),
                Some(3.0 * DVec3::Z)
            );

            // θ_d ≈ θ ≈ r / z for r → 0.
            let projected = model
                .project_normalized(DVec3::new(1e-12, -2e-12, 1.0))
                .expect("valid");
            assert!(
                projected.distance(DVec2::new(1e-12, -2e-12)) < 1e-24,
                "{projected}"
            );

            let ray = model
                .unproject_normalized(DVec2::new(0.0, 1e-12))
                .expect("valid");
            assert!(ray.distance(DVec3::new(0.0, 1e-12, 1.0)) < 1e-15, "{ray}");
        }
    }

    #[test]
    fn near_straight_back() {
        let model = model(EQUIDISTANT);
        assert_eq!(model.project_normalized(DVec3::NEG_Z), None);
        assert_eq!(model.warp_camera_point(DVec3::NEG_Z, PI), None);

        let theta = model.valid_theta() - 1e-6;
        let point = direction(theta, 0.5);
        let warped = model.warp_camera_point(point, PI).expect("valid");
        assert!(warped.z > 0.0, "{warped}");
        assert!((warped.length() - 1.0).abs() < 1e-12, "{warped}");
        assert!(
            model
                .project_normalized(direction(model.valid_theta() + 1e-6, 0.5))
                .is_none()
        );
    }

    #[test]
    fn invalid_inputs() {
        let model = model(SURROUND);
        for point in [
            DVec3::ZERO,
            DVec3::new(f64::NAN, 0.0, 1.0),
            DVec3::new(0.0, 0.0, f64::INFINITY),
        ] {
            assert_eq!(model.project_normalized(point), None);
            assert_eq!(model.warp_camera_point(point, PI), None);
        }
        for normalized in [DVec2::new(f64::NAN, 0.0), DVec2::new(f64::INFINITY, 0.0)] {
            assert_eq!(model.unproject_normalized(normalized), None);
        }
        for theta_d in [
            -1e-9,
            f64::NAN,
            f64::INFINITY,
            model.max_theta_d * (1.0 + 1e-9),
        ] {
            assert_eq!(model.theta_from_theta_d(theta_d), None);
        }
        // θ_d is flat at the fold, so the inverse is only accurate to about √ε there.
        let theta = model.theta_from_theta_d(model.max_theta_d).expect("valid");
        assert!((theta - model.valid_theta()).abs() < 1e-6, "{theta}");
    }

    #[test]
    fn warp_respects_the_limit() {
        let model = model(FRONT_WIDE);
        assert!(model.warp_camera_point(direction(0.99, 0.0), 1.0).is_some());
        assert!(model.warp_camera_point(direction(1.01, 0.0), 1.0).is_none());
    }

    #[test]
    fn view_theta_without_and_with_resolution() {
        let model = model(FRONT_WIDE);
        let focal_length = DVec2::splat(938.0);
        let principal_point = DVec2::new(962.0, 116.0);
        assert_eq!(
            model.view_theta(focal_length, principal_point, None),
            model.valid_theta()
        );

        // From the enlarged corner (-962, 456), the farthest from the principal point.
        let view_theta = model.view_theta(
            focal_length,
            principal_point,
            Some(DVec2::new(1924.0, 304.0)),
        );
        let max_rho = DVec2::new(1924.0 / 938.0, 340.0 / 938.0).length();
        assert!((model.theta_d(view_theta) - max_rho).abs() < 1e-12);

        let nan = DVec2::splat(f64::NAN);
        assert_eq!(
            model.view_theta(nan, principal_point, Some(DVec2::ONE)),
            model.valid_theta()
        );
    }
}
