use glam::DVec3;

/// Each bisection step halves the parameter interval, so 64 steps reach `f64` resolution on any segment.
const BOUNDARY_BISECTION_STEPS: usize = 64;

/// The incidence angle θ of a camera-space point, in radians, in `[0, π]`.
///
/// This is the angle between the optical axis (+Z) and the ray from the camera centre through the point.
/// Points behind the camera (Z < 0) have θ > 90°.
///
/// Returns `None` for the camera centre and for non-finite points.
pub fn incidence_angle(point_in_camera: DVec3) -> Option<f64> {
    if !point_in_camera.is_finite() || point_in_camera == DVec3::ZERO {
        return None;
    }
    Some(
        point_in_camera
            .x
            .hypot(point_in_camera.y)
            .atan2(point_in_camera.z),
    )
}

/// The point on the segment from `inside` to `outside` where the incidence angle crosses `theta_limit`.
///
/// `inside` should have an incidence angle of at most `theta_limit`, and `outside` one above it.
/// The crossing is found by bisection, and the returned point is always on the `inside` side of the limit,
/// so its incidence angle is at most `theta_limit` (if `inside` fulfills that).
/// Points without an incidence angle (the camera centre) count as outside.
pub fn boundary_crossing(inside: DVec3, outside: DVec3, theta_limit: f64) -> DVec3 {
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..BOUNDARY_BISECTION_STEPS {
        let mid = f64::midpoint(lo, hi);
        if incidence_angle(inside.lerp(outside, mid)).is_some_and(|theta| theta <= theta_limit) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    inside.lerp(outside, lo)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

    use super::*;

    #[test]
    fn incidence_angle_of_axes_and_centre() {
        assert_eq!(incidence_angle(DVec3::Z), Some(0.0));
        assert_eq!(incidence_angle(DVec3::NEG_Z), Some(PI));
        assert_eq!(incidence_angle(DVec3::X), Some(FRAC_PI_2));
        assert_eq!(incidence_angle(DVec3::NEG_Y), Some(FRAC_PI_2));
        assert_eq!(incidence_angle(DVec3::ZERO), None);
        assert_eq!(incidence_angle(DVec3::new(f64::NAN, 0.0, 1.0)), None);
        assert_eq!(incidence_angle(DVec3::new(0.0, f64::INFINITY, 1.0)), None);
    }

    #[test]
    fn boundary_crossing_hits_the_limit() {
        // A line at z = 1 from θ = 0 to θ = atan(3), crossing θ = 45° at x = 1.
        let crossing = boundary_crossing(
            DVec3::new(0.0, 0.0, 1.0),
            DVec3::new(3.0, 0.0, 1.0),
            FRAC_PI_4,
        );
        assert!((crossing.x - 1.0).abs() < 1e-12, "{crossing}");
        assert!(incidence_angle(crossing).is_some_and(|theta| theta <= FRAC_PI_4));
    }

    #[test]
    fn boundary_crossing_through_the_camera_centre() {
        // The segment passes through the origin at its midpoint, which counts as outside.
        let crossing = boundary_crossing(DVec3::new(0.0, 0.0, 1.0), DVec3::new(0.0, 0.0, -1.0), PI);
        assert!(crossing.z > 0.0 && crossing.z < 1e-12, "{crossing}");
    }
}
