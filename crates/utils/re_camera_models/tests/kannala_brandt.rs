//! Tests of the Kannala-Brandt model against the float64 `NumPy` reference in `tests/python/kannala_brandt/`,
//! plus randomized round-trip and robustness checks on the same calibrations.

use std::f64::consts::PI;

use glam::{DVec2, DVec3};
use re_camera_models::{KannalaBrandt, boundary_crossing, incidence_angle};

/// Regenerate with `pixi run uvpy -m tests.python.kannala_brandt.export_vectors`.
const REFERENCE_VECTORS_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../tests/python/kannala_brandt/kb_reference_vectors.json"
);

/// Required by the plan: projections agree with the reference to well below a pixel.
const MAX_PIXEL_ERROR: f64 = 1e-6;

/// Both implementations converge to `f64` precision, so angles agree to far better than this.
const MAX_ANGLE_ERROR: f64 = 1e-9;

#[derive(serde::Deserialize)]
struct ReferenceVectors {
    format_version: u32,
    calibrations: Vec<Calibration>,
}

#[derive(serde::Deserialize)]
struct Calibration {
    name: String,
    width: f64,
    height: f64,
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    k: [f64; 4],
    fold_angle: Option<f64>,
    valid_theta: f64,
    view_theta: f64,
    projection: Vec<ProjectionCase>,
    unprojection: Vec<UnprojectionCase>,
}

#[derive(serde::Deserialize)]
struct ProjectionCase {
    point: [f64; 3],
    pixel: Option<[f64; 2]>,
}

#[derive(serde::Deserialize)]
struct UnprojectionCase {
    pixel: [f64; 2],
    ray: Option<[f64; 3]>,
}

impl Calibration {
    fn model(&self) -> KannalaBrandt {
        // The reference stores the coefficients rounded to f32, like Rerun does.
        let k = self.k.map(|k| k as f32);
        assert_eq!(
            k.map(f64::from),
            self.k,
            "{}: coefficients are not f32",
            self.name
        );
        KannalaBrandt::new(k).expect("finite coefficients")
    }

    fn focal_length(&self) -> DVec2 {
        DVec2::new(self.fx, self.fy)
    }

    fn principal_point(&self) -> DVec2 {
        DVec2::new(self.cx, self.cy)
    }

    fn resolution(&self) -> DVec2 {
        DVec2::new(self.width, self.height)
    }

    fn pixel_from_normalized(&self, normalized: DVec2) -> DVec2 {
        self.focal_length() * normalized + self.principal_point()
    }

    fn normalized_from_pixel(&self, pixel: DVec2) -> DVec2 {
        (pixel - self.principal_point()) / self.focal_length()
    }

    /// The pixel of a camera-space point under an ideal pinhole camera with the same intrinsics.
    fn pinhole_pixel(&self, point_in_camera: DVec3) -> DVec2 {
        self.pixel_from_normalized(point_in_camera.truncate() / point_in_camera.z)
    }
}

fn reference_vectors() -> ReferenceVectors {
    let json = std::fs::read_to_string(REFERENCE_VECTORS_PATH).unwrap_or_else(|err| {
        panic!("Failed to read reference vectors: {err}\nFile path: {REFERENCE_VECTORS_PATH}")
    });
    let vectors: ReferenceVectors = serde_json::from_str(&json).expect("valid reference vectors");
    assert_eq!(vectors.format_version, 1);
    vectors
}

fn calibration(name: &str) -> Calibration {
    reference_vectors()
        .calibrations
        .into_iter()
        .find(|calibration| calibration.name == name)
        .unwrap_or_else(|| panic!("No reference calibration named {name}"))
}

/// The angle between two vectors, accurate also for tiny angles (unlike `acos` of the dot product).
fn angle_between(a: DVec3, b: DVec3) -> f64 {
    a.cross(b).length().atan2(a.dot(b))
}

/// Whether a point lies exactly on the valid angle, up to rounding, so it may or may not be projected.
fn lies_on_valid_theta(model: &KannalaBrandt, point_in_camera: DVec3) -> bool {
    incidence_angle(point_in_camera)
        .is_some_and(|theta| (theta - model.valid_theta()).abs() < 1e-12)
}

fn direction(theta: f64, phi: f64) -> DVec3 {
    DVec3::new(
        theta.sin() * phi.cos(),
        theta.sin() * phi.sin(),
        theta.cos(),
    )
}

/// A small deterministic random number generator (`SplitMix64`).
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[lo, hi)`.
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Mostly ordinary values, but also zeros, extreme magnitudes and non-finite values.
    fn wild(&mut self) -> f64 {
        match self.next_u64() % 16 {
            0 => 0.0,
            1 => f64::NAN,
            2 => f64::INFINITY,
            3 => f64::NEG_INFINITY,
            4 => self.uniform(-1.0, 1.0) * 1e-300,
            5 => self.uniform(-1.0, 1.0) * 1e300,
            6 => self.uniform(-1.0, 1.0) * 1e-12,
            7 => f64::MIN_POSITIVE,
            _ => self.uniform(-100.0, 100.0),
        }
    }
}

#[test]
fn reference_vectors_cover_all_calibrations() {
    let vectors = reference_vectors();
    let names: Vec<_> = vectors
        .calibrations
        .iter()
        .map(|c| c.name.as_str())
        .collect();
    assert_eq!(names, ["front_wide", "rear_side", "surround"]);

    let num_cases: usize = vectors
        .calibrations
        .iter()
        .map(|c| c.projection.len() + c.unprojection.len())
        .sum();
    assert!(num_cases >= 1500, "{num_cases}");

    for calibration in &vectors.calibrations {
        assert!(
            calibration
                .projection
                .iter()
                .any(|case| case.pixel.is_none())
        );
        assert!(
            calibration
                .projection
                .iter()
                .any(|case| case.pixel.is_some())
        );
        assert!(
            calibration
                .unprojection
                .iter()
                .any(|case| case.ray.is_some())
        );
    }
}

#[test]
fn angles_match_reference() {
    for calibration in reference_vectors().calibrations {
        let name = &calibration.name;
        let model = calibration.model();

        match (model.fold_angle(), calibration.fold_angle) {
            (None, None) => {}
            (Some(actual), Some(expected)) => {
                assert!(
                    (actual - expected).abs() < MAX_ANGLE_ERROR,
                    "{name}: {actual} vs {expected}"
                );
            }
            (actual, expected) => panic!("{name}: fold angle {actual:?} vs {expected:?}"),
        }

        let valid_theta = model.valid_theta();
        assert!(
            (valid_theta - calibration.valid_theta).abs() < MAX_ANGLE_ERROR,
            "{name}: {valid_theta} vs {}",
            calibration.valid_theta
        );

        let view_theta = model.view_theta(
            calibration.focal_length(),
            calibration.principal_point(),
            Some(calibration.resolution()),
        );
        assert!(
            (view_theta - calibration.view_theta).abs() < MAX_ANGLE_ERROR,
            "{name}: {view_theta} vs {}",
            calibration.view_theta
        );
    }
}

#[test]
fn projection_matches_reference() {
    for calibration in reference_vectors().calibrations {
        let name = &calibration.name;
        let model = calibration.model();
        let mut max_error = 0.0_f64;

        for case in &calibration.projection {
            let point = DVec3::from_array(case.point);
            let actual = model
                .project_normalized(point)
                .map(|normalized| calibration.pixel_from_normalized(normalized));
            match (actual, case.pixel) {
                (None, None) => {}
                (Some(actual), Some(expected)) => {
                    let error = actual.distance(DVec2::from_array(expected));
                    max_error = max_error.max(error);
                    assert!(
                        error < MAX_PIXEL_ERROR,
                        "{name}: {point} → {actual} vs {expected:?}"
                    );
                }
                _ if lies_on_valid_theta(&model, point) => {}
                (actual, expected) => panic!("{name}: {point} → {actual:?} vs {expected:?}"),
            }
        }
        println!("{name}: max projection error {max_error:e} px");
    }
}

#[test]
fn warp_matches_reference() {
    for calibration in reference_vectors().calibrations {
        let name = &calibration.name;
        let model = calibration.model();
        let mut max_error = 0.0_f64;

        for case in &calibration.projection {
            let point = DVec3::from_array(case.point);
            let warped = model.warp_camera_point(point, PI);
            match (warped, case.pixel) {
                (None, None) => {}
                (Some(warped), Some(expected)) => {
                    assert!(warped.z > 0.0, "{name}: {point} → {warped}");
                    assert!(
                        (warped.length() - point.length()).abs() <= 1e-12 * point.length(),
                        "{name}: {point} → {warped}"
                    );

                    let pinhole_pixel = calibration.pinhole_pixel(warped);
                    let error = pinhole_pixel.distance(DVec2::from_array(expected));
                    assert!(
                        error < MAX_PIXEL_ERROR,
                        "{name}: {point} → {pinhole_pixel} vs {expected:?}"
                    );

                    // The warp identity, against our own projection.
                    let projected =
                        calibration.pixel_from_normalized(model.project_normalized(point).unwrap());
                    let identity_error = pinhole_pixel.distance(projected);
                    max_error = max_error.max(identity_error);
                    assert!(
                        identity_error < 1e-9,
                        "{name}: {point} → {pinhole_pixel} vs {projected}"
                    );
                }
                _ if lies_on_valid_theta(&model, point) => {}
                (warped, expected) => panic!("{name}: {point} → {warped:?} vs {expected:?}"),
            }
        }
        println!("{name}: max warp identity error {max_error:e} px");
    }
}

#[test]
fn unprojection_matches_reference() {
    for calibration in reference_vectors().calibrations {
        let name = &calibration.name;
        let model = calibration.model();
        let mut max_angle_error = 0.0_f64;
        let mut max_pixel_error = 0.0_f64;

        for case in &calibration.unprojection {
            let pixel = DVec2::from_array(case.pixel);
            let ray = model.unproject_normalized(calibration.normalized_from_pixel(pixel));
            match (ray, case.ray) {
                (None, None) => {}
                (Some(ray), Some(expected)) => {
                    assert!(
                        (ray.length() - 1.0).abs() < 1e-12,
                        "{name}: {pixel} → {ray}"
                    );

                    let angle_error = angle_between(ray, DVec3::from_array(expected));
                    max_angle_error = max_angle_error.max(angle_error);
                    assert!(
                        angle_error < MAX_ANGLE_ERROR,
                        "{name}: {pixel} → {ray} vs {expected:?}"
                    );

                    // Recomputing θ from the ray can exceed θ_valid by rounding, so apply θ_d directly.
                    let r = ray.truncate().length();
                    if r > 0.0 {
                        let theta = incidence_angle(ray).unwrap();
                        let reprojected = calibration
                            .pixel_from_normalized(model.theta_d(theta) / r * ray.truncate());
                        let pixel_error = reprojected.distance(pixel);
                        max_pixel_error = max_pixel_error.max(pixel_error);
                        assert!(
                            pixel_error < MAX_PIXEL_ERROR,
                            "{name}: {pixel} → {reprojected}"
                        );
                    }
                }
                (ray, expected) => panic!("{name}: {pixel} → {ray:?} vs {expected:?}"),
            }
        }
        println!("{name}: max unprojection error {max_angle_error:e} rad, {max_pixel_error:e} px");
    }
}

#[test]
fn random_round_trips() {
    const NUM_ROUND_TRIPS: usize = 10_000;

    let mut rng = Rng(42);
    for calibration in reference_vectors().calibrations {
        let name = &calibration.name;
        let model = calibration.model();
        let max_theta = model.valid_theta() - 1e-3;
        let mut max_error = 0.0_f64;

        for _ in 0..NUM_ROUND_TRIPS {
            let theta = rng.uniform(0.0, max_theta);
            let phi = rng.uniform(0.0, 2.0 * PI);
            let distance = rng.uniform(0.1_f64.ln(), 100.0_f64.ln()).exp();
            let point = distance * direction(theta, phi);

            let normalized = model.project_normalized(point).unwrap();
            let ray = model.unproject_normalized(normalized).unwrap();
            let error = angle_between(ray, point);
            max_error = max_error.max(error);
            assert!(
                error < MAX_ANGLE_ERROR,
                "{name}: θ = {theta}: {point} → {ray}"
            );
        }
        println!("{name}: max round-trip error {max_error:e} rad");
    }
}

#[test]
fn never_nan() {
    const NUM_INPUTS: usize = 100_000;

    let mut rng = Rng(7);
    for calibration in reference_vectors().calibrations {
        let name = &calibration.name;
        let model = calibration.model();

        for _ in 0..NUM_INPUTS {
            let point = DVec3::new(rng.wild(), rng.wild(), rng.wild());
            if let Some(normalized) = model.project_normalized(point) {
                assert!(normalized.is_finite(), "{name}: {point} → {normalized}");
            }

            let theta_limit = match rng.next_u64() % 4 {
                0 => f64::NAN,
                1 => rng.uniform(-1.0, 0.0),
                _ => rng.uniform(0.0, 4.0),
            };
            if let Some(warped) = model.warp_camera_point(point, theta_limit) {
                assert!(
                    warped.is_finite() && warped.z > 0.0,
                    "{name}: {point} → {warped}"
                );
            }

            // Pixels mostly over the image enlarged by 50 % on each side, which includes pixels without a ray.
            let pixel = if rng.next_u64().is_multiple_of(4) {
                DVec2::new(rng.wild(), rng.wild())
            } else {
                DVec2::new(
                    rng.uniform(-0.5 * calibration.width, 1.5 * calibration.width),
                    rng.uniform(-0.5 * calibration.height, 1.5 * calibration.height),
                )
            };
            if let Some(ray) = model.unproject_normalized(calibration.normalized_from_pixel(pixel))
            {
                assert!(
                    ray.is_finite() && (ray.length() - 1.0).abs() < 1e-12,
                    "{name}: {pixel} → {ray}"
                );
            }

            if let Some(theta) = model.theta_from_theta_d(rng.wild().abs()) {
                assert!(
                    (0.0..=model.valid_theta()).contains(&theta),
                    "{name}: {theta}"
                );
            }

            let view_theta = model.view_theta(
                DVec2::new(rng.wild(), rng.wild()),
                DVec2::new(rng.wild(), rng.wild()),
                Some(DVec2::new(rng.wild(), rng.wild())),
            );
            assert!(
                (0.0..=model.valid_theta()).contains(&view_theta),
                "{name}: {view_theta}"
            );
        }
    }
}

#[test]
fn rear_side_line_is_clipped_at_the_fold() {
    let calibration = calibration("rear_side");
    let model = calibration.model();
    let fold = model.fold_angle().unwrap();
    assert!((fold.to_degrees() - 50.7825).abs() < 1e-4);

    // A straight line from θ = 30° to θ = 80°, 5 m from the camera.
    let inside = 5.0 * direction(30_f64.to_radians(), 0.2);
    let outside = 5.0 * direction(80_f64.to_radians(), 0.2);
    let crossing = boundary_crossing(inside, outside, model.valid_theta());
    let theta = incidence_angle(crossing).unwrap();
    assert!(theta <= model.valid_theta());
    assert!(
        (theta - fold).abs().to_degrees() < 0.01,
        "{}",
        theta.to_degrees()
    );
    assert!(
        model
            .warp_camera_point(crossing, model.valid_theta())
            .is_some()
    );

    // Between the fold and 90°, OpenCV would mirror points into the image; here they are rejected.
    for theta_degrees in [51.0, 60.0, 75.0, 90.0] {
        let point = direction(f64::to_radians(theta_degrees), 0.2);
        assert_eq!(
            model.project_normalized(point),
            None,
            "θ = {theta_degrees}°"
        );
        assert_eq!(
            model.warp_camera_point(point, PI),
            None,
            "θ = {theta_degrees}°"
        );
    }
}

#[test]
fn rear_side_corner_pixels_round_trip() {
    let calibration = calibration("rear_side");
    let model = calibration.model();
    for pixel in [
        DVec2::ZERO,
        DVec2::new(calibration.width, 0.0),
        DVec2::new(0.0, calibration.height),
        calibration.resolution(),
    ] {
        let ray = model
            .unproject_normalized(calibration.normalized_from_pixel(pixel))
            .unwrap();
        let theta = incidence_angle(ray).unwrap().to_degrees();
        assert!(30.0 < theta && theta < 40.0, "{pixel}: θ = {theta}°");

        let reprojected = calibration.pixel_from_normalized(model.project_normalized(ray).unwrap());
        assert!(
            reprojected.distance(pixel) < MAX_PIXEL_ERROR,
            "{pixel} → {reprojected}"
        );
    }
}

#[test]
fn surround_behind_the_camera() {
    let calibration = calibration("surround");
    let model = calibration.model();
    assert!((model.valid_theta().to_degrees() - 113.6249).abs() < 1e-4);

    // Points behind the camera (Z < 0) up to the fold are projected, and warped in front of the virtual camera.
    for theta_degrees in [91.0, 100.0, 113.0] {
        let point = 2.0 * direction(f64::to_radians(theta_degrees), 1.0);
        assert!(point.z < 0.0);
        let normalized = model.project_normalized(point).unwrap();
        let warped = model.warp_camera_point(point, PI).unwrap();
        assert!(warped.z > 0.0);
        let error = calibration
            .pinhole_pixel(warped)
            .distance(calibration.pixel_from_normalized(normalized));
        assert!(error < 1e-9, "θ = {theta_degrees}°: {error}");
    }
    assert_eq!(
        model.project_normalized(direction(114_f64.to_radians(), 1.0)),
        None
    );

    // The image corners are beyond the fold, so they have no ray.
    for pixel in [
        DVec2::ZERO,
        DVec2::new(calibration.width, 0.0),
        DVec2::new(0.0, calibration.height),
        calibration.resolution(),
    ] {
        assert_eq!(
            model.unproject_normalized(calibration.normalized_from_pixel(pixel)),
            None
        );
    }
}
