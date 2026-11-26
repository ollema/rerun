//! Drawing 3D content into the 2D view of a Kannala-Brandt (`OpenCV` fisheye) camera.
//!
//! The 2D view of a pinhole camera draws 3D content with a virtual pinhole camera.
//! A Kannala-Brandt camera is drawn the same way, but every vertex is first moved along its ray with the
//! camera-space warp of [`KannalaBrandt::warp_camera_point`], so the pinhole projection of the moved vertex
//! lands on the Kannala-Brandt pixel of the original one.

use glam::{DAffine3, DVec2, DVec3, Vec3};
use re_camera_models::KannalaBrandt;

/// The warp of 3D content into the 2D view of a Kannala-Brandt camera.
///
/// Positions are in the view's target space, i.e. the 2D space of the camera's image plane,
/// where 3D content is placed by the view's transform into the camera's pinhole space.
#[derive(Debug)]
pub struct CameraWarp {
    model: KannalaBrandt,

    /// Maps the camera's RDF space to the view's target space.
    view_from_camera: DAffine3,

    /// Inverse of [`Self::view_from_camera`].
    camera_from_view: DAffine3,

    /// Content beyond this incidence angle is not drawn, see [`KannalaBrandt::view_theta`].
    theta_view: f64,
}

impl CameraWarp {
    /// Creates the warp for a Kannala-Brandt camera.
    ///
    /// * `view_from_camera` maps the camera's RDF space to the view's target space.
    /// * `focal_length` and `principal_point` are `(fx, fy)` and `(cx, cy)` in pixels.
    /// * `resolution` is the image size in pixels, if known.
    ///
    /// Returns `None` if the transform or the intrinsics are degenerate.
    pub fn new(
        model: KannalaBrandt,
        view_from_camera: DAffine3,
        focal_length: DVec2,
        principal_point: DVec2,
        resolution: Option<DVec2>,
    ) -> Option<Self> {
        let camera_from_view = view_from_camera.inverse();
        if !view_from_camera.is_finite()
            || !camera_from_view.is_finite()
            || !focal_length.is_finite()
            || focal_length.min_element() <= 0.0
        {
            return None;
        }

        Some(Self {
            model,
            view_from_camera,
            camera_from_view,
            theta_view: model.view_theta(focal_length, principal_point, resolution),
        })
    }

    /// Creates the warp for the 2D view of a pinhole camera, if the camera has a Kannala-Brandt lens.
    ///
    /// `view_from_image_plane` maps the camera's image plane (in pixels) to the view's target space.
    pub fn from_pinhole(
        pinhole: &re_tf::ResolvedPinholeProjection,
        view_from_image_plane: DAffine3,
    ) -> Option<Self> {
        let coefficients = pinhole.kannala_brandt?;
        let model = KannalaBrandt::new(coefficients.0.0).ok()?;

        let image_plane_from_camera =
            re_tf::camera_rdf_from_image_plane(pinhole, re_tf::IMAGE_PLANE_DISTANCE_FOR_3D_IN_2D)
                .inverse();

        let image_from_camera = pinhole.image_from_camera;
        let focal_length = image_from_camera.focal_length_in_pixels();
        let principal_point = image_from_camera.principal_point();
        Self::new(
            model,
            view_from_image_plane * image_plane_from_camera,
            glam::dvec2(focal_length.x() as f64, focal_length.y() as f64),
            glam::dvec2(principal_point.x as f64, principal_point.y as f64),
            pinhole
                .resolution
                .map(|resolution| glam::dvec2(resolution.x() as f64, resolution.y() as f64)),
        )
    }

    /// Incidence angle in radians beyond which content is not drawn.
    #[inline]
    pub fn theta_view(&self) -> f64 {
        self.theta_view
    }

    /// Warps a single point of the view's target space.
    ///
    /// Returns `None` for points beyond [`Self::theta_view`] and for the camera centre.
    pub fn warp_point(&self, point_in_view: Vec3) -> Option<Vec3> {
        self.warp_camera_point(
            self.camera_from_view
                .transform_point3(point_in_view.as_dvec3()),
        )
    }

    fn warp_camera_point(&self, point_in_camera: DVec3) -> Option<Vec3> {
        let warped = self
            .model
            .warp_camera_point(point_in_camera, self.theta_view)?;
        Some(self.view_from_camera.transform_point3(warped).as_vec3())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Calibrations from `tests/python/kannala_brandt/calibrations.py`.
    struct Calibration {
        k: [f32; 4],
        focal_length: f64,
        principal_point: DVec2,
        resolution: DVec2,
    }

    const FRONT_WIDE: Calibration = Calibration {
        k: [-0.035, 0.040, -0.035, 0.010],
        focal_length: 938.0,
        principal_point: DVec2::new(962.0, 116.0),
        resolution: DVec2::new(1924.0, 304.0),
    };

    const REAR_SIDE: Calibration = Calibration {
        k: [-0.020, -0.300, 0.800, -0.800],
        focal_length: 800.0,
        principal_point: DVec2::new(485.0, 147.0),
        resolution: DVec2::new(962.0, 288.0),
    };

    fn model(calibration: &Calibration) -> KannalaBrandt {
        KannalaBrandt::new(calibration.k).expect("finite coefficients")
    }

    /// A warp whose view space is the camera's RDF space.
    fn warp(calibration: &Calibration, resolution: Option<DVec2>) -> CameraWarp {
        CameraWarp::new(
            model(calibration),
            DAffine3::IDENTITY,
            DVec2::splat(calibration.focal_length),
            calibration.principal_point,
            resolution,
        )
        .expect("valid warp")
    }

    fn direction(theta_degrees: f64, azimuth_degrees: f64) -> Vec3 {
        let (theta, azimuth) = (theta_degrees.to_radians(), azimuth_degrees.to_radians());
        DVec3::new(
            theta.sin() * azimuth.cos(),
            theta.sin() * azimuth.sin(),
            theta.cos(),
        )
        .as_vec3()
    }

    #[test]
    fn content_beyond_the_view_limit_has_no_vertices() {
        let calibration = &REAR_SIDE;
        let warp = warp(calibration, None);

        assert!(warp.warp_point(direction(60.0, 45.0)).is_none());
        assert!(warp.warp_point(direction(170.0, 45.0)).is_none());
        assert!(warp.warp_point(Vec3::ZERO).is_none());
        assert!(warp.warp_point(direction(40.0, 45.0)).is_some());
    }

    #[test]
    fn warped_points_land_on_kannala_brandt_pixels() {
        let calibration = &FRONT_WIDE;
        let model = model(calibration);
        // A non-trivial view transform, as for a 2D view whose image plane is placed in camera space.
        let view_from_camera = DAffine3::from_scale_rotation_translation(
            DVec3::new(2.0, 2.0, 3.0),
            glam::DQuat::IDENTITY,
            DVec3::new(10.0, -5.0, 0.0),
        );
        let warp = CameraWarp::new(
            model,
            view_from_camera,
            DVec2::splat(calibration.focal_length),
            calibration.principal_point,
            Some(calibration.resolution),
        )
        .expect("valid warp");

        let point_in_camera = 3.0 * direction(55.0, 30.0);
        let point_in_view = view_from_camera
            .transform_point3(point_in_camera.as_dvec3())
            .as_vec3();
        let warped = view_from_camera
            .inverse()
            .transform_point3(warp.warp_point(point_in_view).expect("visible").as_dvec3());
        let expected = model
            .project_normalized(point_in_camera.as_dvec3())
            .expect("visible");
        assert!((warped.truncate() / warped.z - expected).length() < 1e-5);
        assert!((warped.length() - point_in_camera.as_dvec3().length()).abs() < 1e-5);
    }
}
