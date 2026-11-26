use re_camera_models::KannalaBrandt;

/// A pinhole camera model.
///
/// Corresponds roughly to the [`re_sdk_types::archetypes::Pinhole`] archetype, but uses render-friendly types.
#[derive(Clone, Copy, Debug, PartialEq, re_byte_size::SizeBytes)]
pub struct Pinhole {
    pub image_from_camera: glam::Mat3,
    pub resolution: glam::Vec2,

    /// Lens model of a Kannala-Brandt (`OpenCV` fisheye) camera, `None` for an ideal pinhole camera.
    #[size_bytes(ignore)] // Only plain numbers, nothing on the heap.
    pub kannala_brandt: Option<KannalaBrandt>,
}

impl Pinhole {
    /// The camera of a resolved pinhole projection, with the given resolution.
    pub fn from_resolved(
        pinhole: &re_tf::ResolvedPinholeProjection,
        resolution: glam::Vec2,
    ) -> Self {
        Self {
            image_from_camera: pinhole.image_from_camera.0.into(),
            resolution,
            // `re_tf` already dropped non-finite coefficients.
            kannala_brandt: pinhole
                .kannala_brandt
                .and_then(|coefficients| KannalaBrandt::new(coefficients.0.0).ok()),
        }
    }

    /// Width/height ratio of the camera sensor.
    #[inline]
    pub fn aspect_ratio(&self) -> f32 {
        self.resolution.x / self.resolution.y
    }

    /// Principal point of the pinhole camera,
    /// i.e. the intersection of the optical axis and the image plane.
    ///
    /// [see definition of intrinsic matrix](https://en.wikipedia.org/wiki/Camera_resectioning#Intrinsic_parameters)
    #[inline]
    pub fn principal_point(&self) -> glam::Vec2 {
        glam::vec2(
            self.image_from_camera.col(2)[0],
            self.image_from_camera.col(2)[1],
        )
    }

    /// X & Y focal length in pixels.
    ///
    /// [see definition of intrinsic matrix](https://en.wikipedia.org/wiki/Camera_resectioning#Intrinsic_parameters)
    #[inline]
    pub fn focal_length_in_pixels(&self) -> glam::Vec2 {
        glam::vec2(
            self.image_from_camera.col(0)[0],
            self.image_from_camera.col(1)[1],
        )
    }

    /// Field of View on the Y axis, i.e. the angle between top and bottom (in radians).
    #[inline]
    pub fn fov_y(&self) -> f32 {
        2.0 * (0.5 * self.resolution[1] / self.image_from_camera.col(1)[1]).atan()
    }

    /// The pinhole sensor rectangle: [0, 0] - [width, height],
    /// ignoring principal point.
    #[inline]
    pub fn resolution_rect(&self) -> egui::Rect {
        egui::Rect::from_min_max(
            egui::Pos2::ZERO,
            egui::pos2(self.resolution.x, self.resolution.y),
        )
    }

    /// Projects camera-space coordinates (RDF) into pixel coordinates.
    ///
    /// The returned z is the depth of the point: its z for an ideal pinhole camera,
    /// and its distance from the camera for a Kannala-Brandt camera,
    /// whose rays can be perpendicular to the optical axis or point backwards.
    ///
    /// Returns `None` for points that a Kannala-Brandt camera can't see.
    #[inline]
    pub fn project(&self, point_in_camera: glam::Vec3) -> Option<glam::Vec3> {
        let Some(kannala_brandt) = &self.kannala_brandt else {
            return Some(
                ((point_in_camera.truncate() * self.focal_length_in_pixels()) / point_in_camera.z
                    + self.principal_point())
                .extend(point_in_camera.z),
            );
        };

        let point_in_camera = point_in_camera.as_dvec3();
        let normalized = kannala_brandt.project_normalized(point_in_camera)?;
        let pixel = normalized * self.focal_length_in_pixels().as_dvec2()
            + self.principal_point().as_dvec2();
        Some(pixel.extend(point_in_camera.length()).as_vec3())
    }

    /// Given pixel coordinates and a depth, returns a position in camera space (RDF).
    ///
    /// The depth is the returned z for an ideal pinhole camera,
    /// and the distance from the camera for a Kannala-Brandt camera, see [`Self::project`].
    ///
    /// Returns `None` for pixels that no ray of a Kannala-Brandt camera reaches.
    #[inline]
    pub fn unproject(&self, pixel: glam::Vec3) -> Option<glam::Vec3> {
        let Some(kannala_brandt) = &self.kannala_brandt else {
            return Some(self.unproject_as_ideal_pinhole(pixel));
        };

        let normalized = (pixel.truncate().as_dvec2() - self.principal_point().as_dvec2())
            / self.focal_length_in_pixels().as_dvec2();
        let ray = kannala_brandt.unproject_normalized(normalized)?;
        Some((ray * f64::from(pixel.z)).as_vec3())
    }

    /// Like [`Self::unproject`], but always as an ideal pinhole camera, ignoring any Kannala-Brandt model.
    ///
    /// The returned z is the same as the input z (depth).
    #[inline]
    pub fn unproject_as_ideal_pinhole(&self, pixel: glam::Vec3) -> glam::Vec3 {
        ((pixel.truncate() - self.principal_point()) * pixel.z / self.focal_length_in_pixels())
            .extend(pixel.z)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Calibrations from `tests/python/kannala_brandt/calibrations.py`: `front_wide`, `rear_side` and `surround`.
    fn calibrations() -> [Pinhole; 3] {
        let pinhole = |coefficients, focal_length: f32, principal_point, resolution| Pinhole {
            image_from_camera: glam::Mat3::from_cols(
                glam::vec3(focal_length, 0.0, 0.0),
                glam::vec3(0.0, focal_length, 0.0),
                glam::Vec2::from(principal_point).extend(1.0),
            ),
            resolution: glam::Vec2::from(resolution),
            kannala_brandt: Some(KannalaBrandt::new(coefficients).expect("finite coefficients")),
        };
        [
            pinhole(
                [-0.035, 0.040, -0.035, 0.010],
                938.0,
                [962.0, 116.0],
                [1924.0, 304.0],
            ),
            pinhole(
                [-0.020, -0.300, 0.800, -0.800],
                800.0,
                [485.0, 147.0],
                [962.0, 288.0],
            ),
            pinhole(
                [0.068, 0.002, 0.004, -0.0017],
                198.0,
                [416.0, 288.0],
                [832.0, 576.0],
            ),
        ]
    }

    /// Pixels inside the image unproject to rays that project back onto them, at the requested distance.
    #[test]
    fn kannala_brandt_unprojection_round_trips() {
        for pinhole in calibrations() {
            for (i, j) in itertools::iproduct!(0..=8, 0..=8) {
                // Surround corners are beyond its fold, so stay a bit inside the image corners.
                let fraction = glam::vec2(0.1 + 0.1 * i as f32, 0.1 + 0.1 * j as f32);
                let pixel = fraction * pinhole.resolution;
                let point = pinhole
                    .unproject(pixel.extend(3.0))
                    .unwrap_or_else(|| panic!("{pixel} should have a ray"));
                assert!((point.length() - 3.0).abs() < 1e-5, "{point}");

                let projected = pinhole.project(point).expect("visible");
                // Pixels are `f32`, so a thousandth of a pixel is about the precision of a round trip.
                assert!(
                    projected.truncate().distance(pixel) < 1e-3,
                    "{pixel} round-trips to {projected}"
                );
                assert!((projected.z - 3.0).abs() < 1e-5, "{projected}");
            }
        }
    }

    #[test]
    fn kannala_brandt_projection_rejects_points_beyond_the_fold() {
        let [_, rear_side, _] = calibrations();
        let direction = |theta_degrees: f32| {
            let theta = theta_degrees.to_radians();
            glam::vec3(theta.sin(), 0.0, theta.cos())
        };
        assert!(rear_side.project(direction(45.0)).is_some());
        assert_eq!(rear_side.project(direction(60.0)), None);
    }
}
