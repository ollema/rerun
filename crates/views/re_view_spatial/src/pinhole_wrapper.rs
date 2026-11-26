use glam::Vec3;
use re_log_types::EntityPath;
use re_math::IsoTransform;
use re_sdk_types::components::ViewCoordinates;
use re_tf::{TransformFrameIdHash, image_view_coordinates};

use crate::Pinhole;

/// A logged pinhole camera with some extra information.
#[derive(Clone, PartialEq, Debug)]
pub struct PinholeWrapper {
    /// The child frame of the pinhole camera, i.e. the 2D frame into which the pinhole transforms into.
    pub pinhole_child_frame_id: TransformFrameIdHash,

    /// Path to the entity which has the pinhole projection.
    pub ent_path: EntityPath,

    /// The coordinate system of the pinhole entity ("view-space").
    pub pinhole_view_coordinates: ViewCoordinates,

    /// Camera "extrinsics", i.e. the pose of the camera.
    pub world_from_camera: IsoTransform,

    /// The projection transform of a child-entity.
    pub pinhole: Pinhole,

    /// Distance of a picture plane from the camera.
    pub picture_plane_distance: f32,
}

impl PinholeWrapper {
    /// Where in scene-space is the camera origin?
    pub fn position(&self) -> Vec3 {
        self.world_from_camera.translation()
    }

    pub fn world_from_cam(&self) -> IsoTransform {
        self.world_from_camera
    }

    pub fn cam_from_world(&self) -> IsoTransform {
        self.world_from_cam().inverse()
    }

    /// Scene-space from Rerun view-space (RUB).
    pub fn world_from_rub_view(&self) -> Option<IsoTransform> {
        match self.pinhole_view_coordinates.from_rub_quat() {
            Ok(from_rub) => Some(self.world_from_camera * IsoTransform::from_quat(from_rub)),
            Err(err) => {
                re_log::warn_once!("Camera {:?}: {err}", self.ent_path);
                None
            }
        }
    }

    /// Returns x, y, and depth in image/pixel coordinates, see [`Pinhole::project`].
    ///
    /// Returns `None` for points that a Kannala-Brandt camera can't see.
    pub fn project_onto_2d(&self, point_in_world: Vec3) -> Option<Vec3> {
        let point_in_cam = self.cam_from_world().transform_point3(point_in_world);

        // The pinhole view-coordinates are important here because they define how the image plane is aligned
        // with the camera coordinate system. It is not a given that a user wants the image-plane aligned with the
        // XY-plane in camera space.
        //
        // Because the [`Pinhole`] component currently assumes an input in the default `image_view_coordinates`
        // we need to pre-transform the data from the user-defined `pinhole_view_coordinates` to the required
        // `image_view_coordinates`.
        //
        // TODO(emilk): When Pinhole is an archetype instead of a component, `pinhole.project` should do this
        // internally.
        let point_in_image_unprojected =
            image_view_coordinates().from_other(&self.pinhole_view_coordinates) * point_in_cam;

        self.pinhole.project(point_in_image_unprojected)
    }

    /// The world-space point at a depth along the ray through a pixel, see [`Pinhole::unproject`].
    ///
    /// The ray points backwards for pixels of a Kannala-Brandt camera that see more than 90° off its axis.
    /// Returns `None` for pixels that no ray of a Kannala-Brandt camera reaches.
    pub fn unproject_from_2d(&self, pixel_and_depth: Vec3) -> Option<Vec3> {
        let point_in_image_unprojected = self.pinhole.unproject(pixel_and_depth)?;
        let world_from_image = glam::Affine3A::from(self.world_from_camera)
            * glam::Affine3A::from_mat3(
                self.pinhole_view_coordinates
                    .from_other(&image_view_coordinates()),
            );
        Some(world_from_image.transform_point3(point_in_image_unprojected))
    }
}

#[cfg(test)]
mod tests {
    use re_camera_models::KannalaBrandt;

    use super::*;

    /// A Kannala-Brandt camera with a rotated and translated pose,
    /// whose camera space is RUB rather than the image's RDF.
    fn camera(
        coefficients: [f32; 4],
        focal_length: f32,
        principal_point: glam::Vec2,
        resolution: glam::Vec2,
    ) -> PinholeWrapper {
        PinholeWrapper {
            pinhole_child_frame_id: TransformFrameIdHash::entity_path_hierarchy_root(),
            ent_path: EntityPath::from("camera"),
            pinhole_view_coordinates: ViewCoordinates::RUB,
            world_from_camera: IsoTransform::from_rotation_translation(
                glam::Quat::from_axis_angle(glam::vec3(1.0, 2.0, 0.5).normalize_or_zero(), 0.4),
                glam::vec3(1.0, -2.0, 0.5),
            ),
            pinhole: Pinhole {
                image_from_camera: glam::Mat3::from_cols(
                    glam::vec3(focal_length, 0.0, 0.0),
                    glam::vec3(0.0, focal_length, 0.0),
                    principal_point.extend(1.0),
                ),
                resolution,
                kannala_brandt: Some(
                    KannalaBrandt::new(coefficients).expect("finite coefficients"),
                ),
            },
            picture_plane_distance: 1.0,
        }
    }

    /// The `front_wide` calibration from `tests/python/kannala_brandt/calibrations.py`.
    fn front_wide_camera() -> PinholeWrapper {
        camera(
            [-0.035, 0.040, -0.035, 0.010],
            938.0,
            glam::vec2(962.0, 116.0),
            glam::vec2(1924.0, 304.0),
        )
    }

    /// The `surround` calibration from `tests/python/kannala_brandt/calibrations.py`,
    /// which sees up to 113.6° off its axis.
    fn surround_camera() -> PinholeWrapper {
        camera(
            [0.068, 0.002, 0.004, -0.0017],
            198.0,
            glam::vec2(416.0, 288.0),
            glam::vec2(832.0, 576.0),
        )
    }

    /// The camera-space (RDF) point of a world-space point.
    fn rdf_from_world(camera: &PinholeWrapper, point_in_world: Vec3) -> Vec3 {
        camera.cam_from_world().transform_point3(point_in_world) * glam::vec3(1.0, -1.0, -1.0)
    }

    /// The 3D-to-2D hover dot lands on the Kannala-Brandt pixel of the hovered point,
    /// and the 2D-to-3D hover ray through that pixel goes back through the point.
    #[test]
    fn hover_dot_and_ray_use_the_kannala_brandt_model() {
        let camera = front_wide_camera();
        let model = camera
            .pinhole
            .kannala_brandt
            .expect("Kannala-Brandt camera");

        // 70° off the optical axis, i.e. far into the distorted image border, 3 units away.
        let theta = 70_f64.to_radians();
        let point_in_rdf = 3.0 * glam::dvec3(theta.sin(), 0.0, theta.cos());
        let rub_from_rdf = glam::DVec3::new(1.0, -1.0, -1.0);
        let point_in_world = camera
            .world_from_camera
            .transform_point3((point_in_rdf * rub_from_rdf).as_vec3());

        let expected_pixel = model.project_normalized(point_in_rdf).expect("visible") * 938.0
            + glam::dvec2(962.0, 116.0);
        let projected = camera
            .project_onto_2d(point_in_world)
            .expect("the camera sees the point");
        assert!(
            projected.truncate().as_dvec2().distance(expected_pixel) < 1e-2,
            "{projected} should be at {expected_pixel}"
        );
        assert!((projected.z - 3.0).abs() < 1e-4, "{projected}");

        let unprojected = camera
            .unproject_from_2d(projected)
            .expect("the pixel has a ray");
        assert!(
            unprojected.distance(point_in_world) < 1e-4,
            "{unprojected} should be at {point_in_world}"
        );

        let behind_the_camera = camera
            .world_from_camera
            .transform_point3(glam::vec3(0.0, 0.0, 3.0));
        assert_eq!(camera.project_onto_2d(behind_the_camera), None);
    }

    /// A surround pixel 100° off the optical axis gets a hover ray that points backwards.
    #[test]
    fn surround_hover_ray_points_backwards() {
        let camera = surround_camera();
        let model = camera
            .pinhole
            .kannala_brandt
            .expect("Kannala-Brandt camera");

        let theta = 100_f64.to_radians();
        let theta_d = model
            .project_normalized(glam::dvec3(theta.sin(), 0.0, theta.cos()))
            .expect("visible")
            .x as f32;

        for direction in [-1.0, 1.0] {
            let pixel = glam::vec2(416.0 + direction * 198.0 * theta_d, 288.0);

            let stop = camera
                .unproject_from_2d(pixel.extend(2.0))
                .expect("the pixel has a ray");
            let stop_in_rdf = rdf_from_world(&camera, stop);
            assert!(
                stop_in_rdf.z < 0.0,
                "{pixel}: {stop_in_rdf} points forwards"
            );
            assert!((stop_in_rdf.length() - 2.0).abs() < 1e-4, "{stop_in_rdf}");
            let theta = stop_in_rdf.truncate().length().atan2(stop_in_rdf.z);
            assert!(
                (theta.to_degrees() - 100.0).abs() < 1e-2,
                "{pixel}: {} degrees off the axis",
                theta.to_degrees()
            );
            assert_eq!(stop_in_rdf.x.signum(), direction, "{stop_in_rdf}");
        }
    }

    /// The surround image corners are beyond the fold, so they have no hover ray.
    #[test]
    fn surround_corners_have_no_hover_ray() {
        let camera = surround_camera();
        for corner in [
            glam::vec2(0.0, 0.0),
            glam::vec2(832.0, 0.0),
            glam::vec2(0.0, 576.0),
            glam::vec2(832.0, 576.0),
        ] {
            assert_eq!(
                camera.unproject_from_2d(corner.extend(2.0)),
                None,
                "{corner}"
            );
        }
    }
}
