//! 3D content in the 2D view of a Kannala-Brandt (OpenCV fisheye) camera lands on the distorted pixels.
//!
//! The 2D oracle overlays are computed with `re_camera_models` only, independently of the viewer's warp.

use glam::{DVec2, DVec3};
use re_camera_models::KannalaBrandt;
use re_entity_db::InstancePath;
use re_log_types::{EntityPath, EntityPathFilter, TimePoint};
use re_sdk_types::blueprint::archetypes::{EyeControls3D, VisualBounds2D};
use re_sdk_types::components::{FillMode, Radius, RotationAxisAngle};
use re_sdk_types::encodings::{Angle, Range2D};
use re_sdk_types::{Archetype as _, archetypes};
use re_test_context::TestContext;
use re_test_context::external::egui_kittest;
use re_test_viewport::TestContextExt as _;
use re_viewer_context::{
    BlueprintContext as _, Item, ItemCollection, ItemContext, RecommendedView, TimeControlCommand,
    ViewClass as _, ViewId, ViewStateExt as _, ViewerContext,
};
use re_viewport_blueprint::{ViewBlueprint, ViewportBlueprint};

/// Calibrations from `tests/python/kannala_brandt/calibrations.py`.
struct Calibration {
    name: &'static str,
    resolution: [f64; 2],
    focal_length: f64,
    principal_point: [f64; 2],
    coefficients: [f32; 4],

    /// The harness size for a view showing the image with a 25 % margin.
    snapshot_size: [f32; 2],
}

const FRONT_WIDE: Calibration = Calibration {
    name: "front_wide",
    resolution: [1924.0, 304.0],
    focal_length: 938.0,
    principal_point: [962.0, 116.0],
    coefficients: [-0.035, 0.040, -0.035, 0.010],
    snapshot_size: [1200.0, 200.0],
};

/// Its distortion folds over at an incidence angle of about 50.8°.
const REAR_SIDE: Calibration = Calibration {
    name: "rear_side",
    resolution: [962.0, 288.0],
    focal_length: 800.0,
    principal_point: [485.0, 147.0],
    coefficients: [-0.020, -0.300, 0.800, -0.800],
    snapshot_size: [900.0, 280.0],
};

/// Sees more than a hemisphere: its distortion folds over at an incidence angle of about 113.6°.
const SURROUND: Calibration = Calibration {
    name: "surround",
    resolution: [832.0, 576.0],
    focal_length: 198.0,
    principal_point: [416.0, 288.0],
    coefficients: [0.068, 0.002, 0.004, -0.0017],
    snapshot_size: [600.0, 420.0],
};

impl Calibration {
    fn model(&self) -> KannalaBrandt {
        KannalaBrandt::new(self.coefficients).expect("finite coefficients")
    }

    fn principal_point(&self) -> DVec2 {
        DVec2::from(self.principal_point)
    }

    fn view_theta(&self) -> f64 {
        self.model().view_theta(
            DVec2::splat(self.focal_length),
            self.principal_point(),
            Some(DVec2::from(self.resolution)),
        )
    }

    /// The pixel of a camera-space point, `None` where the viewer must not draw it.
    fn pixel(&self, point_in_camera: DVec3) -> Option<DVec2> {
        let theta = point_in_camera.truncate().length().atan2(point_in_camera.z);
        if theta > self.view_theta() {
            return None;
        }
        let normalized = self.model().project_normalized(point_in_camera)?;
        Some(self.focal_length * normalized + self.principal_point())
    }

    /// The camera-space direction seen at `pixel`.
    fn direction(&self, pixel: DVec2) -> DVec3 {
        let offset = (pixel - self.principal_point()) / self.focal_length;
        let theta = self
            .model()
            .theta_from_theta_d(offset.length())
            .expect("pixel within the valid region");
        let phi = offset.y.atan2(offset.x);
        DVec3::new(
            theta.sin() * phi.cos(),
            theta.sin() * phi.sin(),
            theta.cos(),
        )
    }

    /// The camera-space point `depth` along the ray of the pixel at `fraction` of the resolution.
    fn point_at(&self, fraction: [f64; 2], depth: f64) -> DVec3 {
        depth * self.direction(DVec2::from(fraction) * DVec2::from(self.resolution))
    }

    fn pinhole(&self) -> archetypes::Pinhole {
        archetypes::Pinhole::from_focal_length_and_resolution(
            [self.focal_length as f32; 2],
            [self.resolution[0] as f32, self.resolution[1] as f32],
        )
        .with_principal_point([
            self.principal_point[0] as f32,
            self.principal_point[1] as f32,
        ])
        .with_kannala_brandt(self.coefficients)
    }

    /// The image rectangle, enlarged by `margin` of the resolution on each side.
    fn bounds(&self, margin: f64) -> Range2D {
        let [w, h] = self.resolution;
        Range2D {
            x_range: [-margin * w, (1.0 + margin) * w].into(),
            y_range: [-margin * h, (1.0 + margin) * h].into(),
        }
    }
}

/// The camera-space direction at an incidence angle `theta_degrees` from the optical axis.
fn incidence_direction(theta_degrees: f64, azimuth_degrees: f64) -> DVec3 {
    let (theta, azimuth) = (theta_degrees.to_radians(), azimuth_degrees.to_radians());
    DVec3::new(
        theta.sin() * azimuth.cos(),
        theta.sin() * azimuth.sin(),
        theta.cos(),
    )
}

/// A rigid camera pose that is neither axis-aligned nor at the origin, so the warp has to undo it.
struct Scene {
    world_from_camera: glam::DAffine3,
}

impl Scene {
    fn new() -> Self {
        Self {
            world_from_camera: glam::DAffine3::from_rotation_translation(
                glam::DQuat::from_axis_angle(DVec3::new(1.0, 2.0, 0.5).normalize(), 0.4),
                DVec3::new(1.0, -2.0, 0.5),
            ),
        }
    }

    fn camera_transform(&self) -> archetypes::Transform3D {
        let (_, rotation, translation) = self.world_from_camera.to_scale_rotation_translation();
        let (axis, angle) = rotation.to_axis_angle();
        archetypes::Transform3D::from_translation(translation.as_vec3()).with_rotation(
            RotationAxisAngle::new(axis.as_vec3(), Angle::from_radians(angle as f32)),
        )
    }

    fn world(&self, point_in_camera: DVec3) -> [f32; 3] {
        self.world_from_camera
            .transform_point3(point_in_camera)
            .as_vec3()
            .to_array()
    }

    fn camera(&self, point_in_world: DVec3) -> DVec3 {
        self.world_from_camera
            .inverse()
            .transform_point3(point_in_world)
    }

    fn log_camera(&self, test_context: &mut TestContext, calibration: &Calibration) {
        test_context.log_entity("world/camera", |builder| {
            builder
                .with_archetype_auto_row(TimePoint::STATIC, &self.camera_transform())
                .with_archetype_auto_row(TimePoint::STATIC, &calibration.pinhole())
        });
    }
}

/// The pixels of a straight world-space segment, split where it leaves the view.
fn oracle_segment(
    scene: &Scene,
    calibration: &Calibration,
    start_in_world: DVec3,
    end_in_world: DVec3,
) -> Vec<Vec<[f32; 2]>> {
    const SAMPLES: usize = 2000;
    let mut strips = vec![Vec::new()];
    for i in 0..=SAMPLES {
        let point = start_in_world.lerp(end_in_world, i as f64 / SAMPLES as f64);
        match calibration.pixel(scene.camera(point)) {
            Some(pixel) => strips
                .last_mut()
                .expect("never empty")
                .push(pixel.as_vec2().to_array()),
            None => strips.push(Vec::new()),
        }
    }
    strips.retain(|strip| strip.len() >= 2);
    strips
}

fn box_edges(center: DVec3, half_size: DVec3) -> Vec<(DVec3, DVec3)> {
    let corner = |i: usize| {
        center
            + half_size
                * DVec3::new(
                    if i & 1 == 0 { -1.0 } else { 1.0 },
                    if i & 2 == 0 { -1.0 } else { 1.0 },
                    if i & 4 == 0 { -1.0 } else { 1.0 },
                )
    };
    (0..8)
        .flat_map(|i| [1, 2, 4].map(|bit| (i, i | bit)))
        .filter(|(a, b)| a != b)
        .map(|(a, b)| (corner(a), corner(b)))
        .collect()
}

const BOX_HALF_SIZE: DVec3 = DVec3::splat(0.4);

/// Logs three wireframe boxes 4 units away, left, middle and right in the image.
///
/// Returns their world-space centers.
fn log_boxes(
    test_context: &mut TestContext,
    scene: &Scene,
    calibration: &Calibration,
) -> [DVec3; 3] {
    let box_centers = [[0.1, 0.5], [0.5, 0.5], [0.9, 0.5]].map(|fraction| {
        DVec3::from(
            scene
                .world(calibration.point_at(fraction, 4.0))
                .map(f64::from),
        )
    });
    test_context.log_entity("world/boxes", |builder| {
        builder.with_archetype_auto_row(
            TimePoint::STATIC,
            &archetypes::Boxes3D::from_centers_and_half_sizes(
                box_centers.map(|center| center.as_vec3().to_array()),
                [BOX_HALF_SIZE.as_vec3().to_array(); 3],
            )
            .with_colors([0xFF4040FF_u32, 0x40FF40FF, 0x4080FFFF])
            .with_radii([Radius::new_ui_points(1.0)]),
        )
    });
    box_centers
}

/// Boxes, lines, an arrow, transform axes and points, plus white 2D oracle polylines and points underneath.
///
/// The 3D content draws on top of the thicker oracle, so it should run along the middle of a white halo.
fn log_scene(test_context: &mut TestContext, calibration: &Calibration) {
    let scene = Scene::new();
    scene.log_camera(test_context, calibration);

    let world = |point: DVec3| DVec3::from(scene.world(point).map(f64::from));

    let box_centers = log_boxes(test_context, &scene, calibration);

    // From straight ahead to far beyond the image on both sides, and behind the camera.
    let lines_in_camera = [
        (DVec3::new(-4.0, -0.3, 1.5), DVec3::new(4.0, 0.3, 1.5)),
        (DVec3::new(-0.5, -3.0, 2.0), DVec3::new(0.5, 3.0, 2.0)),
        (DVec3::new(-3.0, 0.2, -0.5), DVec3::new(3.0, 0.2, -0.5)),
    ];
    let lines_in_world = lines_in_camera.map(|(start, end)| (world(start), world(end)));
    test_context.log_entity("world/lines", |builder| {
        builder.with_archetype_auto_row(
            TimePoint::STATIC,
            &archetypes::LineStrips3D::new(
                lines_in_world
                    .map(|(start, end)| [start.as_vec3().to_array(), end.as_vec3().to_array()]),
            )
            .with_colors([0xFFC000FF_u32, 0xFF00C0FF, 0x00FFFFFF])
            .with_radii([Radius::new_ui_points(1.0)]),
        )
    });

    let arrow_origin = world(calibration.point_at([0.3, 0.3], 3.0));
    let arrow_tip = world(calibration.point_at([0.7, 0.7], 3.0));
    test_context.log_entity("world/arrow", |builder| {
        builder.with_archetype_auto_row(
            TimePoint::STATIC,
            &archetypes::Arrows3D::from_vectors([(arrow_tip - arrow_origin).as_vec3().to_array()])
                .with_origins([arrow_origin.as_vec3().to_array()])
                .with_colors([0xC080FFFF_u32])
                .with_radii([Radius::new_ui_points(1.0)]),
        )
    });

    let axes_origin = world(calibration.point_at([0.7, 0.3], 3.0));
    test_context.log_entity("world/axes", |builder| {
        builder
            .with_archetype_auto_row(
                TimePoint::STATIC,
                &archetypes::Transform3D::from_translation(axes_origin.as_vec3()),
            )
            .with_archetype_auto_row(TimePoint::STATIC, &archetypes::TransformAxes3D::new(0.5))
    });

    // Inside the image, beyond 90° from the optical axis, and almost straight behind the camera.
    let points_in_camera = [
        calibration.point_at([0.15, 0.5], 3.0),
        calibration.point_at([0.85, 0.5], 3.0),
        calibration.point_at([0.5, 0.85], 3.0),
        3.0 * incidence_direction(70.0, 0.0),
        3.0 * incidence_direction(100.0, 180.0),
        3.0 * incidence_direction(150.0, 90.0),
    ];
    test_context.log_entity("world/points", |builder| {
        builder.with_archetype_auto_row(
            TimePoint::STATIC,
            &archetypes::Points3D::new(points_in_camera.map(|point| scene.world(point)))
                .with_colors([0xFFFF00FF_u32])
                .with_radii([Radius::new_ui_points(3.0)])
                .with_labels(["A", "B", "C", "D", "E", "F"]),
        )
    });

    let axes_in_world =
        [DVec3::X, DVec3::Y, DVec3::Z].map(|axis| (axes_origin, axes_origin + 0.5 * axis));
    let oracle = itertools::chain!(
        box_centers
            .iter()
            .flat_map(|&center| box_edges(center, BOX_HALF_SIZE)),
        lines_in_world,
        [(arrow_origin, arrow_tip)],
        axes_in_world,
    )
    .flat_map(|(start, end)| oracle_segment(&scene, calibration, start, end));
    let [w, h] = calibration.resolution.map(|x| x as f32);
    test_context.log_entity("world/camera/oracle", |builder| {
        builder
            .with_archetype_auto_row(
                TimePoint::STATIC,
                &archetypes::LineStrips2D::new(oracle)
                    .with_colors([0xFFFFFFFF_u32])
                    .with_radii([Radius::new_ui_points(2.5)]),
            )
            .with_archetype_auto_row(
                TimePoint::STATIC,
                &archetypes::Points2D::new(
                    points_in_camera
                        .iter()
                        .filter_map(|&point| calibration.pixel(point))
                        .map(|pixel| pixel.as_vec2().to_array()),
                )
                .with_colors([0xFFFFFFFF_u32])
                .with_radii([Radius::new_ui_points(4.5)]),
            )
            .with_archetype_auto_row(
                TimePoint::STATIC,
                &archetypes::Boxes2D::from_mins_and_sizes([[0.0, 0.0]], [[w, h]])
                    .with_colors([0x808080FF_u32]),
            )
    });
}

fn setup_view(test_context: &mut TestContext, bounds: Range2D) -> ViewId {
    test_context.setup_viewport_blueprint(|ctx, blueprint| add_2d_view(ctx, blueprint, bounds))
}

/// Adds a 2D view of the camera's image, showing `bounds`.
fn add_2d_view(ctx: &ViewerContext<'_>, blueprint: &ViewportBlueprint, bounds: Range2D) -> ViewId {
    let view = ViewBlueprint::new(
        re_view_spatial::SpatialView2D::identifier(),
        RecommendedView {
            origin: EntityPath::from("world/camera"),
            query_filter: EntityPathFilter::all(),
        },
    );
    let property_path = re_viewport_blueprint::entity_path_for_view_property(
        view.id,
        ctx.store_context
            .blueprint
            .storage_engine()
            .store()
            .entity_tree(),
        VisualBounds2D::name(),
    );
    ctx.save_blueprint_archetype(property_path, &VisualBounds2D::new(bounds));
    blueprint.add_view_at_root(view)
}

fn build_harness(
    test_context: &TestContext,
    view_id: ViewId,
    size: [f32; 2],
) -> egui_kittest::Harness<'_> {
    let mut harness = test_context
        .setup_kittest_for_rendering_3d(size)
        .build_ui(move |ui| test_context.run_with_single_view(ui, view_id));
    harness.run();
    harness
}

fn test_snapshot(calibration: &Calibration) {
    let mut test_context = TestContext::new_with_view_class::<re_view_spatial::SpatialView2D>();
    log_scene(&mut test_context, calibration);
    let view_id = setup_view(&mut test_context, calibration.bounds(0.25));
    let mut harness = build_harness(&test_context, view_id, calibration.snapshot_size);
    harness.snapshot(format!("kannala_brandt_3d_in_2d_{}", calibration.name));
}

/// The 3D boxes, lines, arrow and axes run along the middle of the white 2D oracle polylines,
/// and the 3D points sit on the white 2D oracle points.
#[test]
fn test_kannala_brandt_3d_in_2d_front_wide() {
    test_snapshot(&FRONT_WIDE);
}

/// The long horizontal line is clipped where the distortion folds over, left and right outside the image.
/// Only the points inside the image are drawn.
#[test]
fn test_kannala_brandt_3d_in_2d_rear_side() {
    test_snapshot(&REAR_SIDE);
}

/// The line behind the camera shows up at both sides, beyond 90° from the optical axis,
/// and so does the point at 100°.
#[test]
fn test_kannala_brandt_3d_in_2d_surround() {
    test_snapshot(&SURROUND);
}

// --- Pixel check ---

const MARKER_COLOR: u32 = 0xFF00FFFF;
const MARKER_ARM_PIXELS: f64 = 12.0;

/// Pixel fractions of the marker crosses: from the image center out to its corners.
const MARKER_FRACTIONS: [[f64; 2]; 10] = [
    [0.06, 0.2],
    [0.25, 0.2],
    [0.5, 0.2],
    [0.75, 0.2],
    [0.94, 0.2],
    [0.06, 0.8],
    [0.25, 0.8],
    [0.5, 0.5],
    [0.75, 0.8],
    [0.94, 0.8],
];

/// Pixel fractions of the marker points, away from the crosses.
const MARKER_POINT_FRACTIONS: [[f64; 2]; 4] = [[0.15, 0.5], [0.35, 0.5], [0.65, 0.5], [0.85, 0.5]];

/// Renders single-colour marker crosses and points, either in 3D or in 2D at the oracle pixels.
fn render_markers(calibration: &Calibration, in_3d: bool) -> image::RgbaImage {
    let mut test_context = TestContext::new_with_view_class::<re_view_spatial::SpatialView2D>();
    let scene = Scene::new();
    scene.log_camera(&mut test_context, calibration);

    let radii = [Radius::new_ui_points(1.5)];
    let point_radii = [Radius::new_ui_points(3.0)];
    let centers = MARKER_FRACTIONS.map(|fraction| calibration.point_at(fraction, 5.0));
    let points = MARKER_POINT_FRACTIONS.map(|fraction| calibration.point_at(fraction, 5.0));
    if in_3d {
        let arms = centers.iter().flat_map(|&center| {
            // Arms perpendicular to the ray, about `MARKER_ARM_PIXELS` long on the image.
            let ray = center.normalize();
            let horizontal = ray.cross(DVec3::Y).normalize();
            let vertical = ray.cross(horizontal);
            let half_arm = 0.5 * MARKER_ARM_PIXELS / calibration.focal_length * center.length();
            [horizontal, vertical].map(|axis| {
                [
                    scene.world(center - half_arm * axis),
                    scene.world(center + half_arm * axis),
                ]
            })
        });
        test_context.log_entity("world/markers", |builder| {
            builder
                .with_archetype_auto_row(
                    TimePoint::STATIC,
                    &archetypes::LineStrips3D::new(arms)
                        .with_colors([MARKER_COLOR])
                        .with_radii(radii),
                )
                .with_archetype_auto_row(
                    TimePoint::STATIC,
                    &archetypes::Points3D::new(points.map(|point| scene.world(point)))
                        .with_colors([MARKER_COLOR])
                        .with_radii(point_radii),
                )
        });
    } else {
        let half_arm = 0.5 * MARKER_ARM_PIXELS;
        let arms = centers.iter().flat_map(|&center| {
            let pixel = calibration
                .pixel(center)
                .expect("markers are inside the image");
            [DVec2::X, DVec2::Y].map(|axis| {
                [
                    (pixel - half_arm * axis).as_vec2().to_array(),
                    (pixel + half_arm * axis).as_vec2().to_array(),
                ]
            })
        });
        let point_pixels = points.map(|point| {
            calibration
                .pixel(point)
                .expect("markers are inside the image")
                .as_vec2()
                .to_array()
        });
        test_context.log_entity("world/camera/markers", |builder| {
            builder
                .with_archetype_auto_row(
                    TimePoint::STATIC,
                    &archetypes::LineStrips2D::new(arms)
                        .with_colors([MARKER_COLOR])
                        .with_radii(radii),
                )
                .with_archetype_auto_row(
                    TimePoint::STATIC,
                    &archetypes::Points2D::new(point_pixels)
                        .with_colors([MARKER_COLOR])
                        .with_radii(point_radii),
                )
        });
    }

    let view_id = setup_view(&mut test_context, calibration.bounds(0.0));
    let mut harness = build_harness(&test_context, view_id, calibration.snapshot_size);
    harness.render().expect("rendering the harness")
}

/// How strongly a pixel shows the magenta marker colour against the gray background.
fn marker_weight(pixel: &image::Rgba<u8>) -> f64 {
    marker_weight_above(pixel, 0.0)
}

/// How much more strongly than `floor` a pixel shows the magenta marker colour.
fn marker_weight_above(pixel: &image::Rgba<u8>, floor: f64) -> f64 {
    let [r, g, b, _] = pixel.0.map(f64::from);
    (r.min(b) - g - floor).max(0.0)
}

/// The weighted centroids of the 8-connected blobs of marker pixels, in screen pixels.
fn marker_centroids(image: &image::RgbaImage) -> Vec<DVec2> {
    marker_centroids_above(image, 0.0)
}

/// [`marker_centroids`], for marker pixels that are more magenta than `floor`.
fn marker_centroids_above(image: &image::RgbaImage, floor: f64) -> Vec<DVec2> {
    const THRESHOLD: f64 = 20.0;
    let marker_weight = |pixel| marker_weight_above(pixel, floor);
    let (width, height) = image.dimensions();
    let mut visited = vec![false; (width * height) as usize];
    let mut centroids = Vec::new();

    for start_y in 0..height {
        for start_x in 0..width {
            if visited[(start_y * width + start_x) as usize]
                || marker_weight(image.get_pixel(start_x, start_y)) < THRESHOLD
            {
                continue;
            }

            let mut sum = DVec2::ZERO;
            let mut total_weight = 0.0;
            let mut stack = vec![(start_x, start_y)];
            visited[(start_y * width + start_x) as usize] = true;
            while let Some((x, y)) = stack.pop() {
                let weight = marker_weight(image.get_pixel(x, y));
                sum += weight * DVec2::new(x as f64 + 0.5, y as f64 + 0.5);
                total_weight += weight;

                for (nx, ny) in (-1..=1)
                    .flat_map(|dy| (-1..=1).map(move |dx| (dx, dy)))
                    .filter_map(|(dx, dy)| {
                        Some((x.checked_add_signed(dx)?, y.checked_add_signed(dy)?))
                    })
                    .filter(|&(nx, ny)| nx < width && ny < height)
                {
                    let index = (ny * width + nx) as usize;
                    if !visited[index] && marker_weight(image.get_pixel(nx, ny)) >= THRESHOLD {
                        visited[index] = true;
                        stack.push((nx, ny));
                    }
                }
            }
            centroids.push(sum / total_weight);
        }
    }
    centroids
}

/// The largest distance from a point in `expected` to its nearest point in `actual`.
fn max_nearest_distance(expected: &[DVec2], actual: &[DVec2]) -> f64 {
    expected
        .iter()
        .map(|expected| {
            actual
                .iter()
                .map(|actual| actual.distance(*expected))
                .fold(f64::INFINITY, f64::min)
        })
        .fold(0.0, f64::max)
}

fn test_marker_pixels(calibration: &Calibration) {
    let warped = marker_centroids(&render_markers(calibration, true));
    let expected = marker_centroids(&render_markers(calibration, false));
    assert_eq!(
        expected.len(),
        MARKER_FRACTIONS.len() + MARKER_POINT_FRACTIONS.len(),
        "every oracle cross and point is a separate blob"
    );
    assert_eq!(
        warped.len(),
        expected.len(),
        "every warped 3D cross and point is a separate blob"
    );

    let max_error = max_nearest_distance(&expected, &warped);
    eprintln!(
        "{}: max marker centroid error {max_error:.3} screen px",
        calibration.name
    );
    assert!(
        max_error < 1.0,
        "{}: warped 3D markers are {max_error:.3} screen px away from the Kannala-Brandt pixels",
        calibration.name
    );
}

/// The centroids of 3D marker crosses and points are within 1 screen pixel of 2D ones at their Kannala-Brandt pixels.
#[test]
fn test_kannala_brandt_3d_in_2d_pixels_front_wide() {
    test_marker_pixels(&FRONT_WIDE);
}

#[test]
fn test_kannala_brandt_3d_in_2d_pixels_rear_side() {
    test_marker_pixels(&REAR_SIDE);
}

#[test]
fn test_kannala_brandt_3d_in_2d_pixels_surround() {
    test_marker_pixels(&SURROUND);
}

// --- Label check ---

/// Renders a magenta `I` label for each marker point, either in 3D or in 2D at the oracle pixels.
///
/// The points themselves have no radius, so only the label text shows up in the marker colour.
fn render_label_markers(calibration: &Calibration, in_3d: bool) -> image::RgbaImage {
    let mut test_context = TestContext::new_with_view_class::<re_view_spatial::SpatialView2D>();
    let scene = Scene::new();
    scene.log_camera(&mut test_context, calibration);

    let points = MARKER_POINT_FRACTIONS.map(|fraction| calibration.point_at(fraction, 5.0));
    let labels = points.map(|_| "I");
    if in_3d {
        test_context.log_entity("world/labels", |builder| {
            builder.with_archetype_auto_row(
                TimePoint::STATIC,
                &archetypes::Points3D::new(points.map(|point| scene.world(point)))
                    .with_colors([MARKER_COLOR])
                    .with_radii([0.0])
                    .with_labels(labels),
            )
        });
    } else {
        let point_pixels = points.map(|point| {
            calibration
                .pixel(point)
                .expect("markers are inside the image")
                .as_vec2()
                .to_array()
        });
        test_context.log_entity("world/camera/labels", |builder| {
            builder.with_archetype_auto_row(
                TimePoint::STATIC,
                &archetypes::Points2D::new(point_pixels)
                    .with_colors([MARKER_COLOR])
                    .with_radii([0.0])
                    .with_labels(labels),
            )
        });
    }

    let view_id = setup_view(&mut test_context, calibration.bounds(0.0));
    let mut harness = build_harness(&test_context, view_id, calibration.snapshot_size);
    harness.render().expect("rendering the harness")
}

fn test_label_pixels(calibration: &Calibration) {
    let warped = marker_centroids(&render_label_markers(calibration, true));
    let expected = marker_centroids(&render_label_markers(calibration, false));
    assert_eq!(
        expected.len(),
        MARKER_POINT_FRACTIONS.len(),
        "every oracle label is a separate blob"
    );
    assert_eq!(
        warped.len(),
        expected.len(),
        "every warped 3D label is a separate blob"
    );

    let max_error = std::iter::zip(&warped, &expected)
        .map(|(warped, expected)| warped.distance(*expected))
        .fold(0.0, f64::max);
    eprintln!(
        "{}: max label centroid error {max_error:.3} screen px",
        calibration.name
    );
    assert!(
        max_error < 1.0,
        "{}: labels of 3D points are {max_error:.3} screen px away from the Kannala-Brandt pixels",
        calibration.name
    );
}

/// Labels of 3D points are within 1 screen pixel of labels of 2D points at their Kannala-Brandt pixels.
#[test]
fn test_kannala_brandt_3d_in_2d_labels_front_wide() {
    test_label_pixels(&FRONT_WIDE);
}

#[test]
fn test_kannala_brandt_3d_in_2d_labels_rear_side() {
    test_label_pixels(&REAR_SIDE);
}

#[test]
fn test_kannala_brandt_3d_in_2d_labels_surround() {
    test_label_pixels(&SURROUND);
}

// --- Bounds ---

/// Only warped, visible content counts towards the view's bounds.
#[test]
fn test_kannala_brandt_3d_in_2d_bounds() {
    let calibration = &REAR_SIDE;
    let mut test_context = TestContext::new_with_view_class::<re_view_spatial::SpatialView2D>();
    let scene = Scene::new();
    scene.log_camera(&mut test_context, calibration);

    // Beyond the fold at 50.8°, so these are not drawn.
    let hidden = [
        1000.0 * incidence_direction(70.0, 0.0),
        1000.0 * incidence_direction(120.0, 90.0),
    ];
    let visible = [
        calibration.point_at([0.4, 0.5], 4.0),
        calibration.point_at([0.6, 0.5], 4.0),
    ];
    test_context.log_entity("world/hidden_points", |builder| {
        builder.with_archetype_auto_row(
            TimePoint::STATIC,
            &archetypes::Points3D::new(hidden.map(|point| scene.world(point))),
        )
    });
    test_context.log_entity("world/points", |builder| {
        builder.with_archetype_auto_row(
            TimePoint::STATIC,
            &archetypes::Points3D::new(
                itertools::chain!(visible, hidden).map(|point| scene.world(point)),
            ),
        )
    });

    let view_id = setup_view(&mut test_context, calibration.bounds(0.0));
    drop(build_harness(
        &test_context,
        view_id,
        calibration.snapshot_size,
    ));

    let view_states = test_context.view_states.lock();
    let state = view_states
        .get(&test_context.recording_store_id, view_id)
        .expect("the view ran")
        .downcast_ref::<re_view_spatial::SpatialViewState>()
        .expect("SpatialView2D should use SpatialViewState");
    let per_entity = &state.bounding_boxes.per_entity;

    assert!(
        per_entity
            .get(&EntityPath::from("world/hidden_points").hash())
            .is_none_or(|bbox| bbox.is_nothing()),
        "{per_entity:?}"
    );

    // The hidden points are 1000 units away, the visible ones only 4.
    let points_bbox = per_entity[&EntityPath::from("world/points").hash()];
    assert!(points_bbox.is_something(), "{points_bbox:?}");
    assert!(
        points_bbox.size().max_element() < 10.0,
        "hidden points count towards the bounds: {points_bbox:?}"
    );
}

// --- Unsupported content ---

/// A mesh and solid boxes can't be warped: they report a warning and draw nothing.
#[test]
fn test_kannala_brandt_3d_in_2d_unsupported_content() {
    let calibration = &FRONT_WIDE;
    let mut test_context = TestContext::new_with_view_class::<re_view_spatial::SpatialView2D>();
    let scene = Scene::new();
    scene.log_camera(&mut test_context, calibration);

    let triangle = [[0.3, 0.2], [0.5, 0.8], [0.7, 0.2]]
        .map(|fraction| scene.world(calibration.point_at(fraction, 4.0)));
    test_context.log_entity("world/mesh", |builder| {
        builder.with_archetype_auto_row(
            TimePoint::STATIC,
            &archetypes::Mesh3D::new(triangle)
                .with_albedo_factor(re_sdk_types::datatypes::Rgba32::from(MARKER_COLOR)),
        )
    });
    test_context.log_entity("world/solid_box", |builder| {
        builder.with_archetype_auto_row(
            TimePoint::STATIC,
            &archetypes::Boxes3D::from_centers_and_half_sizes(
                [scene.world(calibration.point_at([0.5, 0.5], 4.0))],
                [[0.5, 0.5, 0.5]],
            )
            .with_colors([MARKER_COLOR])
            .with_fill_mode(FillMode::Solid),
        )
    });

    let view_id = setup_view(&mut test_context, calibration.bounds(0.0));
    let mut harness = build_harness(&test_context, view_id, calibration.snapshot_size);
    let image = harness.render().expect("rendering the harness");
    drop(harness);

    let mut reports = test_context
        .view_states
        .lock()
        .per_visualizer_type_reports(&test_context.recording_store_id, view_id)
        .cloned()
        .unwrap_or_default()
        .iter()
        .flat_map(|(visualizer, report)| match report {
            re_viewer_context::VisualizerTypeReport::OverallError(err) => {
                vec![format!("{visualizer:?}: {}", err.diagnostic.summary)]
            }
            re_viewer_context::VisualizerTypeReport::PerInstructionReport(reports) => reports
                .values()
                .flatten()
                .map(|report| format!("{visualizer:?}: {}", report.diagnostic.summary))
                .collect(),
        })
        .collect::<Vec<_>>();
    reports.sort();
    insta::assert_snapshot!(reports.join("\n"), @r#"
    "Boxes3D": Solid fills are not shown in views of a Kannala-Brandt camera. Use a wireframe fill mode instead.
    "Mesh3D": Not shown: views of a Kannala-Brandt camera only support lines, wireframes, points and labels.
    "#);

    assert!(
        image.pixels().all(|pixel| marker_weight(pixel) < 20.0),
        "unsupported content was drawn"
    );
}

// --- Hover ---

/// The 3D view's height below the 2D view in the hover harness.
const HOVER_3D_VIEW_HEIGHT: f32 = 400.0;

/// A 2D view of the camera's image above a 3D view of the world, showing the camera and the boxes.
struct HoverViews {
    test_context: TestContext,
    view_2d: ViewId,
    view_3d: ViewId,
    box_centers: [DVec3; 3],

    /// What the next frames hover, instead of what is under the pointer.
    hovered: parking_lot::Mutex<Option<ItemCollection>>,

    /// Where the 2D view was drawn in the last frame.
    rect_2d: parking_lot::Mutex<egui::Rect>,
}

impl HoverViews {
    /// The 3D view looks from `eye_in_camera` at `look_target_in_camera`, with `up_in_camera` pointing up.
    fn new(
        calibration: &Calibration,
        eye_in_camera: DVec3,
        look_target_in_camera: DVec3,
        up_in_camera: DVec3,
    ) -> Self {
        let mut test_context = TestContext::new_with_view_class::<re_view_spatial::SpatialView2D>();
        test_context.register_view_class::<re_view_spatial::SpatialView3D>();
        let scene = Scene::new();
        scene.log_camera(&mut test_context, calibration);
        let box_centers = log_boxes(&mut test_context, &scene, calibration);

        let (view_2d, view_3d) = test_context.setup_viewport_blueprint(|ctx, blueprint| {
            let view_2d = add_2d_view(ctx, blueprint, calibration.bounds(0.0));
            let view_3d = ViewBlueprint::new(
                re_view_spatial::SpatialView3D::identifier(),
                RecommendedView {
                    origin: EntityPath::from("world"),
                    query_filter: EntityPathFilter::all(),
                },
            );
            let property_path = re_viewport_blueprint::entity_path_for_view_property(
                view_3d.id,
                ctx.store_context
                    .blueprint
                    .storage_engine()
                    .store()
                    .entity_tree(),
                EyeControls3D::name(),
            );
            let up_in_world = scene.world_from_camera.transform_vector3(up_in_camera);
            ctx.save_blueprint_archetype(
                property_path,
                &EyeControls3D::new()
                    .with_position(scene.world(eye_in_camera))
                    .with_look_target(scene.world(look_target_in_camera))
                    .with_eye_up(up_in_world.as_vec3().to_array()),
            );
            (view_2d, blueprint.add_view_at_root(view_3d))
        });

        Self {
            test_context,
            view_2d,
            view_3d,
            box_centers,
            hovered: Default::default(),
            rect_2d: parking_lot::Mutex::new(egui::Rect::NOTHING),
        }
    }

    /// The 2D view has the aspect ratio of the image, so it shows exactly the image.
    fn build_harness(&self, calibration: &Calibration) -> egui_kittest::Harness<'_> {
        let [width, _] = calibration.snapshot_size;
        let aspect_ratio = (calibration.resolution[1] / calibration.resolution[0]) as f32;
        let test_context = &self.test_context;
        let mut harness = test_context
            .setup_kittest_for_rendering_3d([width, width * aspect_ratio + HOVER_3D_VIEW_HEIGHT])
            .build_ui(move |ui| {
                test_context.run_ui(ui, |ctx, ui| {
                    if let Some(hovered) = &*self.hovered.lock() {
                        ctx.selection_state().set_hovered(hovered.clone());
                    }
                    let rect = ui.max_rect();
                    let (rect_2d, rect_3d) =
                        rect.split_top_bottom_at_y(rect.top() + rect.width() * aspect_ratio);
                    *self.rect_2d.lock() = rect_2d;
                    ui.scope_builder(egui::UiBuilder::new().max_rect(rect_2d), |ui| {
                        test_context.ui_for_single_view(ui, ctx, self.view_2d);
                    });
                    ui.scope_builder(egui::UiBuilder::new().max_rect(rect_3d), |ui| {
                        test_context.ui_for_single_view(ui, ctx, self.view_3d);
                    });
                });
                test_context.handle_system_commands(ui.ctx());
            });
        harness.run();
        harness
    }

    /// Hovers `pixel` of the camera's image in the 2D view, without anything under the pointer.
    fn hover_pixel(&self, harness: &mut egui_kittest::Harness<'_>, pixel: DVec2) {
        let camera_frame =
            re_tf::TransformFrameIdHash::from_entity_path(&EntityPath::from("world/camera"));
        *self.hovered.lock() = Some(ItemCollection::from_items_and_context([(
            Item::View(self.view_2d),
            Some(ItemContext::TwoD {
                space_2d_target_frame: camera_frame,
                pos: pixel.as_vec2().extend(f32::INFINITY),
            }),
        )]));
        // Views see what was hovered in the previous frame.
        harness.run_steps(2);
    }
}

/// Hovering the edge of the left box near the image border in the 2D view hovers the box,
/// and the hover ray in the 3D view goes from the camera through that edge.
#[test]
fn test_kannala_brandt_hover_front_wide() {
    let calibration = &FRONT_WIDE;
    let scene = Scene::new();
    let left_box = calibration.point_at([0.1, 0.5], 4.0);
    let views = HoverViews::new(
        calibration,
        DVec3::new(1.0, -3.0, -2.0),
        0.5 * left_box,
        DVec3::NEG_Y,
    );
    let mut harness = views.build_harness(calibration);

    // The middle of the leftmost edge of the left box, about 50° off the optical axis.
    let edge_pixel = box_edges(views.box_centers[0], BOX_HALF_SIZE)
        .into_iter()
        .flat_map(|(start, end)| oracle_segment(&scene, calibration, start, end))
        .map(|strip| DVec2::from(strip[strip.len() / 2].map(f64::from)))
        .min_by(|a, b| a.x.total_cmp(&b.x))
        .expect("the left box is visible");
    assert!(
        edge_pixel.x < 0.1 * calibration.resolution[0],
        "{edge_pixel}"
    );

    let rect_2d = *views.rect_2d.lock();
    let screen_from_pixel = f64::from(rect_2d.width()) / calibration.resolution[0];
    let pointer = rect_2d.min + (screen_from_pixel * edge_pixel).as_vec2().to_array().into();
    harness
        .input_mut()
        .events
        .push(egui::Event::PointerMoved(pointer));
    // GPU picking results arrive after rendering.
    for _ in 0..3 {
        harness.render().expect("rendering the harness");
        harness.run();
    }

    let hovered = views
        .test_context
        .selection_state
        .lock()
        .hovered_items()
        .clone();
    let (item, context) = hovered.iter().next().expect("something is hovered");
    assert!(
        matches!(item, Item::DataResult(address) if address.instance_path == InstancePath::instance("world/boxes", 0)),
        "the left box should be hovered: {hovered:?}"
    );
    let Some(ItemContext::TwoD { pos, .. }) = context else {
        panic!("hovering a 2D view gives a 2D context: {context:?}");
    };
    assert!(
        pos.truncate().as_dvec2().distance(edge_pixel) < 0.5,
        "the pointer is at pixel {pos}, not at the edge pixel {edge_pixel}"
    );

    // Keep the hover, but without the hover tooltip covering the 3D view.
    *views.hovered.lock() = Some(hovered);
    harness.input_mut().events.push(egui::Event::PointerGone);
    harness.run();
    harness.snapshot("kannala_brandt_hover_front_wide");
}

/// Hovering the surround image 100° off the optical axis gives a hover ray that points backwards,
/// and hovering its corners, beyond the fold, gives no ray and doesn't panic.
#[test]
fn test_kannala_brandt_hover_surround() {
    let calibration = &SURROUND;
    let views = HoverViews::new(
        calibration,
        // Straight from above, with the camera looking up the screen.
        DVec3::new(0.0, -6.0, 0.5),
        DVec3::new(0.0, 0.0, 0.5),
        DVec3::Z,
    );
    let mut harness = views.build_harness(calibration);

    let theta_d = calibration
        .model()
        .project_normalized(incidence_direction(100.0, 0.0))
        .expect("visible")
        .x;
    let backwards_pixel =
        calibration.principal_point() + DVec2::new(calibration.focal_length * theta_d, 0.0);
    assert!(
        backwards_pixel.x < calibration.resolution[0],
        "{backwards_pixel}"
    );
    views.hover_pixel(&mut harness, backwards_pixel);
    harness.snapshot("kannala_brandt_hover_surround");

    let [w, h] = calibration.resolution;
    for corner in [[0.0, 0.0], [w, 0.0], [0.0, h], [w, h]] {
        views.hover_pixel(&mut harness, DVec2::from(corner));
    }
}

// --- H.264 video ---

/// `tests/assets/video/kb_front_wide_h264.mp4`, made by `tests/python/kannala_brandt/make_video.py`.
const VIDEO_PATH: &str = "tests/assets/video/kb_front_wide_h264.mp4";
const VIDEO_FPS: f64 = 15.0;
const VIDEO_FRAME_COUNT: usize = 30;

/// The checked frames: the first, and one 2/3 s (5.3 m) later.
const VIDEO_FRAMES: [usize; 2] = [0, 10];

/// The camera of the video's `front_wide_scene` (`tests/python/kannala_brandt/scene.py`) at a frame.
///
/// The world is FLU (x forward, y left, z up) with the ground at z = 0.
/// The camera starts 1.5 m above the origin, looks along +x and drives forward at 8 m/s.
fn video_world_from_camera(frame: usize) -> glam::DAffine3 {
    let world_from_rdf = glam::DMat3::from_cols(DVec3::NEG_Y, DVec3::NEG_Z, DVec3::X);
    let time = frame as f64 / VIDEO_FPS;
    glam::DAffine3::from_mat3_translation(
        world_from_rdf,
        DVec3::new(0.0, 0.0, 1.5) + time * DVec3::new(8.0, 0.0, 0.0),
    )
}

/// The video scene's boxes: centers, half sizes, yaw angles in degrees and colors.
fn video_boxes() -> [(DVec3, DVec3, f32, u32); 5] {
    let car_half_size = DVec3::new(2.25, 0.9, 0.75);
    // A car standing on the ground, `azimuth_degrees` right of the camera's heading.
    let car_beside_camera = |azimuth_degrees: f64, distance: f64| {
        let heading = (-azimuth_degrees).to_radians();
        DVec3::new(
            distance * heading.cos(),
            distance * heading.sin(),
            car_half_size.z,
        )
    };
    [
        (DVec3::new(25.0, 0.0, 0.75), car_half_size, 0.0, 0xFF0000FF),
        (DVec3::new(18.0, 3.5, 0.75), car_half_size, 10.0, 0x00C8FFFF),
        (
            DVec3::new(40.0, -3.5, 1.5),
            DVec3::new(6.0, 1.25, 1.5),
            -5.0,
            0xFF00FFFF,
        ),
        (
            car_beside_camera(-57.0, 10.0),
            car_half_size,
            30.0,
            0xFFA000FF,
        ),
        (
            car_beside_camera(56.0, 11.0),
            car_half_size,
            -20.0,
            0x00FF00FF,
        ),
    ]
}

/// The video scene's lane lines and the crossbar 5 m ahead, with their colors.
fn video_lines() -> Vec<([DVec3; 2], u32)> {
    let lanes = [-5.25, -1.75, 1.75, 5.25].map(|y| {
        (
            [DVec3::new(-60.0, y, 0.0), DVec3::new(60.0, y, 0.0)],
            0xFFFFFFFF,
        )
    });
    let crossbar = (
        [DVec3::new(5.0, 30.0, 1.0), DVec3::new(5.0, -30.0, 1.0)],
        0xA050FFFF,
    );
    itertools::chain!(lanes, [crossbar]).collect()
}

/// The video scene's markers: 12 m from the first frame's camera, 4° below its axis, from 58° left to 58° right.
fn video_markers() -> [DVec3; 9] {
    let elevation = 4.0_f64.to_radians();
    [-58.0_f64, -45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0, 58.0].map(|azimuth_degrees| {
        let azimuth = azimuth_degrees.to_radians();
        video_world_from_camera(0).transform_point3(
            12.0 * DVec3::new(
                azimuth.sin() * elevation.cos(),
                elevation.sin(),
                azimuth.cos() * elevation.cos(),
            ),
        )
    })
}

/// Logs the video with a camera pose per frame on `world/camera`.
///
/// Returns the frame timestamps.
fn log_video(test_context: &mut TestContext) -> Vec<i64> {
    crate::video::use_pixi_ffmpeg(test_context);
    let video_path = crate::video::workspace_dir().join(VIDEO_PATH);
    let video = archetypes::AssetVideo::from_file_path(&video_path)
        .expect("the video should be checked out through Git LFS");
    let timestamps = video
        .read_frame_timestamps_nanos()
        .expect("the video should have frame timestamps");
    assert_eq!(timestamps.len(), VIDEO_FRAME_COUNT);

    let timeline = test_context
        .active_timeline()
        .expect("should have an active timeline");
    test_context.log_entity("world/camera", |builder| {
        builder
            .with_archetype_auto_row(TimePoint::STATIC, &video)
            .with_archetype_auto_row(TimePoint::STATIC, &FRONT_WIDE.pinhole())
    });
    test_context.log_entity("world/camera", |mut builder| {
        for (frame, &nanos) in timestamps.iter().enumerate() {
            let world_from_camera = video_world_from_camera(frame);
            builder = builder
                .with_archetype_auto_row(
                    [(timeline, nanos)],
                    &archetypes::VideoFrameReference::new(
                        re_sdk_types::components::VideoTimestamp::from_nanos(nanos),
                    ),
                )
                .with_archetype_auto_row(
                    [(timeline, nanos)],
                    &archetypes::Transform3D::from_translation_mat3x3(
                        world_from_camera.translation.as_vec3(),
                        world_from_camera.matrix3.as_mat3(),
                    ),
                );
        }
        builder
    });
    timestamps
}

/// A harness that gives the video decoder time to catch up.
fn build_video_harness(
    test_context: &TestContext,
    view_id: ViewId,
    size: [f32; 2],
) -> egui_kittest::Harness<'_> {
    let step_dt_seconds = 0.25;
    let max_total_time_seconds = 60.0;
    test_context
        .setup_kittest_for_rendering_3d(size)
        .with_step_dt(step_dt_seconds)
        .with_max_steps((max_total_time_seconds / step_dt_seconds) as u64)
        .build_ui(move |ui| {
            test_context.run_with_single_view(ui, view_id);
            // Decoding happens on another thread, so don't busy loop.
            std::thread::sleep(std::time::Duration::from_millis(20));
        })
}

/// Moves the time cursor to `nanos` and waits for the video frame there.
fn show_video_time(
    test_context: &TestContext,
    harness: &mut egui_kittest::Harness<'_>,
    nanos: i64,
) {
    let timeline = test_context
        .active_timeline()
        .expect("should have an active timeline");
    test_context.send_time_commands(
        test_context.active_store_id(),
        [
            TimeControlCommand::SetActiveTimeline(*timeline.name()),
            TimeControlCommand::SetTime(nanos.into()),
        ],
    );
    harness
        .try_run_realtime()
        .expect("the video frame should decode in time");
}

/// The wireframe boxes, lane lines and crossbar outline the boxes and lanes of the moving video, in two frames.
#[test]
fn test_kannala_brandt_video_front_wide() {
    let mut test_context = TestContext::new_with_view_class::<re_view_spatial::SpatialView2D>();
    let timestamps = log_video(&mut test_context);

    let boxes = video_boxes();
    test_context.log_entity("world/boxes", |builder| {
        builder.with_archetype_auto_row(
            TimePoint::STATIC,
            &archetypes::Boxes3D::from_centers_and_half_sizes(
                boxes.map(|(center, ..)| center.as_vec3().to_array()),
                boxes.map(|(_, half_size, ..)| half_size.as_vec3().to_array()),
            )
            .with_rotation_axis_angles(boxes.map(|(_, _, yaw_degrees, _)| {
                RotationAxisAngle::new([0.0, 0.0, 1.0], Angle::from_degrees(yaw_degrees))
            }))
            .with_colors(boxes.map(|(.., color)| color))
            .with_radii([Radius::new_ui_points(1.0)]),
        )
    });
    let lines = video_lines();
    test_context.log_entity("world/lines", |builder| {
        builder.with_archetype_auto_row(
            TimePoint::STATIC,
            &archetypes::LineStrips3D::new(
                lines
                    .iter()
                    .map(|(points, _)| points.map(|point| point.as_vec3().to_array())),
            )
            .with_colors(lines.iter().map(|&(_, color)| color))
            .with_radii([Radius::new_ui_points(1.0)]),
        )
    });
    test_context.log_entity("world/markers", |builder| {
        builder.with_archetype_auto_row(
            TimePoint::STATIC,
            &archetypes::Points3D::new(video_markers().map(|marker| marker.as_vec3().to_array()))
                .with_colors([0x00FFA0FF_u32])
                .with_radii([Radius::new_ui_points(3.0)]),
        )
    });

    let view_id = setup_view(&mut test_context, FRONT_WIDE.bounds(0.1));
    let size = FRONT_WIDE.snapshot_size;
    let mut harness = build_video_harness(&test_context, view_id, size);
    let snapshot_options =
        crate::video::snapshot_options_for_codec(&re_video::VideoCodec::H264, size.into());
    for frame in VIDEO_FRAMES {
        show_video_time(&test_context, &mut harness, timestamps[frame]);
        harness.snapshot_options(
            format!("kannala_brandt_video_front_wide_{frame}"),
            &snapshot_options,
        );
    }
}

/// How much more magenta than any pixel of the video a marker pixel has to be.
///
/// The video's colors are desaturated, so they stay below this.
const VIDEO_MARKER_FLOOR: f64 = 140.0;

/// Renders magenta crosses at the video markers in the checked frames, either in 3D or in 2D at the oracle pixels.
///
/// Returns the images and the number of crosses in each.
fn render_video_markers(in_3d: bool) -> Vec<(image::RgbaImage, usize)> {
    let calibration = &FRONT_WIDE;
    let mut test_context = TestContext::new_with_view_class::<re_view_spatial::SpatialView2D>();
    let timestamps = log_video(&mut test_context);
    let timeline = test_context
        .active_timeline()
        .expect("should have an active timeline");

    let radii = [Radius::new_ui_points(1.5)];
    let half_arm = 0.5 * MARKER_ARM_PIXELS;
    let mut counts = Vec::new();
    for frame in VIDEO_FRAMES {
        let world_from_camera = video_world_from_camera(frame);
        let camera_from_world = world_from_camera.inverse();
        let [w, h] = calibration.resolution;
        let margin = 2.0 * MARKER_ARM_PIXELS;
        let visible = video_markers()
            .into_iter()
            .filter_map(|marker| {
                let in_camera = camera_from_world.transform_point3(marker);
                let pixel = calibration.pixel(in_camera)?;
                ((margin..w - margin).contains(&pixel.x) && (margin..h - margin).contains(&pixel.y))
                    .then_some((in_camera, pixel))
            })
            .collect::<Vec<_>>();
        counts.push(visible.len());

        let time = [(timeline, timestamps[frame])];
        if in_3d {
            let arms = visible.iter().flat_map(|&(in_camera, _)| {
                // Arms perpendicular to the ray, about `MARKER_ARM_PIXELS` long on the image.
                let ray = in_camera.normalize();
                let horizontal = ray.cross(DVec3::Y).normalize();
                let vertical = ray.cross(horizontal);
                let half_arm = half_arm / calibration.focal_length * in_camera.length();
                [horizontal, vertical].map(|axis| {
                    [-1.0, 1.0].map(|sign| {
                        world_from_camera
                            .transform_point3(in_camera + sign * half_arm * axis)
                            .as_vec3()
                            .to_array()
                    })
                })
            });
            test_context.log_entity("world/markers", |builder| {
                builder.with_archetype_auto_row(
                    time,
                    &archetypes::LineStrips3D::new(arms)
                        .with_colors([MARKER_COLOR])
                        .with_radii(radii),
                )
            });
        } else {
            let arms = visible.iter().flat_map(|&(_, pixel)| {
                [DVec2::X, DVec2::Y].map(|axis| {
                    [-1.0, 1.0].map(|sign| (pixel + sign * half_arm * axis).as_vec2().to_array())
                })
            });
            test_context.log_entity("world/camera/markers", |builder| {
                builder.with_archetype_auto_row(
                    time,
                    &archetypes::LineStrips2D::new(arms)
                        .with_colors([MARKER_COLOR])
                        .with_radii(radii),
                )
            });
        }
    }

    let view_id = setup_view(&mut test_context, calibration.bounds(0.0));
    let mut harness = build_video_harness(&test_context, view_id, calibration.snapshot_size);
    std::iter::zip(VIDEO_FRAMES, counts)
        .map(|(frame, count)| {
            show_video_time(&test_context, &mut harness, timestamps[frame]);
            (harness.render().expect("rendering the harness"), count)
        })
        .collect()
}

/// In two frames of the video, the centroids of 3D marker crosses drawn over it are
/// within 1 screen pixel of 2D ones at their Kannala-Brandt pixels.
#[test]
fn test_kannala_brandt_video_pixels_front_wide() {
    let warped = render_video_markers(true);
    let expected = render_video_markers(false);
    for (frame, ((warped, count), (expected, _))) in
        std::iter::zip(VIDEO_FRAMES, std::iter::zip(warped, expected))
    {
        let warped = marker_centroids_above(&warped, VIDEO_MARKER_FLOOR);
        let expected = marker_centroids_above(&expected, VIDEO_MARKER_FLOOR);
        assert!(
            count >= 5,
            "frame {frame}: only {count} markers are in the image"
        );
        assert_eq!(
            expected.len(),
            count,
            "frame {frame}: every oracle cross is a separate blob"
        );
        assert_eq!(
            warped.len(),
            count,
            "frame {frame}: every warped 3D cross is a separate blob"
        );

        let max_error = max_nearest_distance(&expected, &warped);
        eprintln!("video frame {frame}: max marker centroid error {max_error:.3} screen px");
        assert!(
            max_error < 1.0,
            "video frame {frame}: warped 3D markers are {max_error:.3} screen px away from the Kannala-Brandt pixels"
        );
    }
}
