//! Drawing 3D content into the 2D view of a Kannala-Brandt (`OpenCV` fisheye) camera.
//!
//! The 2D view of a pinhole camera draws 3D content with a virtual pinhole camera.
//! A Kannala-Brandt camera is drawn the same way, but every vertex is first moved along its ray with the
//! camera-space warp of [`KannalaBrandt::warp_camera_point`], so the pinhole projection of the moved vertex
//! lands on the Kannala-Brandt pixel of the original one.
//! Straight lines become curves under this warp, so line strips are subdivided before they are warped.

use std::sync::atomic::{AtomicUsize, Ordering};

use glam::{DAffine3, DVec2, DVec3, Vec3};
use re_camera_models::{KannalaBrandt, boundary_crossing, incidence_angle};
use re_renderer::renderer::LineStripFlags;

/// Line strips are subdivided until the drawn chords deviate at most this much from the true curve.
const MAX_CHORD_ERROR_IN_PIXELS: f64 = 0.25;

/// Each subdivision level halves a segment, so this limits a single segment to `2^10` pieces.
const MAX_SUBDIVISION_DEPTH: u32 = 10;

/// Maximum number of vertices that subdivision may add per view and frame.
const SUBDIVISION_VERTEX_BUDGET: usize = 1_000_000;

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

    /// `(fx, fy)` in pixels, to measure chord errors.
    focal_length: DVec2,

    remaining_subdivision_vertices: AtomicUsize,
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
            focal_length,
            remaining_subdivision_vertices: AtomicUsize::new(SUBDIVISION_VERTEX_BUDGET),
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

    /// Warps many points of an object that `view_from_obj` places in the view's target space.
    ///
    /// Yields `None` for the points that [`Self::warp_point`] rejects.
    pub fn warp_points<'a>(
        &'a self,
        view_from_obj: glam::Affine3A,
        points_in_obj: impl IntoIterator<Item = Vec3> + 'a,
    ) -> impl Iterator<Item = Option<Vec3>> + 'a {
        let camera_from_obj = self.camera_from_view * view_from_obj.as_daffine3();
        points_in_obj.into_iter().map(move |point| {
            self.warp_camera_point(camera_from_obj.transform_point3(point.as_dvec3()))
        })
    }

    /// Subdivides, clips and warps a line strip given in the view's target space.
    ///
    /// The strip is clipped at [`Self::theta_view`], so it may fall apart into several strips,
    /// or none at all if it is entirely out of view.
    /// Each returned strip has at least two vertices, unless the input was a single visible point.
    pub fn warp_line_strip(
        &self,
        points_in_view: impl IntoIterator<Item = Vec3>,
    ) -> Vec<Vec<Vec3>> {
        self.warp_line_strip_and_ends(points_in_view).strips
    }

    /// Like [`Self::warp_line_strip`], but also adapts the strip's flags to each resulting strip.
    ///
    /// Caps at the start or end of the input strip are only kept on the strips that still contain that end,
    /// so no caps are drawn where the strip is clipped.
    pub fn warp_line_strip_with_flags(
        &self,
        points_in_view: impl IntoIterator<Item = Vec3>,
        flags: LineStripFlags,
    ) -> impl Iterator<Item = (Vec<Vec3>, LineStripFlags)> {
        let WarpedLineStrip {
            strips,
            start_is_visible,
            end_is_visible,
        } = self.warp_line_strip_and_ends(points_in_view);

        let last_index = strips.len().saturating_sub(1);
        strips.into_iter().enumerate().map(move |(index, strip)| {
            let mut strip_flags = flags;
            if index != 0 || !start_is_visible {
                strip_flags.remove(
                    LineStripFlags::STRIP_FLAG_CAP_START_TRIANGLE
                        | LineStripFlags::STRIP_FLAG_CAP_START_ROUND
                        | LineStripFlags::STRIP_FLAG_CAP_START_EXTEND_OUTWARDS,
                );
            }
            if index != last_index || !end_is_visible {
                strip_flags.remove(
                    LineStripFlags::STRIP_FLAG_CAP_END_TRIANGLE
                        | LineStripFlags::STRIP_FLAG_CAP_END_ROUND
                        | LineStripFlags::STRIP_FLAG_CAP_END_EXTEND_OUTWARDS,
                );
            }
            (strip, strip_flags)
        })
    }

    fn warp_line_strip_and_ends(
        &self,
        points_in_view: impl IntoIterator<Item = Vec3>,
    ) -> WarpedLineStrip {
        let mut points_in_camera = points_in_view
            .into_iter()
            .map(|point| self.camera_from_view.transform_point3(point.as_dvec3()));

        let Some(first) = points_in_camera.next() else {
            return WarpedLineStrip::default();
        };
        let start_is_visible = self.is_visible(first);

        let mut collector = StripCollector::default();
        let mut previous = first;
        let mut is_single_point = true;
        for point in points_in_camera {
            is_single_point = false;
            self.warp_segment(previous, point, &mut collector);
            previous = point;
        }

        if is_single_point {
            return WarpedLineStrip {
                strips: self
                    .warp_camera_point(first)
                    .map(|warped| vec![vec![warped]])
                    .unwrap_or_default(),
                start_is_visible,
                end_is_visible: start_is_visible,
            };
        }

        WarpedLineStrip {
            strips: collector.finish(),
            start_is_visible,
            end_is_visible: self.is_visible(previous),
        }
    }

    fn is_visible(&self, point_in_camera: DVec3) -> bool {
        incidence_angle(point_in_camera).is_some_and(|theta| theta <= self.theta_view)
    }

    fn warp_camera_point(&self, point_in_camera: DVec3) -> Option<Vec3> {
        let warped = self
            .model
            .warp_camera_point(point_in_camera, self.theta_view)?;
        Some(self.view_from_camera.transform_point3(warped).as_vec3())
    }

    /// The pixel offset of a camera-space point from the principal point.
    fn pixel(&self, point_in_camera: DVec3) -> Option<DVec2> {
        Some(self.model.project_normalized(point_in_camera)? * self.focal_length)
    }

    fn warp_segment(&self, start: DVec3, end: DVec3, collector: &mut StripCollector) {
        // The incidence angle along a line has at most one extremum, so splitting there leaves
        // pieces whose incidence angle changes monotonically, and which cross the view limit at most once.
        if let Some(t) = incidence_angle_extremum(start, end) {
            let extremum = start.lerp(end, t);
            self.warp_monotone_segment(start, extremum, collector);
            self.warp_monotone_segment(extremum, end, collector);
        } else {
            self.warp_monotone_segment(start, end, collector);
        }
    }

    fn warp_monotone_segment(&self, start: DVec3, end: DVec3, collector: &mut StripCollector) {
        match (self.is_visible(start), self.is_visible(end)) {
            (true, true) => {
                self.start_strip_at(start, collector);
                self.subdivide(start, end, 0, collector);
            }
            (true, false) => {
                let crossing = boundary_crossing(start, end, self.theta_view);
                self.start_strip_at(start, collector);
                self.subdivide(start, crossing, 0, collector);
                collector.end_strip();
            }
            (false, true) => {
                let crossing = boundary_crossing(end, start, self.theta_view);
                collector.end_strip();
                self.start_strip_at(crossing, collector);
                self.subdivide(crossing, end, 0, collector);
            }
            (false, false) => collector.end_strip(),
        }
    }

    fn start_strip_at(&self, point_in_camera: DVec3, collector: &mut StripCollector) {
        if collector.current.is_empty() {
            collector.push(self.warp_camera_point(point_in_camera));
        }
    }

    /// Adds the warped vertices after `start` up to and including `end`, both of which must be visible.
    fn subdivide(&self, start: DVec3, end: DVec3, depth: u32, collector: &mut StripCollector) {
        let midpoint = start.midpoint(end);
        if depth < MAX_SUBDIVISION_DEPTH
            && let (Some(start_pixel), Some(midpoint_pixel), Some(end_pixel)) =
                (self.pixel(start), self.pixel(midpoint), self.pixel(end))
            && distance_to_segment(midpoint_pixel, start_pixel, end_pixel)
                > MAX_CHORD_ERROR_IN_PIXELS
            && self.take_subdivision_vertex()
        {
            self.subdivide(start, midpoint, depth + 1, collector);
            self.subdivide(midpoint, end, depth + 1, collector);
        } else {
            collector.push(self.warp_camera_point(end));
        }
    }

    fn take_subdivision_vertex(&self) -> bool {
        let has_budget = self
            .remaining_subdivision_vertices
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |remaining| {
                remaining.checked_sub(1)
            })
            .is_ok();
        if !has_budget {
            re_log::warn_once!(
                "Too many vertices for lines in the view of a Kannala-Brandt camera; lines may be drawn less curved than they should."
            );
        }
        has_budget
    }
}

#[derive(Default)]
struct WarpedLineStrip {
    strips: Vec<Vec<Vec3>>,
    start_is_visible: bool,
    end_is_visible: bool,
}

#[derive(Default)]
struct StripCollector {
    strips: Vec<Vec<Vec3>>,
    current: Vec<Vec3>,
}

impl StripCollector {
    fn push(&mut self, point: Option<Vec3>) {
        // Points that are visible by their incidence angle may still fail to warp, e.g. if their distance overflows.
        if let Some(point) = point {
            self.current.push(point);
        }
    }

    fn end_strip(&mut self) {
        let strip = std::mem::take(&mut self.current);
        if strip.len() >= 2 {
            self.strips.push(strip);
        }
    }

    fn finish(mut self) -> Vec<Vec<Vec3>> {
        self.end_strip();
        self.strips
    }
}

/// The parameter `t` in `(0, 1)` at which the incidence angle along `start + t · (end - start)` has its extremum.
///
/// With `p(t) = a + t·d`, the derivative of `cos θ = p.z / |p|` vanishes where
/// `d.z·|p|² = p.z·(p·d)`, which is linear in `t`.
fn incidence_angle_extremum(start: DVec3, end: DVec3) -> Option<f64> {
    let a = start;
    let d = end - start;
    let denominator = d.z * a.dot(d) - a.z * d.dot(d);
    let t = (a.z * a.dot(d) - d.z * a.dot(a)) / denominator;
    (t.is_finite() && 0.0 < t && t < 1.0).then_some(t)
}

fn distance_to_segment(point: DVec2, start: DVec2, end: DVec2) -> f64 {
    let direction = end - start;
    let length_squared = direction.length_squared();
    let t = if length_squared > 0.0 {
        ((point - start).dot(direction) / length_squared).clamp(0.0, 1.0)
    } else {
        0.0
    };
    point.distance(start + t * direction)
}

/// Converts a line radius for a batch whose transform changes from `world_from_obj` to identity.
///
/// Radii in scene units are scaled with the transform, matching how the line renderer applies it.
/// Radii in UI points stay unchanged.
pub fn radius_without_transform(
    radius: re_renderer::Size,
    world_from_obj: glam::Affine3A,
) -> re_renderer::Size {
    scale_scene_radius(radius, average_scale(world_from_obj))
}

/// The average scale that the renderer applies to radii in scene units of a batch with this transform.
pub fn average_scale(world_from_obj: glam::Affine3A) -> f32 {
    let scale = glam::vec3(
        world_from_obj.matrix3.x_axis.length(),
        world_from_obj.matrix3.y_axis.length(),
        world_from_obj.matrix3.z_axis.length(),
    );
    scale.element_product().cbrt()
}

/// Scales a radius in scene units, leaving radii in UI points unchanged.
#[inline]
pub fn scale_scene_radius(radius: re_renderer::Size, scale: f32) -> re_renderer::Size {
    match radius.scene_units() {
        Some(scene_units) => re_renderer::Size::new_scene_units(scene_units * scale),
        None => radius,
    }
}

#[cfg(test)]
impl CameraWarp {
    /// The `rear_side` calibration, whose view ends where its distortion folds over at 50.8°.
    ///
    /// View space is the camera's RDF space.
    pub(crate) fn rear_side_for_tests() -> Self {
        let model =
            KannalaBrandt::new([-0.020, -0.300, 0.800, -0.800]).expect("finite coefficients");
        Self::new(
            model,
            DAffine3::IDENTITY,
            DVec2::splat(800.0),
            DVec2::new(485.0, 147.0),
            None,
        )
        .expect("valid warp")
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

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

    const SURROUND: Calibration = Calibration {
        k: [0.068, 0.002, 0.004, -0.0017],
        focal_length: 198.0,
        principal_point: DVec2::new(416.0, 288.0),
        resolution: DVec2::new(832.0, 576.0),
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

    /// The pixel offset at which the pinhole camera that draws the view shows a warped vertex.
    fn pinhole_pixel(calibration: &Calibration, warped: Vec3) -> DVec2 {
        let warped = warped.as_dvec3();
        warped.truncate() / warped.z * calibration.focal_length
    }

    /// The incidence angle of the original point that a warped vertex was warped from.
    fn original_incidence_angle(calibration: &Calibration, warped: Vec3) -> f64 {
        let warped = warped.as_dvec3();
        let theta_d = warped.truncate().length() / warped.z;
        model(calibration)
            .theta_from_theta_d(theta_d)
            .expect("warped vertices have a valid incidence angle")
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
    fn line_spanning_100_degrees_stays_within_chord_error() {
        let calibration = &FRONT_WIDE;
        let model = model(calibration);
        let warp = warp(calibration, Some(calibration.resolution));

        let start = 2.0 * direction(50.0, 180.0) + glam::vec3(0.0, 0.3, 0.0);
        let end = 2.0 * direction(50.0, 0.0) + glam::vec3(0.0, 0.3, 0.0);
        let strips = warp.warp_line_strip([start, end]);
        assert_eq!(strips.len(), 1);
        let polyline: Vec<DVec2> = strips[0]
            .iter()
            .map(|&vertex| pinhole_pixel(calibration, vertex))
            .collect();
        assert!(polyline.len() > 2, "the curve must be subdivided");

        let mut max_error: f64 = 0.0;
        for i in 0..=10_000 {
            let point = start.as_dvec3().lerp(end.as_dvec3(), i as f64 / 10_000.0);
            let true_pixel =
                model.project_normalized(point).expect("visible") * calibration.focal_length;
            let error = polyline
                .windows(2)
                .map(|chord| distance_to_segment(true_pixel, chord[0], chord[1]))
                .fold(f64::INFINITY, f64::min);
            max_error = max_error.max(error);
        }
        assert!(max_error < 0.25, "max error {max_error} px");
    }

    #[test]
    fn line_beyond_the_fold_is_clipped_at_the_fold() {
        let calibration = &REAR_SIDE;
        // Without a resolution, the view limit is the fold angle.
        let warp = warp(calibration, None);
        let fold_angle = model(calibration).fold_angle().expect("rear_side folds");
        assert!((fold_angle.to_degrees() - 50.8).abs() < 0.05);
        assert_eq!(warp.theta_view(), fold_angle);

        let strips = warp.warp_line_strip([direction(30.0, 20.0), direction(80.0, 20.0)]);
        assert_eq!(strips.len(), 1);

        let angles: Vec<f64> = strips[0]
            .iter()
            .map(|&vertex| original_incidence_angle(calibration, vertex))
            .collect();
        assert!((angles[0].to_degrees() - 30.0).abs() < 1e-3);
        let last_angle = angles.last().expect("non-empty strip").to_degrees();
        assert!(
            (last_angle - fold_angle.to_degrees()).abs() < 0.01,
            "clipped at {last_angle}°"
        );
        assert!(angles.iter().all(|&theta| theta <= fold_angle + 1e-9));
    }

    #[test]
    fn strip_that_leaves_and_reenters_the_view_is_split() {
        let calibration = &REAR_SIDE;
        let warp = warp(calibration, None);

        let strips = warp.warp_line_strip([
            direction(20.0, 0.0),
            direction(70.0, 0.0),
            direction(20.0, 90.0),
        ]);
        assert_eq!(strips.len(), 2);
        for strip in &strips {
            assert!(strip.len() >= 2);
            for &vertex in strip {
                assert!(original_incidence_angle(calibration, vertex) <= warp.theta_view() + 1e-9);
            }
        }
    }

    #[test]
    fn segment_passing_behind_a_surround_camera_is_split() {
        let calibration = &SURROUND;
        let warp = warp(calibration, Some(calibration.resolution));
        assert!(warp.theta_view() > PI / 2.0, "surround sees behind itself");

        // Both ends are visible at 101°, but the segment passes straight behind the camera.
        let strips =
            warp.warp_line_strip([glam::vec3(1.0, 0.0, -0.2), glam::vec3(-1.0, 0.0, -0.2)]);
        assert_eq!(strips.len(), 2);
        for &vertex in strips.iter().flatten() {
            assert!(
                vertex.z > 0.0,
                "warped vertices are in front of the drawing camera"
            );
        }
    }

    #[test]
    fn caps_are_dropped_where_a_strip_is_clipped() {
        let calibration = &REAR_SIDE;
        let warp = warp(calibration, None);
        let arrow_flags = LineStripFlags::STRIP_FLAG_CAP_START_ROUND
            | LineStripFlags::STRIP_FLAG_CAP_END_TRIANGLE
            | LineStripFlags::STRIP_FLAG_COLOR_GRADIENT;

        let visible: Vec<_> = warp
            .warp_line_strip_with_flags([direction(10.0, 0.0), direction(40.0, 0.0)], arrow_flags)
            .collect();
        assert_eq!(visible.len(), 1);
        assert_eq!(visible[0].1.bits(), arrow_flags.bits());

        // Leaves and re-enters the view: the start cap stays on the first strip, the end cap on the last.
        let split: Vec<_> = warp
            .warp_line_strip_with_flags(
                [
                    direction(20.0, 0.0),
                    direction(70.0, 0.0),
                    direction(20.0, 90.0),
                ],
                arrow_flags,
            )
            .map(|(_, flags)| flags.bits())
            .collect();
        assert_eq!(
            split,
            [
                (LineStripFlags::STRIP_FLAG_CAP_START_ROUND
                    | LineStripFlags::STRIP_FLAG_COLOR_GRADIENT)
                    .bits(),
                (LineStripFlags::STRIP_FLAG_CAP_END_TRIANGLE
                    | LineStripFlags::STRIP_FLAG_COLOR_GRADIENT)
                    .bits(),
            ]
        );

        // Starts outside the view, so only the end cap is kept.
        let clipped: Vec<_> = warp
            .warp_line_strip_with_flags([direction(70.0, 0.0), direction(10.0, 0.0)], arrow_flags)
            .map(|(_, flags)| flags.bits())
            .collect();
        assert_eq!(
            clipped,
            [(LineStripFlags::STRIP_FLAG_CAP_END_TRIANGLE
                | LineStripFlags::STRIP_FLAG_COLOR_GRADIENT)
                .bits()]
        );
    }

    #[test]
    fn content_beyond_the_view_limit_has_no_vertices() {
        let calibration = &REAR_SIDE;
        let warp = warp(calibration, None);

        assert!(warp.warp_point(direction(60.0, 45.0)).is_none());
        assert!(warp.warp_point(direction(170.0, 45.0)).is_none());
        assert!(warp.warp_point(Vec3::ZERO).is_none());
        assert!(warp.warp_point(direction(40.0, 45.0)).is_some());

        assert!(
            warp.warp_line_strip([direction(60.0, 0.0), direction(70.0, 90.0)])
                .is_empty()
        );
        assert!(warp.warp_line_strip([direction(60.0, 0.0)]).is_empty());
        assert_eq!(warp.warp_line_strip([direction(40.0, 0.0)]).len(), 1);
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

    /// A non-trivial object transform, and its inverse to place test points in object space.
    fn world_from_obj() -> (glam::Affine3A, glam::Affine3A) {
        let world_from_obj = glam::Affine3A::from_scale_rotation_translation(
            glam::Vec3::splat(2.0),
            glam::Quat::from_rotation_y(0.3),
            glam::vec3(1.0, -2.0, 0.5),
        );
        (world_from_obj, world_from_obj.inverse())
    }

    #[test]
    fn points_beyond_the_fold_are_rejected() {
        let calibration = &REAR_SIDE;
        let warp = warp(calibration, None);
        let (world_from_obj, obj_from_world) = world_from_obj();

        let thetas = [10.0, 30.0, 50.0, 51.0, 60.0, 89.0, 90.0];
        let points_in_obj =
            thetas.map(|theta| obj_from_world.transform_point3(4.0 * direction(theta, 120.0)));
        let visible: Vec<bool> = warp
            .warp_points(world_from_obj, points_in_obj)
            .map(|warped| warped.is_some())
            .collect();
        assert_eq!(visible, [true, true, true, false, false, false, false]);
    }

    #[test]
    fn surround_points_behind_the_camera_land_on_kannala_brandt_pixels() {
        let calibration = &SURROUND;
        let model = model(calibration);
        let warp = warp(calibration, Some(calibration.resolution));
        let (world_from_obj, obj_from_world) = world_from_obj();

        let points_in_camera = [
            3.0 * direction(95.0, 0.0),
            1.5 * direction(100.0, 135.0),
            5.0 * direction(108.0, 250.0),
            2.0 * direction(112.0, 300.0),
        ];
        let points_in_obj = points_in_camera.map(|point| obj_from_world.transform_point3(point));
        for (point_in_camera, warped) in itertools::izip!(
            points_in_camera,
            warp.warp_points(world_from_obj, points_in_obj)
        ) {
            assert!(point_in_camera.z < 0.0);
            let warped = warped.expect("within the surround view");
            assert!(warped.z > 0.0, "in front of the drawing camera");
            let expected = model
                .project_normalized(point_in_camera.as_dvec3())
                .expect("visible")
                * calibration.focal_length;
            let error = (pinhole_pixel(calibration, warped) - expected).length();
            assert!(error < 1e-3, "{error} px off for {point_in_camera}");
        }

        // Beyond the view limit, close to straight behind the camera.
        let behind = obj_from_world.transform_point3(direction(150.0, 0.0));
        assert_eq!(
            warp.warp_points(world_from_obj, [behind]).next(),
            Some(None)
        );
    }

    /// Point clouds are warped on the CPU every frame, so this must stay cheap.
    #[test]
    fn warping_100k_points_stays_within_budget() {
        // The target is 5 ms; the hard limit leaves room for busy machines.
        const TARGET: std::time::Duration = std::time::Duration::from_millis(5);
        const BUDGET: std::time::Duration = std::time::Duration::from_millis(15);

        let calibration = &SURROUND;
        let warp = warp(calibration, Some(calibration.resolution));
        let (world_from_obj, _) = world_from_obj();
        let points: Vec<Vec3> = (0..100_000)
            .map(|i| {
                let i = i as f32;
                glam::vec3(
                    (i * 0.37).sin() * 5.0,
                    (i * 0.11).cos() * 3.0,
                    (i * 0.07).sin() * 4.0,
                )
            })
            .collect();

        let mut fastest = std::time::Duration::MAX;
        let mut num_visible = 0;
        for _ in 0..5 {
            let start = std::time::Instant::now();
            let warped: Vec<Vec3> = warp
                .warp_points(world_from_obj, points.iter().copied())
                .flatten()
                .collect();
            fastest = fastest.min(start.elapsed());
            num_visible = std::hint::black_box(warped).len();
        }
        assert!(num_visible > 0);

        eprintln!("Warping 100k points took {fastest:?} ({num_visible} visible)");
        if fastest > TARGET {
            eprintln!("Warning: warping 100k points took longer than the {TARGET:?} target");
        }
        // Debug builds and shared CI machines are too slow or noisy for a hard limit.
        if fastest > BUDGET {
            if cfg!(debug_assertions) || std::env::var_os("CI").is_some() {
                eprintln!("Warning: warping 100k points took longer than {BUDGET:?}");
            } else {
                panic!("Warping 100k points took {fastest:?}, more than {BUDGET:?}");
            }
        }
    }

    #[test]
    fn radius_in_scene_units_follows_the_removed_transform() {
        let world_from_obj = glam::Affine3A::from_scale(glam::vec3(2.0, 4.0, 8.0));
        let radius =
            radius_without_transform(re_renderer::Size::new_scene_units(1.5), world_from_obj);
        assert!((radius.scene_units().expect("scene units") - 6.0).abs() < 1e-5);

        let ui_radius = re_renderer::Size::new_ui_points(2.0);
        assert_eq!(
            radius_without_transform(ui_radius, world_from_obj),
            ui_radius
        );
    }
}
