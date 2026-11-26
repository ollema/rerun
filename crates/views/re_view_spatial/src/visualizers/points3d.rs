use std::sync::Arc;

use itertools::Itertools as _;
use nohash_hasher::IntMap;
use parking_lot::Mutex;
use re_byte_size::SizeBytes as _;
use re_entity_db::EntityDb;
use re_log_types::hash::Hash64;
use re_renderer::{
    LineDrawableBuilder, PickingLayerInstanceId, PointCloudBuilder, PositionRadius, SortOrderCache,
};
use re_sdk_types::Archetype as _;
use re_sdk_types::ArrowString;
use re_sdk_types::archetypes::Points3D;
use re_sdk_types::components::{
    ClassId, Color, KeypointId, PointShading, Position3D, Radius, ShowLabels,
};
use re_sdk_types::reflection::Enum as _;
use re_view::{process_color_slice, process_keypoint_slices};
use re_viewer_context::{
    Cache, IdentifiedViewSystem, QueryContext, ViewClass as _, ViewContext, ViewContextCollection,
    ViewQuery, ViewSystemExecutionError, VisualizerExecutionOutput, VisualizerQueryInfo,
    VisualizerSystem, typed_fallback_for,
};

use super::utilities::{LabeledBatch, average_scale, scale_scene_radius};
use super::{CameraWarp, Keypoints, SpatialViewVisualizerData, process_labels_3d};
use crate::SpaceKind;
use crate::contexts::SpatialSceneVisualizerInstructionContext;
use crate::visualizers::{load_keypoint_connections, process_radius_slice};

// ---

#[derive(Default)]
pub struct Points3DVisualizer;

struct Points3DComponentData<'a> {
    index: (re_log_types::TimeInt, re_chunk_store::RowId),
    query_result_hash: Hash64,

    // Point of views
    positions: &'a [Position3D],

    // Clamped to edge
    colors: &'a [Color],
    radii: &'a [Radius],
    labels: Vec<ArrowString>,
    keypoint_ids: &'a [KeypointId],
    class_ids: &'a [ClassId],

    // Non-repeated
    show_labels: Option<ShowLabels>,
    point_shading: Option<PointShading>,
}

/// Processed/computed point cloud data ready for rendering.
///
/// This bundles together the results of processing raw component data
/// (computing annotations, colors, radii, bounding boxes, etc.)
/// so that it can be memoized based on `data.query_hash`.
#[derive(re_byte_size::SizeBytes)]
struct Points3DCpu {
    position_radii: Vec<PositionRadius>,

    #[size_bytes(ignore)] // Lives entirely on the stack.
    robust_bounds: re_renderer::RobustBounds,

    picking_ids: Vec<PickingLayerInstanceId>,
    keypoints: Keypoints,
    colors: Vec<egui::Color32>,

    /// Whether any point has a non-opaque color, requiring alpha-blended rendering.
    has_transparency: bool,

    /// Scratch buffers holding the back-to-front point ordering across frames.
    ///
    /// Each instance transform has its own cache, which tracks ordering per rendered view.
    sort_order_caches: Mutex<Vec<SortOrderCache>>,
}

impl Points3DCpu {
    fn compute(
        ctx: &QueryContext<'_>,
        entity_path: &re_log_types::EntityPath,
        query: &ViewQuery<'_>,
        data: &Points3DComponentData<'_>,
    ) -> Self {
        let num_instances = data.positions.len();
        re_tracing::profile_function!(num_instances.to_string());

        let picking_ids = {
            re_tracing::profile_scope_if!(100_000 < num_instances, "picking_ids");
            (0..num_instances)
                .map(|i| PickingLayerInstanceId(i as _))
                .collect_vec()
        };
        let keypoints = process_keypoint_slices(
            query.latest_at,
            num_instances,
            data.positions.iter().map(|p| p.0.into()),
            data.keypoint_ids,
            data.class_ids,
        );

        let positions: &[glam::Vec3] = bytemuck::cast_slice(data.positions);

        let robust_bounds = {
            re_tracing::profile_scope_if!(100_000 < num_instances, "bounding_box");
            re_renderer::RobustBounds::from_points(positions)
        };

        let radii = process_radius_slice(
            ctx,
            entity_path,
            num_instances,
            data.radii,
            Points3D::descriptor_radii().component,
        );
        let colors = process_color_slice(
            ctx,
            Points3D::descriptor_colors().component,
            num_instances,
            data.colors,
        );

        let position_radii = PositionRadius::from_many(positions, &radii);

        let has_transparency = colors.iter().any(|c| !c.is_opaque());

        Self {
            position_radii,
            robust_bounds,
            picking_ids,
            keypoints,
            colors,
            has_transparency,
            sort_order_caches: Mutex::new(Vec::new()),
        }
    }

    fn sort_order_cache(&self, transform_index: usize) -> SortOrderCache {
        let mut caches = self.sort_order_caches.lock();
        caches.resize_with(transform_index + 1, SortOrderCache::default);
        caches[transform_index].clone()
    }
}

/// The visible points of a point cloud, warped into the 2D view of a Kannala-Brandt camera.
struct WarpedPoints {
    position_radii: Vec<PositionRadius>,
    colors: Vec<egui::Color32>,

    /// Instance ids of the visible points, ascending.
    picking_ids: Vec<PickingLayerInstanceId>,

    bounds: re_renderer::RobustBounds,
}

impl WarpedPoints {
    fn new(camera_warp: &CameraWarp, world_from_obj: glam::Affine3A, cpu: &Points3DCpu) -> Self {
        re_tracing::profile_function!();

        let radius_scale = average_scale(world_from_obj);
        let mut position_radii = Vec::with_capacity(cpu.position_radii.len());
        let mut colors = Vec::with_capacity(cpu.position_radii.len());
        let mut picking_ids = Vec::with_capacity(cpu.position_radii.len());

        let warped_positions = camera_warp.warp_points(
            world_from_obj,
            cpu.position_radii.iter().map(|point| point.pos),
        );
        for (index, (point, warped_position)) in
            std::iter::zip(&cpu.position_radii, warped_positions).enumerate()
        {
            let Some(pos) = warped_position else {
                continue;
            };
            position_radii.push(PositionRadius {
                pos,
                radius: scale_scene_radius(point.radius, radius_scale),
            });
            colors.push(
                cpu.colors
                    .get(index)
                    .or_else(|| cpu.colors.last())
                    .copied()
                    .unwrap_or(egui::Color32::WHITE),
            );
            picking_ids.push(cpu.picking_ids[index]);
        }

        let positions = position_radii.iter().map(|point| point.pos).collect_vec();
        let bounds = re_renderer::RobustBounds::from_points(&positions);

        Self {
            position_radii,
            colors,
            picking_ids,
            bounds,
        }
    }

    /// The index of an instance among the visible points, if it is visible.
    fn point_index(&self, instance: u64) -> Option<usize> {
        self.picking_ids
            .binary_search_by_key(&instance, |id| id.0)
            .ok()
    }
}

// --- Points3DCache ---

struct Points3DCacheEntry {
    cpu: Arc<Points3DCpu>,
    last_used_generation: u64,
}

/// Caches [`Points3DCpu`] to avoid recomputing annotations, colors, radii, etc. every frame.
#[derive(Default)]
pub struct Points3DCache {
    cache: IntMap<Hash64, Points3DCacheEntry>,
    generation: u64,
}

impl Points3DCache {
    fn entry(&mut self, key: Hash64, compute: impl FnOnce() -> Points3DCpu) -> Arc<Points3DCpu> {
        let entry = self.cache.entry(key).or_insert_with(|| Points3DCacheEntry {
            cpu: Arc::new(compute()),
            last_used_generation: 0,
        });
        entry.last_used_generation = self.generation;
        entry.cpu.clone()
    }
}

impl Cache for Points3DCache {
    fn name(&self) -> &'static str {
        "Points3DCache"
    }

    fn begin_frame(&mut self) {
        self.cache
            .retain(|_, entry| entry.last_used_generation == self.generation);
        self.generation += 1;
    }

    fn purge_memory(&mut self) {
        self.cache.clear();
    }

    fn on_store_events(
        &mut self,
        _events: &[&re_chunk_store::ChunkStoreEvent],
        _entity_db: &EntityDb,
    ) {
    }
}

impl re_byte_size::SizeBytes for Points3DCache {
    fn heap_size_bytes(&self) -> u64 {
        let Self {
            cache,
            generation: _,
        } = self;
        // Count the underlying data of the Arc directly instead of weighing active
        cache
            .values()
            .map(|entry| {
                entry.cpu.as_ref().heap_size_bytes() + std::mem::size_of_val(&entry.cpu) as u64
            })
            .sum::<u64>()
            + (cache.capacity() * std::mem::size_of::<(Hash64, Points3DCacheEntry)>()) as u64
    }
}

impl re_byte_size::MemUsageTreeCapture for Points3DCache {
    fn capture_mem_usage_tree(&self) -> re_byte_size::MemUsageTree {
        re_byte_size::MemUsageTree::Bytes(self.total_size_bytes())
    }
}

// NOTE: Do not put profile scopes in these methods. They are called for all entities and all
// timestamps within a time range -- it's _a lot_.
impl Points3DVisualizer {
    fn process_data<'a>(
        view_data: &mut SpatialViewVisualizerData,
        ctx: &QueryContext<'_>,
        point_builder: &mut PointCloudBuilder<'_>,
        line_builder: &mut LineDrawableBuilder<'_>,
        query: &ViewQuery<'_>,
        ent_context: &SpatialSceneVisualizerInstructionContext<'_>,
        data: impl Iterator<Item = Points3DComponentData<'a>>,
    ) -> Result<(), ViewSystemExecutionError> {
        re_tracing::profile_function!();
        let entity_path = ctx.target_entity_path;

        // Opt-in due to the cost of CPU-sorting transparent point clouds every frame.
        let transparency_enabled = ctx
            .viewer_ctx()
            .app_options()
            .experimental
            .point_cloud_transparency;

        for data in data {
            let num_instances = data.positions.len();
            if num_instances == 0 {
                continue;
            }

            let cache_key = Hash64::hash((data.query_result_hash, data.index));
            let cpu = ctx.store_ctx().memoizer(|c: &mut Points3DCache| {
                c.entry(cache_key, || {
                    Points3DCpu::compute(ctx, entity_path, query, &data)
                })
            });
            let point_shading = data.point_shading.unwrap_or_else(|| {
                typed_fallback_for(ctx, Points3D::descriptor_point_shading().component)
            });

            // TODO(grtlr): The following is a quick fix to get multiple instance poses to work
            // with point clouds: We sent the same point cloud multiple times to the GPU (bad
            // for memory) and render them with multiple draw calls across different batches (bad
            // for performance).
            for (transform_index, world_from_obj) in ent_context
                .transform_info
                .target_from_instances()
                .iter()
                .map(|transform| transform.as_affine3a())
                .enumerate()
            {
                re_tracing::profile_scope!("one-transform");

                let alpha_blend = transparency_enabled && cpu.has_transparency;

                // Warped points are transformed on the CPU, and only the visible ones are drawn.
                let warped = ent_context
                    .camera_warp
                    .map(|camera_warp| WarpedPoints::new(camera_warp, world_from_obj, &cpu));
                let (batch_world_from_obj, bounds, position_radii, colors, picking_ids) =
                    match &warped {
                        Some(warped) => (
                            glam::Affine3A::IDENTITY,
                            warped.bounds,
                            &warped.position_radii[..],
                            &warped.colors[..],
                            &warped.picking_ids[..],
                        ),
                        None => (
                            world_from_obj,
                            cpu.robust_bounds,
                            &cpu.position_radii[..],
                            &cpu.colors[..],
                            &cpu.picking_ids[..],
                        ),
                    };

                let mut point_batch = point_builder
                    .batch(entity_path.to_string())
                    .enable_shading(matches!(point_shading, PointShading::Gradient))
                    .enable_alpha_blending(alpha_blend)
                    .world_from_obj(batch_world_from_obj)
                    .object_space_bounding_box(bounds.exact)
                    .outline_mask_ids(ent_context.highlight.overall)
                    .picking_object_id(re_renderer::PickingLayerObjectId(entity_path.hash64()));

                if alpha_blend {
                    point_batch = point_batch.sort_order(cpu.sort_order_cache(transform_index));
                }

                let mut point_range_builder =
                    point_batch.add_points(position_radii, colors, picking_ids);

                // Determine if there's any sub-ranges that need extra highlighting.
                {
                    #[expect(clippy::iter_over_hash_type)]
                    // Non-overlapping per-instance mask ranges.
                    for (highlighted_key, instance_mask_ids) in &ent_context.highlight.instances {
                        let highlighted_point_index = match &warped {
                            Some(warped) => warped.point_index(highlighted_key.get()),
                            None => (highlighted_key.get() < num_instances as u64)
                                .then_some(highlighted_key.get() as usize),
                        };
                        if let Some(highlighted_point_index) = highlighted_point_index {
                            point_range_builder = point_range_builder
                                .push_additional_outline_mask_ids_for_range(
                                    re_span::Span::from_start_len(
                                        highlighted_point_index as u32,
                                        1,
                                    ),
                                    *instance_mask_ids,
                                );
                        }
                    }
                }

                if !bounds.exact.is_nothing() {
                    view_data.add_bounds(
                        entity_path.hash(),
                        bounds,
                        batch_world_from_obj,
                        SpaceKind::ThreeD,
                    );
                }

                if let Some(annotations) = ent_context.annotations {
                    load_keypoint_connections(
                        line_builder,
                        annotations,
                        world_from_obj,
                        entity_path,
                        &cpu.keypoints,
                        ent_context.camera_warp,
                    )?;
                }

                view_data.ui_labels.extend(process_labels_3d(
                    LabeledBatch {
                        entity_path,
                        visualizer_instruction: ent_context.visualizer_instruction,
                        num_instances,
                        overall_position: cpu.robust_bounds.exact.center(),
                        instance_positions: cpu.position_radii.iter().map(|pr| pr.pos),
                        labels: &data.labels,
                        colors: &cpu.colors,
                        show_labels: data.show_labels.unwrap_or_else(|| {
                            typed_fallback_for(ctx, Points3D::descriptor_show_labels().component)
                        }),
                    },
                    world_from_obj,
                ));
            }
        }

        Ok(())
    }
}

impl IdentifiedViewSystem for Points3DVisualizer {
    fn identifier() -> re_viewer_context::ViewSystemIdentifier {
        re_viewer_context::external::re_string_interner::intern_static!(
            re_viewer_context::ViewSystemIdentifier,
            "Points3D"
        )
    }
}

impl VisualizerSystem for Points3DVisualizer {
    fn visualizer_query_info(
        &self,
        _app_options: &re_viewer_context::AppOptions,
    ) -> VisualizerQueryInfo {
        VisualizerQueryInfo::single_required_component::<Position3D>(
            &Points3D::descriptor_positions(),
            &Points3D::all_components(),
        )
        .with_annotation_context(
            re_viewer_context::AnnotationContextQuery::new(
                Points3D::descriptor_class_ids().component,
                [
                    re_viewer_context::AnnotationContextTarget::color(Points3D::descriptor_colors()),
                    re_viewer_context::AnnotationContextTarget::label(Points3D::descriptor_labels()),
                ],
            )
            .with_keypoint_ids(Points3D::descriptor_keypoint_ids().component),
        )
    }

    fn affinity(&self) -> Option<re_sdk_types::ViewClassIdentifier> {
        Some(crate::SpatialView3D::identifier())
    }

    fn execute(
        &self,
        ctx: &ViewContext<'_>,
        view_query: &ViewQuery<'_>,
        context_systems: &ViewContextCollection,
    ) -> Result<VisualizerExecutionOutput, ViewSystemExecutionError> {
        re_tracing::profile_function!();
        let mut view_data = SpatialViewVisualizerData::default();
        let output = VisualizerExecutionOutput::default();

        let mut point_builder = PointCloudBuilder::new(ctx.viewer_ctx.render_ctx());
        point_builder.radius_boost_in_ui_points_for_outlines(
            re_view::SIZE_BOOST_IN_POINTS_FOR_POINT_OUTLINES,
        );

        // We need lines from keypoints. The number of lines we'll have is harder to predict, so we'll go
        // with the dynamic allocation approach.
        let mut line_builder = LineDrawableBuilder::new(ctx.viewer_ctx.render_ctx());
        line_builder.radius_boost_in_ui_points_for_outlines(
            re_view::SIZE_BOOST_IN_POINTS_FOR_POINT_OUTLINES,
        );

        use super::entity_iterator::process_archetype;
        process_archetype::<Points3D, _, _>(
            ctx,
            view_query,
            context_systems,
            &output,
            self,
            |ctx, spatial_ctx, results| {
                re_tracing::profile_scope!("Point3D");

                let all_positions =
                    results.iter_required(Points3D::descriptor_positions().component);
                if all_positions.is_empty() {
                    return Ok(());
                }

                let num_positions = {
                    re_tracing::profile_scope!("num_positions");
                    all_positions
                        .chunks()
                        .iter()
                        .flat_map(|chunk| chunk.iter_slices::<[f32; 3]>())
                        .map(|points| points.len())
                        .sum()
                };

                if num_positions == 0 {
                    return Ok(());
                }

                point_builder.reserve(num_positions)?;
                let all_colors = results.iter_optional(Points3D::descriptor_colors().component);
                let all_radii = results.iter_optional(Points3D::descriptor_radii().component);
                let all_labels = results.iter_optional(Points3D::descriptor_labels().component);
                let all_class_ids =
                    results.iter_optional(Points3D::descriptor_class_ids().component);
                let all_keypoint_ids =
                    results.iter_optional(Points3D::descriptor_keypoint_ids().component);
                let all_show_labels =
                    results.iter_optional(Points3D::descriptor_show_labels().component);
                let all_point_shading =
                    results.iter_optional(Points3D::descriptor_point_shading().component);

                let query_result_hash = results.query_result_hash();

                let results_iter = re_query::range_zip_1x7(
                    all_positions.slice::<[f32; 3]>(), // RowId 5
                    all_colors.slice::<u32>(),         // RowId 7
                    all_radii.slice::<f32>(),
                    all_labels.slice::<String>(),
                    all_class_ids.slice::<u16>(),
                    all_keypoint_ids.slice::<u16>(),
                    all_show_labels.slice::<bool>(),
                    all_point_shading.slice::<u8>(),
                )
                .map(
                    |(
                        index,
                        positions,
                        colors,
                        radii,
                        labels,
                        class_ids,
                        keypoint_ids,
                        show_labels,
                        point_shading,
                    )| {
                        Points3DComponentData {
                            index,
                            query_result_hash,
                            positions: bytemuck::cast_slice(positions),
                            colors: colors.map_or(&[], |colors| bytemuck::cast_slice(colors)),
                            radii: radii.map_or(&[], |radii| bytemuck::cast_slice(radii)),
                            labels: labels.unwrap_or_default(),
                            class_ids: class_ids
                                .map_or(&[], |class_ids| bytemuck::cast_slice(class_ids)),
                            keypoint_ids: keypoint_ids
                                .map_or(&[], |keypoint_ids| bytemuck::cast_slice(keypoint_ids)),
                            show_labels: show_labels
                                .map(|b| !b.is_empty() && b.value(0))
                                .map(Into::into),
                            point_shading: point_shading
                                .and_then(|s| PointShading::from_integer_slice(s).next()?),
                        }
                    },
                );

                Self::process_data(
                    &mut view_data,
                    ctx,
                    &mut point_builder,
                    &mut line_builder,
                    view_query,
                    spatial_ctx,
                    results_iter,
                )
            },
        )?;

        Ok(output
            .with_draw_data([
                point_builder.into_draw_data()?.into(),
                line_builder.into_draw_data()?.into(),
            ])
            .with_visualizer_data(view_data))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only visible points are drawn, but they keep the instance ids and colors of their instances.
    #[test]
    fn warped_points_keep_their_instances() {
        // The `rear_side` calibration, whose view ends where its distortion folds over at 50.8°.
        let model = re_camera_models::KannalaBrandt::new([-0.020, -0.300, 0.800, -0.800])
            .expect("finite coefficients");
        let camera_warp = CameraWarp::new(
            model,
            glam::DAffine3::IDENTITY,
            glam::DVec2::splat(800.0),
            glam::dvec2(485.0, 147.0),
            None,
        )
        .expect("valid warp");

        let direction = |theta_degrees: f32| {
            let theta = theta_degrees.to_radians();
            glam::vec3(theta.sin(), 0.0, theta.cos())
        };
        let positions = [
            direction(60.0),
            direction(10.0),
            direction(80.0),
            direction(30.0),
        ];
        let world_from_obj = glam::Affine3A::from_scale(glam::Vec3::splat(2.0));
        let cpu = Points3DCpu {
            position_radii: positions
                .iter()
                .map(|&pos| PositionRadius {
                    pos,
                    radius: re_renderer::Size::new_scene_units(0.5),
                })
                .collect(),
            robust_bounds: re_renderer::RobustBounds::from_points(&positions),
            picking_ids: (0..4).map(PickingLayerInstanceId).collect(),
            keypoints: Keypoints::default(),
            colors: [
                egui::Color32::RED,
                egui::Color32::GREEN,
                egui::Color32::BLUE,
                egui::Color32::YELLOW,
            ]
            .to_vec(),
            has_transparency: false,
            sort_order_caches: Mutex::new(Vec::new()),
        };

        let warped = WarpedPoints::new(&camera_warp, world_from_obj, &cpu);
        assert_eq!(
            warped.picking_ids,
            [PickingLayerInstanceId(1), PickingLayerInstanceId(3)]
        );
        assert_eq!(warped.colors, [egui::Color32::GREEN, egui::Color32::YELLOW]);
        assert_eq!(
            (0..4).map(|i| warped.point_index(i)).collect_vec(),
            [None, Some(0), None, Some(1)]
        );
        for point in &warped.position_radii {
            let radius = point.radius;
            assert_eq!(radius, re_renderer::Size::new_scene_units(1.0));
        }
        for (point, original) in
            std::iter::zip(&warped.position_radii, [positions[1], positions[3]])
        {
            let expected = camera_warp
                .warp_point(world_from_obj.transform_point3(original))
                .expect("visible");
            let pos = point.pos;
            assert!(pos.distance(expected) < 1e-6);
            assert!(warped.bounds.exact.contains(pos));
        }
    }
}
