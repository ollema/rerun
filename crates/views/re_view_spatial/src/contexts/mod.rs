mod depth_offsets;
mod transform_tree_context;

pub use depth_offsets::EntityDepthOffsets;
// -----------------------------------------------------------------------------
use re_renderer::DepthOffset;
use re_sdk_types::ViewClassIdentifier;
use re_sdk_types::blueprint::components::VisualizerInstructionId;
use re_viewer_context::{Annotations, ViewClassRegistryError};

use crate::visualizers::CameraWarp;
pub use transform_tree_context::{TransformInfo, TransformTreeContext};

/// Context objects for a single visualizer instruction in a spatial scene.
pub struct SpatialSceneVisualizerInstructionContext<'a> {
    pub visualizer_instruction: VisualizerInstructionId,
    pub transform_info: &'a TransformInfo,
    pub depth_offset: DepthOffset,
    pub annotations: Option<&'a Annotations>,

    pub highlight: &'a re_viewer_context::ViewOutlineMasks, // Not part of the context, but convenient to have here.
    pub view_class_identifier: ViewClassIdentifier,

    /// Set if this content must be warped into the view of a Kannala-Brandt camera.
    ///
    /// Only visualizers that support the warp get to see such content, see
    /// [`crate::visualizers::entity_iterator::process_archetype`].
    pub camera_warp: Option<&'a CameraWarp>,
}

pub fn register_spatial_contexts(
    system_registry: &mut re_viewer_context::ViewSystemRegistrator<'_>,
) -> Result<(), ViewClassRegistryError> {
    system_registry.register_context_system::<TransformTreeContext>()?;
    system_registry.register_context_system::<EntityDepthOffsets>()?;

    re_viewer_context::AnnotationContextStoreSubscriber::subscription_handle();

    Ok(())
}
