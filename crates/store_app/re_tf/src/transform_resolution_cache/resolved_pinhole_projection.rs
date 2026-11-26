use std::ops::Deref;

use re_sdk_types::components;

use crate::TransformFrameIdHash;

#[derive(Clone, Debug, PartialEq, re_byte_size::SizeBytes)]
pub struct ResolvedPinholeProjection {
    /// All components that are updated atomically are cached.
    pub(crate) cached: ResolvedPinholeProjectionCached,

    /// View coordinates at this pinhole camera.
    ///
    /// This orients embedded 2D data in 3D and projected 3D data in 2D.
    /// If no view coordinates were logged, this is set to [`re_sdk_types::archetypes::Pinhole::DEFAULT_CAMERA_XYZ`].
    pub view_coordinates: components::ViewCoordinates,
}

impl Deref for ResolvedPinholeProjection {
    type Target = ResolvedPinholeProjectionCached;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.cached
    }
}

#[derive(Clone, Debug, PartialEq, re_byte_size::SizeBytes)]
pub struct ResolvedPinholeProjectionCached {
    /// The parent frame of the pinhole projection.
    pub parent: TransformFrameIdHash,

    pub image_from_camera: components::PinholeProjection,

    pub resolution: Option<components::Resolution>,

    /// Kannala-Brandt (OpenCV fisheye) lens model of this camera.
    ///
    /// `None` means an ideal pinhole camera.
    /// Note that `Some([0, 0, 0, 0])` is the equidistant fisheye model, not a pinhole.
    /// Non-finite coefficients are dropped with a warning during resolution.
    pub kannala_brandt: Option<components::KannalaBrandtCoefficients>,
}
