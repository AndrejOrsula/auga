//! Analytic scenes and exact ground truth for the fusion pipeline.
//!
//! Everything here is **truth by mathematics, not by a reference
//! implementation**: signed distances, DEM heights, depth maps, oriented
//! surface points, free-space rays and dynamic-exclusion volumes are all
//! closed-form expressions of scene parameters, checkable by hand. No
//! integrator, no accumulation, no code shared with the thing under test —
//! so the truth cannot inherit its defects.
//!
//! # Determinism
//!
//! Generators are pure functions of `(scene parameters, generator
//! parameters, seed)`. Seeds are derived with `seed_for(hash, stream)`;
//! the only PRNG is [`SplitMix64`] with a frozen output sequence. No wall
//! clock is read anywhere, and byte-identical outputs per seed are
//! asserted by the committed determinism tests.
//!
//! ```
//! use auga_bench::analytic::{
//!     generate, EvidenceCtx, InclinedPlane, SampleRegion, SigmaModel,
//! };
//! use auga_core::{seed_for, ProviderId, Timestamp};
//!
//! let scene = InclinedPlane::new(0.3, -0.15, 0.8)?;
//! let sigma = SigmaModel::truth()?;
//! let ctx = EvidenceCtx {
//!     provider: ProviderId::new(1),
//!     stamp: Timestamp::from_nanos(5_000_000),
//!     frame: sigma.frame_uncertainty()?,
//!     sigma,
//! };
//! let region = SampleRegion::new(-1.0, 1.0, -1.0, 1.0)?;
//! let seed = seed_for(&[7; 32], "bench/analytic/points");
//! let obs = generate::oriented_points(&scene, &ctx, &region, 64, seed)?;
//! assert_eq!(obs.validity.count_valid(), 64);
//! # Ok::<(), auga_bench::analytic::AnalyticError>(())
//! ```

pub mod dynamic;
pub mod generate;
pub mod pose_track;
pub mod provider;
pub mod rng;
pub mod scene;
pub mod sigma;

pub use dynamic::CircleTrajectory;
pub use generate::{EvidenceCtx, SampleRegion};
pub use pose_track::{ScheduledFrame, SyntheticPoseSession};
pub use provider::AnalyticDepthProvider;
pub use rng::SplitMix64;
pub use scene::{AnalyticScene, InclinedPlane, SphereOnPlane};
pub use sigma::{SigmaModel, TRUTH_EPSILON};

/// A failure constructing or evaluating an analytic scene or generator.
///
/// Small and explicit; nothing here panics. Notably,
/// [`AnalyticError::Vacuous`] rejects *parameter choices* that would make
/// a scene's truth unable to catch a defect class it exists to catch
/// — non-vacuity is enforced at construction, not left to
/// discipline.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum AnalyticError {
    /// A support-type or parameter validation failed.
    Invalid(auga_core::InvalidValue),
    /// A core error (pose/rotation construction).
    Core(auga_core::Error),
    /// A pose translation was non-finite.
    Pose(auga_core::PoseBuildError),
    /// A map-type validation failed (AABB construction).
    Map(auga_core::MapError),
    /// The requested scene parameters would create a vacuous oracle; the
    /// payload names the symmetry that would go unseen.
    Vacuous(&'static str),
    /// A free-space ray origin lies on or inside the surface.
    ViewpointInsideSurface,
}

impl core::fmt::Display for AnalyticError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Invalid(e) => write!(f, "invalid analytic parameter: {e}"),
            Self::Core(e) => write!(f, "core error: {e}"),
            Self::Pose(e) => write!(f, "pose error: {e}"),
            Self::Map(e) => write!(f, "map error: {e}"),
            Self::Vacuous(why) => write!(f, "vacuous scene rejected: {why}"),
            Self::ViewpointInsideSurface => {
                write!(f, "free-space ray origin is on or inside the surface")
            }
        }
    }
}

impl core::error::Error for AnalyticError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Invalid(e) => Some(e),
            Self::Core(e) => Some(e),
            Self::Pose(e) => Some(e),
            Self::Map(e) => Some(e),
            Self::Vacuous(_) | Self::ViewpointInsideSurface => None,
        }
    }
}

impl From<auga_core::InvalidValue> for AnalyticError {
    fn from(e: auga_core::InvalidValue) -> Self {
        Self::Invalid(e)
    }
}

impl From<auga_core::Error> for AnalyticError {
    fn from(e: auga_core::Error) -> Self {
        Self::Core(e)
    }
}

impl From<auga_core::MapError> for AnalyticError {
    fn from(e: auga_core::MapError) -> Self {
        Self::Map(e)
    }
}

impl From<auga_core::PoseBuildError> for AnalyticError {
    fn from(error: auga_core::PoseBuildError) -> Self {
        Self::Pose(error)
    }
}
