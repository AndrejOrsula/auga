//! End-to-end accuracy harness for the 1 mm RMS limit.
//!
//! The harness measures **the fusion machinery only, no perception and no
//! renderer**. The analytic accuracy criterion feeds exact analytic evidence
//! directly to the TSDF through the real
//! [`CpuIntegrator`](auga_fusion::cpu::CpuIntegrator), the DEM is derived
//! by the real [`DemView`](auga_fusion::dem::DemView), and the result is
//! compared against the scene's **closed-form** DEM truth
//! ([`AnalyticScene::dem_height`](crate::analytic::AnalyticScene::dem_height))
//! — truth by mathematics, never a second implementation.
//!
//! # Determinism
//!
//! Everything on the accuracy path is a pure function of stated
//! parameters and seeds: evidence comes from [`crate::analytic`]'s seeded
//! generators, camera poses are built from **exact rational quaternions**
//! (no trigonometric library calls whose last ulp could differ between
//! libm builds), the integrator and view are the deterministic tier-1
//! implementations, and every reduction here iterates in sorted order.
//! Wall-clock exists only in [`timing`] and never influences a result.

pub mod experiment;
pub mod gt_points;
pub mod harness;
pub mod memory;
pub mod sigma_calibration;
pub mod timing;

pub use experiment::{A2A_TARGET_RMS_M, Scenario, ScenarioReport, a2a_matrix, run_scenario};
pub use gt_points::{
    CoverageShortfall, CoverageSummary, GtPointAccuracy, GtPointErrorStats, SigmaGtSummary,
    evaluate_gt_points,
};
pub use harness::{
    DemAccuracy, ErrorStats, EvalRegion, NadirCamera, SessionOutput, SessionParams, evaluate_dem,
    extract_dem, integrate_session, run_depth_session,
};
pub use memory::MemoryReport;
pub use sigma_calibration::{
    BinVerdict, CalibrationError, CalibrationInput, CalibrationSample, CalibrationVariant,
    CoverageCounts, PopulationKey, PopulationReport, PopulationVerdict, SIGMA_RATIO_MAX,
    SIGMA_RATIO_MIN, SigmaBin, SigmaCalibration, evaluate_sigma_calibration,
    evaluate_sigma_calibration_from_gt,
};
pub use timing::{EnvLabel, Stopwatch, time};

use crate::analytic::AnalyticError;
use auga_fusion::cpu::IntegrateError;
use auga_fusion::dem::DemError;

/// A failure constructing or running the accuracy harness.
///
/// Small and explicit; nothing here panics.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum AccuracyError {
    /// A harness parameter failed validation.
    InvalidParams {
        /// What was wrong.
        what: &'static str,
    },
    /// The requested accuracy grid differs from the map that populated the
    /// DEM view, or that view has not been populated yet.
    VoxelSizeMismatch {
        /// Voxel size supplied to the evaluator.
        requested: f32,
        /// Voxel size recorded by the view (`None` means unpopulated).
        view: Option<f32>,
    },
    /// An analytic scene or generator rejected its input.
    Analytic(AnalyticError),
    /// The integrator rejected an observation.
    Integrate(IntegrateError),
    /// The DEM view rejected its parameters.
    Dem(DemError),
    /// A core support-type constructor rejected its input.
    Invalid(auga_core::InvalidValue),
    /// A core error (pose/rotation construction).
    Core(auga_core::Error),
    /// A pose translation was non-finite.
    Pose(auga_core::PoseBuildError),
    /// A map-model error (construction/allocation).
    Map(auga_core::MapError),
    /// A ground-truth point cannot be scored, named by its index in the
    /// artifact. The whole evaluation is refused — a partially
    /// scored artifact would report a figure over a population nobody
    /// chose.
    UnscorablePoint {
        /// The point's index in the artifact's `points`.
        index: usize,
        /// What was wrong with it.
        what: &'static str,
    },
}

impl core::fmt::Display for AccuracyError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidParams { what } => write!(f, "invalid harness parameter: {what}"),
            Self::VoxelSizeMismatch { requested, view } => write!(
                f,
                "ground-truth voxel size mismatch: requested {requested:?}, DEM view {view:?}"
            ),
            Self::Analytic(e) => write!(f, "analytic error: {e}"),
            Self::Integrate(e) => write!(f, "integrator error: {e}"),
            Self::Dem(e) => write!(f, "DEM view error: {e}"),
            Self::Invalid(e) => write!(f, "invalid value: {e}"),
            Self::Core(e) => write!(f, "core error: {e}"),
            Self::Pose(e) => write!(f, "pose error: {e}"),
            Self::Map(e) => write!(f, "map error: {e}"),
            Self::UnscorablePoint { index, what } => {
                write!(f, "ground-truth point {index} cannot be scored: {what}")
            }
        }
    }
}

impl core::error::Error for AccuracyError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::InvalidParams { .. }
            | Self::VoxelSizeMismatch { .. }
            | Self::UnscorablePoint { .. } => None,
            Self::Analytic(e) => Some(e),
            Self::Integrate(e) => Some(e),
            Self::Dem(e) => Some(e),
            Self::Invalid(e) => Some(e),
            Self::Core(e) => Some(e),
            Self::Pose(e) => Some(e),
            Self::Map(e) => Some(e),
        }
    }
}

impl From<AnalyticError> for AccuracyError {
    fn from(e: AnalyticError) -> Self {
        Self::Analytic(e)
    }
}

impl From<IntegrateError> for AccuracyError {
    fn from(e: IntegrateError) -> Self {
        Self::Integrate(e)
    }
}

impl From<DemError> for AccuracyError {
    fn from(e: DemError) -> Self {
        Self::Dem(e)
    }
}

impl From<auga_core::InvalidValue> for AccuracyError {
    fn from(e: auga_core::InvalidValue) -> Self {
        Self::Invalid(e)
    }
}

impl From<auga_core::Error> for AccuracyError {
    fn from(e: auga_core::Error) -> Self {
        Self::Core(e)
    }
}

impl From<auga_core::MapError> for AccuracyError {
    fn from(e: auga_core::MapError) -> Self {
        Self::Map(e)
    }
}

impl From<auga_core::PoseBuildError> for AccuracyError {
    fn from(error: auga_core::PoseBuildError) -> Self {
        Self::Pose(error)
    }
}
