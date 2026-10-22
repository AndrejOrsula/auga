//! The geometry seam: [`GeometryProvider`] → [`GeometryObs`], the one
//! currency between perception and fusion.

use crate::descriptor::{RowOrder, Shutter, ShutterError, SourceDescriptor};
use crate::error::Error;
use crate::frame::{FrameInstance, Sensor, World};
use crate::id::{ProviderId, SourceId};
use crate::pose::Pose;
use crate::seam::ingest::Observation;
use crate::support::{
    Buf, Covariance3, Covariance6, InvalidValue, PositiveFinite, Probability, ValidityMask,
};
use crate::time::Timestamp;

/// Checks a supplied `f32` surface normal against unit length without
/// normalising it. The absolute squared-norm tolerance is `1e-5`, matching
/// the fusion crate's existing f32 geometry comparison tolerance.
pub fn is_unit_normal(normal: [f32; 3]) -> bool {
    if !normal.iter().all(|component| component.is_finite()) {
        return false;
    }
    let [x, y, z] = normal.map(f64::from);
    let norm_squared = x * x + y * y + z * z;
    norm_squared.is_finite() && (norm_squared - 1.0).abs() <= 1.0e-5
}

#[cfg(test)]
mod normal_tests {
    use super::is_unit_normal;

    #[test]
    fn unit_normal_check_rejects_zero_and_nonunit_values() {
        assert!(is_unit_normal([0.0, 0.0, 1.0]));
        assert!(is_unit_normal([1.0, 0.0, 0.0]));
        assert!(!is_unit_normal([0.0, 0.0, 0.0]));
        assert!(!is_unit_normal([0.0, 0.0, 2.0]));
        assert!(!is_unit_normal([f32::NAN, 0.0, 1.0]));
    }
}

/// Names the frame evidence coordinates are expressed in.
///
/// A reference, not a transform: resolving it into `World` happens at the
/// evidence's acquisition instant through the pose seam
/// ([`PoseBuffer::at`](crate::seam::pose::PoseBuffer::at)), and the
/// uncertainty of that resolution travels in
/// [`FrameTransformUncertainty`] — it is never silently absorbed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FrameRef {
    /// The runtime frame instance the coordinates are expressed in.
    pub instance: FrameInstance,
}

/// A free-space ray segment: from `origin` to `end`, both in the evidence
/// frame, metres.
///
/// Negative evidence only — the space along the segment was observed
/// empty. It can never create a positive surface (see
/// [`GeometryEvidence::FreeSpaceRays`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RaySegment {
    origin: [f32; 3],
    end: [f32; 3],
}

impl RaySegment {
    /// Validates finiteness and wraps the segment endpoints (metres,
    /// evidence frame).
    ///
    /// # Errors
    ///
    /// [`InvalidValue::NonFinite`] if any component is NaN or infinite.
    pub fn new(origin: [f32; 3], end: [f32; 3]) -> Result<Self, InvalidValue> {
        if origin.iter().chain(end.iter()).any(|v| !v.is_finite()) {
            return Err(InvalidValue::NonFinite);
        }
        Ok(Self { origin, end })
    }

    /// The observation viewpoint end of the segment, metres.
    #[must_use]
    pub const fn origin(&self) -> [f32; 3] {
        self.origin
    }

    /// The far (measured-surface or max-range) end of the segment, metres.
    #[must_use]
    pub const fn end(&self) -> [f32; 3] {
        self.end
    }
}

/// Pinhole camera intrinsics.
///
/// Distortion models land with calibration. Constructed only through
/// validation — no default camera exists.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Intrinsics {
    width: u32,
    height: u32,
    fx: PositiveFinite<f64>,
    fy: PositiveFinite<f64>,
    cx: f64,
    cy: f64,
}

impl Intrinsics {
    /// Validates and wraps pinhole intrinsics (pixels).
    ///
    /// # Errors
    ///
    /// [`InvalidValue::ZeroDimension`] for zero width/height;
    /// [`InvalidValue::NonFinite`] for a non-finite principal point.
    pub fn new(
        width: u32,
        height: u32,
        fx: PositiveFinite<f64>,
        fy: PositiveFinite<f64>,
        cx: f64,
        cy: f64,
    ) -> Result<Self, InvalidValue> {
        if width == 0 || height == 0 {
            return Err(InvalidValue::ZeroDimension);
        }
        if !cx.is_finite() || !cy.is_finite() {
            return Err(InvalidValue::NonFinite);
        }
        Ok(Self {
            width,
            height,
            fx,
            fy,
            cx,
            cy,
        })
    }

    /// Sensor width in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Sensor height in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Focal length along x, pixels.
    #[must_use]
    pub fn fx(&self) -> f64 {
        self.fx.get()
    }

    /// Focal length along y, pixels.
    #[must_use]
    pub fn fy(&self) -> f64 {
        self.fy.get()
    }

    /// Principal point x, pixels.
    #[must_use]
    pub const fn cx(&self) -> f64 {
        self.cx
    }

    /// Principal point y, pixels.
    #[must_use]
    pub const fn cy(&self) -> f64 {
        self.cy
    }
}

/// Uncertainty in resolving an evidence frame into `World`.
///
/// Pose, calibration and timestamp uncertainty are all part of the
/// contract; omitting any of them would understate the error of every
/// downstream product. No `Default` — a
/// claimed-exact transform must be stated, term by term.
///
/// **Current fusion status.** For depth maps, oriented points and free-space
/// rays, the CPU integrator's pose curve consumes the pose and calibration
/// covariances. With a declared `WeightCurves::stamp_speed` bound `v` (m/s),
/// its input is `σ_eff = sqrt(σ_pose² + (v · stamp_std_dev)²)`; without a bound
/// the timestamp term is absent. Curves are neutral until calibrated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameTransformUncertainty {
    /// Covariance of the resolved pose (from the pose seam's σ terms).
    pub pose_covariance: Covariance6,
    /// Covariance of the calibration (mount/extrinsics residuals).
    pub calibration_covariance: Covariance6,
    /// 1-σ timestamp error, seconds. Motion during this window smears
    /// geometry, so it is a first-order term.
    pub stamp_std_dev: PositiveFinite<f64>,
}

/// Uncertainty of a [`GeometryEvidence::DepthMap`].
#[derive(Debug, Clone, PartialEq)]
pub struct DepthUncertainty {
    /// Per-pixel 1-σ range error, metres; same layout as the depth buffer.
    pub range_std_dev: Buf<PositiveFinite<f32>>,
    /// Uncertainty of the viewpoint resolution.
    pub view: FrameTransformUncertainty,
}

/// Uncertainty of [`GeometryEvidence::OrientedSurfacePoints`].
///
/// An oriented point must carry **both** position covariance and
/// normal/free-side angular uncertainty — either alone understates it.
/// CPU fusion weights position covariance and normal angular uncertainty
/// when their respective geometry and normal-angle curves are active.
/// Each buffer's length is checked against the point count only when its
/// curve is active. Both curves default to neutral; GPU fusion applies neither.
#[derive(Debug, Clone, PartialEq)]
pub struct OrientedPointUncertainty {
    /// Per-point position covariance, m².
    pub position_covariance: Buf<Covariance3>,
    /// Per-point 1-σ angular error of the normal/free-side direction,
    /// radians.
    pub normal_angular_std_dev: Buf<PositiveFinite<f32>>,
    /// Uncertainty of the evidence-frame resolution.
    pub frame: FrameTransformUncertainty,
}

/// Uncertainty of a [`GeometryEvidence::Normals`] observation.
#[derive(Debug, Clone, PartialEq)]
pub struct NormalUncertainty {
    /// Per-pixel 1-σ angular error, radians.
    pub angular_std_dev: Buf<PositiveFinite<f32>>,
    /// Uncertainty of the viewpoint resolution.
    pub view: FrameTransformUncertainty,
}

/// Uncertainty of [`GeometryEvidence::FreeSpaceRays`].
#[derive(Debug, Clone, PartialEq)]
pub struct RayUncertainty {
    /// Per-ray confidence that the segment was genuinely observed free.
    /// CPU fusion multiplies carving weight by confidence and checks this
    /// buffer's length against the ray count only when the confidence curve
    /// is active. Neutral by default; GPU fusion does not consume it.
    pub confidence: Buf<Probability>,
    /// Uncertainty of the evidence-frame resolution.
    pub frame: FrameTransformUncertainty,
}

/// The kinds of metric geometry evidence fusion accepts.
///
/// A **closed** set by design (not `#[non_exhaustive]`): the fusion core
/// must match it exhaustively, and a new evidence kind is a recorded
/// decision, not a silent addition. Uncertainty is evidence-specific, not
/// a one-of side enum. An unoriented 3-D point is deliberately
/// inexpressible: position alone cannot define which side is free, so the
/// TSDF integrator never accepts one.
#[derive(Debug, Clone)]
pub enum GeometryEvidence {
    /// Dense surface range with acquisition and calibration uncertainty.
    DepthMap {
        /// Row-major metric depth, metres; layout given by `intrinsics`.
        depth: Buf<f32>,
        /// The projecting camera model.
        intrinsics: Intrinsics,
        /// The acquisition-time viewpoint.
        view: Pose<Sensor, World>,
        /// Range plus pose/calibration/timestamp uncertainty.
        uncertainty: DepthUncertainty,
    },
    /// Surface samples with a measured/calibrated free-side orientation.
    /// Position alone cannot define TSDF sign.
    OrientedSurfacePoints {
        /// Point positions in the evidence frame, metres.
        xyz: Buf<[f32; 3]>,
        /// Unit free-side normals, same indexing as `xyz`.
        normals: Buf<[f32; 3]>,
        /// The frame the coordinates are expressed in.
        frame: FrameRef,
        /// Position plus normal plus frame-resolution uncertainty.
        uncertainty: OrientedPointUncertainty,
    },
    /// Surface orientation without range (photometric stereo).
    /// Deliberately first-class: representing it as a fake depth map would
    /// be a lie the fusion core could not detect.
    Normals {
        /// Row-major unit normals; layout given by `intrinsics`.
        n: Buf<[f32; 3]>,
        /// The projecting camera model.
        intrinsics: Intrinsics,
        /// The acquisition-time viewpoint.
        view: Pose<Sensor, World>,
        /// Angular plus pose/calibration/timestamp uncertainty.
        uncertainty: NormalUncertainty,
    },
    /// Negative evidence, represented separately so it cannot create a
    /// positive surface or zero crossing.
    FreeSpaceRays {
        /// The observed-free segments in the evidence frame.
        rays: Buf<RaySegment>,
        /// The frame the segments are expressed in.
        frame: FrameRef,
        /// Per-ray confidence plus frame-resolution uncertainty.
        uncertainty: RayUncertainty,
    },
}

/// Metric geometry referred to a known viewpoint at a known instant —
/// the universal currency between providers and fusion.
///
/// Every provider, learned or classical, emits this and nothing else. Two
/// invariants:
///
/// - the viewpoint is a tagged [`Pose<Sensor, World>`](Pose) /
///   [`FrameRef`] — a bare `Isometry3` never crosses this boundary;
/// - `uncertainty` (inside [`GeometryEvidence`]) and `validity` **never
///   default to optimistic values** — none of these types implement
///   `Default`, every σ is [`PositiveFinite`], and a provider that cannot
///   estimate σ declares a conservative prior in its manifest through
///   [`UncertaintyDeclaration::ConservativePrior`]; per-observation
///   uncertainty stays required.
#[derive(Debug, Clone)]
pub struct GeometryObs {
    /// The emitting provider.
    pub provider: ProviderId,
    /// The **acquisition** instant of the underlying inputs on the session
    /// timeline — never the completion time of a slow model.
    pub stamp: Timestamp,
    /// The evidence and its evidence-specific uncertainty.
    pub evidence: GeometryEvidence,
    /// Pixels/points the provider itself rejects (sky, saturation, shadow,
    /// dynamic mask). Never silently zero-filled.
    pub validity: ValidityMask,
}

/// The closed set of evidence kinds a provider can declare.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EvidenceKind {
    /// Dense metric depth.
    DepthMap,
    /// Surface positions with free-side orientation.
    OrientedSurfacePoints,
    /// Surface orientation without range.
    Normals,
    /// Negative evidence of observed-free space.
    FreeSpaceRays,
}

impl GeometryEvidence {
    /// The evidence kind, independent of its payload.
    #[must_use]
    pub const fn kind(&self) -> EvidenceKind {
        match self {
            Self::DepthMap { .. } => EvidenceKind::DepthMap,
            Self::OrientedSurfacePoints { .. } => EvidenceKind::OrientedSurfacePoints,
            Self::Normals { .. } => EvidenceKind::Normals,
            Self::FreeSpaceRays { .. } => EvidenceKind::FreeSpaceRays,
        }
    }
}

/// Conservative frame-resolution standard deviations, required for every
/// evidence kind. Each scalar must be finite and strictly positive.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FramePrior {
    /// Translation standard deviation, metres.
    pub translation_std_dev_m: PositiveFinite<f64>,
    /// Rotation standard deviation, radians.
    pub rotation_std_dev_rad: PositiveFinite<f64>,
    /// Acquisition timestamp standard deviation, seconds.
    pub stamp_std_dev_s: PositiveFinite<f64>,
}

/// A conservative uncertainty prior in the units of one evidence kind.
#[derive(Debug, Clone, PartialEq)]
pub enum KindPrior {
    /// Depth range uncertainty.
    DepthMap {
        /// Range standard deviation, metres.
        range_std_dev_m: PositiveFinite<f64>,
    },
    /// Surface position and free-side orientation uncertainty.
    OrientedSurfacePoints {
        /// Position standard deviation, metres.
        position_std_dev_m: PositiveFinite<f64>,
        /// Normal standard deviation, radians.
        normal_std_dev_rad: PositiveFinite<f64>,
    },
    /// Surface orientation uncertainty.
    Normals {
        /// Angular standard deviation, radians.
        angular_std_dev_rad: PositiveFinite<f64>,
    },
    /// Confidence in negative evidence; zero confidence is permitted.
    FreeSpaceRays {
        /// Probability in the closed interval `[0, 1]`.
        confidence: Probability,
    },
}

impl KindPrior {
    /// The evidence kind whose uncertainty this prior describes.
    #[must_use]
    pub const fn kind(&self) -> EvidenceKind {
        match self {
            Self::DepthMap { .. } => EvidenceKind::DepthMap,
            Self::OrientedSurfacePoints { .. } => EvidenceKind::OrientedSurfacePoints,
            Self::Normals { .. } => EvidenceKind::Normals,
            Self::FreeSpaceRays { .. } => EvidenceKind::FreeSpaceRays,
        }
    }
}

/// A required frame prior plus a non-empty, unique set of evidence priors.
///
/// Construction validates this set; [`ProviderManifest::new`] checks that
/// it matches the provider's declared evidence kinds exactly.
#[derive(Debug, Clone, PartialEq)]
pub struct GeometryUncertaintyPrior {
    frame: FramePrior,
    kinds: Vec<KindPrior>,
}

impl GeometryUncertaintyPrior {
    /// Refuses empty or duplicate kinds and stores priors sorted by kind.
    pub fn new(frame: FramePrior, mut kinds: Vec<KindPrior>) -> Result<Self, ManifestError> {
        if kinds.is_empty() {
            return Err(ManifestError::EmptyPrior);
        }
        kinds.sort_unstable_by_key(KindPrior::kind);
        for pair in kinds.windows(2) {
            if let [a, b] = pair
                && a.kind() == b.kind()
            {
                return Err(ManifestError::DuplicatePrior { kind: a.kind() });
            }
        }
        Ok(Self { frame, kinds })
    }

    /// The required frame-resolution prior.
    #[must_use]
    pub const fn frame(&self) -> &FramePrior {
        &self.frame
    }

    /// Evidence priors in ascending [`EvidenceKind`] order.
    #[must_use]
    pub fn kinds(&self) -> &[KindPrior] {
        &self.kinds
    }
}

/// How a provider obtains its required per-observation uncertainty.
///
/// No default exists. A conservative prior is an explicit declaration;
/// per-observation uncertainty remains required on every evidence payload.
#[derive(Debug, Clone, PartialEq)]
pub enum UncertaintyDeclaration {
    /// The provider computes per-observation uncertainty with this model.
    EstimatedModel {
        /// Stable model identifier; must not be blank.
        model_id: String,
        /// Model version; must not be blank.
        version: String,
    },
    /// Explicit conservative priors for exactly the declared evidence kinds.
    ConservativePrior(GeometryUncertaintyPrior),
}

/// Invalid provider evidence or uncertainty declaration.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ManifestError {
    /// No evidence kind was declared.
    #[error("provider must declare at least one evidence kind")]
    NoEvidenceKinds,
    /// The same evidence kind was declared twice.
    #[error("duplicate evidence kind: {kind:?}")]
    DuplicateEvidenceKind {
        /// The repeated kind.
        kind: EvidenceKind,
    },
    /// The uncertainty model identifier is empty or whitespace-only.
    #[error("uncertainty model id must not be blank")]
    BlankModelId,
    /// The uncertainty model version is empty or whitespace-only.
    #[error("uncertainty model version must not be blank")]
    BlankModelVersion,
    /// No evidence prior was supplied.
    #[error("uncertainty prior must contain at least one evidence kind")]
    EmptyPrior,
    /// More than one prior was supplied for a kind.
    #[error("duplicate uncertainty prior for {kind:?}")]
    DuplicatePrior {
        /// The repeated kind.
        kind: EvidenceKind,
    },
    /// A declared evidence kind has no prior.
    #[error("missing uncertainty prior for declared kind {kind:?}")]
    MissingPrior {
        /// The kind lacking a prior.
        kind: EvidenceKind,
    },
    /// A prior describes evidence the provider does not declare.
    #[error("uncertainty prior for undeclared kind {kind:?}")]
    UndeclaredPrior {
        /// The undeclared kind.
        kind: EvidenceKind,
    },
}

/// Provider identity, emitted evidence and uncertainty declaration.
///
/// Every manifest declares either an estimated uncertainty model or a
/// conservative prior matching its evidence kinds. Per-observation
/// uncertainty remains required by [`GeometryEvidence`].
///
/// **Stub:** input requirements and the cost class remain
/// absent. [`Demand`] currently describes source and cadence requirements.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ProviderManifest {
    /// Human-readable provider name (a value, never dispatched on).
    pub name: String,
    /// Licence identifier of the underlying model/implementation, if any.
    pub licence: Option<String>,
    evidence: Vec<EvidenceKind>,
    uncertainty: UncertaintyDeclaration,
}

// Preserve the manifest's Eq contract: all nested floating-point values
// are validated finite by PositiveFinite or Probability, so equality is
// reflexive (no NaN can enter the declaration).
impl Eq for ProviderManifest {}

impl ProviderManifest {
    /// Validates the evidence set and required uncertainty declaration.
    ///
    /// Evidence is non-empty, unique and stored sorted. Model identifiers
    /// must not be blank. Conservative priors must match the evidence set.
    pub fn new(
        name: impl Into<String>,
        licence: Option<String>,
        mut evidence: Vec<EvidenceKind>,
        uncertainty: UncertaintyDeclaration,
    ) -> Result<Self, ManifestError> {
        if evidence.is_empty() {
            return Err(ManifestError::NoEvidenceKinds);
        }
        evidence.sort_unstable();
        for pair in evidence.windows(2) {
            if let [a, b] = pair
                && a == b
            {
                return Err(ManifestError::DuplicateEvidenceKind { kind: *a });
            }
        }
        match &uncertainty {
            UncertaintyDeclaration::EstimatedModel { model_id, version } => {
                if model_id.trim().is_empty() {
                    return Err(ManifestError::BlankModelId);
                }
                if version.trim().is_empty() {
                    return Err(ManifestError::BlankModelVersion);
                }
            }
            UncertaintyDeclaration::ConservativePrior(prior) => {
                for kind in &evidence {
                    if prior
                        .kinds
                        .binary_search_by_key(kind, KindPrior::kind)
                        .is_err()
                    {
                        return Err(ManifestError::MissingPrior { kind: *kind });
                    }
                }
                for prior in &prior.kinds {
                    let kind = prior.kind();
                    if evidence.binary_search(&kind).is_err() {
                        return Err(ManifestError::UndeclaredPrior { kind });
                    }
                }
            }
        }
        Ok(Self {
            name: name.into(),
            licence,
            evidence,
            uncertainty,
        })
    }

    /// Emitted evidence kinds in ascending order, without duplicates.
    #[must_use]
    pub fn evidence(&self) -> &[EvidenceKind] {
        &self.evidence
    }

    /// The provider's required uncertainty declaration.
    #[must_use]
    pub const fn uncertainty(&self) -> &UncertaintyDeclaration {
        &self.uncertainty
    }
}

/// Which observations a provider wants, and at what cadence.
///
/// **Stub, and still one.** The demand vocabulary is two fields: which
/// sources, and at what cadence. Regions, change gating and batching
/// windows have no expression here. The analytic implementor
/// `auga_bench::analytic::AnalyticDepthProvider` states a bare
/// `Demand::new(vec![source], None)`; `auga_fusion::rgbd::RgbdProvider` is
/// another implementor, whose positive-geometry evidence is so far
/// synthetic only.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Demand {
    /// The sources whose observations the provider consumes.
    pub sources: Vec<SourceId>,
    /// Desired cadence in Hz; `None` means "as available / self-paced".
    pub cadence_hz: Option<PositiveFinite<f64>>,
}

impl Demand {
    /// Creates a demand. **Stub** — see the type docs.
    #[must_use]
    pub fn new(sources: Vec<SourceId>, cadence_hz: Option<PositiveFinite<f64>>) -> Self {
        Self {
            sources,
            cadence_hz,
        }
    }
}

/// A resolved acquisition-time view for one input observation.
///
/// The whole trick of the provider seam: a multi-view model that would
/// otherwise estimate relative geometry receives **measured** poses,
/// their covariance, calibrated intrinsics and calibration residuals.
#[derive(Debug, Clone)]
pub struct ResolvedView {
    /// The observing source.
    pub source: SourceId,
    /// The acquisition instant the pose was resolved at.
    pub stamp: Timestamp,
    /// The declared shutter used to derive per-row exposure times.
    pub shutter: Shutter,
    /// The sensor's pose in the world at `stamp`, resolved through the
    /// pose seam (mount ∘ `PoseBuffer::at`) — never a cached pose.
    pub view: Pose<Sensor, World>,
    /// Pose, calibration and timestamp uncertainty of that resolution.
    pub uncertainty: FrameTransformUncertainty,
    /// Calibrated intrinsics, when the source is a camera.
    pub intrinsics: Option<Intrinsics>,
}

impl ResolvedView {
    /// Builds a resolved view from a source descriptor and its measured pose.
    ///
    /// # Errors
    ///
    /// Returns [`ShutterError::Undeclared`] if the descriptor does not declare
    /// a shutter.
    pub fn from_descriptor(
        descriptor: &SourceDescriptor,
        stamp: Timestamp,
        view: Pose<Sensor, World>,
        uncertainty: FrameTransformUncertainty,
        intrinsics: Option<Intrinsics>,
    ) -> Result<Self, ShutterError> {
        let shutter = descriptor.shutter.ok_or(ShutterError::Undeclared)?;
        Ok(Self {
            source: descriptor.source,
            stamp,
            shutter,
            view,
            uncertainty,
            intrinsics,
        })
    }

    /// Returns the exposure-centre timestamp for image row `row` (`0` is top).
    ///
    /// Rolling-shutter offsets use integer nanoseconds, rounded to nearest
    /// with ties away from zero. Opposite rows are exactly symmetric about
    /// `stamp`.
    ///
    /// # Errors
    ///
    /// Returns [`ShutterError::ZeroHeight`] for zero height,
    /// [`ShutterError::RowOutOfBounds`] when `row >= height`, or
    /// [`ShutterError::OutOfRange`] if the resulting timestamp cannot be
    /// represented.
    pub fn row_time(&self, row: u32, height: u32) -> Result<Timestamp, ShutterError> {
        if height == 0 {
            return Err(ShutterError::ZeroHeight);
        }
        if row >= height {
            return Err(ShutterError::RowOutOfBounds { row, height });
        }
        let Shutter::Rolling(rolling) = self.shutter else {
            return Ok(self.stamp);
        };

        let h = i128::from(height);
        let row = i128::from(row);
        let k = match rolling.direction() {
            RowOrder::TopFirst => row,
            RowOrder::BottomFirst => h - 1 - row,
        };
        let numerator = i128::from(rolling.readout().as_nanos()) * (2 * k + 1 - h);
        let denominator = 2 * h;
        let quotient = numerator / denominator;
        let remainder = numerator % denominator;
        let rounded = if 2 * remainder.abs() >= denominator {
            quotient + numerator.signum()
        } else {
            quotient
        };
        let offset = i64::try_from(rounded).map_err(|_| ShutterError::OutOfRange)?;
        self.stamp
            .checked_add(crate::Duration::from_nanos(offset))
            .ok_or(ShutterError::OutOfRange)
    }
}

/// The inputs handed to [`GeometryProvider::produce`]: the
/// observations the provider asked for, plus their resolved views.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ProviderBatch {
    /// The observations the provider demanded.
    pub observations: Vec<Observation>,
    /// Acquisition-time resolved views for those observations.
    pub views: Vec<ResolvedView>,
}

impl ProviderBatch {
    /// Assembles a batch.
    #[must_use]
    pub fn new(observations: Vec<Observation>, views: Vec<ResolvedView>) -> Self {
        Self {
            observations,
            views,
        }
    }
}

/// A provider-side failure.
///
/// A failing provider goes `Degraded` and its contributions cease; other
/// providers continue. `#[non_exhaustive]`.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ProviderError {
    /// A required input (observation, pose, intrinsics) was missing from
    /// the batch.
    #[error("missing input: {0}")]
    MissingInput(&'static str),
    /// The provider's computation failed.
    #[error("provider failure: {0}")]
    Failed(String),
    /// A core error (e.g. [`Error::NotImplemented`] from a stub).
    #[error(transparent)]
    Core(#[from] Error),
}

/// The geometry seam.
///
/// [`GeometryObs`] is the shared representation between
/// perception and fusion; if it leaked provider specifics, the
/// multi-provider design would collapse. No provider name, model family or
/// transport appears in this trait — providers are configuration values.
///
/// Contract:
///
/// - [`produce`](Self::produce) **may be slow**; it runs on whichever path
///   (fast/slow) configuration assigns. Output is stamped with
///   the **acquisition** time of its inputs, never completion time, so
///   late geometry is late but correctly placed.
/// - Providers receive measured poses and uncertainty in
///   [`ProviderBatch`]; they never query a stored "current pose".
/// - Mocap-derived data is tracking, not terrain: no provider turns
///   rigid-body hulls or marker centroids into `GeometryObs`.
/// - Synchronous by design; concurrency is the pipeline's job, not the
///   trait's.
pub trait GeometryProvider: Send {
    /// The stable identity of this provider within the session.
    fn id(&self) -> ProviderId;

    /// What this provider is: inputs, licence, σ model, cost.
    fn manifest(&self) -> ProviderManifest;

    /// Which observations this provider wants, and at what cadence.
    fn demand(&self) -> Demand;

    /// Turns a batch of observations plus resolved views into geometry
    /// evidence stamped with the inputs' acquisition time.
    ///
    /// # Errors
    ///
    /// [`ProviderError`] on missing inputs or computation failure; the
    /// provider is then treated as degraded.
    fn produce(&mut self, batch: ProviderBatch) -> Result<Vec<GeometryObs>, ProviderError>;
}

#[cfg(test)]
mod tests {
    use super::{Intrinsics, RaySegment, is_unit_normal};
    use crate::support::PositiveFinite;

    #[test]
    fn unit_normal_checks_each_component_in_the_squared_norm() {
        // Every component is nonzero, so dropping or negating any squared
        // term moves the norm away from one.
        assert!(is_unit_normal([2.0 / 3.0, 2.0 / 3.0, 1.0 / 3.0]));
        assert!(is_unit_normal([0.6, 0.8, 0.0]));
    }

    #[test]
    fn ray_segment_accessors_return_the_validated_endpoints() {
        let origin = [2.5, -3.25, 4.75];
        let end = [-5.5, 6.25, -7.75];
        let ray = RaySegment::new(origin, end).expect("finite endpoints");

        assert_eq!(ray.origin(), origin);
        assert_eq!(ray.end(), end);
    }

    #[test]
    fn intrinsics_accessors_return_the_validated_parameters() {
        let intrinsics = Intrinsics::new(
            640,
            480,
            PositiveFinite::new(523.5).expect("positive focal length"),
            PositiveFinite::new(524.5).expect("positive focal length"),
            319.25,
            239.75,
        )
        .expect("valid dimensions and principal point");

        assert_eq!(intrinsics.width(), 640);
        assert_eq!(intrinsics.height(), 480);
        assert_eq!(intrinsics.fx(), 523.5);
        assert_eq!(intrinsics.fy(), 524.5);
        assert_eq!(intrinsics.cx(), 319.25);
        assert_eq!(intrinsics.cy(), 239.75);
    }
}
