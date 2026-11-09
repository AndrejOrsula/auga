//! Core domain types for `auga`: identifiers, errors, session time and
//! typed SE(3) frames.
//!
//! This crate carries no GPU, no I/O, no ML and no async runtime, reads no clock, and compiles for `wasm32-unknown-unknown`. SI
//! units throughout: metres, seconds (nanosecond-resolution timestamps),
//! radians; right-handed frames.
//!
//! The map struct itself stays at
//!   [`map::Map`] because `auga_core::Map` is the map *frame* marker.
//!
//! The extraction that produces the DEM heights is `auga_fusion::dem`.
//!
//! The pose buffer uses
//!   translational lerp + quaternion SLERP between
//!   bracketing samples, `max_extrapolation`-bounded extrapolation and
//!   dropout ([`PoseError::Gap`]) refusal, with the interpolation miss folded
//!   into [`PoseSample`]'s `sigma_t`/`sigma_r` as an upper bound on the true
//!   error that holds for **every twice-differentiable trajectory obeying the
//!   caller-declared motion envelope** (speed, angular rate, acceleration and
//!   angular acceleration) — conditional on that declaration and on nothing
//!   else, assuming in particular nothing about the path's shape or about how
//!   it is traversed in time, and derived from the declaration rather than
//!   from the samples the interpolation is checked against. It also implements
//!   [`PoseSource`] (timestamp-ordered history with duplicate-timestamp
//!   replacement, never a cached pose).
//! - [`SensorMount`] + [`sensor_pose_at`] — the one model-neutral mount
//!   contract and acquisition-time resolver composing
//!   `T_world←sensor(t) = T_world←body(t) · T_body←sensor`, propagating pose,
//!   mount/calibration and clock uncertainty into a
//!   [`FrameTransformUncertainty`] (reused, not redefined).
//!
//!   A hull is geometry attached to a tracked entity and nothing else: no
//!   path here produces a terrain surface, free space, a DEM height or a
//!   [`GeometryObs`].
//!
//! The capture and evaluation tools share the [`ground_truth`] record format.
//!
//! # Features
//!
//! - `serde` (default): `serde` derives on the plain-data types
//!   (identifiers, time, [`FrameInstance`]) and the [`ground_truth`] format
//!   types.
//! - `config` (default, implies `serde`): the [`config`] module and its
//!   `auga_derive`/`toml` dependencies, and the TOML reader
//!   [`GroundTruthFile::parse`](ground_truth::GroundTruthFile::parse).
//!   Feature-gated so the
//!   `--no-default-features`/wasm32 builds keep proving the minimal core
//!   carries no `std::io` surface at all; adds no
//!   dependencies.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

// The `ConfigSchema` derive expands to `::auga_core::config::…` paths so it
// works unmodified in downstream crates; this self-alias makes those paths
// resolve inside `auga_core` itself (the `serde`-internal-derive pattern).
#[cfg(feature = "config")]
extern crate self as auga_core;

pub mod camera;
#[cfg(feature = "config")]
pub mod config;
mod descriptor;
mod error;
mod frame;
#[cfg(feature = "serde")]
pub mod ground_truth;
pub mod hull;
mod id;
pub mod map;
mod pose;
pub mod seam;
pub mod seed;
mod support;
mod time;

#[cfg(feature = "config")]
pub use config::{ConfigError, ConfigHash, ConfigSchema, ParamSpec, Schema};
pub use descriptor::{
    CalibrationRef, Capability, CapabilitySet, DescriptorError, DeviceProvenance, IngestPath,
    RollingShutter, RowOrder, Shutter, ShutterError, SourceDescriptor,
};
pub use error::{Error, Result};
pub use frame::{Body, Frame, FrameInstance, Map, Sensor, World};
pub use id::{BodyId, ProviderId, SourceId};
// `map::Map` is deliberately not re-exported here: `Map` at the crate root
// is the frame marker. Use `auga_core::map::Map` for the struct.
pub use map::SlabPoolError;
pub use map::{
    Aabb, BlockHandle, BlockHash, BlockId, BlockMeta, BlockState, MapError, MapParams,
    MapStateHash, SlabPool, Voxel, VoxelBlock, VoxelIndex,
};
#[cfg(feature = "persist")]
pub use map::{AttenuationFactor, MapProvenance, PersistError};
#[cfg(feature = "persist")]
pub use map::{MapSourceProvenance, SessionSpan};
pub use pose::{Pose, PoseBuildError, Rotation};
pub use seam::change::{ChangeDetector, ChangeMask};
pub use seam::dem::{
    DemCell, DemColumn, DemProduct, DemProductError, NonEmptySourceMask, SurfaceEstimate,
    UnobservedReason,
};
pub use seam::derived::{DerivedView, DirtySet};
pub use seam::dynamics::{
    DynCtx, DynamicsMask, DynamicsMaskError, DynamicsPolicy, ExclusionVolume,
};
pub use seam::geometry::{
    Demand, DepthUncertainty, EvidenceKind, FramePrior, FrameRef, FrameTransformUncertainty,
    GeometryEvidence, GeometryObs, GeometryProvider, GeometryUncertaintyPrior, Intrinsics,
    KindPrior, ManifestError, NormalUncertainty, OrientedPointUncertainty, ProviderBatch,
    ProviderError, ProviderManifest, RaySegment, RayUncertainty, ResolvedView,
    UncertaintyDeclaration,
};
pub use seam::ingest::{
    DepthBuf, HealthState, IlluminationSample, ImageBuf, MarkerSample, Observation, Payload,
    PixelFormat, Poll, SourceError, SourceHealth, StreamSource,
};
pub use seam::odometry::{
    CandidatePoseSource, ClockDomainId, OdometryFrameId, OdometryStamp, OdometryTwist,
    WheelOdometrySample,
};
pub use seam::pose::{
    BoundedText, BoundedTextError, CalibrationHash, GapReason, IntervalAssessment, MountProvenance,
    PoseBuffer, PoseError, PoseSample, PoseSource, RigidBodySample, SensorMount, sensor_pose_at,
};
pub use seam::session::{ClockModel, Recorder, Replayer, SessionError, SessionEvent};
pub use seam::sink::{Product, ProductKind, Rate, Sink, SinkError};
pub use seed::seed_for;
pub use support::{
    Buf, Covariance3, Covariance6, FloatScalar, InvalidValue, PositiveFinite, Probability,
    ValidityMask,
};
pub use time::{Duration, Timestamp};
