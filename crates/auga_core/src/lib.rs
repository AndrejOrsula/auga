//! Domain types and contracts shared by ingest, fusion and output. No GPU,
//! transport, machine-learning, async runtime or wall-clock access. The
//! optional `persist` feature uses caller-provided [`std::io::Read`] and
//! [`std::io::Write`] values.
//!
//! Values use SI units: metres, seconds, nanosecond-resolution timestamps and
//! radians. Right-handed frame tags in [`Pose<From, To>`] reject invalid
//! compositions at compile time.
//!
//! # Find an API by task
//!
//! - **Name frames and transform poses:** [`Frame`], [`FrameInstance`],
//!   [`Pose`], [`World`], [`Body`], [`Sensor`], and [`Map`] (the frame marker).
//! - **Track and query a body:** [`PoseBuffer`], [`PoseSource`],
//!   [`PoseBuffer::at`], [`SensorMount`] and [`sensor_pose_at`]. Query at the
//!   acquisition time; do not cache a "current pose". Interpolation bounds
//!   depend on the motion envelope declared by the caller; see [`PoseBuffer`].
//! - **Describe a source or its data:** [`SourceDescriptor`], [`Capability`],
//!   [`DeviceProvenance`], [`StreamSource`], [`Observation`] and [`Payload`].
//!   Capabilities determine routing; vendor and model names are provenance.
//! - **Provide geometry or update products:** [`GeometryProvider`],
//!   [`GeometryObs`], [`GeometryEvidence`], [`Demand`], [`DynamicsPolicy`],
//!   [`ChangeDetector`], [`DerivedView`], [`DemCell`], [`DemProduct`] and
//!   [`Sink`]. Geometry needs measured evidence. DEM cells retain
//!   `Observed`, `Stale` or `Unobserved`; an `Unobserved` cell has no height,
//!   uncertainty or source mask ([`UnobservedReason`]).
//! - **Work with a map:** [`map::Map`], [`VoxelBlock`], [`BlockId`],
//!   [`MapStateHash`], and [`Map::save`](map::Map::save) / [`Map::load`](map::Map::load)
//!   when `persist` is enabled. The root [`Map`] name is reserved for the
//!   frame marker; the map data type is [`map::Map`]. Loaded maps are priors
//!   with explicit weight attenuation, not new measurements.
//! - **Configure, seed or record evaluation data:** [`ConfigSchema`],
//!   [`ConfigHash`], [`seed_for`], and (with `serde`)
//!   [`GroundTruthFile`](ground_truth::GroundTruthFile).
//!
//! # Features
//!
//! All three features are enabled by default. `serde` adds serialization for
//! supported plain-data types, including identifiers, time, [`FrameInstance`]
//! and ground-truth records; [`Pose`] and [`Rotation`] are not serialized.
//! `config` implies `serde` and adds schema validation, canonical TOML and
//! configuration hashing through [`ConfigSchema`]. `persist` implies `config`
//! and adds map save/load over `Read` and `Write`; it adds no filesystem,
//! network, async or clock access.
//!
//! With `--no-default-features`, the core still provides its frame, pose, map,
//! source and seam types. Configuration, persistence and serde support are
//! disabled.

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
