//! Configure a deployment, record a bounded NatNet session, replay and export
//! sessions, inspect recordings, or assemble a live DEM from external depth
//! frames.
//!
//! - [`config`] defines deployment TOML and its recorded identity.
//! - [`run`] records live NatNet observations in an `AUGASES` session.
//! - [`pipeline`] replays sessions into deterministic `AUGAEXP/1` products.
//! - [`inspect`] reports session contents and replay acceptance without
//!   validating or modifying the session.
//! - [`dem_live`] integrates external depth frames into a DEM.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod config;
pub mod dem_live;
pub mod inspect;
pub mod pipeline;
pub mod run;

pub use config::{
    BodyConfig, CORRECTED_STAMP_PROVENANCE, CalibrationConfig, ClockConfig, DeploymentConfig,
    HealthConfig, HullConfig, IdentityConfig, PoseConfig, RosConfig, RuntimeLimits, SourceConfig,
};
pub use inspect::{
    BodyTrack, EventCounts, FrameSample, InspectError, ReplayDigest, ReplayVerdict,
    SessionInspection, TrackGap, TrackStats, inspect_session,
};
pub use pipeline::{
    ClockEvidence, ExportBundle, ExportError, ExportIdentity, ProductFamily, ReplayProducts,
    replay_session,
};
#[cfg(feature = "ros")]
pub use pipeline::{ReplaySnapshot, ReplayTimeline, replay_timeline};
pub use run::{RunError, RunProgress, RunStop, RunSummary, run_session, run_session_with_progress};
