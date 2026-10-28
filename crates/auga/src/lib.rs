//! Facade for `auga`: deployment config, the live receive-only run, replay
//! and export of recorded sessions, and session inspection.
//!
//! - [`config`]: the deployment TOML and its recorded identity.
//! - [`run`]: a bounded live NatNet recording into an `AUGASES` session.
//! - [`pipeline`]: deterministic replay and the `AUGAEXP/1` products.
//! - [`inspect`]: a structural, explicitly unvalidated view of a session
//!   (track, gaps, health, replay verdict) for operators.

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
