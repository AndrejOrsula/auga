//! Facade for `auga`: feature-gated re-exports and pipeline assembly.
//!
//! Skeleton crate: no content yet.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod config;
pub mod pipeline;
pub mod run;

pub use config::{
    BodyConfig, CORRECTED_STAMP_PROVENANCE, CalibrationConfig, ClockConfig, DeploymentConfig,
    HealthConfig, HullConfig, IdentityConfig, PoseConfig, RosConfig, RuntimeLimits, SourceConfig,
};
pub use pipeline::{
    ClockEvidence, ExportBundle, ExportError, ExportIdentity, ProductFamily, ReplayProducts,
    replay_session,
};
pub use run::{RunError, RunSummary, run_session};
