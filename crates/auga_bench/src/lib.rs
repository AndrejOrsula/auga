//! Development-only benchmarks and fixtures. This crate is never published.
//!
//! - [`analytic`] generates seeded, closed-form geometry and pose evidence.
//! - [`accuracy`] evaluates the CPU fusion path against analytic truth.
//! - [`synthetic`] replays the committed Blender render fixture in pure Rust.
//! - [`fidelity`] checks that rendered fixture through the real integrator.
//! - [`capture`] records bounded NatNet raw bytes; it does not control Motive.
//! - [`ground_truth`] loads the artifact format; [`accuracy::gt_points`]
//!   scores captured points against a DEM.
//! - [`golden`] provides deterministic comparison scaffolding; no golden data
//!   is committed.
//!
//! Synthetic truth does not establish real-world accuracy. Point-based scores
//! evaluate captured points; analytic scores evaluate DEM cells. The TSDF
//! signed-distance comparison is unavailable because the workspace
//! has no interpolated query. Nearest-voxel values are not interpolated.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod accuracy;
pub mod analytic;
pub mod capture;
pub mod fidelity;
pub mod golden;
pub mod ground_truth;
pub mod holdout;
pub mod synthetic;

pub use holdout::{
    BoundDemView, BoundViewError, EvaluationManifest, EvaluationOutcome, LeakedPoint,
    ManifestError, ManifestIdentity, SessionRole, SessionRoleEntry, evaluate_holdout,
};
