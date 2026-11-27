//! Development-only benchmarks and fixtures; not published.
//!
//! [`analytic`] generates seeded geometry and pose evidence; [`accuracy`]
//! evaluates CPU fusion; [`capture`] handles synthetic or recorded packet
//! fixtures; [`fidelity`] scores reconstruction; [`ground_truth`] builds
//! contact observations; [`holdout`] checks evaluation separation.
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
