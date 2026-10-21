//! Dev-only accuracy and latency harness for `auga` (never published).
//!
//! Truth is mathematics, never
//! a second implementation of the thing under test.
//!
//! `tests/golden.rs` pins the miniature deterministic CPU session's map-state hash and accuracy numbers.

//! Raw bytes only: no NatNet decoding beyond the 4-byte
//! id+size framing peek; no `SetProperty` code path anywhere; the
//! clock reads for timeouts and receive timestamps are confined to
//! [`capture::net`].

//! A committed render fixture (RGB + exact planar depth +
//! exact normals + exact DEM) is replayed by a **pure-Rust**
//! [`StreamSource`](auga_core::StreamSource) through the frozen ingest seam
//! (RGB → `Payload::Image`, depth → `Payload::Depth` with an explicit
//! `ValidityMask`). No Blender/`bpy`/native dependency enters the build; the
//! rendered depth reprojects onto the rendered surface (the Cycles Position
//! pass) within `f32` precision and the emitted observation stream is
//! byte-deterministic given a seed.


//! It scores a loaded ground-truth artifact
//! against an extracted DEM **at each point's own `(x, y)`**, reporting
//! RMS / MAE / p95 / bias split by the cell state each point landed in,
//! with the observability fraction, the population's σ_gt and the
//! coverage-against-plan line printed every time.
//!
//! **This is the project's second accuracy number and it is a different
//! population from the first.** [`accuracy::DemAccuracy`] is a statistic
//! over DEM *cells* against a closed-form scene (the 1 mm RMS limit);
//! [`accuracy::GtPointAccuracy`] is a statistic over ground-truth *points*
//! against a physically captured artifact. Separate types, separate names,
//! shared percentile and fraction conventions. A comparison against
//! the TSDF's signed distance at a point's `(x, y, z)` is **not
//! implemented**: no interpolated signed-distance query exists in this
//! workspace, and the nearest-voxel lookup that does exist must not be
//! shipped under that phrase. The module docs name what is missing.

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
