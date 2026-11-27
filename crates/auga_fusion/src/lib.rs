//! Fuse observations into an `auga_core` map and derive terrain views.
//! [`cpu::CpuIntegrator`] and [`cpu::fuse_voxel`] define the deterministic CPU
//! reference; [`dem::DemView`] extracts observed zero crossings while keeping
//! stale and unobserved cells distinct.
//!
//! [`response`]
//! defines those curves, [`change`] emits map-independent change hints, and
//! [`dynamics`] builds time-bounded hull exclusions without creating terrain
//! or permanent free-space evidence. [`alloc`] gives block IDs deterministic
//! slots; [`observability`], [`rgbd`], and [`weights`] provide diagnostics,
//! projection, and weighting.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod alloc;
pub mod change;
pub mod cpu;
pub mod dem;
pub(crate) mod detmath;
pub mod dynamics;
pub mod gpu;
pub mod observability;
pub mod response;
pub mod rgbd;
pub mod weights;

pub use rgbd::{RgbdCalibration, RgbdCalibrationError, RgbdProvider};
pub use weights::{ConfidenceCurve, IncidenceCurve, LorentzCurve, WeightCurves};
