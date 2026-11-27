//! CPU and optional GPU fusion, change detection, dynamic exclusion, and DEM views.
//! The crate updates the map defined by `auga_core` and derives products from
//! its measurements. It does not turn missing evidence into geometry.
//!
//! - [`cpu`] is the deterministic reference integrator. Its documented update
//!   rules define the behavior the GPU backend compares against.
//! - [`dem`] extracts observed zero crossings and preserves `Stale` and
//!   `Unobserved` states.
//! - [`response`] and [`change`] handle changing evidence. Change detection
//!   emits remeasurement hints; it does not write the map.
//! - [`dynamics`] builds time-indexed exclusions from tracked hulls. Hulls
//!   suppress static evidence but never create terrain or permanent free space.
//! - [`gpu`] provides the optional CubeCL backend. CPU-only response curves are not applied on the GPU.
//!
//! [`alloc`] keeps block assignment deterministic by sorting marked block IDs
//! before allocation. `observability`, `rgbd`, and `weights` provide sensor
//! diagnostics, RGB-D projection, and evidence weighting utilities.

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
