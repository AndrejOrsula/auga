//! CubeCL kernels, fusion engine and derived views for `auga`.
//!
//! Configured via
//!   [`FusionResponseConfig`](auga_core::config::FusionResponseConfig)
//!   (schema'd in `auga_core`, converted here).
//!
//! Nothing here
//!   produces terrain: a hull is never fused, its swept path is never
//!   permanent free space, and no deposition is inferred.
//!
//! A [`HullMask`](dynamics::HullMask) is applied at the two places
//!   evidence can enter, both strictly **before**
//!   [`cpu::fuse_voxel_response`]: an element whose measured location the
//!   mask fully suppresses is refused in the **mark** phase (so it
//!   allocates nothing and the map-state hash is unchanged by it), and a
//!   candidate voxel inside an active exclusion has its weight multiplied
//!   by the mask's Q0.16 factor through the same
//!   [`response::apply_factor_q16`] primitive `r(age)` uses. The factor is
//!   `≤ RESP_ONE`, so nothing here can raise a weight, write a signed
//!   distance or create a zero crossing; with an empty mask the whole path
//!   is the arithmetic identity and [`cpu::CpuIntegrator::integrate`] is
//!   defined as exactly that call.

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
