//! CubeCL kernels, fusion engine and derived views for `auga`.
//!
//! Configured via
//!   [`FusionResponseConfig`](auga_core::config::FusionResponseConfig)
//!   (schema'd in `auga_core`, converted here).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod alloc;
pub mod change;
pub mod cpu;
pub mod dem;
pub mod gpu;
pub mod response;
