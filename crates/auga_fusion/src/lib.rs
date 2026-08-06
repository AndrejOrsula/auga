//! CubeCL kernels, fusion engine and derived views for `auga`.
//!
//! Everything here
//! is plain sequential CPU code; the GPU seam is documented in [`alloc`]
//! and [`cpu`].

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod alloc;
pub mod cpu;
pub mod dem;
