//! Dev-only accuracy and latency harness for `auga` (never published).
//!
//! Truth is mathematics, never
//! a second implementation of the thing under test.
//!
//! `tests/golden.rs` pins the miniature deterministic CPU session's map-state hash and accuracy numbers.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod accuracy;
pub mod analytic;
pub mod golden;
