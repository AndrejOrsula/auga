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

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod accuracy;
pub mod analytic;
pub mod capture;
pub mod golden;
