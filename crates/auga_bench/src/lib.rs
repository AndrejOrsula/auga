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

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod accuracy;
pub mod analytic;
pub mod capture;
pub mod fidelity;
pub mod golden;
pub mod synthetic;
