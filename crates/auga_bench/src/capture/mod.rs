//! Bounded, read-only NatNet raw-byte capture tools.
//!
//! The tools store verbatim datagrams in a versioned container with duration,
//! packet, and byte limits. They hash the capture with SHA-256 and produce
//! sanitized subsets that can be checked against the full capture. Synthetic
//! fixtures follow NatNet 4.1 framing and test loopback behavior only; they do
//! not test live Motive behavior.
//!
//! Decoding stops after reading the 4-byte `u16 id + u16 size` frame header
//! for telemetry and subset selection. Unicast capture can send the
//! `NAT_CONNECT` hello required for subscription. The tool has no
//! `SetProperty` path. Only the bench capture engine reads a clock.

pub mod cli;
pub mod container;
pub mod frame;
pub mod net;
pub mod sanitize;
pub mod sha256;
pub mod synthetic;
