//! Bounded, read-only NatNet **raw-byte** capture tooling.
//!
//! It records datagrams
//! **verbatim** into a versioned little-endian container
//! ([`container`]), bounded by duration, packet count and bytes
//! ([`net`]), hashes everything with SHA-256 ([`sha256`]), and extracts a
//! committable subset that provably resolves against the full capture
//! ([`sanitize`]). Synthetic NatNet-4.1-*shaped* fixtures live in
//! [`synthetic`]; the `natnet_capture` binary's argument handling (with
//! its explicit-interface refusals) in [`cli`].
//!
//! # The raw-bytes line (binding)
//!
//! NatNet decoding is limited to the four-byte id and size framing peek in [`frame`], used for telemetry and subset selection rather than validation.
//!
//! The capture engine transmits at most the NAT_CONNECT hello
//! (`"Ping\0"`) needed for unicast subscription. No `GetProperty`, no
//! MODELDEF request, and **no `SetProperty` code path exists anywhere in
//! this crate**.
//!
//! # Timing scope
//!
//! Receive timestamps leave the tool as data in the container; the integration path does not read a clock.

pub mod cli;
pub mod container;
pub mod frame;
pub mod net;
pub mod sanitize;
pub mod sha256;
pub mod synthetic;
