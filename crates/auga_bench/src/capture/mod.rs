//! Bounded, read-only NatNet raw-byte capture tooling.
//!
//! Captures verbatim datagrams in a versioned container, with duration,
//! packet, and byte limits; SHA-256 hashes; and hash-verifiable sanitized
//! subsets. Synthetic fixtures are NatNet-4.1-shaped and prove loopback
//! behavior only, not live Motive behavior.
//!
//! The only decoding is the 4-byte `u16 id + u16 size` framing peek for
//! telemetry and subset selection. The tool can send only the NAT_CONNECT
//! hello required for unicast subscription; it has no `SetProperty` path. Clock reads are confined to the bench capture engine.

pub mod cli;
pub mod container;
pub mod frame;
pub mod net;
pub mod sanitize;
pub mod sha256;
pub mod synthetic;
