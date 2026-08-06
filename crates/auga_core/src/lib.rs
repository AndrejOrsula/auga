//! Core domain types for `auga`: identifiers, errors, session time and
//! typed SE(3) frames.
//!
//! This crate carries no GPU, no I/O, no ML and no async runtime, reads no clock, and compiles for `wasm32-unknown-unknown`. SI
//! units throughout: metres, seconds (nanosecond-resolution timestamps),
//! radians; right-handed frames.
//!
//! The map struct itself stays at
//!   [`map::Map`] because `auga_core::Map` is the map *frame* marker.
//!
//! # Features
//!
//! - `serde` (default): `serde` derives on the plain-data types
//!   (identifiers, time, [`FrameInstance`]).
//! - `config` (default, implies `serde`): the [`config`] module and its
//!   `auga_derive`/`toml`/`blake3` dependencies.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

// The `ConfigSchema` derive expands to `::auga_core::config::…` paths so it
// works unmodified in downstream crates; this self-alias makes those paths
// resolve inside `auga_core` itself (the `serde`-internal-derive pattern).
#[cfg(feature = "config")]
extern crate self as auga_core;

#[cfg(feature = "config")]
pub mod config;
mod error;
mod frame;
mod id;
pub mod map;
mod pose;
mod time;

#[cfg(feature = "config")]
pub use config::{ConfigError, ConfigHash, ConfigSchema, ParamSpec, Schema};
pub use error::{Error, Result};
pub use frame::{Body, Frame, FrameInstance, Map, Sensor, World};
pub use id::{BodyId, ProviderId, SourceId};
// `map::Map` is deliberately not re-exported here: `Map` at the crate root
// is the frame marker. Use `auga_core::map::Map` for the struct.
pub use map::{
    Aabb, BlockHandle, BlockHash, BlockId, BlockMeta, BlockState, MapError, MapParams, SlabPool,
    Voxel, VoxelBlock, VoxelIndex,
};
pub use pose::{Pose, Rotation};
pub use time::{Duration, Timestamp};
