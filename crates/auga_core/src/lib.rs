//! Core domain types for `auga`: identifiers, errors, session time and
//! typed SE(3) frames.
//!
//! This crate carries no GPU, no I/O, no ML and no async runtime, reads no clock, and compiles for `wasm32-unknown-unknown`. SI
//! units throughout: metres, seconds (nanosecond-resolution timestamps),
//! radians; right-handed frames.
//!
//! # Features
//!
//! - `serde` (default): `serde` derives on the plain-data types
//!   (identifiers, time, [`FrameInstance`]).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod error;
mod frame;
mod id;
mod pose;
mod time;

pub use error::{Error, Result};
pub use frame::{Body, Frame, FrameInstance, Map, Sensor, World};
pub use id::{BodyId, ProviderId, SourceId};
pub use pose::{Pose, Rotation};
pub use time::{Duration, Timestamp};
