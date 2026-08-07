//! Cameras, decode, NatNet adapter, pose buffer, clock and record/replay
//! for `auga`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod command;
pub mod mocap;
pub mod synthetic;

pub use mocap::{
    NatNetDecoder, body_id_for, world_point_from_motive, world_pose_from_rigid_body,
    world_rotation_from_motive,
};
pub use synthetic::{
    SyntheticNatNetSource, motive_orientation_from_world, motive_point_from_world, wire_id_for,
};
