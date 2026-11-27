//! Coordinate-frame kinds and runtime frame identities.
//!
//! Frames are right-handed and use SI units: metres, seconds and radians.
//! Zero-sized marker types check frame kinds at compile time;
//! [`FrameInstance`] checks the specific body or sensor when poses compose.

use crate::id::{BodyId, SourceId};

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::World {}
    impl Sealed for super::Map {}
    impl Sealed for super::Body {}
    impl Sealed for super::Sensor {}
}

/// One of the sealed frame kinds: [`World`], [`Map`], [`Body`] or [`Sensor`].
pub trait Frame: sealed::Sealed + Copy + core::fmt::Debug + 'static {
    /// The runtime identity a value of this frame kind carries: `()` for the
    /// singleton frames ([`World`], [`Map`]), an id for the instanced ones
    /// ([`Body`], [`Sensor`]).
    type Instance: Copy + PartialEq + core::fmt::Debug;

    /// Human-readable kind name, used in diagnostics.
    const NAME: &'static str;

    /// Erases the typed instance into a [`FrameInstance`] value.
    fn instance(id: Self::Instance) -> FrameInstance;
}

/// Global metric reference frame. Mocap adapters map their world axes to
/// right-handed Z-up; otherwise configuration defines this frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct World;

/// Voxel-lattice origin frame, identical in origin and orientation to [`World`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Map;

/// Tracked rigid-body frame, identified by [`BodyId`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Body;

/// Sensor optical frame, identified by [`SourceId`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Sensor;

impl Frame for World {
    type Instance = ();
    const NAME: &'static str = "world";
    fn instance((): ()) -> FrameInstance {
        FrameInstance::World
    }
}

impl Frame for Map {
    type Instance = ();
    const NAME: &'static str = "map";
    fn instance((): ()) -> FrameInstance {
        FrameInstance::Map
    }
}

impl Frame for Body {
    type Instance = BodyId;
    const NAME: &'static str = "body";
    fn instance(id: BodyId) -> FrameInstance {
        FrameInstance::Body(id)
    }
}

impl Frame for Sensor {
    type Instance = SourceId;
    const NAME: &'static str = "sensor";
    fn instance(id: SourceId) -> FrameInstance {
        FrameInstance::Sensor(id)
    }
}

/// Runtime identity of a pose endpoint. Composition rejects unequal shared
/// endpoints with [`Error::FrameInstanceMismatch`](crate::Error::FrameInstanceMismatch).
///
/// ```
/// use auga_core::{BodyId, FrameInstance};
/// let a = FrameInstance::Body(BodyId::new(1));
/// assert_ne!(a, FrameInstance::Body(BodyId::new(2)));
/// assert_eq!(a.to_string(), "body(1)");
/// assert_eq!(FrameInstance::World.to_string(), "world");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FrameInstance {
    /// The single global reference frame.
    World,
    /// The single map-lattice frame.
    Map,
    /// A specific tracked rigid body.
    Body(BodyId),
    /// A specific sensor's optical frame.
    Sensor(SourceId),
}

impl core::fmt::Display for FrameInstance {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::World => write!(f, "{}", World::NAME),
            Self::Map => write!(f, "{}", Map::NAME),
            Self::Body(id) => write!(f, "{}({id})", Body::NAME),
            Self::Sensor(id) => write!(f, "{}({id})", Sensor::NAME),
        }
    }
}
