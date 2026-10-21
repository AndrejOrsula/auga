//! Coordinate frames.
//!
//! SI throughout: metres, seconds, radians. Right-handed frames.
//!
//! The frame *kind* is a zero-sized marker type checked at compile time;
//! the specific runtime *instance* — which body, which sensor — is a
//! [`FrameInstance`] value checked when poses are composed. Enum
//! const-generic parameters would express the kind more directly but require
//! the unstable `adt_const_params`; marker types work on stable today.

use crate::id::{BodyId, SourceId};

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::World {}
    impl Sealed for super::Map {}
    impl Sealed for super::Body {}
    impl Sealed for super::Sensor {}
}

/// A coordinate-frame kind, implemented only by the zero-sized markers
/// [`World`], [`Map`], [`Body`] and [`Sensor`].
///
/// The trait is sealed: the set of frame kinds is closed by design, so downstream crates pick from these four rather than adding
/// their own.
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

/// The global metric reference frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct World;

/// The map's voxel-lattice origin frame: identical to [`World`] by
/// construction (same origin and orientation; no offset is configurable).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Map;

/// The frame of a tracked rigid body (rover, tool, calibration wand);
/// instanced by [`BodyId`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Body;

/// A sensor's optical frame; instanced by [`SourceId`].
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

/// The erased runtime identity of a frame: which concrete world, map, body
/// or sensor a pose endpoint refers to.
///
/// Composition of two poses compares these values on the shared endpoint and
/// returns [`Error::FrameInstanceMismatch`](crate::Error::FrameInstanceMismatch)
/// when they differ.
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
