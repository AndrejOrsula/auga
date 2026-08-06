//! Small, copyable identifiers for the entities the system tracks.
//!
//! Identifiers are opaque `u32` newtypes assigned by the session
//! configuration and ingest adapters — they are *not* required to equal any
//! wire-level id (e.g. a NatNet streaming id); adapters own that mapping.

/// Identifier of an observation source (camera, mocap stream, …).
///
/// A source is anything implementing the stream-source contract: it emits
/// timestamped observations under exactly one `SourceId`.
///
/// ```
/// use auga_core::SourceId;
/// let a = SourceId::new(3);
/// assert_eq!(a.get(), 3);
/// assert_eq!(a.to_string(), "3");
/// assert_ne!(a, SourceId::new(4));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(transparent))]
pub struct SourceId(u32);

/// Identifier of a tracked rigid body (rover, tool, calibration wand).
///
/// ```
/// use auga_core::BodyId;
/// let rover = BodyId::new(7);
/// assert_eq!(rover.get(), 7);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(transparent))]
pub struct BodyId(u32);

/// Identifier of a geometry provider.
///
/// ```
/// use auga_core::ProviderId;
/// assert_eq!(ProviderId::new(0), ProviderId::new(0));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(transparent))]
pub struct ProviderId(u32);

macro_rules! id_impl {
    ($name:ident) => {
        impl $name {
            /// Wraps a raw identifier value.
            #[must_use]
            pub const fn new(raw: u32) -> Self {
                Self(raw)
            }

            /// Returns the raw identifier value.
            #[must_use]
            pub const fn get(self) -> u32 {
                self.0
            }
        }

        impl core::fmt::Display for $name {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                write!(f, "{}", self.0)
            }
        }
    };
}

id_impl!(SourceId);
id_impl!(BodyId);
id_impl!(ProviderId);
