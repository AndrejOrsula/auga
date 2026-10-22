//! The shared error type of the workspace.
//!
//! Downstream crates define their own `thiserror` enums and convert with
//! `#[from]`; nothing widens this enum from outside and nothing returns
//! `Box<dyn Error>` on a library path.

use crate::frame::FrameInstance;

/// Errors produced by `auga_core` operations.
///
/// The enum is `#[non_exhaustive]`, so downstream matches must include a
/// wildcard arm.
///
/// ```
/// use auga_core::Error;
/// let err = Error::NotImplemented("map streaming");
/// assert_eq!(err.to_string(), "not implemented: map streaming");
/// ```
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The requested capability exists in the design but has no
    /// implementation yet. Honest stubs return this instead of fabricating
    /// output.
    #[error("not implemented: {0}")]
    NotImplemented(&'static str),

    /// Two poses were composed whose shared frame refers to different
    /// runtime instances (e.g. two different tracked bodies).
    #[error("frame instance mismatch: expected {expected}, found {found}")]
    FrameInstanceMismatch {
        /// The instance the left-hand pose maps into.
        expected: FrameInstance,
        /// The instance the right-hand pose maps out of.
        found: FrameInstance,
    },

    /// A rotation could not be built from the given components
    /// (zero-norm or non-finite input).
    #[error("invalid rotation: {0}")]
    InvalidRotation(&'static str),

    /// Composing two finite poses overflowed: a component of the composed
    /// translation is not finite. Refused rather than returned, since a
    /// pose with an infinite translation places geometry nowhere.
    #[error("pose composition produced a non-finite translation")]
    NonFiniteComposition,
}

/// Convenience alias: `auga_core` results default to [`Error`].
///
/// ```
/// use auga_core::{Error, Result};
/// fn stub() -> Result<u32> {
///     Err(Error::NotImplemented("stub"))
/// }
/// assert!(stub().is_err());
/// ```
pub type Result<T, E = Error> = core::result::Result<T, E>;
