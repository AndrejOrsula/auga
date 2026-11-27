//! The session seam: [`Recorder`], [`Replayer`] and recorded session events.

use crate::id::SourceId;
use crate::seam::ingest::Observation;
use crate::support::Probability;
use crate::time::{Duration, Timestamp};

/// Maps a source's own clock onto the session timeline.
///
/// Estimated by `auga_io` and recorded in
/// the session so replay uses the identical mapping. `auga_core` itself
/// never reads a clock.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClockModel {
    /// Offset of the source clock relative to the session timeline.
    pub offset: Duration,
    /// Drift rate in parts per million.
    pub drift_ppm: f64,
    /// Confidence in the estimate; low-confidence sources carry inflated
    /// stamp uncertainty downstream — confidence is stated,
    /// never defaulted.
    pub confidence: Probability,
    /// The session instant the model was last updated.
    pub updated: Timestamp,
}

/// One recorded event of a session.
///
/// This enum records raw observations, including pose samples carried as
/// [`Payload::Poses`](crate::seam::ingest::Payload::Poses), and clock-model
/// updates. Replay recomputes derived products instead of recording them.
///
/// Calibration, the full config and its hash are not event variants. They
/// are session-scoped facts, not timed events, and the recorder receives
/// them once at construction. The session contract requires that a session
/// record these values but does not prescribe how. The `auga` container
/// stores them in its header (`auga_io::session::SessionHeader`). See
/// [`Recorder`] for what this seam carries.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum SessionEvent {
    /// A raw observation, exactly as ingested.
    Observation(Observation),
    /// A clock-model update for one source.
    Clock {
        /// The source whose clock model changed.
        source: SourceId,
        /// The new model.
        model: ClockModel,
    },
}

/// A session-recording failure. `#[non_exhaustive]`.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum SessionError {
    /// The backing storage failed (write error, out of space, closed).
    #[error("session storage failure: {0}")]
    Storage(String),
}

/// The recording half of the session seam.
///
/// The trait is **container-agnostic**: no recording-format or container
/// type appears in its signatures. A format migration therefore does not
/// change correctness tests, which hash derived map state rather than
/// container bytes.
///
/// Contract:
///
/// - Records each [`SessionEvent`] it receives, including raw
///   [`Observation`]s and clock-model updates. It does not record derived
///   products.
/// - Does not carry calibration, the full config or the config hash. A
///   session must record those values, but they are not timed events and a
///   calibration cannot change mid-session. Implementors receive them at
///   construction; the `auga` container writes them to
///   `auga_io::session::SessionHeader`.
/// - Calls are synchronous. Storage I/O and threading belong to the
///   implementing crate.
///
/// Calibration, config and config hash are session-header data supplied to a
/// concrete recorder at construction. `Recorder` accepts only timed events.
/// The compile-fail example pins the absent `Calibration` variant; it does not
/// detect equivalent data under another variant name. A separate fence test
/// checks the spelling, while the trait contract documents the other fields.
///
/// ```compile_fail,E0599
/// use auga_core::SessionEvent;
///
/// fn probe(e: &SessionEvent) -> bool {
///     matches!(e, SessionEvent::Calibration { .. })
/// }
/// let _ = probe;
/// ```
///
/// The compiling example pairs with the fence above: the surrounding
/// `SessionEvent` pattern is valid while `Calibration` is absent. The pair
/// cannot detect a typo that names another absent variant, so
/// `tests/seam_session_fence.rs` checks the token. Default-feature doctests
/// also cannot detect variants hidden behind `#[cfg(not(feature = "config"))]`;
/// the final example uses the existing `Clock` variant.
///
/// ```
/// use auga_core::SessionEvent;
///
/// fn probe(e: &SessionEvent) -> bool {
///     matches!(e, SessionEvent::Clock { .. })
/// }
/// let _ = probe;
/// ```
pub trait Recorder {
    /// Appends one event to the session record.
    ///
    /// # Errors
    ///
    /// [`SessionError::Storage`] when the event could not be durably
    /// recorded; the caller must surface the loss, never ignore it.
    fn record(&mut self, event: &SessionEvent) -> Result<(), SessionError>;
}

/// The replay half of the session seam.
///
/// Like [`Recorder`], this trait leaves the container format behind the
/// interface.
///
/// Contract:
///
/// - Events are delivered in `(stamp, source_id, seq)` order on one
///   logical clock; `None` means end of session.
/// - Replay through the same pipeline, config hash and pinned tier-1
///   environment reproduces the map-state hash bit-identically.
/// - Delivers [`SessionEvent`]s only. The session-scoped data described on
///   [`Recorder`] is read from the concrete replayer's header
///   (`auga_io::session::SessionReplayer::header`), not through this trait.
///   A caller holding only `&mut dyn Replayer` cannot read the calibration,
///   config or config hash used by the second bullet.
pub trait Replayer {
    /// The next session event in `(stamp, source_id, seq)` order, or
    /// `None` at end of session.
    fn next(&mut self) -> Option<SessionEvent>;
}
