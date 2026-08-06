//! The session seam: [`Recorder`] / [`Replayer`] and the session-event
//! currency.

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
/// Derived products are
/// **not** recorded: they are recomputed on replay; that is the point.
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
/// The recorder and replayer preserve sessions across container
/// churn — deliberately **container-agnostic**: no recording-format or
/// container type appears in any signature, so a container/format
/// migration can never invalidate a correctness test.
///
/// Contract:
///
/// - Records every raw [`Observation`], every pose sample, the
///   calibration, the clock models, the full config and the config hash —
///   and no derived product.
/// - Synchronous call; storage I/O and threading live in the implementing
///   crate.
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
/// The same container-agnosticism as [`Recorder`] applies —
/// the container stays swappable behind this trait.
///
/// Contract:
///
/// - Events are delivered in `(stamp, source_id, seq)` order on one
///   logical clock; `None` means end of session.
/// - Replay through the same pipeline, config hash and pinned tier-1
///   environment reproduces the map-state hash bit-identically.
pub trait Replayer {
    /// The next session event in `(stamp, source_id, seq)` order, or
    /// `None` at end of session.
    fn next(&mut self) -> Option<SessionEvent>;
}
