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
/// Recorded through this enum as source of truth: every raw observation
/// — which is also where every raw pose sample travels, as
/// [`Payload::Poses`](crate::seam::ingest::Payload::Poses) — and every
/// clock-model update. Derived products are **not** recorded: they are
/// recomputed on replay; that is the point.
///
/// The enum stays open, and a
/// timed event takes its stamp from the session timeline
/// rather than having one invented at a call site. A mid-session recalibration is
/// the standing example — and it would need a container format-version
/// bump as well as the variant.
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
/// - Records every [`SessionEvent`] it is handed, and no derived product.
///   Through this seam that is the *timed* half of the session's required record
///   list: every raw [`Observation`], which is where every raw pose
///   sample travels, and every clock-model update.
/// - Does **not** carry the calibration, the full config or the config
///   hash. The session contract requires those *recorded*, not *timed*, and they are
///   session-scoped — a calibration cannot change mid-session — so an
///   implementor takes them out of band, at construction; the `auga`
///   container records them in its header
///   (`auga_io::session::SessionHeader`). The whole list is
///   recorded by a **session**, not by this trait.
/// - Synchronous call; storage I/O and threading live in the implementing
///   crate.
///
/// The fence below covers one clause of the contract above and no more: it
/// goes red the day [`SessionEvent`] gains a variant **named**
/// `Calibration`. It pins the name and nothing else, so it is silent
/// about a variant that carries the same data under another name — an
/// `Extrinsics(Vec<SensorMount>)` is a calibration by any reading and
/// leaves the fence green. It is a *pattern* rather than a constructor
/// call on purpose — a constructor pins arity and field types too, so a
/// tuple, a struct, or an extra-field spelling would each keep the fence
/// failing for the wrong reason, and a *timed* calibration is exactly the
/// shape the rationale above says this enum stays open for. `{ .. }`
/// matches every shape. The config and config-hash halves of the
/// paragraph are argued, **not** fenced: a second pattern in the same
/// snippet would hold it failing until the *last* of the three landed,
/// which is the mask this shape exists to avoid.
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
/// The same container-agnosticism as [`Recorder`] applies —
/// the container stays swappable behind this trait.
///
/// Contract:
///
/// - Events are delivered in `(stamp, source_id, seq)` order on one
///   logical clock; `None` means end of session.
/// - Replay through the same pipeline, config hash and pinned tier-1
///   environment reproduces the map-state hash bit-identically.
/// - Delivers [`SessionEvent`]s and nothing else. The session-scoped data
///   [`Recorder`] describes comes back the way it went in — off this
///   trait, from the concrete replayer
///   (`auga_io::session::SessionReplayer::header`) — so a caller holding
///   only `&mut dyn Replayer` cannot read back the calibration, the
///   config, or the config hash the second bullet replays under.
pub trait Replayer {
    /// The next session event in `(stamp, source_id, seq)` order, or
    /// `None` at end of session.
    fn next(&mut self) -> Option<SessionEvent>;
}
