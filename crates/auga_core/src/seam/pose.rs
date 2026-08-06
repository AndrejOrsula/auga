//! The pose seam: [`PoseSource`], [`PoseBuffer`] and the tracked-pose
//! currency.
//!
//! **Pose is queried at an instant**: nothing here stores or
//! exposes a "current pose". The only way to a pose is
//! [`PoseBuffer::at(body, t)`](PoseBuffer::at) — a time-indexed query whose
//! honest failure modes ([`PoseError::Gap`], [`PoseError::Extrapolation`])
//! are part of the contract.

use crate::error::Error;
use crate::frame::{Body, World};
use crate::id::BodyId;
use crate::pose::Pose;
use crate::support::PositiveFinite;
use crate::time::Timestamp;

/// One tracked rigid-body pose sample as ingested from a tracking source.
///
/// A sample exists **only for tracking-valid frames**: an occluded or
/// untracked body produces *no sample* — a gap in the buffer — never a
/// stale repeat. Axis convention is already the
/// Z-up `World` frame; wire-frame conversion (e.g. Motive's Y-up) is the
/// adapter's job.
#[derive(Debug, Clone, Copy)]
pub struct RigidBodySample {
    /// The tracked body.
    pub body: BodyId,
    /// Mid-frame instant on the session timeline, clock-corrected.
    pub stamp: Timestamp,
    /// The body's pose in the world at `stamp`.
    pub pose: Pose<Body, World>,
    /// Mean marker residual reported by the tracker, metres. Finite and
    /// non-negative by contract of the emitting adapter.
    pub mean_marker_error: f64,
}

/// An interpolated pose answer from [`PoseBuffer::at`].
#[derive(Debug, Clone, Copy)]
pub struct PoseSample {
    /// The body's pose in the world at the queried instant.
    pub pose: Pose<Body, World>,
    /// Translational 1-σ uncertainty, metres. Strictly positive: a claimed
    /// perfect pose would be optimistic fabrication; interpolation
    /// error folds in here rather than vanishing.
    pub sigma_t: PositiveFinite<f64>,
    /// Rotational 1-σ uncertainty, radians. Strictly positive; see
    /// [`sigma_t`](Self::sigma_t).
    pub sigma_r: PositiveFinite<f64>,
    /// Whether the answer was interpolated between samples (as opposed to
    /// coinciding with a raw sample instant).
    pub interpolated: bool,
}

/// Why a pose query has no answer.
///
/// Silence is a valid, reportable answer — geometry that needs a body with
/// no pose is **not fused**, never fused with a guess.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum PoseError {
    /// The queried instant lies beyond `max_extrapolation` from the
    /// nearest sample; extrapolating would be guessing.
    #[error("instant beyond max extrapolation from the nearest sample")]
    Extrapolation,
    /// The queried instant falls across a tracking dropout for this body.
    #[error("tracking gap at the queried instant")]
    Gap,
    /// The body is not tracked by this buffer.
    #[error("unknown body: {0}")]
    UnknownBody(BodyId),
    /// A core error (e.g. [`Error::NotImplemented`] from a stub).
    #[error(transparent)]
    Core(#[from] Error),
}

/// The ingest side of the pose seam.
///
/// The `at(t)` query — served by [`PoseBuffer::at`] —
/// not a cached pose, is what makes latency benign. A `PoseSource` only
/// *feeds* samples; it never answers "where is the body now", and no
/// implementor may cache a current pose.
pub trait PoseSource: Send {
    /// The bodies this source tracks.
    fn bodies(&self) -> &[BodyId];

    /// Feeds one tracking-valid sample into the pose pipeline.
    /// Tracking-invalid frames are never ingested — they are gaps.
    fn ingest(&mut self, sample: RigidBodySample);
}

/// Per-body time-indexed pose history answering interpolated queries at
/// arbitrary instants.
#[derive(Debug, Default)]
pub struct PoseBuffer {}

impl PoseBuffer {
    /// Creates an empty buffer. An empty buffer honestly answers every
    /// query with an error — there is nothing optimistic to default to.
    #[must_use]
    pub fn new() -> Self {
        Self {}
    }

    /// Interpolated pose of `body` at the instant `t` — the only way to a
    /// pose.
    ///
    /// # Errors
    pub fn at(&self, body: BodyId, t: Timestamp) -> Result<PoseSample, PoseError> {
        let _ = (body, t);
        Err(PoseError::Core(Error::NotImplemented(
            "pose interpolation is not implemented",
        )))
    }
}
