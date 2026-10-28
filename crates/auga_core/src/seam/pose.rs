//! The pose seam: [`PoseSource`], [`PoseBuffer`] and the tracked-pose
//! currency.
//!
//! **Pose is queried at an instant**: nothing here stores or
//! exposes a "current pose". The only way to a pose is
//! [`PoseBuffer::at(body, t)`](PoseBuffer::at) — a time-indexed query whose
//! honest failure modes ([`PoseError::Gap`], [`PoseError::Extrapolation`],
//! [`PoseError::EvictedHistory`]) are part of the contract.
//! [`PoseBuffer::assess_interval`] answers the interval question beside it:
//! whether the declared motion envelope holds over `[from, until]`.

use core::f64::consts::{PI, TAU};
use core::num::NonZeroUsize;
use std::collections::{BTreeMap, VecDeque};

use nalgebra::{Matrix3, UnitQuaternion, Vector4};

use crate::error::Error;
use crate::frame::{Body, Frame, Sensor, World};
use crate::id::{BodyId, SourceId};
use crate::pose::{Pose, Rotation};
use crate::seam::geometry::FrameTransformUncertainty;
use crate::support::{Covariance6, PositiveFinite};
use crate::time::{Duration, Timestamp};

/// Floor on the translational 1-σ, metres. Keeps [`PoseSample::sigma_t`]
/// strictly positive even for a zero-residual raw sample.
const SIGMA_T_FLOOR_M: f64 = 1e-6;

/// Floor on the rotational 1-σ, radians. See [`SIGMA_T_FLOOR_M`].
const SIGMA_R_FLOOR_RAD: f64 = 1e-6;

/// Margin applied on top of the *exact* two-point remainder bound (see
/// [`Interval::sigma`]) when folding interpolation/extrapolation error into σ.
///
/// The underlying inequality is already tight: a body accelerating uniformly
/// at exactly the declared `max_acceleration` attains it with **equality**,
/// so a factor of `1.0` would make σ a knife-edge that floating-point
/// rounding alone can push below the true error. `2.0` keeps it a bound —
/// this library prefers a loose honest σ to a tight optimistic one.
///
/// Note what this factor multiplies: a bound derived from the caller's
/// **declared** limit on the second derivative, never a finite difference of
/// the same samples the interpolation is being checked against.
const REMAINDER_SAFETY: f64 = 2.0;

/// The default `max_extrapolation`. Caps two
/// things at once: how far past the last (or before the first) sample the
/// buffer will extrapolate, and the widest inter-sample interval it will
/// interpolate across — a larger separation is a tracking dropout it refuses
/// to bridge ([`PoseError::Gap`]).
const DEFAULT_MAX_EXTRAPOLATION: Duration = Duration::from_millis(20);

/// The default retention window: a body keeps the samples no older
/// than this before its own newest sample.
const DEFAULT_RETENTION_WINDOW: Duration = Duration::from_secs(10);

/// The default retention count: a body keeps at most this many
/// samples. `1 + 65,535 = 65,536`, spelled as a saturating sum so the
/// constant has no panic path. Provisional, like
/// [`DEFAULT_RETENTION_WINDOW`].
const DEFAULT_RETENTION_COUNT: NonZeroUsize = NonZeroUsize::MIN.saturating_add(65_535);

/// The smallest ring capacity reserved when a body's history has to grow.
/// Growth doubles from here and stops at the count bound plus the one slot
/// an insertion occupies before eviction (see `reserve_room`).
const MIN_RING_CAPACITY: usize = 4;

/// Default declared translational motion envelope, metres per second
/// (see [`PoseBuffer::with_motion_envelope`]). 20 m/s = 72 km/h is far above
/// anything a tracking volume holds, so the default *over*-declares — which
/// is the safe direction: σ is monotone non-decreasing in the declared
/// envelope.
const DEFAULT_MAX_SPEED_M_S: f64 = 20.0;

/// Default declared rotational motion envelope, radians per second
/// (≈ 3.2 revolutions per second). See [`DEFAULT_MAX_SPEED_M_S`].
const DEFAULT_MAX_ANGULAR_RATE_RAD_S: f64 = 20.0;

/// Default declared bound on `|p̈|`, metres per second squared. The
/// arithmetic: 20 m/s² ≈ 2 g reaches the declared
/// [`DEFAULT_MAX_SPEED_M_S`] in one second, and is several times the peak a
/// wheeled or tracked lab platform can put down through its contact patch.
/// It is a *declaration*, not a measurement: a hand-thrown or aerial body
/// needs a wider one ([`PoseBuffer::with_motion_envelope`]), and a bracket
/// whose own samples contradict the declaration is refused rather than
/// answered.
const DEFAULT_MAX_ACCELERATION_M_S2: f64 = 20.0;

/// Default declared bound on `|ω̇|`, radians per second squared — the
/// rotational twin of [`DEFAULT_MAX_ACCELERATION_M_S2`], reaching the
/// declared [`DEFAULT_MAX_ANGULAR_RATE_RAD_S`] in one second.
const DEFAULT_MAX_ANGULAR_ACCELERATION_RAD_S2: f64 = 20.0;

/// Relative slack when testing an observed displacement against the declared
/// envelope, so a body moving exactly at the declared limit is not refused
/// by floating-point noise.
const ENVELOPE_SLACK: f64 = 1.0 + 1e-9;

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
    /// A computed pose has a non-finite translation.
    #[error(transparent)]
    Build(#[from] crate::PoseBuildError),
    /// The queried instant lies beyond `max_extrapolation` from the
    /// nearest sample; extrapolating would be guessing.
    #[error("instant beyond max extrapolation from the nearest sample")]
    Extrapolation,
    /// The queried instant cannot be served from a **continuous** stretch of
    /// this body's history. Two causes, one meaning — the samples on either
    /// side are not two views of one uninterrupted track:
    ///
    /// - the bracketing (or anchoring) samples are separated by more than
    ///   `max_extrapolation` — a tracking dropout;
    /// - their observed motion **falsifies the declared**
    ///   [motion envelope](PoseBuffer::with_motion_envelope) — a step no body
    ///   inside the declaration could have taken, which is what a dropout
    ///   with marker re-association looks like from the outside.
    ///
    /// A downstream consumer should treat both the same way: this body has no
    /// usable pose at this instant. The second cause additionally means the
    /// declaration is wrong for this body and should be widened.
    #[error("tracking gap at the queried instant")]
    Gap,
    /// The body is not tracked by this buffer.
    #[error("unknown body: {0}")]
    UnknownBody(BodyId),
    /// The sample's declared body does not match its pose endpoint.
    #[error("pose sample body does not match its pose endpoint")]
    BodyMismatch,
    /// Distinct from [`Gap`](Self::Gap), [`Extrapolation`](Self::Extrapolation)
    /// and [`UnknownBody`](Self::UnknownBody): the history that would have
    /// answered existed and was discarded, so the buffer neither extrapolates
    /// backwards from the oldest retained sample nor reports a dropout it
    /// cannot see. A body whose history was never evicted keeps the ordinary
    /// answers before its first sample.
    #[error("instant precedes the body's retained pose history (older samples were evicted)")]
    EvictedHistory,
    /// [`PoseBuffer::assess_interval`] was asked about an interval whose
    /// start lies after its end.
    #[error(
        "interval start ({} ns) is after its end ({} ns)",
        .from.as_nanos(),
        .until.as_nanos()
    )]
    ReversedInterval {
        /// The requested start of the interval.
        from: Timestamp,
        /// The requested end of the interval.
        until: Timestamp,
    },
    /// The buffer could not reserve storage for one more sample of a body's
    /// bounded history. The sample was not stored and the buffer is
    /// unchanged.
    #[error("could not reserve storage for the pose history")]
    ReservationFailed,
    /// A core error (e.g. [`Error::NotImplemented`] from a stub).
    #[error(transparent)]
    Core(#[from] Error),
}

/// The answer of [`PoseBuffer::assess_interval`]: whether the declared motion
/// envelope holds over an interval of a body's history.
///
/// **`Assessed` means sampled consistency, not proof of continuous motion.**
/// Finitely many samples consistent with the declaration are never evidence
/// that the body stayed inside it between them; they only fail to falsify
/// it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum IntervalAssessment {
    /// The queried interval lies within the retained samples' coverage, and
    /// every sample interval overlapping it beyond a sampled endpoint spans
    /// no more than `max_extrapolation` and passes the declared-envelope
    /// checks. Outside neighbours touching only a sampled endpoint contribute
    /// falsification checks only; their dropout or unassessable checks do not
    /// remove coverage. An exact-sample point query checks both neighbours
    /// for falsification only. This is sampled consistency, not proof of
    /// continuous motion.
    Assessed,
    /// The interval cannot be vouched for; the reason says why.
    Gap(GapReason),
}

/// Why [`PoseBuffer::assess_interval`] answered
/// [`IntervalAssessment::Gap`]. When several causes apply the most specific
/// is reported: [`Falsified`](Self::Falsified), then
/// [`Dropout`](Self::Dropout), then [`Unassessable`](Self::Unassessable).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum GapReason {
    /// A sample interval overlapping the query beyond a sampled endpoint
    /// spans more than `max_extrapolation`: a tracking dropout the buffer
    /// does not bridge. An outside neighbour touching only a sampled
    /// endpoint cannot cause this reason.
    Dropout,
    /// A sample interval meeting the query, or a sample triple around one,
    /// contradicts the declared [motion
    /// envelope](PoseBuffer::with_motion_envelope): the declaration is false
    /// for this stretch of history. This includes an outside neighbour
    /// touching only a sampled endpoint: its falsification impeaches that
    /// shared sample, even if its span exceeds `max_extrapolation`.
    Falsified,
    /// Part of the query lies outside the retained samples' coverage (before
    /// the first or after the newest sample), no sample interval meets it at
    /// all, or its assessment would need a sample evicted under the
    /// retention bound — so nothing assesses it. Unassessable checks of an
    /// outside neighbour touching only a sampled endpoint are ignored.
    Unassessable,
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
    ///
    /// # Errors
    ///
    /// Returns [`PoseError::BodyMismatch`] when the sample's declared body
    /// differs from the body named by its pose endpoint, and
    /// [`PoseError::ReservationFailed`] when [`PoseBuffer`] cannot reserve
    /// storage for the sample.
    fn ingest(&mut self, sample: RigidBodySample) -> Result<(), PoseError>;
}

/// One stored pose sample, kept in the interpolation-friendly form
/// (translation vector + unit quaternion) rather than re-deriving it from a
/// [`Pose`] on every query.
#[derive(Debug, Clone, Copy)]
struct Stored {
    stamp: Timestamp,
    translation: [f64; 3],
    rotation: UnitQuaternion<f64>,
    mean_marker_error: f64,
}

/// Exact signed timestamp difference. Two `i64` stamps can span more than
/// `i64::MAX` nanoseconds, so a saturating `Duration` is insufficient here.
fn nanos_between(t: Timestamp, origin: Timestamp) -> i128 {
    i128::from(t.as_nanos()) - i128::from(origin.as_nanos())
}

/// Convert only after subtracting integer stamps, preserving short intervals
/// even when their absolute epochs collapse to the same `f64` value.
fn seconds_between(t: Timestamp, origin: Timestamp) -> f64 {
    nanos_between(t, origin) as f64 * 1e-9
}

/// One body's retained history: its samples, time-sorted and
/// bounded, and whether any were evicted.
#[derive(Debug)]
struct History {
    /// Time-sorted samples, oldest at the front. Never empty: a history is
    /// created with its first sample, and eviction always keeps the newest.
    samples: VecDeque<Stored>,
    /// Whether a sample of this body was ever discarded under the retention
    /// bound. Once set, a query before the oldest retained sample is
    /// [`PoseError::EvictedHistory`].
    evicted: bool,
}

impl History {
    /// Applies the retention bound after an insertion: oldest first, drops
    /// samples older than `window` before the newest sample, then any beyond
    /// `count`. Deterministic, reads no clock, and never drops the newest
    /// sample — so a window of zero or less keeps exactly that one. The
    /// largest representable window, `i64::MAX` ns, is no time bound at all:
    /// it is what a saturated span reads as, and two stamps can be further
    /// apart than it.
    fn evict(&mut self, window: Duration, count: NonZeroUsize) {
        let Some(newest) = self.samples.back().map(|s| s.stamp.as_nanos()) else {
            return;
        };
        // Ages on the exact `i128` difference: a saturating `Duration` would
        // understate an age beyond `i64::MAX` ns.
        let window = (window.as_nanos() != i64::MAX).then(|| i128::from(window.as_nanos()));
        while self.samples.len() > 1 {
            let Some(oldest) = self.samples.front() else {
                break;
            };
            let too_many = self.samples.len() > count.get();
            let age = i128::from(newest) - i128::from(oldest.stamp.as_nanos());
            let too_old = window.is_some_and(|window| age > window);
            if !too_many && !too_old {
                break;
            }
            self.samples.pop_front();
            self.evicted = true;
        }
    }
}

/// The capacity a full ring grows to: double, at least
/// [`MIN_RING_CAPACITY`], and never more than `limit` (the count bound plus
/// the slot an insertion occupies before eviction).
fn grown_capacity(capacity: usize, limit: usize) -> usize {
    capacity.saturating_mul(2).max(MIN_RING_CAPACITY).min(limit)
}

/// Makes room for one more sample without an infallible reallocation.
///
/// A ring with spare capacity is left alone. A full one grows by
/// [`grown_capacity`] through a fallible reservation, so growth is
/// amortised and stops at `limit`: once a body's history has reached its
/// bound, inserting a sample and evicting the oldest reuses the same storage
/// and never reallocates.
///
/// # Errors
///
/// [`PoseError::ReservationFailed`] if the allocator refuses.
fn reserve_room(samples: &mut VecDeque<Stored>, limit: usize) -> Result<(), PoseError> {
    let len = samples.len();
    if len < samples.capacity() {
        return Ok(());
    }
    let target = grown_capacity(samples.capacity(), limit).max(len.saturating_add(1));
    reserve_exact(samples, target.saturating_sub(len))
}

/// `VecDeque::try_reserve_exact`, with its failure mapped to
/// [`PoseError::ReservationFailed`].
fn reserve_exact(samples: &mut VecDeque<Stored>, additional: usize) -> Result<(), PoseError> {
    samples
        .try_reserve_exact(additional)
        .map_err(|_| PoseError::ReservationFailed)
}

/// Per-body time-indexed pose history answering interpolated queries at
/// arbitrary instants.
///
/// **Storage.** One time-sorted, bounded ring of samples per body. A body appears only after its first ingested tracking-valid
/// sample; an un-ingested body is [`PoseError::UnknownBody`], never a
/// fabricated pose.
///
/// **Retention.** Each body's history is bounded by session time and
/// by count: by default a body keeps the samples no older than 10 s before
/// its own newest sample, and at most 65,536 of them
/// ([`with_retention`](Self::with_retention) changes both). Eviction runs
/// after each insertion, oldest sample first, and reads no clock. A query
/// before the oldest retained sample of a body whose history was evicted is
/// [`PoseError::EvictedHistory`] — refused, not extrapolated from what is
/// left. A window of `i64::MAX` ns is no time bound. The ring grows through
/// fallible reservations up to its count bound plus one (the slot an
/// insertion occupies before eviction) and then reuses its storage; a
/// refused reservation is
/// [`PoseError::ReservationFailed`].
///
/// **Bracketing & answer (see [`at`](Self::at)).** A query is served by the
/// two samples bracketing `t`: translation by linear interpolation, rotation
/// by quaternion **SLERP**. The miss of that interpolation is bounded and
/// folded into [`PoseSample::sigma_t`]/[`sigma_r`](PoseSample::sigma_r).
///
/// # What σ guarantees, exactly
///
/// **Claim, with its preconditions, in one sentence.** For every trajectory
/// that is twice differentiable, passes through the stored samples and stays
/// inside the caller-declared
/// [motion envelope](Self::with_motion_envelope) — `|ṗ| ≤ max_speed`,
/// `|ω| ≤ max_angular_rate`, `|p̈| ≤ max_acceleration`,
/// `|ω̇| ≤ max_angular_acceleration` — the interpolation term folded into
/// the reported [`sigma_t`] and [`sigma_r`] bounds the translational and
/// geodesic-rotational distance from the reported pose to that trajectory,
/// and the guarantee is conditional on that declaration and on **nothing
/// else**: nothing is assumed about the shape of the path or about how it is
/// traversed in time.
///
/// **What it does not bound.** The stored samples are tracker measurements,
/// not the truth, and the bound treats them as exact, so it covers the
/// interpolation miss only. The tracker's own error enters [`sigma_t`] as a
/// 1-σ proxy — the sample's mean marker residual, added in quadrature — and
/// enters [`sigma_r`] not at all beyond its floor. Neither σ therefore
/// bounds the error against the true pose: a tracker that reports a wrong
/// pose with a small marker residual yields a small σ.
///
/// [`sigma_t`]: PoseSample::sigma_t
/// [`sigma_r`]: PoseSample::sigma_r
///
/// That last clause is the whole point, and it is what the two earlier
/// attempts at this bound got wrong. Both inferred the trajectory's
/// smoothness *from the very samples whose interpolation they were bounding*
/// — first a finite second difference (which aliases in lockstep with the
/// interpolation), then an exact circle fitted through the sample triple
/// (exact about the path, but silently assuming the path is traversed at
/// uniform speed). An estimate drawn from the samples is blind to precisely
/// the between-sample behaviour that produces the error. So σ is derived
/// instead from a **declared** limit on the second derivative, through a
/// theorem that needs no hypothesis about shape or timing:
///
/// > **Two-point remainder.** Let `d` be twice differentiable on an interval
/// > containing `t₀`, `t₁` and `t`, with `d(t₀) = d(t₁) = 0` and `|d̈| ≤ K`.
/// > Then `|d(t)| ≤ ½·K·|t − t₀|·|t − t₁|`.
///
/// (Proof: for any unit `u`, `f = ⟨d, u⟩` is a scalar function vanishing at
/// both nodes, so Newton's remainder gives `f(t) = ½·f''(ξ)·(t−t₀)(t−t₁)`
/// for some `ξ`; take `u = d(t)/|d(t)|`. The formula holds for `t` outside
/// `[t₀, t₁]` too, which is what makes the extrapolation side the same
/// theorem rather than a second argument.)
///
/// Applied with `d = trajectory − reported`, where the trajectory passes
/// through the stored samples, so `d` vanishes at both bracketing samples:
///
/// 1. **Translation.** The lerp is linear, so `d̈ = p̈` and `K = a_max`. The
///    bound is `½·a_max·|t−t₀|·|t−t₁|`, i.e. `½·a_max·h²·α(1−α)` inside a
///    bracket and `½·a_max·dt·(dt+h)` when continuing `dt` past it. It is
///    exact for a parabola, and it is the reason an accelerating *straight*
///    line — the case a curvature model reports as error-free — gets an
///    honest σ.
/// 2. **Rotation.** Derived in full in the source (`Interval::sigma`): the
///    SLERP arc and the true attitude are compared as curves in the ambient `R⁴` of unit
///    quaternions, where `|q̈| ≤ ¼·|ω|² + ½·|ω̇|` **for any motion, including
///    one whose rotation axis is changing**, and the SLERP arc has the exact
///    ambient curvature `(θ₀/2h)²`. The resulting `R⁴` chord bound is then
///    converted to a geodesic angle by `Ω = 4·asin(chord/2)`, and capped at
///    `π`, the diameter of SO(3).
///
/// σ is the smaller of that bound and a **reachability** bound that needs
/// only the first-derivative half of the declaration: the truth can be no
/// further from the nearer anchor sample than `v_max·|t − t_anchor|` while
/// the reported pose is exactly `(c/h)·|t − t_anchor|` from it, so the miss
/// is at most `(v_max + c/h)·|t − t_anchor|` (and rotationally the same with
/// `ω_max` and `θ₀/h`, capped at `π`). **Both arms are valid on their own,
/// for every query that can reach them**, so their minimum is valid too.
/// Neither arm is ever `0`: there is no regime with zero interpolation
/// uncertainty.
///
/// **Why an envelope is unavoidable.** Two impossibility results, both
/// tested rather than asserted. A body circling at `2π − 0.1` rad per sample
/// deposits a sample stream *identical* (to floating-point noise) to one
/// circling at `0.1` rad per sample the other way, while its true
/// mid-interval miss is `≈ 2R` instead of `≈ R·0.00125`. And a body at rest
/// between two samples deposits the same two samples as one that darts out
/// and back between them. No algorithm separates either pair from the
/// samples, so no σ computed from samples alone bounds both. The declared
/// envelope is exactly the extra, explicit information that resolves it —
/// stated as an assumption rather than hidden in a formula, checked
/// against the data where the data can check it, and monotone: declaring a
/// wider envelope can only widen σ.
///
/// **Honest refusals.** Beyond `max_extrapolation` from the nearest sample →
/// [`PoseError::Extrapolation`]; a query whose bracketing (or anchoring)
/// samples are not a continuous track → [`PoseError::Gap`], never a lerp
/// across it. That covers a time gap wider than `max_extrapolation` *and* a
/// pair or triple of samples whose own observed motion exceeds the
/// declaration — chord against `max_speed·h`, folded angle against
/// `max_angular_rate·h`, and the second divided difference of the sample
/// positions and quaternions against `max_acceleration` and
/// `¼·max_angular_rate² + ½·max_angular_acceleration`. A divided difference
/// used this way can only *refuse*; it never enters σ, so it cannot make σ
/// optimistic the way estimating it would.
///
/// This is *not* a cached "current pose": it only ever
/// answers the `at(t)` query and the
/// [`assess_interval`](Self::assess_interval) question, from a history
/// bounded as above.
#[derive(Debug)]
pub struct PoseBuffer {
    by_body: BTreeMap<u32, History>,
    bodies: Vec<BodyId>,
    max_extrapolation: Duration,
    envelope: Envelope,
    retention_window: Duration,
    retention_count: NonZeroUsize,
}

impl Default for PoseBuffer {
    /// The same empty buffer as [`PoseBuffer::new`] — including its
    /// `max_extrapolation` and motion envelope. A zeroed envelope would
    /// refuse every query, which is honest but useless.
    fn default() -> Self {
        Self::new()
    }
}

impl PoseBuffer {
    /// An empty buffer honestly answers every
    /// query with an error — there is nothing optimistic to default to.
    #[must_use]
    pub fn new() -> Self {
        Self {
            by_body: BTreeMap::new(),
            bodies: Vec::new(),
            max_extrapolation: DEFAULT_MAX_EXTRAPOLATION,
            envelope: Envelope {
                max_speed: DEFAULT_MAX_SPEED_M_S,
                max_angular_rate: DEFAULT_MAX_ANGULAR_RATE_RAD_S,
                max_acceleration: DEFAULT_MAX_ACCELERATION_M_S2,
                max_angular_acceleration: DEFAULT_MAX_ANGULAR_ACCELERATION_RAD_S2,
            },
            retention_window: DEFAULT_RETENTION_WINDOW,
            retention_count: DEFAULT_RETENTION_COUNT,
        }
    }

    /// The same buffer with a caller-chosen retention bound: each
    /// body keeps the samples no older than `window` before its own newest
    /// sample, and at most `count` of them. Additive configuration — the
    /// frozen [`new`](Self::new)/[`at`](Self::at) signatures are unchanged,
    /// and no configuration key carries it.
    ///
    /// A use that must look further back
    /// than that — fiducial alignment over a long window, a whole-session
    /// replay — sizes the retention itself here.
    ///
    /// The window is inclusive: a sample exactly `window` older than the
    /// newest is kept. A window of `Duration::from_nanos(i64::MAX)`, the
    /// largest representable (and what a saturated span between two stamps
    /// reads as), is no time bound at all — only `count` then evicts.
    /// Eviction never drops a body's newest sample, so a window of zero or
    /// less keeps exactly that one. Applying a tighter bound to a buffer that
    /// already holds samples evicts at once, by the same rule.
    #[must_use]
    pub fn with_retention(mut self, window: Duration, count: NonZeroUsize) -> Self {
        self.retention_window = window;
        self.retention_count = count;
        for history in self.by_body.values_mut() {
            history.evict(window, count);
        }
        self
    }

    /// The configured retention window (see
    /// [`with_retention`](Self::with_retention)).
    #[must_use]
    pub fn retention_window(&self) -> Duration {
        self.retention_window
    }

    /// The configured per-body retention count (see
    /// [`with_retention`](Self::with_retention)).
    #[must_use]
    pub fn retention_count(&self) -> NonZeroUsize {
        self.retention_count
    }

    /// The same buffer with a caller-chosen `max_extrapolation`. Additive
    /// configuration — the frozen [`new`](Self::new)/[`at`](Self::at)
    /// signatures are unchanged.
    ///
    /// The bound caps both the extrapolation reach past the end samples and
    /// the widest interval the buffer bridges by interpolation; a larger gap
    /// is a dropout it refuses to cross.
    #[must_use]
    pub fn with_max_extrapolation(mut self, max_extrapolation: Duration) -> Self {
        self.max_extrapolation = max_extrapolation;
        self
    }

    /// The configured extrapolation/bridging bound.
    #[must_use]
    pub fn max_extrapolation(&self) -> Duration {
        self.max_extrapolation
    }

    /// The same buffer with a caller-**declared** motion envelope: bounds on
    /// how fast the tracked bodies translate (`max_speed`, m/s) and rotate
    /// (`max_angular_rate`, rad/s), and on how hard they accelerate
    /// (`max_acceleration`, m/s²) and angularly accelerate
    /// (`max_angular_acceleration`, rad/s²). Additive configuration — the
    /// frozen [`new`](Self::new)/[`at`](Self::at) signatures are unchanged.
    ///
    /// **This declaration is the one and only assumption the σ guarantee
    /// rests on** (see the [type documentation](Self)). The second-derivative
    /// pair is what makes σ independent of the path's shape and of how it is
    /// traversed; the first-derivative pair supplies the fallback
    /// reachability bound and the wrap test. Three consequences, all
    /// deliberate:
    ///
    /// - **Over-declaring is safe.** σ is monotone non-decreasing in every
    ///   one of the four limits, so a wider declaration can only *raise* it.
    ///   Under-declaring is what risks optimism, which is why the defaults
    ///   over-declare (20 m/s, 20 rad/s, 20 m/s², 20 rad/s²).
    /// - **Under-declaring is out of contract, not merely loose.** A body
    ///   that really does exceed a declared limit between two samples can
    ///   miss by more than the reported σ. That is the price of the
    ///   impossibility results in the [type documentation](Self); there is no
    ///   sample-only σ that avoids it.
    /// - **The data checks it where it can.** A bracket whose own samples
    ///   contradict the declaration — in chord, folded angle, or second
    ///   divided difference — is refused ([`PoseError::Gap`]) rather than
    ///   answered against an assumption it has already falsified.
    #[must_use]
    pub fn with_motion_envelope(
        mut self,
        max_speed: PositiveFinite<f64>,
        max_angular_rate: PositiveFinite<f64>,
        max_acceleration: PositiveFinite<f64>,
        max_angular_acceleration: PositiveFinite<f64>,
    ) -> Self {
        self.envelope = Envelope {
            max_speed: max_speed.get(),
            max_angular_rate: max_angular_rate.get(),
            max_acceleration: max_acceleration.get(),
            max_angular_acceleration: max_angular_acceleration.get(),
        };
        self
    }

    /// The declared translational speed limit, metres per second.
    #[must_use]
    pub fn max_speed(&self) -> f64 {
        self.envelope.max_speed
    }

    /// The declared rotational rate limit, radians per second.
    #[must_use]
    pub fn max_angular_rate(&self) -> f64 {
        self.envelope.max_angular_rate
    }

    /// The declared translational acceleration limit, metres per second
    /// squared — the bound on `|p̈|` that σ_t is derived from.
    #[must_use]
    pub fn max_acceleration(&self) -> f64 {
        self.envelope.max_acceleration
    }

    /// The declared angular acceleration limit, radians per second squared —
    /// the bound on `|ω̇|` that σ_r is derived from.
    #[must_use]
    pub fn max_angular_acceleration(&self) -> f64 {
        self.envelope.max_angular_acceleration
    }

    /// Stores one tracking-valid sample, keeping the per-body history
    /// time-sorted. A sample whose stamp coincides with an existing one
    /// replaces it (last write wins) rather than creating a zero-length
    /// interval.
    ///
    /// The retention bound is applied after the insertion, oldest
    /// sample first: a late sample already older than the window, or the
    /// oldest one once the count bound is full, is stored and evicted at
    /// once, and the body's history then counts as evicted.
    fn store(&mut self, sample: RigidBodySample) -> Result<(), PoseError> {
        if sample.pose.from_instance() != Body::instance(sample.body) {
            return Err(PoseError::BodyMismatch);
        }
        let translation = sample.pose.translation();
        let [w, x, y, z] = sample.pose.rotation().quaternion();
        let rotation = UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(w, x, y, z));
        let stored = Stored {
            stamp: sample.stamp,
            translation,
            rotation,
            mean_marker_error: sample.mean_marker_error,
        };
        let (window, count) = (self.retention_window, self.retention_count);
        // One slot beyond the count bound: an insertion lands before eviction
        // trims the ring back to it.
        let limit = count.get().saturating_add(1);
        let key = sample.body.get();
        if let Some(history) = self.by_body.get_mut(&key) {
            match history
                .samples
                .binary_search_by_key(&stored.stamp.as_nanos(), |s| s.stamp.as_nanos())
            {
                Ok(idx) => {
                    if let Some(slot) = history.samples.get_mut(idx) {
                        *slot = stored;
                    }
                }
                Err(idx) => {
                    // Reserve first, so the insertion itself cannot
                    // reallocate (and so cannot abort).
                    reserve_room(&mut history.samples, limit)?;
                    history.samples.insert(idx, stored);
                }
            }
            history.evict(window, count);
        } else {
            // Every fallible step comes before the first mutation: a refused
            // reservation leaves the buffer exactly as it was.
            self.bodies
                .try_reserve(1)
                .map_err(|_| PoseError::ReservationFailed)?;
            let mut samples = VecDeque::new();
            reserve_room(&mut samples, limit)?;
            samples.push_back(stored);
            self.by_body.insert(
                key,
                History {
                    samples,
                    evicted: false,
                },
            );
            self.bodies.push(sample.body);
        }
        Ok(())
    }

    /// The retained history of `body`.
    fn history(&self, body: BodyId) -> Result<&History, PoseError> {
        self.by_body
            .get(&body.get())
            .ok_or(PoseError::UnknownBody(body))
    }

    /// Interpolated pose of `body` at the instant `t` — the only way to a
    /// pose.
    ///
    /// Returns `Err(PoseError::Extrapolation)` beyond `max_extrapolation`
    /// rather than guessing, `Err(PoseError::Gap)` across a tracking dropout
    /// — or across a bracket whose observed displacement exceeds the
    /// declared [motion envelope](Self::with_motion_envelope) —
    /// `Err(PoseError::EvictedHistory)` before the oldest retained sample of
    /// a body whose history was evicted ([`with_retention`](Self::with_retention)),
    /// and `Err(PoseError::UnknownBody)` for a body never ingested.
    /// [`PoseError::Build`] refuses a non-finite computed translation.
    /// Interpolation uncertainty reaches
    /// [`PoseSample::sigma_t`]/[`sigma_r`](PoseSample::sigma_r) instead of
    /// vanishing, as an upper bound on the true miss (see [the type
    /// documentation](Self) for exactly what that bound assumes).
    ///
    /// An exact sample instant is answered with the raw sample and checks no
    /// interval; whether the declaration holds *around* it is
    /// [`assess_interval`](Self::assess_interval)'s question.
    ///
    /// # Errors
    ///
    /// [`PoseError::UnknownBody`], [`PoseError::EvictedHistory`],
    /// [`PoseError::Extrapolation`], [`PoseError::Gap`], or
    /// [`PoseError::Core`] if a σ somehow fails its positivity invariant (it
    /// cannot in practice — the floors guarantee it).
    pub fn at(&self, body: BodyId, t: Timestamp) -> Result<PoseSample, PoseError> {
        let history = self.history(body)?;
        let series = &history.samples;
        let (Some(first), Some(last)) = (series.front(), series.back()) else {
            return Err(unreachable_state("empty pose history (unreachable)"));
        };
        if history.evicted && t < first.stamp {
            return Err(PoseError::EvictedHistory);
        }
        match series.binary_search_by_key(&t.as_nanos(), |s| s.stamp.as_nanos()) {
            // Exact sample instant: the raw pose, no interpolation term.
            Ok(idx) => match series.get(idx) {
                Some(sample) => raw_sample(sample, body),
                None => Err(unreachable_state("sample index (unreachable)")),
            },
            // Before the first sample.
            Err(0) => {
                if nanos_between(first.stamp, t) > i128::from(self.max_extrapolation.as_nanos()) {
                    return Err(PoseError::Extrapolation);
                }
                self.extrapolate(series, body, t, Edge::Before)
            }
            // After the last sample.
            Err(idx) if idx == series.len() => {
                if nanos_between(t, last.stamp) > i128::from(self.max_extrapolation.as_nanos()) {
                    return Err(PoseError::Extrapolation);
                }
                self.extrapolate(series, body, t, Edge::After)
            }
            // Bracketed by the samples at `idx - 1` and `idx`.
            Err(idx) => {
                let Some(i) = idx.checked_sub(1) else {
                    return Err(unreachable_state("bracket index (unreachable)"));
                };
                let Some((s0, s1)) = pair(series, i) else {
                    return Err(unreachable_state("bracket index (unreachable)"));
                };
                if nanos_between(s1.stamp, s0.stamp) > i128::from(self.max_extrapolation.as_nanos())
                {
                    // A dropout wider than the bound splits the buffer.
                    return Err(PoseError::Gap);
                }
                self.interpolate(series, i, body, t)
            }
        }
    }

    /// Whether the declared [motion envelope](Self::with_motion_envelope)
    /// holds for `body` over the closed interval `[from, until]`.
    ///
    /// Sample intervals with positive-length overlap are checked as before:
    /// retained samples no more than `max_extrapolation` apart, chord and
    /// folded angle within declared rates, and the second divided differences
    /// of adjacent triples. A point query strictly inside a sample interval
    /// requires those same checks.
    ///
    /// An outside interval touching the query only at a sampled `from` or
    /// `until` contributes only falsification: if that interval or an adjacent
    /// triple contradicts the envelope, the shared sample is impeached and
    /// the query is [`Gap(Falsified)`](IntervalAssessment::Gap). Its dropout
    /// or unassessable checks do not remove coverage within the query. A point
    /// query at an exact sample checks both neighbours for falsification only.
    /// [`at`](Self::at) still answers an exact hit with the raw sample.
    ///
    /// [`IntervalAssessment::Assessed`] means sampled consistency, never
    /// proof of continuous motion between samples. Other outcomes report a
    /// [`GapReason`]: dropout, falsification, or unassessable coverage. The
    /// latter includes queries before the first or after the newest retained
    /// sample (even where `at` extrapolates), a body with only one sample,
    /// and positive-length overlap with the oldest retained interval of an
    /// evicted history, whose earlier triple needs the evicted sample.
    ///
    /// Reads only: [`at`](Self::at)'s answers do not depend on it.
    ///
    /// # Errors
    ///
    /// - [`PoseError::ReversedInterval`] if `from > until`;
    /// - [`PoseError::UnknownBody`] for a body never ingested;
    /// - [`PoseError::EvictedHistory`] if `from` precedes the oldest retained
    ///   sample of a body whose history was evicted.
    pub fn assess_interval(
        &self,
        body: BodyId,
        from: Timestamp,
        until: Timestamp,
    ) -> Result<IntervalAssessment, PoseError> {
        if from > until {
            return Err(PoseError::ReversedInterval { from, until });
        }
        let history = self.history(body)?;
        let series = &history.samples;
        let (Some(first), Some(last)) = (series.front(), series.back()) else {
            return Err(unreachable_state("empty pose history (unreachable)"));
        };
        if history.evicted && from < first.stamp {
            return Err(PoseError::EvictedHistory);
        }
        // Interval `i` spans samples `i` and `i + 1`; it meets the closed
        // query exactly when `stamp[i + 1] >= from` and `stamp[i] <= until`.
        let start = series.partition_point(|s| s.stamp < from).saturating_sub(1);
        let end = series
            .partition_point(|s| s.stamp <= until)
            .min(series.len().saturating_sub(1));
        let mut unassessable = from < first.stamp || until > last.stamp;
        let mut dropout = false;
        let mut falsified = false;
        let mut met = false;
        for i in start..end {
            let Some((s0, s1)) = pair(series, i) else {
                unassessable = true;
                continue;
            };
            met = true;
            // A neighbour outside the query can impeach the shared sample,
            // but its missing coverage says nothing about the query itself.
            if s1.stamp == from || s0.stamp == until {
                if !self.envelope_holds(series, i) {
                    falsified = true;
                    break;
                }
                continue;
            }
            if history.evicted && i == 0 {
                unassessable = true;
            }
            if nanos_between(s1.stamp, s0.stamp) > i128::from(self.max_extrapolation.as_nanos()) {
                // Not one continuous motion, so not evidence about the
                // declaration either: a dropout, never a falsification.
                dropout = true;
            } else if !self.envelope_holds(series, i) {
                falsified = true;
                break;
            }
        }
        Ok(if falsified {
            IntervalAssessment::Gap(GapReason::Falsified)
        } else if dropout {
            IntervalAssessment::Gap(GapReason::Dropout)
        } else if unassessable || !met {
            IntervalAssessment::Gap(GapReason::Unassessable)
        } else {
            IntervalAssessment::Assessed
        })
    }

    /// Constant-velocity / constant-angular-velocity continuation just past
    /// an end sample (within `max_extrapolation`).
    ///
    /// Requires two samples: the anchor interval is what the continuation is
    /// built from *and* what the two-point remainder bound is anchored on
    /// (the query sits outside `[t₀, t₁]`, where the remainder formula still
    /// holds — see [`PoseBuffer`]). With a single sample there is no
    /// interval, no continuation and no bound, so the query is refused as
    /// [`PoseError::Extrapolation`] rather than guessed.
    fn extrapolate(
        &self,
        series: &VecDeque<Stored>,
        body: BodyId,
        t: Timestamp,
        edge: Edge,
    ) -> Result<PoseSample, PoseError> {
        // The index of the anchor interval, at the end the query fell past.
        let anchor = match edge {
            Edge::After => series.len().checked_sub(2),
            Edge::Before => (series.len() >= 2).then_some(0),
        };
        let Some(interval) = anchor else {
            return Err(PoseError::Extrapolation);
        };
        let Some((s0, s1)) = pair(series, interval) else {
            return Err(PoseError::Extrapolation);
        };
        // The two anchor samples, `b` the nearer one.
        let (a, b) = match edge {
            Edge::After => (s0, s1),
            Edge::Before => (s1, s0),
        };
        // Elapsed span across the anchor interval (always > 0) and the
        // extrapolation reach dt (> 0), both in seconds.
        let h = seconds_between(b.stamp, a.stamp).abs();
        let dt = match edge {
            Edge::After => seconds_between(t, b.stamp),
            Edge::Before => seconds_between(b.stamp, t),
        };
        // The anchor interval must be a continuous track that has not already
        // falsified the declaration σ rests on. Same cause, same reported
        // meaning as on the interpolation path ([`PoseError::Gap`]): an
        // anchor spanning a dropout wider than `max_extrapolation` is two
        // tracks, not a velocity, and continuing from a step no declared body
        // could have taken would be a guess, not a model. Compared on the
        // integer stamps, exactly as `at` decides a bracketing gap.
        if nanos_between(s1.stamp, s0.stamp) > i128::from(self.max_extrapolation.as_nanos()) {
            return Err(PoseError::Gap);
        }
        let iv = Interval::between(s0, s1);
        if !self.envelope_holds(series, interval) {
            return Err(PoseError::Gap);
        }
        // Constant-velocity translation.
        let translation: [f64; 3] = core::array::from_fn(|k| {
            let vel = (b.translation[k] - a.translation[k]) / h;
            b.translation[k] + vel * dt
        });
        // Constant-angular-velocity orientation: the a→b step, scaled to dt,
        // continued past b — on the geodesic even when the step is too small
        // for nalgebra's SLERP to see (see `slerp`).
        let step = a.rotation.inverse() * b.rotation;
        let scaled = slerp(&UnitQuaternion::identity(), &step, dt / h);
        let on_geodesic = scaled.is_some();
        let rotation = b.rotation * scaled.unwrap_or(step);

        // The query sits `dt` outside the anchor interval, so its distances to
        // the two nodes are `dt` and `dt + h` — the same remainder factor the
        // interpolation path uses, evaluated outside `[t₀, t₁]`.
        let (extrap_t, extrap_r) = iv.sigma(dt, dt + h, self.envelope);
        let extrap_r = if on_geodesic { extrap_r } else { PI };
        finish(
            translation,
            rotation,
            body,
            b.mean_marker_error,
            extrap_t,
            extrap_r,
            true,
        )
    }

    /// Interpolates between `series[i]` and `series[i + 1]` at `t`
    /// (lerp + SLERP) and folds a bound on the miss into σ.
    fn interpolate(
        &self,
        series: &VecDeque<Stored>,
        i: usize,
        body: BodyId,
        t: Timestamp,
    ) -> Result<PoseSample, PoseError> {
        let Some((s0, s1)) = pair(series, i) else {
            return Err(unreachable_state("bracket index (unreachable)"));
        };
        let h_ns = nanos_between(s1.stamp, s0.stamp);
        let h = h_ns as f64 * 1e-9;
        // `h > 0`: exact hits are handled before we ever bracket, and equal
        // stamps are de-duplicated on ingest.
        let alpha = nanos_between(t, s0.stamp) as f64 / h_ns as f64;

        // If the bracket's own samples already contradict the declared
        // envelope, the assumption σ rests on is false here and nothing
        // honest can be reported — refuse rather than answer
        // (see [`PoseBuffer`]).
        let env = self.envelope;
        let iv = Interval::between(s0, s1);
        if !self.envelope_holds(series, i) {
            return Err(PoseError::Gap);
        }

        let translation: [f64; 3] = core::array::from_fn(|k| {
            s0.translation[k] + alpha * (s1.translation[k] - s0.translation[k])
        });
        // SLERP traces the great circle σ_r's derivation is anchored on: the
        // whole rotational bound compares the truth against *that* curve. If
        // the shortest arc is not unique, `slerp` declines and the reported
        // rotation is not that curve, so the derivation does not apply and
        // the only honest σ_r left is `π`, the diameter of SO(3). (With
        // nalgebra 0.35 this branch is unreachable — it flips the sign so the
        // dot product is non-negative before interpolating — but the
        // guarantee should not rest on a dependency's internal branch.)
        let slerped = slerp(&s0.rotation, &s1.rotation, alpha);
        let on_geodesic = slerped.is_some();
        let rotation = slerped.unwrap_or(s1.rotation);

        // Distances from the query to the two bracketing sample instants:
        // the two-point remainder factor is their product.
        let (interp_t, interp_r) = iv.sigma(alpha * h, (1.0 - alpha) * h, env);
        let interp_r = if on_geodesic { interp_r } else { PI };

        let mme = s0.mean_marker_error.max(s1.mean_marker_error);
        finish(translation, rotation, body, mme, interp_t, interp_r, true)
    }

    /// Whether the samples around interval `i` are consistent with the
    /// declared envelope — the *falsification* test behind
    /// [`PoseError::Gap`] and [`GapReason::Falsified`].
    ///
    /// Every condition here is **necessary** for a trajectory obeying the
    /// declaration, so a violation proves the declaration wrong for this
    /// stretch of history; none of them is ever used to *compute* σ, so a
    /// coarse-sampling artefact can only cost an answer, never quietly
    /// shrink a bound:
    ///
    /// - `|p₁ − p₀| ≤ ∫|ṗ| ≤ v_max·h` — the chord cannot exceed the path
    ///   length the speed limit allows.
    /// - `θ₀ ≤ ∫|ω| ≤ ω_max·h` — likewise for the folded rotation, the
    ///   geodesic distance being at most the path length.
    /// - For any three consecutive samples, the second divided difference
    ///   equals `p̈(ξ)` for some `ξ` in their span (project on any unit
    ///   vector and apply the scalar mean-value form), so its norm cannot
    ///   exceed `a_max`. The same for the ambient quaternion samples against
    ///   `¼·ω_max² + ½·β_max`, once they are sign-aligned onto one continuous
    ///   lift — which needs each half-interval to admit no whole extra turn,
    ///   so that test is skipped when it does not.
    ///
    /// A triple whose halves straddle a dropout is *not* evidence about one
    /// continuous motion, so it is skipped rather than used to refuse.
    fn envelope_holds(&self, series: &VecDeque<Stored>, i: usize) -> bool {
        let Some((s0, s1)) = pair(series, i) else {
            // No such interval: nothing to vouch for, so refuse.
            return false;
        };
        if !Interval::between(s0, s1).within_envelope(self.envelope) {
            return false;
        }
        // The triples `(i − 1, i, i + 1)` and `(i, i + 1, i + 2)`, where the
        // series has them.
        for start in [i.checked_sub(1), Some(i)].into_iter().flatten() {
            if let Some((a, b, c)) = triple(series, start)
                && !self.triple_holds(a, b, c)
            {
                return false;
            }
        }
        true
    }

    /// The second-derivative half of [`envelope_holds`](Self::envelope_holds)
    /// for the consecutive samples `a`, `b`, `c`.
    fn triple_holds(&self, a: &Stored, b: &Stored, c: &Stored) -> bool {
        let h1 = seconds_between(b.stamp, a.stamp);
        let h2 = seconds_between(c.stamp, b.stamp);
        if h1 <= 0.0 || h2 <= 0.0 {
            return true;
        }
        // A triple spanning a dropout describes two motions, not one. Compare
        // on the integer stamps, exactly as `at` decides a gap — a float
        // difference of two instants is not exact and would silently skip a
        // triple whose spacing *is* the bridging bound.
        if nanos_between(b.stamp, a.stamp) > i128::from(self.max_extrapolation.as_nanos())
            || nanos_between(c.stamp, b.stamp) > i128::from(self.max_extrapolation.as_nanos())
        {
            return true;
        }
        let env = self.envelope;
        let accel =
            second_divided_difference(&a.translation, &b.translation, &c.translation, h1, h2);
        if norm(&accel) > env.max_acceleration * ENVELOPE_SLACK {
            return false;
        }
        // The rotational twin needs the three quaternions on one continuous
        // lift; that is only sound when neither half admits a whole extra
        // turn (the samples would then not be the rotations they look like).
        let ab = Interval {
            h: h1,
            chord: 0.0,
            angle: rotation_angle(a, b),
        };
        let bc = Interval {
            h: h2,
            chord: 0.0,
            angle: rotation_angle(b, c),
        };
        if !ab.rotation_unwrapped(env) || !bc.rotation_unwrapped(env) {
            return true;
        }
        let q0 = a.rotation.coords;
        let q1 = aligned(&q0, &b.rotation.coords);
        let q2 = aligned(&q1, &c.rotation.coords);
        let curvature = (2.0 / (h1 + h2)) * ((q2 - q1) / h2 - (q1 - q0) / h1).norm();
        curvature <= env.max_quaternion_curvature() * ENVELOPE_SLACK
    }

    /// The bodies this buffer has seen at least one sample of, in first-seen
    /// order.
    #[must_use]
    pub fn tracked_bodies(&self) -> &[BodyId] {
        &self.bodies
    }
}

/// The caller-declared bounds on how a tracked body moves — the one
/// assumption the σ bound rests on. See
/// [`PoseBuffer::with_motion_envelope`].
#[derive(Debug, Clone, Copy)]
struct Envelope {
    /// Bound on `|ṗ|`, metres per second.
    max_speed: f64,
    /// Bound on `|ω|`, radians per second.
    max_angular_rate: f64,
    /// Bound on `|p̈|`, metres per second squared.
    max_acceleration: f64,
    /// Bound on `|ω̇|`, radians per second squared.
    max_angular_acceleration: f64,
}

impl Envelope {
    /// The bound the declaration implies on the **ambient** second derivative
    /// of the unit-quaternion curve, `¼·ω_max² + ½·β_max`.
    ///
    /// Derivation. Write the attitude as a unit quaternion `q(t)` with body
    /// angular velocity `ω` (a pure quaternion), so `q̇ = ½·q⊗ω`. Then
    ///
    /// ```text
    /// q̈ = ½·q̇⊗ω + ½·q⊗ω̇ = ¼·q⊗ω⊗ω + ½·q⊗ω̇ = −¼·|ω|²·q + ½·q⊗ω̇
    /// ```
    ///
    /// using `ω⊗ω = −|ω|²` for a pure quaternion. The quaternion norm is
    /// multiplicative and `|q| = 1`, so `|q̈| ≤ ¼·|ω|² + ½·|ω̇|`.
    ///
    /// **Nothing here assumes a fixed rotation axis.** A turning axis shows
    /// up entirely inside `ω̇` — which is precisely what
    /// `max_angular_acceleration` declares — and the identity above holds for
    /// an arbitrary time-varying `ω(t)`. (The bound is also frame-neutral:
    /// `ω̇_world = R·ω̇_body`, since the `ω × ω` term of the transport
    /// derivative vanishes, so `|ω̇|` is the same number in either frame.)
    fn max_quaternion_curvature(self) -> f64 {
        0.25 * self.max_angular_rate * self.max_angular_rate + 0.5 * self.max_angular_acceleration
    }
}

/// Which end of the series an out-of-range query fell past.
#[derive(Clone, Copy)]
enum Edge {
    Before,
    After,
}

impl PoseSource for PoseBuffer {
    fn bodies(&self) -> &[BodyId] {
        &self.bodies
    }

    fn ingest(&mut self, sample: RigidBodySample) -> Result<(), PoseError> {
        self.store(sample)
    }
}

/// The two samples bounding interval `i` (samples `i` and `i + 1`), if the
/// series has them.
fn pair(series: &VecDeque<Stored>, i: usize) -> Option<(&Stored, &Stored)> {
    Some((series.get(i)?, series.get(i.checked_add(1)?)?))
}

/// The three consecutive samples starting at `k`, if the series has them.
fn triple(series: &VecDeque<Stored>, k: usize) -> Option<(&Stored, &Stored, &Stored)> {
    let k1 = k.checked_add(1)?;
    let k2 = k1.checked_add(1)?;
    Some((series.get(k)?, series.get(k1)?, series.get(k2)?))
}

/// An internal invariant reported instead of a panic. None of
/// these states is reachable through the public API.
fn unreachable_state(what: &'static str) -> PoseError {
    PoseError::Core(Error::NotImplemented(what))
}

/// Spherical linear interpolation from `from` towards `to` at fraction `t`
/// (`t` outside `[0, 1]` continues along the same arc), on the shortest arc:
/// `from · exp(t · log(from⁻¹ · to))`. `None` only where nalgebra declines an
/// ambiguous (antipodal) arc.
///
/// nalgebra 0.35's `try_slerp` returns `from` itself, for every `t`, once
/// the quaternion dot product rounds to `±1` — a rotation step below about
/// 2.1e-8 rad — which leaves the curve σ_r is derived against. That case is
/// computed here through the relative rotation's axis and angle instead,
/// keeping the shortest-arc choice (`axis_angle` folds the angle into
/// `[0, π]`); every other case is the unchanged `try_slerp` call, so its
/// answers are bit-for-bit what they were.
fn slerp(
    from: &UnitQuaternion<f64>,
    to: &UnitQuaternion<f64>,
    t: f64,
) -> Option<UnitQuaternion<f64>> {
    if from.coords.dot(&to.coords).abs() >= 1.0 {
        let relative = from.inverse() * to;
        return Some(match relative.axis_angle() {
            Some((axis, angle)) => from * UnitQuaternion::from_axis_angle(&axis, t * angle),
            // No representable rotation between them: the arc is a point.
            None => *from,
        });
    }
    from.try_slerp(to, t, 1e-9)
}

/// Answers a query that landed exactly on a stored sample: the raw pose with
/// no interpolation term (only the base measurement σ).
fn raw_sample(s: &Stored, body: BodyId) -> Result<PoseSample, PoseError> {
    finish(
        s.translation,
        s.rotation,
        body,
        s.mean_marker_error,
        0.0,
        0.0,
        false,
    )
}

/// Assembles a [`PoseSample`]: rebuilds the typed [`Pose`], and combines the
/// base measurement σ with the folded interpolation term in quadrature,
/// flooring both so they stay strictly positive.
#[allow(clippy::too_many_arguments)]
fn finish(
    translation: [f64; 3],
    rotation: UnitQuaternion<f64>,
    body: BodyId,
    mean_marker_error: f64,
    interp_t: f64,
    interp_r: f64,
    interpolated: bool,
) -> Result<PoseSample, PoseError> {
    let rot = Rotation::from_unit_quaternion(rotation);
    let pose = Pose::<Body, World>::from_parts(body, (), translation, rot)?;

    // Base translational σ from the tracker's mean marker residual; base
    // rotational σ has no direct measurement proxy here, so it is the floor.
    let base_t = mean_marker_error.max(0.0);
    let sigma_t_val = (base_t * base_t + interp_t * interp_t)
        .sqrt()
        .max(SIGMA_T_FLOOR_M);
    let sigma_r_val = (interp_r * interp_r).sqrt().max(SIGMA_R_FLOOR_RAD);

    let sigma_t = PositiveFinite::new(sigma_t_val)
        .map_err(|_| PoseError::Core(Error::NotImplemented("non-finite sigma_t (unreachable)")))?;
    let sigma_r = PositiveFinite::new(sigma_r_val)
        .map_err(|_| PoseError::Core(Error::NotImplemented("non-finite sigma_r (unreachable)")))?;

    Ok(PoseSample {
        pose,
        sigma_t,
        sigma_r,
        interpolated,
    })
}

/// One sample interval, in the two quantities coarse sampling cannot fake:
/// the **direct** chord `|p₁ − p₀|` and the **direct** SLERP angle
/// `θ₀ = 2·acos(|⟨q₀, q₁⟩|) ∈ [0, π]`. Nothing here is a finite difference of
/// the interpolation being checked, and nothing here is a shape fitted to the
/// samples — both are ways of inferring smoothness from the samples, and both
/// are blind to the between-sample behaviour that produces the error.
#[derive(Debug, Clone, Copy)]
struct Interval {
    /// Elapsed seconds across the interval (`> 0`).
    h: f64,
    /// Direct inter-sample chord, metres.
    chord: f64,
    /// Direct inter-sample rotation, radians, **folded** into `[0, π]`: the
    /// samples cannot distinguish it from `2π − angle` the other way round,
    /// nor from any further whole turn.
    angle: f64,
}

impl Interval {
    /// The geometry of the interval from sample `s0` to sample `s1`.
    fn between(s0: &Stored, s1: &Stored) -> Self {
        Self {
            h: seconds_between(s1.stamp, s0.stamp).abs(),
            chord: distance(&s0.translation, &s1.translation),
            angle: rotation_angle(s0, s1),
        }
    }

    /// Whether the declared rate rules out the body having wound a whole
    /// extra turn across this interval.
    ///
    /// The two unit-quaternion preimages of the observed relative rotation
    /// sit at `S³` angles `θ₀/2` and `π − θ₀/2` from `q₀`, and an `S³` path of
    /// arc length `s` is a rotation path of length `2·s`. Reaching the far
    /// preimage — or winding past the near one — therefore costs at least
    /// `2π − θ₀` of rotation, so `ω_max·h < 2π − θ₀` **proves** the truth ends
    /// on the shortest-arc representative the samples show, having got there
    /// without winding. When it does not hold, the samples are compatible
    /// with a hypothesis SLERP misses by up to `π`, and `π` — the diameter of
    /// SO(3) — is what σ_r reports.
    fn rotation_unwrapped(&self, env: Envelope) -> bool {
        env.max_angular_rate * self.h < TAU - self.angle
    }

    /// Whether the interval's **observed** first-order displacement fits
    /// inside the declared envelope. Both tests are necessary conditions —
    /// a chord is at most the path length `∫|ṗ| ≤ v_max·h`, and a geodesic
    /// rotation angle at most `∫|ω| ≤ ω_max·h` — so failing one *proves* the
    /// declaration false for this interval.
    fn within_envelope(&self, env: Envelope) -> bool {
        self.angle <= env.max_angular_rate * self.h * ENVELOPE_SLACK
            && self.chord <= env.max_speed * self.h * ENVELOPE_SLACK
    }

    /// `(σ_t, σ_r)` for a query whose distances to this interval's two sample
    /// instants are `d0` and `d1` seconds (both `≥ 0`).
    ///
    /// Interpolation at fraction `α` gives `d0 = α·h`, `d1 = (1−α)·h`;
    /// continuing `dt` past an endpoint gives `d0 = dt`, `d1 = dt + h`. One
    /// formula covers both because the theorem it rests on covers both.
    ///
    /// # The theorem
    ///
    /// Let `d` be twice differentiable on an interval containing `t₀`, `t₁`
    /// and `t`, with `d(t₀) = d(t₁) = 0` and `|d̈| ≤ K`. Then
    ///
    /// ```text
    /// |d(t)| ≤ ½ · K · |t − t₀| · |t − t₁|
    /// ```
    ///
    /// For a scalar `f` this is Newton's remainder for linear interpolation
    /// at the two nodes, `f(t) = ½·f''(ξ)·(t−t₀)(t−t₁)`, which holds for `t`
    /// outside `[t₀, t₁]` as well as inside. For a vector-valued `d`, apply
    /// it to `f = ⟨d, u⟩` with `u = d(t)/|d(t)|`: `|f''| = |⟨d̈, u⟩| ≤ K` and
    /// `f(t) = |d(t)|`. **No hypothesis is made about the shape of the path
    /// or about how it is traversed in time** — only about `K`.
    ///
    /// # σ_t
    ///
    /// Take `d = p_true − p_reported`. The reported translation is linear in
    /// `t` (lerp inside the bracket, constant-velocity continuation outside —
    /// the same line), so `d̈ = p̈` and `K = a_max` straight from the
    /// declaration. Hence
    ///
    /// ```text
    /// err_t ≤ ½ · a_max · d0 · d1
    /// ```
    ///
    /// which is `½·a_max·h²·α(1−α)` inside a bracket and `½·a_max·dt·(dt+h)`
    /// outside it. It is attained with equality by a parabola, so it cannot
    /// be improved without another assumption; in particular it does **not**
    /// vanish on a straight path, because a straight path traversed with
    /// acceleration misses the lerp by exactly this much.
    ///
    /// # σ_r
    ///
    /// Take `d = q_true − q_reported` as curves in the ambient `R⁴` of unit
    /// quaternions, and bound `|d̈| ≤ |q̈_true| + |q̈_reported|`.
    ///
    /// - `|q̈_true| ≤ ¼·ω_max² + ½·β_max` — see
    ///   [`Envelope::max_quaternion_curvature`]. This step is where a
    ///   **changing rotation axis** is handled: the derivation is an identity
    ///   in an arbitrary time-varying `ω(t)`, and an axis that turns is just
    ///   a contribution to `ω̇`, already declared.
    /// - `|q̈_reported| = (θ₀/2h)²` — **exactly**, not as an estimate. SLERP
    ///   and its constant-rate continuation trace a great circle of unit
    ///   radius at the constant `S³` angular rate `θ₀/2h`, and a unit-speed
    ///   circular arc of angular rate `ν` has ambient acceleration `ν²`
    ///   towards the centre. This is a property of the curve *the buffer
    ///   itself reports*, so reading it off the samples is not an inference
    ///   about the truth.
    /// - `d` vanishes at both sample instants — which needs the no-wrap proof
    ///   of [`rotation_unwrapped`](Self::rotation_unwrapped), otherwise
    ///   `q_true(t₁)` may be the *other* preimage and the theorem does not
    ///   apply at all. Without that proof σ_r is `π`.
    ///
    /// That gives a bound `E` on the ambient **chord** `|q_true − q_reported|`
    /// in `R⁴`, which still has to become a rotation angle. For unit
    /// quaternions separated by `S³` angle `ψ`, the chord is `2·sin(ψ/2)` and
    /// the SO(3) geodesic angle is `2·min(ψ, π−ψ)`; so as long as the chord
    /// stays below `√2` (i.e. `ψ ≤ π/2`), the geodesic angle is exactly
    /// `4·asin(chord/2)`, monotone in the chord — and once it reaches `√2`
    /// the bound is `4·asin(√2/2) = π`, the diameter of SO(3), which is
    /// unconditionally valid. That conversion is
    /// [`geodesic_from_chord`], and it is the only step from `R⁴` distance to
    /// geodesic angle anywhere in this file.
    ///
    /// # The reachability arm
    ///
    /// Both σ are then reduced by a second bound that uses only the
    /// first-derivative half of the declaration, and is therefore valid on
    /// its own for **every** query that can reach it. Let `t_near` be the
    /// nearer of the two sample instants and `n = min(d0, d1)`. The truth is
    /// within `v_max·n` of `p(t_near)` because that is all the path length
    /// available; the reported pose is exactly `(c/h)·n` from it, since both
    /// the lerp and the continuation move at the secant speed. So
    /// `err_t ≤ (v_max + c/h)·n`, and rotationally
    /// `err_r ≤ min(π, (ω_max + θ₀/h)·n)` by the same argument in the
    /// bi-invariant metric (where SLERP moves at the constant rate `θ₀/h`).
    ///
    /// The minimum of two independently valid bounds is a valid bound.
    fn sigma(&self, d0: f64, d1: f64, env: Envelope) -> (f64, f64) {
        let span = d0 * d1;
        let near = d0.min(d1);

        // --- translation -------------------------------------------------
        let remainder_t = REMAINDER_SAFETY * 0.5 * env.max_acceleration * span;
        let reach_t = (env.max_speed + self.chord / self.h) * near;
        let sigma_t = remainder_t.min(reach_t);

        // --- rotation ----------------------------------------------------
        let reach_r = ((env.max_angular_rate + self.angle / self.h) * near).min(PI);
        let sigma_r = if self.rotation_unwrapped(env) {
            let slerp_curvature = {
                let rate = 0.5 * self.angle / self.h;
                rate * rate
            };
            let k = env.max_quaternion_curvature() + slerp_curvature;
            let chord = REMAINDER_SAFETY * 0.5 * k * span;
            geodesic_from_chord(chord).min(reach_r)
        } else {
            // A whole extra turn fits the declaration: the samples cannot
            // rule out a hypothesis SLERP misses by half a revolution.
            reach_r
        };
        (sigma_t, sigma_r.min(PI))
    }
}

/// Converts an upper bound on the ambient `R⁴` chord between two unit
/// quaternions into an upper bound on the SO(3) geodesic angle between the
/// rotations they represent.
///
/// With `ψ = acos⟨q_a, q_b⟩` the `S³` angle, `chord = 2·sin(ψ/2)` and the
/// rotation angle is `2·ψ` while `ψ ≤ π/2`. Inverting, the rotation angle is
/// `4·asin(chord/2)`, increasing in `chord`, so an upper bound on the chord
/// maps to an upper bound on the angle. At `chord = √2` this reaches `π`, the
/// diameter of SO(3) — beyond that the closer-representative argument no
/// longer pins `ψ ≤ π/2`, but `π` bounds every rotational error there is, so
/// `π` is what is reported (also catching a non-finite input).
fn geodesic_from_chord(chord: f64) -> f64 {
    if chord < core::f64::consts::SQRT_2 {
        // `libm::asin`, not `f64::asin`: the latter dispatches to the platform
        // libm and its last-ULP results differ between glibc versions, which
        // reached the pinned dynamics digest through the swept geometry.
        4.0 * libm::asin(0.5 * chord)
    } else {
        PI
    }
}

/// The second divided difference of three samples at spacings `h1`, `h2`:
/// `2·((v₂−v₁)/h₂ − (v₁−v₀)/h₁)/(h₁+h₂)`.
///
/// For a twice-differentiable curve this equals `v̈(ξ)` for some `ξ` in the
/// span (componentwise via the scalar mean-value form, and hence in norm by
/// projecting on the result's own direction), so it is a **witness**: it can
/// exceed a declared bound only if the declaration is false. It is used for
/// exactly that and never to compute σ.
fn second_divided_difference(
    v0: &[f64; 3],
    v1: &[f64; 3],
    v2: &[f64; 3],
    h1: f64,
    h2: f64,
) -> [f64; 3] {
    core::array::from_fn(|k| 2.0 * ((v2[k] - v1[k]) / h2 - (v1[k] - v0[k]) / h1) / (h1 + h2))
}

/// `q` negated when needed so that it lies on the same continuous
/// unit-quaternion lift as `prev` (the double cover of SO(3) gives every
/// rotation two representatives; only one continues the path).
fn aligned(prev: &Vector4<f64>, q: &Vector4<f64>) -> Vector4<f64> {
    if prev.dot(q) < 0.0 { -q } else { *q }
}

/// The shortest-arc rotation angle between two samples, radians `∈ [0, π]`.
fn rotation_angle(a: &Stored, b: &Stored) -> f64 {
    (a.rotation.inverse() * b.rotation).angle()
}

fn sub(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn norm(a: &[f64; 3]) -> f64 {
    if a.iter().any(|value| value.is_nan()) {
        return f64::NAN;
    }
    let scale = a
        .iter()
        .fold(0.0_f64, |largest, value| largest.max(value.abs()));
    if !scale.is_finite() || scale == 0.0 {
        return scale;
    }
    let x = a[0] / scale;
    let y = a[1] / scale;
    let z = a[2] / scale;
    scale * (x * x + y * y + z * z).sqrt()
}

fn distance(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    norm(&sub(a, b))
}

/// The one model-neutral sensor-mount contract: a sensor rigidly
/// mounted to a tracked body, with the body→sensor transform and its
/// uncertainty.
///
/// The transform and its
/// covariance are *calibration*, never inferred from a body pose.
/// BLAKE3 digest of the calibration artifact that produced a mount.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CalibrationHash(pub [u8; 32]);

/// A validated UTF-8 string used in mount provenance.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BoundedText {
    value: String,
    byte_len: u16,
}

/// Refusal reasons for bounded provenance text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum BoundedTextError {
    /// Empty text is not useful provenance.
    #[error("text is empty")]
    Empty,
    /// Text exceeds the 256-byte limit.
    #[error("text exceeds 256 bytes")]
    TooLong,
    /// Text contains a control character.
    #[error("text contains a control character")]
    ControlCharacter,
    /// The bounded text allocation failed.
    #[error("unable to reserve bounded text storage")]
    AllocationFailed,
}

impl BoundedText {
    /// Validates non-empty text of at most 256 UTF-8 bytes without controls.
    pub fn new(value: &str) -> Result<Self, BoundedTextError> {
        if value.is_empty() {
            return Err(BoundedTextError::Empty);
        }
        if value.len() > 256 {
            return Err(BoundedTextError::TooLong);
        }
        if value.chars().any(char::is_control) {
            return Err(BoundedTextError::ControlCharacter);
        }
        let byte_len = u16::try_from(value.len()).map_err(|_| BoundedTextError::TooLong)?;
        let mut owned = String::new();
        owned
            .try_reserve_exact(value.len())
            .map_err(|_| BoundedTextError::AllocationFailed)?;
        owned.push_str(value);
        Ok(Self {
            value: owned,
            byte_len,
        })
    }

    /// The validated string contents.
    pub fn as_str(&self) -> &str {
        &self.value
    }

    /// The validated UTF-8 byte length in the session format's `u16` unit.
    #[must_use]
    pub const fn byte_len(&self) -> u16 {
        self.byte_len
    }
}

/// Source and identity of a mount calibration.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum MountProvenance {
    /// Produced by a calibration tool.
    Calibrated {
        /// Tool name.
        tool: BoundedText,
        /// Tool version.
        tool_version: BoundedText,
    },
    /// Adapted from a ROS static transform.
    StaticTransform {
        /// Parent frame name.
        parent_frame: BoundedText,
        /// Child frame name.
        child_frame: BoundedText,
    },
}

/// One model-neutral, provenance-bearing sensor mount.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct SensorMount {
    /// The mounted sensor.
    pub sensor: SourceId,
    /// The tracked body it is rigidly fixed to.
    pub body: BodyId,
    /// The calibrated body→sensor rigid transform.
    pub body_from_sensor: Pose<Sensor, Body>,
    /// Extrinsics uncertainty of `body_from_sensor` (translation-first,
    /// m² / rad²), expressed in the body frame.
    pub covariance: Covariance6,
    /// Digest of the calibration artifact that produced this mount.
    pub calibration: CalibrationHash,
    /// Provenance of the calibration or static transform.
    pub provenance: MountProvenance,
}

impl SensorMount {
    /// Creates a sensor mount with explicit calibration identity and provenance.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        sensor: SourceId,
        body: BodyId,
        body_from_sensor: Pose<Sensor, Body>,
        covariance: Covariance6,
        calibration: CalibrationHash,
        provenance: MountProvenance,
    ) -> Result<Self, Error> {
        let expected_sensor = crate::frame::FrameInstance::Sensor(sensor);
        let expected_body = crate::frame::FrameInstance::Body(body);
        if body_from_sensor.from_instance() != expected_sensor {
            return Err(Error::FrameInstanceMismatch {
                expected: expected_sensor,
                found: body_from_sensor.from_instance(),
            });
        }
        if body_from_sensor.to_instance() != expected_body {
            return Err(Error::FrameInstanceMismatch {
                expected: expected_body,
                found: body_from_sensor.to_instance(),
            });
        }
        Ok(Self {
            sensor,
            body,
            body_from_sensor,
            covariance,
            calibration,
            provenance,
        })
    }
}

/// Resolves the sensor's world pose at an acquisition instant by composing
/// the mount with the tracked-body pose:
/// **`T_world←sensor(t) = T_world←body(t) · T_body←sensor`**.
///
/// The returned [`FrameTransformUncertainty`] carries every uncertainty term
/// of the resolution, none dropped (which of them fusion weights today is
/// stated on that type):
/// - `pose_covariance`: the pose-buffer answer's σ (translation `sigma_t`,
///   rotation `sigma_r`) as a 6×6 diagonal, **plus** the lever-arm coupling
///   — body rotational uncertainty acting on the mount offset `L` adds
///   `(sigma_r·|L|)²` of translational variance (the standard `δp = δθ × r`
///   term), folded conservatively and isotropically;
/// - `calibration_covariance`: the mount extrinsics `covariance`, rotated
///   into the world frame by the body orientation (`R·Σ·Rᵀ` on each 3×3
///   block);
/// - `stamp_std_dev`: the acquisition clock uncertainty, passed in
///   (`clock_std_dev`) — this function carries it and computes nothing
///   about it.
///
/// The calibration digest is not duplicated in this return value. Callers
/// retain the [`SensorMount`] used for the query, including its hash and
/// provenance.
///
/// # Errors
///
/// - [`PoseError::Core`] with [`Error::FrameInstanceMismatch`] if
///   `mount.body_from_sensor` does not start at `Sensor(mount.sensor)`. This
///   is checked first, before the pose buffer is queried.
/// - The [`PoseBuffer::at`] failure for `mount.body` at `t`
///   ([`PoseError::Extrapolation`], [`Gap`](PoseError::Gap),
///   [`UnknownBody`](PoseError::UnknownBody)).
/// - [`PoseError::Core`] with [`Error::FrameInstanceMismatch`] if
///   `mount.body_from_sensor` does not end at `Body(mount.body)`, the body
///   the buffer answered for, so the two transforms do not compose.
/// - [`PoseError::Core`] with [`Error::NonFiniteComposition`] if the
///   composed translation overflows to a non-finite value.
/// - [`PoseError::Core`] if a covariance fails its invariant.
pub fn sensor_pose_at(
    mount: &SensorMount,
    poses: &PoseBuffer,
    t: Timestamp,
    clock_std_dev: PositiveFinite<f64>,
) -> Result<(Pose<Sensor, World>, FrameTransformUncertainty), PoseError> {
    let expected_sensor = crate::frame::FrameInstance::Sensor(mount.sensor);
    let found_sensor = mount.body_from_sensor.from_instance();
    if found_sensor != expected_sensor {
        return Err(PoseError::Core(Error::FrameInstanceMismatch {
            expected: expected_sensor,
            found: found_sensor,
        }));
    }

    let world_from_body = poses.at(mount.body, t)?;

    // Compose Sensor→Body then Body→World = Sensor→World.
    let world_from_sensor = mount
        .body_from_sensor
        .then(&world_from_body.pose)
        .map_err(PoseError::Core)?;

    let sigma_t = world_from_body.sigma_t.get();
    let sigma_r = world_from_body.sigma_r.get();

    // Lever arm |L| of the mount offset, and the body rotation R_wb.
    let l = mount.body_from_sensor.translation();
    let lever = (l[0] * l[0] + l[1] * l[1] + l[2] * l[2]).sqrt();
    let r_wb: Matrix3<f64> = world_from_body
        .pose
        .rotation()
        .as_unit_quaternion()
        .to_rotation_matrix()
        .into_inner();

    // pose_covariance: body-pose σ as a diagonal, translation inflated by the
    // lever-arm coupling (sigma_r·|L|)².
    let trans_var = sigma_t * sigma_t + (sigma_r * lever) * (sigma_r * lever);
    let rot_var = sigma_r * sigma_r;
    let pose_covariance = diagonal6([trans_var, trans_var, trans_var, rot_var, rot_var, rot_var])
        .map_err(covariance_core_err)?;

    // calibration_covariance: rotate the two 3×3 blocks of the mount
    // covariance into the world frame (R·Σ·Rᵀ).
    let calibration_covariance =
        rotate_covariance6(&mount.covariance, &r_wb).map_err(covariance_core_err)?;

    let uncertainty = FrameTransformUncertainty {
        pose_covariance,
        calibration_covariance,
        stamp_std_dev: clock_std_dev,
    };
    Ok((world_from_sensor, uncertainty))
}

/// A 6×6 diagonal covariance from per-axis variances.
fn diagonal6(diag: [f64; 6]) -> Result<Covariance6, crate::support::InvalidValue> {
    let mut m = [0.0_f64; 36];
    for (i, v) in diag.iter().enumerate() {
        m[i * 6 + i] = *v;
    }
    Covariance6::from_row_major(m)
}

/// Rotates the two 3×3 diagonal blocks of a translation-first 6×6 covariance
/// by `r` (`R·Σ·Rᵀ`); the off-diagonal translation/rotation coupling blocks
/// are transformed the same way, preserving symmetry.
fn rotate_covariance6(
    cov: &Covariance6,
    r: &Matrix3<f64>,
) -> Result<Covariance6, crate::support::InvalidValue> {
    let src = cov.as_row_major();
    // Extract the four 3×3 blocks.
    let block = |r0: usize, c0: usize| -> Matrix3<f64> {
        Matrix3::from_fn(|i, j| src[(r0 + i) * 6 + (c0 + j)])
    };
    let tt = r * block(0, 0) * r.transpose();
    let tr = r * block(0, 3) * r.transpose();
    let rt = r * block(3, 0) * r.transpose();
    let rr = r * block(3, 3) * r.transpose();

    let mut out = [0.0_f64; 36];
    let mut put = |r0: usize, c0: usize, b: &Matrix3<f64>| {
        for i in 0..3 {
            for j in 0..3 {
                out[(r0 + i) * 6 + (c0 + j)] = b[(i, j)];
            }
        }
    };
    put(0, 0, &tt);
    put(0, 3, &tr);
    put(3, 0, &rt);
    put(3, 3, &rr);
    Covariance6::from_row_major(out)
}

fn covariance_core_err(_: crate::support::InvalidValue) -> PoseError {
    PoseError::Core(Error::NotImplemented(
        "covariance invariant violated (unreachable)",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Vector3;

    fn body() -> BodyId {
        BodyId::new(7)
    }

    fn stamp_ms(ms: i64) -> Timestamp {
        Timestamp::from_nanos(ms * 1_000_000)
    }

    fn sample(ms: i64, translation: [f64; 3], angle: f64) -> RigidBodySample {
        let body = body();
        RigidBodySample {
            body,
            stamp: stamp_ms(ms),
            pose: Pose::<Body, World>::from_parts(
                body,
                (),
                translation,
                Rotation::from_axis_angle([0.0, 0.0, 1.0], angle).expect("finite rotation"),
            )
            .expect("finite pose"),
            mean_marker_error: 0.0,
        }
    }

    fn stored(ms: i64, translation: [f64; 3], angle: f64) -> Stored {
        Stored {
            stamp: stamp_ms(ms),
            translation,
            rotation: UnitQuaternion::from_axis_angle(&Vector3::z_axis(), angle),
            mean_marker_error: 0.0,
        }
    }

    fn positive(value: f64) -> PositiveFinite<f64> {
        PositiveFinite::new(value).expect("positive finite value")
    }

    #[test]
    fn computed_non_finite_translation_is_a_typed_refusal() {
        assert!(matches!(
            finish(
                [0.0, f64::INFINITY, 0.0],
                UnitQuaternion::identity(),
                BodyId::new(1),
                0.001,
                0.0,
                0.0,
                true
            ),
            Err(PoseError::Build(
                crate::PoseBuildError::NonFiniteTranslation { axis: 1 }
            ))
        ));
    }

    #[test]
    fn configured_bounds_are_returned_and_default_bounds_are_stable() {
        let defaults = PoseBuffer::new();
        assert_eq!(defaults.max_extrapolation(), Duration::from_millis(20));
        assert_eq!(defaults.max_speed(), DEFAULT_MAX_SPEED_M_S);
        assert_eq!(defaults.max_angular_rate(), DEFAULT_MAX_ANGULAR_RATE_RAD_S);
        assert_eq!(defaults.max_acceleration(), DEFAULT_MAX_ACCELERATION_M_S2);
        assert_eq!(
            defaults.max_angular_acceleration(),
            DEFAULT_MAX_ANGULAR_ACCELERATION_RAD_S2
        );

        let configured = PoseBuffer::new()
            .with_max_extrapolation(Duration::from_millis(37))
            .with_motion_envelope(positive(3.0), positive(4.0), positive(5.0), positive(6.0));
        assert_eq!(configured.max_extrapolation(), Duration::from_millis(37));
        assert_eq!(configured.max_speed(), 3.0);
        assert_eq!(configured.max_angular_rate(), 4.0);
        assert_eq!(configured.max_acceleration(), 5.0);
        assert_eq!(configured.max_angular_acceleration(), 6.0);
    }

    #[test]
    fn retention_defaults_are_ten_seconds_and_two_to_the_sixteenth_samples() {
        let defaults = PoseBuffer::new();
        assert_eq!(
            defaults.retention_window(),
            Duration::from_nanos(10_000_000_000)
        );
        assert_eq!(defaults.retention_count().get(), 1 << 16);

        let count = NonZeroUsize::new(3).expect("non-zero");
        let configured = PoseBuffer::new().with_retention(Duration::from_millis(30), count);
        assert_eq!(configured.retention_window(), Duration::from_millis(30));
        assert_eq!(configured.retention_count(), count);
    }

    // The ring grows 0 → 4 (the floor) → 6 (twice 4, capped at the count
    // bound 5 plus the one slot an insertion occupies before eviction), and
    // from then on every insertion reuses that storage.
    #[test]
    fn a_full_ring_reuses_its_storage() {
        let mut poses = PoseBuffer::new().with_retention(
            Duration::from_secs(3_600),
            NonZeroUsize::new(5).expect("non-zero"),
        );
        let capacity = |poses: &PoseBuffer| {
            poses
                .by_body
                .get(&body().get())
                .map(|history| (history.samples.len(), history.samples.capacity()))
        };
        poses
            .ingest(sample(0, [0.0; 3], 0.0))
            .expect("valid pose sample");
        assert_eq!(capacity(&poses), Some((1, 4)));
        for ms in 1..5 {
            poses
                .ingest(sample(ms, [0.0; 3], 0.0))
                .expect("valid pose sample");
        }
        assert_eq!(capacity(&poses), Some((4 + 1, 6)));
        for ms in 5..1_000 {
            poses
                .ingest(sample(ms, [0.0; 3], 0.0))
                .expect("valid pose sample");
            assert_eq!(
                capacity(&poses),
                Some((5, 6)),
                "after the sample at {ms} ms"
            );
        }
    }

    #[test]
    fn ring_growth_doubles_from_a_floor_and_stops_at_the_limit() {
        assert_eq!(grown_capacity(0, 100), 4);
        assert_eq!(grown_capacity(4, 100), 8);
        assert_eq!(grown_capacity(64, 100), 100);
        assert_eq!(grown_capacity(0, 2), 2);
        assert_eq!(grown_capacity(usize::MAX, 10), 10);
    }

    #[test]
    fn a_refused_reservation_is_a_typed_error_not_an_abort() {
        let mut samples = VecDeque::new();
        assert_eq!(
            reserve_exact(&mut samples, usize::MAX),
            Err(PoseError::ReservationFailed)
        );
        assert_eq!(samples.capacity(), 0);
    }

    #[test]
    fn extrapolation_limit_is_inclusive_before_first_sample() {
        let mut poses = PoseBuffer::new().with_max_extrapolation(Duration::from_millis(10));
        poses
            .ingest(sample(0, [0.0; 3], 0.0))
            .expect("valid pose sample");
        poses
            .ingest(sample(10, [0.01, 0.0, 0.0], 0.01))
            .expect("valid pose sample");

        let at_limit = poses.at(body(), stamp_ms(-10));
        assert!(at_limit.is_ok(), "the configured limit is inclusive");
        assert!(matches!(
            poses.at(body(), stamp_ms(-11)),
            Err(PoseError::Extrapolation)
        ));
    }

    #[test]
    fn extrapolation_refuses_an_anchor_interval_spanning_a_dropout() {
        // Both anchor intervals span 100 ms, wider than the 10 ms bridging
        // bound: a dropout, not a velocity. Slow motion keeps the declared
        // envelope satisfied, so only the span check can refuse.
        let mut poses = PoseBuffer::new().with_max_extrapolation(Duration::from_millis(10));
        poses
            .ingest(sample(0, [0.0; 3], 0.0))
            .expect("valid pose sample");
        poses
            .ingest(sample(100, [0.001, 0.0, 0.0], 0.001))
            .expect("valid pose sample");

        assert!(matches!(
            poses.at(body(), stamp_ms(105)),
            Err(PoseError::Gap)
        ));
        assert!(matches!(
            poses.at(body(), stamp_ms(-5)),
            Err(PoseError::Gap)
        ));
        // Interpolation across the same interval is refused the same way.
        assert!(matches!(
            poses.at(body(), stamp_ms(50)),
            Err(PoseError::Gap)
        ));
    }

    #[test]
    fn extrapolation_accepts_an_anchor_interval_at_the_bridging_bound() {
        let mut poses = PoseBuffer::new().with_max_extrapolation(Duration::from_millis(10));
        poses
            .ingest(sample(0, [0.0; 3], 0.0))
            .expect("valid pose sample");
        poses
            .ingest(sample(10, [0.001, 0.0, 0.0], 0.001))
            .expect("valid pose sample");

        assert!(
            poses.at(body(), stamp_ms(15)).is_ok(),
            "the bound is inclusive"
        );
        assert!(
            poses.at(body(), stamp_ms(-5)).is_ok(),
            "the bound is inclusive"
        );
    }

    #[test]
    fn body_listing_tracks_each_body_once_in_first_seen_order() {
        let mut poses = PoseBuffer::new();
        let first = body();
        let second = BodyId::new(2);
        poses
            .ingest(sample(0, [0.0; 3], 0.0))
            .expect("valid pose sample");
        poses
            .ingest(RigidBodySample {
                body: second,
                stamp: stamp_ms(0),
                pose: Pose::<Body, World>::identity(second, ()),
                mean_marker_error: 0.0,
            })
            .expect("valid pose sample");
        poses
            .ingest(sample(1, [0.0; 3], 0.0))
            .expect("valid pose sample");
        assert_eq!(poses.tracked_bodies(), &[first, second]);
        assert_eq!(PoseSource::bodies(&poses), &[first, second]);
    }

    #[test]
    fn mismatched_sample_body_is_not_stored() {
        let mut poses = PoseBuffer::new();
        let declared = BodyId::new(1);
        let identified = BodyId::new(2);
        assert!(matches!(
            poses.ingest(RigidBodySample {
                body: declared,
                stamp: stamp_ms(0),
                pose: Pose::<Body, World>::identity(identified, ()),
                mean_marker_error: 0.0,
            }),
            Err(PoseError::BodyMismatch)
        ));
        assert!(poses.tracked_bodies().is_empty());
        assert!(matches!(
            poses.at(declared, stamp_ms(0)),
            Err(PoseError::UnknownBody(_))
        ));
    }

    #[test]
    fn envelope_refuses_rotation_and_acceleration_steps() {
        let restrictive = || {
            PoseBuffer::new()
                .with_max_extrapolation(Duration::from_millis(20))
                .with_motion_envelope(
                    positive(10.0),
                    positive(0.1),
                    positive(10.0),
                    positive(10.0),
                )
        };
        let mut angular = restrictive();
        angular
            .ingest(sample(0, [0.0; 3], 0.0))
            .expect("valid pose sample");
        angular
            .ingest(sample(10, [0.0; 3], 0.2))
            .expect("valid pose sample");
        assert!(matches!(
            angular.at(body(), stamp_ms(5)),
            Err(PoseError::Gap)
        ));

        let mut accelerating = PoseBuffer::new()
            .with_max_extrapolation(Duration::from_millis(20))
            .with_motion_envelope(
                positive(10.0),
                positive(10.0),
                positive(1.0),
                positive(10.0),
            );
        accelerating
            .ingest(sample(0, [0.0, 0.0, 0.0], 0.0))
            .expect("valid pose sample");
        accelerating
            .ingest(sample(10, [0.0, 0.0, 0.0], 0.0))
            .expect("valid pose sample");
        accelerating
            .ingest(sample(20, [0.01, 0.0, 0.0], 0.0))
            .expect("valid pose sample");
        assert!(matches!(
            accelerating.at(body(), stamp_ms(5)),
            Err(PoseError::Gap)
        ));
        assert!(matches!(
            accelerating.at(body(), stamp_ms(15)),
            Err(PoseError::Gap)
        ));
    }

    #[test]
    fn triple_crossing_a_dropout_does_not_refuse_the_continuous_pair() {
        let mut poses = PoseBuffer::new().with_max_extrapolation(Duration::from_millis(20));
        poses
            .ingest(sample(0, [0.0; 3], 0.0))
            .expect("valid pose sample");
        poses
            .ingest(sample(5, [0.0; 3], 0.0))
            .expect("valid pose sample");
        poses
            .ingest(sample(100, [1.0, 0.0, 0.0], 0.0))
            .expect("valid pose sample");
        assert!(poses.at(body(), stamp_ms(2)).is_ok());
    }

    // From 2^53 ns on, adjacent integer stamps share one `f64` second value.
    // The integer spacing remains usable: the excessive acceleration must fail.
    #[test]
    fn triple_with_collapsed_float_spacing_checks_integer_spacing() {
        let base = 1_i64 << 53;
        let at = |nanos: i64, x: f64| Stored {
            stamp: Timestamp::from_nanos(nanos),
            translation: [x, 0.0, 0.0],
            rotation: UnitQuaternion::identity(),
            mean_marker_error: 0.0,
        };
        let series = [
            at(base, 0.0),
            at(base + 1, 1.0e-3),
            at(base + 10_000_000, 2.0e-3),
        ];
        assert_eq!(series[0].stamp.as_secs_f64(), series[1].stamp.as_secs_f64());
        assert!(!PoseBuffer::new().triple_holds(&series[0], &series[1], &series[2]));
    }

    #[test]
    fn triple_acceleration_slack_is_inclusive_and_scaled_by_declared_limit() {
        let mut poses = PoseBuffer::new().with_max_extrapolation(Duration::from_millis(2000));
        let exactly_at_slack = [
            stored(0, [0.0; 3], 0.0),
            stored(1000, [0.0; 3], 0.0),
            stored(2000, [1.0e9 * ENVELOPE_SLACK, 0.0, 0.0], 0.0),
        ];
        poses.envelope.max_speed = 2.0e9;
        poses.envelope.max_acceleration = 1.0e9;
        assert!(poses.triple_holds(
            &exactly_at_slack[0],
            &exactly_at_slack[1],
            &exactly_at_slack[2]
        ));
        assert_eq!(
            second_divided_difference(
                &exactly_at_slack[0].translation,
                &exactly_at_slack[1].translation,
                &exactly_at_slack[2].translation,
                1.0,
                1.0,
            )[0],
            1.0e9 * ENVELOPE_SLACK
        );

        let just_inside_slack = [
            stored(0, [0.0; 3], 0.0),
            stored(1000, [0.0; 3], 0.0),
            stored(2000, [2.0e9 + 1.5, 0.0, 0.0], 0.0),
        ];
        poses.envelope.max_speed = 3.0e9;
        poses.envelope.max_acceleration = 2.0e9;
        assert!(poses.triple_holds(
            &just_inside_slack[0],
            &just_inside_slack[1],
            &just_inside_slack[2]
        ));
    }

    #[test]
    fn rotational_triple_checks_curvature_at_its_declared_slack() {
        let series = [
            stored(0, [0.0; 3], 0.0),
            stored(1000, [0.0; 3], 1.0),
            stored(2000, [0.0; 3], 0.0),
        ];
        let mut poses = PoseBuffer::new().with_max_extrapolation(Duration::from_millis(2000));
        poses.envelope = Envelope {
            max_speed: 10.0,
            max_angular_rate: 1.1,
            max_acceleration: 10.0,
            max_angular_acceleration: 0.01,
        };
        assert!(!poses.triple_holds(&series[0], &series[1], &series[2]));
    }

    // Rotating by θ about z and back, one second apart: q₀ = q₂ = 1 and
    // q₁ = (cos θ/2, 0, 0, sin θ/2), so the divided difference has norm
    // 2·|q₀ − q₁| = 4·sin(θ/4). A curvature bound equal to that holds.
    #[test]
    fn rotational_triple_at_its_declared_curvature_bound_holds() {
        let theta: f64 = 1.0;
        let series = [
            stored(0, [0.0; 3], 0.0),
            stored(1000, [0.0; 3], theta),
            stored(2000, [0.0; 3], 0.0),
        ];
        let curvature = 4.0 * (theta / 4.0).sin();
        let mut poses = PoseBuffer::new().with_max_extrapolation(Duration::from_millis(2000));
        poses.envelope = Envelope {
            max_speed: 10.0,
            max_angular_rate: 1.1,
            max_acceleration: 10.0,
            max_angular_acceleration: 2.0 * (curvature - 0.25 * 1.1 * 1.1),
        };
        assert!(poses.triple_holds(&series[0], &series[1], &series[2]));
    }

    #[test]
    fn rotational_triple_skips_curvature_when_one_half_can_wrap() {
        let series = [
            stored(0, [0.0; 3], 0.0),
            stored(1000, [0.0; 3], PI),
            stored(1010, [0.0; 3], PI - 0.032),
        ];
        let mut poses = PoseBuffer::new().with_max_extrapolation(Duration::from_millis(2000));
        poses.envelope = Envelope {
            max_speed: 10.0,
            max_angular_rate: 3.2,
            max_acceleration: 10.0,
            max_angular_acceleration: 1.0,
        };
        let h1 = seconds_between(series[1].stamp, series[0].stamp);
        let h2 = seconds_between(series[2].stamp, series[1].stamp);
        let ab = Interval {
            h: h1,
            chord: 0.0,
            angle: rotation_angle(&series[0], &series[1]),
        };
        let bc = Interval {
            h: h2,
            chord: 0.0,
            angle: rotation_angle(&series[1], &series[2]),
        };
        assert!(!ab.rotation_unwrapped(poses.envelope));
        assert!(bc.rotation_unwrapped(poses.envelope));
        let q0 = series[0].rotation.coords;
        let q1 = aligned(&q0, &series[1].rotation.coords);
        let q2 = aligned(&q1, &series[2].rotation.coords);
        let curvature = (2.0 / (h1 + h2)) * ((q2 - q1) / h2 - (q1 - q0) / h1).norm();
        assert!(curvature > poses.envelope.max_quaternion_curvature());
        assert!(poses.triple_holds(&series[0], &series[1], &series[2]));
    }

    #[test]
    fn interval_and_vector_helpers_preserve_their_contracts() {
        let env = Envelope {
            max_speed: 2.0,
            max_angular_rate: 2.0,
            max_acceleration: 3.0,
            max_angular_acceleration: 4.0,
        };
        let interval = Interval {
            h: 0.5,
            chord: 1.0,
            angle: 0.5,
        };
        assert!(interval.within_envelope(env));
        assert!(interval.rotation_unwrapped(env));

        let boundary = Interval {
            h: 1.0,
            chord: 1.0 + 5e-10,
            angle: 1.0 + 5e-10,
        };
        let unit_limits = Envelope {
            max_speed: 1.0,
            max_angular_rate: 1.0,
            max_acceleration: 1.0,
            max_angular_acceleration: 1.0,
        };
        assert!(boundary.within_envelope(unit_limits));
        assert!(
            !Interval {
                angle: 1.0,
                ..boundary
            }
            .rotation_unwrapped(Envelope {
                max_angular_rate: TAU - 1.0,
                ..unit_limits
            })
        );
        assert!(
            !Interval {
                angle: 0.5,
                ..boundary
            }
            .rotation_unwrapped(Envelope {
                max_angular_rate: TAU - 0.5,
                ..unit_limits
            })
        );
        assert_eq!(sub(&[3.0, 2.0, 1.0], &[1.0, 0.5, -1.0]), [2.0, 1.5, 2.0]);
        assert_eq!(norm(&[2.0, 3.0, 6.0]), 7.0);
        assert_eq!(distance(&[0.0; 3], &[2.0, 3.0, 6.0]), 7.0);
        assert_eq!(geodesic_from_chord(0.0), 0.0);
        assert_eq!(geodesic_from_chord(core::f64::consts::SQRT_2), PI);

        let q = Vector4::new(1.0, 0.0, 0.0, 0.0);
        let opposite = -q;
        assert_eq!(aligned(&q, &opposite), q);
        assert_eq!(
            aligned(&q, &Vector4::new(0.0, 1.0, 0.0, 0.0)),
            Vector4::new(0.0, 1.0, 0.0, 0.0)
        );
    }

    #[test]
    fn vector_norm_and_chord_do_not_overflow_for_finite_large_values() {
        let expected = core::f64::consts::SQRT_2 * 1.0e200;
        assert_eq!(norm(&[1.0e200, 1.0e200, 0.0]), expected);
        assert_eq!(distance(&[0.0; 3], &[1.0e200, 1.0e200, 0.0]), expected);
    }

    #[test]
    fn mount_lever_arm_uses_all_translation_components() {
        let mut poses = PoseBuffer::new();
        poses
            .ingest(RigidBodySample {
                body: body(),
                stamp: stamp_ms(0),
                pose: Pose::<Body, World>::identity(body(), ()),
                mean_marker_error: 0.0,
            })
            .expect("valid pose sample");
        let sensor = SourceId::new(4);
        let mount = SensorMount {
            sensor,
            body: body(),
            body_from_sensor: Pose::<Sensor, Body>::from_parts(
                sensor,
                body(),
                [1.0, 3.0, 0.0],
                Rotation::identity(),
            )
            .expect("finite pose"),
            covariance: diagonal6([0.0; 6]).expect("zero covariance is valid"),
            calibration: CalibrationHash([1; 32]),
            provenance: MountProvenance::Calibrated {
                tool: BoundedText::new("test").expect("valid fixture text"),
                tool_version: BoundedText::new("0").expect("valid fixture text"),
            },
        };
        let (_, uncertainty) = sensor_pose_at(&mount, &poses, stamp_ms(0), positive(0.001))
            .expect("mount with a finite lever arm resolves");
        let translation_variance = uncertainty.pose_covariance.as_row_major()[0];
        assert!(
            (10.9e-12..11.1e-12).contains(&translation_variance),
            "expected sigma_t² + sigma_r²·(1²+3²), got {translation_variance:e}"
        );
    }

    #[test]
    fn sensor_mount_rejects_a_transform_from_another_sensor() {
        let mut poses = PoseBuffer::new();
        poses
            .ingest(RigidBodySample {
                body: body(),
                stamp: stamp_ms(0),
                pose: Pose::<Body, World>::identity(body(), ()),
                mean_marker_error: 0.0,
            })
            .expect("valid pose sample");
        let sensor = SourceId::new(4);
        let other_sensor = SourceId::new(5);
        let mount = SensorMount {
            sensor,
            body: body(),
            body_from_sensor: Pose::<Sensor, Body>::identity(other_sensor, body()),
            covariance: diagonal6([0.0; 6]).expect("zero covariance is valid"),
            calibration: CalibrationHash([1; 32]),
            provenance: MountProvenance::Calibrated {
                tool: BoundedText::new("test").expect("valid fixture text"),
                tool_version: BoundedText::new("0").expect("valid fixture text"),
            },
        };

        assert!(matches!(
            sensor_pose_at(&mount, &poses, stamp_ms(0), positive(0.001)),
            Err(PoseError::Core(Error::FrameInstanceMismatch {
                expected: crate::frame::FrameInstance::Sensor(expected),
                found: crate::frame::FrameInstance::Sensor(found),
            })) if expected == sensor && found == other_sensor
        ));
    }
}
