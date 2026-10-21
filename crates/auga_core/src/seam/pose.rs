//! The pose seam: [`PoseSource`], [`PoseBuffer`] and the tracked-pose
//! currency.
//!
//! **Pose is queried at an instant**: nothing here stores or
//! exposes a "current pose". The only way to a pose is
//! [`PoseBuffer::at(body, t)`](PoseBuffer::at) — a time-indexed query whose
//! honest failure modes ([`PoseError::Gap`], [`PoseError::Extrapolation`])
//! are part of the contract.

use core::f64::consts::{PI, TAU};
use std::collections::BTreeMap;
use std::collections::btree_map::Entry;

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
    ///
    /// # Errors
    ///
    /// Returns [`PoseError::BodyMismatch`] when the sample's declared body
    /// differs from the body named by its pose endpoint.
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

impl Stored {
    fn secs(&self) -> f64 {
        self.stamp.as_secs_f64()
    }
}

/// Per-body time-indexed pose history answering interpolated queries at
/// arbitrary instants.
///
/// **Storage.** One time-sorted `Vec<Stored>` per body.
/// A body appears only after its first ingested tracking-valid sample; an
/// un-ingested body is [`PoseError::UnknownBody`], never a fabricated pose.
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
/// answers the `at(t)` query.
#[derive(Debug)]
pub struct PoseBuffer {
    by_body: BTreeMap<u32, Vec<Stored>>,
    bodies: Vec<BodyId>,
    max_extrapolation: Duration,
    envelope: Envelope,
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
    /// Creates an empty buffer with the default `max_extrapolation`. An empty buffer honestly answers every query with
    /// an error — there is nothing optimistic to default to.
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
        }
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
        let key = sample.body.get();
        let series = match self.by_body.entry(key) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(v) => {
                self.bodies.push(sample.body);
                v.insert(Vec::new())
            }
        };
        match series.binary_search_by_key(&stored.stamp.as_nanos(), |s| s.stamp.as_nanos()) {
            Ok(idx) => series[idx] = stored,
            Err(idx) => series.insert(idx, stored),
        }
        Ok(())
    }

    /// Interpolated pose of `body` at the instant `t` — the only way to a
    /// pose.
    ///
    /// Returns `Err(PoseError::Extrapolation)` beyond `max_extrapolation`
    /// rather than guessing, `Err(PoseError::Gap)` across a tracking dropout
    /// — or across a bracket whose observed displacement exceeds the
    /// declared [motion envelope](Self::with_motion_envelope) — and
    /// `Err(PoseError::UnknownBody)` for a body never ingested.
    /// Interpolation uncertainty reaches
    /// [`PoseSample::sigma_t`]/[`sigma_r`](PoseSample::sigma_r) instead of
    /// vanishing, as an upper bound on the true miss (see [the type
    /// documentation](Self) for exactly what that bound assumes).
    ///
    /// # Errors
    ///
    /// [`PoseError::UnknownBody`], [`PoseError::Extrapolation`],
    /// [`PoseError::Gap`], or [`PoseError::Core`] if a σ somehow fails its
    /// positivity invariant (it cannot in practice — the floors guarantee it).
    pub fn at(&self, body: BodyId, t: Timestamp) -> Result<PoseSample, PoseError> {
        let series = self
            .by_body
            .get(&body.get())
            .ok_or(PoseError::UnknownBody(body))?;
        debug_assert!(!series.is_empty(), "a stored body always has >= 1 sample");

        let t_ns = t.as_nanos();
        match series.binary_search_by_key(&t_ns, |s| s.stamp.as_nanos()) {
            // Exact sample instant: the raw pose, no interpolation term.
            Ok(idx) => raw_sample(&series[idx], body),
            Err(idx) => {
                if idx == 0 {
                    // Before the first sample.
                    let d = series[0].stamp - t;
                    if d > self.max_extrapolation {
                        return Err(PoseError::Extrapolation);
                    }
                    self.extrapolate(series, body, t, Edge::Before)
                } else if idx == series.len() {
                    // After the last sample.
                    let d = t - series[idx - 1].stamp;
                    if d > self.max_extrapolation {
                        return Err(PoseError::Extrapolation);
                    }
                    self.extrapolate(series, body, t, Edge::After)
                } else {
                    // Bracketed by series[idx-1] and series[idx].
                    let gap = series[idx].stamp - series[idx - 1].stamp;
                    if gap > self.max_extrapolation {
                        // A dropout wider than the bound splits the buffer.
                        return Err(PoseError::Gap);
                    }
                    self.interpolate(series, idx - 1, body, t)
                }
            }
        }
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
        series: &[Stored],
        body: BodyId,
        t: Timestamp,
        edge: Edge,
    ) -> Result<PoseSample, PoseError> {
        let n = series.len();
        if n < 2 {
            return Err(PoseError::Extrapolation);
        }
        // The two anchor samples (`b` the nearer one) and the index of the
        // anchor interval.
        let (a, b, interval) = match edge {
            Edge::After => (&series[n - 2], &series[n - 1], n - 2),
            Edge::Before => (&series[1], &series[0], 0),
        };
        // Elapsed span across the anchor interval (always > 0) and the
        // extrapolation reach dt (> 0), both in seconds.
        let h = (b.stamp - a.stamp).as_secs_f64().abs();
        let dt = match edge {
            Edge::After => (t - b.stamp).as_secs_f64(),
            Edge::Before => (b.stamp - t).as_secs_f64(),
        };
        // The anchor interval must be a continuous track that has not already
        // falsified the declaration σ rests on. Same cause, same reported
        // meaning as on the interpolation path ([`PoseError::Gap`]):
        // continuing from a step no declared body could have taken would be a
        // guess, not a model.
        let iv = Interval::of(series, interval);
        if !self.envelope_holds(series, interval) {
            return Err(PoseError::Gap);
        }
        // Constant-velocity translation.
        let translation: [f64; 3] = core::array::from_fn(|k| {
            let vel = (b.translation[k] - a.translation[k]) / h;
            b.translation[k] + vel * dt
        });
        // Constant-angular-velocity orientation: the a→b step, scaled to dt,
        // continued past b.
        let step = a.rotation.inverse() * b.rotation;
        let scaled = UnitQuaternion::identity().try_slerp(&step, dt / h, 1e-9);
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
        series: &[Stored],
        i: usize,
        body: BodyId,
        t: Timestamp,
    ) -> Result<PoseSample, PoseError> {
        let s0 = &series[i];
        let s1 = &series[i + 1];
        let h = s1.secs() - s0.secs();
        // `h > 0`: exact hits are handled before we ever bracket, and equal
        // stamps are de-duplicated on ingest.
        let alpha = (t.as_secs_f64() - s0.secs()) / h;

        // If the bracket's own samples already contradict the declared
        // envelope, the assumption σ rests on is false here and nothing
        // honest can be reported — refuse rather than answer
        // (see [`PoseBuffer`]).
        let env = self.envelope;
        let iv = Interval::of(series, i);
        if !self.envelope_holds(series, i) {
            return Err(PoseError::Gap);
        }

        let translation: [f64; 3] = core::array::from_fn(|k| {
            s0.translation[k] + alpha * (s1.translation[k] - s0.translation[k])
        });
        // SLERP traces the great circle σ_r's derivation is anchored on: the
        // whole rotational bound compares the truth against *that* curve. If
        // the shortest arc is not unique, `try_slerp` declines and the
        // reported rotation is not that curve, so the derivation does not
        // apply and the only honest σ_r left is `π`, the diameter of SO(3).
        // (With nalgebra 0.35 this branch is unreachable — it flips the sign
        // so the dot product is non-negative before interpolating — but the
        // guarantee should not rest on a dependency's internal branch.)
        let slerped = s0.rotation.try_slerp(&s1.rotation, alpha, 1e-9);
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
    /// [`PoseError::Gap`].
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
    fn envelope_holds(&self, series: &[Stored], i: usize) -> bool {
        if !Interval::of(series, i).within_envelope(self.envelope) {
            return false;
        }
        let starts = [
            i.checked_sub(1),
            if i + 2 < series.len() { Some(i) } else { None },
        ];
        for start in starts.into_iter().flatten() {
            if !self.triple_holds(series, start) {
                return false;
            }
        }
        true
    }

    /// The second-derivative half of [`envelope_holds`](Self::envelope_holds)
    /// for the triple `series[k ..= k + 2]`.
    fn triple_holds(&self, series: &[Stored], k: usize) -> bool {
        let (a, b, c) = (&series[k], &series[k + 1], &series[k + 2]);
        let h1 = b.secs() - a.secs();
        let h2 = c.secs() - b.secs();
        if h1 <= 0.0 || h2 <= 0.0 {
            return true;
        }
        // A triple spanning a dropout describes two motions, not one. Compare
        // on the integer stamps, exactly as `at` decides a gap — a float
        // difference of two instants is not exact and would silently skip a
        // triple whose spacing *is* the bridging bound.
        if b.stamp - a.stamp > self.max_extrapolation || c.stamp - b.stamp > self.max_extrapolation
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
    let pose = Pose::<Body, World>::from_parts(body, (), translation, rot);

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
    /// The geometry of the interval `[i, i+1]`.
    fn of(series: &[Stored], i: usize) -> Self {
        let (s0, s1) = (&series[i], &series[i + 1]);
        Self {
            h: (s1.secs() - s0.secs()).abs(),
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
#[derive(Debug, Clone, Copy)]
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
}

/// Resolves the sensor's world pose at an acquisition instant by composing
/// the mount with the tracked-body pose:
/// **`T_world←sensor(t) = T_world←body(t) · T_body←sensor`**.
///
/// The returned [`FrameTransformUncertainty`] carries every term that reaches
/// fusion weight, none dropped:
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
            ),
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
    // Such a triple has no usable spacing and is skipped, not divided by zero.
    #[test]
    fn triple_with_collapsed_float_spacing_is_skipped() {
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
        assert_eq!(series[0].secs(), series[1].secs());
        assert!(PoseBuffer::new().triple_holds(&series, 0));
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
        assert!(poses.triple_holds(&exactly_at_slack, 0));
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
        assert!(poses.triple_holds(&just_inside_slack, 0));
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
        assert!(!poses.triple_holds(&series, 0));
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
        assert!(poses.triple_holds(&series, 0));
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
        let h1 = series[1].secs() - series[0].secs();
        let h2 = series[2].secs() - series[1].secs();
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
        assert!(poses.triple_holds(&series, 0));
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
            ),
            covariance: diagonal6([0.0; 6]).expect("zero covariance is valid"),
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
