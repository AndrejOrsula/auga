//! Clock estimates use delay `d = t_r − t_s` (s) and a bounded min-delay
//! envelope; [`ClockModel`] is [`SessionEvent::Clock`].
//!
//! Tier 1: session-mapped hardware stamps, declared sync σ. Tier 2: independent
//! clock. Tier 3: arrival time, no offset/inflated σ; fiducial poses may
//! estimate one. Arrival-equal stamps are refused.
//! No wall clock, RNG, or `HashMap`; replay does not remap corrected stamps.
//! Sync/latency bounds are caller-declared, not measured here.

use std::collections::BTreeMap;
use std::collections::VecDeque;

use auga_core::{
    ClockModel, Duration, InvalidValue, PositiveFinite, Probability, SessionEvent, SourceId,
    Timestamp,
};
use natnet::FrameOfData;

use crate::fnv::Fnv;

pub mod fiducial;

pub use fiducial::{AlignmentFailure, FiducialAligner, FiducialEstimate, FiducialObservation};

/// Default bounded-window length, in delay samples.
pub const DEFAULT_WINDOW: usize = 512;

/// Fewest delay samples the envelope will be fitted from.
///
/// Two points determine a line, so a fit from two is never wrong — it is
/// merely unsupported: nothing has yet had the chance to lie *below* it, and
/// the leave-one-out sensitivity that becomes σ would be measured against an
/// empty set. Eight is the declared minimum at which the fit has both a
/// support pair and witnesses; below it the source is honestly
/// [`Unestimable::InsufficientSamples`], not "estimated with a wide σ".
pub const MIN_ENVELOPE_SAMPLES: usize = 8;

/// Floor on any reported stamp σ, seconds (1 ns).
///
/// No stamp path in this system is known to better than a nanosecond, and a
/// σ of exactly zero would claim a perfect clock. The floor also
/// keeps [`PositiveFinite`] constructible on every path.
pub const STAMP_SIGMA_FLOOR_SECS: f64 = 1e-9;

/// Largest `|d|` over the whole window that still counts as "the source stamp
/// is the arrival stamp", seconds (1 ns).
///
/// No transport delivers an observation within a nanosecond of the instant its
/// own stamp names; a delay scatter whose entire magnitude is below that is
/// not a fast link, it is the same channel appearing twice — the degenerate
/// regression of arrival time against itself. Detected and reported
/// ([`Unestimable::DegenerateScatter`]), never fitted.
pub const DEGENERATE_DELAY_SECS: f64 = 1e-9;

/// Reference σ of the [`ClockModel::confidence`] convention, seconds.
///
/// 5 ms is the clock-offset uncertainty acceptance threshold
/// (5 ms × 0.3 m/s = 1.5 mm, inside a voxel). See
/// [`confidence_from_sigma`] for the mapping and what it does and does not
/// claim.
pub const CONFIDENCE_REFERENCE_SECS: f64 = 5e-3;

/// A malformed input to the clock estimator.
///
/// Separate from [`Unestimable`], which is an honest *outcome*: these are
/// caller errors, reported rather than absorbed into a plausible default.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ClockError {
    /// A declared bound or an observed stamp was NaN, infinite or
    /// non-positive where positivity is required.
    #[error("invalid clock input: {0}")]
    Invalid(#[from] InvalidValue),
    /// The requested window is zero or its bounded storage cannot be reserved.
    #[error("clock window must be non-empty and reservable")]
    EmptyWindow,
    /// The checked affine mapping or timestamp conversion cannot be
    /// represented on the signed nanosecond session timeline, or the mapped
    /// rate is not positive.
    #[error("clock mapping is out of range: {0}")]
    MappingOutOfRange(&'static str),
    /// A requested fiducial grid exceeds its documented bounded work limit.
    #[error("fiducial search has {steps} steps; maximum is {max}")]
    SearchStepsOutOfRange {
        /// Requested grid interval count.
        steps: usize,
        /// Largest supported grid interval count.
        max: usize,
    },
}

// Tier classification

/// The three stamp-quality tiers. **A first-class output**, not an
/// internal detail: every source's tier is reported
/// ([`SourceClockReport::tier`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ClockTier {
    /// **Tier 1** — explicit hardware/session mapping. The source already
    /// places its stamps on a synchronised timeline, so there is nothing to estimate;
    /// σ is the caller's declared synchronisation bound
    /// ([`ClockDeclaration::sync_sigma_secs`]), because how good a
    /// grandmaster is cannot be read off the stream.
    HardwareSync,
    /// **Tier 2** — a usable independent source clock (RTCP SR for an RTP
    /// camera; the NatNet camera high-resolution clock here). Offset and
    /// drift are estimable from the min-delay envelope.
    SourceClock,
    /// **Tier 3** — arrival time only. Continuous fiducial alignment
    /// ([`fiducial`]) if anything is moving, else inflated σ.
    ArrivalOnly,
}

impl ClockTier {
    /// The tier number as written in the table (`1`, `2` or `3`).
    #[must_use]
    pub const fn number(self) -> u8 {
        match self {
            Self::HardwareSync => 1,
            Self::SourceClock => 2,
            Self::ArrivalOnly => 3,
        }
    }
}

/// What was **observed** about a source's stamp channel — the evidence the
/// tier is decided from (never a caller declaration of the tier itself).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct StampEvidence {
    /// A hardware-synchronised timeline has been explicitly mapped to the
    /// session. A populated protocol field is not enough: the source origin
    /// and session origin must be known to the caller.
    pub hardware_sync: bool,
    /// Finite positive tick period of an independent source clock, seconds,
    /// when the stream carries one. `None` or an unusable value = arrival time
    /// only.
    pub source_clock_period_secs: Option<f64>,
}

impl StampEvidence {
    /// The tier this evidence decides. Hardware sync wins; a usable source
    /// clock is tier 2; anything else is arrival-only.
    #[must_use]
    pub fn tier(&self) -> ClockTier {
        if self.hardware_sync {
            ClockTier::HardwareSync
        } else if self
            .source_clock_period_secs
            .is_some_and(|p| p.is_finite() && p > 0.0)
        {
            ClockTier::SourceClock
        } else {
            ClockTier::ArrivalOnly
        }
    }
}

/// The two uncertainties the tier decision needs and **no estimator can
/// measure for itself**, declared by the caller.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClockDeclaration {
    /// 1-σ of the hardware/PTP synchronisation, seconds. Used only when the
    /// source is classified [`ClockTier::HardwareSync`]. Tier 1 is nominally
    /// exact, but a σ of literally zero would be an optimistic default, so
    /// tier 1 reports the declared bound instead.
    pub sync_sigma_secs: PositiveFinite<f64>,
    /// Upper bound on one-way transport latency, seconds — the width of the
    /// interval an arrival-only stamp is known to lie in. This is the only
    /// input to the inflated σ of the no-usable-stamp path; declare it from
    /// the deployment's measured or specified worst case, not from taste.
    pub latency_bound_secs: PositiveFinite<f64>,
}

impl ClockDeclaration {
    /// A declaration from plain seconds.
    ///
    /// # Errors
    ///
    /// [`ClockError::Invalid`] if either value is non-finite or non-positive.
    pub fn new(sync_sigma_secs: f64, latency_bound_secs: f64) -> Result<Self, ClockError> {
        Ok(Self {
            sync_sigma_secs: PositiveFinite::new(sync_sigma_secs)?,
            latency_bound_secs: PositiveFinite::new(latency_bound_secs)?,
        })
    }
}

// Samples and the envelope fit

/// One `(t_local_receive, t_source_stamp)` pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DelaySample {
    /// The instant the observation was taken delivery of, on the **session**
    /// timeline. Supplied by the caller — this module reads no clock.
    pub local_receive: Timestamp,
    /// The same observation's stamp on the **source's own** clock, in
    /// seconds. The origin is arbitrary: only differences matter.
    pub source_stamp_secs: f64,
}

impl DelaySample {
    /// The one-way delay `t_local_receive − t_source_stamp`, seconds. May be
    /// negative when the two clocks' origins differ that way; only the
    /// *envelope* of the scatter is interpreted.
    #[must_use]
    pub fn delay_secs(&self) -> f64 {
        self.local_receive.as_secs_f64() - self.source_stamp_secs
    }
}

/// The fitted min-delay envelope over the current window.
///
/// The envelope is the line `d_min(x) = min_delay_secs + drift·(x −
/// reference_secs)` lying below the whole `(source stamp, delay)` scatter.
/// The source-to-session affine mapping it implies is `M(x) = x + a +
/// b(x − x_ref)`, serialized with zero-reference intercept `a − b·x_ref` —
/// see [`SourceClockReport::session_stamp`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnvelopeFit {
    /// The fitted **minimum delay** at [`reference_secs`](Self::reference_secs),
    /// seconds. This is the quantity a deliberately injected delay is
    /// recovered as, so it is reported with the sign of a delay: positive
    /// when the source-to-session delay is positive.
    ///
    /// **What it is, honestly.** A one-way measurement cannot separate a
    /// clock offset from the minimum transport or propagation latency, so
    /// this number is their sum.
    pub min_delay_secs: f64,
    /// Envelope slope, dimensionless (seconds of delay per second of source
    /// clock) — the clock-rate difference. `× 1e6` is
    /// [`ClockModel::drift_ppm`], with the sign of the fitted affine map.
    pub drift: f64,
    /// Source abscissa the minimum delay and drift are referenced to (the
    /// newest sample's source stamp), seconds.
    ///
    /// The reference is retained for auditability and for deriving the
    /// serialized zero-reference intercept; operational mapping does not carry
    /// this hidden fit reference.
    pub reference_secs: f64,
    /// Number of delay samples in the window the fit came from.
    pub samples: usize,
    /// The two window positions (oldest = 0) the envelope rests on — the
    /// support pair. Everything else in the window lies on or above the line
    /// through these two.
    pub support: [usize; 2],
    /// Leave-one-out sensitivity of `min_delay_secs` to its own support pair,
    /// seconds: the largest change in the fitted offset when either support
    /// point is removed and the envelope refitted. A well-supported envelope
    /// barely moves; a fit resting on one lucky sample moves a lot. This is a
    /// **measured** quantity and it is what tier 2's σ is built from.
    pub support_sensitivity_secs: f64,
    /// Span of the window on the source clock, seconds — the lever arm the
    /// drift estimate rests on.
    pub span_secs: f64,
}

/// Why no offset was estimated for a source. Each variant is an honest
/// outcome, and every one of them leads to an **inflated σ and no offset**,
/// never to a plausible-looking number.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Unestimable {
    /// The source carries no stamp channel at all — arrival time is all
    /// there is, and no fiducial estimate
    /// has converged.
    NoSourceStamp,
    /// **The degenerate case**: the "source stamp" is the
    /// arrival stamp, so fitting it would regress arrival time against
    /// itself. Detected from the delay scatter (every `|d|` in the window
    /// below [`DEGENERATE_DELAY_SECS`]) and reported; the source is
    /// downgraded to [`ClockTier::ArrivalOnly`], which is what it actually
    /// is.
    DegenerateScatter,
    /// Fewer than [`MIN_ENVELOPE_SAMPLES`] delay samples so far.
    InsufficientSamples {
        /// Samples currently in the window.
        have: usize,
        /// Samples required.
        need: usize,
    },
    /// Every sample in the window carries the same source abscissa, so no
    /// line — and in particular no drift — is determined by the data.
    ZeroSourceSpan,
    /// A stamp in the window was NaN or infinite.
    NonFiniteStamp,
    /// The fitted affine model or its uncertainty cannot be represented
    /// without saturating the signed nanosecond session timeline, or the
    /// fitted rate is not positive and would reverse time.
    MappingOutOfRange,
    /// The source is tier 3 and continuous fiducial alignment did not
    /// converge — a flat objective is a body that was not moving, and the
    /// estimator only claims an offset whenever anything moves.
    FiducialNotConverged(AlignmentFailure),
}

/// How a source's offset was obtained — or that it was not.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum OffsetBasis {
    /// Tier 1: the stamps are already synchronised, so the affine model is
    /// the identity **by construction, not by estimation**, and σ is the
    /// declared synchronisation bound.
    HardwareSync,
    /// Tier 2: fitted to the min-delay envelope.
    MinDelayEnvelope(EnvelopeFit),
    /// Tier 3, converged: continuous fiducial alignment ([`fiducial`]).
    FiducialAlignment(FiducialEstimate),
    /// No offset was estimated. The reported model is the **identity on
    /// arrival time** and σ is inflated to cover the declared latency bound;
    /// [`SourceClockReport::estimated_offset`] is `None`.
    Unestimated(Unestimable),
}

/// The per-source clock report.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SourceClockReport {
    /// The source this report is about.
    pub source: SourceId,
    /// Its stamp tier.
    pub tier: ClockTier,
    /// How the offset was obtained, or why it was not.
    pub basis: OffsetBasis,
    /// 1-σ uncertainty of this source's stamps after the model is applied,
    /// seconds. This is the number
    /// [`sensor_pose_at`](auga_core::sensor_pose_at)'s `clock_std_dev`
    /// argument was waiting for.
    pub stamp_std_dev: PositiveFinite<f64>,
    /// The core crate's time unit is recorded so replay uses the identical
    /// mapping.
    pub model: ClockModel,
}

impl SourceClockReport {
    /// The estimated offset — `None` when nothing was estimated.
    ///
    /// **This is the structural no-fabrication guarantee.** For an
    /// unestimable source there is no number to read here; `model.offset` is
    /// the identity (`Duration::ZERO`) precisely because the mapping is
    /// "use the arrival time", and the whole honest content of the report
    /// lives in [`stamp_std_dev`](Self::stamp_std_dev).
    #[must_use]
    pub const fn estimated_offset(&self) -> Option<Duration> {
        match self.basis {
            OffsetBasis::HardwareSync
            | OffsetBasis::MinDelayEnvelope(_)
            | OffsetBasis::FiducialAlignment(_) => Some(self.model.offset),
            OffsetBasis::Unestimated(_) => None,
        }
    }

    /// Whether an offset was estimated at all.
    #[must_use]
    pub const fn is_estimated(&self) -> bool {
        self.estimated_offset().is_some()
    }

    /// Why no offset was estimated, if none was.
    #[must_use]
    pub const fn unestimable(&self) -> Option<Unestimable> {
        match self.basis {
            OffsetBasis::Unestimated(reason) => Some(reason),
            _ => None,
        }
    }

    /// The session instant of an observation stamped `source_secs` on the
    /// source clock:
    ///
    /// ```text
    /// t_session = source + offset + drift_ppm·1e−6 · source
    /// ```
    ///
    /// # The one convention, stated once
    ///
    /// [`ClockModel::offset`] is the affine intercept that maps the source
    /// clock to the session clock. For a delay-envelope fit `d(x) = a +
    /// b(x − x_ref)`, the frozen fields are `offset = a − b·x_ref` and
    /// `drift_ppm = b·1e6`; no fit reference is needed at use time.
    /// What timestamp is supplied is a property of the source, and every tier
    /// states it:
    ///
    /// - **tier 1** — already synchronised; the affine model is the identity;
    /// - **tier 2** — the camera mid-exposure source stamp, mapped to session
    ///   time by the fitted affine model;
    /// - **tier 3, aligned** — the arrival stamp, corrected by
    ///   `−`[`FiducialEstimate::offset_secs`];
    /// - **tier 3, unestimated** — the arrival stamp, uncorrected. The
    ///   mapping is the identity and the honest content is in
    ///   [`stamp_std_dev`](Self::stamp_std_dev).
    ///
    /// The infallible method retains its historical precondition: callers must
    /// provide finite values and a representable result. Operational receive
    /// paths use [`Self::try_session_stamp`] and refuse otherwise.
    #[must_use]
    pub fn session_stamp(&self, source_secs: f64) -> Timestamp {
        timestamp_from_secs(affine_secs(source_secs, &self.model))
    }

    /// Checked operational form of [`Self::session_stamp`].
    ///
    /// Non-finite source values, non-finite model fields, a zero or negative
    /// mapped rate (`1 + drift ≤ 0`, which would reverse time) and affine
    /// results outside the signed nanosecond timeline are refused rather than
    /// saturated into a plausible-looking timestamp.
    pub fn try_session_stamp(&self, source_secs: f64) -> Result<Timestamp, ClockError> {
        if !source_secs.is_finite() {
            return Err(ClockError::Invalid(InvalidValue::NonFinite));
        }
        let drift = self.model.drift_ppm * 1e-6;
        if !drift.is_finite() {
            return Err(ClockError::MappingOutOfRange("non-finite drift"));
        }
        if 1.0 + drift <= 0.0 {
            return Err(ClockError::MappingOutOfRange("non-positive rate"));
        }
        let mapped = affine_secs(source_secs, &self.model);
        timestamp_from_secs_checked(mapped)
    }

    /// This report as the frozen [`SessionEvent::Clock`] the session records.
    #[must_use]
    pub fn session_event(&self) -> SessionEvent {
        SessionEvent::Clock {
            source: self.source,
            model: self.model,
        }
    }
}

// The estimator

/// Per-source clock estimator: a bounded window of delay samples, the
/// min-delay envelope fitted over it, and the tier classification.
///
/// # Why the min-delay envelope is robust
///
/// One-way delay is **one-sided noise**: scheduling, queueing, encode and
/// retransmission can only ever make an observation *later* than the true
/// minimum path, never earlier. A fit anchored on the lower envelope of the
/// scatter is therefore unaffected by contamination of that kind, however
/// large and however frequent: adding upward outliers cannot move a line that
/// already lies below every point, so the estimator's breakdown point against
/// positive contamination is 100 %. A least-squares fit through the same
/// scatter tracks the *mean* delay and moves with every jitter spike; a
/// median tracks the median and moves with half of them.
///
/// **The direction it is not robust in, stated plainly.** A stamp that is
/// spuriously *late* — a source clock stepping backwards, a stamp written
/// after the fact — produces an anomalously small delay and does move the
/// envelope, by exactly the size of the excursion. That is a source fault
/// rather than transport noise, and it shows up as a large
/// [`EnvelopeFit::support_sensitivity_secs`], which is fed straight into σ.
/// No attempt is made to reject it silently.
///
/// # The fit
///
/// Over the window, with `x` the source abscissa and `y` the delay, the
/// estimate is the line minimising `Σ(yᵢ − a − b·xᵢ)` subject to
/// `a + b·xᵢ ≤ yᵢ` for every `i` — the highest line lying below the whole
/// scatter, in the least-total-residual sense. Centring `x` on the window
/// mean makes the objective `Σyᵢ − n·a`, so the problem is exactly
/// "maximise the line's value at the centroid abscissa subject to staying
/// below every point", whose answer is the **lower convex hull** of the
/// scatter evaluated at that abscissa. So the fit is computed, not iterated:
/// a source-abscissa sort (`O(n log n)`), then a monotone-chain lower hull and
/// one edge lookup (`O(n)`). The receive-order window may be source-reordered,
/// so the sort is part of the bounded fit. Deterministic, allocation-bounded,
/// no tolerance to tune.
///
/// # Degeneracy
///
/// Refused, never produced — see [`Unestimable`]: too few samples,
/// a window with no span on the source clock, a non-finite stamp, and above
/// all the **arrival-against-itself** case, where the entire delay scatter is
/// smaller than [`DEGENERATE_DELAY_SECS`] and the source is reclassified as
/// what it is, [`ClockTier::ArrivalOnly`].
#[derive(Debug, Clone)]
pub struct ClockEstimator {
    source: SourceId,
    evidence: StampEvidence,
    declaration: ClockDeclaration,
    window: usize,
    samples: VecDeque<DelaySample>,
    /// Origin tick for NatNet samples. Keeping the origin in integer form
    /// preserves adjacent camera ticks that an absolute `f64` cannot hold.
    natnet_tick_origin: Option<(u64, u64)>,
    fiducial: Option<Result<FiducialEstimate, AlignmentFailure>>,
}

impl ClockEstimator {
    /// A new estimator for `source`, with the stamp evidence observed so far
    /// and the caller's declarations. Window length is [`DEFAULT_WINDOW`].
    #[must_use]
    pub fn new(source: SourceId, evidence: StampEvidence, declaration: ClockDeclaration) -> Self {
        Self {
            source,
            evidence,
            declaration,
            window: DEFAULT_WINDOW,
            samples: VecDeque::with_capacity(DEFAULT_WINDOW),
            natnet_tick_origin: None,
            fiducial: None,
        }
    }

    /// The same estimator with a caller-chosen bounded-window length.
    ///
    /// # Errors
    ///
    /// [`ClockError::EmptyWindow`] for a zero window or storage that cannot
    /// be reserved.
    pub fn with_window(mut self, window: usize) -> Result<Self, ClockError> {
        if window == 0 {
            return Err(ClockError::EmptyWindow);
        }
        let mut samples = VecDeque::new();
        samples
            .try_reserve_exact(window)
            .map_err(|_| ClockError::EmptyWindow)?;
        while self.samples.len() > window {
            self.samples.pop_front();
        }
        samples.append(&mut self.samples);
        self.window = window;
        self.samples = samples;
        Ok(self)
    }

    /// The source this estimator is for.
    #[must_use]
    pub const fn source(&self) -> SourceId {
        self.source
    }

    /// The bounded-window length.
    #[must_use]
    pub const fn window(&self) -> usize {
        self.window
    }

    /// The stamp evidence currently classifying this source.
    #[must_use]
    pub const fn evidence(&self) -> StampEvidence {
        self.evidence
    }

    /// Replaces the stamp evidence. A populated PTP field remains inspectable
    /// evidence, but changes the tier only when the caller also supplies the
    /// explicit source-to-session mapping represented by `hardware_sync`.
    pub fn set_evidence(&mut self, evidence: StampEvidence) {
        self.evidence = evidence;
    }

    /// Delay samples currently in the window.
    #[must_use]
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// Whether the window is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Feeds one delay pair, evicting the oldest sample beyond the window.
    pub fn observe(&mut self, sample: DelaySample) {
        if self.samples.len() == self.window {
            self.samples.pop_front();
        }
        self.samples.push_back(sample);
    }

    /// Feeds the delay pair of one decoded NatNet frame, if the frame carries
    /// a usable camera stamp. Returns the sample that was fed, or `None` when
    /// the frame has no source stamp (which is itself the tier-3 evidence).
    ///
    /// `local_receive` is the session instant auga took delivery of the
    /// datagram; `high_res_clock_frequency` is the SERVERINFO camera-clock
    /// rate in ticks per second. The estimator rebases the source stamp to
    /// its first camera tick before conversion, retaining nanosecond spacing
    /// at large absolute counter values. The report restores that origin in
    /// its serialized affine offset.
    pub fn observe_natnet(
        &mut self,
        frame: &FrameOfData,
        local_receive: Timestamp,
        high_res_clock_frequency: u64,
    ) -> Option<DelaySample> {
        if high_res_clock_frequency == 0 {
            return None;
        }
        let ticks = frame.timing.camera_mid_exposure;
        let (origin, frequency) = match self.natnet_tick_origin {
            Some(origin) => origin,
            None => {
                self.samples.clear();
                self.natnet_tick_origin = Some((ticks, high_res_clock_frequency));
                (ticks, high_res_clock_frequency)
            }
        };
        // A frequency change means the old origin has different units. Reset
        // it before taking the difference; SERVERINFO supplies this rate.
        let origin = if frequency == high_res_clock_frequency {
            origin
        } else {
            self.samples.clear();
            self.natnet_tick_origin = Some((ticks, high_res_clock_frequency));
            ticks
        };
        let source_stamp_secs = natnet_relative_secs(ticks, origin, high_res_clock_frequency);
        let sample = DelaySample {
            local_receive,
            source_stamp_secs,
        };
        self.observe(sample);
        Some(sample)
    }

    /// Records the outcome of a continuous fiducial alignment for this
    /// source (tier 3 only). Both outcomes are recorded: a failure is an
    /// honest report, not an absence. A manually supplied estimate with an
    /// invalid offset or σ is recorded as
    /// [`AlignmentFailure::InvalidEstimate`].
    pub fn set_fiducial(&mut self, outcome: Result<FiducialEstimate, AlignmentFailure>) {
        self.fiducial = Some(match outcome {
            Ok(estimate)
                if estimate.offset_secs.is_finite()
                    && estimate.sigma_secs.is_finite()
                    && estimate.sigma_secs > 0.0
                    && duration_from_secs_checked(-estimate.offset_secs).is_ok() =>
            {
                Ok(estimate)
            }
            Ok(_) => Err(AlignmentFailure::InvalidEstimate),
            Err(failure) => Err(failure),
        });
    }

    /// The current per-source report: tier, basis, σ and the frozen
    /// [`ClockModel`].
    #[must_use]
    pub fn report(&self) -> SourceClockReport {
        let updated = self
            .samples
            .back()
            .map_or(Timestamp::ORIGIN, |s| s.local_receive);
        let (tier, basis) = self.classify();
        let (offset, drift_ppm, sigma) = match basis {
            OffsetBasis::HardwareSync => {
                (Duration::ZERO, 0.0, self.declaration.sync_sigma_secs.get())
            }
            OffsetBasis::MinDelayEnvelope(fit) => {
                let (offset, drift_ppm) = self
                    .source_model(&fit)
                    .expect("classify validates the source affine model");
                (offset, drift_ppm, self.envelope_sigma(&fit))
            }
            OffsetBasis::FiducialAlignment(est) => {
                (duration_from_secs(-est.offset_secs), 0.0, est.sigma_secs)
            }
            // No offset: the identity mapping on arrival time, with a σ that
            // covers the whole declared latency interval.
            OffsetBasis::Unestimated(_) => (Duration::ZERO, 0.0, self.arrival_sigma()),
        };
        let sigma = if sigma.is_finite() {
            sigma.max(STAMP_SIGMA_FLOOR_SECS)
        } else {
            // A non-finite σ would be a claim about nothing; the floor is the
            // smallest honest statement available. Unreachable from the
            // branches above (each is finite by construction), guarded rather
            // than assumed.
            STAMP_SIGMA_FLOOR_SECS
        };
        // Provably infallible: `sigma` is finite and at least
        // `STAMP_SIGMA_FLOOR_SECS > 0`, which is exactly `PositiveFinite`'s
        // admissible set.
        let stamp_std_dev = PositiveFinite::new(sigma).expect("finite and >= the σ floor");
        SourceClockReport {
            source: self.source,
            tier,
            basis,
            stamp_std_dev,
            model: ClockModel {
                offset,
                drift_ppm,
                confidence: confidence_from_sigma(sigma),
                updated,
            },
        }
    }

    /// Decides the tier and the offset basis from the evidence, the window
    /// and any recorded fiducial outcome.
    fn classify(&self) -> (ClockTier, OffsetBasis) {
        match self.evidence.tier() {
            ClockTier::HardwareSync => (ClockTier::HardwareSync, OffsetBasis::HardwareSync),
            ClockTier::SourceClock => match self.fit() {
                Ok(fit) if self.source_model(&fit).is_ok() => {
                    (ClockTier::SourceClock, OffsetBasis::MinDelayEnvelope(fit))
                }
                Ok(_) => (
                    ClockTier::SourceClock,
                    OffsetBasis::Unestimated(Unestimable::MappingOutOfRange),
                ),
                // The one reclassification: a stamp channel proven to be the
                // arrival channel *is* arrival-only, whatever the stream
                // advertised.
                Err(Unestimable::DegenerateScatter) => (
                    ClockTier::ArrivalOnly,
                    OffsetBasis::Unestimated(Unestimable::DegenerateScatter),
                ),
                Err(reason) => (ClockTier::SourceClock, OffsetBasis::Unestimated(reason)),
            },
            ClockTier::ArrivalOnly => {
                let basis = match self.fiducial {
                    Some(Ok(est)) => OffsetBasis::FiducialAlignment(est),
                    Some(Err(failure)) => {
                        OffsetBasis::Unestimated(Unestimable::FiducialNotConverged(failure))
                    }
                    None => OffsetBasis::Unestimated(Unestimable::NoSourceStamp),
                };
                (ClockTier::ArrivalOnly, basis)
            }
        }
    }

    /// The min-delay envelope fit over the current window.
    ///
    /// # Errors
    ///
    /// [`Unestimable`] for every degenerate case; see the type docs.
    ///
    /// The window is copied into a contiguous buffer for the fit. That
    /// allocation is on the *reporting* path, never on
    /// [`observe`](Self::observe), which is the per-observation hot path and
    /// is allocation-free.
    pub fn fit(&self) -> Result<EnvelopeFit, Unestimable> {
        let window: Vec<DelaySample> = self.samples.iter().copied().collect();
        fit_min_delay_envelope(&window)
    }

    /// Converts a valid envelope fit into the serialized affine model.
    fn source_model(&self, fit: &EnvelopeFit) -> Result<(Duration, f64), Unestimable> {
        if !fit.min_delay_secs.is_finite()
            || !fit.drift.is_finite()
            || !fit.reference_secs.is_finite()
        {
            return Err(Unestimable::MappingOutOfRange);
        }
        let offset_secs = fit.min_delay_secs - fit.drift * fit.reference_secs;
        let drift_ppm = fit.drift * 1e6;
        let sigma = self.envelope_sigma(fit);
        if !offset_secs.is_finite()
            || !drift_ppm.is_finite()
            || !fit.support_sensitivity_secs.is_finite()
            || !fit.span_secs.is_finite()
            || !sigma.is_finite()
        {
            return Err(Unestimable::MappingOutOfRange);
        }
        let mut offset_ns = i128::from(
            duration_from_secs_checked(offset_secs)
                .map_err(|_| Unestimable::MappingOutOfRange)?
                .as_nanos(),
        );
        if let Some((origin_ticks, frequency)) = self.natnet_tick_origin {
            let origin_ns = i128::from(origin_ticks) * 1_000_000_000_i128;
            let frequency = i128::from(frequency);
            // Round the tick origin to the nearest nanosecond, ties away
            // from zero, using integer arithmetic.
            let quotient = origin_ns / frequency;
            let remainder = origin_ns % frequency;
            let rounded_origin_ns = quotient + i128::from(remainder.saturating_mul(2) >= frequency);
            #[allow(clippy::cast_precision_loss)]
            let drift_correction_ns = (origin_ns as f64 * fit.drift).round();
            if !drift_correction_ns.is_finite()
                || drift_correction_ns < i128::MIN as f64
                || drift_correction_ns >= i128::MAX as f64
            {
                return Err(Unestimable::MappingOutOfRange);
            }
            #[allow(clippy::cast_possible_truncation)]
            let drift_correction_ns = drift_correction_ns as i128;
            let origin_correction_ns = rounded_origin_ns
                .checked_add(drift_correction_ns)
                .ok_or(Unestimable::MappingOutOfRange)?;
            offset_ns = offset_ns
                .checked_sub(origin_correction_ns)
                .ok_or(Unestimable::MappingOutOfRange)?;
        }
        let offset = Duration::from_nanos(
            i64::try_from(offset_ns).map_err(|_| Unestimable::MappingOutOfRange)?,
        );
        // Check the affine map at the source origin and the actual observed
        // extrema. The newest sample is only a reference for the serialized
        // fit; source samples may arrive out of order, so `reference ± span`
        // is not necessarily an observed endpoint. The operational receive
        // path must never rely on saturating casts.
        let (mut min_source_secs, mut max_source_secs) = (f64::INFINITY, f64::NEG_INFINITY);
        for sample in &self.samples {
            let source_secs = sample.source_stamp_secs;
            if !source_secs.is_finite() {
                return Err(Unestimable::MappingOutOfRange);
            }
            min_source_secs = min_source_secs.min(source_secs);
            max_source_secs = max_source_secs.max(source_secs);
        }
        if !min_source_secs.is_finite() || !max_source_secs.is_finite() {
            return Err(Unestimable::MappingOutOfRange);
        }
        for source_secs in [0.0, min_source_secs, max_source_secs] {
            timestamp_from_secs_checked(affine_secs(
                source_secs,
                &ClockModel {
                    offset,
                    drift_ppm,
                    confidence: confidence_from_sigma(sigma),
                    updated: Timestamp::ORIGIN,
                },
            ))
            .map_err(|_| Unestimable::MappingOutOfRange)?;
        }
        if 1.0 + fit.drift <= 0.0 {
            return Err(Unestimable::MappingOutOfRange);
        }
        Ok((offset, drift_ppm))
    }

    /// Tier-2 σ: measured support sensitivity, source tick quantisation and
    /// declared one-way latency RMS combined in quadrature.
    fn envelope_sigma(&self, fit: &EnvelopeFit) -> f64 {
        let quantisation = self
            .evidence
            .source_clock_period_secs
            .filter(|p| p.is_finite() && *p > 0.0)
            .map_or(0.0, |p| p / 12.0_f64.sqrt());
        let latency = self.arrival_sigma();
        (fit.support_sensitivity_secs * fit.support_sensitivity_secs
            + quantisation * quantisation
            + latency * latency)
            .sqrt()
    }

    /// The **inflated** σ of the no-usable-stamp path.
    ///
    /// With arrival time only, the true source instant lies somewhere in
    /// `[t_arrival − D, t_arrival]`, where `D` is the declared latency bound
    /// — and nothing narrows it further. The reported mapping is the identity
    /// (offset zero), so the error of that mapping is the unknown latency
    /// itself. Taking it uniform on `[0, D]` — the maximum-entropy statement
    /// of "somewhere in there" — its RMS about zero is `D/√3`, and that is
    /// the reported 1-σ.
    ///
    /// Note what is deliberately *not* done: the mean of that same
    /// distribution, `D/2`, is not applied as an offset. It would look like
    /// an estimate and be a fabrication.
    fn arrival_sigma(&self) -> f64 {
        self.declaration.latency_bound_secs.get() / 3.0_f64.sqrt()
    }
}

/// The [`ClockModel::confidence`] convention: `σ_ref / (σ_ref + σ)` with
/// `σ_ref` = [`CONFIDENCE_REFERENCE_SECS`].
///
/// **This is a stated convention, not a measured probability**, and it is
/// written down here rather than buried so that no reader mistakes it for
/// one. All it promises is what the field is for: strictly decreasing in σ,
/// `0.5` when σ is 5 ms, never `1` (no clock
/// is claimed perfect) and never `0`.
#[must_use]
pub fn confidence_from_sigma(sigma_secs: f64) -> Probability {
    let c = if sigma_secs.is_finite() && sigma_secs >= 0.0 {
        (CONFIDENCE_REFERENCE_SECS / (CONFIDENCE_REFERENCE_SECS + sigma_secs)).clamp(0.0, 1.0)
    } else {
        // A σ that is not a number is not a small σ: claim nothing.
        0.0
    };
    // Provably infallible: `c` is finite — `clamp` of a
    // finite value, or the literal `0.0` — and lies in `[0, 1]`, which is
    // exactly `Probability`'s admissible set.
    Probability::new(c).expect("clamped into [0, 1]")
}

// NatNet glue

/// The stamp evidence a decoded NatNet frame carries.
///
/// - NatNet ≥ 4.1 precision fields remain inspectable on the decoded frame.
///   They do **not** become tier 1: the protocol fields do not establish the
///   source/session origin mapping. An explicit caller mapping must set
///   `hardware_sync`.
/// - **Tier 2** when the server publishes a camera high-resolution clock: a
///   non-zero SERVERINFO frequency. Deliberately *not* conditioned on the
///   mid-exposure tick count being non-zero — zero is a legitimate tick count
///   at the start of a session, and treating it as "no clock" would
///   misclassify the first frame of every stream. A server that never
///   populates the field is instead caught where it belongs, by the
///   degeneracy detection in the fit
///   ([`Unestimable::ZeroSourceSpan`]: every sample at the same abscissa).
/// - **Tier 3** otherwise.
#[must_use]
pub fn natnet_stamp_evidence(_frame: &FrameOfData, high_res_clock_frequency: u64) -> StampEvidence {
    let period = (high_res_clock_frequency > 0).then(|| 1.0 / (high_res_clock_frequency as f64));
    StampEvidence {
        hardware_sync: false,
        source_clock_period_secs: period,
    }
}

/// The `(t_local_receive, t_source_stamp)` pair of one decoded NatNet frame,
/// or `None` when the server publishes no camera clock at all
/// (`high_res_clock_frequency == 0`).
///
/// The **source stamp** is the camera mid-exposure tick count divided by the
/// SERVERINFO high-resolution clock frequency — the camera's own clock, which
/// is independent of Motive's software timestamp. `local_receive` is the
/// session instant auga took delivery; it is a caller argument because this
/// module reads no clock.
///
/// A tick count of zero is passed through as the sample it is, for the reason
/// given in [`natnet_stamp_evidence`]: pre-filtering it would silently drop a
/// legitimate first frame, and would hide a never-populated field that the
/// fit reports honestly as [`Unestimable::ZeroSourceSpan`].
#[must_use]
pub fn natnet_delay_sample(
    frame: &FrameOfData,
    local_receive: Timestamp,
    high_res_clock_frequency: u64,
) -> Option<DelaySample> {
    if high_res_clock_frequency == 0 {
        return None;
    }
    let source_stamp_secs =
        (frame.timing.camera_mid_exposure as f64) / (high_res_clock_frequency as f64);
    Some(DelaySample {
        local_receive,
        source_stamp_secs,
    })
}

/// Converts a NatNet tick displacement, rather than an absolute counter, to
/// seconds. The integer subtraction is exact across the full `u64` range.
fn natnet_relative_secs(ticks: u64, reference_ticks: u64, frequency: u64) -> f64 {
    let delta_ticks = i128::from(ticks) - i128::from(reference_ticks);
    #[allow(clippy::cast_precision_loss)]
    let seconds = delta_ticks as f64 / frequency as f64;
    seconds
}

// Registry

/// Every source's clock estimator, reported together.
///
/// Keyed by the raw [`SourceId`] in a `BTreeMap`, so iteration — and
/// therefore every reported table, digest and session-event stream — is in
/// ascending source order regardless of insertion order.
#[derive(Debug, Default)]
pub struct ClockRegistry {
    estimators: BTreeMap<u32, ClockEstimator>,
}

impl ClockRegistry {
    /// An empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self {
            estimators: BTreeMap::new(),
        }
    }

    /// Registers (or replaces) the estimator for its source.
    pub fn insert(&mut self, estimator: ClockEstimator) {
        self.estimators.insert(estimator.source().get(), estimator);
    }

    /// The estimator for `source`, if registered.
    #[must_use]
    pub fn get(&self, source: SourceId) -> Option<&ClockEstimator> {
        self.estimators.get(&source.get())
    }

    /// The estimator for `source`, mutably.
    pub fn get_mut(&mut self, source: SourceId) -> Option<&mut ClockEstimator> {
        self.estimators.get_mut(&source.get())
    }

    /// How many sources are registered.
    #[must_use]
    pub fn len(&self) -> usize {
        self.estimators.len()
    }

    /// Whether no source is registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.estimators.is_empty()
    }

    /// **Every source's tier and clock model**, in ascending source order.
    #[must_use]
    pub fn reports(&self) -> Vec<SourceClockReport> {
        self.estimators
            .values()
            .map(ClockEstimator::report)
            .collect()
    }

    /// The reports as frozen [`SessionEvent::Clock`] events, in the same
    /// order — what the session records so replay uses the identical mapping.
    #[must_use]
    pub fn session_events(&self) -> Vec<SessionEvent> {
        self.reports()
            .iter()
            .map(SourceClockReport::session_event)
            .collect()
    }

    /// A 64-bit FNV-1a digest over the whole report table — the determinism
    /// pin. Covers, per source in ascending order: the source id, the
    /// tier number, the basis discriminant, the offset in nanoseconds, the
    /// drift in ppm, the confidence and the stamp σ. Any change to any of
    /// them moves the digest.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h = Fnv::new();
        for r in self.reports() {
            h.write_u32(r.source.get());
            h.write_u8(r.tier.number());
            h.write_u8(basis_tag(&r.basis));
            h.write_i64(r.model.offset.as_nanos());
            h.write_f64(r.model.drift_ppm);
            h.write_f64(r.model.confidence.get());
            h.write_f64(r.stamp_std_dev.get());
        }
        h.finish()
    }
}

/// Stable discriminant tag for the digest — deliberately explicit so that
/// reordering the enum cannot silently change a pinned hash.
const fn basis_tag(basis: &OffsetBasis) -> u8 {
    match basis {
        OffsetBasis::HardwareSync => 1,
        OffsetBasis::MinDelayEnvelope(_) => 2,
        OffsetBasis::FiducialAlignment(_) => 3,
        OffsetBasis::Unestimated(reason) => 16 + unestimable_tag(reason),
    }
}

/// Stable discriminant tag for [`Unestimable`]; see [`basis_tag`].
const fn unestimable_tag(reason: &Unestimable) -> u8 {
    match reason {
        Unestimable::NoSourceStamp => 0,
        Unestimable::DegenerateScatter => 1,
        Unestimable::InsufficientSamples { .. } => 2,
        Unestimable::ZeroSourceSpan => 3,
        Unestimable::NonFiniteStamp => 4,
        Unestimable::FiducialNotConverged(_) => 5,
        Unestimable::MappingOutOfRange => 6,
    }
}

// The envelope fit itself

/// One window point: source abscissa, delay, and the window position it came
/// from (oldest = 0).
#[derive(Debug, Clone, Copy)]
struct Point {
    x: f64,
    y: f64,
    idx: usize,
}

/// Fits the min-delay envelope of `samples`.
///
/// # Errors
///
/// [`Unestimable`] on every degenerate case — see [`ClockEstimator`].
fn fit_min_delay_envelope(samples: &[DelaySample]) -> Result<EnvelopeFit, Unestimable> {
    let n = samples.len();
    if n < MIN_ENVELOPE_SAMPLES {
        return Err(Unestimable::InsufficientSamples {
            have: n,
            need: MIN_ENVELOPE_SAMPLES,
        });
    }

    let mut points = Vec::with_capacity(n);
    let mut worst_delay = 0.0_f64;
    for (idx, s) in samples.iter().enumerate() {
        let x = s.source_stamp_secs;
        let y = s.delay_secs();
        if !x.is_finite() || !y.is_finite() {
            return Err(Unestimable::NonFiniteStamp);
        }
        worst_delay = worst_delay.max(y.abs());
        points.push(Point { x, y, idx });
    }

    // The degenerate case: the "source stamp" is the arrival
    // stamp, so the whole scatter sits on `d = 0` and fitting it would
    // regress arrival time against itself.
    if worst_delay <= DEGENERATE_DELAY_SECS {
        return Err(Unestimable::DegenerateScatter);
    }

    // Sorted by (x, y): ascending abscissa, and for equal abscissae the
    // lowest delay first. `total_cmp` is a total order on `f64`, so the sort
    // is deterministic (every value here is already known finite).
    points.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    let span = points[n - 1].x - points[0].x;
    if !span.is_finite() {
        return Err(Unestimable::MappingOutOfRange);
    }
    if span <= 0.0 {
        return Err(Unestimable::ZeroSourceSpan);
    }

    // The estimate is referenced to the newest sample's abscissa, but the
    // *choice of line* is the one optimal at the window centroid (see the
    // type docs): the two are the same line, read off at different points.
    let centroid = points.iter().map(|p| p.x).sum::<f64>() / (n as f64);
    if !centroid.is_finite() {
        return Err(Unestimable::MappingOutOfRange);
    }
    let reference = samples[n - 1].source_stamp_secs;

    let (value_at_centroid, drift, support) =
        envelope_line(&points, centroid).ok_or(Unestimable::ZeroSourceSpan)?;
    let min_delay_secs = value_at_centroid + drift * (reference - centroid);
    if !min_delay_secs.is_finite() || !drift.is_finite() {
        return Err(Unestimable::MappingOutOfRange);
    }

    // Leave-one-out sensitivity of the estimate to its own support pair.
    // Removing a support point can only let the envelope rise, so this is a
    // measured one-sided lever, not a symmetric error bar.
    let mut sensitivity = 0.0_f64;
    for dropped in support {
        let reduced: Vec<Point> = points
            .iter()
            .copied()
            .filter(|p| p.idx != dropped)
            .collect();
        if let Some((v, b, _)) = envelope_line(&reduced, centroid) {
            let refit = v + b * (reference - centroid);
            if !refit.is_finite() {
                return Err(Unestimable::MappingOutOfRange);
            }
            sensitivity = sensitivity.max((refit - min_delay_secs).abs());
        }
    }
    if !sensitivity.is_finite() {
        return Err(Unestimable::MappingOutOfRange);
    }

    Ok(EnvelopeFit {
        min_delay_secs,
        drift,
        reference_secs: reference,
        samples: n,
        support,
        support_sensitivity_secs: sensitivity,
        span_secs: span,
    })
}

/// The lower convex hull of `points` (already sorted by `(x, y)`), evaluated
/// at `at`: returns `(value, slope, support_indices)`.
///
/// Returns `None` when fewer than two distinct abscissae remain, i.e. when no
/// line is determined.
fn envelope_line(points: &[Point], at: f64) -> Option<(f64, f64, [usize; 2])> {
    let hull = lower_hull(points);
    if hull.len() < 2 {
        return None;
    }
    // The first edge whose right endpoint reaches `at`. When `at` lands
    // exactly on a hull vertex both adjacent edges give the same value and
    // the optimum is a flat interval in the slope; taking the edge on the
    // left is the documented deterministic tie-break.
    let edge = hull
        .windows(2)
        .find(|w| w.last().is_some_and(|r| at <= r.x))
        .or_else(|| hull.windows(2).next_back())?;
    let &[a, b] = edge else { return None };
    let slope = (b.y - a.y) / (b.x - a.x);
    if !slope.is_finite() {
        return None;
    }
    let value = a.y + slope * (at - a.x);
    value.is_finite().then_some((value, slope, [a.idx, b.idx]))
}

/// Monotone-chain lower convex hull of points sorted by `(x, y)`.
///
/// Points sharing an abscissa collapse to the lowest, which is the first of
/// them under that sort. A vertex is dropped when it lies on or above the
/// segment joining its neighbours (`cross <= 0`), so collinear runs keep only
/// their endpoints — which is what makes the constant-delay case fit exactly.
fn lower_hull(points: &[Point]) -> Vec<Point> {
    let mut hull: Vec<Point> = Vec::with_capacity(points.len());
    for &p in points {
        if hull.last().is_some_and(|last| last.x == p.x) {
            continue; // a higher point at an abscissa already taken
        }
        while hull.len() >= 2 {
            let a = hull[hull.len() - 2];
            let b = hull[hull.len() - 1];
            let cross = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
            if cross <= 0.0 {
                hull.pop();
            } else {
                break;
            }
        }
        hull.push(p);
    }
    hull
}

// Small helpers

/// Seconds → [`Duration`], rounding to the nearest nanosecond. Non-finite
/// input becomes [`Duration::ZERO`] rather than a saturated garbage span; the
/// callers here never produce one (the fit rejects non-finite stamps).
fn duration_from_secs(secs: f64) -> Duration {
    if !secs.is_finite() {
        return Duration::ZERO;
    }
    // Rust's float → int casts saturate rather than wrap or trap.
    #[allow(clippy::cast_possible_truncation)]
    let ns = (secs * 1e9).round() as i64;
    Duration::from_nanos(ns)
}

/// Evaluates the serialized source-domain affine model. The model's offset is
/// already the zero-reference intercept, so no hidden fit reference belongs in
/// this function.
fn affine_secs(source_secs: f64, model: &ClockModel) -> f64 {
    let drift = model.drift_ppm * 1e-6;
    source_secs.mul_add(1.0 + drift, model.offset.as_secs_f64())
}

/// Seconds → [`Duration`] with checked nearest-nanosecond conversion.
fn duration_from_secs_checked(secs: f64) -> Result<Duration, ClockError> {
    rounded_nanos_checked(secs).map(Duration::from_nanos)
}

/// Seconds → [`Timestamp`] with checked nearest-nanosecond conversion.
fn timestamp_from_secs_checked(secs: f64) -> Result<Timestamp, ClockError> {
    rounded_nanos_checked(secs).map(Timestamp::from_nanos)
}

/// Rounds ties away from zero and refuses values outside the signed `i64`
/// nanosecond range. Comparing against the exact `2^63` endpoint matters:
/// `i64::MAX as f64` rounds to that unrepresentable value.
fn rounded_nanos_checked(secs: f64) -> Result<i64, ClockError> {
    if !secs.is_finite() {
        return Err(ClockError::MappingOutOfRange("non-finite seconds"));
    }
    let nanos = secs * 1e9;
    if !nanos.is_finite() {
        return Err(ClockError::MappingOutOfRange(
            "nanosecond conversion overflow",
        ));
    }
    let rounded = nanos.round();
    const I64_MIN_NS: f64 = -9_223_372_036_854_775_808.0;
    const I64_LIMIT_NS: f64 = 9_223_372_036_854_775_808.0;
    if rounded < I64_MIN_NS || rounded >= I64_LIMIT_NS {
        return Err(ClockError::MappingOutOfRange("signed nanosecond range"));
    }
    #[allow(clippy::cast_possible_truncation)]
    Ok(rounded as i64)
}

/// Seconds → [`Timestamp`], same rounding and saturation as
/// [`duration_from_secs`].
fn timestamp_from_secs(secs: f64) -> Timestamp {
    Timestamp::from_nanos(duration_from_secs(secs).as_nanos())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn declaration() -> ClockDeclaration {
        // 1 µs PTP bound (a plausible LAN grandmaster), 50 ms latency bound.

        ClockDeclaration::new(1e-6, 50e-3).expect("positive finite")
    }

    fn source_clock_evidence() -> StampEvidence {
        StampEvidence {
            hardware_sync: false,
            source_clock_period_secs: Some(1e-6),
        }
    }

    /// `n` samples at `dt` spacing whose delay is exactly `delay`.
    fn constant_delay(n: usize, dt: f64, delay: f64) -> Vec<DelaySample> {
        (0..n)
            .map(|i| {
                let source = (i as f64) * dt;
                DelaySample {
                    local_receive: timestamp_from_secs(source + delay),
                    source_stamp_secs: source,
                }
            })
            .collect()
    }

    #[test]
    fn tier_is_decided_from_evidence_not_declared() {
        assert_eq!(
            StampEvidence {
                hardware_sync: true,
                source_clock_period_secs: Some(1e-6)
            }
            .tier(),
            ClockTier::HardwareSync
        );
        assert_eq!(source_clock_evidence().tier(), ClockTier::SourceClock);
        assert_eq!(StampEvidence::default().tier(), ClockTier::ArrivalOnly);
        // A present-but-zero period is not evidence of a clock.
        assert_eq!(
            StampEvidence {
                hardware_sync: false,
                source_clock_period_secs: Some(0.0)
            }
            .tier(),
            ClockTier::ArrivalOnly
        );
        assert_eq!(
            (1, 2, 3),
            (
                ClockTier::HardwareSync.number(),
                ClockTier::SourceClock.number(),
                ClockTier::ArrivalOnly.number()
            )
        );
    }

    #[test]
    fn non_finite_source_periods_do_not_establish_a_source_clock() {
        for period in [f64::INFINITY, f64::NAN] {
            assert_eq!(
                StampEvidence {
                    hardware_sync: false,
                    source_clock_period_secs: Some(period),
                }
                .tier(),
                ClockTier::ArrivalOnly,
                "period {period}"
            );
        }
    }

    #[test]
    fn envelope_ignores_arbitrary_upward_contamination() {
        // Truth: a constant 10 ms delay. Then 3 of every 4 samples are
        // delayed by a further 5 s — contamination far larger than the signal
        // and covering most of the window, the regime a mean or a median
        // both fail in.
        let mut samples = constant_delay(64, 10e-3, 10e-3);
        for (i, s) in samples.iter_mut().enumerate() {
            if i % 4 != 0 {
                s.local_receive = s.local_receive + Duration::from_secs(5);
            }
        }
        let fit = fit_min_delay_envelope(&samples).expect("fits");
        assert!(
            (fit.min_delay_secs - 10e-3).abs() < 1e-9,
            "envelope moved to {} s",
            fit.min_delay_secs
        );
        assert!(fit.drift.abs() < 1e-9, "spurious drift {}", fit.drift);
        // The comparison that makes this non-vacuous: the mean is nowhere
        // near, so an estimator that averaged would fail the assertion above.
        let mean = samples.iter().map(DelaySample::delay_secs).sum::<f64>() / 64.0;
        assert!(mean > 3.0, "mean delay is {mean} s");
    }

    #[test]
    fn envelope_recovers_a_drifting_source_clock() {
        // A source clock running 100 ppm slow: the delay ramps at 1e-4 s per
        // second of source time, on top of a 20 ms offset.
        let samples: Vec<DelaySample> = (0..200)
            .map(|i| {
                let source = (i as f64) * 10e-3;
                let delay = 20e-3 + 1e-4 * source;
                DelaySample {
                    local_receive: timestamp_from_secs(source + delay),
                    source_stamp_secs: source,
                }
            })
            .collect();
        let fit = fit_min_delay_envelope(&samples).expect("fits");
        assert!(
            (fit.drift * 1e6 - 100.0).abs() < 1.0,
            "drift {} ppm",
            fit.drift * 1e6
        );
        // The serialized model maps source seconds to session seconds, so its
        // drift keeps the fitted delay slope's sign.
        let est = {
            let mut e =
                ClockEstimator::new(SourceId::new(11), source_clock_evidence(), declaration())
                    .with_window(200)
                    .expect("non-zero window");
            for s in &samples {
                e.observe(*s);
            }
            e
        };
        assert!((est.report().model.drift_ppm - 100.0).abs() < 1.0);
        // Referenced to the newest sample's abscissa (t = 1.99 s).
        let expected = 20e-3 + 1e-4 * 1.99;
        assert!(
            (fit.min_delay_secs - expected).abs() < 1e-6,
            "min delay {} vs {expected}",
            fit.min_delay_secs
        );
    }

    #[test]
    fn affine_intercept_tracks_a_rebased_source_origin() {
        let mut est =
            ClockEstimator::new(SourceId::new(12), source_clock_evidence(), declaration());
        for i in 0..8_i64 {
            est.observe(DelaySample {
                local_receive: Timestamp::from_nanos(20_000_000_000 + i * 1_001_000_000),
                source_stamp_secs: 5_000.0 + i as f64,
            });
        }
        let report = est.report();
        assert_eq!(report.model.offset.as_nanos(), -4_985_000_000_000);
        assert!((report.model.drift_ppm - 1_000.0).abs() < 1e-6);
        for i in 0..8_i64 {
            let mapped = report
                .try_session_stamp(5_000.0 + i as f64)
                .expect("rebased source maps");
            assert_eq!(
                mapped,
                Timestamp::from_nanos(20_000_000_000 + i * 1_001_000_000)
            );
        }
    }

    #[test]
    fn affine_mapping_preserves_negative_drift() {
        let mut est =
            ClockEstimator::new(SourceId::new(13), source_clock_evidence(), declaration());
        for i in 0..8_i64 {
            let source = i as f64;
            let local = 20.0 + 0.999 * source;
            est.observe(DelaySample {
                local_receive: timestamp_from_secs(local),
                source_stamp_secs: source,
            });
        }
        let report = est.report();
        assert!((report.model.drift_ppm + 1_000.0).abs() < 1e-9);
        assert_eq!(
            report.try_session_stamp(7.0).expect("negative drift maps"),
            timestamp_from_secs_checked(26.993).expect("representable")
        );
    }

    #[test]
    fn source_clock_recovers_after_the_honest_insufficient_window() {
        let mut est =
            ClockEstimator::new(SourceId::new(14), source_clock_evidence(), declaration());
        for i in 0..(MIN_ENVELOPE_SAMPLES - 1) {
            est.observe(DelaySample {
                local_receive: timestamp_from_secs(i as f64 + 0.020),
                source_stamp_secs: i as f64,
            });
        }
        assert!(matches!(
            est.report().unestimable(),
            Some(Unestimable::InsufficientSamples { .. })
        ));
        est.observe(DelaySample {
            local_receive: timestamp_from_secs(7.0 + 0.020),
            source_stamp_secs: 7.0,
        });
        assert!(matches!(
            est.report().basis,
            OffsetBasis::MinDelayEnvelope(_)
        ));
    }

    #[test]
    fn degenerate_scatter_is_detected_and_reported() {
        // The failure this test guards against: the "source stamp" *is* the arrival
        // stamp, so a fit would regress arrival time against itself.
        let samples = constant_delay(32, 10e-3, 0.0);
        assert_eq!(
            fit_min_delay_envelope(&samples),
            Err(Unestimable::DegenerateScatter)
        );

        let mut est = ClockEstimator::new(SourceId::new(7), source_clock_evidence(), declaration());
        for s in samples {
            est.observe(s);
        }
        let report = est.report();
        // Reclassified to what it actually is, with no offset and the
        // inflated σ.
        assert_eq!(report.tier, ClockTier::ArrivalOnly);
        assert_eq!(report.unestimable(), Some(Unestimable::DegenerateScatter));
        assert_eq!(report.estimated_offset(), None);
        assert_eq!(report.model.offset, Duration::ZERO);
        assert!(report.stamp_std_dev.get() > 28e-3);
    }

    #[test]
    fn refusals_are_reported_not_papered_over() {
        assert_eq!(
            fit_min_delay_envelope(&constant_delay(3, 10e-3, 5e-3)),
            Err(Unestimable::InsufficientSamples {
                have: 3,
                need: MIN_ENVELOPE_SAMPLES
            })
        );
        // Every sample at the same source abscissa: no line is determined.
        let flat: Vec<DelaySample> = (0..16)
            .map(|i| DelaySample {
                local_receive: Timestamp::from_nanos(i * 1_000_000),
                source_stamp_secs: 1.0,
            })
            .collect();
        assert_eq!(
            fit_min_delay_envelope(&flat),
            Err(Unestimable::ZeroSourceSpan)
        );
        let mut bad = constant_delay(16, 10e-3, 5e-3);
        bad[4].source_stamp_secs = f64::NAN;
        assert_eq!(
            fit_min_delay_envelope(&bad),
            Err(Unestimable::NonFiniteStamp)
        );
    }

    #[test]
    fn support_sensitivity_grows_when_the_envelope_rests_on_one_sample() {
        // A window whose minimum is a single sample 2 ms below the rest: drop
        // it and the envelope jumps, which is exactly what σ must show.
        let mut samples = constant_delay(32, 10e-3, 10e-3);
        samples[16].local_receive = samples[16].local_receive - Duration::from_micros(2000);
        let fit = fit_min_delay_envelope(&samples).expect("fits");
        assert!(
            fit.support_sensitivity_secs > 1e-4,
            "sensitivity {} s",
            fit.support_sensitivity_secs
        );
        // A well-supported (collinear) window barely moves.
        let clean = fit_min_delay_envelope(&constant_delay(32, 10e-3, 10e-3)).expect("fits");
        assert!(
            clean.support_sensitivity_secs < 1e-9,
            "sensitivity {} s",
            clean.support_sensitivity_secs
        );
    }

    #[test]
    fn insufficient_samples_still_reports_an_inflated_sigma_and_no_offset() {
        let mut est = ClockEstimator::new(SourceId::new(2), source_clock_evidence(), declaration());
        est.observe(DelaySample {
            local_receive: Timestamp::from_nanos(30_000_000),
            source_stamp_secs: 0.0,
        });
        let r = est.report();
        assert_eq!(r.tier, ClockTier::SourceClock, "the channel is still there");
        assert_eq!(r.estimated_offset(), None);
        assert!(matches!(
            r.unestimable(),
            Some(Unestimable::InsufficientSamples { have: 1, .. })
        ));
        assert!((r.stamp_std_dev.get() - 50e-3 / 3.0_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn hardware_sync_reports_the_declared_sigma_and_never_zero() {
        let est = ClockEstimator::new(
            SourceId::new(3),
            StampEvidence {
                hardware_sync: true,
                source_clock_period_secs: Some(1e-6),
            },
            declaration(),
        );
        let r = est.report();
        assert_eq!(r.tier, ClockTier::HardwareSync);
        assert_eq!(r.basis, OffsetBasis::HardwareSync);
        // Tier 1 needs no estimation, but still forbids a perfect claim.
        assert_eq!(r.estimated_offset(), Some(Duration::ZERO));
        assert!((r.stamp_std_dev.get() - 1e-6).abs() < 1e-15);
        assert!(r.model.confidence.get() < 1.0);
    }

    #[test]
    fn invalid_fiducial_estimates_are_not_used_as_clock_models() {
        for estimate in [
            FiducialEstimate {
                offset_secs: f64::NAN,
                sigma_secs: 1e-3,
                observations: 8,
                reduced_chi_squared: 0.0,
                curvature: 1.0,
            },
            FiducialEstimate {
                offset_secs: f64::INFINITY,
                sigma_secs: 1e-3,
                observations: 8,
                reduced_chi_squared: 0.0,
                curvature: 1.0,
            },
            FiducialEstimate {
                offset_secs: f64::MAX,
                sigma_secs: 1e-3,
                observations: 8,
                reduced_chi_squared: 0.0,
                curvature: 1.0,
            },
            FiducialEstimate {
                offset_secs: 0.1,
                sigma_secs: f64::INFINITY,
                observations: 8,
                reduced_chi_squared: 0.0,
                curvature: 1.0,
            },
            FiducialEstimate {
                offset_secs: 0.1,
                sigma_secs: 0.0,
                observations: 8,
                reduced_chi_squared: 0.0,
                curvature: 1.0,
            },
            FiducialEstimate {
                offset_secs: 0.1,
                sigma_secs: -1e-3,
                observations: 8,
                reduced_chi_squared: 0.0,
                curvature: 1.0,
            },
        ] {
            let mut est =
                ClockEstimator::new(SourceId::new(99), StampEvidence::default(), declaration());
            est.set_fiducial(Ok(estimate));
            let report = est.report();
            assert_eq!(report.estimated_offset(), None);
            assert!(matches!(report.basis, OffsetBasis::Unestimated(_)));
            assert!(matches!(
                report.unestimable(),
                Some(Unestimable::FiducialNotConverged(
                    AlignmentFailure::InvalidEstimate
                ))
            ));
            let expected = declaration().latency_bound_secs.get() / 3.0_f64.sqrt();
            assert!((report.stamp_std_dev.get() - expected).abs() < f64::EPSILON);
        }
    }

    #[test]
    fn confidence_follows_the_documented_convention() {
        assert!((confidence_from_sigma(CONFIDENCE_REFERENCE_SECS).get() - 0.5).abs() < 1e-15);
        assert!(confidence_from_sigma(0.0).get() <= 1.0);
        assert!(confidence_from_sigma(f64::NAN).get() == 0.0);
        // Strictly decreasing in σ.
        assert!(confidence_from_sigma(1e-6).get() > confidence_from_sigma(1e-3).get());
        assert!(confidence_from_sigma(1e-3).get() > confidence_from_sigma(1.0).get());
    }

    #[test]
    fn the_window_is_bounded_and_evicts_oldest_first() {
        let mut est = ClockEstimator::new(SourceId::new(4), source_clock_evidence(), declaration())
            .with_window(16)
            .expect("non-zero window");
        for s in constant_delay(100, 10e-3, 7e-3) {
            est.observe(s);
        }
        assert_eq!(est.len(), 16);
        let fit = est.fit().expect("fits");
        assert_eq!(fit.samples, 16);
        // The newest sample is at source t = 99 · 10 ms.
        assert!((fit.reference_secs - 0.99).abs() < 1e-12);
        assert_eq!(
            ClockEstimator::new(SourceId::new(4), source_clock_evidence(), declaration())
                .with_window(0)
                .unwrap_err(),
            ClockError::EmptyWindow
        );
    }

    #[test]
    fn observation_never_grows_window_storage() {
        let mut default =
            ClockEstimator::new(SourceId::new(4), source_clock_evidence(), declaration());
        let default_capacity = default.samples.capacity();
        assert!(default_capacity >= default.window());
        for sample in constant_delay(10_000, 10e-3, 7e-3) {
            default.observe(sample);
            assert_eq!(default.samples.capacity(), default_capacity);
        }

        let mut est = ClockEstimator::new(SourceId::new(4), source_clock_evidence(), declaration())
            .with_window(16)
            .expect("non-zero window");
        let capacity = est.samples.capacity();
        assert!(capacity >= est.window());

        for sample in constant_delay(10_000, 10e-3, 7e-3) {
            est.observe(sample);
            assert_eq!(est.samples.capacity(), capacity);
        }
        assert_eq!(est.len(), est.window());
    }

    #[test]
    fn session_stamp_applies_offset_and_drift() {
        let mut est = ClockEstimator::new(SourceId::new(5), source_clock_evidence(), declaration());
        for s in constant_delay(32, 10e-3, 25e-3) {
            est.observe(s);
        }
        let r = est.report();
        // The fitted delay is +25 ms; the affine source-to-session intercept
        // carries the same sign.
        match r.basis {
            OffsetBasis::MinDelayEnvelope(fit) => {
                assert!((fit.min_delay_secs - 25e-3).abs() < 1e-12);
            }
            other => panic!("expected an envelope fit, got {other:?}"),
        }
        assert_eq!(r.model.offset, Duration::from_millis(25));
        // A source stamp of 0.500 s maps to session 0.525 s.
        assert_eq!(r.session_stamp(0.500), Timestamp::from_nanos(525_000_000));
        // And it is recorded into the session under the frozen event.
        match r.session_event() {
            SessionEvent::Clock { source, model } => {
                assert_eq!(source, SourceId::new(5));
                assert_eq!(model.offset, Duration::from_millis(25));
            }
            other => panic!("expected a clock event, got {other:?}"),
        }
    }

    #[test]
    fn affine_report_maps_source_domain_without_hidden_reference() {
        let mut est = ClockEstimator::new(SourceId::new(6), source_clock_evidence(), declaration());
        for i in 0..8_i64 {
            est.observe(DelaySample {
                local_receive: Timestamp::from_nanos(20_000_000_000 + i * 1_001_000_000),
                source_stamp_secs: i as f64,
            });
        }
        let report = est.report();
        assert_eq!(report.model.offset, Duration::from_secs(20));
        assert!((report.model.drift_ppm - 1_000.0).abs() < 1e-9);
        assert_eq!(
            report.session_stamp(0.0),
            Timestamp::from_nanos(20_000_000_000)
        );
        assert_eq!(
            report.session_stamp(7.0),
            Timestamp::from_nanos(27_007_000_000)
        );
    }

    #[test]
    fn checked_mapping_refuses_nonfinite_and_out_of_range_values() {
        let report = SourceClockReport {
            source: SourceId::new(6),
            tier: ClockTier::ArrivalOnly,
            basis: OffsetBasis::Unestimated(Unestimable::NoSourceStamp),
            stamp_std_dev: PositiveFinite::new(1e-3).expect("positive"),
            model: ClockModel {
                offset: Duration::ZERO,
                drift_ppm: 0.0,
                confidence: Probability::new(0.5).expect("probability"),
                updated: Timestamp::ORIGIN,
            },
        };
        assert_eq!(
            report.try_session_stamp(f64::NAN),
            Err(ClockError::Invalid(InvalidValue::NonFinite))
        );
        assert!(matches!(
            report.try_session_stamp(1.0e20),
            Err(ClockError::MappingOutOfRange(_))
        ));
        let mut nonfinite_model = report;
        nonfinite_model.model.drift_ppm = f64::INFINITY;
        assert!(matches!(
            nonfinite_model.try_session_stamp(1.0),
            Err(ClockError::MappingOutOfRange(_))
        ));
    }

    #[test]
    fn checked_nanosecond_conversion_rounds_ties_away_from_zero_and_checks_endpoints() {
        assert_eq!(
            timestamp_from_secs_checked(0.5e-9).expect("positive tie"),
            Timestamp::from_nanos(1)
        );
        assert_eq!(
            timestamp_from_secs_checked(-0.5e-9).expect("negative tie"),
            Timestamp::from_nanos(-1)
        );
        let valid_positive = f64::from_bits(0x4201_2e0b_e826_d694);
        let valid_negative = f64::from_bits(0xc201_2e0b_e826_d695);
        assert_eq!(
            timestamp_from_secs_checked(valid_positive).expect("positive endpoint below limit"),
            Timestamp::from_nanos(9_223_372_036_854_774_784)
        );
        assert_eq!(
            timestamp_from_secs_checked(valid_negative).expect("negative endpoint"),
            Timestamp::from_nanos(i64::MIN)
        );
        for outward in [
            f64::from_bits(0x4201_2e0b_e826_d695),
            f64::from_bits(0xc201_2e0b_e826_d696),
        ] {
            assert!(matches!(
                timestamp_from_secs_checked(outward),
                Err(ClockError::MappingOutOfRange(_))
            ));
        }
    }

    #[test]
    fn natnet_tick_differences_survive_large_absolute_counters() {
        const ORIGIN: u64 = 1_u64 << 53;
        let frequency = 1_000_000_000;
        let samples: Vec<_> = (0..MIN_ENVELOPE_SAMPLES)
            .map(|i| DelaySample {
                local_receive: Timestamp::from_nanos(10_000_000_000 + i as i64),
                source_stamp_secs: natnet_relative_secs(ORIGIN + i as u64, ORIGIN, frequency),
            })
            .collect();
        let fit = fit_min_delay_envelope(&samples).expect("consecutive ticks span the source");
        assert_eq!(fit.samples, MIN_ENVELOPE_SAMPLES);
        assert!(fit.span_secs > 0.0);
        assert!(fit.drift.abs() < 1e-6, "unexpected drift {}", fit.drift);
        assert!((fit.min_delay_secs - 10.0).abs() < 1e-9);
    }

    #[test]
    fn registry_iterates_in_source_order_regardless_of_insertion() {
        let mut a = ClockRegistry::new();
        for id in [9_u32, 2, 5] {
            a.insert(ClockEstimator::new(
                SourceId::new(id),
                source_clock_evidence(),
                declaration(),
            ));
        }
        let mut b = ClockRegistry::new();
        for id in [5_u32, 9, 2] {
            b.insert(ClockEstimator::new(
                SourceId::new(id),
                source_clock_evidence(),
                declaration(),
            ));
        }
        let ids: Vec<u32> = a.reports().iter().map(|r| r.source.get()).collect();
        assert_eq!(ids, vec![2, 5, 9]);
        assert_eq!(a.digest(), b.digest(), "insertion order must not reach it");
    }

    #[test]
    fn window_resize_keeps_exactly_the_newest_samples() {
        // 16 samples 10 ms apart in source time, 5 ms constant delay.
        let mut est = ClockEstimator::new(SourceId::new(1), source_clock_evidence(), declaration());
        for s in constant_delay(16, 10e-3, 5e-3) {
            est.observe(s);
        }
        // A window equal to the occupancy evicts nothing.
        let est = est.with_window(16).expect("non-zero window");
        assert_eq!((est.window(), est.len()), (16, 16));
        // Shrinking to 8 keeps the newest 8: source stamps 80 ms ..= 150 ms.
        let est = est.with_window(8).expect("non-zero window");
        assert_eq!((est.window(), est.len()), (8, 8));
        let fit = est.fit().expect("eight distinct source stamps");
        assert_eq!(fit.samples, 8);
        assert!(
            (fit.reference_secs - 0.150).abs() < 1e-12,
            "reference {}",
            fit.reference_secs
        );
        // Span of the retained stamps: 7 intervals of 10 ms.
        assert!(
            (fit.span_secs - 7.0 * 10e-3).abs() < 1e-12,
            "span {}",
            fit.span_secs
        );
        // Growing the window keeps every retained sample.
        let est = est.with_window(32).expect("non-zero window");
        assert_eq!((est.window(), est.len()), (32, 8));
    }

    #[test]
    fn set_evidence_reclassifies_and_is_empty_tracks_the_window() {
        let mut est =
            ClockEstimator::new(SourceId::new(1), StampEvidence::default(), declaration());
        assert!(est.is_empty());
        assert_eq!(est.len(), 0);
        for s in constant_delay(16, 10e-3, 25e-3) {
            est.observe(s);
        }
        assert!(!est.is_empty());
        assert_eq!(est.len(), 16);
        let before = est.report();
        assert_eq!(before.tier, ClockTier::ArrivalOnly);
        assert_eq!(
            before.basis,
            OffsetBasis::Unestimated(Unestimable::NoSourceStamp)
        );

        est.set_evidence(source_clock_evidence());
        assert_eq!(est.evidence(), source_clock_evidence());
        let after = est.report();
        assert_eq!(after.tier, ClockTier::SourceClock);
        assert!(
            matches!(after.basis, OffsetBasis::MinDelayEnvelope(_)),
            "basis {:?}",
            after.basis
        );
        // The constant 25 ms delay is the offset, to the nanosecond rounding
        // of the sample stamps.
        assert!(
            (after.model.offset.as_nanos() - 25_000_000).abs() <= 1,
            "offset {:?}",
            after.model.offset
        );
    }

    #[test]
    fn fiducial_offset_is_admitted_only_when_its_negation_is_a_duration() {
        // 2^63 ns expressed in seconds (the f64 nearest 9_223_372_036.854_775_808);
        // this f64 times 1e9 is exactly 2^63 again.
        let limit_secs = 2.0_f64.powi(63) / 1e9;
        assert_eq!(limit_secs * 1e9, 2.0_f64.powi(63));
        let estimate = |offset_secs| FiducialEstimate {
            offset_secs,
            sigma_secs: 1e-3,
            observations: 8,
            reduced_chi_squared: 0.5,
            curvature: 2e6,
        };

        // The reported offset is the negation: -2^63 ns = i64::MIN, which is
        // representable, so the estimate is accepted.
        let mut accepted =
            ClockEstimator::new(SourceId::new(1), StampEvidence::default(), declaration());
        accepted.set_fiducial(Ok(estimate(limit_secs)));
        let report = accepted.report();
        assert_eq!(
            report.basis,
            OffsetBasis::FiducialAlignment(estimate(limit_secs))
        );
        assert_eq!(report.model.offset, Duration::from_nanos(i64::MIN));

        // The negation of -2^63 ns is +2^63 ns, one past i64::MAX.
        let mut refused =
            ClockEstimator::new(SourceId::new(1), StampEvidence::default(), declaration());
        refused.set_fiducial(Ok(estimate(-limit_secs)));
        assert_eq!(
            refused.report().basis,
            OffsetBasis::Unestimated(Unestimable::FiducialNotConverged(
                AlignmentFailure::InvalidEstimate
            ))
        );
    }

    #[test]
    fn source_model_refuses_a_non_finite_span_or_sigma() {
        let mut est = ClockEstimator::new(SourceId::new(1), source_clock_evidence(), declaration());
        for s in constant_delay(8, 10e-3, 25e-3) {
            est.observe(s);
        }
        let valid = EnvelopeFit {
            min_delay_secs: 25e-3,
            drift: 0.0,
            reference_secs: 70e-3,
            samples: 8,
            support: [0, 7],
            support_sensitivity_secs: 0.0,
            span_secs: 70e-3,
        };
        assert_eq!(
            est.source_model(&valid),
            Ok((Duration::from_millis(25), 0.0))
        );
        for span_secs in [f64::INFINITY, f64::NAN] {
            let fit = EnvelopeFit { span_secs, ..valid };
            assert_eq!(
                est.source_model(&fit),
                Err(Unestimable::MappingOutOfRange),
                "span {span_secs}"
            );
        }
        // A finite sensitivity whose square overflows: σ is +∞.
        let fit = EnvelopeFit {
            support_sensitivity_secs: 1e200,
            ..valid
        };
        assert!(est.envelope_sigma(&fit).is_infinite());
        assert_eq!(est.source_model(&fit), Err(Unestimable::MappingOutOfRange));
    }

    #[test]
    fn natnet_tick_origin_is_restored_to_the_nearest_nanosecond() {
        // A 3 MHz camera clock whose first frame is at tick 2, i.e. 666.67 ns
        // after the source zero, received 25.000667 ms after the session
        // origin, then one frame per millisecond (3000 ticks) with the same
        // delay. Source zero therefore maps to 25_000_667 - 666.67 =
        // 25_000_000.33 ns, i.e. an offset of 25_000_000 ns.
        const FREQUENCY: u64 = 3_000_000;
        let server = natnet::SyntheticServer::new(natnet::Version::V4_1, FREQUENCY);
        let mut frame = server.frame(1, 0.0, &[]);
        let evidence = natnet_stamp_evidence(&frame, FREQUENCY);
        assert_eq!(evidence.tier(), ClockTier::SourceClock);
        let mut est = ClockEstimator::new(SourceId::new(1), evidence, declaration());
        for i in 0..16_u64 {
            frame.timing.camera_mid_exposure = 2 + 3_000 * i;
            let receive_ns = 25_000_667 + 1_000_000 * i64::try_from(i).expect("small");
            est.observe_natnet(&frame, Timestamp::from_nanos(receive_ns), FREQUENCY)
                .expect("non-zero clock frequency");
        }
        let report = est.report();
        assert!(
            matches!(report.basis, OffsetBasis::MinDelayEnvelope(_)),
            "basis {:?}",
            report.basis
        );
        assert_eq!(report.model.offset, Duration::from_nanos(25_000_000));
    }

    #[test]
    fn envelope_sigma_ignores_a_negative_tick_period() {
        let evidence = StampEvidence {
            hardware_sync: false,
            source_clock_period_secs: Some(-0.5),
        };
        let est = ClockEstimator::new(SourceId::new(1), evidence, declaration());
        let fit = EnvelopeFit {
            min_delay_secs: 25e-3,
            drift: 0.0,
            reference_secs: 70e-3,
            samples: 8,
            support: [0, 7],
            support_sensitivity_secs: 0.0,
            span_secs: 70e-3,
        };
        // No sensitivity and no admissible period: only the declared latency
        // RMS, D/√3 with D = 50 ms, remains.
        let latency_rms = 50e-3 / 3.0_f64.sqrt();
        let sigma = est.envelope_sigma(&fit);
        assert!(
            (sigma - latency_rms).abs() < 1e-15,
            "sigma {sigma} vs {latency_rms}"
        );
    }

    #[test]
    fn negative_sigma_claims_no_confidence() {
        // A negative σ is not a small σ; within (-σ_ref, 0) the formula alone
        // would claim confidence above 1.
        for sigma in [-1e-3, -4e-3] {
            assert_eq!(confidence_from_sigma(sigma).get(), 0.0, "sigma {sigma}");
        }
    }

    #[test]
    fn registry_accessors_see_registered_sources() {
        let mut registry = ClockRegistry::new();
        assert_eq!(registry.len(), 0);
        assert!(registry.is_empty());
        for id in [7_u32, 3] {
            registry.insert(ClockEstimator::new(
                SourceId::new(id),
                StampEvidence::default(),
                declaration(),
            ));
        }
        assert_eq!(registry.len(), 2);
        assert!(!registry.is_empty());
        assert_eq!(
            registry.get(SourceId::new(3)).map(ClockEstimator::source),
            Some(SourceId::new(3))
        );
        assert!(registry.get(SourceId::new(5)).is_none());
        registry
            .get_mut(SourceId::new(7))
            .expect("registered")
            .set_evidence(source_clock_evidence());
        assert_eq!(
            registry.get(SourceId::new(7)).map(ClockEstimator::evidence),
            Some(source_clock_evidence())
        );
        assert_eq!(
            registry.get(SourceId::new(3)).map(ClockEstimator::evidence),
            Some(StampEvidence::default())
        );
        assert!(registry.get_mut(SourceId::new(5)).is_none());
    }
}
