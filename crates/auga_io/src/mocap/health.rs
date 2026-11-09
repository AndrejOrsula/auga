//! Per-source and per-body tracking health from valid poses, residuals, frame
//! continuity and marker counts. Missing, zero and malformed readings remain
//! distinct. NatNet markers have no labels, so their positions are not read and
//! per-body marker counts are unavailable. Monitors require the mocap ingest
//! role, use caller time for staleness, sort bodies by ID, and enforce the body
//! limit.
//!
//! Reports are order-independent only for complete frames with one payload of
//! each kind and a shared stamp. Repeats, partial frames, late arrivals and
//! staleness can make state and digests arrival-order dependent. Replay sorts
//! by stamp while live grouping uses sequence numbers. Transitions use the
//! frame's minimum stamp; interval boundaries use first arrival. Repeated
//! payloads use the last marker data, while bodies count once per frame.

use std::collections::{BTreeMap, BTreeSet};

use auga_core::{
    BodyId, CapabilitySet, Duration, HealthState, IngestPath, Observation, Payload, SessionEvent,
    SourceDescriptor, SourceHealth, SourceId, Timestamp,
};

use crate::fnv::Fnv;

/// Default bound on how many distinct bodies one source's health table holds.
///
/// The table is bounded independently of input size. Exceeding the limit is
/// refused with [`HealthError::TooManyBodies`], never silently dropped.
pub const DEFAULT_BODY_LIMIT: usize = 256;

// Errors and policy

/// A health-monitoring failure.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum HealthError {
    /// The descriptor does not route to the mocap tracking path, so this
    /// monitor is the wrong instrument for it; the check reads capabilities,
    /// never a model name.
    #[error("source {source_id} is not a mocap tracking source: {reason}")]
    NotTracking {
        /// The offending source.
        source_id: u32,
        /// Why its capability set does not reach the tracking path.
        reason: String,
    },
    /// An observation from a different source was offered to this monitor.
    /// Folding it in would attribute one source's health to another.
    #[error("observation from source {found} offered to the monitor for source {expected}")]
    WrongSource {
        /// The source this monitor is for.
        expected: u32,
        /// The source the observation came from.
        found: u32,
    },
    /// No monitor is registered for the observation's source. A monitor is
    /// never created implicitly: it needs a declared policy and a checked
    /// descriptor, and inventing either would be a fabricated declaration.
    #[error("no health monitor registered for source {source_id}")]
    UnknownSource {
        /// The unregistered source.
        source_id: u32,
    },
    /// More distinct bodies appeared on one source than the declared table
    /// bound admits.
    #[error("more than {limit} distinct bodies on source {source_id}: the health table is bounded")]
    TooManyBodies {
        /// The source.
        source_id: u32,
        /// The declared limit.
        limit: usize,
    },
    /// A declared policy value is not usable.
    #[error("invalid health policy: {0}")]
    InvalidPolicy(&'static str),
    /// Scratch storage sized by the observation could not be reserved.
    ///
    /// An infallible input-sized allocation counts as a
    /// panic, so the per-observation scratch the monitor needs (the frame's
    /// marker labels, or the body IDs of a stale pose repeat) is reserved
    /// fallibly before anything is folded. The observation is refused whole
    /// and the monitor is left unchanged.
    #[error("cannot reserve scratch storage for {what} on source {source_id}")]
    AllocationFailed {
        /// The source.
        source_id: u32,
        /// What the storage was for.
        what: &'static str,
    },
}

/// Per-observation values [`MocapHealthMonitor::observe`] computes before it
/// mutates anything, so every fallible step precedes the first write.
#[derive(Debug, Clone, Copy)]
enum Prepared {
    /// A stale pose repeat: how many of its samples repeat a body.
    DuplicateBodies(u64),
    /// A markers payload: its distinct labels.
    DistinctLabels(usize),
    /// Nothing to prepare.
    Nothing,
}

/// Collects `items` into a sorted vector whose storage of exactly `len`
/// entries is reserved fallibly first; `None` when it cannot be reserved.
/// `len` is the caller's count of `items`, so the vector never reallocates.
fn sorted_scratch<T: Ord>(items: impl Iterator<Item = T>, len: usize) -> Option<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(len).ok()?;
    out.extend(items.take(len));
    out.sort_unstable();
    Some(out)
}

/// The number of distinct values in a sorted slice.
fn count_distinct_sorted<T: PartialEq>(sorted: &[T]) -> usize {
    match sorted.first() {
        None => 0,
        Some(_) => 1 + sorted.windows(2).filter(|w| w.first() != w.get(1)).count(),
    }
}

/// The thresholds a caller **declares** before health can be judged.
///
/// Deliberately has no `Default`: thresholds depend on marker geometry and
/// calibration, so callers must declare them explicitly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HealthPolicy {
    residual_spike_m: f64,
    degraded_gap_frames: u64,
    down_after: Duration,
    max_frame_interval: Duration,
}

impl HealthPolicy {
    /// Declares the health thresholds.
    ///
    /// - `residual_spike_m` — a reported `mean_marker_error` **strictly
    ///   greater** than this is a spike, metres.
    /// - `degraded_gap_frames` — a body whose current tracking gap reaches
    ///   this many pose frames degrades the source.
    /// - `down_after` — every evidence kind the source *claims* being this
    ///   stale, measured on the session timeline, puts the source
    ///   [`HealthState::Down`].
    /// - `max_frame_interval` — an inter-frame interval strictly greater than
    ///   this counts as a late frame.
    ///
    /// # Errors
    ///
    /// [`HealthError::InvalidPolicy`] for a non-finite or negative residual
    /// threshold, a zero gap threshold, or a non-positive duration.
    pub fn new(
        residual_spike_m: f64,
        degraded_gap_frames: u64,
        down_after: Duration,
        max_frame_interval: Duration,
    ) -> Result<Self, HealthError> {
        if !residual_spike_m.is_finite() || residual_spike_m < 0.0 {
            return Err(HealthError::InvalidPolicy(
                "residual spike threshold must be finite and non-negative",
            ));
        }
        if degraded_gap_frames == 0 {
            return Err(HealthError::InvalidPolicy(
                "gap threshold must be at least one frame",
            ));
        }
        if down_after.as_nanos() <= 0 {
            return Err(HealthError::InvalidPolicy(
                "down-after duration must be positive",
            ));
        }
        if max_frame_interval.as_nanos() <= 0 {
            return Err(HealthError::InvalidPolicy(
                "max frame interval must be positive",
            ));
        }
        Ok(Self {
            residual_spike_m,
            degraded_gap_frames,
            down_after,
            max_frame_interval,
        })
    }

    /// The declared residual spike threshold, metres.
    #[must_use]
    pub const fn residual_spike_m(&self) -> f64 {
        self.residual_spike_m
    }

    /// The declared degrading tracking-gap length, in pose frames.
    #[must_use]
    pub const fn degraded_gap_frames(&self) -> u64 {
        self.degraded_gap_frames
    }

    /// The declared staleness after which a source is reported down.
    #[must_use]
    pub const fn down_after(&self) -> Duration {
        self.down_after
    }

    /// The declared largest acceptable inter-frame interval.
    #[must_use]
    pub const fn max_frame_interval(&self) -> Duration {
        self.max_frame_interval
    }
}

// Tracking validity

/// Whether a body is currently delivering valid poses.
///
/// There is no third "unknown" arm: a body only enters the health table when
/// it first delivers a valid pose, so a body with no evidence has no row
/// rather than an `Unknown` row. That is the absent-vs-bad distinction
/// expressed in the type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackingValidity {
    /// The body delivered a valid pose in the latest pose frame.
    Valid {
        /// Session instant of that frame.
        stamp: Timestamp,
        /// Its per-source sequence number.
        seq: u64,
    },
    /// The body has been valid before but delivered no pose in the latest
    /// `frames` pose frames — occlusion or a dropped asset, honestly a gap. Never a stale repeat.
    Gap {
        /// Consecutive pose frames without a pose from this body.
        frames: u64,
        /// The instant the body was last valid.
        last_valid: Timestamp,
    },
}

impl TrackingValidity {
    /// Whether the body is valid right now.
    #[must_use]
    pub const fn is_valid(&self) -> bool {
        matches!(self, Self::Valid { .. })
    }

    /// The current gap length in pose frames (`0` while valid).
    #[must_use]
    pub const fn gap_frames(&self) -> u64 {
        match self {
            Self::Valid { .. } => 0,
            Self::Gap { frames, .. } => *frames,
        }
    }
}

// Residual

/// A tracker-reported pose residual: Motive's own
/// `mean_marker_error`, in metres.
///
/// This is the tracker's estimate of how well the observed markers fit the
/// rigid-body model. It is *not* recomputed here. Rotational residuals are
/// not derived from pose differences.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Residual {
    /// The tracker reported this value, metres. `Reported(0.0)` is a real
    /// reading and is deliberately distinct from [`Absent`](Self::Absent).
    Reported(f64),
    /// The tracker reported a value that is not a residual — negative or
    /// non-finite. Carried verbatim so the fault is visible; never clamped,
    /// never replaced with zero.
    Malformed(f64),
    /// Nothing has been reported, so there is no residual. Not zero.
    Absent,
}

impl Residual {
    /// Classifies a raw wire value.
    #[must_use]
    pub fn from_reported(value: f64) -> Self {
        if value.is_finite() && value >= 0.0 {
            Self::Reported(value)
        } else {
            Self::Malformed(value)
        }
    }

    /// The reported metres, or `None` when absent or malformed. A caller that
    /// wants a number has to acknowledge it may not exist.
    #[must_use]
    pub const fn metres(&self) -> Option<f64> {
        match self {
            Self::Reported(v) => Some(*v),
            Self::Malformed(_) | Self::Absent => None,
        }
    }

    /// Whether this reading exceeds `threshold` metres. A malformed or absent
    /// reading is **not** a spike — it is a different fault, counted
    /// separately.
    #[must_use]
    pub fn exceeds(&self, threshold: f64) -> bool {
        matches!(self.metres(), Some(v) if v > threshold)
    }

    /// The worse of two readings, for the "worst *reported* value" fold: the
    /// larger reported value wins, and a reported value beats absence.
    ///
    /// Malformed readings never become the maximum — a number that is not a
    /// residual cannot be the largest residual. They are counted separately
    /// ([`BodyHealth::malformed_residuals`]) so the fault stays visible, and
    /// a body whose every reading was malformed reports
    /// [`Absent`](Self::Absent) rather than a rank based on garbage.
    fn worse(self, other: Self) -> Self {
        match (self.metres(), other.metres()) {
            (Some(a), Some(b)) => Self::Reported(if a >= b { a } else { b }),
            (Some(_), None) => self,
            (None, Some(_)) => other,
            (None, None) => Self::Absent,
        }
    }
}

// Frame / drop / gap continuity

/// Frame continuity for one source.
///
/// Built from [`Observation::seq`] — the NatNet frame number, a per-source
/// counter — and [`Observation::stamp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FrameContinuity {
    /// Tracking observations folded in (payloads, not frames).
    pub observations: u64,
    /// Frames that advanced the stream: the first tracking observation and
    /// each later one whose frame number exceeds the highest seen so far. A
    /// frame number below the highest counts in
    /// [`out_of_order`](Self::out_of_order) and not here, even when it was
    /// never seen before: frames `10, 14, 12` count two frames, three
    /// dropped and one out of order.
    pub frames: u64,
    /// The first frame number seen, if any.
    pub first_seq: Option<u64>,
    /// The highest frame number seen, if any.
    pub last_seq: Option<u64>,
    /// Frame numbers skipped between consecutive frames that advanced the
    /// stream. A skipped number that arrives later stays counted here and
    /// also counts in [`out_of_order`](Self::out_of_order).
    pub dropped: u64,
    /// The largest single run of missing frame numbers.
    pub longest_drop_run: u64,
    /// Observations whose frame number is below the highest seen so far.
    pub out_of_order: u64,
    /// Additional observations carrying the highest frame number seen so far
    /// (a frame's second payload). An earlier frame number, seen before or
    /// not, counts in [`out_of_order`](Self::out_of_order) instead.
    pub repeated: u64,
    /// The largest interval between consecutive distinct frames; `None`
    /// until two frames have been seen.
    pub longest_interval: Option<Duration>,
    /// Intervals exceeding the declared [`HealthPolicy::max_frame_interval`].
    pub late_frames: u64,
    /// Payloads on this source that carry no tracking evidence at all
    /// (an image or depth buffer on a mocap source). Counted, not folded.
    pub foreign_payloads: u64,
    /// Rigid-body samples naming a body **another sample in the same frame
    /// already named**.
    ///
    /// One frame is one observation of a body, so the repeat does not count
    /// as a second pose frame — see [`BodyHealth::pose_frames`]. It is
    /// counted here rather than discarded silently, because it is evidence
    /// about the stream: repeated samples naming the same valid body in one
    /// frame collapse to one per-body frame tally and land here.
    ///
    /// The earlier sample may be in the same poses payload or in an earlier
    /// poses payload of the same open frame: a body named once by each of
    /// two poses payloads sharing a frame number counts one here and one
    /// pose frame. A poses payload that arrives after a later frame has
    /// opened is not folded into the body table, and only repeats within
    /// that one payload count here.
    pub duplicate_bodies: u64,
}

impl FrameContinuity {
    /// Whether any tracking frame has been seen at all. `false` means **no
    /// evidence**, which is never reported as healthy.
    #[must_use]
    pub const fn observed(&self) -> bool {
        self.frames > 0
    }

    /// Frames the source should have delivered between the first and last
    /// frame numbers seen, inclusive; `None` with fewer than two frames.
    #[must_use]
    pub fn expected_frames(&self) -> Option<u64> {
        match (self.first_seq, self.last_seq) {
            (Some(first), Some(last)) if self.frames >= 2 && last >= first => {
                last.checked_sub(first)?.checked_add(1)
            }
            _ => None,
        }
    }

    /// Dropped fraction of the expected frames; `None` with fewer than two
    /// frames — one frame establishes no continuity, and reporting `0.0`
    /// there would be a fabricated clean bill of health.
    #[must_use]
    pub fn drop_fraction(&self) -> Option<f64> {
        let expected = self.expected_frames()?;
        if expected == 0 {
            return None;
        }
        #[allow(clippy::cast_precision_loss)]
        Some(self.dropped as f64 / expected as f64)
    }

    /// The largest inter-frame interval; `None` with fewer than two frames.
    #[must_use]
    pub const fn longest_interval(&self) -> Option<Duration> {
        self.longest_interval
    }
}

// Marker count

/// Reconstructed marker-centroid counts.
///
/// Counts only. No marker position is read here, and none can become terrain
/// geometry; see [`contact`](crate::mocap::contact).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarkerCount {
    /// No marker payload of this kind has ever arrived. Distinct from a
    /// reported count of zero — the source said nothing, rather than said
    /// "none".
    NeverReported,
    /// Counts observed over the session.
    Reported {
        /// The count in the latest marker frame.
        latest: usize,
        /// The smallest count seen.
        min: usize,
        /// The largest count seen.
        max: usize,
        /// Marker frames folded in.
        frames: u64,
        /// Marker frames that carried zero markers of this kind — a real,
        /// reported emptiness.
        empty_frames: u64,
    },
}

impl MarkerCount {
    /// The latest count, or `None` when nothing has ever been reported.
    #[must_use]
    pub const fn latest(&self) -> Option<usize> {
        match self {
            Self::NeverReported => None,
            Self::Reported { latest, .. } => Some(*latest),
        }
    }

    fn fold(&mut self, count: usize, update_latest: bool) {
        match self {
            Self::NeverReported => {
                *self = Self::Reported {
                    latest: count,
                    min: count,
                    max: count,
                    frames: 1,
                    empty_frames: u64::from(count == 0),
                };
            }
            Self::Reported {
                latest,
                min,
                max,
                frames,
                empty_frames,
            } => {
                if update_latest {
                    *latest = count;
                }
                *min = (*min).min(count);
                *max = (*max).max(count);
                *frames = frames.saturating_add(1);
                if count == 0 {
                    *empty_frames = empty_frames.saturating_add(1);
                }
            }
        }
    }
}

/// The marker-count product, split by label.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MarkerHealth {
    /// Every marker centroid in a frame, labelled or not.
    pub total: MarkerCount,
    /// Markers carrying an adapter-assigned label.
    pub labelled: MarkerCount,
    /// Markers with no label.
    pub unlabelled: MarkerCount,
    /// Distinct labels in the latest marker frame; `None` when no marker
    /// frame has arrived.
    pub distinct_labels_latest: Option<usize>,
    /// Session instant of the latest marker frame.
    pub latest_stamp: Option<Timestamp>,
}

impl MarkerHealth {
    /// The value before any marker payload has arrived: every count
    /// [`MarkerCount::NeverReported`], not zero.
    pub const NONE: Self = Self {
        total: MarkerCount::NeverReported,
        labelled: MarkerCount::NeverReported,
        unlabelled: MarkerCount::NeverReported,
        distinct_labels_latest: None,
        latest_stamp: None,
    };

    /// Whether any marker payload has arrived.
    #[must_use]
    pub const fn observed(&self) -> bool {
        self.latest_stamp.is_some()
    }

    /// The **per-body** marker count, which this adapter cannot supply.
    #[must_use]
    pub const fn per_body(_body: BodyId) -> Option<usize> {
        None
    }
}

impl Default for MarkerHealth {
    fn default() -> Self {
        Self::NONE
    }
}

// The per-body row

/// One body's health row: tracking validity and residual, per body.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyHealth {
    /// The body this row is about.
    pub body: BodyId,
    /// Tracking validity, now.
    pub validity: TrackingValidity,
    /// Pose frames observed since this body was first seen. Frames before
    /// that are not counted against it — the body was not absent, it was
    /// unknown.
    pub pose_frames: u64,
    /// Pose frames in which this body delivered a valid pose.
    pub valid_frames: u64,
    /// Pose frames in which it did not, since it was first seen.
    pub gap_frames: u64,
    /// The longest run of consecutive missing pose frames.
    pub longest_gap_frames: u64,
    /// Residual, latest reading.
    pub residual: Residual,
    /// Residual, worst reported reading of the session.
    pub max_residual: Residual,
    /// Readings exceeding the declared spike threshold.
    pub residual_spikes: u64,
    /// Readings that were not residuals at all (negative or non-finite).
    pub malformed_residuals: u64,
    /// Session instant this body was first seen valid.
    pub first_valid: Timestamp,
    /// Session instant this body was last seen valid.
    pub last_valid: Timestamp,
}

impl BodyHealth {
    /// Fraction of the pose frames since first sight in which this body was
    /// valid; `None` when no pose frame has been folded in (no evidence, not
    /// 0 %).
    #[must_use]
    pub fn valid_fraction(&self) -> Option<f64> {
        if self.pose_frames == 0 {
            return None;
        }
        #[allow(clippy::cast_precision_loss)]
        Some(self.valid_frames as f64 / self.pose_frames as f64)
    }
}

// The report

/// Why a source is not `Ok`, using frame-scoped facts and query-time staleness.
///
/// Frame flags describe the latest frame, while `pose_evidence_stale` and
/// `marker_evidence_stale` are evaluated at the report's evaluation instant:
/// the instant the latest observation was judged at for
/// [`MocapHealthMonitor::report`], the clamped query instant for
/// [`MocapHealthMonitor::report_at`]. Neither
/// describes session history: the counters in [`FrameContinuity`] and
/// [`BodyHealth`] are cumulative. A source that dropped frames an hour ago and
/// has been clean since is `Ok` with a non-zero [`FrameContinuity::dropped`],
/// which is the honest reading of both facts.
///
/// Frame flags describe the latest **frame**, not the latest payload, and the
/// distinction is load-bearing rather than cosmetic. A flag raised by any payload of a frame
/// therefore stays raised for the rest of that frame and is cleared only when
/// the frame number advances — including
/// [`foreign_payload`](Self::foreign_payload): a payload that is not tracking
/// evidence names a frame like any other payload, and its flag belongs to
/// *that* frame whether it arrives before or after the frame's tracking
/// payloads. What it does not do is make the frame count as observed —
/// [`FrameContinuity::frames`] counts frames tracking evidence arrived for.
///
/// That is what makes the flags a property of the frame's whole content rather
/// than of whichever payload happened to arrive last, **under the precondition
/// the [module documentation](self) states**: at most one payload of each
/// tracking kind per frame, all carrying the frame's stamp.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HealthReasons {
    /// No tracking frame has been seen at all.
    pub no_evidence: bool,
    /// The latest frame step skipped frame numbers.
    pub frame_drops: bool,
    /// The latest interval exceeded the declared bound.
    pub late_frame: bool,
    /// An observation in the latest frame had a frame number that went
    /// backwards.
    pub out_of_order: bool,
    /// Some body's current tracking gap reached the declared bound.
    pub tracking_gap: bool,
    /// Some body's latest residual exceeded the declared spike threshold.
    pub residual_spike: bool,
    /// Some body's latest residual was not a residual.
    pub malformed_residual: bool,
    /// The source claims a pose role and has delivered no valid pose for
    /// longer than the declared staleness.
    pub pose_evidence_stale: bool,
    /// The source claims a marker role and has delivered no marker frame for
    /// longer than the declared staleness.
    pub marker_evidence_stale: bool,
    /// A payload carrying no tracking evidence arrived in the latest frame.
    /// It names that frame by its own [`seq`](Observation::seq) — arriving
    /// before the frame's tracking payloads sets the flag for the frame it
    /// names, not for the one it interrupted — but it never counts as a frame,
    /// so the flag clears when the next frame number arrives.
    pub foreign_payload: bool,
}

impl HealthReasons {
    /// Whether any reason is set.
    #[must_use]
    pub const fn any(&self) -> bool {
        self.no_evidence
            || self.frame_drops
            || self.late_frame
            || self.out_of_order
            || self.tracking_gap
            || self.residual_spike
            || self.malformed_residual
            || self.pose_evidence_stale
            || self.marker_evidence_stale
            || self.foreign_payload
    }

    fn digest_into(&self, h: &mut Fnv) {
        for flag in [
            self.no_evidence,
            self.frame_drops,
            self.late_frame,
            self.out_of_order,
            self.tracking_gap,
            self.residual_spike,
            self.malformed_residual,
            self.pose_evidence_stale,
            self.marker_evidence_stale,
            self.foreign_payload,
        ] {
            h.write_bool(flag);
        }
    }
}

/// One source's complete mocap health: all four products.
#[derive(Debug, Clone, PartialEq)]
pub struct SourceMocapHealth {
    /// The source this report is about.
    pub source: SourceId,
    /// The roles the source claims — what its silence is judged against.
    /// No device identity appears here.
    pub capabilities: CapabilitySet,
    /// Frame continuity.
    pub continuity: FrameContinuity,
    /// Marker count.
    pub markers: MarkerHealth,
    /// Tracking validity and residual, one row per body, in ascending [`BodyId`] order.
    /// A body never seen has **no row**.
    pub bodies: Vec<BodyHealth>,
    /// The frozen core health currency, with the instant the state was
    /// entered. In the observation-driven [`MocapHealthMonitor::report`],
    /// this is `None` before the first observation: there is no session
    /// instant to name, and inventing one would be a wall-clock read.
    /// [`MocapHealthMonitor::report_at`] always evaluates a state, at its
    /// caller-supplied instant raised to no earlier than the latest
    /// observation stamp. A state it finds unchanged keeps the
    /// observation-driven `since`; a state that silence changed is stamped
    /// with the instant the staleness threshold was crossed, derived from the
    /// last observations and not from the query instant, so every query
    /// within one continuous silence names the same `since`. A monitor with
    /// no observations reports `Down` there because it has no evidence, and
    /// its `since` is the query instant: with nothing observed there is no
    /// earlier instant to name.
    ///
    /// **A roll-up, not a substitute for the products above.** It answers one
    /// question — does any latest-frame reason or query-time staleness meet a
    /// declared [`HealthPolicy`] threshold — so a fault the policy declares no
    /// threshold for leaves it `Ok`. A source that claims
    /// [`Capability::Markers`](auga_core::Capability::Markers) and reports an
    /// *empty* marker frame forever is the standing example: the emptiness is
    /// fully visible in [`markers`](Self::markers) as
    /// `Reported { latest: 0, empty_frames: n }`, which is distinct from
    /// `NeverReported`, but no policy threshold turns "reconstructing nothing"
    /// into `Degraded`, so the state stays `Ok`. Inventing one here would mean
    /// inventing a deployment value nobody declared; a reader that cares must
    /// read the marker count, and `HealthPolicy` is where such a threshold would be
    /// declared if a deployment wanted it.
    pub state: Option<SourceHealth>,
    /// Why the state is what it is at the report's evaluation instant — see
    /// [`HealthReasons`] for the frame-scoped and query-time fields it combines.
    pub reasons: HealthReasons,
}

impl SourceMocapHealth {
    /// The row for `body`, or `None` if that body has never been seen valid.
    #[must_use]
    pub fn body(&self, body: BodyId) -> Option<&BodyHealth> {
        self.bodies.iter().find(|b| b.body == body)
    }

    /// The worst reported residual across every body; [`Residual::Absent`]
    /// when no body has reported one.
    #[must_use]
    pub fn worst_residual(&self) -> Residual {
        self.bodies
            .iter()
            .fold(Residual::Absent, |acc, b| acc.worse(b.max_residual))
    }

    /// Bodies currently in a tracking gap, in ascending id order.
    #[must_use]
    pub fn bodies_in_gap(&self) -> Vec<BodyId> {
        self.bodies
            .iter()
            .filter(|b| !b.validity.is_valid())
            .map(|b| b.body)
            .collect()
    }

    fn digest_into(&self, h: &mut Fnv) {
        h.write_u32(self.source.get());
        h.write_u32(u32::from(capability_bits(self.capabilities)));
        let c = &self.continuity;
        h.write_u64(c.observations);
        h.write_u64(c.frames);
        h.write_u64(c.first_seq.unwrap_or(u64::MAX));
        h.write_u64(c.last_seq.unwrap_or(u64::MAX));
        h.write_u64(c.dropped);
        h.write_u64(c.longest_drop_run);
        h.write_u64(c.out_of_order);
        h.write_u64(c.repeated);
        h.write_i64(c.longest_interval.map_or(i64::MIN, Duration::as_nanos));
        h.write_u64(c.late_frames);
        h.write_u64(c.foreign_payloads);
        h.write_u64(c.duplicate_bodies);
        for count in [
            self.markers.total,
            self.markers.labelled,
            self.markers.unlabelled,
        ] {
            marker_count_digest(&mut *h, count);
        }
        h.write_usize(self.markers.distinct_labels_latest.unwrap_or(usize::MAX));
        h.write_i64(
            self.markers
                .latest_stamp
                .map_or(i64::MIN, Timestamp::as_nanos),
        );
        h.write_usize(self.bodies.len());
        for b in &self.bodies {
            h.write_u32(b.body.get());
            match b.validity {
                TrackingValidity::Valid { stamp, seq } => {
                    h.write_u8(1);
                    h.write_i64(stamp.as_nanos());
                    h.write_u64(seq);
                }
                TrackingValidity::Gap { frames, last_valid } => {
                    h.write_u8(2);
                    h.write_u64(frames);
                    h.write_i64(last_valid.as_nanos());
                }
            }
            h.write_u64(b.pose_frames);
            h.write_u64(b.valid_frames);
            h.write_u64(b.gap_frames);
            h.write_u64(b.longest_gap_frames);
            residual_digest(&mut *h, b.residual);
            residual_digest(&mut *h, b.max_residual);
            h.write_u64(b.residual_spikes);
            h.write_u64(b.malformed_residuals);
            h.write_i64(b.first_valid.as_nanos());
            h.write_i64(b.last_valid.as_nanos());
        }
        match self.state {
            None => h.write_u8(0),
            Some(SourceHealth { state, since }) => {
                h.write_u8(match state {
                    HealthState::Ok => 1,
                    HealthState::Degraded => 2,
                    HealthState::Down => 3,
                });
                h.write_i64(since.as_nanos());
            }
        }
        self.reasons.digest_into(h);
    }
}

/// Stable discriminant + payload for a [`Residual`] in a digest. Deliberately
/// explicit so reordering the enum cannot silently move a pinned hash.
fn residual_digest(h: &mut Fnv, r: Residual) {
    match r {
        Residual::Reported(v) => {
            h.write_u8(1);
            h.write_f64(v);
        }
        Residual::Malformed(v) => {
            h.write_u8(2);
            // A malformed reading may be NaN; hash its bits, not its value.
            h.write_bytes(&v.to_bits().to_le_bytes());
        }
        Residual::Absent => h.write_u8(3),
    }
}

/// Stable discriminant + payload for a [`MarkerCount`] in a digest.
fn marker_count_digest(h: &mut Fnv, c: MarkerCount) {
    match c {
        MarkerCount::NeverReported => h.write_u8(0),
        MarkerCount::Reported {
            latest,
            min,
            max,
            frames,
            empty_frames,
        } => {
            h.write_u8(1);
            h.write_usize(latest);
            h.write_usize(min);
            h.write_usize(max);
            h.write_u64(frames);
            h.write_u64(empty_frames);
        }
    }
}

/// The capability set as a stable bitmask for the digest. Built from the
/// public iterator rather than the private representation, with an explicit
/// per-role bit so that adding a `Capability` variant cannot renumber the
/// existing ones.
fn capability_bits(set: CapabilitySet) -> u16 {
    use auga_core::Capability as C;
    let mut bits = 0_u16;
    for c in set.iter() {
        bits |= match c {
            C::OpticalTracking => 1 << 0,
            C::Pose => 1 << 1,
            C::Markers => 1 << 2,
            C::SceneMono => 1 << 3,
            C::SceneRgb => 1 << 4,
            C::MetricDepth => 1 << 5,
            C::ReferenceVideo => 1 << 6,
            C::HardwareTimestamps => 1 << 7,
            C::Sync => 1 << 8,
            // `Capability` is `#[non_exhaustive]`: an unknown future role
            // gets its own bit rather than silently colliding with a known
            // one, so the digest still changes when it appears.
            _ => 1 << 15,
        };
    }
    bits
}

// The monitor

/// Per-body accumulator; the monitor's private state behind [`BodyHealth`].
#[derive(Debug, Clone, Copy)]
struct BodyAccum {
    validity: TrackingValidity,
    pose_frames: u64,
    valid_frames: u64,
    gap_frames: u64,
    longest_gap_frames: u64,
    residual: Residual,
    max_residual: Residual,
    residual_spikes: u64,
    malformed_residuals: u64,
    first_valid: Timestamp,
    last_valid: Timestamp,
    /// The frame number of the latest folded poses payload that named this
    /// body. A folded poses payload names a frame no earlier than the held
    /// pose frame (`MocapHealthMonitor::pose_seq`), so a sample whose frame
    /// number equals this one names a body the **same open frame** already
    /// named — earlier in the same payload or in an earlier poses payload of
    /// that frame — and is a duplicate, not a second pose frame.
    named_seq: Option<u64>,
}

/// One mocap source's health monitor: a bounded, deterministic fold over its
/// raw observation stream.
///
/// ```
/// use auga_core::{
///     Capability, CapabilitySet, DeviceProvenance, Duration, Observation, Payload, SourceDescriptor,
///     SourceId, Timestamp,
/// };
/// use auga_io::mocap::health::{HealthPolicy, MarkerCount, MocapHealthMonitor};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let descriptor = SourceDescriptor {
///     source: SourceId::new(1),
///     provenance: DeviceProvenance::default(),
///     capabilities: CapabilitySet::from_slice(&[Capability::OpticalTracking, Capability::Pose]),
///     nominal_rate_hz: None,
///     calibration: None,
///     shutter: None,
/// };
/// let policy = HealthPolicy::new(
///     5e-3,                              // 5 mm residual spike
///     2,                                 // two missed pose frames degrade
///     Duration::from_nanos(500_000_000), // half a second stale is down
///     Duration::from_nanos(25_000_000),  // 25 ms between frames is late
/// )?;
/// let mut monitor = MocapHealthMonitor::new(&descriptor, policy)?;
///
/// monitor.observe(&Observation {
///     source: SourceId::new(1),
///     seq: 1,
///     stamp: Timestamp::ORIGIN,
///     payload: Payload::Poses(Vec::new()),
/// })?;
///
/// let report = monitor.report();
/// assert_eq!(report.continuity.frames, 1);
/// // One frame establishes no continuity: absent, not a healthy zero.
/// assert_eq!(report.continuity.drop_fraction(), None);
/// // No marker payload ever arrived — distinct from "reported zero markers".
/// assert_eq!(report.markers.total, MarkerCount::NeverReported);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct MocapHealthMonitor {
    source: SourceId,
    capabilities: CapabilitySet,
    policy: HealthPolicy,
    body_limit: usize,
    continuity: FrameContinuity,
    markers: MarkerHealth,
    bodies: BTreeMap<u32, BodyAccum>,
    pose_frames: u64,
    latest_stamp: Option<Timestamp>,
    /// The stamp of the **first-arriving** payload of the latest *tracking*
    /// frame, which is what the interval to the next frame is measured from.
    ///
    /// Deliberately not the same quantity as `frame_stamp`, and the asymmetry
    /// is real: `frame_stamp` is the frame's **minimum**, this is whichever
    /// payload of the frame arrived first. When the payloads of one frame
    /// disagree about the instant, `longest_interval`, `late_frames` and
    /// `reasons.late_frame` therefore depend on arrival order — and since
    /// `late_frame` is a *reason*, so do the rolled-up state and
    /// `SourceHealth::since`. That is escape 2 of the three the module docs
    /// enumerate, and it is exactly why the order-independence property is
    /// stated for payloads that **share** the frame's stamp, as the payloads
    /// decoded from one NatNet datagram do. Pinned as a divergence by
    /// `the_frames_instant_is_the_earliest_of_its_payloads_not_the_latest` and
    /// by `the_interval_into_a_frame_is_measured_from_its_first_arriving_payload`
    /// — the latter over three frames, so that the first-arriving *mechanism*
    /// is pinned and not merely one of its consequences.
    last_frame_stamp: Option<Timestamp>,
    last_valid_pose: Option<Timestamp>,
    frame_facts: FrameFacts,
    /// The frame number currently open — the highest `seq` any payload of any
    /// kind has named. Distinct from `continuity.last_seq`, which is the
    /// highest frame number **tracking evidence** has named: a foreign payload
    /// names a frame without being evidence that the frame arrived, so it
    /// opens the frame here and is counted nowhere in `continuity` but
    /// `foreign_payloads`.
    frame_seq: Option<u64>,
    /// The frame number of the latest poses payload folded into the body
    /// table. A later poses payload naming this frame repeats it; once any
    /// later frame is open — even one a foreign payload opened — that repeat
    /// is stale and must not rewrite per-body state. See `observe`.
    pose_seq: Option<u64>,
    /// The instant the **current frame** carries: the earliest stamp among the
    /// payloads seen for the current frame number. A state transition is
    /// stamped with this rather than with the stamp of whichever payload
    /// happened to trip it, so `since` is a property of the frame.
    frame_stamp: Option<Timestamp>,
    /// The state as of the end of the **previous** frame — the baseline every
    /// re-evaluation inside the current frame compares against, so no
    /// transition can be latched from a half-seen frame. See `reevaluate`.
    committed_state: Option<SourceHealth>,
    state: Option<SourceHealth>,
    reasons: HealthReasons,
}

impl MocapHealthMonitor {
    /// A monitor for the source `descriptor` describes, judged against
    /// `policy`.
    ///
    /// The descriptor is read for two things and nothing else: the
    /// [`SourceId`] and the [`CapabilitySet`]. Its [`DeviceProvenance`] is not
    /// stored, so no camera model can reach a health value.
    ///
    /// # Errors
    ///
    /// [`HealthError::NotTracking`] when the descriptor's capability set does
    /// not route to [`IngestPath::MocapTracking`] — an empty set, a
    /// diagnostic-only set, a scene-geometry set, or the ambiguous
    /// tracking-plus-geometry set, which must be split into two sources.
    pub fn new(descriptor: &SourceDescriptor, policy: HealthPolicy) -> Result<Self, HealthError> {
        let source = descriptor.source;
        match descriptor.ingest_path() {
            Ok(IngestPath::MocapTracking) => {}
            Ok(other) => {
                return Err(HealthError::NotTracking {
                    source_id: source.get(),
                    reason: format!("its capabilities route to {other:?}"),
                });
            }
            Err(e) => {
                return Err(HealthError::NotTracking {
                    source_id: source.get(),
                    reason: e.to_string(),
                });
            }
        }
        Ok(Self {
            source,
            capabilities: descriptor.capabilities,
            policy,
            body_limit: DEFAULT_BODY_LIMIT,
            continuity: FrameContinuity::default(),
            markers: MarkerHealth::NONE,
            bodies: BTreeMap::new(),
            pose_frames: 0,
            latest_stamp: None,
            last_frame_stamp: None,
            last_valid_pose: None,
            frame_facts: FrameFacts::default(),
            frame_seq: None,
            pose_seq: None,
            frame_stamp: None,
            committed_state: None,
            state: None,
            reasons: HealthReasons::default(),
        })
    }

    /// The same monitor with a caller-chosen bound on the body table.
    ///
    /// # Errors
    ///
    /// [`HealthError::InvalidPolicy`] for a zero limit.
    pub fn with_body_limit(mut self, limit: usize) -> Result<Self, HealthError> {
        if limit == 0 {
            return Err(HealthError::InvalidPolicy(
                "body limit must be at least one",
            ));
        }
        self.body_limit = limit;
        Ok(self)
    }

    /// The source this monitor is for.
    #[must_use]
    pub const fn source(&self) -> SourceId {
        self.source
    }

    /// The roles the source claims.
    #[must_use]
    pub const fn capabilities(&self) -> CapabilitySet {
        self.capabilities
    }

    /// The declared policy.
    #[must_use]
    pub const fn policy(&self) -> HealthPolicy {
        self.policy
    }

    /// Folds one raw observation into the health state.
    ///
    /// # Errors
    ///
    /// [`HealthError::WrongSource`] when the observation is from another
    /// source; [`HealthError::TooManyBodies`] when the observation's new
    /// bodies would exceed the declared table bound;
    /// [`HealthError::AllocationFailed`] when the scratch storage the
    /// observation needs (one entry per marker label or per repeated body)
    /// cannot be reserved. None is swallowed: mis-attributed health and
    /// silently dropped bodies are both worse than a refusal.
    ///
    /// **Every refusal is all-or-nothing.** Every check that can fail runs
    /// before anything is mutated, so a refused observation leaves the monitor
    /// byte-identical to what it was: no half-folded frame, no counter
    /// advanced past evidence that was then rejected, no poisoned monitor for
    /// a caller that logs the error and carries on. The body bound is checked
    /// against *all* of the observation's distinct new bodies at once, so a
    /// frame that overflows the table is refused whole rather than folded up
    /// to the limit and then abandoned mid-way.
    pub fn observe(&mut self, obs: &Observation) -> Result<(), HealthError> {
        if obs.source != self.source {
            return Err(HealthError::WrongSource {
                expected: self.source.get(),
                found: obs.source.get(),
            });
        }
        // A tracking payload can report a frame older than the latest frame
        // that carried tracking evidence. Keep its continuity evidence, but
        // never let its old body readings rewrite the current per-body state.
        // A foreign payload may have opened a later frame without establishing
        // that an intervening tracking frame is closed.
        let closed_frame = matches!(self.continuity.last_seq, Some(last) if obs.seq < last);
        // A poses payload naming the pose frame the body table already holds
        // (or an earlier one) repeats it. While that frame is still the open
        // one, the repeat is a second payload of one kind in one frame —
        // escape 1 in the module docs, decided by the last arriving payload.
        // Once any later frame has opened, a foreign payload's included, the
        // held frame is over and its repeat carries only stale readings.
        let stale_poses = closed_frame
            || matches!(
                (self.pose_seq, self.frame_seq),
                (Some(held), Some(open)) if obs.seq <= held && obs.seq < open
            );
        // A foreign payload can open a later frame without advancing the
        // tracking continuity counter. A repeated pose for the held frame is
        // stale in that case, and its old stamp must not rewind the monitor's
        // time or re-evaluate today's verdict.
        let stale_pose_replay = stale_poses && !closed_frame;
        if let Payload::Poses(samples) = &obs.payload
            && !stale_poses
        {
            self.check_body_budget(samples)?;
        }
        // Per-observation scratch is reserved here, before anything is
        // mutated, so an allocation failure is refused like the checks above.
        let prepared = match &obs.payload {
            Payload::Poses(samples) if stale_poses => {
                Prepared::DuplicateBodies(self.duplicate_body_count(samples)?)
            }
            Payload::Markers(markers) => {
                Prepared::DistinctLabels(self.distinct_label_count(markers)?)
            }
            _ => Prepared::Nothing,
        };
        // A payload of an already-closed frame is judged at the monitor's
        // current instant: its older stamp never rewinds `latest_stamp`, so it
        // cannot make stored evidence look fresher than it is.
        let judged_at = match self.latest_stamp {
            Some(latest) if closed_frame && obs.stamp < latest => latest,
            _ => obs.stamp,
        };
        if !stale_pose_replay {
            self.latest_stamp = Some(judged_at);
        }

        // The frame a payload belongs to is the frame its own `seq` names,
        // whatever kind of payload it is. Crossing that boundary is the one
        // thing every payload does alike, so it happens here, before the kind
        // is looked at, and exactly once per frame.
        self.enter_frame(obs);

        match &obs.payload {
            Payload::Poses(samples) => {
                self.fold_frame(obs);
                if let Prepared::DuplicateBodies(duplicates) = prepared {
                    self.continuity.duplicate_bodies =
                        self.continuity.duplicate_bodies.saturating_add(duplicates);
                } else {
                    self.fold_poses(obs, samples);
                }
            }
            Payload::Markers(markers) => {
                self.fold_frame(obs);
                let distinct_labels = match prepared {
                    Prepared::DistinctLabels(count) => count,
                    // Unreachable: a markers payload always prepares its
                    // label count above. Kept total, never `expect`ed.
                    _ => 0,
                };
                self.fold_markers(obs, markers, distinct_labels, !closed_frame);
            }
            // `Payload` is `#[non_exhaustive]`. Anything that is not tracking
            // evidence is counted and flagged, never folded into a tracking
            // product — an image on a mocap source is a configuration fault,
            // not a frame. It named a frame, though, and `enter_frame` has
            // already opened that frame if it was new, so the fact lands in
            // the frame the payload itself names rather than in whichever one
            // happened to be open.
            _ => {
                self.continuity.foreign_payloads =
                    self.continuity.foreign_payloads.saturating_add(1);
                // `enter_frame` has opened the frame this payload names unless
                // the payload named one that has already closed, which only a
                // stream whose frame numbers go backwards can do. A fact never
                // lands in a frame it does not name: the payload stays in the
                // cumulative count and raises no flag on a frame it is not
                // about.
                if self.frame_seq == Some(obs.seq) {
                    self.frame_facts.foreign = true;
                }
            }
        }

        if !stale_pose_replay {
            // A transition is stamped with the frame's own instant. The
            // fallback to `judged_at` is unreachable: `enter_frame` ran above
            // for this payload, whatever its kind, and every arm of it leaves
            // `frame_stamp` set. It stays a total fallback rather than an
            // `expect`, because a panic on a library path is a defect whatever
            // its reachability argument; a mutation
            // replacing it with `expect` therefore survives by design.
            let transition_stamp = self.frame_stamp.unwrap_or(judged_at);
            self.reevaluate(judged_at, transition_stamp);
        }
        Ok(())
    }

    /// Folds a replayed [`SessionEvent`], ignoring clock updates.
    ///
    /// This is the record → replay entry point: the same fold consumes a live
    /// observation and a replayed one, so a health report recomputed from a
    /// replayed session is comparable to the live one by construction.
    ///
    /// # Errors
    ///
    /// As [`observe`](Self::observe).
    pub fn observe_event(&mut self, event: &SessionEvent) -> Result<(), HealthError> {
        match event {
            SessionEvent::Observation(obs) => self.observe(obs),
            // A clock-model update is not tracking evidence; it changes how
            // stamps are computed, which has already happened by the time an
            // observation reaches here.
            _ => Ok(()),
        }
    }

    /// The current report — all four products.
    #[must_use]
    pub fn report(&self) -> SourceMocapHealth {
        self.report_with_health(self.state, self.reasons)
    }

    fn report_with_health(
        &self,
        state: Option<SourceHealth>,
        reasons: HealthReasons,
    ) -> SourceMocapHealth {
        SourceMocapHealth {
            source: self.source,
            capabilities: self.capabilities,
            continuity: self.continuity,
            markers: self.markers,
            bodies: self
                .bodies
                .iter()
                .map(|(id, a)| BodyHealth {
                    body: BodyId::new(*id),
                    validity: a.validity,
                    pose_frames: a.pose_frames,
                    valid_frames: a.valid_frames,
                    gap_frames: a.gap_frames,
                    longest_gap_frames: a.longest_gap_frames,
                    residual: a.residual,
                    max_residual: a.max_residual,
                    residual_spikes: a.residual_spikes,
                    malformed_residuals: a.malformed_residuals,
                    first_valid: a.first_valid,
                    last_valid: a.last_valid,
                })
                .collect(),
            state,
            reasons,
        }
    }

    /// The report re-evaluated at caller-supplied session time.
    ///
    /// This observes silence without adding a pose or changing the monitor:
    /// stale evidence may change the returned health state, and nothing else
    /// does. The observation-driven [`report`](Self::report) and
    /// [`digest`](Self::digest) remain unchanged.
    ///
    /// - **Evaluation instant.** `now` is raised to the latest observation
    ///   stamp when it is earlier, so a query can never un-stale evidence the
    ///   monitor has already judged stale.
    /// - **`since`.** A state equal to the observation-driven one keeps that
    ///   state's `since`. A state silence changed is stamped with the instant
    ///   the threshold was crossed, computed from the last observations and
    ///   independent of `now`: each claimed evidence kind that is stale at the
    ///   evaluation instant and has a last stamp `L` (the last valid pose, the
    ///   last marker frame) crossed at `L + down_after`. `Down` is entered at
    ///   the latest such crossing (when the last claimed kind went stale),
    ///   `Degraded` at the earliest; neither is ever earlier than the latest
    ///   observation stamp, which is also the stamp of a change no such
    ///   crossing explains. Every query within one continuous silence
    ///   therefore names the same `since`.
    /// - **No observations.** The returned state is `Down`, because the
    ///   monitor has no evidence, and its `since` is `now`: with nothing
    ///   observed there is no earlier instant to name.
    #[must_use]
    pub fn report_at(&self, now: Timestamp) -> SourceMocapHealth {
        let now = self.latest_stamp.map_or(now, |latest| now.max(latest));
        let (verdict, reasons) = self.verdict_at(now);
        let entered = self.silence_entry(verdict, now);
        let state = latched(self.state, verdict, entered);
        self.report_with_health(Some(state), reasons)
    }

    /// The instant [`report_at`](Self::report_at) stamps a state change with:
    /// when the staleness threshold behind `verdict` was crossed, from the
    /// last observations alone. See `report_at` for the rule.
    fn silence_entry(&self, verdict: HealthState, now: Timestamp) -> Timestamp {
        let Some(latest) = self.latest_stamp else {
            // A fresh monitor: nothing observed, so no earlier instant exists.
            return now;
        };
        let mut earliest: Option<Timestamp> = None;
        let mut last: Option<Timestamp> = None;
        for (claimed, evidence) in [
            (self.claims_pose(), self.last_valid_pose),
            (self.claims_markers(), self.markers.latest_stamp),
        ] {
            let Some(evidence) = evidence.filter(|_| claimed) else {
                continue;
            };
            if !self.stale_at(Some(evidence), now) {
                continue;
            }
            // Exact for every stale kind: staleness means `now - L` reached
            // `down_after`, so `L + down_after <= now` whenever `now - L` did
            // not saturate, and a saturated `now - L` needs a negative `L`,
            // to which a positive `down_after` adds without overflow.
            // Saturating anyway keeps the arithmetic total.
            let crossing = Timestamp::from_nanos(
                evidence
                    .as_nanos()
                    .saturating_add(self.policy.down_after.as_nanos()),
            );
            earliest = Some(earliest.map_or(crossing, |t| t.min(crossing)));
            last = Some(last.map_or(crossing, |t| t.max(crossing)));
        }
        let crossing = match verdict {
            HealthState::Down => last,
            HealthState::Degraded => earliest,
            HealthState::Ok => None,
        };
        crossing.map_or(latest, |t| t.max(latest))
    }

    /// A 64-bit FNV-1a digest over the whole report — the determinism pin. Every product, every body row, the state and every reason
    /// flag contribute; any change to any of them moves the digest.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h = Fnv::new();
        self.report().digest_into(&mut h);
        h.finish()
    }

    // -- folding ---------------------------------------------------------

    /// Opens the frame this payload names, if it is not the open one already.
    ///
    /// **Every** payload comes through here — poses, markers, and anything
    /// that is not tracking evidence at all — because the frame a payload
    /// belongs to is decided by its [`seq`](Observation::seq) and by nothing
    /// else. The tracking-frame *accounting* is a separate question and stays
    /// in [`fold_frame`](Self::fold_frame): a foreign payload names a frame
    /// without being evidence that the frame arrived, so it never advances
    /// [`FrameContinuity::frames`], `dropped`, `late_frames` or `last_seq`.
    ///
    /// Splitting the two is what makes the boundary work happen **once per
    /// frame, at the frame's first payload of any kind**. Doing it in
    /// `fold_frame` instead left a foreign payload of frame *N* evaluated
    /// before frame *N*'s first tracking payload attributed to frame *N−1* —
    /// and then, at the boundary, committed into `committed_state` as though
    /// it were the previous frame's own verdict. That broke the baseline the
    /// whole frame-scoped state machine rests on: `reevaluate` compares
    /// against the verdict as of the end of the previous frame, which has to
    /// be a value no payload of the current frame has touched.
    ///
    /// A payload whose `seq` is *behind* the open frame does not reopen
    /// anything: the open frame keeps accumulating, and a tracking payload
    /// additionally records the reversal in
    /// [`FrameContinuity::out_of_order`].
    ///
    /// The two payload kinds are treated **asymmetrically** in that case, and
    /// the asymmetry is deliberate rather than overlooked. A *foreign* payload
    /// naming a closed frame raises no flag on the open one — `observe` guards
    /// its `frame_facts.foreign` with `frame_seq == Some(obs.seq)`, so a fact
    /// never lands in a frame the payload is not about. A *tracking* payload
    /// naming a closed frame does set [`HealthReasons::out_of_order`] on the
    /// open frame, because what it reports is not a property of the frame it
    /// names but of the **stream**: frame numbers went backwards, and that is a
    /// continuity fault of the source, which frame continuity exists to report rather
    /// than to absorb. Only a stream whose frame numbers go backwards can reach
    /// either case at all.
    ///
    /// Both halves are asserted rather than described.
    /// `a_foreign_payload_belongs_to_the_frame_its_seq_names_whenever_it_arrives`
    /// pins the foreign half — its last observation is a foreign payload naming
    /// a frame that has already closed, and it asserts that the open frame stays
    /// `Ok` with [`HealthReasons::foreign_payload`] clear. The tracking half is
    /// pinned by
    /// `a_frame_number_that_goes_backwards_degrades_the_open_frame_and_clears_with_it`,
    /// which asserts [`HealthReasons::out_of_order`] itself, the state it rolls
    /// up into, the instant that state is entered — the **open** frame's, not
    /// the backwards payload's — and that the flag clears with the frame while
    /// [`FrameContinuity::out_of_order`] goes on counting.
    fn enter_frame(&mut self, obs: &Observation) {
        match self.frame_seq {
            Some(open) if obs.seq <= open => {
                if obs.seq == open {
                    // Another payload of the open frame. The frame's instant
                    // is the *earliest* of its payloads', so it is a function
                    // of the frame's content rather than of arrival order. In
                    // this pipeline every payload of a frame carries the
                    // datagram's own stamp, so this is that stamp.
                    self.frame_stamp = Some(match self.frame_stamp {
                        Some(t) if t.as_nanos() <= obs.stamp.as_nanos() => t,
                        _ => obs.stamp,
                    });
                }
            }
            _ => {
                // The previous frame is complete: its verdict becomes the
                // baseline the new frame's re-evaluations compare against.
                // Committing here — and nowhere else — is what keeps the state
                // machine frame-scoped; see `reevaluate`.
                self.committed_state = self.state;
                // A new frame begins, so the "what just happened" facts start
                // over. Everything cumulative lives in `continuity` instead.
                self.frame_facts = FrameFacts::default();
                self.frame_stamp = Some(obs.stamp);
                self.frame_seq = Some(obs.seq);
            }
        }
    }

    /// The tracking-frame accounting for one poses or markers payload.
    ///
    /// [`enter_frame`](Self::enter_frame) has already decided which frame this
    /// payload belongs to; what is left is what only *tracking evidence* can
    /// say: that the frame arrived, how many frame numbers were skipped
    /// reaching it, and how long it took.
    fn fold_frame(&mut self, obs: &Observation) {
        self.continuity.observations = self.continuity.observations.saturating_add(1);
        match self.continuity.last_seq {
            None => {
                self.continuity.first_seq = Some(obs.seq);
                self.continuity.last_seq = Some(obs.seq);
                self.continuity.frames = 1;
                self.last_frame_stamp = Some(obs.stamp);
            }
            Some(last) if obs.seq > last => {
                let missing = obs.seq - last - 1;
                if missing > 0 {
                    self.continuity.dropped = self.continuity.dropped.saturating_add(missing);
                    self.continuity.longest_drop_run =
                        self.continuity.longest_drop_run.max(missing);
                    self.frame_facts.dropped = missing;
                }
                self.continuity.last_seq = Some(obs.seq);
                self.continuity.frames = self.continuity.frames.saturating_add(1);
                if let Some(previous) = self.last_frame_stamp {
                    let interval = Duration::from_nanos(
                        obs.stamp.as_nanos().saturating_sub(previous.as_nanos()),
                    );
                    self.continuity.longest_interval =
                        Some(match self.continuity.longest_interval {
                            Some(l) if l.as_nanos() >= interval.as_nanos() => l,
                            _ => interval,
                        });
                    if interval.as_nanos() > self.policy.max_frame_interval.as_nanos() {
                        self.continuity.late_frames = self.continuity.late_frames.saturating_add(1);
                        self.frame_facts.late = true;
                    }
                }
                self.last_frame_stamp = Some(obs.stamp);
            }
            Some(last) if obs.seq == last => {
                // Same frame as the last observation, and
                // the frame's facts keep accumulating rather than resetting —
                // which is half of what makes the reported state independent
                // of the order the payloads of one frame arrive in; the other
                // half is that no transition is latched from a half-seen
                // frame (`reevaluate`). The frame's own instant is settled in
                // `enter_frame`, which every payload passes through.

                self.continuity.repeated = self.continuity.repeated.saturating_add(1);
            }
            Some(_) => {
                self.continuity.out_of_order = self.continuity.out_of_order.saturating_add(1);
                self.frame_facts.out_of_order = true;
            }
        }
    }

    /// Whether the observation's **distinct new** bodies fit the declared
    /// bound — checked in full before anything is folded, so the refusal is
    /// all-or-nothing.
    ///
    /// Read-only by construction (`&self`), which is the mechanical guarantee
    /// that it cannot leave the monitor half-updated.
    fn check_body_budget(&self, samples: &[auga_core::RigidBodySample]) -> Result<(), HealthError> {
        let mut new = 0_usize;
        let mut seen = BTreeSet::new();
        for s in samples {
            let key = s.body.get();
            // Already tabled, or already counted earlier in this observation.
            if self.bodies.contains_key(&key) || !seen.insert(key) {
                continue;
            }
            new = new.saturating_add(1);
            if self.bodies.len().saturating_add(new) > self.body_limit {
                return Err(HealthError::TooManyBodies {
                    source_id: self.source.get(),
                    limit: self.body_limit,
                });
            }
        }
        Ok(())
    }

    fn fold_poses(&mut self, obs: &Observation, samples: &[auga_core::RigidBodySample]) {
        self.pose_seq = Some(match self.pose_seq {
            Some(held) if held >= obs.seq => held,
            _ => obs.seq,
        });
        self.pose_frames = self.pose_frames.saturating_add(1);
        // The bodies *this payload* names. The absence pass below charges a
        // gap to every other known body, which keeps escape 1 of the module
        // docs exactly as pinned: a body an earlier poses payload of this
        // frame named and this one omits is still charged a gap here.
        let mut seen = BTreeSet::new();

        // The bodies this payload delivered. `check_body_budget` has already
        // proved they fit, so nothing here can fail part-way.
        for s in samples {
            let key = s.body.get();
            seen.insert(key);
            let reading = Residual::from_reported(s.mean_marker_error);
            let accum = self.bodies.entry(key).or_insert(BodyAccum {
                validity: TrackingValidity::Valid {
                    stamp: s.stamp,
                    seq: obs.seq,
                },
                pose_frames: 0,
                valid_frames: 0,
                gap_frames: 0,
                longest_gap_frames: 0,
                residual: Residual::Absent,
                max_residual: Residual::Absent,
                residual_spikes: 0,
                malformed_residuals: 0,
                first_valid: s.stamp,
                last_valid: s.stamp,
                named_seq: None,
            });
            // One frame is one observation of a body, so a single frame can
            // name the same body twice — in one poses payload, or in two
            // poses payloads that share the open frame's number — and
            // counting that as two pose frames would inflate `pose_frames`,
            // the denominator of `valid_fraction`, overstating tracking quality.
            // The repeat is counted in `continuity.duplicate_bodies`
            // and contributes its residual evidence like any other reading;
            // only the per-frame tally is taken once.
            let repeat = accum.named_seq == Some(obs.seq);
            accum.named_seq = Some(obs.seq);
            if repeat {
                self.continuity.duplicate_bodies =
                    self.continuity.duplicate_bodies.saturating_add(1);
            } else {
                accum.pose_frames = accum.pose_frames.saturating_add(1);
                accum.valid_frames = accum.valid_frames.saturating_add(1);
            }
            accum.validity = TrackingValidity::Valid {
                stamp: s.stamp,
                seq: obs.seq,
            };
            accum.last_valid = s.stamp;
            accum.residual = reading;
            accum.max_residual = accum.max_residual.worse(reading);
            if reading.exceeds(self.policy.residual_spike_m) {
                accum.residual_spikes = accum.residual_spikes.saturating_add(1);
                self.frame_facts.residual_spike = true;
            }
            if matches!(reading, Residual::Malformed(_)) {
                accum.malformed_residuals = accum.malformed_residuals.saturating_add(1);
                self.frame_facts.malformed_residual = true;
            }
        }

        // Every body known but *absent* from this payload is in a gap. The
        // decoder omits tracking-invalid bodies, so absence here is
        // exactly "no valid pose this frame" — a gap, never a stale repeat.
        for (key, accum) in &mut self.bodies {
            if seen.contains(key) {
                continue;
            }
            accum.pose_frames = accum.pose_frames.saturating_add(1);
            accum.gap_frames = accum.gap_frames.saturating_add(1);
            let frames = accum.validity.gap_frames().saturating_add(1);
            accum.longest_gap_frames = accum.longest_gap_frames.max(frames);
            accum.validity = TrackingValidity::Gap {
                frames,
                last_valid: accum.last_valid,
            };
        }

        if !samples.is_empty() {
            self.last_valid_pose = Some(obs.stamp);
        }
    }

    /// How many samples of a stale pose repeat name a body an earlier sample
    /// of the same payload already named. Read-only; the scratch is reserved
    /// fallibly (one entry per sample).
    fn duplicate_body_count(
        &self,
        samples: &[auga_core::RigidBodySample],
    ) -> Result<u64, HealthError> {
        let ids = sorted_scratch(samples.iter().map(|s| s.body.get()), samples.len()).ok_or(
            HealthError::AllocationFailed {
                source_id: self.source.get(),
                what: "repeated pose bodies",
            },
        )?;
        let distinct = count_distinct_sorted(&ids);
        Ok(u64::try_from(ids.len().saturating_sub(distinct)).unwrap_or(u64::MAX))
    }

    /// Distinct labels in *this* frame only: a per-frame quantity, so no
    /// unbounded label set is retained. Read-only; the scratch is reserved
    /// fallibly (one entry per labelled marker).
    fn distinct_label_count(
        &self,
        markers: &[auga_core::MarkerSample],
    ) -> Result<usize, HealthError> {
        let labelled = markers.iter().filter(|m| m.label.is_some()).count();
        let labels = sorted_scratch(markers.iter().filter_map(|m| m.label), labelled).ok_or(
            HealthError::AllocationFailed {
                source_id: self.source.get(),
                what: "marker labels",
            },
        )?;
        Ok(count_distinct_sorted(&labels))
    }

    fn fold_markers(
        &mut self,
        obs: &Observation,
        markers: &[auga_core::MarkerSample],
        distinct_labels: usize,
        update_latest: bool,
    ) {
        let labelled = markers.iter().filter(|m| m.label.is_some()).count();
        let unlabelled = markers.len() - labelled;
        self.markers.total.fold(markers.len(), update_latest);
        self.markers.labelled.fold(labelled, update_latest);
        self.markers.unlabelled.fold(unlabelled, update_latest);
        if update_latest || self.markers.latest_stamp.is_none() {
            self.markers.distinct_labels_latest = Some(distinct_labels);
            self.markers.latest_stamp = Some(obs.stamp);
        }
    }

    /// Re-derives the reasons and the rolled-up state after one payload.
    ///
    /// **The state machine is frame-scoped, exactly like the facts it reads.**
    /// The verdict itself is recomputed from scratch every payload — it is a
    /// pure function of the frame's accumulated [`FrameFacts`], the body
    /// table, and the claimed capabilities — but the *transition* is latched
    /// against [`Self::committed_state`], the verdict as of the end of the
    /// **previous** frame, and never against the value latched by an earlier
    /// payload of the current one. A transition is stamped with
    /// [`Self::frame_stamp`], the frame's own instant, not with the stamp of
    /// whichever payload tripped it.
    ///
    /// That is what makes a completed frame order-independent **under the
    /// module's precondition** — every payload of the frame carrying the
    /// frame's own stamp — and it is not obtainable from order-independent
    /// facts alone. (Outside the precondition `now` is the arriving payload's
    /// stamp and staleness reads it, which is escape 3 of the three the module
    /// docs enumerate.) Suppose a source is
    /// already `Degraded` and stays `Degraded` through frame *N* because of a
    /// frame-scoped reason — a residual spike, say. `enter_frame` clears the
    /// frame's facts when the frame number advances, so at the *first* payload
    /// of frame *N* the frame-scoped reasons are momentarily clear. Latching
    /// against the running value, as an observation-scoped machine does, would
    /// drop the source to `Ok` and re-stamp `since` at *t(N)* if the markers
    /// payload came first, then re-raise `Degraded` with that new stamp — while
    /// a poses-first ordering of the very same frame would keep the original
    /// instant.
    ///
    /// Latching against the committed baseline removes the path dependence
    /// instead of hiding it: within a frame the baseline is a constant, so the
    /// value after the frame's last payload is `f(committed, verdict, frame
    /// stamp)` — and all three of those are functions of the frame's *content*
    /// rather than of the order it arrived in. The intermediate value after a
    /// *partial* frame still reflects only the payloads seen so far, which is
    /// the honest reading of a partial frame; the guarantee claimed and tested
    /// here is at frame boundaries.
    ///
    /// The baseline is only constant within a frame because **every** payload
    /// crosses the frame boundary through `enter_frame`, including one that is
    /// not tracking evidence. A payload evaluated against the *previous*
    /// frame's facts but at the *new* frame's instant would move `self.state`
    /// before the commit — through staleness, which reads `now`, quite apart
    /// from any flag it raises — and the commit would then record a verdict the
    /// new frame had already perturbed. `a_foreign_payload_arriving_first_
    /// cannot_stamp_a_transition_with_the_previous_frame` pins that case with a
    /// reason no foreign payload can raise.
    fn reevaluate(&mut self, now: Timestamp, transition_stamp: Timestamp) {
        let (verdict, reasons) = self.verdict_at(now);
        self.reasons = reasons;
        self.state = Some(latched(self.committed_state, verdict, transition_stamp));
    }

    /// Whether the source claims a pose role, so pose silence is judged.
    fn claims_pose(&self) -> bool {
        self.capabilities.contains(auga_core::Capability::Pose)
            || self
                .capabilities
                .contains(auga_core::Capability::OpticalTracking)
    }

    /// Whether the source claims a marker role, so marker silence is judged.
    fn claims_markers(&self) -> bool {
        self.capabilities.contains(auga_core::Capability::Markers)
    }

    /// Whether evidence last seen at `last` is stale at `now`: never seen, or
    /// at least `down_after` old.
    fn stale_at(&self, last: Option<Timestamp>, now: Timestamp) -> bool {
        match last {
            None => true,
            Some(t) => {
                now.as_nanos().saturating_sub(t.as_nanos()) >= self.policy.down_after.as_nanos()
            }
        }
    }

    /// The verdict and its reasons at `now`, before any latching: a pure
    /// function of the current frame's facts, the body table, the claimed
    /// capabilities and each claimed kind's last evidence.
    fn verdict_at(&self, now: Timestamp) -> (HealthState, HealthReasons) {
        let facts = self.frame_facts;
        let mut reasons = HealthReasons {
            no_evidence: !self.continuity.observed(),
            frame_drops: facts.dropped > 0,
            late_frame: facts.late,
            out_of_order: facts.out_of_order,
            residual_spike: facts.residual_spike,
            malformed_residual: facts.malformed_residual,
            foreign_payload: facts.foreign,
            ..HealthReasons::default()
        };
        reasons.tracking_gap = self
            .bodies
            .values()
            .any(|a| a.validity.gap_frames() >= self.policy.degraded_gap_frames);

        // Staleness is judged only against the evidence kinds the source
        // *claims*; a markers-only source is not "down" for having no poses.
        let mut expected = 0_u32;
        let mut stale_count = 0_u32;
        if self.claims_pose() {
            expected += 1;
            if self.stale_at(self.last_valid_pose, now) {
                reasons.pose_evidence_stale = true;
                stale_count += 1;
            }
        }
        if self.claims_markers() {
            expected += 1;
            if self.stale_at(self.markers.latest_stamp, now) {
                reasons.marker_evidence_stale = true;
                stale_count += 1;
            }
        }

        let state = if reasons.no_evidence || (expected > 0 && stale_count == expected) {
            HealthState::Down
        } else if reasons.any() {
            HealthState::Degraded
        } else {
            HealthState::Ok
        };
        (state, reasons)
    }
}

/// Latches `verdict` against `previous`: an unchanged state keeps the instant
/// it was originally entered, and a changed one is entered at `entered`.
///
/// The caller decides that instant. `observe` passes the frame's own instant
/// (see [`MocapHealthMonitor::reevaluate`]) and compares against the previous
/// **frame's** verdict, never against a value latched earlier in this frame;
/// `report_at` passes the instant silence crossed the staleness threshold and
/// compares against the observation-driven state.
fn latched(
    previous: Option<SourceHealth>,
    verdict: HealthState,
    entered: Timestamp,
) -> SourceHealth {
    match previous {
        // `since` is the instant the *current state* was entered, so an
        // unchanged state keeps its original instant.
        Some(previous) if previous.state == verdict => previous,
        _ => SourceHealth {
            state: verdict,
            since: entered,
        },
    }
}

/// What the **current frame** contributed, so the reported state can describe
/// now while the counters describe the session.
///
/// Frame-scoped rather than observation-scoped on purpose: one NatNet
/// datagram decodes into a poses observation *and* a markers observation
/// sharing a frame number, and the canonical replay order within a frame is
/// decided by record bytes rather than by the order they were produced in.
/// Every field here is set-only within a frame and cleared only when the frame
/// number advances, so the facts a **complete** frame carries are the union of
/// its payloads' facts, in whatever order those arrive.
///
/// "The frame" is the frame a payload's own `seq` names, decided in
/// `MocapHealthMonitor::enter_frame` before the payload's kind is even looked
/// at — so a payload that is not tracking evidence records its fact against
/// the frame it names rather than against whichever frame was open when it
/// happened to be evaluated.
///
/// Order-independent facts are necessary but **not sufficient** for a replayed
/// session to reproduce a live health report: the state machine that reads
/// them has to be frame-scoped too, or a transition latched from a half-seen
/// frame re-stamps `SourceHealth::since` on one ordering and not the other.
/// `MocapHealthMonitor::reevaluate` documents how that is closed, and
/// `since_survives_a_frame_boundary_whichever_payload_of_the_frame_is_first`
/// pins it. It is the three together — one frame boundary for every payload
/// kind, order-independent facts, and a frame-scoped transition — that make a
/// completed frame's report and digest the same live and replayed.
#[derive(Debug, Clone, Copy, Default)]
struct FrameFacts {
    dropped: u64,
    late: bool,
    out_of_order: bool,
    residual_spike: bool,
    malformed_residual: bool,
    foreign: bool,
}

// The registry

/// Every mocap source's health monitor, reported together.
///
/// Keyed by the raw [`SourceId`] in a [`BTreeMap`], so iteration — and
/// therefore every reported table and digest — is in ascending source order
/// regardless of insertion order.
#[derive(Debug, Clone, Default)]
pub struct MocapHealthRegistry {
    monitors: BTreeMap<u32, MocapHealthMonitor>,
}

impl MocapHealthRegistry {
    /// An empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self {
            monitors: BTreeMap::new(),
        }
    }

    /// Registers (or replaces) the monitor for its source.
    pub fn insert(&mut self, monitor: MocapHealthMonitor) {
        self.monitors.insert(monitor.source().get(), monitor);
    }

    /// The monitor for `source`, if registered.
    #[must_use]
    pub fn get(&self, source: SourceId) -> Option<&MocapHealthMonitor> {
        self.monitors.get(&source.get())
    }

    /// The monitor for `source`, mutably.
    pub fn get_mut(&mut self, source: SourceId) -> Option<&mut MocapHealthMonitor> {
        self.monitors.get_mut(&source.get())
    }

    /// How many sources are registered.
    #[must_use]
    pub fn len(&self) -> usize {
        self.monitors.len()
    }

    /// Whether no source is registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.monitors.is_empty()
    }

    /// Routes one observation to its source's monitor.
    ///
    /// # Errors
    ///
    /// [`HealthError::UnknownSource`] when no monitor is registered — a
    /// monitor is never conjured with an invented policy. Otherwise as
    /// [`MocapHealthMonitor::observe`].
    pub fn observe(&mut self, obs: &Observation) -> Result<(), HealthError> {
        let monitor =
            self.monitors
                .get_mut(&obs.source.get())
                .ok_or(HealthError::UnknownSource {
                    source_id: obs.source.get(),
                })?;
        monitor.observe(obs)
    }

    /// Routes one replayed session event to its source's monitor. Clock
    /// events are ignored; an observation from an unregistered source is
    /// refused.
    ///
    /// # Errors
    ///
    /// As [`observe`](Self::observe).
    pub fn observe_event(&mut self, event: &SessionEvent) -> Result<(), HealthError> {
        match event {
            SessionEvent::Observation(obs) => self.observe(obs),
            _ => Ok(()),
        }
    }

    /// Every source's health, in ascending source order.
    #[must_use]
    pub fn reports(&self) -> Vec<SourceMocapHealth> {
        self.monitors
            .values()
            .map(MocapHealthMonitor::report)
            .collect()
    }

    /// A 64-bit FNV-1a digest over the whole report table — the determinism
    /// pin.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h = Fnv::new();
        h.write_usize(self.monitors.len());
        for report in self.reports() {
            report.digest_into(&mut h);
        }
        h.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use auga_core::{
        Body, Capability, DeviceProvenance, MarkerSample, Pose, RigidBodySample, Rotation, World,
    };

    const ROVER: u32 = 3;
    const TOOL: u32 = 4;

    fn descriptor(capabilities: &[Capability]) -> SourceDescriptor {
        SourceDescriptor {
            source: SourceId::new(1),
            // A deliberately loud provenance: the tests below assert that
            // nothing from here reaches a health value.
            provenance: DeviceProvenance {
                vendor: Some("ExampleVendor".to_owned()),
                model: Some("ExampleTracker".to_owned()),
                ..DeviceProvenance::default()
            },
            capabilities: CapabilitySet::from_slice(capabilities),
            nominal_rate_hz: None,
            calibration: None,
            shutter: None,
        }
    }

    fn policy() -> HealthPolicy {
        HealthPolicy::new(
            5e-3,
            2,
            Duration::from_nanos(500_000_000),
            Duration::from_nanos(25_000_000),
        )
        .expect("declared policy is valid")
    }

    fn monitor(capabilities: &[Capability]) -> MocapHealthMonitor {
        MocapHealthMonitor::new(&descriptor(capabilities), policy()).expect("tracking descriptor")
    }

    fn tracking() -> MocapHealthMonitor {
        monitor(&[
            Capability::OpticalTracking,
            Capability::Pose,
            Capability::Markers,
        ])
    }

    fn sample(body: u32, stamp_ns: i64, residual: f64) -> RigidBodySample {
        RigidBodySample {
            body: BodyId::new(body),
            stamp: Timestamp::from_nanos(stamp_ns),
            pose: Pose::<Body, World>::from_parts(
                BodyId::new(body),
                (),
                [0.0, 0.0, 0.0],
                Rotation::identity(),
            )
            .expect("finite pose"),
            mean_marker_error: residual,
        }
    }

    fn poses(seq: u64, stamp_ns: i64, samples: Vec<RigidBodySample>) -> Observation {
        Observation {
            source: SourceId::new(1),
            seq,
            stamp: Timestamp::from_nanos(stamp_ns),
            payload: Payload::Poses(samples),
        }
    }

    fn markers(seq: u64, stamp_ns: i64, m: Vec<MarkerSample>) -> Observation {
        Observation {
            source: SourceId::new(1),
            seq,
            stamp: Timestamp::from_nanos(stamp_ns),
            payload: Payload::Markers(m),
        }
    }

    #[test]
    fn a_non_tracking_descriptor_is_refused() {
        let scene = descriptor(&[Capability::SceneRgb]);
        assert!(matches!(
            MocapHealthMonitor::new(&scene, policy()),
            Err(HealthError::NotTracking { source_id: 1, .. })
        ));
        let empty = descriptor(&[]);
        assert!(matches!(
            MocapHealthMonitor::new(&empty, policy()),
            Err(HealthError::NotTracking { .. })
        ));
        let ambiguous = descriptor(&[Capability::Pose, Capability::MetricDepth]);
        assert!(matches!(
            MocapHealthMonitor::new(&ambiguous, policy()),
            Err(HealthError::NotTracking { .. })
        ));
    }

    #[test]
    fn an_observation_from_another_source_is_refused() {
        let mut m = tracking();
        let mut obs = poses(1, 0, vec![sample(ROVER, 0, 0.0)]);
        obs.source = SourceId::new(9);
        assert_eq!(
            m.observe(&obs),
            Err(HealthError::WrongSource {
                expected: 1,
                found: 9
            })
        );
    }

    #[test]
    fn event_folding_matches_direct_observation_and_clock_events_are_noops() {
        let observations = [
            poses(1, 0, vec![sample(ROVER, 0, 1e-3)]),
            markers(
                1,
                0,
                vec![MarkerSample {
                    position: [0.0, 0.0, 0.0],
                    label: None,
                }],
            ),
            poses(2, 8_000_000, vec![sample(ROVER, 8_000_000, 2e-3)]),
        ];
        let mut direct = tracking();
        let mut event_fed = tracking();

        for observation in &observations {
            direct.observe(observation).expect("folds directly");
            event_fed
                .observe_event(&SessionEvent::Observation(observation.clone()))
                .expect("folds replay event");

            let report_before_clock = event_fed.report();
            let digest_before_clock = event_fed.digest();
            event_fed
                .observe_event(&SessionEvent::Clock {
                    source: SourceId::new(1),
                    model: auga_core::ClockModel {
                        offset: Duration::from_nanos(17),
                        drift_ppm: 2.0,
                        confidence: auga_core::Probability::new(0.75).expect("valid probability"),
                        updated: Timestamp::from_nanos(123),
                    },
                })
                .expect("clock event is ignored");
            assert_eq!(event_fed.report(), report_before_clock);
            assert_eq!(event_fed.digest(), digest_before_clock);
        }

        assert_eq!(event_fed.report(), direct.report());
        assert_eq!(event_fed.digest(), direct.digest());
    }

    #[test]
    fn the_body_table_is_bounded_and_refuses_rather_than_dropping() {
        let mut m = tracking().with_body_limit(2).expect("positive limit");
        m.observe(&poses(1, 0, vec![sample(1, 0, 0.0), sample(2, 0, 0.0)]))
            .expect("two bodies fit");
        let err = m
            .observe(&poses(2, 8_000_000, vec![sample(3, 8_000_000, 0.0)]))
            .expect_err("the third body must be refused");
        assert_eq!(
            err,
            HealthError::TooManyBodies {
                source_id: 1,
                limit: 2
            }
        );
    }

    /// Absent-vs-bad, product by product, on a monitor that has seen exactly
    /// one pose frame carrying one body.
    #[test]
    fn absent_inputs_are_absent_not_zero() {
        let mut m = tracking();
        m.observe(&poses(1, 0, vec![sample(ROVER, 0, 0.0)]))
            .expect("folds");
        let r = m.report();

        // Continuity: one frame establishes no continuity.
        assert_eq!(r.continuity.frames, 1);
        assert_eq!(r.continuity.drop_fraction(), None);
        assert_eq!(r.continuity.longest_interval(), None);
        assert_eq!(r.continuity.expected_frames(), None);

        // Marker count: never reported is not "reported zero".
        assert_eq!(r.markers.total, MarkerCount::NeverReported);
        assert_eq!(r.markers.total.latest(), None);
        assert!(!r.markers.observed());
        assert_eq!(MarkerHealth::per_body(BodyId::new(ROVER)), None);

        // Tracking validity: an unseen body has no row at all.
        assert!(r.body(BodyId::new(TOOL)).is_none());
        assert_eq!(r.bodies.len(), 1);

        // Residual: zero is a reading, and it is not absence.
        let rover = r.body(BodyId::new(ROVER)).expect("seen");
        assert_eq!(rover.residual, Residual::Reported(0.0));
        assert_ne!(rover.residual, Residual::Absent);
        assert_eq!(r.worst_residual(), Residual::Reported(0.0));
    }

    #[test]
    fn a_reported_empty_marker_frame_is_not_never_reported() {
        let mut m = tracking();
        m.observe(&markers(1, 0, Vec::new())).expect("folds");
        let r = m.report();
        assert_eq!(
            r.markers.total,
            MarkerCount::Reported {
                latest: 0,
                min: 0,
                max: 0,
                frames: 1,
                empty_frames: 1,
            }
        );
        assert_eq!(r.markers.total.latest(), Some(0));
        assert_ne!(r.markers.total, MarkerCount::NeverReported);
    }

    #[test]
    fn labelled_and_unlabelled_markers_are_counted_separately() {
        let mut m = tracking();
        m.observe(&markers(
            1,
            0,
            vec![
                MarkerSample {
                    position: [0.0, 0.0, 0.0],
                    label: Some(7),
                },
                MarkerSample {
                    position: [1.0, 0.0, 0.0],
                    label: Some(7),
                },
                MarkerSample {
                    position: [2.0, 0.0, 0.0],
                    label: Some(9),
                },
                MarkerSample {
                    position: [3.0, 0.0, 0.0],
                    label: None,
                },
            ],
        ))
        .expect("folds");
        let r = m.report();
        assert_eq!(r.markers.total.latest(), Some(4));
        assert_eq!(r.markers.labelled.latest(), Some(3));
        assert_eq!(r.markers.unlabelled.latest(), Some(1));
        assert_eq!(r.markers.distinct_labels_latest, Some(2));
    }

    #[test]
    fn an_absent_body_is_a_gap_with_the_last_valid_instant() {
        let mut m = tracking();
        m.observe(&poses(
            1,
            0,
            vec![sample(ROVER, 0, 1e-3), sample(TOOL, 0, 1e-3)],
        ))
        .expect("folds");
        for (seq, ns) in [(2_u64, 8_000_000_i64), (3, 16_000_000), (4, 24_000_000)] {
            m.observe(&poses(seq, ns, vec![sample(ROVER, ns, 1e-3)]))
                .expect("folds");
        }
        let r = m.report();
        let tool = r.body(BodyId::new(TOOL)).expect("seen once");
        assert_eq!(
            tool.validity,
            TrackingValidity::Gap {
                frames: 3,
                last_valid: Timestamp::from_nanos(0),
            }
        );
        assert_eq!(tool.longest_gap_frames, 3);
        assert_eq!(tool.valid_frames, 1);
        assert_eq!(tool.pose_frames, 4);
        assert_eq!(tool.valid_fraction(), Some(0.25));
        assert_eq!(r.bodies_in_gap(), vec![BodyId::new(TOOL)]);
        // ...and the rover is untouched by its neighbour's gap.
        let rover = r.body(BodyId::new(ROVER)).expect("seen");
        assert!(rover.validity.is_valid());
        assert_eq!(rover.gap_frames, 0);
    }

    #[test]
    fn a_body_is_not_charged_for_frames_before_it_was_first_seen() {
        let mut m = tracking();
        m.observe(&poses(1, 0, vec![sample(ROVER, 0, 0.0)]))
            .expect("folds");
        m.observe(&poses(2, 8_000_000, vec![sample(ROVER, 8_000_000, 0.0)]))
            .expect("folds");
        m.observe(&poses(
            3,
            16_000_000,
            vec![
                sample(ROVER, 16_000_000, 0.0),
                sample(TOOL, 16_000_000, 0.0),
            ],
        ))
        .expect("folds");
        let r = m.report();
        let tool = r.body(BodyId::new(TOOL)).expect("seen");
        assert_eq!(tool.pose_frames, 1, "not three: it was unknown, not absent");
        assert_eq!(tool.gap_frames, 0);
    }

    #[test]
    fn a_malformed_residual_is_recorded_not_clamped() {
        let mut m = tracking();
        m.observe(&poses(1, 0, vec![sample(ROVER, 0, -1.0)]))
            .expect("folds");
        m.observe(&poses(
            2,
            8_000_000,
            vec![sample(ROVER, 8_000_000, f64::NAN)],
        ))
        .expect("folds");
        let r = m.report();
        let rover = r.body(BodyId::new(ROVER)).expect("seen");
        assert!(matches!(rover.residual, Residual::Malformed(v) if v.is_nan()));
        assert_eq!(rover.malformed_residuals, 2);
        // Never ranked as a maximum, and never turned into zero.
        assert_eq!(rover.max_residual, Residual::Absent);
        assert_eq!(rover.residual_spikes, 0);
        assert!(r.reasons.malformed_residual);
    }

    #[test]
    fn a_residual_spike_is_flagged_against_the_declared_threshold() {
        let mut m = tracking();
        m.observe(&poses(1, 0, vec![sample(ROVER, 0, 1e-3)]))
            .expect("folds");
        assert!(!m.report().reasons.residual_spike);
        m.observe(&poses(2, 8_000_000, vec![sample(ROVER, 8_000_000, 5e-3)]))
            .expect("folds");
        assert!(
            !m.report().reasons.residual_spike,
            "the threshold is strict: exactly 5 mm is not a spike"
        );
        m.observe(&poses(
            3,
            16_000_000,
            vec![sample(ROVER, 16_000_000, 5.1e-3)],
        ))
        .expect("folds");
        let r = m.report();
        assert!(r.reasons.residual_spike);
        assert_eq!(r.body(BodyId::new(ROVER)).expect("seen").residual_spikes, 1);
        assert_eq!(r.worst_residual(), Residual::Reported(5.1e-3));
    }

    #[test]
    fn dropped_frame_numbers_are_counted_and_repeats_are_not_drops() {
        let mut m = tracking();
        m.observe(&poses(10, 0, vec![sample(ROVER, 0, 0.0)]))
            .expect("folds");
        // Same frame, second payload: one frame, not a drop.
        m.observe(&markers(10, 0, Vec::new())).expect("folds");
        // Frames 11..13 are missing.
        m.observe(&poses(14, 8_000_000, vec![sample(ROVER, 8_000_000, 0.0)]))
            .expect("folds");
        // A frame number that went backwards.
        m.observe(&poses(12, 9_000_000, vec![sample(ROVER, 9_000_000, 0.0)]))
            .expect("folds");
        let r = m.report();
        assert_eq!(r.continuity.observations, 4);
        assert_eq!(r.continuity.frames, 2);
        assert_eq!(r.continuity.repeated, 1);
        assert_eq!(r.continuity.dropped, 3);
        assert_eq!(r.continuity.longest_drop_run, 3);
        assert_eq!(r.continuity.out_of_order, 1);
        assert_eq!(r.continuity.first_seq, Some(10));
        assert_eq!(r.continuity.last_seq, Some(14));
        assert_eq!(r.continuity.expected_frames(), Some(5));
        assert_eq!(r.continuity.drop_fraction(), Some(0.6));
    }

    /// A frame number that goes backwards is a fault of the **stream**, so it
    /// lands on the frame that is open when it arrives rather than on the frame
    /// it names, which has already closed.
    ///
    /// The counterpart of the test above, which pins the cumulative
    /// [`FrameContinuity::out_of_order`] counter. This one pins the *reason* and
    /// what follows from it: [`HealthReasons::out_of_order`] is raised, the
    /// source rolls up to [`HealthState::Degraded`], and the transition is
    /// stamped with the **open** frame's instant — 8 ms — rather than with the
    /// backwards payload's own 9 ms.
    ///
    /// Every other reason is asserted absent, so the state that moves is
    /// attributable to this one and to nothing else: the open frame skipped no
    /// frame number, its interval is inside the declared bound, the rover is in
    /// no gap, and both claimed evidence kinds are fresh. And the reason is
    /// frame-scoped like every other [`FrameFacts`] entry — the next frame
    /// clears it and the source returns to `Ok`, while the counter keeps its
    /// count.
    #[test]
    fn a_frame_number_that_goes_backwards_degrades_the_open_frame_and_clears_with_it() {
        let mut m = tracking();
        // Two clean frames 8 ms apart, each a poses and a markers payload as
        // one NatNet datagram decodes into.
        for (seq, ns) in [(1_u64, 0_i64), (2, 8_000_000)] {
            m.observe(&poses(seq, ns, vec![sample(ROVER, ns, 0.0)]))
                .expect("folds");
            m.observe(&markers(seq, ns, Vec::new())).expect("folds");
        }
        let before = m.report().state.expect("observed");
        assert_eq!(before.state, HealthState::Ok);
        assert_eq!(before.since, Timestamp::from_nanos(0));

        // Frame 1 has long closed; a tracking payload names it again.
        m.observe(&poses(1, 9_000_000, vec![sample(ROVER, 9_000_000, 0.0)]))
            .expect("folds");
        let r = m.report();
        assert!(
            r.reasons.out_of_order,
            "a frame number that went backwards is a continuity fault of the source"
        );
        assert_eq!(
            r.reasons,
            HealthReasons {
                out_of_order: true,
                ..HealthReasons::default()
            },
            "and it is the only reason, so the state below follows from it alone"
        );
        assert_eq!(r.state.expect("observed").state, HealthState::Degraded);
        assert_eq!(
            r.state.expect("observed").since,
            Timestamp::from_nanos(8_000_000),
            "the open frame's instant, not the backwards payload's 9 ms"
        );
        assert_eq!(r.continuity.out_of_order, 1);
        assert_eq!(
            r.continuity.frames, 2,
            "a frame that already closed does not arrive twice"
        );
        assert_eq!(r.continuity.dropped, 0);
        assert_eq!(r.continuity.late_frames, 0);
        assert_eq!(r.continuity.last_seq, Some(2), "the stream does not rewind");

        // The next frame clears the fact, exactly as it clears every other one.
        m.observe(&poses(3, 16_000_000, vec![sample(ROVER, 16_000_000, 0.0)]))
            .expect("folds");
        m.observe(&markers(3, 16_000_000, Vec::new()))
            .expect("folds");
        let after = m.report();
        assert_eq!(after.reasons, HealthReasons::default());
        assert_eq!(after.state.expect("observed").state, HealthState::Ok);
        assert_eq!(
            after.state.expect("observed").since,
            Timestamp::from_nanos(16_000_000)
        );
        assert_eq!(
            after.continuity.out_of_order, 1,
            "the counter is cumulative; the reason is not"
        );
    }

    /// [`HealthPolicy::new`] declares the bound as *strictly greater*, so both
    /// sides of it are exercised: an interval of exactly `max_frame_interval` is
    /// **not** late, and one nanosecond more is.
    ///
    /// The strictness is the half that a test asserting only a plainly-late
    /// 30 ms interval cannot see — the two readings of the comparison agree
    /// everywhere except at the bound itself, which is why the schedule visits
    /// it. Each frame carries its markers payload as well as its poses, so the
    /// source is not degraded by never having reported a marker frame and the
    /// state below is attributable to lateness alone.
    #[test]
    fn a_late_interval_is_measured_against_the_declared_bound() {
        let mut m = tracking();
        m.observe(&poses(1, 0, vec![sample(ROVER, 0, 0.0)]))
            .expect("folds");
        m.observe(&markers(1, 0, Vec::new())).expect("folds");

        // Exactly the declared 25 ms.
        m.observe(&poses(2, 25_000_000, vec![sample(ROVER, 25_000_000, 0.0)]))
            .expect("folds");
        m.observe(&markers(2, 25_000_000, Vec::new()))
            .expect("folds");
        let at_the_bound = m.report();
        assert_eq!(
            at_the_bound.continuity.longest_interval(),
            Some(Duration::from_nanos(25_000_000))
        );
        assert_eq!(at_the_bound.continuity.late_frames, 0);
        assert_eq!(
            at_the_bound.reasons,
            HealthReasons::default(),
            "an interval exactly at the bound is not late, and nothing else is wrong"
        );
        assert_eq!(
            at_the_bound.state.expect("observed").state,
            HealthState::Ok,
            "so the source is not degraded"
        );

        // One nanosecond past it.
        m.observe(&poses(3, 50_000_001, vec![sample(ROVER, 50_000_001, 0.0)]))
            .expect("folds");
        m.observe(&markers(3, 50_000_001, Vec::new()))
            .expect("folds");
        let r = m.report();
        assert_eq!(
            r.continuity.longest_interval(),
            Some(Duration::from_nanos(25_000_001))
        );
        assert_eq!(r.continuity.late_frames, 1);
        assert_eq!(
            r.reasons,
            HealthReasons {
                late_frame: true,
                ..HealthReasons::default()
            },
            "lateness is the only reason, so the state below follows from it alone"
        );
        assert_eq!(
            r.state.expect("observed").state,
            HealthState::Degraded,
            "a late frame degrades, it does not take the source down"
        );
        assert_eq!(
            r.state.expect("observed").since,
            Timestamp::from_nanos(50_000_001),
            "entered at frame 3's instant"
        );
    }

    #[test]
    fn state_since_is_the_instant_the_state_was_entered() {
        let mut m = tracking();
        m.observe(&poses(1, 0, vec![sample(ROVER, 0, 0.0)]))
            .expect("folds");
        m.observe(&markers(1, 0, Vec::new())).expect("folds");
        let first = m.report().state.expect("observed");
        assert_eq!(first.state, HealthState::Ok);
        assert_eq!(first.since, Timestamp::from_nanos(0));

        m.observe(&poses(2, 8_000_000, vec![sample(ROVER, 8_000_000, 0.0)]))
            .expect("folds");
        m.observe(&markers(2, 8_000_000, Vec::new()))
            .expect("folds");
        assert_eq!(
            m.report().state.expect("observed").since,
            Timestamp::from_nanos(0),
            "the state did not change, so neither did `since`"
        );

        m.observe(&poses(9, 16_000_000, vec![sample(ROVER, 16_000_000, 0.0)]))
            .expect("folds");
        let degraded = m.report().state.expect("observed");
        assert_eq!(degraded.state, HealthState::Degraded);
        assert_eq!(degraded.since, Timestamp::from_nanos(16_000_000));
    }

    #[test]
    fn a_markers_only_source_is_not_down_for_having_no_poses() {
        let mut m = monitor(&[Capability::Markers]);
        m.observe(&markers(
            1,
            0,
            vec![MarkerSample {
                position: [0.0, 0.0, 0.0],
                label: None,
            }],
        ))
        .expect("folds");
        let r = m.report();
        assert_eq!(r.state.expect("observed").state, HealthState::Ok);
        assert!(!r.reasons.pose_evidence_stale);
    }

    #[test]
    fn a_stale_pose_source_goes_down() {
        let mut m = monitor(&[Capability::OpticalTracking, Capability::Pose]);
        m.observe(&poses(1, 0, vec![sample(ROVER, 0, 0.0)]))
            .expect("folds");
        // Six hundred milliseconds later, still no valid pose: past the
        // declared half-second staleness.
        m.observe(&poses(2, 600_000_000, Vec::new()))
            .expect("folds");
        let r = m.report();
        assert!(r.reasons.pose_evidence_stale);
        assert_eq!(r.state.expect("observed").state, HealthState::Down);
    }

    #[test]
    fn no_observation_means_no_state_rather_than_a_fabricated_one() {
        let m = tracking();
        let r = m.report();
        assert_eq!(r.state, None);
        assert!(!r.continuity.observed());
        assert_eq!(r.bodies, Vec::new());
    }

    #[test]
    fn a_foreign_payload_is_flagged_and_never_becomes_a_frame() {
        let mut m = tracking();
        m.observe(&Observation {
            source: SourceId::new(1),
            seq: 1,
            stamp: Timestamp::ORIGIN,
            payload: Payload::Illumination(auga_core::IlluminationSample::new()),
        })
        .expect("folds");
        let r = m.report();
        assert_eq!(r.continuity.foreign_payloads, 1);
        assert_eq!(r.continuity.frames, 0);
        assert!(r.reasons.foreign_payload);
        assert!(r.reasons.no_evidence);
        assert_eq!(r.state.expect("observed").state, HealthState::Down);
    }

    #[test]
    fn device_provenance_cannot_reach_a_health_value() {
        let caps = [Capability::OpticalTracking, Capability::Pose];
        let primex = SourceDescriptor {
            provenance: DeviceProvenance {
                vendor: Some("ExampleVendor".to_owned()),
                model: Some("ExampleTracker".to_owned()),
                serial: Some("TEST-SERIAL-0001".to_owned()),
                firmware: Some("ExampleServer 1.0".to_owned()),
                deployment: Some("example-deployment".to_owned()),
            },
            shutter: None,
            ..descriptor(&caps)
        };
        let anonymous = SourceDescriptor {
            provenance: DeviceProvenance::default(),
            shutter: None,
            ..descriptor(&caps)
        };
        let mut a = MocapHealthMonitor::new(&primex, policy()).expect("tracking");
        let mut b = MocapHealthMonitor::new(&anonymous, policy()).expect("tracking");
        for (seq, ns) in [(1_u64, 0_i64), (2, 8_000_000)] {
            let obs = poses(seq, ns, vec![sample(ROVER, ns, 2e-3)]);
            a.observe(&obs).expect("folds");
            b.observe(&obs).expect("folds");
        }
        assert_eq!(a.report(), b.report());
        assert_eq!(a.digest(), b.digest());
    }

    #[test]
    fn the_registry_iterates_in_ascending_source_order_whatever_the_insertion_order() {
        let mut forward = MocapHealthRegistry::new();
        let mut reverse = MocapHealthRegistry::new();
        let caps = [Capability::OpticalTracking, Capability::Pose];
        let ids = [7_u32, 2, 5];
        for id in ids {
            let d = SourceDescriptor {
                source: SourceId::new(id),
                shutter: None,
                ..descriptor(&caps)
            };
            forward.insert(MocapHealthMonitor::new(&d, policy()).expect("tracking"));
        }
        for id in ids.iter().rev() {
            let d = SourceDescriptor {
                source: SourceId::new(*id),
                shutter: None,
                ..descriptor(&caps)
            };
            reverse.insert(MocapHealthMonitor::new(&d, policy()).expect("tracking"));
        }
        let order: Vec<u32> = forward.reports().iter().map(|r| r.source.get()).collect();
        assert_eq!(order, vec![2, 5, 7]);
        assert_eq!(forward.digest(), reverse.digest());
    }

    #[test]
    fn the_registry_refuses_an_observation_from_an_unregistered_source() {
        let mut registry = MocapHealthRegistry::new();
        assert_eq!(
            registry.observe(&poses(1, 0, Vec::new())),
            Err(HealthError::UnknownSource { source_id: 1 })
        );
    }

    #[test]
    fn an_invalid_policy_is_refused() {
        let ns = Duration::from_nanos(1);
        assert!(HealthPolicy::new(f64::NAN, 1, ns, ns).is_err());
        assert!(HealthPolicy::new(-1.0, 1, ns, ns).is_err());
        assert!(HealthPolicy::new(0.0, 0, ns, ns).is_err());
        assert!(HealthPolicy::new(0.0, 1, Duration::ZERO, ns).is_err());
        assert!(HealthPolicy::new(0.0, 1, ns, Duration::ZERO).is_err());
        assert!(HealthPolicy::new(0.0, 1, ns, ns).is_ok());
    }

    /// The reported state after a complete frame must therefore not
    /// depend on that order — otherwise a replayed session could disagree
    /// with the live one about whether the source was degraded.
    ///
    /// The `Ok -> Degraded` transition alone would **not** be enough: both
    /// orders stamp a transition at the same instant, so a test built only
    /// from transitions cannot fail when `since` becomes observation-scoped —
    /// a test named for a property has to be able to fail when that property
    /// breaks. Frame 6 therefore holds the state across a frame boundary for a
    /// frame-scoped reason, which is the shape that can.
    /// [`since_survives_a_frame_boundary_whichever_payload_of_the_frame_is_first`]
    /// examines that shape in detail, over five frames and all four boundary
    /// kinds.
    #[test]
    fn the_state_after_a_frame_does_not_depend_on_payload_order_within_it() {
        let spike = 5.1e-3;
        let mut poses_first = tracking();
        // Frame 1 clean, frame 5 skips frame numbers *and* spikes: every
        // frame-scoped reason flag at once.
        poses_first
            .observe(&poses(1, 0, vec![sample(ROVER, 0, 1e-3)]))
            .expect("folds");
        poses_first
            .observe(&markers(1, 0, Vec::new()))
            .expect("folds");
        poses_first
            .observe(&poses(5, 8_000_000, vec![sample(ROVER, 8_000_000, spike)]))
            .expect("folds");
        poses_first
            .observe(&markers(5, 8_000_000, Vec::new()))
            .expect("folds");
        // Frame 6 spikes again, so the source is Degraded across the 5 -> 6
        // boundary for a frame-scoped reason: the case a transition-only
        // schedule cannot see.
        poses_first
            .observe(&poses(
                6,
                16_000_000,
                vec![sample(ROVER, 16_000_000, spike)],
            ))
            .expect("folds");
        poses_first
            .observe(&markers(6, 16_000_000, Vec::new()))
            .expect("folds");

        let mut markers_first = tracking();
        markers_first
            .observe(&markers(1, 0, Vec::new()))
            .expect("folds");
        markers_first
            .observe(&poses(1, 0, vec![sample(ROVER, 0, 1e-3)]))
            .expect("folds");
        markers_first
            .observe(&markers(5, 8_000_000, Vec::new()))
            .expect("folds");
        markers_first
            .observe(&poses(5, 8_000_000, vec![sample(ROVER, 8_000_000, spike)]))
            .expect("folds");
        markers_first
            .observe(&markers(6, 16_000_000, Vec::new()))
            .expect("folds");
        markers_first
            .observe(&poses(
                6,
                16_000_000,
                vec![sample(ROVER, 16_000_000, spike)],
            ))
            .expect("folds");

        let a = poses_first.report();
        let b = markers_first.report();
        assert!(a.reasons.residual_spike);
        // Frame 5's drops are behind us — the flag is frame-scoped — but the
        // counter is cumulative, so the skipped frame numbers are still there.
        assert!(!a.reasons.frame_drops);
        assert_eq!(a.continuity.dropped, 3, "frames 2, 3 and 4");
        assert_eq!(a.state.expect("observed").state, HealthState::Degraded);
        assert_eq!(
            a.state.expect("observed").since,
            Timestamp::from_nanos(8_000_000),
            "entered at frame 5 and held through frame 6"
        );
        assert_eq!(a, b);
        assert_eq!(poses_first.digest(), markers_first.digest());
    }

    /// The case a transition-only order test cannot reach: a source that is
    /// **already** in a state across a frame boundary, held there by a
    /// **frame-scoped** reason.
    ///
    /// `enter_frame` clears the frame's facts when the frame number advances,
    /// so at the first payload of a frame the frame-scoped reasons are
    /// momentarily clear. A state machine that latched against its own running
    /// value would therefore drop to `Ok` and re-stamp `since` whenever the
    /// markers payload of a frame was evaluated first, and re-raise `Degraded`
    /// with the new instant — while the poses-first ordering of the very same
    /// frame kept the original one.
    ///
    /// The schedule holds the rover's residual above the declared spike
    /// threshold on frames 1, 2, 4 and 5 and drops it to nominal on frame 3,
    /// so it exercises all four boundary shapes — `Degraded -> Degraded`
    /// (1→2 and 4→5, the case that matters), `Degraded -> Ok` (2→3) and
    /// `Ok -> Degraded` (3→4) — and asserts the full per-frame `since` trace,
    /// hand-derived, under **both** within-frame orders.
    #[test]
    fn since_survives_a_frame_boundary_whichever_payload_of_the_frame_is_first() {
        const NOMINAL: f64 = 1e-3;
        const SPIKE: f64 = 5.1e-3;
        // (frame number, stamp ns, this frame's residual)
        const FRAMES: [(u64, i64, f64); 5] = [
            (1, 0, SPIKE),
            (2, 8_000_000, SPIKE),
            (3, 16_000_000, NOMINAL),
            (4, 24_000_000, SPIKE),
            (5, 32_000_000, SPIKE),
        ];

        // The state and the instant it was entered, after each *complete*
        // frame.
        let trace = |markers_first: bool| {
            let mut m = tracking();
            let mut trace = Vec::new();
            for (seq, ns, residual) in FRAMES {
                let p = poses(seq, ns, vec![sample(ROVER, ns, residual)]);
                let k = markers(seq, ns, Vec::new());
                let order: [&Observation; 2] = if markers_first { [&k, &p] } else { [&p, &k] };
                for obs in order {
                    m.observe(obs).expect("folds");
                }
                let s = m.report().state.expect("observed");
                trace.push((seq, s.state, s.since.as_nanos()));
            }
            (m, trace)
        };

        let (poses_first, poses_first_trace) = trace(false);
        let (markers_first, markers_first_trace) = trace(true);

        // Hand-derived. Frames 1 and 2 both spike, so the source is Degraded
        // across the 1 -> 2 boundary and must still say it entered that state
        // at frame 1. Frame 3 is clean, frames 4 and 5 spike again, so the
        // same must hold across 4 -> 5.
        let expected = vec![
            (1, HealthState::Degraded, 0),
            (2, HealthState::Degraded, 0),
            (3, HealthState::Ok, 16_000_000),
            (4, HealthState::Degraded, 24_000_000),
            (5, HealthState::Degraded, 24_000_000),
        ];
        assert_eq!(poses_first_trace, expected);
        assert_eq!(markers_first_trace, expected);

        // ...and the whole report and its digest, not just the state.
        assert_eq!(poses_first.report(), markers_first.report());
        assert_eq!(poses_first.digest(), markers_first.digest());
    }

    /// A duplicate sample for one body is one pose frame for that body, not
    /// two. Distinct invalid NatNet IDs are filtered by the adapter before
    /// reaching this health fold.
    #[test]
    fn a_body_named_twice_in_one_frame_is_one_pose_frame_not_two() {
        let mut m = tracking();
        m.observe(&poses(
            1,
            0,
            vec![sample(ROVER, 0, 1e-3), sample(ROVER, 0, 9e-3)],
        ))
        .expect("folds");
        // Frame 2 does not carry it at all: a gap.
        m.observe(&poses(2, 8_000_000, Vec::new())).expect("folds");

        let r = m.report();
        let rover = r.body(BodyId::new(ROVER)).expect("seen");
        assert_eq!(rover.pose_frames, 2, "two frames, not three");
        assert_eq!(rover.valid_frames, 1);
        assert_eq!(rover.gap_frames, 1);
        assert_eq!(
            rover.valid_fraction(),
            Some(0.5),
            "not the optimistic 0.667"
        );
        // The repeat is reported rather than silently swallowed.
        assert_eq!(r.continuity.duplicate_bodies, 1);
        // Both readings still count as evidence: the latest is the frame's
        // last, and the worse of the two is the session maximum. Discarding
        // the repeat wholesale would have thrown away a 9 mm spike.
        assert_eq!(rover.residual, Residual::Reported(9e-3));
        assert_eq!(rover.max_residual, Residual::Reported(9e-3));
        assert_eq!(rover.residual_spikes, 1);
        assert!(r.reasons.residual_spike || rover.residual_spikes > 0);
    }

    /// A body named once by each of two poses payloads sharing the open
    /// frame's number is one pose frame and one duplicate body — the same
    /// tally as two samples for it in one payload — whichever payload
    /// arrives last.
    #[test]
    fn a_body_repeated_across_same_sequence_pose_payloads_is_one_duplicate_and_one_pose_frame() {
        // The reference: both samples in one payload, the shape
        // `a_body_named_twice_in_one_frame_is_one_pose_frame_not_two` pins.
        let one_payload = |first: f64, second: f64| {
            let mut m = tracking();
            m.observe(&poses(
                1,
                0,
                vec![sample(ROVER, 0, first), sample(ROVER, 0, second)],
            ))
            .expect("folds");
            m.report()
        };
        for (first, second) in [(1e-3, 9e-3), (9e-3, 1e-3)] {
            let mut m = tracking();
            m.observe(&poses(1, 0, vec![sample(ROVER, 0, first)]))
                .expect("folds");
            m.observe(&poses(1, 0, vec![sample(ROVER, 0, second)]))
                .expect("a second payload of the open frame folds");

            let r = m.report();
            assert_eq!(r.continuity.duplicate_bodies, 1, "{first} then {second}");
            assert_eq!(r.continuity.frames, 1);
            assert_eq!(r.continuity.repeated, 1, "two payloads, one frame");
            let rover = r.body(BodyId::new(ROVER)).expect("seen");
            assert_eq!(rover.pose_frames, 1, "one frame, not two");
            assert_eq!(rover.valid_frames, 1);
            assert_eq!(rover.gap_frames, 0);
            // Both readings stay evidence: the 9 mm one is the worst and the
            // one spike above the 5 mm threshold, in either order.
            assert_eq!(rover.max_residual, Residual::Reported(9e-3));
            assert_eq!(rover.residual_spikes, 1);
            assert_eq!(
                r.bodies,
                one_payload(first, second).bodies,
                "the same body row as two samples in one payload"
            );

            // Frame 2 omits it: two pose frames, one valid.
            m.observe(&poses(2, 8_000_000, Vec::new())).expect("folds");
            let r = m.report();
            let rover = r.body(BodyId::new(ROVER)).expect("seen");
            assert_eq!(rover.pose_frames, 2, "two frames, not three");
            assert_eq!(rover.valid_frames, 1);
            assert_eq!(rover.gap_frames, 1);
            assert_eq!(rover.valid_fraction(), Some(0.5), "not 2/3");
            assert_eq!(r.continuity.duplicate_bodies, 1);
        }
    }

    #[test]
    fn report_at_evaluates_silence_without_mutating_observation_health() {
        let mut m = tracking();
        m.observe(&poses(1, 0, vec![sample(ROVER, 0, 1e-3)]))
            .expect("pose folds");
        m.observe(&markers(1, 0, Vec::new())).expect("markers fold");
        let observed = m.report();
        let digest = m.digest();

        assert_eq!(
            m.report_at(Timestamp::from_nanos(0)),
            observed,
            "evaluation at the latest frame instant reproduces the observation report"
        );

        let before_down = m.report_at(Timestamp::from_nanos(499_999_999));
        assert_eq!(before_down.state.expect("observed").state, HealthState::Ok);
        assert_eq!(before_down, observed);

        let after_down = m.report_at(Timestamp::from_nanos(500_000_001));
        let down = after_down.state.expect("observed");
        assert_eq!(down.state, HealthState::Down);
        // Both claimed kinds were last seen at 0 (the pose and the marker
        // frame of frame 1), so each crossed the 500 ms threshold at
        // 0 + 500_000_000 ns; `Down` is entered when the last of them did,
        // 500_000_000, not at the 500_000_001 query instant.
        assert_eq!(down.since, Timestamp::from_nanos(500_000_000));
        assert!(after_down.reasons.pose_evidence_stale);
        assert!(after_down.reasons.marker_evidence_stale);
        assert_eq!(after_down.bodies.len(), 1);
        assert_eq!(
            after_down.body(BodyId::new(ROVER)).unwrap().validity,
            TrackingValidity::Valid {
                stamp: Timestamp::from_nanos(0),
                seq: 1,
            },
            "silence evaluation adds no pose and does not invent a gap"
        );
        assert_eq!(m.report(), observed, "query does not mutate the monitor");
        assert_eq!(m.digest(), digest, "observation-driven digest is stable");
    }

    /// With nothing observed there is no last stamp to compute a threshold
    /// crossing from and no earlier session instant to name, so the `Down`
    /// that `report_at` evaluates is entered at the query instant itself —
    /// the one case where `since` follows `now`.
    #[test]
    fn a_fresh_monitor_has_no_observation_state_but_report_at_evaluates_down() {
        let m = tracking();
        let now = Timestamp::from_nanos(123);

        let observed = m.report();
        assert!(observed.state.is_none());

        let evaluated = m.report_at(now);
        let down = evaluated.state.expect("report_at evaluates a state");
        assert_eq!(down.state, HealthState::Down);
        assert_eq!(down.since, now);
        assert!(evaluated.reasons.no_evidence);
        assert!(evaluated.reasons.pose_evidence_stale);
        assert!(evaluated.reasons.marker_evidence_stale);
        assert!(evaluated.bodies.is_empty());
        assert_eq!(m.report(), observed, "query does not mutate the monitor");
    }

    /// `since` is the instant the state was entered (`SourceHealth::since`),
    /// so polling one continuous silence must name one instant, whatever the
    /// query instants are.
    ///
    /// Hand derivation, policy `down_after` = 500_000_000 ns, max frame
    /// interval 25 ms, gap threshold 2. Frame 1 at 0 carries ROVER and a
    /// marker frame; frame 2 at 20_000_000 carries no pose (ROVER's gap is one
    /// frame, under the threshold; the 20 ms interval is not late) and a marker
    /// frame, so the observation-driven state is `Ok` since 0 with the last
    /// valid pose at 0 and the last marker frame at 20_000_000. Pose evidence
    /// therefore goes stale at 0 + 500_000_000 = 500_000_000 and marker
    /// evidence at 20_000_000 + 500_000_000 = 520_000_000: `Degraded` (one of
    /// two claimed kinds stale) from 500_000_000, `Down` (both) from
    /// 520_000_000.
    #[test]
    fn report_at_names_one_since_across_a_continuous_silence() {
        let mut m = tracking();
        m.observe(&poses(1, 0, vec![sample(ROVER, 0, 1e-3)]))
            .expect("pose folds");
        m.observe(&markers(1, 0, Vec::new())).expect("markers fold");
        m.observe(&poses(2, 20_000_000, Vec::new()))
            .expect("pose folds");
        m.observe(&markers(2, 20_000_000, Vec::new()))
            .expect("markers fold");
        let observed = m.report();
        assert_eq!(
            observed.state,
            Some(SourceHealth {
                state: HealthState::Ok,
                since: Timestamp::from_nanos(0),
            })
        );

        assert_eq!(m.report_at(Timestamp::from_nanos(499_999_999)), observed);

        let degraded_early = m.report_at(Timestamp::from_nanos(500_000_000));
        let degraded_late = m.report_at(Timestamp::from_nanos(519_999_999));
        assert_eq!(
            degraded_early.state,
            Some(SourceHealth {
                state: HealthState::Degraded,
                since: Timestamp::from_nanos(500_000_000),
            })
        );
        assert!(degraded_early.reasons.pose_evidence_stale);
        assert!(!degraded_early.reasons.marker_evidence_stale);
        assert_eq!(
            degraded_late, degraded_early,
            "two queries within one silence report one state entered at one instant"
        );

        let down_early = m.report_at(Timestamp::from_nanos(520_000_000));
        // An hour into the same silence.
        let down_late = m.report_at(Timestamp::from_nanos(3_600_000_000_000));
        assert_eq!(
            down_early.state,
            Some(SourceHealth {
                state: HealthState::Down,
                since: Timestamp::from_nanos(520_000_000),
            })
        );
        assert!(down_early.reasons.pose_evidence_stale);
        assert!(down_early.reasons.marker_evidence_stale);
        assert_eq!(
            down_late, down_early,
            "two queries within one silence report one state entered at one instant"
        );
        assert_eq!(m.report(), observed, "queries do not mutate the monitor");
    }

    /// A query instant earlier than the latest observation is judged at the
    /// latest observation instead, so it cannot un-stale evidence the monitor
    /// already judged stale.
    ///
    /// Hand derivation, pose-only source, `down_after` 500 ms, max frame
    /// interval 25 ms: frame 1 at 0 carries ROVER (`Ok` since 0); frame 2 at
    /// 600_000_000 carries no pose, so the last valid pose (0) is
    /// 600_000_000 ns old — at least 500_000_000, stale — and the only claimed
    /// kind being stale makes the source `Down` from frame 2's instant,
    /// 600_000_000. A query at 100_000_000 is raised to 600_000_000 and
    /// therefore reproduces that report exactly.
    #[test]
    fn report_at_before_the_latest_observation_does_not_unstale_evidence() {
        let mut m = monitor(&[Capability::OpticalTracking, Capability::Pose]);
        m.observe(&poses(1, 0, vec![sample(ROVER, 0, 0.0)]))
            .expect("folds");
        m.observe(&poses(2, 600_000_000, Vec::new()))
            .expect("folds");
        let observed = m.report();
        assert_eq!(
            observed.state,
            Some(SourceHealth {
                state: HealthState::Down,
                since: Timestamp::from_nanos(600_000_000),
            })
        );
        assert!(observed.reasons.pose_evidence_stale);

        let early = m.report_at(Timestamp::from_nanos(100_000_000));
        assert_eq!(early, observed, "an earlier query is judged at 600 ms");
        assert_eq!(m.report_at(Timestamp::from_nanos(600_000_000)), observed);
    }

    /// The staleness predicate is `>=`: silence of exactly `down_after` is
    /// stale, one nanosecond less is not.
    ///
    /// Hand derivation: both claimed kinds were last seen at 0 and
    /// `down_after` is 500_000_000 ns. At 500_000_000 each is exactly
    /// 500_000_000 ns old — stale — so the source is `Down`, entered at
    /// 0 + 500_000_000. At 499_999_999 neither is, and the state is the
    /// observation-driven `Ok` since 0.
    #[test]
    fn silence_of_exactly_down_after_is_stale_and_one_nanosecond_less_is_not() {
        let mut m = tracking();
        m.observe(&poses(1, 0, vec![sample(ROVER, 0, 1e-3)]))
            .expect("pose folds");
        m.observe(&markers(1, 0, Vec::new())).expect("markers fold");

        let at_threshold = m.report_at(Timestamp::from_nanos(500_000_000));
        assert!(at_threshold.reasons.pose_evidence_stale);
        assert!(at_threshold.reasons.marker_evidence_stale);
        assert_eq!(
            at_threshold.state,
            Some(SourceHealth {
                state: HealthState::Down,
                since: Timestamp::from_nanos(500_000_000),
            })
        );

        let below = m.report_at(Timestamp::from_nanos(499_999_999));
        assert!(!below.reasons.pose_evidence_stale);
        assert!(!below.reasons.marker_evidence_stale);
        assert_eq!(
            below.state,
            Some(SourceHealth {
                state: HealthState::Ok,
                since: Timestamp::from_nanos(0),
            })
        );
    }

    /// A refused observation leaves the monitor exactly as it was — no
    /// half-folded frame for a caller that logs the error and carries on.
    #[test]
    fn a_refused_observation_leaves_the_monitor_untouched() {
        let mut m = tracking().with_body_limit(2).expect("positive limit");
        m.observe(&poses(1, 0, vec![sample(1, 0, 1e-3), sample(2, 0, 1e-3)]))
            .expect("two bodies fit");
        let before = m.report();
        let digest_before = m.digest();

        // A frame whose *first* sample is an already-known body and whose
        // second is a third, unknown one: under a fold that checked the bound
        // sample by sample, the first would already have been folded — and the
        // frame counters advanced — before the refusal.
        let err = m
            .observe(&poses(
                2,
                8_000_000,
                vec![sample(1, 8_000_000, 4e-3), sample(3, 8_000_000, 1e-3)],
            ))
            .expect_err("the third body must be refused");
        assert_eq!(
            err,
            HealthError::TooManyBodies {
                source_id: 1,
                limit: 2
            }
        );
        assert_eq!(m.report(), before, "the refusal folded nothing");
        assert_eq!(m.digest(), digest_before);
        // Specifically: the frame was not counted and no residual landed.
        assert_eq!(m.report().continuity.frames, 1);
        assert_eq!(m.report().continuity.observations, 1);
    }

    /// A source that claims markers and reconstructs nothing, forever, is
    /// reported as reconstructing nothing — and stays `HealthState::Ok`.
    ///
    /// This is deliberate and documented on [`SourceMocapHealth::state`]: the
    /// declared [`HealthPolicy`] carries no threshold for "empty for too
    /// long", and inventing one here would be inventing a deployment value
    /// nobody declared. What the product must not do is *hide* it, and it does
    /// not: `Reported { latest: 0, empty_frames: 20 }` is a different value
    /// from [`MarkerCount::NeverReported`] and from a healthy count.
    #[test]
    fn a_source_reconstructing_no_markers_reports_the_emptiness_and_stays_ok() {
        let mut m = tracking();
        for i in 0..20_u64 {
            #[allow(clippy::cast_possible_wrap)]
            let ns = (i * 8_000_000) as i64;
            m.observe(&poses(i + 1, ns, vec![sample(ROVER, ns, 1e-3)]))
                .expect("folds");
            m.observe(&markers(i + 1, ns, Vec::new())).expect("folds");
        }
        let r = m.report();
        assert_eq!(r.state.expect("observed").state, HealthState::Ok);
        assert!(!r.reasons.any(), "no declared threshold was crossed");
        assert_eq!(
            r.markers.total,
            MarkerCount::Reported {
                latest: 0,
                min: 0,
                max: 0,
                frames: 20,
                empty_frames: 20,
            },
            "the emptiness is in the product, not only in the state"
        );
        assert_ne!(r.markers.total, MarkerCount::NeverReported);
    }

    /// A foreign payload belongs to the frame **its own `seq` names**, and it
    /// says so whichever payload of that frame is evaluated first — including
    /// when it is evaluated *before* the frame's first tracking payload.
    ///
    /// The canonical replay order of a
    /// frame that carries one is therefore `foreign, markers, poses`. A
    /// monitor that recorded the fact against whichever frame happened to be
    /// open would file it under frame *N−1*, watch the boundary wipe it, and
    /// commit a baseline that a payload of the *new* frame had already
    /// perturbed — so the live and replayed reports would disagree about
    /// `SourceHealth::since` and about the digest.
    ///
    /// The trace is hand-derived and asserted under both orders, and the whole
    /// report and digest are compared, not only the flag.
    #[test]
    fn a_foreign_payload_belongs_to_the_frame_its_seq_names_whenever_it_arrives() {
        let foreign = |seq: u64, ns: i64| Observation {
            source: SourceId::new(1),
            seq,
            stamp: Timestamp::from_nanos(ns),
            payload: Payload::Illumination(auga_core::IlluminationSample::new()),
        };
        // Three clean frames; frame 2 also carries a foreign payload.
        let run = |foreign_first: bool| {
            let mut m = tracking();
            let mut trace = Vec::new();
            for (seq, ns) in [(1_u64, 0_i64), (2, 8_000_000), (3, 16_000_000)] {
                let p = poses(seq, ns, vec![sample(ROVER, ns, 1e-3)]);
                let k = markers(seq, ns, Vec::new());
                let f = foreign(seq, ns);
                let order: Vec<&Observation> = if seq != 2 {
                    vec![&p, &k]
                } else if foreign_first {
                    vec![&f, &k, &p]
                } else {
                    vec![&p, &k, &f]
                };
                for obs in order {
                    m.observe(obs).expect("folds");
                }
                let r = m.report();
                let s = r.state.expect("observed");
                trace.push((seq, s.state, s.since.as_nanos(), r.reasons.foreign_payload));
            }
            // A foreign payload naming a frame that has already closed. It is
            // counted, and it flags nothing: the frame it is about is gone,
            // and the open frame is not the frame it names.
            m.observe(&foreign(2, 8_000_000)).expect("folds");
            (m, trace)
        };

        let (foreign_first, first_trace) = run(true);
        let (foreign_last, last_trace) = run(false);

        // Hand-derived: frame 1 is clean, frame 2 is degraded by the foreign
        // payload and by nothing else, frame 3 is clean again and says so at
        // its own instant.
        let expected = vec![
            (1, HealthState::Ok, 0, false),
            (2, HealthState::Degraded, 8_000_000, true),
            (3, HealthState::Ok, 16_000_000, false),
        ];
        assert_eq!(first_trace, expected, "the foreign payload arriving first");
        assert_eq!(last_trace, expected, "the foreign payload arriving last");

        assert_eq!(foreign_first.report(), foreign_last.report());
        assert_eq!(foreign_first.digest(), foreign_last.digest());
        // The frame scope does not touch the cumulative count, and a foreign
        // payload is still never a frame.
        let r = foreign_first.report();
        assert_eq!(
            r.continuity.foreign_payloads, 2,
            "both of them, including the one naming a closed frame"
        );
        assert_eq!(r.continuity.frames, 3);
        assert_eq!(r.continuity.observations, 6, "tracking payloads only");
        // ...and the late one did not raise a flag on frame 3, which it is not
        // about, nor reopen frame 2, which is closed.
        assert!(!r.reasons.foreign_payload);
        assert_eq!(r.state.expect("observed").state, HealthState::Ok);
        assert_eq!(
            r.state.expect("observed").since,
            Timestamp::from_nanos(16_000_000)
        );
    }

    #[test]
    fn a_foreign_frame_does_not_close_an_unseen_tracking_frame() {
        let foreign = Observation {
            source: SourceId::new(1),
            seq: 3,
            stamp: Timestamp::from_nanos(16_000_000),
            payload: Payload::Illumination(auga_core::IlluminationSample::new()),
        };
        let mut m = tracking();
        m.observe(&poses(1, 0, vec![sample(ROVER, 0, 1e-3)]))
            .expect("folds");
        m.observe(&foreign).expect("folds");
        m.observe(&poses(2, 8_000_000, vec![sample(ROVER, 8_000_000, 1e-3)]))
            .expect("folds");

        let report = m.report();
        let rover = report.body(BodyId::new(ROVER)).expect("body was seen");
        assert_eq!(rover.pose_frames, 2);
    }

    /// The other half of the boundary the test above draws: a foreign payload
    /// opening a later frame does not close an *unseen* tracking frame, but a
    /// pose frame the body table already holds is over once any later frame
    /// is open. Its repeat keeps its continuity evidence and never rewrites
    /// per-body state.
    #[test]
    fn a_repeated_pose_frame_after_a_later_foreign_frame_does_not_rewrite_body_state() {
        let foreign = Observation {
            source: SourceId::new(1),
            seq: 3,
            stamp: Timestamp::from_nanos(16_000_000),
            payload: Payload::Illumination(auga_core::IlluminationSample::new()),
        };
        let mut m = tracking();
        m.observe(&poses(1, 0, vec![sample(ROVER, 0, 1e-3)]))
            .expect("folds");
        m.observe(&foreign).expect("folds");
        m.observe(&poses(
            1,
            0,
            vec![sample(ROVER, 0, 4e-3), sample(TOOL, 0, 1e-3)],
        ))
        .expect("folds");

        let report = m.report();
        let rover = report.body(BodyId::new(ROVER)).expect("body was seen");
        assert_eq!(
            rover.pose_frames, 1,
            "the repeat is not a second pose frame"
        );
        assert_eq!(rover.valid_frames, 1);
        assert_eq!(rover.residual, Residual::Reported(1e-3));
        assert_eq!(rover.max_residual, Residual::Reported(1e-3));
        assert!(
            report.body(BodyId::new(TOOL)).is_none(),
            "a stale repeat creates no body row"
        );
        assert_eq!(report.continuity.repeated, 1, "continuity still sees it");
        assert_eq!(report.continuity.frames, 1);
    }

    #[test]
    fn a_stale_pose_repeat_after_down_does_not_rewind_the_reported_state() {
        let foreign = Observation {
            source: SourceId::new(1),
            seq: 2,
            stamp: Timestamp::from_nanos(600_000_000),
            payload: Payload::Illumination(auga_core::IlluminationSample::new()),
        };
        let mut m = tracking();
        m.observe(&poses(1, 0, vec![sample(ROVER, 0, 1e-3)]))
            .expect("folds");
        m.observe(&markers(1, 0, Vec::new())).expect("folds");
        m.observe(&foreign).expect("folds");

        let before = m.report();
        assert_eq!(before.state.expect("observed").state, HealthState::Down);
        assert!(before.reasons.pose_evidence_stale);
        assert!(before.reasons.marker_evidence_stale);
        assert_eq!(m.latest_stamp, Some(Timestamp::from_nanos(600_000_000)));

        // The foreign frame closed the held pose frame, although no later
        // tracking frame advanced continuity.last_seq. This repeat carries
        // an old stamp and must not re-evaluate the current verdict.
        m.observe(&poses(1, 0, vec![sample(ROVER, 0, 4e-3)]))
            .expect("folds");

        let after = m.report();
        assert_eq!(after.state, before.state);
        assert_eq!(after.reasons, before.reasons);
        assert_eq!(m.latest_stamp, Some(Timestamp::from_nanos(600_000_000)));
        assert_eq!(
            after.continuity.repeated, 2,
            "continuity still sees the repeat"
        );
    }

    /// A payload of an already-closed tracking frame carrying an older stamp
    /// is judged at the monitor's current instant: it cannot rewind
    /// `latest_stamp` and make stale evidence look fresh again.
    #[test]
    fn a_closed_frame_with_an_older_stamp_does_not_rewind_the_reported_state() {
        let foreign = Observation {
            source: SourceId::new(1),
            seq: 3,
            stamp: Timestamp::from_nanos(600_000_000),
            payload: Payload::Illumination(auga_core::IlluminationSample::new()),
        };
        let mut m = tracking();
        m.observe(&poses(2, 0, vec![sample(ROVER, 0, 1e-3)]))
            .expect("folds");
        m.observe(&markers(2, 0, Vec::new())).expect("folds");
        m.observe(&foreign).expect("folds");

        let before = m.report();
        assert_eq!(before.state.expect("observed").state, HealthState::Down);
        assert!(before.reasons.pose_evidence_stale);

        // Frame 1 closed when frame 2 carried tracking evidence; its stamp
        // predates everything the monitor holds.
        m.observe(&poses(1, 0, vec![sample(ROVER, 0, 1e-3)]))
            .expect("folds");

        let after = m.report();
        assert_eq!(m.latest_stamp, Some(Timestamp::from_nanos(600_000_000)));
        assert_eq!(after.state.expect("observed").state, HealthState::Down);
        assert!(after.reasons.pose_evidence_stale);
    }

    /// The frame boundary is the same boundary for *every* payload kind, and
    /// that is what the fix rests on — not a special case for the
    /// `foreign_payload` flag.
    ///
    /// Here the reason that moves is [`HealthReasons::marker_evidence_stale`],
    /// which the foreign payload has nothing to do with: the source claims
    /// markers, delivers one marker frame at *t* = 0 and none afterwards, and
    /// crosses the declared half-second staleness exactly at frame 6. A
    /// monitor that let a foreign payload of frame 6 re-evaluate — with frame
    /// 6's *instant* but frame 5's *facts* — before frame 6 opened would latch
    /// that transition against frame 5's stamp and then commit it as frame 5's
    /// verdict. Scoping only the `foreign` fact by `seq` would not close this:
    /// the transition happens with no foreign fact involved at all.
    #[test]
    fn a_foreign_payload_arriving_first_cannot_stamp_a_transition_with_the_previous_frame() {
        // A declared policy of this test's own: frames 100 ms apart are not
        // late, and half a second without evidence of a claimed kind is stale.
        let policy = HealthPolicy::new(
            5e-3,
            2,
            Duration::from_nanos(500_000_000),
            Duration::from_nanos(200_000_000),
        )
        .expect("declared policy is valid");
        let caps = [
            Capability::OpticalTracking,
            Capability::Pose,
            Capability::Markers,
        ];
        let run = |foreign_first: bool| {
            let mut m =
                MocapHealthMonitor::new(&descriptor(&caps), policy).expect("tracking descriptor");
            for seq in 1_u64..=6 {
                #[allow(clippy::cast_possible_wrap)]
                let ns = ((seq - 1) * 100_000_000) as i64;
                let p = poses(seq, ns, vec![sample(ROVER, ns, 1e-3)]);
                let f = Observation {
                    source: SourceId::new(1),
                    seq,
                    stamp: Timestamp::from_nanos(ns),
                    payload: Payload::Illumination(auga_core::IlluminationSample::new()),
                };
                // The one and only marker frame is frame 1's.
                if seq == 1 {
                    m.observe(&p).expect("folds");
                    m.observe(&markers(seq, ns, Vec::new())).expect("folds");
                } else if seq == 6 && foreign_first {
                    m.observe(&f).expect("folds");
                    m.observe(&p).expect("folds");
                } else if seq == 6 {
                    m.observe(&p).expect("folds");
                    m.observe(&f).expect("folds");
                } else {
                    m.observe(&p).expect("folds");
                }
            }
            m
        };

        let first = run(true);
        let last = run(false);
        let r = first.report();
        assert!(
            r.reasons.marker_evidence_stale,
            "half a second with no marker frame, against a claimed marker role"
        );
        assert_eq!(r.state.expect("observed").state, HealthState::Degraded);
        assert_eq!(
            r.state.expect("observed").since,
            Timestamp::from_nanos(500_000_000),
            "the transition belongs to frame 6, whose instant is 500 ms"
        );
        assert_eq!(first.report(), last.report());
        assert_eq!(first.digest(), last.digest());
    }

    /// The frame's instant is the **earliest** stamp among its payloads, not
    /// the latest and not the first-arriving one — which is what makes the
    /// instant a transition is *stamped with* a function of the frame's
    /// content rather than of which payload tripped it.
    ///
    /// That is a narrower claim than "`SourceHealth::since` is
    /// order-independent", and deliberately so: outside the precondition
    /// *whether* a transition happens is itself order-dependent, by escapes 2
    /// and 3 of the three the module docs enumerate. Here the transition is
    /// driven by a `residual_spike` — a frame-scoped fact, order-independent by
    /// construction — precisely so that the only thing under test is the
    /// instant.
    ///
    /// Nothing else pins the `min` in `enter_frame`, and it is load-bearing:
    /// replacing it with the last-arriving stamp leaves 487 tests green.
    ///
    /// This frame's two payloads deliberately carry **different** stamps, one
    /// millisecond apart, which is outside the precondition the module's
    /// order-independence property states — and the test shows exactly why the
    /// precondition is there. The transition's instant is the frame's minimum
    /// under both orders, but `longest_interval` is **not** order-independent
    /// here, because `last_frame_stamp` is the first-arriving payload's stamp
    /// rather than a minimum (documented on the field). In this pipeline the
    /// two payloads of a frame carry the same datagram's stamp, so the two
    /// quantities coincide; the asymmetry is pinned here so it cannot be
    /// forgotten.
    #[test]
    fn the_frames_instant_is_the_earliest_of_its_payloads_not_the_latest() {
        const EARLY: i64 = 8_000_000;
        const LATE: i64 = 9_000_000;
        let run = |markers_first: bool| {
            let mut m = tracking();
            m.observe(&poses(1, 0, vec![sample(ROVER, 0, 1e-3)]))
                .expect("folds");
            m.observe(&markers(1, 0, Vec::new())).expect("folds");
            // Frame 2 spikes, so it transitions and stamps `since`. Its
            // markers payload carries the earlier stamp, its poses payload the
            // later one.
            let p = poses(2, LATE, vec![sample(ROVER, LATE, 5.1e-3)]);
            let k = markers(2, EARLY, Vec::new());
            let order: [&Observation; 2] = if markers_first { [&k, &p] } else { [&p, &k] };
            for obs in order {
                m.observe(obs).expect("folds");
            }
            m
        };

        for (m, which) in [(run(false), "poses first"), (run(true), "markers first")] {
            let s = m.report().state.expect("observed");
            assert_eq!(s.state, HealthState::Degraded, "{which}");
            assert_eq!(
                s.since,
                Timestamp::from_nanos(EARLY),
                "{which}: the frame's instant is its earliest payload's, not its latest's"
            );
        }

        // ...and the documented asymmetry, stated as a fact rather than as
        // prose: the *interval* into this frame is measured from the
        // first-arriving payload, so it does depend on the order when the
        // frame's payloads disagree about the instant.
        assert_eq!(
            run(false).report().continuity.longest_interval,
            Some(Duration::from_nanos(LATE)),
        );
        assert_eq!(
            run(true).report().continuity.longest_interval,
            Some(Duration::from_nanos(EARLY)),
        );
    }

    /// **Escape 2 of the module docs' three, asserted rather than described.**
    ///
    /// A frame's *instant* is the minimum of its payloads' stamps, but the
    /// interval *into* the frame is measured from the **first-arriving**
    /// payload's stamp (`last_frame_stamp`), which is also the base for the
    /// *next* frame's interval. Two consequences, and this test pins both as
    /// divergences so neither can be quietly promoted into a stronger claim:
    ///
    /// - frame 2's two payloads straddle the declared 25 ms bound (20 ms and
    ///   30 ms after frame 1), so the frame is late under one order and not
    ///   under the other — and because [`HealthReasons::late_frame`] is a
    ///   reason, the rolled-up [`HealthState`], `since` and the digest go with
    ///   it. **This escape does not involve `reevaluate`'s `now` at all**, so
    ///   re-evaluating at the frame's instant instead of the arriving
    ///   payload's would not close it: `since` genuinely is order-dependent
    ///   outside the precondition, and no change to that one argument makes
    ///   the older, stronger wording true;
    /// - frame 3 is a single-stamp frame 50 ms in — 30 ms after frame 2's
    ///   markers payload, 20 ms after its poses payload — so it is late under
    ///   exactly the *opposite* order. That is what pins `last_frame_stamp`'s
    ///   **mechanism** rather than only its consequence: making it the frame's
    ///   minimum would make frame 3 late under both orders and leave the
    ///   poses-first run `Degraded` where it must be `Ok`.
    ///
    /// `longest_interval` is deliberately asserted **equal** under both orders
    /// here (30 ms either way, from whichever frame was the late one), so what
    /// the test shows moving is the reported state, not an interval statistic.
    #[test]
    fn the_interval_into_a_frame_is_measured_from_its_first_arriving_payload() {
        type Trace = [(HealthState, i64); 3];
        let run = |markers_first: bool| -> (MocapHealthMonitor, Trace) {
            let mut m = tracking();
            let at = |m: &MocapHealthMonitor| {
                let s = m.report().state.expect("observed");
                (s.state, s.since.as_nanos())
            };

            m.observe(&poses(1, 0, vec![sample(ROVER, 0, 1e-3)]))
                .expect("folds");
            m.observe(&markers(1, 0, Vec::new())).expect("folds");
            let s1 = at(&m);

            let k = markers(2, 20_000_000, Vec::new());
            let p = poses(2, 30_000_000, vec![sample(ROVER, 30_000_000, 1e-3)]);
            let order: [&Observation; 2] = if markers_first { [&k, &p] } else { [&p, &k] };
            for obs in order {
                m.observe(obs).expect("folds");
            }
            let s2 = at(&m);

            m.observe(&poses(3, 50_000_000, vec![sample(ROVER, 50_000_000, 1e-3)]))
                .expect("folds");
            m.observe(&markers(3, 50_000_000, Vec::new()))
                .expect("folds");
            let s3 = at(&m);

            (m, [s1, s2, s3])
        };

        let (markers_first, markers_first_trace) = run(true);
        let (poses_first, poses_first_trace) = run(false);

        // Hand-derived. Markers first: frame 2's interval is 20 ms and is not
        // late, so the state holds; frame 3's is measured from 20 ms and is
        // 30 ms, which is.
        assert_eq!(
            markers_first_trace,
            [
                (HealthState::Ok, 0),
                (HealthState::Ok, 0),
                (HealthState::Degraded, 50_000_000),
            ]
        );
        // Poses first: frame 2's interval is 30 ms and *is* late, so the state
        // moves at frame 2 — stamped with the frame's instant, 20 ms, which is
        // the minimum of its payloads' stamps and not the stamp of the payload
        // that tripped it. Frame 3's interval is then measured from 30 ms and
        // is 20 ms, which is not late, so the frame recovers.
        assert_eq!(
            poses_first_trace,
            [
                (HealthState::Ok, 0),
                (HealthState::Degraded, 20_000_000),
                (HealthState::Ok, 50_000_000),
            ]
        );

        // One late frame either way, and the same longest interval: what the
        // arrival order moved is *which* frame was late, and with it the state.
        for r in [markers_first.report(), poses_first.report()] {
            assert_eq!(r.continuity.late_frames, 1);
            assert_eq!(
                r.continuity.longest_interval,
                Some(Duration::from_nanos(30_000_000))
            );
            assert_eq!(r.continuity.repeated, 3, "one extra payload per frame");
        }
        assert_ne!(markers_first.digest(), poses_first.digest());
    }

    /// **Escape 3 of the module docs' three, asserted rather than described.**
    ///
    /// Staleness is judged at the stamp of the payload being folded — `observe`
    /// passes `obs.stamp` to `reevaluate`, not the frame's instant — so when
    /// the payloads of one frame disagree about the instant, the
    /// **last-arriving** one decides whether a staleness reason fires, and that
    /// reaches `state`, `since` and the digest.
    ///
    /// Frame 3 carries its markers payload at 599 ms and its poses payload at
    /// 601 ms, and the poses payload carries **no body**, so the last valid
    /// pose stays frame 2's at 100 ms and the declared 500 ms of staleness is
    /// crossed strictly between the two stamps. The policy declares a whole
    /// second between frames, so `late_frame` cannot be what moves — asserted,
    /// not assumed.
    ///
    /// Two things do diverge between the two orders here, and only one of them
    /// is this test's subject. Escape 2 rides along: the interval into frame 3
    /// is measured from whichever payload arrived first, so `longest_interval`
    /// is 499 ms one way and 501 ms the other. Both values are asserted below,
    /// so which assertion carries the claim is not left to be inferred — and a
    /// digest inequality is deliberately **not** asserted, because with a second
    /// field moving it would hold whether or not staleness diverged at all.
    #[test]
    fn staleness_is_judged_at_the_arriving_payloads_stamp_not_the_frames() {
        let policy = HealthPolicy::new(
            5e-3,
            2,
            Duration::from_nanos(500_000_000),
            Duration::from_nanos(1_000_000_000),
        )
        .expect("declared policy is valid");
        let caps = [
            Capability::OpticalTracking,
            Capability::Pose,
            Capability::Markers,
        ];
        let run = |poses_last: bool| {
            let mut m =
                MocapHealthMonitor::new(&descriptor(&caps), policy).expect("tracking descriptor");
            for (seq, ns) in [(1_u64, 0_i64), (2, 100_000_000)] {
                m.observe(&poses(seq, ns, vec![sample(ROVER, ns, 1e-3)]))
                    .expect("folds");
                m.observe(&markers(seq, ns, Vec::new())).expect("folds");
            }
            let k = markers(3, 599_000_000, Vec::new());
            let p = poses(3, 601_000_000, Vec::new());
            let order: [&Observation; 2] = if poses_last { [&k, &p] } else { [&p, &k] };
            for obs in order {
                m.observe(obs).expect("folds");
            }
            m
        };

        let poses_last = run(true);
        let markers_last = run(false);
        let a = poses_last.report();
        let b = markers_last.report();

        assert!(
            !a.reasons.late_frame && !b.reasons.late_frame,
            "a whole second is declared as the bound, so lateness is not what moves"
        );
        assert!(
            !a.reasons.tracking_gap && !b.reasons.tracking_gap,
            "one missing pose frame against a declared bound of two"
        );

        assert!(a.reasons.pose_evidence_stale);
        assert_eq!(a.state.expect("observed").state, HealthState::Degraded);
        assert_eq!(
            a.state.expect("observed").since,
            Timestamp::from_nanos(599_000_000),
            "poses last: staleness fires at 601 ms, stamped with the frame's instant"
        );

        assert!(!b.reasons.pose_evidence_stale);
        assert_eq!(b.state.expect("observed").state, HealthState::Ok);
        assert_eq!(
            b.state.expect("observed").since,
            Timestamp::from_nanos(0),
            "markers last: the final re-evaluation runs at 599 ms and clears it"
        );

        // The confound, asserted rather than left to be inferred: the interval
        // into frame 3 is measured from its first-arriving payload, so it
        // differs by arrival order too. That is escape 2, pinned in its own
        // right by `the_interval_into_a_frame_is_measured_from_its_first_
        // arriving_payload`; here it is recorded so that the staleness claim
        // above is visibly the one this test asserts.
        assert_eq!(
            a.continuity.longest_interval,
            Some(Duration::from_nanos(499_000_000)),
            "poses last: frame 3's interval is measured from the markers at 599 ms"
        );
        assert_eq!(
            b.continuity.longest_interval,
            Some(Duration::from_nanos(501_000_000)),
            "markers last: frame 3's interval is measured from the poses at 601 ms"
        );
    }

    /// **Escape 1 of the module docs' three, asserted rather than described.**
    ///
    /// Two payloads of one kind in one frame violate the first half of the
    /// module's precondition, and then everything that kind writes is decided
    /// by whichever of the two arrived last — not only the "latest" fields but
    /// the per-body tallies, because a body first named by the *second* poses
    /// payload was never absent from the first and so is never charged a gap.
    /// The duplication is visible either way in [`FrameContinuity::repeated`].
    #[test]
    fn two_payloads_of_one_kind_in_one_frame_are_decided_by_the_last_arriving_one() {
        // Three markers sharing one label, against seven with distinct ones, so
        // every field the module docs name for this escape — the counts *and*
        // `distinct_labels_latest` — separates the two orders.
        let list = |n: u32, distinct: bool| {
            (0..n)
                .map(|i| MarkerSample {
                    position: [0.0, 0.0, 0.0],
                    label: Some(if distinct { i } else { 1 }),
                })
                .collect::<Vec<_>>()
        };
        let two_marker_payloads = |many_last: bool| {
            let mut m = tracking();
            m.observe(&poses(1, 0, vec![sample(ROVER, 0, 1e-3)]))
                .expect("folds");
            let few = markers(1, 0, list(3, false));
            let many = markers(1, 0, list(7, true));
            let order: [&Observation; 2] = if many_last {
                [&few, &many]
            } else {
                [&many, &few]
            };
            for obs in order {
                m.observe(obs).expect("folds");
            }
            m
        };
        let many_last = two_marker_payloads(true).report().markers;
        let few_last = two_marker_payloads(false).report().markers;
        assert_eq!(many_last.total.latest(), Some(7));
        assert_eq!(many_last.labelled.latest(), Some(7));
        assert_eq!(many_last.distinct_labels_latest, Some(7));
        assert_eq!(few_last.total.latest(), Some(3));
        assert_eq!(few_last.labelled.latest(), Some(3));
        assert_eq!(few_last.distinct_labels_latest, Some(1));
        assert_ne!(
            two_marker_payloads(true).digest(),
            two_marker_payloads(false).digest()
        );

        let two_pose_payloads = |empty_last: bool| {
            let mut m = tracking();
            m.observe(&markers(1, 0, Vec::new())).expect("folds");
            let with = poses(1, 0, vec![sample(ROVER, 0, 1e-3)]);
            let without = poses(1, 0, Vec::new());
            let order: [&Observation; 2] = if empty_last {
                [&with, &without]
            } else {
                [&without, &with]
            };
            for obs in order {
                m.observe(obs).expect("folds");
            }
            m
        };
        let empty_last = two_pose_payloads(true);
        let body_last = two_pose_payloads(false);

        let a = empty_last.report();
        let rover = a.body(BodyId::new(ROVER)).expect("seen");
        assert_eq!(rover.pose_frames, 2, "seen, then absent from the repeat");
        assert_eq!(rover.gap_frames, 1);
        assert!(matches!(rover.validity, TrackingValidity::Gap { .. }));

        let b = body_last.report();
        let rover = b.body(BodyId::new(ROVER)).expect("seen");
        assert_eq!(
            rover.pose_frames, 1,
            "unknown during the empty payload, so never absent from it"
        );
        assert_eq!(rover.gap_frames, 0);
        assert!(matches!(rover.validity, TrackingValidity::Valid { .. }));

        assert_ne!(empty_last.digest(), body_last.digest());
        for r in [a, b] {
            assert_eq!(
                r.continuity.repeated, 2,
                "three tracking payloads, one frame"
            );
        }
    }

    #[test]
    fn pose_fold_counts_each_body_once_with_repeated_ids_in_a_wide_frame() {
        let mut m = tracking();
        let bodies = 128_u32;
        m.observe(&poses(
            1,
            0,
            (0..bodies).map(|body| sample(body, 0, 1e-3)).collect(),
        ))
        .expect("first frame folds");

        let mut next = Vec::new();
        for body in (0..bodies).step_by(2) {
            next.push(sample(body, 10, 1e-3));
            next.push(sample(body, 10, 2e-3));
        }
        m.observe(&poses(2, 10, next)).expect("second frame folds");

        let report = m.report();
        assert_eq!(report.continuity.duplicate_bodies, u64::from(bodies / 2));
        for body in 0..bodies {
            let health = report.body(BodyId::new(body)).expect("body was seen");
            assert_eq!(health.pose_frames, 2, "body {body}");
            if body % 2 == 0 {
                assert_eq!(health.valid_frames, 2, "body {body}");
                assert_eq!(health.gap_frames, 0, "body {body}");
            } else {
                assert_eq!(health.valid_frames, 1, "body {body}");
                assert_eq!(health.gap_frames, 1, "body {body}");
            }
        }
    }

    #[test]
    fn the_digest_moves_when_any_product_moves() {
        let base = {
            let mut m = tracking();
            m.observe(&poses(1, 0, vec![sample(ROVER, 0, 1e-3)]))
                .expect("folds");
            m.digest()
        };
        let other_residual = {
            let mut m = tracking();
            m.observe(&poses(1, 0, vec![sample(ROVER, 0, 2e-3)]))
                .expect("folds");
            m.digest()
        };
        let other_seq = {
            let mut m = tracking();
            m.observe(&poses(2, 0, vec![sample(ROVER, 0, 1e-3)]))
                .expect("folds");
            m.digest()
        };
        let with_markers = {
            let mut m = tracking();
            m.observe(&poses(1, 0, vec![sample(ROVER, 0, 1e-3)]))
                .expect("folds");
            m.observe(&markers(1, 0, Vec::new())).expect("folds");
            m.digest()
        };
        assert_ne!(base, other_residual);
        assert_ne!(base, other_seq);
        assert_ne!(base, with_markers);
    }

    /// A tracking monitor for another source, built as the registry tests
    /// need: same capabilities and policy as [`tracking`].
    fn tracking_for(source: u32) -> MocapHealthMonitor {
        let capabilities = [
            Capability::OpticalTracking,
            Capability::Pose,
            Capability::Markers,
        ];
        let d = SourceDescriptor {
            source: SourceId::new(source),
            shutter: None,
            ..descriptor(&capabilities)
        };
        MocapHealthMonitor::new(&d, policy()).expect("tracking descriptor")
    }

    #[test]
    fn policy_accessors_return_the_declared_values() {
        let p = policy();
        assert_eq!(p.residual_spike_m(), 5e-3);
        assert_eq!(p.degraded_gap_frames(), 2);
        assert_eq!(p.down_after(), Duration::from_nanos(500_000_000));
        assert_eq!(p.max_frame_interval(), Duration::from_nanos(25_000_000));
    }

    #[test]
    fn marker_health_is_observed_once_any_marker_payload_arrives() {
        assert!(!MarkerHealth::NONE.observed());
        let mut m = tracking();
        assert!(!m.report().markers.observed());
        // An empty marker frame is still a marker payload.
        m.observe(&markers(1, 0, Vec::new())).expect("folds");
        assert!(m.report().markers.observed());
    }

    /// The digest's capability encoding: one fixed bit per role, written out
    /// here as the stable table the function's contract promises.
    #[test]
    fn capability_bits_gives_each_role_its_own_stable_bit() {
        let table = [
            (Capability::OpticalTracking, 0b0_0000_0001_u16),
            (Capability::Pose, 0b0_0000_0010),
            (Capability::Markers, 0b0_0000_0100),
            (Capability::SceneMono, 0b0_0000_1000),
            (Capability::SceneRgb, 0b0_0001_0000),
            (Capability::MetricDepth, 0b0_0010_0000),
            (Capability::ReferenceVideo, 0b0_0100_0000),
            (Capability::HardwareTimestamps, 0b0_1000_0000),
            (Capability::Sync, 0b1_0000_0000),
        ];
        for (capability, bit) in table {
            assert_eq!(
                capability_bits(CapabilitySet::from_slice(&[capability])),
                bit,
                "{capability:?}"
            );
        }
        let every: Vec<Capability> = table.iter().map(|(capability, _)| *capability).collect();
        assert_eq!(capability_bits(CapabilitySet::from_slice(&every)), 0x1FF);
        assert_eq!(capability_bits(CapabilitySet::EMPTY), 0);
    }

    /// The body bound counts **distinct new** bodies: a tabled body and a
    /// body repeated within one payload are not new.
    #[test]
    fn the_body_bound_counts_only_distinct_new_bodies() {
        let mut m = tracking().with_body_limit(2).expect("positive limit");
        m.observe(&poses(1, 0, vec![sample(1, 0, 0.0)]))
            .expect("one body fits");
        m.observe(&poses(
            2,
            8_000_000,
            vec![
                sample(1, 8_000_000, 0.0),
                sample(1, 8_000_000, 0.0),
                sample(2, 8_000_000, 0.0),
            ],
        ))
        .expect("one tabled body named twice and one new body fit a limit of 2");
        assert_eq!(m.report().bodies.len(), 2);

        let mut single = tracking().with_body_limit(1).expect("positive limit");
        single
            .observe(&poses(1, 0, vec![sample(5, 0, 0.0), sample(5, 0, 0.0)]))
            .expect("one body named twice is one new body");
        assert_eq!(single.report().bodies.len(), 1);
    }

    /// The held pose frame advances with every newer poses payload. After a
    /// foreign payload opens frame 3, a repeat of pose frame 2 is stale: it
    /// adds no body and rewrites no reading.
    #[test]
    fn the_held_pose_frame_advances_so_a_later_repeat_is_stale() {
        let mut m = tracking();
        m.observe(&poses(1, 0, vec![sample(ROVER, 0, 1e-3)]))
            .expect("folds");
        m.observe(&poses(2, 8_000_000, vec![sample(ROVER, 8_000_000, 2e-3)]))
            .expect("folds");
        m.observe(&Observation {
            source: SourceId::new(1),
            seq: 3,
            stamp: Timestamp::from_nanos(16_000_000),
            payload: Payload::Illumination(auga_core::IlluminationSample::new()),
        })
        .expect("folds");
        m.observe(&poses(
            2,
            8_000_000,
            vec![
                sample(ROVER, 8_000_000, 9e-3),
                sample(TOOL, 8_000_000, 1e-3),
            ],
        ))
        .expect("folds");

        let r = m.report();
        assert_eq!(
            r.bodies.iter().map(|b| b.body).collect::<Vec<_>>(),
            vec![BodyId::new(ROVER)],
            "a stale repeat must not table a new body"
        );
        assert_eq!(r.bodies[0].residual, Residual::Reported(2e-3));
        assert_eq!(r.bodies[0].pose_frames, 2);
        assert_eq!(r.continuity.duplicate_bodies, 0);
    }

    /// A poses payload for a closed frame folds nothing but its duplicate
    /// count: one body named twice among three samples is one duplicate.
    #[test]
    fn a_closed_frame_counts_each_repeated_body_once() {
        let mut m = tracking();
        m.observe(&poses(1, 0, vec![sample(ROVER, 0, 1e-3)]))
            .expect("folds");
        m.observe(&poses(2, 8_000_000, vec![sample(ROVER, 8_000_000, 1e-3)]))
            .expect("folds");
        m.observe(&poses(
            1,
            0,
            vec![
                sample(ROVER, 0, 1e-3),
                sample(ROVER, 0, 1e-3),
                sample(TOOL, 0, 1e-3),
            ],
        ))
        .expect("a closed frame folds");

        let r = m.report();
        assert_eq!(r.continuity.duplicate_bodies, 1);
        assert_eq!(r.continuity.out_of_order, 1);
        assert!(r.bodies.iter().all(|b| b.body != BodyId::new(TOOL)));
    }

    /// An empty poses payload for a closed frame repeats no body: the
    /// duplicate count stays zero (the scratch for it is empty).
    #[test]
    fn an_empty_closed_frame_counts_no_duplicates() {
        let mut m = tracking();
        m.observe(&poses(1, 0, vec![sample(ROVER, 0, 1e-3)]))
            .expect("folds");
        m.observe(&poses(2, 8_000_000, vec![sample(ROVER, 8_000_000, 1e-3)]))
            .expect("folds");
        m.observe(&poses(1, 0, Vec::new()))
            .expect("an empty closed frame folds");

        let r = m.report();
        assert_eq!(r.continuity.duplicate_bodies, 0);
        assert_eq!(r.continuity.out_of_order, 1);
    }

    #[test]
    fn registry_accessors_track_registered_sources() {
        let mut registry = MocapHealthRegistry::new();
        assert!(registry.is_empty());
        assert_eq!(registry.len(), 0);
        assert!(registry.get(SourceId::new(1)).is_none());

        registry.insert(tracking_for(1));
        registry.insert(tracking_for(2));
        assert!(!registry.is_empty());
        assert_eq!(registry.len(), 2);
        assert_eq!(
            registry.get(SourceId::new(2)).expect("registered").source(),
            SourceId::new(2)
        );
        assert!(registry.get(SourceId::new(3)).is_none());
        assert!(registry.get_mut(SourceId::new(3)).is_none());

        registry
            .get_mut(SourceId::new(1))
            .expect("registered")
            .observe(&poses(1, 0, vec![sample(ROVER, 0, 1e-3)]))
            .expect("folds");
        let frames = |registry: &MocapHealthRegistry, source: u32| {
            registry
                .get(SourceId::new(source))
                .expect("registered")
                .report()
                .continuity
                .frames
        };
        assert_eq!(frames(&registry, 1), 1);
        assert_eq!(frames(&registry, 2), 0);
    }

    #[test]
    fn registry_routes_replayed_observations_and_ignores_clock_events() {
        let mut registry = MocapHealthRegistry::new();
        registry.insert(tracking_for(1));
        registry
            .observe_event(&SessionEvent::Observation(poses(
                1,
                0,
                vec![sample(ROVER, 0, 1e-3)],
            )))
            .expect("routes to source 1");
        let report = registry.get(SourceId::new(1)).expect("registered").report();
        assert_eq!(report.continuity.frames, 1);
        assert_eq!(report.bodies.len(), 1);

        let before = registry.digest();
        registry
            .observe_event(&SessionEvent::Clock {
                source: SourceId::new(1),
                model: auga_core::ClockModel {
                    offset: Duration::from_nanos(17),
                    drift_ppm: 2.0,
                    confidence: auga_core::Probability::new(0.75).expect("valid probability"),
                    updated: Timestamp::from_nanos(123),
                },
            })
            .expect("a clock event is ignored");
        assert_eq!(registry.digest(), before);

        let mut stray = poses(2, 8_000_000, vec![sample(ROVER, 8_000_000, 1e-3)]);
        stray.source = SourceId::new(9);
        assert_eq!(
            registry.observe_event(&SessionEvent::Observation(stray)),
            Err(HealthError::UnknownSource { source_id: 9 })
        );
    }

    #[test]
    fn registry_digest_hashes_the_source_count_and_every_report() {
        // FNV-1a 64 (offset basis 0xcbf29ce484222325, prime 0x100000001b3)
        // over the empty table: only the source count 0, fed as eight
        // little-endian zero bytes.
        let mut empty = 0xcbf2_9ce4_8422_2325_u64;
        for byte in 0_u64.to_le_bytes() {
            empty ^= u64::from(byte);
            empty = empty.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let mut registry = MocapHealthRegistry::new();
        assert_eq!(registry.digest(), empty);

        registry.insert(tracking_for(1));
        let registered = registry.digest();
        assert_ne!(registered, empty);
        registry
            .observe(&poses(1, 0, vec![sample(ROVER, 0, 1e-3)]))
            .expect("folds");
        assert_ne!(registry.digest(), registered);
    }

    #[test]
    fn scratch_reservation_failure_is_reported_not_aborted() {
        // `usize::MAX` u32 entries overflow the address space, so the
        // reservation itself fails (capacity overflow) without allocating.
        assert_eq!(sorted_scratch(core::iter::empty::<u32>(), usize::MAX), None);
    }

    #[test]
    fn scratch_is_sorted_and_takes_only_the_declared_count() {
        assert_eq!(
            sorted_scratch([3_u32, 1, 2, 1].into_iter(), 4),
            Some(vec![1, 1, 2, 3])
        );
        assert_eq!(
            sorted_scratch([3_u32, 1, 2].into_iter(), 2),
            Some(vec![1, 3])
        );
    }

    #[test]
    fn distinct_counting_over_sorted_values() {
        assert_eq!(count_distinct_sorted::<u32>(&[]), 0);
        assert_eq!(count_distinct_sorted(&[5_u32]), 1);
        assert_eq!(count_distinct_sorted(&[1_u32, 1, 2, 3, 3, 3]), 3);
    }
}
