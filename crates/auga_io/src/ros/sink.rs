//! Per-sink ROS rates, publisher seam, and loss accounting.
//!
//! Each sink gates on caller-supplied session timestamps and makes at most one
//! publisher call per due offer. Rate skips are not drops. `WouldBlock` is a
//! due update refused at handoff and increments `dropped`; the gate records
//! every due attempt, including a refusal. Before counter saturation:
//!
//! ```text
//! emitted + dropped + encoding_failures + transport_failures == due attempts
//! offered == due attempts + skipped_by_rate + skipped_non_monotonic
//! ```
//!
//! These counters cover losses reported by the publisher; a silent transport
//! discard is not counted. Publishers must return promptly. The Zenoh
//! publisher queues work for a dedicated thread, while
//! [`BoundedQueuePublisher`] is an in-process test implementation.
//!
//! [`RosSink`] provides rate gating and accounting but is product-agnostic.
//! [`DemRosSink`] carries the DEM window and frame needed to implement the core
//! `Sink` seam. The dense conversion is bounded by the configured window but allocates five
//! buffers per due offer on the caller's thread.
//!
//! ## Matching a product downstream
//!
//! An empty match fails because `Product` has variants and is non-exhaustive.
//! ```compile_fail,E0004
//! // error[E0004]: non-exhaustive patterns: `_` not covered
//! fn emit(product: &auga_core::Product) -> u8 {
//!     match *product {}
//! }
//! ```
//!
//! Matching only the DEM also fails.
//!
//! ```compile_fail,E0004
//! use auga_core::{DemProduct, Product, ProductKind};
//!
//! fn kind_of(product: &Product) -> ProductKind {
//!     match product {
//!         Product::Dem(_) => ProductKind::Dem,
//!     }
//! }
//! let dem = Product::Dem(DemProduct::new(Vec::new()).unwrap());
//! assert_eq!(kind_of(&dem), ProductKind::Dem);
//! ```
//!
//! The same match compiles with a wildcard. The added arm is the
//! only change to the example, which isolates the exhaustiveness check.
//!
//! ```
//! use auga_core::{DemProduct, Product, ProductKind};
//!
//! fn kind_of(product: &Product) -> ProductKind {
//!     match product {
//!         Product::Dem(_) => ProductKind::Dem,
//!         other => other.kind(),
//!     }
//! }
//! let dem = Product::Dem(DemProduct::new(Vec::new()).unwrap());
//! assert_eq!(kind_of(&dem), ProductKind::Dem);
//! ```
//!
//! ## The seam, end to end, in one doctest
//!
//! A DEM sink can inspect a real product through the core `Sink` trait.
//!
//! ```
//! use auga_core::{
//!     DemCell, DemColumn, DemProduct, NonEmptySourceMask, Duration, PositiveFinite, Product,
//!     ProductKind, Rate, Sink, SinkError, SurfaceEstimate, Timestamp,
//! };
//!
//! /// Records every height it is handed. Nothing is fabricated: an
//! /// `Unobserved` column contributes no entry at all.
//! #[derive(Default)]
//! struct HeightProbe {
//!     received: Vec<(DemColumn, f32)>,
//! }
//! impl Sink for HeightProbe {
//!     fn accepts(&self) -> ProductKind { ProductKind::Dem }
//!     fn rate(&self) -> Rate { Rate::from_hz(1.0).expect("positive") }
//!     fn emit(&mut self, product: &Product, _t: Timestamp) -> Result<(), SinkError> {
//!         if let Product::Dem(dem) = product {
//!             for (column, cell) in dem.cells() {
//!                 if let Some(estimate) = cell.estimate() {
//!                     self.received.push((*column, estimate.height));
//!                 }
//!             }
//!         }
//!         Ok(())
//!     }
//! }
//!
//! let dem = DemProduct::new(vec![
//!     (DemColumn::new(0, 0), DemCell::Observed {
//!         estimate: SurfaceEstimate {
//!             height: 0.25,
//!             sigma: PositiveFinite::new(0.01_f32).unwrap(),
//!             sources: NonEmptySourceMask::new(0b1).unwrap(),
//!         },
//!         age: Duration::ZERO,
//!     }),
//!     (DemColumn::new(0, 1), DemCell::Unobserved {
//!         reason: auga_core::UnobservedReason::NoCrossing,
//!     }),
//! ])
//! .unwrap();
//!
//! let mut probe = HeightProbe::default();
//! {
//!     // Driven through the trait object: the seam, not the concrete type.
//!     let sink: &mut dyn Sink = &mut probe;
//!     assert_eq!(sink.accepts(), ProductKind::Dem);
//!     sink.emit(&Product::Dem(dem), Timestamp::ORIGIN).unwrap();
//! }
//! // The observed column arrived with its measured height; the unobserved
//! // one contributed nothing at all — no zero, no NaN, no row.
//! assert_eq!(probe.received, vec![(DemColumn::new(0, 0), 0.25)]);
//! ```

use std::collections::VecDeque;

use auga_core::{Duration, Product, ProductKind, Rate, Sink, SinkError, Timestamp};

use super::grid_map::{DemWindow, grid_map};
use super::msg::{DiagnosticArray, GridMap, PointCloud2};
use super::{RosEncodeError, header};

/// This enum contains standard ROS message types only, so stock ROS
/// consumers do not need a project-specific message package.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum RosMessage {
    /// The DEM compatibility view.
    GridMap(GridMap),
    /// The zero-crossing point cloud.
    PointCloud2(PointCloud2),
    /// The health report.
    DiagnosticArray(DiagnosticArray),
}

impl RosMessage {
    /// The upstream message type name, e.g. `"grid_map_msgs/msg/GridMap"`.
    #[must_use]
    pub const fn type_name(&self) -> &'static str {
        match self {
            Self::GridMap(_) => "grid_map_msgs/msg/GridMap",
            Self::PointCloud2(_) => "sensor_msgs/msg/PointCloud2",
            Self::DiagnosticArray(_) => "diagnostic_msgs/msg/DiagnosticArray",
        }
    }

    /// Which [`ProductKind`] this message is the compatibility view of.
    #[must_use]
    pub const fn product_kind(&self) -> ProductKind {
        match self {
            Self::GridMap(_) => ProductKind::Dem,
            Self::PointCloud2(_) => ProductKind::PointCloud,
            Self::DiagnosticArray(_) => ProductKind::Health,
        }
    }
}

/// Why a publisher could not take a message.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum PublishError {
    /// The peer is not draining and handing off this message would require
    /// waiting. The sink treats this report as a dropped due update.
    #[error("publisher would block: the peer is not draining")]
    WouldBlock,
    /// The message could not be encoded for the transport's wire format.
    #[error("message encoding failed: {0}")]
    Encode(String),
    /// The transport failed outright.
    #[error("publish failed: {0}")]
    Failed(String),
}

/// Synchronous publisher seam. Implementations must return promptly; return
/// [`PublishError::WouldBlock`] when immediate handoff is unavailable.
///
/// The trait cannot enforce non-blocking behavior. [`BoundedQueuePublisher`]
/// is the in-process implementation; [`ZenohRosPublisher`](crate::ros::transport::ZenohRosPublisher)
/// sends through Zenoh.
pub trait RosPublisher {
    /// Hands one message to the transport. Implementations must return
    /// promptly without blocking; the trait cannot enforce this requirement.
    ///
    /// # Errors
    ///
    /// [`PublishError::WouldBlock`] when the peer is not draining;
    /// [`PublishError::Encode`] on an output encoding refusal and
    /// [`PublishError::Failed`] on a hard transport failure.
    fn try_publish(&mut self, message: &RosMessage) -> Result<(), PublishError>;
}

/// What [`RateGate::decide`] concluded about one instant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateDecision {
    /// The sink's period has elapsed: it is due to publish.
    Due,
    /// Too soon at this sink's own rate.
    NotYet,
    /// `t` precedes the last emission. The session timeline is monotone, so this is a caller inconsistency; the gate refuses
    /// rather than publishing out of order or rewinding itself.
    NonMonotonic,
}

/// A sink's own emission clock — with no clock in it.
///
/// The period is `1/rate` rounded to whole nanoseconds, at least 1 ns and
/// at most [`i64::MAX`] ns, so every [`Rate`] maps to a usable period
/// without a panic or a zero-period busy loop.
///
/// ```
/// use auga_core::{Rate, Timestamp};
/// use auga_io::ros::sink::{GateDecision, RateGate};
///
/// let mut gate = RateGate::new(Rate::from_hz(10.0).unwrap());
/// assert_eq!(gate.period().as_nanos(), 100_000_000);
/// let t0 = Timestamp::from_nanos(0);
/// assert_eq!(gate.decide(t0), GateDecision::Due, "the first offer is always due");
/// gate.record(t0);
/// assert_eq!(gate.decide(Timestamp::from_nanos(99_999_999)), GateDecision::NotYet);
/// assert_eq!(gate.decide(Timestamp::from_nanos(100_000_000)), GateDecision::Due);
/// assert_eq!(gate.decide(Timestamp::from_nanos(-1)), GateDecision::NonMonotonic);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RateGate {
    period: Duration,
    last: Option<Timestamp>,
}

impl RateGate {
    /// A gate for `rate`. Nothing has been emitted yet, so the first offer
    /// at any instant is [`GateDecision::Due`].
    #[must_use]
    pub fn new(rate: Rate) -> Self {
        Self {
            period: Duration::from_nanos(period_nanos(rate.hz())),
            last: None,
        }
    }

    /// The emission period.
    #[must_use]
    pub const fn period(&self) -> Duration {
        self.period
    }

    /// The instant of the last **due attempt** this gate recorded.
    #[must_use]
    pub const fn last_attempt(&self) -> Option<Timestamp> {
        self.last
    }

    /// Whether `t` is due, too soon, or before the last recorded attempt.
    /// A pure function of `(period, last, t)`.
    #[must_use]
    pub fn decide(&self, t: Timestamp) -> GateDecision {
        let Some(last) = self.last else {
            return GateDecision::Due;
        };
        // `Timestamp::checked_duration_since` returns a **signed** span and
        // fails only on i64 overflow, so the backwards case has to be
        // decided by ordering — a negative span silently compares as "less
        // than the period", i.e. as merely early, which is exactly the bug
        // this branch exists to prevent.
        if t < last {
            return GateDecision::NonMonotonic;
        }
        match t.checked_duration_since(last) {
            // `t >= last`, so an overflow means the forward span exceeds
            // `i64::MAX` ns, and with it every period.
            None => GateDecision::Due,
            Some(elapsed) if elapsed < self.period => GateDecision::NotYet,
            Some(_) => GateDecision::Due,
        }
    }

    /// Records a due attempt at `t` (see the [module docs](self) on why an
    /// unsuccessful due attempt is recorded too).
    pub const fn record(&mut self, t: Timestamp) {
        self.last = Some(t);
    }
}

/// `1/hz` in whole nanoseconds, clamped to `1..=i64::MAX` — total, and
/// never zero (a zero period would make every offer due and turn a rate
/// into a no-op).
fn period_nanos(hz: f64) -> i64 {
    let ns = 1e9_f64 / hz;
    if !ns.is_finite() {
        return i64::MAX;
    }
    let rounded = ns.round();
    if rounded < 1.0 {
        return 1;
    }
    #[allow(clippy::cast_precision_loss)]
    if rounded >= i64::MAX as f64 {
        return i64::MAX;
    }
    #[allow(clippy::cast_possible_truncation)] // bounded above and below on the two lines before
    let nanos = rounded as i64;
    nanos
}

/// Everything one sink has done, counted — never estimated, never reset.
///
/// See the [module docs](self) for the accounting identity these fields
/// satisfy and for why `skipped_by_rate` is not a drop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SinkStats {
    /// Products offered to this sink.
    pub offered: u64,
    /// Due offers for which the publisher returned `Ok(())`; this does not
    /// confirm delivery to a peer.
    pub emitted: u64,
    /// Offers the sink was not due to publish at its own rate.
    pub skipped_by_rate: u64,
    /// Offers whose timestamp preceded the last recorded attempt.
    pub skipped_non_monotonic: u64,
    /// **This counts refusals a publisher *reports*.** It is incremented on
    /// [`PublishError::WouldBlock`] and on nothing else, so a transport that
    /// loses a sample without saying so leaves it at `0`.
    /// [`ZenohRosPublisher`](crate::ros::transport::ZenohRosPublisher) is
    /// such a transport: zenoh 1.10 has no `try_put`, `CongestionControl::Drop`
    /// is the only total form of `put`, and it returns no signal when the
    /// transmission queue discards a sample — so on that publisher this
    /// field reads `0` whether or not anything was lost. The measured
    /// disclosure is in that module's *"Non-blocking, and what this
    /// implementation can and cannot report"* section.
    /// [`BoundedQueuePublisher`] does report the refusal, and there this
    /// count is exact until its saturating counter reaches `u64::MAX`.
    pub dropped: u64,
    /// Due updates refused because the message could not be encoded for the
    /// output wire format.
    pub encoding_failures: u64,
    /// Due updates lost to a hard transport failure.
    pub transport_failures: u64,
}

impl SinkStats {
    /// Updates this sink was due to publish (`emitted + dropped +
    /// encoding_failures + transport_failures`).
    #[must_use]
    pub const fn due(&self) -> u64 {
        self.emitted
            .saturating_add(self.dropped)
            .saturating_add(self.encoding_failures)
            .saturating_add(self.transport_failures)
    }

    /// Whether every offer is accounted for by exactly one outcome — the
    /// identity the [module docs](self) state, while the counters have not
    /// saturated. A false result may indicate an uncounted outcome, but once
    /// a counter saturates this check cannot establish an exact count.
    ///
    /// **Read what this closes over: offers, not deliveries.** It is
    /// arithmetic over the counters this sink incremented, so it is `true`
    /// when every offer has one outcome *here*. With
    /// [`ZenohRosPublisher`](crate::ros::transport::ZenohRosPublisher) it is
    /// `true` unconditionally, because [`dropped`](Self::dropped) cannot
    /// move on that transport. A consumer of
    /// [`sink_status`](crate::ros::diagnostics::sink_status)'s
    /// `accounting_closed` key must read it as *"this sink's own accounting
    /// is consistent"*, not as confirmation of delivery.
    #[must_use]
    pub const fn accounts_for_every_offer(&self) -> bool {
        self.offered
            == self
                .due()
                .saturating_add(self.skipped_by_rate)
                .saturating_add(self.skipped_non_monotonic)
    }
}

/// What one [`RosSink::offer`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EmitOutcome {
    /// The publisher returned `Ok(())`; delivery to a peer is not confirmed.
    Emitted,
    /// The offered message represents a different product kind from this
    /// sink. Rejected before rate accounting or any publisher call.
    RejectedKind,
    /// Not due at this sink's own rate.
    SkippedByRate,
    /// The offer's timestamp preceded the last recorded attempt.
    SkippedNonMonotonic,
    /// Due, offered once, refused for backpressure — **counted**, and the
    /// caller is not asked to wait.
    Dropped,
    /// Due, offered once, hard transport failure.
    TransportFailed,
    /// Due, offered once, but refused while encoding for the transport.
    EncodeFailed(String),
}

impl EmitOutcome {
    /// Whether the message reached the publisher.
    #[must_use]
    pub fn is_emitted(&self) -> bool {
        matches!(self, Self::Emitted)
    }

    /// Whether a **due** update was lost (backpressure or transport
    /// failure or encoding refusal) — as opposed to never having been due.
    #[must_use]
    pub fn is_lost(&self) -> bool {
        matches!(
            self,
            Self::Dropped | Self::TransportFailed | Self::EncodeFailed(_)
        )
    }
}

/// A ROS 2 compatibility sink: one product kind, one rate, one publisher.
///
/// See the [module docs](self) for the emission contract. Fan-out to
/// several topics is composition — several sinks — not a wider type.
#[derive(Debug, Clone)]
pub struct RosSink<P> {
    name: String,
    kind: ProductKind,
    rate: Rate,
    gate: RateGate,
    publisher: P,
    stats: SinkStats,
}

impl<P: RosPublisher> RosSink<P> {
    /// A sink named `name`, consuming `kind` at `rate`, publishing through
    /// `publisher`.
    pub fn new(name: impl Into<String>, kind: ProductKind, rate: Rate, publisher: P) -> Self {
        Self {
            name: name.into(),
            kind,
            rate,
            gate: RateGate::new(rate),
            publisher,
            stats: SinkStats::default(),
        }
    }

    /// The sink's name, as it appears in its `DiagnosticStatus`.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The product kind this sink consumes.
    #[must_use]
    pub const fn accepts(&self) -> ProductKind {
        self.kind
    }

    /// The sink's own configured rate.
    #[must_use]
    pub const fn rate(&self) -> Rate {
        self.rate
    }

    /// The rate gate (its period is the sink's emission period).
    #[must_use]
    pub const fn gate(&self) -> &RateGate {
        &self.gate
    }

    /// Everything this sink has counted.
    #[must_use]
    pub const fn stats(&self) -> SinkStats {
        self.stats
    }

    /// The publisher, borrowed.
    pub const fn publisher(&self) -> &P {
        &self.publisher
    }

    /// The publisher, borrowed mutably (drain it, inspect it).
    pub const fn publisher_mut(&mut self) -> &mut P {
        &mut self.publisher
    }

    /// Offers one message stamped `t`.
    ///
    /// Performs **at most one** [`RosPublisher::try_publish`] call. Never
    /// retries or drains a queue. The call is synchronous and may have the
    /// behavior of its transport; a stalled peer is not necessarily reported
    /// as a refused hand-off. A message whose [`RosMessage::product_kind`]
    /// differs from this sink's kind is rejected before rate accounting or
    /// any publisher call; it does not count as an offered message.
    pub fn offer(&mut self, message: &RosMessage, t: Timestamp) -> EmitOutcome {
        if message.product_kind() != self.kind {
            return EmitOutcome::RejectedKind;
        }
        if let Some(outcome) = self.prepare_offer(t) {
            return outcome;
        }
        self.stats.offered = self.stats.offered.saturating_add(1);
        self.publish_due(message, t)
    }

    /// Returns a skipped outcome when the rate gate rejects this instant.
    /// Skipped offers are counted here.
    fn prepare_offer(&mut self, t: Timestamp) -> Option<EmitOutcome> {
        match self.gate.decide(t) {
            GateDecision::NonMonotonic => {
                self.stats.offered = self.stats.offered.saturating_add(1);
                self.stats.skipped_non_monotonic =
                    self.stats.skipped_non_monotonic.saturating_add(1);
                Some(EmitOutcome::SkippedNonMonotonic)
            }
            GateDecision::NotYet => {
                self.stats.offered = self.stats.offered.saturating_add(1);
                self.stats.skipped_by_rate = self.stats.skipped_by_rate.saturating_add(1);
                Some(EmitOutcome::SkippedByRate)
            }
            GateDecision::Due => None,
        }
    }

    /// Publishes one offer already admitted by `prepare_offer`.
    fn publish_due(&mut self, message: &RosMessage, t: Timestamp) -> EmitOutcome {
        // The single hand-off attempt. Whatever it returns, the gate records
        // the due instant (module docs).
        let result = self.publisher.try_publish(message);
        self.gate.record(t);
        match result {
            Ok(()) => {
                self.stats.emitted = self.stats.emitted.saturating_add(1);
                EmitOutcome::Emitted
            }
            Err(PublishError::WouldBlock) => {
                self.stats.dropped = self.stats.dropped.saturating_add(1);
                EmitOutcome::Dropped
            }
            Err(PublishError::Encode(error)) => {
                self.stats.encoding_failures = self.stats.encoding_failures.saturating_add(1);
                EmitOutcome::EncodeFailed(error)
            }
            Err(PublishError::Failed(_)) => {
                self.stats.transport_failures = self.stats.transport_failures.saturating_add(1);
                EmitOutcome::TransportFailed
            }
        }
    }

    /// [`offer`](Self::offer) reported as the frozen seam's
    /// [`SinkError`].
    ///
    /// # Errors
    ///
    /// [`SinkError::Dropped`] carrying the running drop count when a due
    /// update was shed under backpressure; [`SinkError::Encode`] when the
    /// publisher refuses to encode the message for its output format (for
    /// example, CDR encoding), counted in
    /// [`SinkStats::encoding_failures`]; [`SinkError::Transport`] on a hard
    /// failure or when the message kind does not match this sink. Rate
    /// decimation is **not** an error. A kind mismatch is rejected before
    /// rate accounting and publication; `Transport` is used because the
    /// frozen [`SinkError`] seam has no invalid-message variant, and its
    /// message identifies the mismatch and says nothing was published.
    pub fn emit_message(&mut self, message: &RosMessage, t: Timestamp) -> Result<(), SinkError> {
        match self.offer(message, t) {
            EmitOutcome::Emitted
            | EmitOutcome::SkippedByRate
            | EmitOutcome::SkippedNonMonotonic => Ok(()),
            EmitOutcome::RejectedKind => Err(SinkError::Transport(format!(
                "{}: sink accepts {:?}, offered {:?}; nothing published",
                self.name,
                self.kind,
                message.product_kind()
            ))),
            EmitOutcome::Dropped => Err(SinkError::Dropped {
                dropped: self.stats.dropped,
            }),
            EmitOutcome::TransportFailed => Err(SinkError::Transport(format!(
                "{}: {} transport failure(s)",
                self.name, self.stats.transport_failures
            ))),
            EmitOutcome::EncodeFailed(error) => Err(SinkError::Encode(error)),
        }
    }
}

/// A bounded in-process queue standing in for a transport.
///
/// A full queue is a peer that is not draining:
/// `try_publish` returns [`PublishError::WouldBlock`] immediately.
///
/// Capacity `0` is legal and is the harshest stall available: every
/// hand-off is refused.
///
/// That is irrelevant for an
/// in-process stand-in whose only job is to accept or refuse, and it keeps
/// this type free of interior mutability and of any ownership transfer the
/// tests would have to reason about. A real zenoh publisher copying a whole
/// DEM per offer on the integrator's thread would be doing unbounded work
/// on the path the contract requires to be non-blocking; it should take the
/// message by value or behind a shared handle, or serialise once into a
/// buffer it owns. The trait signature (`&RosMessage`) does not force the
/// clone — the choice is this implementation's alone.
#[derive(Debug, Clone, Default)]
pub struct BoundedQueuePublisher {
    capacity: usize,
    queue: VecDeque<RosMessage>,
    attempts: u64,
    refusals: u64,
}

impl BoundedQueuePublisher {
    /// A publisher holding at most `capacity` undrained messages.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            queue: VecDeque::new(),
            attempts: 0,
            refusals: 0,
        }
    }

    /// The capacity.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Undrained messages.
    #[must_use]
    pub fn len(&self) -> usize {
        self.queue.len()
    }

    /// Whether nothing is queued.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    /// Whether the next hand-off will be refused.
    #[must_use]
    pub fn is_full(&self) -> bool {
        self.queue.len() >= self.capacity
    }

    /// How many times `try_publish` was called — the instrument that shows
    /// a sink makes **one** attempt per due offer and never retries.
    #[must_use]
    pub const fn attempts(&self) -> u64 {
        self.attempts
    }

    /// How many of those attempts were refused.
    #[must_use]
    pub const fn refusals(&self) -> u64 {
        self.refusals
    }

    /// Takes the oldest queued message, as a draining peer would.
    pub fn drain_one(&mut self) -> Option<RosMessage> {
        self.queue.pop_front()
    }

    /// Takes every queued message, oldest first.
    pub fn drain_all(&mut self) -> Vec<RosMessage> {
        self.queue.drain(..).collect()
    }
}

impl RosPublisher for BoundedQueuePublisher {
    fn try_publish(&mut self, message: &RosMessage) -> Result<(), PublishError> {
        self.attempts = self.attempts.saturating_add(1);
        if self.is_full() {
            self.refusals = self.refusals.saturating_add(1);
            return Err(PublishError::WouldBlock);
        }
        self.queue.push_back(message.clone());
        Ok(())
    }
}

/// Adapts DEM products to GridMap messages through the core [`Sink`] seam.
///
/// Unsupported kinds return an error without incrementing either counter.
/// Publisher-side encoding
/// failures are counted in `SinkStats::encoding_failures`; backpressure and
/// transport errors map to their matching [`SinkError`] cases. Due offers
/// allocate five buffers sized to the fixed window: bounded work, with
/// allocation on the caller's thread.
#[derive(Debug, Clone)]
pub struct DemRosSink<P> {
    inner: RosSink<P>,
    window: DemWindow,
    frame_id: String,
    refused: u64,
}

impl<P: RosPublisher> DemRosSink<P> {
    /// A DEM sink named `name`, publishing `window` at `rate` into
    /// `frame_id` through `publisher`.
    ///
    /// The window carries the map's voxel size, so it is what gives the
    /// published grid its metric scale; [`auga_core::DemColumn`] is a
    /// lattice coordinate and the product itself carries no world scale.
    ///
    /// # Errors
    ///
    /// [`RosEncodeError::EmptyFrameId`] when `frame_id` is empty;
    /// [`RosEncodeError::NulFrameId`] when `frame_id` contains a NUL byte —
    /// frame-less compatibility topic is not usable and guessing a frame
    /// would be fabrication.
    pub fn new(
        name: impl Into<String>,
        rate: Rate,
        window: DemWindow,
        frame_id: impl Into<String>,
        publisher: P,
    ) -> Result<Self, RosEncodeError> {
        let frame_id: String = frame_id.into();
        if frame_id.is_empty() {
            return Err(RosEncodeError::EmptyFrameId);
        }
        if frame_id.contains('\0') {
            return Err(RosEncodeError::NulFrameId);
        }
        Ok(Self {
            inner: RosSink::new(name, ProductKind::Dem, rate, publisher),
            window,
            frame_id,
            refused: 0,
        })
    }

    /// The wrapped rate/drop-accounting sink.
    #[must_use]
    pub const fn sink(&self) -> &RosSink<P> {
        &self.inner
    }

    /// The published rectangle.
    #[must_use]
    pub const fn window(&self) -> &DemWindow {
        &self.window
    }

    /// The TF frame every published header names.
    #[must_use]
    pub fn frame_id(&self) -> &str {
        &self.frame_id
    }

    /// Disjoint from [`stats`](Self::stats): a refused product never reached
    /// the publisher and was never offered. A product of an unaccepted kind
    /// is refused *without* being counted here — see *Two counters* on
    /// [`DemRosSink`].
    #[must_use]
    pub const fn refused(&self) -> u64 {
        self.refused
    }

    /// Everything the wrapped sink has counted.
    #[must_use]
    pub const fn stats(&self) -> SinkStats {
        self.inner.stats()
    }

    /// The publisher, borrowed.
    pub const fn publisher(&self) -> &P {
        self.inner.publisher()
    }

    /// The publisher, borrowed mutably (drain it, inspect it).
    pub const fn publisher_mut(&mut self) -> &mut P {
        self.inner.publisher_mut()
    }

    /// Encodes `dem` for this sink's window at instant `t`, or says why
    /// it could not. Split out of [`Sink::emit`] so the refusal path is
    /// reachable from a test without a trait object.
    fn encode(
        &self,
        dem: &auga_core::DemProduct,
        t: Timestamp,
    ) -> Result<RosMessage, RosEncodeError> {
        let header = header(t, &self.frame_id)?;
        grid_map(&self.window, dem.cells(), header).map(RosMessage::GridMap)
    }
}

impl<P: RosPublisher + Send> Sink for DemRosSink<P> {
    fn accepts(&self) -> ProductKind {
        self.inner.accepts()
    }

    fn rate(&self) -> Rate {
        self.inner.rate()
    }

    fn emit(&mut self, product: &Product, t: Timestamp) -> Result<(), SinkError> {
        let Product::Dem(dem) = product else {
            // `Product` is `#[non_exhaustive]` and today has exactly one
            // variant, so no value reaches this arm. It exists because the
            // next variant will, and it refuses rather than guessing.
            return Err(SinkError::Transport(format!(
                "{}: accepts {:?} and was handed a {:?} product; nothing was published",
                self.inner.name(),
                self.accepts(),
                product.kind(),
            )));
        };
        if let Some(outcome) = self.inner.prepare_offer(t) {
            return match outcome {
                EmitOutcome::Emitted
                | EmitOutcome::SkippedByRate
                | EmitOutcome::SkippedNonMonotonic => Ok(()),
                EmitOutcome::RejectedKind => Err(SinkError::Transport(format!(
                    "{}: internal DEM encoding produced a mismatched message; nothing published",
                    self.inner.name()
                ))),
                EmitOutcome::Dropped => Err(SinkError::Dropped {
                    dropped: self.inner.stats.dropped,
                }),
                EmitOutcome::TransportFailed => Err(SinkError::Transport(format!(
                    "{}: {} transport failure(s)",
                    self.inner.name, self.inner.stats.transport_failures
                ))),
                EmitOutcome::EncodeFailed(error) => Err(SinkError::Encode(error)),
            };
        }
        let message = match self.encode(dem, t) {
            Ok(message) => message,
            Err(why) => {
                self.refused = self.refused.saturating_add(1);
                return Err(SinkError::Encode(format!(
                    "{}: the encoder refused the product ({why}); nothing was published",
                    self.inner.name(),
                )));
            }
        };
        self.inner.stats.offered = self.inner.stats.offered.saturating_add(1);
        match self.inner.publish_due(&message, t) {
            EmitOutcome::Emitted
            | EmitOutcome::SkippedByRate
            | EmitOutcome::SkippedNonMonotonic => Ok(()),
            EmitOutcome::RejectedKind => Err(SinkError::Transport(format!(
                "{}: internal DEM encoding produced a mismatched message; nothing published",
                self.inner.name()
            ))),
            EmitOutcome::Dropped => Err(SinkError::Dropped {
                dropped: self.inner.stats.dropped,
            }),
            EmitOutcome::TransportFailed => Err(SinkError::Transport(format!(
                "{}: {} transport failure(s)",
                self.inner.name, self.inner.stats.transport_failures
            ))),
            EmitOutcome::EncodeFailed(error) => Err(SinkError::Encode(error)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ros::msg::Header;

    fn msg() -> RosMessage {
        RosMessage::DiagnosticArray(DiagnosticArray {
            header: Header {
                stamp: super::super::msg::Time { sec: 0, nanosec: 0 },
                frame_id: "map".to_owned(),
            },
            status: Vec::new(),
        })
    }

    fn sink(hz: f64, capacity: usize) -> RosSink<BoundedQueuePublisher> {
        RosSink::new(
            "test",
            ProductKind::Health,
            Rate::from_hz(hz).expect("positive"),
            BoundedQueuePublisher::new(capacity),
        )
    }

    #[test]
    fn a_forward_span_beyond_i64_is_due_not_non_monotonic() {
        let mut gate = RateGate::new(Rate::from_hz(1.0).expect("positive"));
        gate.record(Timestamp::from_nanos(i64::MIN));
        assert_eq!(
            gate.decide(Timestamp::from_nanos(i64::MAX)),
            GateDecision::Due,
            "the span overflows i64 but is ordered forward and exceeds any period"
        );
        assert_eq!(
            gate.decide(Timestamp::from_nanos(i64::MIN)),
            GateDecision::NotYet,
            "non-vacuity: the same instant is merely early"
        );
    }

    #[test]
    fn period_is_total_over_every_representable_rate() {
        assert_eq!(period_nanos(1.0), 1_000_000_000);
        assert_eq!(period_nanos(1e9), 1);
        assert_eq!(period_nanos(1e12), 1, "clamped to 1 ns, never 0");
        assert_eq!(period_nanos(f64::MIN_POSITIVE), i64::MAX, "never overflows");
        assert!(period_nanos(3.0) > 0);
    }

    #[test]
    fn a_stalled_publisher_costs_one_attempt_per_due_offer_and_is_counted() {
        let mut s = sink(1.0, 0); // capacity 0: every hand-off refused
        for k in 0..5_i64 {
            let t = Timestamp::from_nanos(k * 1_000_000_000);
            assert_eq!(s.offer(&msg(), t), EmitOutcome::Dropped);
        }
        let stats = s.stats();
        assert_eq!(stats.dropped, 5);
        assert_eq!(stats.emitted, 0);
        assert_eq!(
            s.publisher().attempts(),
            5,
            "exactly one attempt per due offer"
        );
        assert!(stats.accounts_for_every_offer());
    }

    #[test]
    fn rate_decimation_is_counted_separately_from_a_drop() {
        // 1 Hz sink offered at 10 Hz through a draining publisher.
        let mut s = sink(1.0, 100);
        for k in 0..21_i64 {
            s.offer(&msg(), Timestamp::from_nanos(k * 100_000_000));
        }
        let stats = s.stats();
        assert_eq!(stats.offered, 21);
        assert_eq!(stats.emitted, 3, "t = 0, 1 s, 2 s");
        assert_eq!(stats.skipped_by_rate, 18);
        assert_eq!(stats.dropped, 0, "a decimated update is not a drop");
        assert!(stats.accounts_for_every_offer());
    }

    #[test]
    fn a_backwards_timestamp_is_refused_and_counted_as_such() {
        let mut s = sink(1.0, 10);
        assert_eq!(
            s.offer(&msg(), Timestamp::from_nanos(5_000_000_000)),
            EmitOutcome::Emitted
        );
        assert_eq!(
            s.offer(&msg(), Timestamp::from_nanos(1_000_000_000)),
            EmitOutcome::SkippedNonMonotonic
        );
        let stats = s.stats();
        assert_eq!(stats.skipped_non_monotonic, 1);
        assert_eq!(stats.dropped, 0);
        assert_eq!(s.publisher().attempts(), 1, "no hand-off for a rewind");
        assert!(stats.accounts_for_every_offer());
    }

    #[test]
    fn emit_message_reports_the_drop_through_the_frozen_seam() {
        let mut s = sink(1.0, 0);
        let err = s
            .emit_message(&msg(), Timestamp::ORIGIN)
            .expect_err("a full publisher must report the drop");
        assert_eq!(err, SinkError::Dropped { dropped: 1 });
        // And a decimated offer is not an error.
        assert!(s.emit_message(&msg(), Timestamp::from_nanos(1)).is_ok());
    }

    #[test]
    fn a_sink_rejects_a_message_for_another_product_kind() {
        let mut s = RosSink::new(
            "dem",
            ProductKind::Dem,
            Rate::from_hz(1.0).expect("positive"),
            BoundedQueuePublisher::new(1),
        );
        let diagnostic = RosMessage::DiagnosticArray(DiagnosticArray {
            header: Header {
                stamp: super::super::msg::Time { sec: 0, nanosec: 0 },
                frame_id: "map".to_owned(),
            },
            status: Vec::new(),
        });

        let err = s
            .emit_message(&diagnostic, Timestamp::ORIGIN)
            .expect_err("a DEM sink must reject a DiagnosticArray message");

        assert!(err.to_string().contains("Health"));
        assert!(err.to_string().contains("Dem"));
        assert_eq!(s.publisher().attempts(), 0, "no publish attempt");
        assert!(s.publisher().is_empty(), "no message was queued");
    }

    #[test]
    fn a_draining_peer_loses_nothing() {
        let mut s = sink(1.0, 1);
        for k in 0..4_i64 {
            let t = Timestamp::from_nanos(k * 1_000_000_000);
            assert_eq!(s.offer(&msg(), t), EmitOutcome::Emitted);
            assert!(s.publisher_mut().drain_one().is_some());
        }
        assert_eq!(s.stats().dropped, 0);
        assert_eq!(s.stats().emitted, 4);
    }

    /// The gate reports the instant of the last **due attempt**, including
    /// one the publisher refused, and nothing before the first.
    #[test]
    fn the_gate_reports_the_last_due_attempt_even_when_it_was_dropped() {
        let mut gate = RateGate::new(Rate::from_hz(1.0).expect("positive"));
        assert_eq!(gate.last_attempt(), None);
        gate.record(Timestamp::from_nanos(5));
        assert_eq!(gate.last_attempt(), Some(Timestamp::from_nanos(5)));

        let mut s = sink(1.0, 0); // every hand-off refused
        assert_eq!(s.gate().last_attempt(), None);
        let due = Timestamp::from_nanos(2_000_000_000);
        assert_eq!(s.offer(&msg(), due), EmitOutcome::Dropped);
        assert_eq!(s.gate().last_attempt(), Some(due));
        // A decimated offer is not an attempt and does not move the gate.
        assert_eq!(
            s.offer(&msg(), Timestamp::from_nanos(2_500_000_000)),
            EmitOutcome::SkippedByRate
        );
        assert_eq!(s.gate().last_attempt(), Some(due));
    }

    /// Every outcome, classified by hand against the variant docs: only
    /// `Emitted` reached the publisher, and only the three due-but-lost
    /// outcomes are losses.
    #[test]
    fn emit_outcomes_are_classified_exactly() {
        let table = [
            (EmitOutcome::Emitted, true, false),
            (EmitOutcome::RejectedKind, false, false),
            (EmitOutcome::SkippedByRate, false, false),
            (EmitOutcome::SkippedNonMonotonic, false, false),
            (EmitOutcome::Dropped, false, true),
            (EmitOutcome::TransportFailed, false, true),
            (
                EmitOutcome::EncodeFailed("bad frame".to_owned()),
                false,
                true,
            ),
        ];
        for (outcome, emitted, lost) in table {
            assert_eq!(outcome.is_emitted(), emitted, "{outcome:?}");
            assert_eq!(outcome.is_lost(), lost, "{outcome:?}");
        }
    }

    /// The accounting identity is a check, not a constant: an offer with no
    /// outcome, or an outcome with no offer, breaks it.
    #[test]
    fn the_accounting_identity_detects_an_unaccounted_offer() {
        assert!(SinkStats::default().accounts_for_every_offer());
        let closed = SinkStats {
            offered: 6,
            emitted: 1,
            dropped: 1,
            encoding_failures: 1,
            transport_failures: 1,
            skipped_by_rate: 1,
            skipped_non_monotonic: 1,
        };
        assert!(closed.accounts_for_every_offer());
        assert!(
            !SinkStats {
                offered: 7,
                ..closed
            }
            .accounts_for_every_offer(),
            "an offer with no outcome"
        );
        assert!(
            !SinkStats {
                offered: 5,
                ..closed
            }
            .accounts_for_every_offer(),
            "an outcome with no offer"
        );
        assert!(
            !SinkStats {
                offered: 1,
                ..SinkStats::default()
            }
            .accounts_for_every_offer()
        );
    }

    /// The accessors return what the sink and publisher were built with and
    /// what they counted.
    #[test]
    fn sink_and_queue_accessors_report_their_configuration_and_counts() {
        let s = RosSink::new(
            "dem-sink",
            ProductKind::Health,
            Rate::from_hz(1.0).expect("positive"),
            BoundedQueuePublisher::new(3),
        );
        assert_eq!(s.name(), "dem-sink");
        assert_eq!(s.publisher().capacity(), 3);

        let mut queue = BoundedQueuePublisher::new(2);
        assert!(queue.is_empty());
        assert_eq!(queue.try_publish(&msg()), Ok(()));
        assert!(!queue.is_empty());
        assert_eq!(queue.len(), 1);
        assert_eq!(queue.try_publish(&msg()), Ok(()));
        assert!(queue.is_full());
        assert_eq!(queue.try_publish(&msg()), Err(PublishError::WouldBlock));
        assert_eq!(queue.try_publish(&msg()), Err(PublishError::WouldBlock));
        assert_eq!(queue.attempts(), 4);
        assert_eq!(queue.refusals(), 2);
        assert_eq!(queue.drain_all().len(), 2);
        assert!(queue.is_empty());
        assert_eq!(queue.refusals(), 2, "draining does not forget refusals");
    }

    #[test]
    fn dem_sink_reports_its_frame_id() {
        let window =
            DemWindow::new(auga_core::DemColumn::new(0, 0), 1, 1, 0.05).expect("small window");
        let s = DemRosSink::new(
            "dem",
            Rate::from_hz(1.0).expect("positive"),
            window,
            "odom",
            BoundedQueuePublisher::new(1),
        )
        .expect("valid sink");
        assert_eq!(s.frame_id(), "odom");
    }

    #[test]
    fn rate_skipped_dem_is_not_encoded() {
        let window =
            DemWindow::new(auga_core::DemColumn::new(0, 0), 1, 1, 0.05).expect("small window");
        let mut s = DemRosSink::new(
            "dem",
            Rate::from_hz(1.0).expect("positive"),
            window,
            "map",
            BoundedQueuePublisher::new(2),
        )
        .expect("valid sink");
        let product =
            Product::Dem(auga_core::DemProduct::new(Vec::new()).expect("empty DEM is valid"));
        let last_valid = i64::from(i32::MAX) * 1_000_000_000 + 999_999_999;
        assert!(s.emit(&product, Timestamp::from_nanos(last_valid)).is_ok());

        // This instant cannot be represented by ROS Time. The rate gate
        // skips it before header construction can refuse encoding.
        assert!(
            s.emit(&product, Timestamp::from_nanos(last_valid + 1))
                .is_ok()
        );
        assert_eq!(s.refused(), 0, "the skipped offer never reached encoding");
        assert_eq!(s.stats().offered, 2);
        assert_eq!(s.stats().skipped_by_rate, 1);
        assert_eq!(s.publisher().attempts(), 1);
    }
}
