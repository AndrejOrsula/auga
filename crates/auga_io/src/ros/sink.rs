//! Emission: independent per-sink rates, a publisher seam, and reported-drop
//! accounting.
//!
//! # The contract
//!
//! > Sinks run at their own configured rates and never block the
//! > integrator; a slow sink drops its own updates and reports the drop.
//!
//! [`RosSink`] implements the rate gate and one-call policy independently of
//! transport. Publishers must return promptly without blocking:
//!
//! - **Own rate.** [`RateGate`] compares caller-supplied session
//!   [`Timestamp`]s against the sink's [`Rate`]. Two sinks over the same
//!   product stream decimate independently — neither can see or affect the
//!   other's gate.
//! - **One call.** One due offer performs **at most one**
//!   [`RosPublisher::try_publish`] call. There is no retry, sleep, or
//!   queue-drain loop. The Zenoh implementation encodes then uses a bounded
//!   queue's `try_send`. A dedicated publisher thread performs zenoh's
//!   synchronous put waits; a full hand-off queue returns `WouldBlock`.
//! - **Counts reported backpressure.** A publisher's
//!   [`PublishError::WouldBlock`] becomes [`EmitOutcome::Dropped`] and
//!   increments [`SinkStats::dropped`]. It is never propagated back to the
//!   caller as a reason to wait.
//!
//! # Rate decimation is not a drop
//!
//! [`SinkStats::skipped_by_rate`] and [`SinkStats::dropped`] are separate
//! counters and must stay separate. Skipping an update the sink was never
//! due to send is the rate working; losing an update the sink *was* due to
//! send is a loss. Merging them would let a wholly stalled sink at 1 Hz look
//! identical to a healthy one at 1 Hz offered at 100 Hz.
//!
//! # What a drop counts, exactly
//!
//! The gate records the instant of every **due** attempt, whether the
//! publisher took the message or refused it. So
//!
//! ```text
//! emitted + dropped + encoding_failures + transport_failures == due attempts
//! offered == due attempts + skipped_by_rate + skipped_non_monotonic
//! ```
//!
//! These identities describe the counters before any `u64` counter saturates;
//! increments use saturating arithmetic. `dropped` is "due updates this
//! sink's publisher refused with [`PublishError::WouldBlock`]" — commensurable
//! with successful hand-offs, and independent of how fast the caller happens
//! to offer. A transport that silently loses an update is not counted. The
//! alternative (leaving the gate un-recorded on
//! a drop, so the sink retries at the *offer* rate) would report a number
//! that grows with the integrator's speed rather than with the sink's loss,
//! and would also turn a stalled sink into a busy one. Both are rejected
//! here; [`SinkStats::accounts_for_every_offer`] checks the identity in code
//! until the counters saturate.
//!
//! # Product encoding and the core sink
//!
//! [`RosSink`] mirrors the core seam method for method
//! ([`accepts`](RosSink::accepts), [`rate`](RosSink::rate),
//! [`emit_message`](RosSink::emit_message) returning the seam's own
//! [`SinkError`]) but still does not implement the trait itself, for one
//! reason that has nothing to do with the seam: **`Sink::emit` receives a
//! [`Product`], and turning a product into a [`RosMessage`] needs encoding
//! configuration `RosSink` does not hold** — the published rectangle
//! ([`DemWindow`]) and the TF `frame_id`. [`DemRosSink`] is that missing
//! configuration plus a `RosSink`, and it is the type that implements the
//! trait. `RosSink` keeps its transport-shaped, product-agnostic job.
//!
//! ## Matching a product downstream
//!
//! Downstream matches must account for the non-exhaustive `Product` type.
//! Compile-fail examples show incomplete matches; a wildcard arm handles
//! variants not matched explicitly.
//!
//! **1. An empty match is refused.** `Product` has variants and is
//! `#[non_exhaustive]`, so a downstream match must cover all cases.
//!
//! ```compile_fail,E0004
//! // error[E0004]: non-exhaustive patterns: `_` not covered
//! fn emit(product: &auga_core::Product) -> u8 {
//!     match *product {}
//! }
//! ```
//!
//! **2. A match that covers only `Dem` is refused.** Because `Product` is
//! non-exhaustive, downstream matches must include a wildcard arm for
//! variants not handled explicitly.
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
//! **3. A wildcard arm makes the match exhaustive.** The wildcard delegates
//! to [`Product::kind`] for variants not matched explicitly.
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
//! A `Sink` that receives a real `Product::Dem` through the frozen trait
//! and can show what it got — no wildcard `Ok(())`, which would be a stub
//! that does not say it is one:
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
//!
//! # Deterministic rate gating
//!
//! Every decision is arithmetic on caller-supplied session timestamps. [`RateGate::decide`] is a pure function of `(period,
//! last, t)`.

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

/// The transport seam.
///
/// # Contract
///
/// Implementations must return promptly and must not block: no sleep,
/// blocking send, or wait on a peer. This synchronous trait cannot enforce
/// that requirement; callers inherit the implementation's behavior. If the
/// message cannot be handed off immediately, return
/// [`PublishError::WouldBlock`] and let the sink account for that refusal.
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

/// A [`RosSink`] wired to the frozen [`Sink`] trait for
/// [`Product::Dem`].
///
/// This is what [`RosSink`] alone cannot be: `Sink::emit` receives a
/// [`Product`], and encoding one as a `grid_map_msgs/msg/GridMap` needs
/// two things a transport-shaped sink has no business holding — the
/// rectangle being published ([`DemWindow`], which carries the map's voxel
/// size) and the TF `frame_id`.
///
/// # What `emit` does, in order
///
/// 1. **Refuses a product it does not accept.** [`accepts`](Sink::accepts)
///    is [`ProductKind::Dem`]; anything else is returned as an error
///    naming both kinds. No such product can be built today — `Product`
///    has one variant — so this arm is an obligation of
///    `#[non_exhaustive]`, not a tested instrument, and it is documented
///    as such rather than counted. It does **not** increment
///    [`refused`](Self::refused); see *Two counters* below for what that
///    counter does and does not cover.
/// 2. **Applies the sink's own rate** before any encoding. A non-monotonic
///    or not-yet-due instant is counted in [`SinkStats`]
///    (`skipped_non_monotonic` / `skipped_by_rate`) and returns `Ok(())`
///    without encoding anything.
/// 3. **Encodes** a due DEM, through [`super::header`] and
///    [`grid_map`](super::grid_map()). Either can refuse (a session instant
///    outside `builtin_interfaces/msg/Time`; a *measured* cell carrying a
///    non-finite height or variance). 4. **Offers** the encoded message: it is counted as offered, gets at
///    most one hand-off with no retry or wait of its own, the gate records
///    the due instant, and the outcome is counted, exactly as
///    [`RosSink::offer`] does. Output-format encoding happens in the
///    publisher on this path; a refusal there is counted in
///    [`SinkStats::encoding_failures`], not [`refused`](Self::refused).
///
/// # The rate gate runs before the encode
///
/// A decimated offer costs one gate decision and a counter, not an encode.
/// [`SinkStats`] accounts for every offer that reaches the wrapped
/// `RosSink`: skipped offers are counted at the gate and due offers once
/// encoded, so [`SinkStats::accounts_for_every_offer`] keeps holding. A later output-format encoding
/// refusal occurs inside the publisher, reaches it, and is counted by
/// [`SinkStats::encoding_failures`]. The encode is bounded but not *cheap*: every due offer
/// **allocates**, on
/// `emit`'s own thread, five fresh `size_x · size_y` buffers — the placement
/// vector inside `DemWindow::place` and the four layer buffers built by
/// [`grid_map`](super::grid_map()) — plus the layer names and layouts of
/// the message itself. Bounded and wait-free is what the frozen contract
/// asks for; a transport-grade sink should nonetheless reuse its buffers.
///
/// # Reporting an encode refusal
///
/// The publisher-side refusal reaches the
/// publisher and increments [`SinkStats::encoding_failures`] instead.
/// [`SinkError::Dropped`] reports backpressure, and
/// [`SinkError::Transport`] reports output failures.
///
/// # Two counters, and why they do not overlap
///
/// The two together are **not** an account of every offer this sink
/// receives: a product of a kind it does not accept (step 1 above) is
/// refused without incrementing either. That is not reachable today —
/// `Product` has exactly one variant — and it is left uncounted rather
/// than counted-but-untestable, because an increment on an unreachable
/// arm is a line no test can fire and no mutant can kill. **When the
/// second variant lands, that arm must both count and be tested**, and
/// this sentence is the record of that obligation.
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
