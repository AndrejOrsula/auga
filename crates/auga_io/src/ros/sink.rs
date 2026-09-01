//! Emission: independent per-sink rates, a non-blocking publisher seam, and
//! drop accounting.
//!
//! # The contract
//!
//! > Sinks run at their own configured rates and never block the
//! > integrator; a slow sink drops its own updates and reports the drop.
//!
//! [`RosSink`] implements exactly that, and nothing about it is
//! transport-specific:
//!
//! - **Own rate.** [`RateGate`] compares caller-supplied session
//!   [`Timestamp`]s against the sink's [`Rate`]. Two sinks over the same
//!   product stream decimate independently — neither can see or affect the
//!   other's gate.
//! - **Never blocks.** One offer performs **at most one**
//!   [`RosPublisher::try_publish`] call and returns. There is no retry, no
//!   sleep, no queue-drain loop and no wait anywhere on the path.
//! - **Drops its own update, and counts it.** Backpressure from the
//!   publisher becomes [`EmitOutcome::Dropped`] and increments
//!   [`SinkStats::dropped`]. It is never propagated back to the caller as a
//!   reason to wait.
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
//! emitted + dropped + transport_failures == due attempts
//! offered == due attempts + skipped_by_rate + skipped_non_monotonic
//! ```
//!
//! and `dropped` is "updates this sink was due to publish at its own rate
//! and lost" — commensurable with `emitted`, and independent of how fast the
//! caller happens to offer. The alternative (leaving the gate un-recorded on
//! a drop, so the sink retries at the *offer* rate) would report a number
//! that grows with the integrator's speed rather than with the sink's loss,
//! and would also turn a stalled sink into a busy one. Both are rejected
//! here; [`SinkStats::accounts_for_every_offer`] is the identity in code.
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
    /// The peer is not draining and taking this message would mean waiting.
    /// The **sink** decides what to do about that; the publisher never
    /// waits on the caller's behalf.
    #[error("publisher would block: the peer is not draining")]
    WouldBlock,
    /// The transport failed outright.
    #[error("publish failed: {0}")]
    Failed(String),
}

/// The transport seam.
///
/// # Contract
///
/// `try_publish` **must return promptly and must never block**: no sleep, no
/// blocking send, no wait on a peer. If the message cannot be handed off
/// right now, return [`PublishError::WouldBlock`] and let the sink account
/// for the loss.
pub trait RosPublisher {
    /// Hands one message to the transport without blocking.
    ///
    /// # Errors
    ///
    /// [`PublishError::WouldBlock`] when the peer is not draining;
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
            // Unreachable for `t >= last` on any session timeline; treated
            // as un-orderable rather than published.
            None => GateDecision::NonMonotonic,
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
    /// Products published.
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
    /// count is exact.
    pub dropped: u64,
    /// Due updates lost to a hard transport failure.
    pub transport_failures: u64,
}

impl SinkStats {
    /// Updates this sink was due to publish (`emitted + dropped +
    /// transport_failures`).
    #[must_use]
    pub const fn due(&self) -> u64 {
        self.emitted
            .saturating_add(self.dropped)
            .saturating_add(self.transport_failures)
    }

    /// Whether every offer is accounted for by exactly one outcome — the
    /// identity the [module docs](self) state. False would mean a drop went
    /// uncounted, which is the failure the contract forbids.
    ///
    /// **Read what this closes over: offers, not deliveries.** It is
    /// arithmetic over the counters this sink incremented, so it is `true`
    /// exactly when every offer produced one outcome *here*. A loss the
    /// publisher never reported is invisible to it and does not make it
    /// `false` — with
    /// [`ZenohRosPublisher`](crate::ros::transport::ZenohRosPublisher) it is
    /// `true` unconditionally, because [`dropped`](Self::dropped) cannot
    /// move on that transport. A consumer of
    /// [`sink_status`](crate::ros::diagnostics::sink_status)'s
    /// `accounting_closed` key must read it as *"this sink's own accounting
    /// is consistent"* and **not** as *"nothing was lost"*.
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmitOutcome {
    /// The publisher took the message.
    Emitted,
    /// Not due at this sink's own rate.
    SkippedByRate,
    /// The offer's timestamp preceded the last recorded attempt.
    SkippedNonMonotonic,
    /// Due, offered once, refused for backpressure — **counted**, and the
    /// caller is not asked to wait.
    Dropped,
    /// Due, offered once, hard transport failure.
    TransportFailed,
}

impl EmitOutcome {
    /// Whether the message reached the publisher.
    #[must_use]
    pub const fn is_emitted(self) -> bool {
        matches!(self, Self::Emitted)
    }

    /// Whether a **due** update was lost (backpressure or transport
    /// failure) — as opposed to never having been due.
    #[must_use]
    pub const fn is_lost(self) -> bool {
        matches!(self, Self::Dropped | Self::TransportFailed)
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
    /// Performs **at most one** [`RosPublisher::try_publish`] call and
    /// returns. Never blocks, never retries, never waits — a stalled peer
    /// costs the caller one refused hand-off and nothing else.
    pub fn offer(&mut self, message: &RosMessage, t: Timestamp) -> EmitOutcome {
        self.stats.offered = self.stats.offered.saturating_add(1);
        match self.gate.decide(t) {
            GateDecision::NonMonotonic => {
                self.stats.skipped_non_monotonic =
                    self.stats.skipped_non_monotonic.saturating_add(1);
                EmitOutcome::SkippedNonMonotonic
            }
            GateDecision::NotYet => {
                self.stats.skipped_by_rate = self.stats.skipped_by_rate.saturating_add(1);
                EmitOutcome::SkippedByRate
            }
            GateDecision::Due => {
                // The single hand-off attempt. Whatever it returns, the gate
                // records the due instant (module docs).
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
                    Err(PublishError::Failed(_)) => {
                        self.stats.transport_failures =
                            self.stats.transport_failures.saturating_add(1);
                        EmitOutcome::TransportFailed
                    }
                }
            }
        }
    }

    /// [`offer`](Self::offer) reported as the frozen seam's
    /// [`SinkError`].
    ///
    /// # Errors
    ///
    /// [`SinkError::Dropped`] carrying the running drop count when a due
    /// update was shed under backpressure; [`SinkError::Transport`] on a
    /// hard failure. Rate decimation is **not** an error.
    pub fn emit_message(&mut self, message: &RosMessage, t: Timestamp) -> Result<(), SinkError> {
        match self.offer(message, t) {
            EmitOutcome::Emitted
            | EmitOutcome::SkippedByRate
            | EmitOutcome::SkippedNonMonotonic => Ok(()),
            EmitOutcome::Dropped => Err(SinkError::Dropped {
                dropped: self.stats.dropped,
            }),
            EmitOutcome::TransportFailed => Err(SinkError::Transport(format!(
                "{}: {} transport failure(s)",
                self.name, self.stats.transport_failures
            ))),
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
/// 2. **Encodes**, through [`super::header`] and
///    [`grid_map`](super::grid_map()). Either can refuse (a session instant
///    outside `builtin_interfaces/msg/Time`; a *measured* cell carrying a
///    non-finite height or variance). A refusal increments
///    [`refused`](Self::refused), never reaches the publisher, and is
///    reported — see *Reporting an encode refusal* below.
/// 3. **Offers** the message to [`RosSink::emit_message`], which applies
///    the sink's own rate, performs at most one non-blocking hand-off, and
///    counts the outcome.
///
/// # The encode happens before the rate gate
///
/// A decimated offer therefore still pays for its encode. That is a real
/// cost and it is deliberate: `RosSink`'s [`SinkStats`] identity is the
/// single account of what happened to every offer, and short-circuiting
/// ahead of [`RosSink::offer`] would leave offers uncounted. The work is
/// **bounded** — the window is fixed at construction, so an encode is
/// `size_x · size_y` writes and no wait — which is what the contract requires
/// of `emit`. It is not *cheap*, and the cost is not only arithmetic:
/// every offer **allocates**, on `emit`'s own thread, five fresh
/// `size_x · size_y` buffers — the placement vector inside
/// `DemWindow::place` and the four layer buffers built by
/// [`grid_map`](super::grid_map()) — plus the layer names and layouts of
/// the message itself. Bounded and wait-free is what the frozen contract
/// asks for; a transport-grade sink should nonetheless gate first, account
/// for the skip explicitly, and reuse its buffers.
///
/// # Reporting an encode refusal
///
/// [`SinkError`] has two variants — [`SinkError::Dropped`] ("the sink
/// could not keep up") and [`SinkError::Transport`] ("the output transport
/// failed"). **Neither means "this sink could not encode the product"**,
/// and adding a third is a change to a frozen seam. `Transport` is used,
/// with a message that names the encoder and states that nothing was
/// published, because the alternatives are worse: `Dropped` would claim a
/// keep-up failure that did not happen, and `Ok(())` would hide a lost
/// update, which is precisely what the contract forbids. **The gap is
/// reported, not papered over** — the failure being reported is real (this
/// sink produced no output for this product); only the variant name is
/// approximate, and the string says exactly what occurred.
///
/// # Two counters, and why they do not overlap
///
/// [`refused`](Self::refused) counts products this sink **accepted and
/// could not encode**. [`stats`](Self::stats) counts what happened to the
/// messages that were produced. A refusal never touches `RosSink`, so
/// [`SinkStats::accounts_for_every_offer`] keeps holding and the two
/// numbers can be read side by side without double-counting.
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
    /// [`RosEncodeError::EmptyFrameId`] when `frame_id` is empty — a
    /// frame-less compatibility topic is not usable and guessing a frame
    /// would be fabrication. The window's own validity was established
    /// when it was built ([`DemWindow::new`]), so every remaining encode
    /// refusal at `emit` is about the *product* or the *instant*, not the
    /// configuration.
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

    /// Products this sink accepted and could not encode. Disjoint from
    /// [`stats`](Self::stats): a refused product never reached the
    /// publisher and was never offered. A product of an unaccepted kind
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
        let message = match self.encode(dem, t) {
            Ok(message) => message,
            Err(why) => {
                self.refused = self.refused.saturating_add(1);
                return Err(SinkError::Transport(format!(
                    "{}: the encoder refused the product ({why}); nothing was published",
                    self.inner.name(),
                )));
            }
        };
        self.inner.emit_message(&message, t)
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
}
