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
//! # Product-independent publisher
//!
//! [`RosSink`] mirrors the core seam method for method
//! ([`accepts`](RosSink::accepts), [`rate`](RosSink::rate),
//! [`emit_message`](RosSink::emit_message) returning the seam's own
//! [`SinkError`]) but deliberately does **not** implement the trait. Two
//! facts, and exactly two.
//!
//! **1. `Sink::emit` takes `&Product`, and no
//! caller anywhere can construct a value to pass it. The core seam is
//! **implementable but uncallable**, and carries no data.
//!
//! **2. `#[non_exhaustive]` additionally stops a downstream crate proving
//! that mechanically.** Inside `auga_core` the empty `match *product {}` is
//! accepted as the exhaustiveness proof; outside it, the attribute makes the
//! type "non-empty" for pattern-matching purposes and the same match is
//! `E0004`:
//!
//! ```compile_fail,E0004
//! // error[E0004]: non-exhaustive patterns: type `auga_core::Product` is
//! // non-empty  —  `#[non_exhaustive]` forbids the empty match that an
//! // uninhabited type would otherwise allow.
//! fn emit(product: &auga_core::Product) -> u8 {
//!     match *product {}
//! }
//! ```
//!
//! A wildcard arm makes the match exhaustive:
//!
//! ```
//! fn emit(product: &auga_core::Product) -> u8 {
//!     match *product {
//!         _ => 0, // a value for a case that cannot exist
//!     }
//! }
//! // Zero-sized is a consequence of "no variants", not a proof of it: the
//! // declaration above is the evidence. Downstream, fact 2 is why no proof
//! // is available here.
//! assert_eq!(size_of::<auga_core::Product>(), 0);
//! let _ = emit;
//! ```
//!
//! A no-op implementation would register a sink that cannot process a
//! product. Panics and fabricated transport errors are also invalid:
//! `todo!()`/`unreachable!()` is a panic on a library path,
//! and `Err(SinkError::Transport(…))` would report a transport failure that
//! did not happen.
//!
//! ```
//! use auga_core::{Product, ProductKind, Rate, Sink, SinkError, Timestamp};
//!
//! struct Probe;
//! impl Sink for Probe {
//!     fn accepts(&self) -> ProductKind { ProductKind::Dem }
//!     fn rate(&self) -> Rate { Rate::from_hz(1.0).expect("positive") }
//!     fn emit(&mut self, _p: &Product, _t: Timestamp) -> Result<(), SinkError> {
//!         Ok(()) // compiles, and can never run: see fact 1
//!     }
//! }
//! let _sink: Box<dyn Sink> = Box::new(Probe);
//! ```
//!
//! These behaviors are decidable through [`RosSink::offer`] and [`RosSink::emit_message`].
//!
//! # Deterministic rate gating
//!
//! Every decision is arithmetic on caller-supplied session timestamps. [`RateGate::decide`] is a pure function of `(period,
//! last, t)`.

use std::collections::VecDeque;

use auga_core::{Duration, ProductKind, Rate, SinkError, Timestamp};

use super::msg::{DiagnosticArray, GridMap, PointCloud2};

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
