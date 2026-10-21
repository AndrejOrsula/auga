//! The sub-step schedule: how an observation window is cut into intervals
//! each of which gets its own `pose_at(t)` placement.
//!
//! Pure integer nanosecond arithmetic — no floats, no clock, no state. Boundaries are a total function of
//! `(from, until, max_substep, max_substeps)`.

use auga_core::{Duration, Timestamp};

/// A window `[from, until]` cut into `count` sub-steps at exact
/// nanosecond boundaries.
///
/// Boundary `i ∈ 0..=count` is `from + ⌊span·i / count⌋` nanoseconds, so
/// boundary `0` is exactly `from`, boundary `count` is exactly `until`, and
/// the sequence is **strictly** increasing whenever `span > 0` (because
/// `count ≤ span` always holds — see [`new`](Self::new)).
///
/// ```
/// use auga_core::{Duration, Timestamp};
/// use auga_fusion::dynamics::SubStepPlan;
///
/// let plan = SubStepPlan::new(
///     Timestamp::from_nanos(0),
///     Timestamp::from_nanos(100_000_000), // 100 ms
///     Duration::from_millis(10),
///     64,
/// );
/// assert_eq!(plan.count(), 10);
/// assert!(!plan.clamped());
/// assert_eq!(plan.boundary(0), Timestamp::from_nanos(0));
/// assert_eq!(plan.boundary(10), Timestamp::from_nanos(100_000_000));
/// let (a, b) = plan.substep(3);
/// assert_eq!(a, Timestamp::from_nanos(30_000_000));
/// assert_eq!(b, Timestamp::from_nanos(40_000_000));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubStepPlan {
    from: Timestamp,
    until: Timestamp,
    count: u32,
    clamped: bool,
}

impl SubStepPlan {
    /// The plan for `[from, until]`.
    ///
    /// `count = min(⌈span / max_substep⌉, max_substeps)`, at least 1. A
    /// degenerate window (`until == from`) is one sub-step of zero length —
    /// the honest answer for the first call of a policy that has no earlier
    /// instant to span from.
    ///
    /// **Total, never panicking.** A reversed window collapses to the
    /// single instant `until`; a non-positive `max_substep` or a zero
    /// `max_substeps` is clamped to its smallest legal value. All three are
    /// defence: [`HullPolicyParams::new`](super::HullPolicyParams::new)
    /// rejects the parameters and [`MocapHull`](super::MocapHull) never
    /// builds a reversed window.
    #[must_use]
    pub fn new(
        from: Timestamp,
        until: Timestamp,
        max_substep: Duration,
        max_substeps: u32,
    ) -> Self {
        let from = if until < from { until } else { from };
        // Widen before subtracting: two valid timestamps can be farther
        // apart than Duration's signed nanosecond range.
        #[allow(clippy::cast_sign_loss)]
        let span_ns = (i128::from(until.as_nanos()) - i128::from(from.as_nanos())) as u128;
        #[allow(clippy::cast_sign_loss)]
        let step_ns = max_substep.as_nanos().max(1) as u128;
        let cap = u128::from(max_substeps.max(1));
        let wanted = if span_ns == 0 {
            1
        } else {
            span_ns.div_ceil(step_ns)
        };
        let count = wanted.min(cap).max(1);
        // `wanted ≤ span_ns` for `step_ns ≥ 1` and `span_ns ≥ 1`, and the
        // cap only lowers it, so `count ≤ span_ns` — boundaries are
        // strictly increasing. `count` fits u32 because `cap` does.
        #[allow(clippy::cast_possible_truncation)]
        let count = count as u32;
        Self {
            from,
            until,
            count,
            clamped: wanted > cap,
        }
    }

    /// The number of sub-steps, always at least 1.
    #[must_use]
    pub const fn count(&self) -> u32 {
        self.count
    }

    /// The window's start.
    #[must_use]
    pub const fn from(&self) -> Timestamp {
        self.from
    }

    /// The window's end.
    #[must_use]
    pub const fn until(&self) -> Timestamp {
        self.until
    }

    /// Whether `max_substeps` bound the count, so sub-steps are **longer**
    /// than the configured `max_substep`.
    ///
    /// Reported rather than silently accepted: a clamped plan still covers
    /// the whole window (the bridging dilation of
    /// [`HullExclusion::bridge_m`](super::HullExclusion::bridge_m) grows
    /// with the sub-step length, so the volumes stay supersets), but it
    /// does so with a coarser, larger box than the caller asked for.
    #[must_use]
    pub const fn clamped(&self) -> bool {
        self.clamped
    }

    /// Boundary `i` (`i` above [`count`](Self::count) is clamped to it).
    #[must_use]
    pub fn boundary(&self, i: u32) -> Timestamp {
        let i = i128::from(i.min(self.count));
        let span = i128::from(self.until.as_nanos()) - i128::from(self.from.as_nanos());
        let offset = span * i / i128::from(self.count);
        // Add in the widened domain too: the full timestamp span can exceed
        // i64 even though every interpolated boundary remains in range.
        let boundary = i128::from(self.from.as_nanos()) + offset;
        #[allow(clippy::cast_possible_truncation)]
        Timestamp::from_nanos(boundary as i64)
    }

    /// Sub-step `i`'s half-open-in-spirit interval `[boundary(i),
    /// boundary(i + 1)]` (`i` above `count - 1` is clamped).
    #[must_use]
    pub fn substep(&self, i: u32) -> (Timestamp, Timestamp) {
        let i = i.min(self.count.saturating_sub(1));
        (self.boundary(i), self.boundary(i + 1))
    }
}

#[cfg(test)]
mod tests {
    use super::SubStepPlan;
    use auga_core::{Duration, Timestamp};

    fn ts(ns: i64) -> Timestamp {
        Timestamp::from_nanos(ns)
    }

    #[test]
    fn boundaries_are_exact_and_monotone() {
        let plan = SubStepPlan::new(ts(1_000), ts(1_000 + 7), Duration::from_nanos(2), 64);
        // ⌈7/2⌉ = 4 sub-steps over 7 ns: 0, 1, 3, 5, 7.
        assert_eq!(plan.count(), 4);
        let bounds: Vec<i64> = (0..=4).map(|i| plan.boundary(i).as_nanos()).collect();
        assert_eq!(bounds, vec![1_000, 1_001, 1_003, 1_005, 1_007]);
        for w in bounds.windows(2) {
            assert!(w[1] > w[0], "strictly increasing: {bounds:?}");
        }
        assert_eq!(plan.boundary(0), plan.from());
        assert_eq!(plan.boundary(4), plan.until());
    }

    #[test]
    fn out_of_range_indices_clamp_to_the_window_end() {
        let plan = SubStepPlan::new(ts(10), ts(17), Duration::from_nanos(2), 64);
        assert_eq!(plan.boundary(plan.count() + 1), plan.until());
        assert_eq!(plan.boundary(u32::MAX), plan.until());
        assert_eq!(plan.substep(plan.count()), (ts(15), ts(17)));
        assert_eq!(plan.substep(u32::MAX), (ts(15), ts(17)));
    }

    #[test]
    fn degenerate_window_is_one_zero_length_substep() {
        let plan = SubStepPlan::new(ts(42), ts(42), Duration::from_millis(10), 64);
        assert_eq!(plan.count(), 1);
        assert_eq!(plan.substep(0), (ts(42), ts(42)));
        assert!(!plan.clamped());
    }

    #[test]
    fn reversed_window_collapses_to_the_end_instant() {
        let plan = SubStepPlan::new(ts(500), ts(100), Duration::from_millis(10), 64);
        assert_eq!(plan.from(), ts(100));
        assert_eq!(plan.until(), ts(100));
        assert_eq!(plan.count(), 1);
    }

    #[test]
    fn the_cap_is_reported_not_hidden() {
        let plan = SubStepPlan::new(ts(0), ts(1_000_000_000), Duration::from_millis(1), 8);
        assert_eq!(plan.count(), 8);
        assert!(plan.clamped());
        // Still exactly covers the window.
        assert_eq!(plan.boundary(8), ts(1_000_000_000));
        // …and an uncapped plan of the same window is not clamped, so the
        // flag distinguishes the two cases rather than always firing.
        let roomy = SubStepPlan::new(ts(0), ts(1_000_000_000), Duration::from_millis(1), 4096);
        assert_eq!(roomy.count(), 1_000);
        assert!(!roomy.clamped());
    }

    #[test]
    fn full_timestamp_domain_span_reaches_until() {
        let plan = SubStepPlan::new(
            ts(i64::MIN),
            ts(i64::MAX),
            Duration::from_nanos(i64::MAX),
            4,
        );
        assert_eq!(plan.boundary(plan.count()), ts(i64::MAX));
    }

    #[test]
    fn defensive_clamps_never_panic() {
        let plan = SubStepPlan::new(ts(0), ts(1_000), Duration::from_nanos(0), 0);
        assert_eq!(plan.count(), 1);
        let plan = SubStepPlan::new(ts(0), ts(1_000), Duration::from_nanos(-5), 3);
        assert_eq!(plan.count(), 3);
    }
}
