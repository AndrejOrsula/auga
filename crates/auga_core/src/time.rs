//! Session time.
//!
//! All instants live on the session's monotonic timeline as signed
//! nanoseconds. Nothing in this module — or this crate — reads a clock;
//! mapping source clocks onto the session timeline is `auga_io`'s job.

/// A signed span of session time in nanoseconds.
///
/// Signed because clock-model corrections and inter-source offsets are
/// legitimately negative. Operators saturate at the `i64` range instead of
/// panicking; use the `checked_*` methods where overflow must
/// be observed.
///
/// ```
/// use auga_core::Duration;
/// let d = Duration::from_millis(1) + Duration::from_micros(500);
/// assert_eq!(d.as_nanos(), 1_500_000);
/// assert_eq!((-d).as_nanos(), -1_500_000);
/// assert!((d.as_secs_f64() - 1.5e-3).abs() < 1e-12);
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(transparent))]
pub struct Duration(i64);

impl Duration {
    /// The zero-length span.
    pub const ZERO: Self = Self(0);

    /// A span of `ns` nanoseconds.
    #[must_use]
    pub const fn from_nanos(ns: i64) -> Self {
        Self(ns)
    }

    /// A span of `us` microseconds (saturating at the `i64` range).
    #[must_use]
    pub const fn from_micros(us: i64) -> Self {
        Self(us.saturating_mul(1_000))
    }

    /// A span of `ms` milliseconds (saturating at the `i64` range).
    #[must_use]
    pub const fn from_millis(ms: i64) -> Self {
        Self(ms.saturating_mul(1_000_000))
    }

    /// A span of `s` seconds (saturating at the `i64` range).
    #[must_use]
    pub const fn from_secs(s: i64) -> Self {
        Self(s.saturating_mul(1_000_000_000))
    }

    /// The span in nanoseconds.
    #[must_use]
    pub const fn as_nanos(self) -> i64 {
        self.0
    }

    /// The span in seconds, as `f64` (SI unit; lossy above ~2^53 ns).
    #[must_use]
    pub fn as_secs_f64(self) -> f64 {
        self.0 as f64 * 1e-9
    }

    /// `self + rhs`, or `None` on `i64` overflow.
    #[must_use]
    pub const fn checked_add(self, rhs: Self) -> Option<Self> {
        match self.0.checked_add(rhs.0) {
            Some(ns) => Some(Self(ns)),
            None => None,
        }
    }

    /// `self - rhs`, or `None` on `i64` overflow.
    #[must_use]
    pub const fn checked_sub(self, rhs: Self) -> Option<Self> {
        match self.0.checked_sub(rhs.0) {
            Some(ns) => Some(Self(ns)),
            None => None,
        }
    }
}

impl core::ops::Add for Duration {
    type Output = Self;

    /// Saturating addition; see [`Duration::checked_add`].
    fn add(self, rhs: Self) -> Self {
        Self(self.0.saturating_add(rhs.0))
    }
}

impl core::ops::Sub for Duration {
    type Output = Self;

    /// Saturating subtraction; see [`Duration::checked_sub`].
    fn sub(self, rhs: Self) -> Self {
        Self(self.0.saturating_sub(rhs.0))
    }
}

impl core::ops::Neg for Duration {
    type Output = Self;

    /// Saturating negation (`-i64::MIN` saturates to `i64::MAX`).
    fn neg(self) -> Self {
        Self(self.0.saturating_neg())
    }
}

/// An instant on the session's monotonic timeline, in nanoseconds.
///
/// Never wall-clock: no constructor reads a clock, and the origin is defined
/// by the session (replay and live runs share the same timeline semantics).
/// Values may legitimately be negative — e.g. an observation clock-corrected
/// to before the chosen origin.
///
/// Operators saturate at the `i64` range instead of panicking; use the
/// `checked_*` methods where overflow must be observed.
///
/// ```
/// use auga_core::{Duration, Timestamp};
/// let t0 = Timestamp::from_nanos(1_000);
/// let t1 = t0 + Duration::from_micros(2);
/// assert_eq!(t1.as_nanos(), 3_000);
/// assert_eq!(t1 - t0, Duration::from_micros(2));
/// assert!(t0 < t1);
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(transparent))]
pub struct Timestamp(i64);

impl Timestamp {
    /// The session origin, `t = 0`.
    pub const ORIGIN: Self = Self(0);

    /// The instant `ns` nanoseconds after the session origin.
    #[must_use]
    pub const fn from_nanos(ns: i64) -> Self {
        Self(ns)
    }

    /// Nanoseconds since the session origin.
    #[must_use]
    pub const fn as_nanos(self) -> i64 {
        self.0
    }

    /// Seconds since the session origin, as `f64` (lossy above ~2^53 ns).
    #[must_use]
    pub fn as_secs_f64(self) -> f64 {
        self.0 as f64 * 1e-9
    }

    /// `self + d`, or `None` on `i64` overflow.
    #[must_use]
    pub const fn checked_add(self, d: Duration) -> Option<Self> {
        match self.0.checked_add(d.as_nanos()) {
            Some(ns) => Some(Self(ns)),
            None => None,
        }
    }

    /// `self - d`, or `None` on `i64` overflow.
    #[must_use]
    pub const fn checked_sub(self, d: Duration) -> Option<Self> {
        match self.0.checked_sub(d.as_nanos()) {
            Some(ns) => Some(Self(ns)),
            None => None,
        }
    }

    /// The signed span from `earlier` to `self`, or `None` on overflow.
    #[must_use]
    pub const fn checked_duration_since(self, earlier: Self) -> Option<Duration> {
        match self.0.checked_sub(earlier.0) {
            Some(ns) => Some(Duration::from_nanos(ns)),
            None => None,
        }
    }
}

impl core::ops::Add<Duration> for Timestamp {
    type Output = Self;

    /// Saturating addition; see [`Timestamp::checked_add`].
    fn add(self, d: Duration) -> Self {
        Self(self.0.saturating_add(d.as_nanos()))
    }
}

impl core::ops::Sub<Duration> for Timestamp {
    type Output = Self;

    /// Saturating subtraction; see [`Timestamp::checked_sub`].
    fn sub(self, d: Duration) -> Self {
        Self(self.0.saturating_sub(d.as_nanos()))
    }
}

impl core::ops::Sub for Timestamp {
    type Output = Duration;

    /// Saturating difference; see [`Timestamp::checked_duration_since`].
    fn sub(self, earlier: Self) -> Duration {
        Duration::from_nanos(self.0.saturating_sub(earlier.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arithmetic_round_trips() {
        let t = Timestamp::from_nanos(5) + Duration::from_nanos(10) - Duration::from_nanos(3);
        assert_eq!(t.as_nanos(), 12);
        assert_eq!(t - Timestamp::ORIGIN, Duration::from_nanos(12));
        assert_eq!(
            Timestamp::ORIGIN - t,
            Duration::from_nanos(-12),
            "differences are signed"
        );
    }

    #[test]
    fn operators_saturate_instead_of_panicking() {
        let max = Timestamp::from_nanos(i64::MAX);
        assert_eq!((max + Duration::from_nanos(1)).as_nanos(), i64::MAX);
        let min = Timestamp::from_nanos(i64::MIN);
        assert_eq!((min - Duration::from_nanos(1)).as_nanos(), i64::MIN);
        assert_eq!((min - max).as_nanos(), i64::MIN);
        assert_eq!((-Duration::from_nanos(i64::MIN)).as_nanos(), i64::MAX);
    }

    #[test]
    fn checked_ops_observe_overflow() {
        let max = Timestamp::from_nanos(i64::MAX);
        assert_eq!(max.checked_add(Duration::from_nanos(1)), None);
        assert_eq!(
            max.checked_add(Duration::ZERO),
            Some(Timestamp::from_nanos(i64::MAX))
        );
        assert_eq!(
            Timestamp::from_nanos(i64::MIN).checked_duration_since(max),
            None
        );
        assert_eq!(
            Duration::from_nanos(i64::MAX).checked_add(Duration::from_nanos(1)),
            None
        );
        assert_eq!(
            Duration::from_nanos(i64::MIN).checked_sub(Duration::from_nanos(1)),
            None
        );
    }

    #[test]
    fn checked_ops_return_exact_values_without_overflow() {
        let left = Duration::from_nanos(17);
        let right = Duration::from_nanos(5);
        assert_eq!(left.checked_add(right), Some(Duration::from_nanos(22)));
        assert_eq!(left.checked_sub(right), Some(Duration::from_nanos(12)));
        assert_eq!(left - right, Duration::from_nanos(12));

        let later = Timestamp::from_nanos(17);
        let earlier = Timestamp::from_nanos(5);
        assert_eq!(later.checked_sub(right), Some(Timestamp::from_nanos(12)));
        assert_eq!(
            later.checked_duration_since(earlier),
            Some(Duration::from_nanos(12))
        );
    }

    #[test]
    fn unit_constructors_scale_correctly() {
        assert_eq!(Duration::from_secs(2).as_nanos(), 2_000_000_000);
        assert_eq!(Duration::from_millis(-3).as_nanos(), -3_000_000);
        assert_eq!(Duration::from_micros(7).as_nanos(), 7_000);
        assert_eq!(Duration::from_secs(i64::MAX).as_nanos(), i64::MAX);
    }

    #[test]
    fn ordering_follows_the_timeline() {
        let a = Timestamp::from_nanos(-5);
        let b = Timestamp::ORIGIN;
        let c = Timestamp::from_nanos(5);
        assert!(a < b && b < c);
    }
}
