//! Seeded `SplitMix64` generator for analytic benchmarks. Each
//! stream uses [`seed_for(hash, stream)`](auga_core::seed_for); no `rand` crate
//! or ambient entropy. A seed always produces the same sequence.
//!
//! SplitMix64 (Steele, Lea & Flood, "Fast splittable pseudorandom number
//! generators", OOPSLA 2014; Vigna reference C implementation) advances a
//! 64-bit counter by the published gamma constant, then applies the same
//! two-multiply mix as `auga_core::seed`. The workspace fixes these constants;
//! this module adds only state advancement. Its draws select where to evaluate
//! closed-form truth and never change that truth.
//!
//! ```
//! use auga_bench::analytic::SplitMix64;
//! use auga_core::seed_for;
//!
//! let mut rng = SplitMix64::new(seed_for(&[7; 32], "bench/points"));
//! let a = rng.next_u64();
//! let mut again = SplitMix64::new(seed_for(&[7; 32], "bench/points"));
//! assert_eq!(a, again.next_u64()); // same seed, same draw — always
//! ```

/// SplitMix64 gamma increment: the odd 64-bit fractional part of the golden
/// ratio, `2^64 / φ`, also used by `auga_core::seed`.
const GOLDEN_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;

/// The `SplitMix64` finalizer — bitwise identical to the mix inside
/// [`auga_core::seed_for`].
const fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// A `SplitMix64` pseudorandom generator (see the [module docs](self)).
///
/// Allocation-free state. Fixed expected values below catch sequence changes,
/// which would change samples in every analytic scene.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// A generator seeded from a [`seed_for`](auga_core::seed_for)-derived
    /// stream seed.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// The next 64 uniformly distributed bits.
    pub const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(GOLDEN_GAMMA);
        mix(self.state)
    }

    /// A uniform draw from `[0, 1)` with 53 bits of precision (the
    /// standard `(x >> 11) · 2⁻⁵³` construction).
    pub const fn next_f64_unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// A uniform draw from `[lo, hi)` (callers pass finite `lo <= hi`;
    /// a degenerate interval returns `lo`). The half-open upper bound holds
    /// in exact arithmetic; because the result is formed as
    /// `lo + u·(hi - lo)` in `f64`, rounding can, very rarely, land exactly
    /// on `hi` for a `u` near 1 — treat the interval as effectively
    /// `[lo, hi]` if that endpoint would matter.
    pub const fn next_f64_in(&mut self, lo: f64, hi: f64) -> f64 {
        let u = self.next_f64_unit();
        let span = hi - lo;
        if span.is_finite() {
            lo + u * span
        } else {
            // Opposite-sign finite endpoints can have an unrepresentable
            // difference even though every point in the interval is finite.
            lo * (1.0 - u) + hi * u
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SplitMix64;

    /// FIXED EXPECTED VALUES — do not change these to make a different implementation pass.
    ///
    /// First outputs from Vigna's published `splitmix64.c` reference sequence
    /// for seed `1234567`. These values can be checked independently, as can
    /// the expected values in `auga_core::seed`'s test.
    #[test]
    fn matches_the_published_reference_sequence() {
        let mut rng = SplitMix64::new(1_234_567);
        let expected: [u64; 5] = [
            6_457_827_717_110_365_317,
            3_203_168_211_198_807_973,
            9_817_491_932_198_370_423,
            4_593_380_528_125_082_431,
            16_408_922_859_458_223_821,
        ];
        for (i, &e) in expected.iter().enumerate() {
            assert_eq!(rng.next_u64(), e, "output {i} drifted");
        }
        let mut zero = SplitMix64::new(0);
        assert_eq!(zero.next_u64(), 0xe220_a839_7b1d_cdaf);
        assert_eq!(zero.next_u64(), 0x6e78_9e6a_a1b9_65f4);
    }

    #[test]
    fn unit_draws_stay_in_range_and_are_deterministic() {
        let mut a = SplitMix64::new(42);
        let mut b = SplitMix64::new(42);
        for _ in 0..1000 {
            let x = a.next_f64_unit();
            assert!((0.0..1.0).contains(&x));
            assert_eq!(x.to_bits(), b.next_f64_unit().to_bits(), "bit-exact");
        }
        let mut c = SplitMix64::new(43);
        assert_ne!(SplitMix64::new(42).next_u64(), c.next_u64());
    }

    #[test]
    fn ranged_draws_cover_and_respect_bounds() {
        let mut rng = SplitMix64::new(7);
        let (lo, hi) = (-2.5, 4.0);
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        for _ in 0..2000 {
            let x = rng.next_f64_in(lo, hi);
            assert!(x >= lo && x < hi);
            min = min.min(x);
            max = max.max(x);
        }
        assert!(min < lo + 0.1 && max > hi - 0.1, "draws span the interval");
        assert_eq!(SplitMix64::new(9).next_f64_in(3.0, 3.0), 3.0);
    }

    #[test]
    fn ranged_draw_with_overflowing_span_stays_finite_and_bounded() {
        let mut rng = SplitMix64::new(19);
        for _ in 0..1000 {
            let value = rng.next_f64_in(-f64::MAX, f64::MAX);
            assert!(value.is_finite());
            assert!((-f64::MAX..=f64::MAX).contains(&value));
        }
    }
}
