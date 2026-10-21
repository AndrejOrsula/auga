//! The change-response triad combines a rate-derived `W_max`,
//! contradiction decay `λ`, and recency `r(age)` with a staleness
//! horizon, all in fixed-point arithmetic. It reproduces the specified
//! update bit for bit; stored-state arithmetic uses no floating point.
//! [`derive_w_max`] and [`ResponseParams::from_config`] convert
//! configuration values once per session, before observations arrive.
//!
//! ```text
//! W_max = round(target_forget_seconds · obs_rate_hz / 2)
//! ```
//!
//! Clamping to `1..=u16::MAX` keeps the weight representable. At
//! saturation, each contradicting observation moves the mean by about
//! `w/W_max` of the band, so crossing half the band takes roughly
//! `W_max/2` observations. Choosing `W_max` from observation rate and
//! target forgetting time makes that coupling explicit.
//!
//! # Recency `r(age)` in integers
//!
//! `r(age) = exp(−age/τ)`, `age = t_block_last_update − t_obs` — the age of
//! the observation **relative to the map state it would modify**, from
//! caller-supplied session timestamps only (nanosecond `i64`s; nothing here
//! reads a clock). The exact integer definition ([`recency_q16`]):
//!
//! 1. If `age ≤ 0`, the observation is as new as or newer than the block;
//!    set `r = 65536` (`RESP_ONE`) exactly.
//! 2. Otherwise compute `x = rnd(age_ns · 65536 / tau_ns)` in `i128`,
//!    rounding half away from zero (`age_ns · 65536` may exceed `i64`).
//! 3. If `x ≥ 16·65536` (age ≥ 16 τ), set `r = 0`; the true value
//!    rounds below half an lsb.
//! 4. Otherwise evaluate `exp(−x)` by binary exponent decomposition.
//!    For each set bit `k` of `x`, update `r ← rnd(r · E_k / 65536)`,
//!    where `E_k = round(65536 · exp(−2^(k−16)))` comes from the
//!    committed [`EXP_NEG_POW2_Q16`] table, with `k` ascending from
//!    `r = 65536`. Integer arithmetic makes the result bit-deterministic
//!    across platforms. Each factor is within ±0.5 lsb; at most 20
//!    factors compound, so the result tracks the exponential to a few
//!    parts in 10⁴. The fixed-point definition is exact; the closed form
//!    motivates it.
//!
//! The weight application is [`attenuate_weight`]:
//! `w_eff = rnd(w · r / 65536)` — at `r = 65536` this is **exactly** `w`
//! (the neutral identity), and `w_eff = 0` is "fully faded" (the caller
//! skips and counts, [`crate::cpu`] docs).
//!
//! **Horizon**: `age > horizon` ⇒ the update is rejected *and
//! counted* before any attenuation ([`crate::cpu::IntegrateStats::rejected_stale_blocks`]).
//!
//! # Contradiction decay `λ` in integers
//!
//! On a confident sign flip — `sign(d) ≠ sign(sdf)` with both strict
//! (`sdf·d < 0`), `w > contradict_w_min`, `W > contradict_weight_min` — the
//! stored weight is decayed **before** averaging
//! ([`crate::cpu::fuse_voxel_response`]):
//!
//! ```text
//! W ← rnd(W · λ_q16 / 65536)        λ_q16 = round(λ · 65536) ∈ [0, 65536]
//! ```
//!
//! ([`decay_weight`]).
//!
//! # Neutrality (the GPU-compatibility proof)
//!
//! [`ResponseParams::NEUTRAL`] (`τ = horizon =` 10⁹ s, `λ = 1`,
//! `carve = false`) makes every factor the arithmetic identity, stated
//! precisely:
//!
//! - the decay exponent quantises to **exactly 0** — so `r = 65536` and
//!   `w_eff = w` exactly — for any age below `τ/2^17 ≈ 2.1 hours`; an
//!   observation more than two hours older than the block it updates is
//!   beyond any legitimate stale stream;
//! - even far beyond that, the *weight* identity persists: at a full week
//!   of age `r = 65496` and `rnd(w · r / 65536) = w` exactly for every
//!   `w ≤ 819` — deviation requires `w · (65536 − r) ≥ 32768`;
//! - the horizon (10¹⁸ ns) can never be exceeded by a session-scale age,
//!   and `λ_q16 = 65536` multiplies by exactly one.

use auga_core::Duration;
use auga_core::config::{ConfigError, ConfigSchema, FusionResponseConfig};

use crate::cpu::div_round_half_away;

/// Q0.16 fixed-point one: the unit of the recency factor `r` and the decay
/// factor `λ` (65536 ⇔ 1.0). Chosen so `w · factor` fits `i64` with room
/// to spare and `rnd(w · 65536 / 65536) = w` is an exact identity.
pub const RESP_ONE: u32 = 1 << 16;

/// `E_k = round(65536 · exp(−2^(k−16)))` for `k = 0 ..= 19` — the binary
/// exponent-decomposition table of [`recency_q16`] (module docs). `k = 20`
/// (`exp(−16)`) already rounds to 0, which is why exponents `≥ 16·65536`
/// short-circuit to 0 before the table is consulted.
pub const EXP_NEG_POW2_Q16: [u32; 20] = [
    65535, // exp(−2⁻¹⁶)
    65534, // exp(−2⁻¹⁵)
    65532, // exp(−2⁻¹⁴)
    65528, // exp(−2⁻¹³)
    65520, // exp(−2⁻¹²)
    65504, // exp(−2⁻¹¹)
    65472, // exp(−2⁻¹⁰)
    65408, // exp(−2⁻⁹)
    65280, // exp(−2⁻⁸)
    65026, // exp(−2⁻⁷)
    64520, // exp(−2⁻⁶)
    63520, // exp(−2⁻⁵)
    61565, // exp(−2⁻⁴)
    57835, // exp(−2⁻³)
    51039, // exp(−2⁻²)
    39750, // exp(−2⁻¹)
    24109, // exp(−1)
    8869,  // exp(−2)
    1200,  // exp(−4)
    22,    // exp(−8)
];

/// The decay exponent above which `r` is defined as exactly 0:
/// `16 · 65536` (age ≥ 16 τ ⇒ `65536 · exp(−16) < 0.5`).
const EXPONENT_ZERO_Q16: i128 = 16 << 16;

/// Round-half-away-from-zero division in `i128`, for the one intermediate
/// (`age_ns · 65536`) that can exceed `i64`. Same rule as
/// [`div_round_half_away`]; callers guarantee `d > 0` and no `i128`
/// overflow (`|n| < 2^80`).
const fn div_round_half_away_i128(n: i128, d: i128) -> i128 {
    let adj = if n >= 0 { d } else { -d };
    (2 * n + adj) / (2 * d)
}

/// The recency factor `r(age) = exp(−age/τ)` in Q0.16 — the exact integer
/// definition in the [module docs](self). Returns [`RESP_ONE`] for
/// `age ≤ 0`, monotonically non-increasing in `age`, 0 from `age ≥ 16 τ`.
///
/// `tau` must be positive ([`ResponseParams`] validation guarantees it);
/// a non-positive `tau` is defensively treated as instant fade (`r = 0`)
/// for positive ages rather than panicking.
///
/// ```
/// use auga_core::Duration;
/// use auga_fusion::response::{RESP_ONE, recency_q16};
/// let tau = Duration::from_millis(500);
/// assert_eq!(recency_q16(Duration::ZERO, tau), RESP_ONE);
/// // age = τ ⇒ r = table entry for exp(−1) exactly:
/// assert_eq!(recency_q16(tau, tau), 24109);
/// ```
#[must_use]
pub fn recency_q16(age: Duration, tau: Duration) -> u32 {
    let age_ns = age.as_nanos();
    if age_ns <= 0 {
        return RESP_ONE;
    }
    let tau_ns = tau.as_nanos();
    if tau_ns <= 0 {
        return 0; // defensive: validation keeps this unreachable
    }
    let x = div_round_half_away_i128(
        i128::from(age_ns) * i128::from(RESP_ONE),
        i128::from(tau_ns),
    );
    if x >= EXPONENT_ZERO_Q16 {
        return 0;
    }
    // 0 < x < 2^20 here, so `as u32` is exact.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let x = x as u32;
    let mut r = i64::from(RESP_ONE);
    for (k, &e_k) in EXP_NEG_POW2_Q16.iter().enumerate() {
        if x & (1 << k) != 0 {
            // r ≤ 65536 and e_k ≤ 65536: the product < 2^33, no overflow.
            r = div_round_half_away(r * i64::from(e_k), i64::from(RESP_ONE));
        }
    }
    // r started at 65536 and only multiplied by factors ≤ 1: in range.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let r = r as u32;
    r
}

/// Applies a Q0.16 factor to an integer weight with the documented
/// rounding: `rnd(w · factor / 65536)`. Exact identity at
/// `factor = `[`RESP_ONE`]; results above `u16::MAX` saturate. The workhorse
/// of both recency attenuation and contradiction decay.
///
/// ```
/// use auga_fusion::response::{RESP_ONE, apply_factor_q16};
/// assert_eq!(apply_factor_q16(64, RESP_ONE), 64); // exact identity
/// assert_eq!(apply_factor_q16(64, RESP_ONE / 2), 32);
/// assert_eq!(apply_factor_q16(1, 32767), 0); // rounds half-down side to 0
/// ```
#[must_use]
pub fn apply_factor_q16(w: u16, factor_q16: u32) -> u16 {
    // The public factor may exceed RESP_ONE: the product still fits i64,
    // while the rounded result must saturate before narrowing to u16.
    let q = div_round_half_away(i64::from(w) * i64::from(factor_q16), i64::from(RESP_ONE));
    let q = q.min(i64::from(u16::MAX));
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let q = q as u16;
    q
}

/// Recency attenuation: `w_eff = rnd(w · r / 65536)`. Thin,
/// intention-named wrapper over [`apply_factor_q16`].
#[must_use]
pub fn attenuate_weight(w: u16, r_q16: u32) -> u16 {
    apply_factor_q16(w, r_q16)
}

/// Contradiction decay: `W' = rnd(W · λ / 65536)`. Thin,
/// intention-named wrapper over [`apply_factor_q16`].
#[must_use]
pub fn decay_weight(weight: u16, lambda_q16: u32) -> u16 {
    apply_factor_q16(weight, lambda_q16)
}

/// Derives `W_max` from the sustained observation rate and the target
/// forgetting time: `round(target_forget_seconds · obs_rate_hz / 2)`
/// clamped into `1..= 65535`. Config-time float arithmetic, before any observation;
/// `f64::round` ties away from zero, consistent with the fixed-point rule.
///
/// # Errors
///
/// [`ResponseError::InvalidParams`] when either input is non-finite or
/// non-positive — there is no honest `W_max` for a rate nobody measured.
///
/// ```
/// use auga_fusion::response::derive_w_max;
/// assert_eq!(derive_w_max(4.0, 16.0).unwrap(), 32); // example
/// assert_eq!(derive_w_max(8.0, 16.0).unwrap(), 64);
/// assert_eq!(derive_w_max(0.05, 1.0).unwrap(), 1); // floor of the clamp
/// ```
pub fn derive_w_max(target_forget_seconds: f64, obs_rate_hz: f64) -> Result<u16, ResponseError> {
    if !(target_forget_seconds.is_finite() && target_forget_seconds > 0.0) {
        return Err(ResponseError::InvalidParams {
            what: "target_forget_seconds must be finite and > 0",
        });
    }
    if !(obs_rate_hz.is_finite() && obs_rate_hz > 0.0) {
        return Err(ResponseError::InvalidParams {
            what: "obs_rate_hz must be finite and > 0",
        });
    }
    let w = (target_forget_seconds * obs_rate_hz / 2.0).round();
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    // clamped into u16 range before the cast
    Ok(w.clamp(1.0, f64::from(u16::MAX)) as u16)
}

/// Validated runtime form of the change-response triad: the fixed-point
/// values the integrator consumes on every update. Constructed neutral
/// ([`ResponseParams::NEUTRAL`]), by field literal + [`validate`], or from
/// a schema'd config ([`ResponseParams::from_config`]).
///
/// [`validate`]: ResponseParams::validate
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResponseParams {
    /// Recency time constant `τ` of `r(age) = exp(−age/τ)`. Must be
    /// positive.
    pub tau: Duration,
    /// Hard staleness horizon: a block update with `age > horizon`
    /// is rejected and counted. Must be non-negative.
    pub horizon: Duration,
    /// Contradiction decay `λ` in Q0.16; [`RESP_ONE`] is the exact
    /// identity. Must be `≤ `[`RESP_ONE`].
    pub lambda_q16: u32,
    /// Decay fires only for observation weight `w > contradict_w_min`.
    pub contradict_w_min: u16,
    /// Decay fires only for stored weight `W > contradict_weight_min`.
    pub contradict_weight_min: u16,
    /// Free-space carving: full-length rays and depth sight-lines push
    /// intervening voxels toward `+trunc`.
    pub carve: bool,
}

impl ResponseParams {
    /// `τ` and `horizon` are 10⁹ s (10¹⁸ ns): any age below
    /// ≈ 2.1 h quantises to a zero exponent, and no session-scale age
    /// exceeds the horizon.
    pub const NEUTRAL: Self = Self {
        tau: Duration::from_nanos(1_000_000_000_000_000_000),
        horizon: Duration::from_nanos(1_000_000_000_000_000_000),
        lambda_q16: RESP_ONE,
        contradict_w_min: 0,
        contradict_weight_min: 0,
        carve: false,
    };

    /// Validates the fixed-point ranges.
    ///
    /// # Errors
    ///
    /// [`ResponseError::InvalidParams`] when `tau` is not positive,
    /// `horizon` is negative, or `lambda_q16 > `[`RESP_ONE`].
    pub const fn validate(&self) -> Result<(), ResponseError> {
        if self.tau.as_nanos() <= 0 {
            return Err(ResponseError::InvalidParams {
                what: "tau must be > 0",
            });
        }
        if self.horizon.as_nanos() < 0 {
            return Err(ResponseError::InvalidParams {
                what: "horizon must be >= 0",
            });
        }
        if self.lambda_q16 > RESP_ONE {
            return Err(ResponseError::InvalidParams {
                what: "lambda_q16 must be <= RESP_ONE (decay never amplifies)",
            });
        }
        Ok(())
    }

    /// Converts a schema'd [`FusionResponseConfig`] into fixed-point form:
    /// seconds → nanoseconds and `λ` → Q0.16, each with `f64::round` (ties
    /// away, the one rounding rule), saturating at the `i64` nanosecond
    /// range. Validates the config first (its own `#[param]` bounds), then
    /// the converted values.
    ///
    /// # Errors
    ///
    /// [`ResponseError::Config`] when the config violates its schema
    /// bounds; [`ResponseError::InvalidParams`] when the converted values
    /// fail [`ResponseParams::validate`] (unreachable for a config inside
    /// its bounds — kept as explicit defence).
    pub fn from_config(config: &FusionResponseConfig) -> Result<Self, ResponseError> {
        config.validate()?;
        let params = Self {
            tau: duration_from_secs_f64(config.tau_seconds),
            horizon: duration_from_secs_f64(config.horizon_seconds),
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            // λ ∈ [0, 1] by schema bounds ⇒ product ∈ [0, 65536]
            lambda_q16: (config.lambda * f64::from(RESP_ONE)).round() as u32,
            contradict_w_min: config.contradiction_w_min,
            contradict_weight_min: config.contradiction_weight_min,
            carve: config.carve,
        };
        params.validate()?;
        Ok(params)
    }
}

/// Seconds → [`Duration`] with `f64::round` on the nanosecond count,
/// saturating at the `i64` range (config-time only; the schema bounds keep
/// inputs finite and non-negative).
fn duration_from_secs_f64(secs: f64) -> Duration {
    let ns = (secs * 1e9).round();
    if ns >= 9.2e18 {
        return Duration::from_nanos(i64::MAX);
    }
    if ns <= -9.2e18 {
        return Duration::from_nanos(i64::MIN);
    }
    #[allow(clippy::cast_possible_truncation)] // range-checked above
    Duration::from_nanos(ns as i64)
}

/// A failure to build response parameters.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ResponseError {
    /// A parameter failed validation.
    #[error("invalid response parameter: {what}")]
    InvalidParams {
        /// What was wrong.
        what: &'static str,
    },
    /// The source [`FusionResponseConfig`] violated its schema bounds.
    #[error("invalid response config: {0}")]
    Config(#[from] ConfigError),
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The committed table must equal its defining formula, recomputed
    /// here from `f64::exp` (test-only float use; the runtime path never
    /// calls it).
    #[test]
    fn exp_table_matches_its_definition() {
        for (k, &e_k) in EXP_NEG_POW2_Q16.iter().enumerate() {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let expected = (65536.0 * (-2f64.powi(i32::try_from(k).expect("small") - 16)).exp())
                .round() as u32;
            assert_eq!(e_k, expected, "table entry k = {k}");
        }
        // k = 20 would round to 0 — the short-circuit boundary.
        assert_eq!((65536.0 * (-16.0f64).exp()).round(), 0.0);
    }

    #[test]
    fn recency_identity_and_zero_edges() {
        let tau = Duration::from_millis(500);
        assert_eq!(recency_q16(Duration::from_nanos(-1), tau), RESP_ONE);
        assert_eq!(recency_q16(Duration::ZERO, tau), RESP_ONE);
        // Half an lsb of exponent still rounds to zero exponent ⇒ r = 1.
        assert_eq!(recency_q16(Duration::from_nanos(3), tau), RESP_ONE);
        // 16 τ and beyond is exactly zero.
        assert_eq!(recency_q16(Duration::from_secs(8), tau), 0);
        assert_eq!(recency_q16(Duration::from_nanos(i64::MAX), tau), 0);
    }

    /// The integer evaluation tracks the real exponential closely (a few
    /// parts in 10⁴ — module docs) and is non-increasing in age.
    #[test]
    fn recency_tracks_exp_and_is_monotone() {
        let tau = Duration::from_millis(500);
        let mut last = RESP_ONE + 1;
        for age_ms in [1, 10, 50, 125, 250, 500, 750, 1000, 1500, 2000, 4000] {
            let r = recency_q16(Duration::from_millis(age_ms), tau);
            #[allow(clippy::cast_precision_loss)]
            let truth = 65536.0 * (-(age_ms as f64) / 500.0).exp();
            let err = (f64::from(r) - truth).abs();
            assert!(err <= 32.0, "age {age_ms} ms: r = {r}, truth {truth}");
            assert!(r < last, "r must strictly decrease over these ages");
            last = r;
        }
    }

    #[test]
    fn neutral_params_are_the_exact_identity() {
        let n = ResponseParams::NEUTRAL;
        n.validate().expect("neutral is valid");
        // Below τ/2^17 ≈ 2.1 h of age the exponent quantises to exactly 0.
        for age_s in [0, 1, 60, 3600, 7000] {
            assert_eq!(
                recency_q16(Duration::from_secs(age_s), n.tau),
                RESP_ONE,
                "age {age_s} s"
            );
        }
        // The documented outer bound: a full week of age gives r = 65496,
        // whose weight application is still the exact identity for every
        // w ≤ 819 (module docs, "Neutrality").
        let week = Duration::from_secs(7 * 24 * 3600);
        let r_week = recency_q16(week, n.tau);
        assert_eq!(r_week, 65496);
        for w in [0u16, 1, 7, 64, 256, 819] {
            assert_eq!(attenuate_weight(w, r_week), w, "w = {w}");
        }
        for w in [0u16, 1, 7, 64, 65535] {
            assert_eq!(attenuate_weight(w, RESP_ONE), w);
            assert_eq!(decay_weight(w, n.lambda_q16), w);
        }
        assert!(week.as_nanos() <= n.horizon.as_nanos());
    }

    #[test]
    fn factor_application_rounds_half_away() {
        // 3 · 32768 / 65536 = 1.5 → 2 (half away from zero).
        assert_eq!(apply_factor_q16(3, RESP_ONE / 2), 2);
        assert_eq!(apply_factor_q16(64, 0), 0);
        assert_eq!(apply_factor_q16(0, RESP_ONE), 0);
        assert_eq!(apply_factor_q16(u16::MAX, RESP_ONE), u16::MAX);
    }

    #[test]
    fn factor_application_saturates_before_narrowing() {
        // An out-of-range public factor can round to 65536, which must not
        // wrap to zero when narrowed to u16.
        assert_eq!(apply_factor_q16(u16::MAX, RESP_ONE + 1), u16::MAX);
    }

    #[test]
    fn w_max_derivation_and_rejections() {
        assert_eq!(derive_w_max(4.0, 16.0).expect("valid"), 32);
        assert_eq!(derive_w_max(2.0, 45.0).expect("valid"), 45);
        assert_eq!(derive_w_max(1.0e9, 1.0e5).expect("valid"), u16::MAX);
        assert!(derive_w_max(f64::NAN, 1.0).is_err());
        assert!(derive_w_max(1.0, 0.0).is_err());
        assert!(derive_w_max(-1.0, 1.0).is_err());
        assert!(derive_w_max(1.0, f64::INFINITY).is_err());
    }

    #[test]
    fn params_validation_rejects_out_of_range() {
        let mut p = ResponseParams::NEUTRAL;
        p.tau = Duration::ZERO;
        assert!(p.validate().is_err());
        let mut p = ResponseParams::NEUTRAL;
        p.horizon = Duration::from_nanos(-1);
        assert!(p.validate().is_err());
        let mut p = ResponseParams::NEUTRAL;
        p.lambda_q16 = RESP_ONE + 1;
        assert!(p.validate().is_err());
    }

    #[test]
    fn from_config_converts_and_neutral_config_is_neutral() {
        let neutral = ResponseParams::from_config(&FusionResponseConfig::neutral())
            .expect("neutral config valid");
        assert_eq!(neutral, ResponseParams::NEUTRAL);

        let cfg = FusionResponseConfig {
            lambda: 0.5,
            tau_seconds: 0.5,
            horizon_seconds: 2.0,
            carve: true,
            ..FusionResponseConfig::neutral()
        };
        let p = ResponseParams::from_config(&cfg).expect("valid");
        assert_eq!(p.lambda_q16, 32768);
        assert_eq!(p.tau, Duration::from_millis(500));
        assert_eq!(p.horizon, Duration::from_secs(2));
        assert!(p.carve);

        let bad = FusionResponseConfig {
            lambda: 1.5,
            ..FusionResponseConfig::neutral()
        };
        assert!(matches!(
            ResponseParams::from_config(&bad),
            Err(ResponseError::Config(_))
        ));
    }

    /// The `i128` helper follows the same half-away rule as the `i64` one
    /// on both signs (its doc contract), even though its only caller
    /// passes non-negative numerators: −3/2 = −1.5 rounds to −2, −5/4 =
    /// −1.25 rounds to −1, and the positive mirror images are +2 and +1.
    #[test]
    fn i128_rounding_is_half_away_on_both_signs() {
        assert_eq!(div_round_half_away_i128(3, 2), 2);
        assert_eq!(div_round_half_away_i128(-3, 2), -2);
        assert_eq!(div_round_half_away_i128(5, 4), 1);
        assert_eq!(div_round_half_away_i128(-5, 4), -1);
        assert_eq!(div_round_half_away_i128(-4, 2), -2);
    }

    /// `target_forget_seconds` must be strictly positive: zero is
    /// rejected with its own message, not clamped up to `W_max = 1`.
    #[test]
    fn w_max_rejects_zero_forgetting_time() {
        assert_eq!(
            derive_w_max(0.0, 16.0),
            Err(ResponseError::InvalidParams {
                what: "target_forget_seconds must be finite and > 0",
            })
        );
        // The smallest positive value is accepted (and clamps to 1).
        assert_eq!(derive_w_max(f64::from_bits(1), 16.0), Ok(1));
    }

    /// `horizon` must be non-negative: exactly zero is legal ("reject any
    /// positive age"), one nanosecond below is not.
    #[test]
    fn zero_horizon_is_valid() {
        let p = ResponseParams {
            horizon: Duration::ZERO,
            ..ResponseParams::NEUTRAL
        };
        assert_eq!(p.validate(), Ok(()));
    }
}
