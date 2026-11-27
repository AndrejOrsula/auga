//! ```text
//! g(σ) = 1 / (1 + (σ / σ_g)²)
//! m(σ) = 1 / (1 + (σ / σ_m)²)
//! k(r) = 1 / (1 + (r / r_k)²)
//! h(cos θ) = max(cos θ, 0)^p
//! a(σ_n) = 1 / (1 + (σ_n / σ_a)²)
//! c(confidence) = confidence
//! σ_eff = sqrt(σ_pose² + (v · σ_t)²)  (with a declared stamp_speed v)
//! ```
//!
//! The geometry and pose scales are standard deviations in metres; the range
//! scale is a distance in metres; normal-angle scales are radians. Timestamp
//! uncertainty contributes to the pose curve only with a declared speed bound
//! in metres per second; otherwise the pose input stays unchanged.
//! `factor` returns the curve's `f64` value and
//! `factor_q16` that value as a Q0.16 multiplier. A neutral curve returns
//! exactly one for every input; an active curve maps an invalid measurement
//! (negative or non-finite σ or range, a cosine outside `[-1, 1]`, or
//! confidence outside `[0, 1]` or non-finite) to zero, the conservative
//! direction. This
//! module is CPU-only: incidence is defined here, but the current evidence
//! evidence does not provide both a normal and view direction where the
//! update runs, so the CPU integrator leaves that factor neutral.

use core::num::NonZeroU8;

use auga_core::PositiveFinite;

use crate::response::RESP_ONE;

/// A Lorentz uncertainty curve `1 / (1 + (σ / scale)²)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LorentzCurve {
    /// Exact identity, including for invalid measurements.
    Neutral,
    /// Scale in the same units as the input standard deviation.
    Scale(PositiveFinite<f64>),
}

impl LorentzCurve {
    /// Neutral curve.
    pub const NEUTRAL: Self = Self::Neutral;

    /// Evaluates the floating-point factor. Invalid σ (negative or
    /// non-finite) conservatively returns zero.
    #[must_use]
    pub fn factor(self, sigma: f64) -> f64 {
        match self {
            Self::Neutral => 1.0,
            Self::Scale(scale) if sigma.is_finite() && sigma >= 0.0 => {
                // A plain product, not `powi`, whose precision Rust leaves
                // unspecified.
                let ratio = sigma / scale.get();
                1.0 / (1.0 + ratio * ratio)
            }
            Self::Scale(_) => 0.0,
        }
    }

    /// Evaluates the curve as Q0.16.
    #[must_use]
    pub fn factor_q16(self, sigma: f64) -> u32 {
        factor_q16(self.factor(sigma))
    }
}

impl Default for LorentzCurve {
    fn default() -> Self {
        Self::NEUTRAL
    }
}

/// Incidence curve `max(cos θ, 0)^p`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IncidenceCurve {
    /// Exact identity.
    Neutral,
    /// Positive integer exponent.
    Exponent(NonZeroU8),
}

impl IncidenceCurve {
    /// Neutral curve.
    pub const NEUTRAL: Self = Self::Neutral;

    /// Evaluates the floating-point factor. Cosines outside `[-1, 1]` or
    /// non-finite values conservatively return zero.
    #[must_use]
    pub fn factor(self, cos_theta: f64) -> f64 {
        match self {
            Self::Neutral => 1.0,
            Self::Exponent(power) if cos_theta.is_finite() && (-1.0..=1.0).contains(&cos_theta) => {
                let base = cos_theta.max(0.0);
                let mut value = 1.0;
                for _ in 0..power.get() {
                    value *= base;
                }
                value
            }
            Self::Exponent(_) => 0.0,
        }
    }

    /// Evaluates the curve as Q0.16.
    #[must_use]
    pub fn factor_q16(self, cos_theta: f64) -> u32 {
        factor_q16(self.factor(cos_theta))
    }
}

impl Default for IncidenceCurve {
    fn default() -> Self {
        Self::NEUTRAL
    }
}

/// Free-space ray confidence curve.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConfidenceCurve {
    /// Exact identity, including for invalid measurements.
    #[default]
    Neutral,
    /// Confidence itself, in `[0, 1]`; invalid values return zero.
    Linear,
}

impl ConfidenceCurve {
    /// Neutral curve.
    pub const NEUTRAL: Self = Self::Neutral;

    /// Evaluates the factor, conservatively rejecting invalid confidence.
    #[must_use]
    pub fn factor(self, confidence: f64) -> f64 {
        match self {
            Self::Neutral => 1.0,
            Self::Linear if confidence.is_finite() && (0.0..=1.0).contains(&confidence) => {
                confidence
            }
            Self::Linear => 0.0,
        }
    }

    /// Evaluates the curve as Q0.16.
    #[must_use]
    pub fn factor_q16(self, confidence: f64) -> u32 {
        factor_q16(self.factor(confidence))
    }
}

/// Measurement-quality curves that scale fusion weights. Defaults are
/// neutral.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct WeightCurves {
    /// Geometry uncertainty `g(σ)`.
    pub geometry: LorentzCurve,
    /// Pose uncertainty `m(σ)`.
    pub pose: LorentzCurve,
    /// Sensor range `k(r)`.
    pub range: LorentzCurve,
    /// Incidence `h(cos θ)`; currently not applied by CPU fusion.
    pub incidence: IncidenceCurve,
    /// Oriented-point normal uncertainty `a(σ_n)`, with σ in radians.
    pub normal_angle: LorentzCurve,
    /// Free-space ray confidence.
    pub ray_confidence: ConfidenceCurve,
    /// Declared sensor speed bound, metres per second. `None` omits the
    /// timestamp term from the pose curve's input.
    pub stamp_speed: Option<PositiveFinite<f64>>,
}

impl WeightCurves {
    /// All curves return exactly one.
    pub const NEUTRAL: Self = Self {
        geometry: LorentzCurve::NEUTRAL,
        pose: LorentzCurve::NEUTRAL,
        range: LorentzCurve::NEUTRAL,
        incidence: IncidenceCurve::NEUTRAL,
        normal_angle: LorentzCurve::NEUTRAL,
        ray_confidence: ConfidenceCurve::NEUTRAL,
        stamp_speed: None,
    };

    /// True when all curves are neutral and the timestamp speed is absent.
    #[must_use]
    pub const fn is_neutral(self) -> bool {
        matches!(self.geometry, LorentzCurve::Neutral)
            && matches!(self.pose, LorentzCurve::Neutral)
            && matches!(self.range, LorentzCurve::Neutral)
            && matches!(self.incidence, IncidenceCurve::Neutral)
            && matches!(self.normal_angle, LorentzCurve::Neutral)
            && matches!(self.ray_confidence, ConfidenceCurve::Neutral)
            && self.stamp_speed.is_none()
    }

    /// Pose input with optional timestamp-motion uncertainty. The norm is
    /// scaled by the larger magnitude so intermediate squares cannot
    /// overflow, and uses only division, products and one `sqrt` (all
    /// correctly rounded) rather than `hypot`, whose result depends on the
    /// platform's libm. A genuinely overflowing product or norm becomes
    /// infinity and a NaN stays NaN; an active pose curve maps both to zero.
    pub(crate) fn effective_pose_sigma(
        self,
        pose_sigma: f64,
        stamp_std_dev: PositiveFinite<f64>,
    ) -> f64 {
        match self.stamp_speed {
            None => pose_sigma,
            Some(speed) => scaled_norm(pose_sigma, speed.get() * stamp_std_dev.get()),
        }
    }
}

/// Multiplies floating-point factors in f64, then rounds half away from
/// zero and clamps to `[0, 65536]`. Non-finite/negative inputs become zero.
#[must_use]
pub fn product_q16(factors: &[f64]) -> u32 {
    let mut product = 1.0_f64;
    for factor in factors {
        if !factor.is_finite() || *factor < 0.0 {
            return 0;
        }
        product = (product * factor).min(1.0);
    }
    factor_q16(product)
}

fn factor_q16(value: f64) -> u32 {
    if !value.is_finite() || value < 0.0 {
        return 0;
    }
    let q = (value * f64::from(RESP_ONE))
        .round()
        .clamp(0.0, f64::from(RESP_ONE));
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        q as u32
    }
}

/// `sqrt(a² + b²)` without overflowing intermediate squares, from IEEE
/// correctly rounded operations only, so every platform returns the same bits.
fn scaled_norm(a: f64, b: f64) -> f64 {
    let (a, b) = (a.abs(), b.abs());
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    let big = a.max(b);
    if big == 0.0 || big.is_infinite() {
        return big;
    }
    let (x, y) = (a / big, b / big);
    big * (x * x + y * y).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaled_norm_is_exact_on_pythagorean_triples_and_propagates_nan() {
        assert_eq!(scaled_norm(3.0, 4.0), 5.0);
        assert_eq!(scaled_norm(0.0, 0.0), 0.0);
        assert_eq!(scaled_norm(-3.0, 0.0), 3.0);
        assert_eq!(scaled_norm(f64::INFINITY, 1.0), f64::INFINITY);
        assert!(scaled_norm(f64::NAN, 1.0).is_nan());
        assert!(scaled_norm(1.0, f64::NAN).is_nan());
        // No overflow where the unscaled squares would overflow.
        let big = scaled_norm(3e200, 4e200);
        assert!((big / 5e200 - 1.0).abs() < 1e-15, "{big}");
    }

    #[test]
    fn timestamp_motion_uses_overflow_safe_norm_and_none_is_identity() {
        let stamp = PositiveFinite::new(2.0).expect("positive stamp uncertainty");
        let curves = WeightCurves {
            stamp_speed: Some(PositiveFinite::new(2.0).expect("positive speed")),
            ..WeightCurves::NEUTRAL
        };
        assert_eq!(curves.effective_pose_sigma(3.0, stamp), 5.0);
        assert_eq!(WeightCurves::NEUTRAL.effective_pose_sigma(3.0, stamp), 3.0);
        let huge_stamp = PositiveFinite::new(2e200).expect("finite stamp");
        let huge_sigma = curves.effective_pose_sigma(3e200, huge_stamp);
        assert!(huge_sigma.is_finite());
        assert!((huge_sigma / 5e200 - 1.0).abs() < 1e-15);
        assert_eq!(LorentzCurve::Scale(stamp).factor(huge_sigma), 0.0);
        let overflow = WeightCurves {
            stamp_speed: Some(PositiveFinite::new(f64::MAX).expect("finite speed")),
            ..WeightCurves::NEUTRAL
        }
        .effective_pose_sigma(3.0, stamp);
        assert_eq!(overflow, f64::INFINITY);
        assert_eq!(LorentzCurve::Scale(stamp).factor(overflow), 0.0);
    }
}
