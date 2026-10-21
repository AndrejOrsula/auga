//! ```text
//! g(σ) = 1 / (1 + (σ / σ_g)²)
//! m(σ) = 1 / (1 + (σ / σ_m)²)
//! k(r) = 1 / (1 + (r / r_k)²)
//! h(cos θ) = max(cos θ, 0)^p
//! ```
//!
//! The geometry and pose scales are standard deviations in metres; the range
//! scale is a distance in metres. `factor` returns the curve's `f64` value and
//! `factor_q16` that value as a Q0.16 multiplier. A neutral curve returns
//! exactly one for every input; an active curve maps an invalid measurement
//! (negative or non-finite σ or range, a cosine outside `[-1, 1]`) to zero,
//! the conservative direction. This
//! module is CPU-only: incidence is defined here, but the current evidence
//! seam does not provide both a normal and a view direction at the update
//! site, so the CPU integrator leaves that factor neutral.

use core::num::NonZeroU8;

use auga_core::PositiveFinite;

use crate::response::RESP_ONE;

/// A Lorentz uncertainty curve `1 / (1 + (σ / scale)²)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LorentzCurve {
    /// Exact identity, including for invalid measurements.
    Neutral,
    /// Scale in metres.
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

/// Defaults are exactly neutral.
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
}

impl WeightCurves {
    /// All curves return exactly one.
    pub const NEUTRAL: Self = Self {
        geometry: LorentzCurve::NEUTRAL,
        pose: LorentzCurve::NEUTRAL,
        range: LorentzCurve::NEUTRAL,
        incidence: IncidenceCurve::NEUTRAL,
    };

    /// True when all curves are neutral.
    #[must_use]
    pub const fn is_neutral(self) -> bool {
        matches!(self.geometry, LorentzCurve::Neutral)
            && matches!(self.pose, LorentzCurve::Neutral)
            && matches!(self.range, LorentzCurve::Neutral)
            && matches!(self.incidence, IncidenceCurve::Neutral)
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
