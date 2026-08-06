//! Honest uncertainty for analytically exact data.
//!
//! [`PositiveFinite`] forbids `σ = 0` by design: a zero σ claims
//! perfect certainty and no *measurement* has it. Analytic truth is the one
//! case that genuinely is exact — but rather than weaken the type, this
//! module states the exactness explicitly:
//!
//! - [`SigmaModel::truth`] fills every σ with [`TRUTH_EPSILON`] =
//!   `1e-9` (SI base unit of the field: metres or radians or seconds).
//!   The value is **not a measurement-noise claim**; it is the honest
//!   encoding of "exact up to the arithmetic itself" — comfortably above
//!   `f64` rounding of scene-scale quantities and far below any tolerance
//!   a test or the fusion core would ever weight against.
//! - [`SigmaModel::synthetic`] is the configurable variant for future
//!   noise-injection scenes: every σ is caller-stated, nothing defaults.
//!
//! Ray confidence is a [`Probability`], whose *endpoints are legal when
//! stated* — analytic free-space rays really are certainly free, so
//! `truth()` states `1.0` explicitly rather than inventing a fake doubt.

use auga_core::{
    Covariance3, Covariance6, FrameTransformUncertainty, InvalidValue, PositiveFinite, Probability,
};

/// The documented ε standing in for "σ of an exact analytic value", in the
/// SI base unit of whichever field it fills (m, rad or s). See the
/// [module docs](self) for why it exists and why it is not zero.
pub const TRUTH_EPSILON: f64 = 1e-9;

/// The per-field σ every analytic generator stamps into its evidence.
///
/// No `Default` and no optimistic fallback: construct via
/// [`SigmaModel::truth`] (exactness, stated) or [`SigmaModel::synthetic`]
/// (every value caller-chosen).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SigmaModel {
    /// 1-σ range error per depth pixel, metres.
    pub range_std_m: PositiveFinite<f32>,
    /// 1-σ per-axis position error per oriented point, metres.
    pub position_std_m: PositiveFinite<f64>,
    /// 1-σ angular error of each free-side normal, radians.
    pub normal_angle_std_rad: PositiveFinite<f32>,
    /// Per-ray confidence that a free-space segment is genuinely free.
    pub ray_confidence: Probability,
    /// 1-σ per-axis error of the evidence-frame resolution (used on both
    /// the pose and calibration covariance diagonals), metres / radians.
    pub frame_std: PositiveFinite<f64>,
    /// 1-σ timestamp error of the evidence-frame resolution, seconds.
    pub stamp_std_s: PositiveFinite<f64>,
}

impl SigmaModel {
    /// The exact-truth model: every σ is [`TRUTH_EPSILON`], ray confidence
    /// is a stated `1.0`. See the [module docs](self) for the semantics.
    ///
    /// # Errors
    ///
    /// Never in practice — the constants satisfy every validator; the
    /// `Result` only exists because the honest constructors are fallible
    /// and this crate does not panic.
    pub fn truth() -> Result<Self, InvalidValue> {
        Ok(Self {
            // `TRUTH_EPSILON` is representable exactly enough in f32 for a
            // σ; the cast cannot produce zero or infinity.
            range_std_m: PositiveFinite::new(TRUTH_EPSILON as f32)?,
            position_std_m: PositiveFinite::new(TRUTH_EPSILON)?,
            normal_angle_std_rad: PositiveFinite::new(TRUTH_EPSILON as f32)?,
            ray_confidence: Probability::new(1.0)?,
            frame_std: PositiveFinite::new(TRUTH_EPSILON)?,
            stamp_std_s: PositiveFinite::new(TRUTH_EPSILON)?,
        })
    }

    /// A fully caller-stated model for synthetic-noise scenes.
    #[must_use]
    pub const fn synthetic(
        range_std_m: PositiveFinite<f32>,
        position_std_m: PositiveFinite<f64>,
        normal_angle_std_rad: PositiveFinite<f32>,
        ray_confidence: Probability,
        frame_std: PositiveFinite<f64>,
        stamp_std_s: PositiveFinite<f64>,
    ) -> Self {
        Self {
            range_std_m,
            position_std_m,
            normal_angle_std_rad,
            ray_confidence,
            frame_std,
            stamp_std_s,
        }
    }

    /// The frame-resolution uncertainty this model implies: diagonal
    /// `frame_std²` on both 6×6 covariances, `stamp_std_s` on the stamp.
    ///
    /// # Errors
    ///
    /// Never in practice (a finite diagonal matrix is always a valid
    /// covariance); propagated rather than unwrapped.
    pub fn frame_uncertainty(&self) -> Result<FrameTransformUncertainty, InvalidValue> {
        let var = self.frame_std.get() * self.frame_std.get();
        let mut diag = [0.0_f64; 36];
        for i in 0..6 {
            diag[i * 6 + i] = var;
        }
        Ok(FrameTransformUncertainty {
            pose_covariance: Covariance6::from_row_major(diag)?,
            calibration_covariance: Covariance6::from_row_major(diag)?,
            stamp_std_dev: self.stamp_std_s,
        })
    }

    /// The per-point position covariance this model implies (diagonal
    /// `position_std_m²`, m²).
    ///
    /// # Errors
    ///
    /// Never in practice; propagated rather than unwrapped.
    pub fn position_covariance(&self) -> Result<Covariance3, InvalidValue> {
        let var = self.position_std_m.get() * self.position_std_m.get();
        Covariance3::from_row_major([var, 0.0, 0.0, 0.0, var, 0.0, 0.0, 0.0, var])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truth_model_is_constructible_and_epsilon_not_zero() {
        // Reason: `truth()` is checked fallible-but-infallible here.
        let m = SigmaModel::truth().expect("constants satisfy validators");
        assert!(m.range_std_m.get() > 0.0);
        assert_eq!(f64::from(m.range_std_m.get()), f64::from(1e-9_f32));
        assert_eq!(
            m.ray_confidence.get(),
            1.0,
            "certainty stated, not defaulted"
        );
        let f = m.frame_uncertainty().expect("diagonal is a covariance");
        assert_eq!(f.pose_covariance.diagonal(), [1e-18; 6]);
        assert_eq!(f.stamp_std_dev.get(), 1e-9);
        let c = m.position_covariance().expect("diagonal is a covariance");
        assert_eq!(c.diagonal(), [1e-18; 3]);
    }
}
