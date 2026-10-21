//! Model-neutral provider for calibrated metric-depth frames.
//!
//! This provider accepts axial camera-z measurements. Invalid depth samples
//! are represented as `NaN`, which CPU fusion rejects using its shared
//! `valid_depth` rule (`cpu.rs`, `valid_depth`), and are also marked false in
//! [`GeometryObs::validity`](auga_core::GeometryObs::validity). Their range
//! standard deviation is `f32::MAX`, a finite positive sentinel meaning no
//! confidence; valid pixels use the stereo model `z²·δ/(f·b)`.

use auga_core::{
    Buf, Demand, DepthBuf, DepthUncertainty, EvidenceKind, FrameInstance, GeometryEvidence,
    GeometryObs, GeometryProvider, Intrinsics, Payload, PositiveFinite, ProviderBatch,
    ProviderError, ProviderId, ProviderManifest, ResolvedView, SourceId, UncertaintyDeclaration,
    ValidityMask,
};

/// Calibrated stereo constants for one model-neutral source.
#[derive(Debug, Clone, PartialEq)]
pub struct RgbdCalibration {
    reference: String,
    baseline_m: PositiveFinite<f64>,
    disparity_noise_px: PositiveFinite<f64>,
    provenance: String,
}

/// Rejection reasons for [`RgbdCalibration::new`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum RgbdCalibrationError {
    /// The calibration reference was empty or whitespace-only.
    #[error("calibration reference must not be empty")]
    EmptyReference,
    /// The calibration provenance was empty or whitespace-only.
    #[error("calibration provenance must not be empty")]
    EmptyProvenance,
}

impl RgbdCalibration {
    /// Creates calibration with an explicit reference and provenance for
    /// baseline and disparity-noise values.
    pub fn new(
        reference: String,
        baseline_m: PositiveFinite<f64>,
        disparity_noise_px: PositiveFinite<f64>,
        provenance: String,
    ) -> Result<Self, RgbdCalibrationError> {
        if reference.trim().is_empty() {
            return Err(RgbdCalibrationError::EmptyReference);
        }
        if provenance.trim().is_empty() {
            return Err(RgbdCalibrationError::EmptyProvenance);
        }
        Ok(Self {
            reference,
            baseline_m,
            disparity_noise_px,
            provenance,
        })
    }

    /// Calibration identity supplied by the caller.
    #[must_use]
    pub fn reference(&self) -> &str {
        &self.reference
    }

    /// Provenance for baseline and disparity-noise values.
    #[must_use]
    pub fn provenance(&self) -> &str {
        &self.provenance
    }
}

/// Converts one configured source's calibrated axial metric-depth frames.
///
/// Declares uncertainty model `auga_fusion.rgbd.stereo_depth`, version `1`:
/// valid pixels use calibrated stereo σ `z²·δ/(f·b)`, invalid pixels carry
/// the `f32::MAX` sentinel, and resolved frame uncertainty passes through.
#[derive(Debug, Clone)]
pub struct RgbdProvider {
    id: ProviderId,
    source: SourceId,
    calibration: RgbdCalibration,
}

/// Stereo depth σ, `z² · noise / (fx · baseline)`, evaluated as
/// `(z / baseline) · (noise / fx) · z` on the operands' significands with
/// their binary exponents summed separately.
///
/// Scaling every operand by an exact power of two leaves each IEEE rounding
/// unchanged while results stay normal, so the value is bit-identical to the
/// direct product wherever none of its intermediates leaves `f64`'s normal
/// range, and still correct where one would underflow or overflow (a tiny
/// `z / baseline` times a huge `noise / fx`). `None` when the result is far
/// outside `f32`'s range, which the caller refuses either way.
fn depth_sigma(z: f64, baseline: f64, noise: f64, fx: f64) -> Option<f64> {
    let (mz, ez) = split_exponent(z)?;
    let (mb, eb) = split_exponent(baseline)?;
    let (mn, en) = split_exponent(noise)?;
    let (mf, ef) = split_exponent(fx)?;
    // Each significand is in [1, 2), so the product is in (1/4, 8).
    let significand = (mz / mb) * (mn / mf) * mz;
    let exponent = ez
        .checked_sub(eb)?
        .checked_add(en)?
        .checked_sub(ef)?
        .checked_add(ez)?;
    // f32 spans 2^-149 ..= 2^128; anything further out is refused by the
    // caller's range check, so it need not be represented here.
    if !(-200..=200).contains(&exponent) {
        return None;
    }
    Some(significand * power_of_two(exponent)?)
}

/// `x = m · 2^e` with `m` in `[1, 2)`, exactly; `None` unless `x` is
/// positive and finite.
fn split_exponent(x: f64) -> Option<(f64, i32)> {
    const SUBNORMAL_SHIFT: i32 = 64;
    if !(x.is_finite() && x > 0.0) {
        return None;
    }
    let (normal, shift) = if x < f64::MIN_POSITIVE {
        (x * power_of_two(SUBNORMAL_SHIFT)?, SUBNORMAL_SHIFT)
    } else {
        (x, 0)
    };
    let bits = normal.to_bits();
    let biased = i32::try_from((bits >> 52) & 0x7ff).ok()?;
    let significand = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023_u64 << 52));
    Some((significand, biased - 1023 - shift))
}

/// `2^e` for a normal-range exponent, built from its bit pattern.
fn power_of_two(e: i32) -> Option<f64> {
    if !(-1022..=1023).contains(&e) {
        return None;
    }
    let biased = u64::try_from(e + 1023).ok()?;
    Some(f64::from_bits(biased << 52))
}

impl RgbdProvider {
    /// Creates a provider for one source and its required stereo calibration.
    #[must_use]
    pub const fn new(id: ProviderId, source: SourceId, calibration: RgbdCalibration) -> Self {
        Self {
            id,
            source,
            calibration,
        }
    }

    /// The calibration used by this provider.
    #[must_use]
    pub const fn calibration(&self) -> &RgbdCalibration {
        &self.calibration
    }

    fn convert(
        &self,
        depth: &DepthBuf,
        view: &ResolvedView,
        intrinsics: Intrinsics,
        stamp: auga_core::Timestamp,
    ) -> Result<GeometryObs, ProviderError> {
        if depth.width() != intrinsics.width() || depth.height() != intrinsics.height() {
            return Err(ProviderError::Failed(
                "depth dimensions do not match resolved intrinsics".to_owned(),
            ));
        }
        let len = usize::try_from(depth.width())
            .ok()
            .and_then(|width| {
                usize::try_from(depth.height())
                    .ok()
                    .and_then(|height| width.checked_mul(height))
            })
            .ok_or_else(|| ProviderError::Failed("depth dimensions overflow".to_owned()))?;
        if depth.depth().len() != len || depth.validity().len() != len {
            return Err(ProviderError::Failed(
                "malformed depth buffer dimensions".to_owned(),
            ));
        }

        let mut output_depth = Vec::new();
        output_depth
            .try_reserve_exact(len)
            .map_err(|_| ProviderError::Failed("depth buffer allocation failed".to_owned()))?;
        let mut output_sigma = Vec::new();
        output_sigma.try_reserve_exact(len).map_err(|_| {
            ProviderError::Failed("uncertainty buffer allocation failed".to_owned())
        })?;

        let mut valid_count = 0_usize;
        for index in 0..len {
            let sample = if depth.validity().get(index) == Some(true) {
                depth.depth().get(index).copied()
            } else {
                None
            };
            let valid_z = sample.filter(|z| z.is_finite() && *z > 0.0);
            if let Some(z) = valid_z {
                valid_count += 1;
                let depth_z = z;
                let sigma = depth_sigma(
                    f64::from(depth_z),
                    self.calibration.baseline_m.get(),
                    self.calibration.disparity_noise_px.get(),
                    intrinsics.fx(),
                )
                .unwrap_or(f64::NAN);
                if !sigma.is_finite()
                    || sigma < f64::from(f32::from_bits(1))
                    || sigma > f64::from(f32::MAX)
                {
                    return Err(ProviderError::Failed(
                        "computed depth uncertainty is outside f32 range".to_owned(),
                    ));
                }
                #[allow(clippy::cast_possible_truncation)] // f32 is the seam's stored σ type.
                let sigma = sigma as f32;
                let positive = PositiveFinite::new(sigma).map_err(|error| {
                    ProviderError::Failed(format!("invalid computed depth uncertainty: {error}"))
                })?;
                output_depth.push(depth_z);
                output_sigma.push(positive);
            } else {
                output_depth.push(f32::NAN);
                output_sigma.push(
                    PositiveFinite::new(f32::MAX)
                        .map_err(|error| ProviderError::Failed(error.to_string()))?,
                );
            }
        }
        if valid_count == 0 {
            return Err(ProviderError::Failed(
                "depth frame contains no valid pixels".to_owned(),
            ));
        }

        let validity = ValidityMask::try_from_fn(len, |index| {
            depth.validity().get(index) == Some(true)
                && depth
                    .depth()
                    .get(index)
                    .is_some_and(|z| z.is_finite() && *z > 0.0)
        })
        .map_err(|error| ProviderError::Failed(error.to_string()))?;

        Ok(GeometryObs {
            provider: self.id,
            stamp,
            evidence: GeometryEvidence::DepthMap {
                depth: Buf::from_vec(output_depth),
                intrinsics,
                view: view.view,
                uncertainty: DepthUncertainty {
                    range_std_dev: Buf::from_vec(output_sigma),
                    view: view.uncertainty,
                },
            },
            validity,
        })
    }
}

impl GeometryProvider for RgbdProvider {
    fn id(&self) -> ProviderId {
        self.id
    }

    fn manifest(&self) -> ProviderManifest {
        ProviderManifest::new(
            "rgbd",
            None,
            vec![EvidenceKind::DepthMap],
            UncertaintyDeclaration::EstimatedModel {
                model_id: "auga_fusion.rgbd.stereo_depth".into(),
                version: "1".into(),
            },
        )
        // Infallible: one evidence kind and non-blank model/version literals.
        .expect("static provider manifest satisfies validation")
    }

    fn demand(&self) -> Demand {
        Demand::new(vec![self.source], None)
    }

    fn produce(&mut self, batch: ProviderBatch) -> Result<Vec<GeometryObs>, ProviderError> {
        let mut output = Vec::new();
        output
            .try_reserve_exact(batch.observations.len())
            .map_err(|_| ProviderError::Failed("output allocation failed".to_owned()))?;
        for observation in batch
            .observations
            .iter()
            .filter(|o| o.source == self.source)
        {
            let mut matching_views = batch
                .views
                .iter()
                .filter(|v| v.source == observation.source && v.stamp == observation.stamp);
            let view = matching_views.next().ok_or(ProviderError::MissingInput(
                "matching acquisition-time resolved view",
            ))?;
            if matching_views.next().is_some() {
                return Err(ProviderError::Failed(
                    "multiple resolved views match source and acquisition stamp".to_owned(),
                ));
            }
            if view.view.from_instance() != FrameInstance::Sensor(observation.source) {
                return Err(ProviderError::Failed(
                    "resolved view pose sensor instance does not match observation source"
                        .to_owned(),
                ));
            }
            let intrinsics = view
                .intrinsics
                .ok_or(ProviderError::MissingInput("resolved camera intrinsics"))?;
            let Payload::Depth(depth) = &observation.payload else {
                return Err(ProviderError::Failed(
                    "demanded source observation is not metric depth".to_owned(),
                ));
            };
            output.push(self.convert(depth, view, intrinsics, observation.stamp)?);
        }
        if output.is_empty() {
            return Err(ProviderError::MissingInput(
                "batch carried no observation for the configured source",
            ));
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `split_exponent` refuses everything but positive finite input.
    #[test]
    fn split_exponent_refuses_non_positive_and_non_finite() {
        for x in [
            0.0,
            -0.0,
            -1.0,
            -f64::from_bits(1),
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ] {
            assert_eq!(split_exponent(x), None, "x = {x:e}");
        }
    }

    /// Hand-derived decompositions `x = m · 2^e`, `m ∈ [1, 2)`: normal
    /// values, the normal boundary `f64::MIN_POSITIVE = 2⁻¹⁰²²`, and
    /// subnormals, whose bit pattern is `k · 2⁻¹⁰⁷⁴` (1 → 2⁻¹⁰⁷⁴,
    /// 3 → 1.5 · 2⁻¹⁰⁷³, 2⁵¹ → 2⁻¹⁰²³).
    #[test]
    fn split_exponent_handles_normal_boundary_and_subnormal() {
        assert_eq!(split_exponent(1.0), Some((1.0, 0)));
        assert_eq!(split_exponent(3.0), Some((1.5, 1)));
        assert_eq!(split_exponent(0.375), Some((1.5, -2)));
        assert_eq!(split_exponent(f64::MIN_POSITIVE), Some((1.0, -1022)));
        assert_eq!(split_exponent(f64::from_bits(1)), Some((1.0, -1074)));
        assert_eq!(split_exponent(f64::from_bits(3)), Some((1.5, -1073)));
        assert_eq!(split_exponent(f64::from_bits(1 << 51)), Some((1.0, -1023)));
    }
}
