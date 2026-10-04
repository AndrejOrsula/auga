//! Model-neutral provider for calibrated metric-depth frames.
//!
//! This provider accepts axial camera-z measurements. Invalid depth samples
//! are represented as `NaN`, which CPU fusion rejects using its shared
//! `valid_depth` rule (`cpu.rs`, `valid_depth`), and are also marked false in
//! [`GeometryObs::validity`](auga_core::GeometryObs::validity). Their range
//! standard deviation is `f32::MAX`, a finite positive sentinel meaning no
//! confidence; valid pixels use the stereo model `z²·δ/(f·b)`.

use auga_core::{
    Buf, Demand, DepthBuf, DepthUncertainty, FrameInstance, GeometryEvidence, GeometryObs,
    GeometryProvider, Intrinsics, Payload, PositiveFinite, ProviderBatch, ProviderError,
    ProviderId, ProviderManifest, ResolvedView, SourceId, ValidityMask,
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RgbdCalibrationError {
    /// The calibration reference was empty or whitespace-only.
    EmptyReference,
    /// The calibration provenance was empty or whitespace-only.
    EmptyProvenance,
}

impl core::fmt::Display for RgbdCalibrationError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::EmptyReference => f.write_str("calibration reference must not be empty"),
            Self::EmptyProvenance => f.write_str("calibration provenance must not be empty"),
        }
    }
}

impl std::error::Error for RgbdCalibrationError {}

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
#[derive(Debug, Clone)]
pub struct RgbdProvider {
    id: ProviderId,
    source: SourceId,
    calibration: RgbdCalibration,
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
                let sigma = f64::from(z).powi(2) * self.calibration.disparity_noise_px.get()
                    / (intrinsics.fx() * self.calibration.baseline_m.get());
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
                output_depth.push(z);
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
        ProviderManifest::new("rgbd", None)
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
