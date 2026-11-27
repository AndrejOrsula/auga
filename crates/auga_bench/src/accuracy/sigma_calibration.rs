//! Samples preserve the complete provider provenance and Observed/Stale distinction.
//! Unobserved and out-of-domain cells have no σ or provider identity and stay coverage
//! counts. Bins are half-open; the calibration ratio band is fixed and inclusive. A declared scale
//! factor is recorded as metadata and never applied by this evaluation.
//!
//! Calibration groups cells into bins, so the ground-truth adapter scores each
//! DEM cell once regardless of how many ground-truth points it holds
//! ([`gt_calibration_cells`]); scoring points would weight cells by point density.

use core::fmt;

use auga_core::ground_truth::GroundTruthFile;
use auga_core::{DemCell, DemColumn, ProviderId};
use auga_fusion::dem::DemView;

use super::AccuracyError;
use super::harness::finite_mean;

/// Inclusive lower calibration ratio bound.
pub const SIGMA_RATIO_MIN: f64 = 0.7;
/// Inclusive upper calibration ratio bound.
pub const SIGMA_RATIO_MAX: f64 = 1.4;

/// Freshness class of one measured sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CalibrationVariant {
    /// Fresh measured cell.
    Observed,
    /// Measured but aged cell.
    Stale,
}

/// One measured evaluation cell.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationSample {
    /// Full provider contributor set.
    pub providers: Vec<ProviderId>,
    /// Freshness class.
    pub variant: CalibrationVariant,
    /// Predicted 1-σ, metres; must be finite and positive.
    pub sigma_m: f64,
    /// Realised signed error, metres; must be finite.
    pub error_m: f64,
}

/// Measured cells plus un-attributable coverage counts.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CalibrationInput {
    /// Samples with measured σ and error.
    pub samples: Vec<CalibrationSample>,
    /// All cells without a usable estimate, including out-of-domain cells.
    pub unobserved: usize,
    /// Caller-supplied out-of-domain count. The subset relation to
    /// `unobserved` is the caller's responsibility; this input is copied
    /// without checking it.
    pub out_of_domain: usize,
}

/// Stable key for one provider set and freshness class.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct PopulationKey {
    /// Complete sorted contributor set.
    pub providers: Vec<ProviderId>,
    /// Freshness class.
    pub variant: CalibrationVariant,
}

/// Result class for one bin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinVerdict {
    /// Sufficient and within the ratio calibration band.
    Pass,
    /// Sufficient and outside the ratio calibration band.
    Fail,
    /// Below the minimum population.
    Insufficient,
}

/// Statistics for one half-open σ interval.
#[derive(Debug, Clone, PartialEq)]
pub struct SigmaBin {
    /// Inclusive lower edge, metres.
    pub lower_m: f64,
    /// Exclusive upper edge, metres.
    pub upper_m: f64,
    /// Number of samples.
    pub count: usize,
    /// RMS realised error, absent when insufficient.
    pub rmse_m: Option<f64>,
    /// RMS predicted σ, absent when insufficient.
    pub sigma_rms_m: Option<f64>,
    /// RMSE divided by RMS σ, absent when insufficient.
    pub ratio: Option<f64>,
    /// Bin result.
    pub verdict: BinVerdict,
}

/// Verdict for one measured population.
#[derive(Debug, Clone, PartialEq)]
pub enum PopulationVerdict {
    /// At least one sufficient bin and every sufficient bin passes.
    Pass,
    /// Failing bin indices and their ratios.
    Fail {
        /// Failed bin indices and their measured ratios.
        bins: Vec<(usize, f64)>,
    },
    /// No bin has sufficient evidence.
    NoEvidence,
}

/// Result for one provider set and freshness class.
#[derive(Debug, Clone, PartialEq)]
pub struct PopulationReport {
    /// Population identity.
    pub key: PopulationKey,
    /// Measured samples, including out-of-range σ.
    pub measured: usize,
    /// Observed samples in this population (zero for a Stale population).
    pub observed: usize,
    /// Stale samples in this population (zero for an Observed population).
    pub stale: usize,
    /// Samples outside configured edge range.
    pub out_of_range: usize,
    /// Ordered bins.
    pub bins: Vec<SigmaBin>,
    /// Population conclusion.
    pub verdict: PopulationVerdict,
}

/// Global coverage accounting. Unobserved and out-of-domain cells lack provider
/// attribution, so they cannot be counted within provider populations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CoverageCounts {
    /// Current measured cells.
    pub observed: usize,
    /// Aged measured cells.
    pub stale: usize,
    /// Unobserved cells, including out-of-domain cells.
    pub unobserved: usize,
    /// Measured cells outside the configured σ range.
    pub out_of_range: usize,
    /// Cells outside the DEM domain. The ground-truth adapter
    /// ([`evaluate_sigma_calibration_from_gt`]) also counts each in `unobserved`;
    /// [`evaluate_sigma_calibration`] copies the caller's
    /// [`CalibrationInput::out_of_domain`] without checking that relation.
    pub out_of_domain: usize,
}

impl CoverageCounts {
    /// Fraction of all evaluated cells that are Observed; an empty population is zero.
    #[must_use]
    pub fn observed_fraction(self) -> f64 {
        let total = self.observed as f64 + self.stale as f64 + self.unobserved as f64;
        if total == 0.0 {
            0.0
        } else {
            self.observed as f64 / total
        }
    }
}

/// Complete deterministic report.
#[derive(Debug, Clone, PartialEq)]
pub struct SigmaCalibration {
    /// Caller-declared σ-model identity.
    pub sigma_model: String,
    /// Caller-declared scale factor, recorded only; no rescaling is performed.
    pub sigma_scale: f64,
    /// Fixed ratio calibration band.
    pub ratio_band: [f64; 2],
    /// Minimum samples per bin.
    pub min_samples_per_bin: usize,
    /// Global coverage. Unobserved cells have no provider attribution and therefore
    /// cannot be assigned to a measured population.
    pub coverage: CoverageCounts,
    /// Sorted measured populations.
    pub populations: Vec<PopulationReport>,
}

/// Invalid input or non-finite derived calibration statistic.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum CalibrationError {
    /// Invalid caller-supplied bin edges.
    #[error(
        "σ bin edges must be finite, positive, strictly increasing, and contain at least two entries"
    )]
    InvalidEdges,
    /// Minimum count must be positive.
    #[error("min_samples_per_bin must be at least 1")]
    InvalidMinimum,
    /// Scale metadata must be finite and positive.
    #[error("declared σ scale must be finite and > 0")]
    InvalidScale,
    /// Samples need a nonempty provenance set.
    #[error("sample provider set must not be empty")]
    EmptyProviders,
    /// σ must be finite and positive.
    #[error("sample σ must be finite and > 0")]
    InvalidSigma,
    /// Error must be finite.
    #[error("sample error must be finite")]
    InvalidError,
    /// Derived values exceeded finite f64 range.
    #[error("derived calibration statistic is not finite")]
    StatisticOverflow,
    /// A caller-sized calibration allocation could not be reserved.
    #[error("unable to reserve memory for calibration input")]
    AllocationFailed,
    /// Ground-truth coordinates are not representable.
    #[error("ground-truth point {index} has invalid or unrepresentable coordinates")]
    InvalidPoint {
        /// Index of the point with invalid or unrepresentable ground-truth coordinates.
        index: usize,
    },
    /// Invalid adapter voxel size.
    #[error("voxel_size must be finite and > 0")]
    InvalidVoxelSize,
    /// Ground-truth input was rejected during σ calibration.
    #[error("ground-truth evaluation rejected input: {0}")]
    GroundTruth(#[from] AccuracyError),
}

impl fmt::Display for SigmaCalibration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "σ calibration: {}", self.sigma_model)?;
        if self.sigma_scale != 1.0 {
            writeln!(f, "declared σ scale (not applied): {}", self.sigma_scale)?;
        }
        writeln!(
            f,
            "calibration ratio band [{}, {}]; minimum samples per bin: {}",
            self.ratio_band[0], self.ratio_band[1], self.min_samples_per_bin
        )?;
        writeln!(
            f,
            "Coverage: Observed {}, Stale {}, Unobserved {}, out-of-range {}, out-of-domain {}, observed fraction {:.6}",
            self.coverage.observed,
            self.coverage.stale,
            self.coverage.unobserved,
            self.coverage.out_of_range,
            self.coverage.out_of_domain,
            self.coverage.observed_fraction()
        )?;
        for population in &self.populations {
            write!(
                f,
                "Population {:?} {:?}: Observed {}, Stale {}, out-of-range {}: ",
                population.key.providers,
                population.key.variant,
                population.observed,
                population.stale,
                population.out_of_range
            )?;
            match &population.verdict {
                PopulationVerdict::Pass => writeln!(f, "Pass")?,
                PopulationVerdict::Fail { bins } => writeln!(f, "Fail {bins:?}")?,
                PopulationVerdict::NoEvidence => writeln!(f, "NoEvidence")?,
            }
            for (index, bin) in population.bins.iter().enumerate() {
                writeln!(
                    f,
                    "  bin {index} [{}, {}): count {}, RMSE {:?}, σ_RMS {:?}, ratio {:?}, {:?}",
                    bin.lower_m,
                    bin.upper_m,
                    bin.count,
                    bin.rmse_m,
                    bin.sigma_rms_m,
                    bin.ratio,
                    bin.verdict
                )?;
            }
        }
        Ok(())
    }
}

/// Bin samples into intervals that include the lower edge and exclude the upper edge;
/// values outside the overall range are counted and excluded. The verdict band is fixed
/// to the inclusive ratio calibration interval.
pub fn evaluate_sigma_calibration(
    input: &CalibrationInput,
    edges_m: &[f64],
    min_samples_per_bin: usize,
    sigma_model: impl AsRef<str>,
    sigma_scale: f64,
) -> Result<SigmaCalibration, CalibrationError> {
    if edges_m.len() < 2
        || edges_m.iter().any(|x| !x.is_finite() || *x <= 0.0)
        || edges_m.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(CalibrationError::InvalidEdges);
    }
    if min_samples_per_bin == 0 {
        return Err(CalibrationError::InvalidMinimum);
    }
    if !sigma_scale.is_finite() || sigma_scale <= 0.0 {
        return Err(CalibrationError::InvalidScale);
    }

    // Sorted Vec grouping keeps ordering deterministic while allowing each allocation
    // driven by caller data to report failure instead of aborting the library path.
    let mut groups: Vec<(PopulationKey, Vec<(f64, f64)>)> = Vec::new();
    for sample in &input.samples {
        if sample.providers.is_empty() {
            return Err(CalibrationError::EmptyProviders);
        }
        if !sample.sigma_m.is_finite() || sample.sigma_m <= 0.0 {
            return Err(CalibrationError::InvalidSigma);
        }
        if !sample.error_m.is_finite() {
            return Err(CalibrationError::InvalidError);
        }
        let mut providers = Vec::new();
        providers
            .try_reserve_exact(sample.providers.len())
            .map_err(|_| CalibrationError::AllocationFailed)?;
        providers.extend_from_slice(&sample.providers);
        providers.sort_unstable();
        providers.dedup();
        let key = PopulationKey {
            providers,
            variant: sample.variant,
        };
        if let Some((_, values)) = groups.iter_mut().find(|(candidate, _)| *candidate == key) {
            values
                .try_reserve(1)
                .map_err(|_| CalibrationError::AllocationFailed)?;
            values.push((sample.sigma_m, sample.error_m));
        } else {
            groups
                .try_reserve(1)
                .map_err(|_| CalibrationError::AllocationFailed)?;
            let mut values = Vec::new();
            values
                .try_reserve(1)
                .map_err(|_| CalibrationError::AllocationFailed)?;
            values.push((sample.sigma_m, sample.error_m));
            groups.push((key, values));
        }
    }
    groups.sort_unstable_by(|a, b| a.0.cmp(&b.0));

    let mut coverage = CoverageCounts {
        unobserved: input.unobserved,
        out_of_domain: input.out_of_domain,
        ..CoverageCounts::default()
    };
    let mut populations = Vec::new();
    populations
        .try_reserve_exact(groups.len())
        .map_err(|_| CalibrationError::AllocationFailed)?;
    for (key, samples) in groups {
        let mut bins = Vec::new();
        bins.try_reserve_exact(edges_m.len() - 1)
            .map_err(|_| CalibrationError::AllocationFailed)?;
        for edge in edges_m.windows(2) {
            let mut count = 0;
            let mut max_error = 0.0_f64;
            let mut max_sigma = 0.0_f64;
            for &(sample_sigma, error) in &samples {
                if sample_sigma >= edge[0] && sample_sigma < edge[1] {
                    count += 1;
                    max_error = max_error.max(error.abs());
                    max_sigma = max_sigma.max(sample_sigma);
                }
            }
            let (rmse, sigma_rms, ratio, verdict) = if count < min_samples_per_bin {
                (None, None, None, BinVerdict::Insufficient)
            } else {
                let n = count as f64;
                let (mut error_squares, mut sigma_squares) = (0.0_f64, 0.0_f64);
                if max_error > 0.0 || max_sigma > 0.0 {
                    for &(sample_sigma, error) in &samples {
                        if sample_sigma >= edge[0] && sample_sigma < edge[1] {
                            if max_error > 0.0 {
                                let normalized = error / max_error;
                                error_squares += normalized * normalized;
                            }
                            let normalized = sample_sigma / max_sigma;
                            sigma_squares += normalized * normalized;
                        }
                    }
                }
                let e = max_error * (error_squares / n).sqrt();
                let s = max_sigma * (sigma_squares / n).sqrt();
                if !(e.is_finite() && s.is_finite() && s > 0.0) {
                    return Err(CalibrationError::StatisticOverflow);
                }
                let r = e / s;
                if !r.is_finite() {
                    return Err(CalibrationError::StatisticOverflow);
                }
                let v = if (SIGMA_RATIO_MIN..=SIGMA_RATIO_MAX).contains(&r) {
                    BinVerdict::Pass
                } else {
                    BinVerdict::Fail
                };
                (Some(e), Some(s), Some(r), v)
            };
            bins.push(SigmaBin {
                lower_m: edge[0],
                upper_m: edge[1],
                count,
                rmse_m: rmse,
                sigma_rms_m: sigma_rms,
                ratio,
                verdict,
            });
        }
        let in_range = bins.iter().map(|b| b.count).sum::<usize>();
        let out_of_range = samples.len() - in_range;
        match key.variant {
            CalibrationVariant::Observed => {
                coverage.observed = coverage
                    .observed
                    .checked_add(samples.len())
                    .ok_or(CalibrationError::StatisticOverflow)?;
            }
            CalibrationVariant::Stale => {
                coverage.stale = coverage
                    .stale
                    .checked_add(samples.len())
                    .ok_or(CalibrationError::StatisticOverflow)?;
            }
        }
        coverage.out_of_range = coverage
            .out_of_range
            .checked_add(out_of_range)
            .ok_or(CalibrationError::StatisticOverflow)?;
        let mut failed = Vec::new();
        failed
            .try_reserve(bins.len())
            .map_err(|_| CalibrationError::AllocationFailed)?;
        for (i, b) in bins.iter().enumerate() {
            if b.verdict == BinVerdict::Fail
                && let Some(r) = b.ratio
            {
                failed.push((i, r));
            }
        }
        let enough = bins.iter().any(|b| b.verdict != BinVerdict::Insufficient);
        let verdict = if !failed.is_empty() {
            PopulationVerdict::Fail { bins: failed }
        } else if enough {
            PopulationVerdict::Pass
        } else {
            PopulationVerdict::NoEvidence
        };
        let measured = samples.len();
        let observed = usize::from(key.variant == CalibrationVariant::Observed) * measured;
        let stale = usize::from(key.variant == CalibrationVariant::Stale) * measured;
        populations.push(PopulationReport {
            key,
            measured,
            observed,
            stale,
            out_of_range,
            bins,
            verdict,
        });
    }
    Ok(SigmaCalibration {
        sigma_model: {
            let model = sigma_model.as_ref();
            let mut copy = String::new();
            copy.try_reserve_exact(model.len())
                .map_err(|_| CalibrationError::AllocationFailed)?;
            copy.push_str(model);
            copy
        },
        sigma_scale,
        ratio_band: [SIGMA_RATIO_MIN, SIGMA_RATIO_MAX],
        min_samples_per_bin,
        coverage,
        populations,
    })
}

/// One measured DEM cell scored once against every ground-truth point it contains.
///
/// The residual is the DEM height minus the **mean** of the cell's ground-truth heights.
/// The cell's σ_gt is the **largest** σ_gt among those points, with no `√n` reduction:
/// the penetration errors of contacts in one cell are correlated, so averaging them is not
/// credited as independent samples. For reporting beside the result, σ_gt is
/// available from [`gt_calibration_cells`] as [`sigma_gt_m`](Self::sigma_gt_m); it is not
/// part of [`SigmaCalibration`]. The calibration ratio compares the residual with the DEM's
/// predicted σ alone.
#[derive(Debug, Clone, PartialEq)]
pub struct GtCalibrationCell {
    /// The DEM column that contains the points (`⌊x/v⌋, ⌊y/v⌋`).
    pub column: DemColumn,
    /// Number of ground-truth points in the cell; at least one.
    pub points: usize,
    /// Mean ground-truth height of those points, metres.
    pub truth_m: f64,
    /// Largest σ_gt among those points, metres.
    pub sigma_gt_m: f64,
    /// The one calibration sample the cell contributes: its provenance, freshness, the
    /// DEM's predicted σ and `error_m` = DEM height − [`truth_m`](Self::truth_m).
    pub sample: CalibrationSample,
}

/// Ground-truth points grouped into the DEM cells that contain them.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GtCalibrationCells {
    /// Measured cells, one per column, in ascending [`DemColumn`] order (`x`, then `y`):
    /// the deterministic order every DEM product uses.
    pub cells: Vec<GtCalibrationCell>,
    /// Columns holding a point but no usable estimate, out-of-domain columns included;
    /// each counted once.
    pub unobserved: usize,
    /// Columns holding a point that the view never extracted; each counted once.
    pub out_of_domain: usize,
}

/// Provenance bits are expanded to
/// their complete [`ProviderId`] set. Unobserved and out-of-domain columns remain coverage
/// counts, one per column.
pub fn gt_calibration_cells(
    file: &GroundTruthFile,
    view: &DemView,
    voxel_size: f32,
) -> Result<GtCalibrationCells, CalibrationError> {
    let _gt_points = super::evaluate_gt_points(file, view, voxel_size)?;
    let voxel = f64::from(voxel_size);
    if !(voxel.is_finite() && voxel > 0.0) {
        return Err(CalibrationError::InvalidVoxelSize);
    }
    // (column, point index, truth height, σ_gt), sorted by column and then by point index,
    // so cells come out in column order and each cell's mean sums in file order.
    let mut located: Vec<(DemColumn, usize, f64, f64)> = Vec::new();
    located
        .try_reserve_exact(file.points.len())
        .map_err(|_| CalibrationError::AllocationFailed)?;
    for (index, point) in file.points.iter().enumerate() {
        let [x, y, truth] = point.position_m;
        let (gx, gy) = ((x / voxel).floor(), (y / voxel).floor());
        if !gx.is_finite()
            || !gy.is_finite()
            || gx < i64::MIN as f64
            || gx >= 9_223_372_036_854_775_808.0
            || gy < i64::MIN as f64
            || gy >= 9_223_372_036_854_775_808.0
        {
            return Err(CalibrationError::InvalidPoint { index });
        }
        located.push((
            DemColumn::new(gx as i64, gy as i64),
            index,
            truth,
            point.sigma_gt_m,
        ));
    }
    located.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));

    // One buffer for every cell's heights; a cell never holds more than all points.
    let mut truths: Vec<f64> = Vec::new();
    truths
        .try_reserve_exact(located.len())
        .map_err(|_| CalibrationError::AllocationFailed)?;
    let mut grouped = GtCalibrationCells::default();
    for group in located.chunk_by(|a, b| a.0 == b.0) {
        let Some(&(column, ..)) = group.first() else {
            continue;
        };
        let Some(cell) = view.cell(column) else {
            grouped.unobserved += 1;
            grouped.out_of_domain += 1;
            continue;
        };
        let (variant, estimate) = match cell {
            DemCell::Observed { estimate, .. } => (CalibrationVariant::Observed, estimate),
            DemCell::Stale { estimate, .. } => (CalibrationVariant::Stale, estimate),
            DemCell::Unobserved { .. } => {
                grouped.unobserved += 1;
                continue;
            }
        };
        truths.clear();
        truths.extend(group.iter().map(|&(_, _, truth, _)| truth));
        let truth_m = finite_mean(&truths);
        let sigma_gt_m = group
            .iter()
            .map(|&(.., sigma_gt)| sigma_gt)
            .fold(0.0, f64::max);
        let mut providers = Vec::new();
        providers
            .try_reserve_exact(8)
            .map_err(|_| CalibrationError::AllocationFailed)?;
        for bit in 0..8_u32 {
            if estimate.sources.bits() & (1_u8 << bit) != 0 {
                providers.push(ProviderId::new(bit));
            }
        }
        grouped
            .cells
            .try_reserve(1)
            .map_err(|_| CalibrationError::AllocationFailed)?;
        grouped.cells.push(GtCalibrationCell {
            column,
            points: group.len(),
            truth_m,
            sigma_gt_m,
            sample: CalibrationSample {
                providers,
                variant,
                sigma_m: f64::from(estimate.sigma.get()),
                error_m: f64::from(estimate.height) - truth_m,
            },
        });
    }
    Ok(grouped)
}

/// Coverage counts cells, so
/// the observed fraction is a fraction of cells.
pub fn evaluate_sigma_calibration_from_gt(
    file: &GroundTruthFile,
    view: &DemView,
    voxel_size: f32,
    edges_m: &[f64],
    min_samples_per_bin: usize,
    sigma_model: impl AsRef<str>,
    sigma_scale: f64,
) -> Result<SigmaCalibration, CalibrationError> {
    let grouped = gt_calibration_cells(file, view, voxel_size)?;
    let mut input = CalibrationInput {
        samples: Vec::new(),
        unobserved: grouped.unobserved,
        out_of_domain: grouped.out_of_domain,
    };
    input
        .samples
        .try_reserve_exact(grouped.cells.len())
        .map_err(|_| CalibrationError::AllocationFailed)?;
    input
        .samples
        .extend(grouped.cells.into_iter().map(|cell| cell.sample));
    evaluate_sigma_calibration(
        &input,
        edges_m,
        min_samples_per_bin,
        sigma_model,
        sigma_scale,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    fn s(
        ids: &[u32],
        variant: CalibrationVariant,
        sigma_m: f64,
        error_m: f64,
    ) -> CalibrationSample {
        CalibrationSample {
            providers: ids.iter().copied().map(ProviderId::new).collect(),
            variant,
            sigma_m,
            error_m,
        }
    }
    #[test]
    fn exact_fixture_calculates_rms_ratio_independently() {
        let i = CalibrationInput {
            samples: vec![
                s(&[0], CalibrationVariant::Observed, 1.0, 1.0),
                s(&[0], CalibrationVariant::Observed, 2.0, -2.0),
                s(&[0], CalibrationVariant::Observed, 3.0, 4.0),
                s(&[0], CalibrationVariant::Observed, 4.0, 5.0),
            ],
            ..Default::default()
        };
        let r = evaluate_sigma_calibration(&i, &[0.5, 2.5, 4.5], 2, "model", 1.0).unwrap();
        assert_eq!(r.populations[0].bins[0].ratio, Some(1.0));
        let expected = ((4.0_f64.powi(2) + 5.0_f64.powi(2)) / 2.0).sqrt()
            / ((3.0_f64.powi(2) + 4.0_f64.powi(2)) / 2.0).sqrt();
        assert_eq!(r.populations[0].bins[1].ratio, Some(expected));
    }
    #[test]
    fn providers_variants_and_fused_provenance_remain_separate() {
        let i = CalibrationInput {
            samples: vec![
                s(&[0], CalibrationVariant::Observed, 1.0, 1.0),
                s(&[1], CalibrationVariant::Observed, 1.0, 1.0),
                s(&[0, 1], CalibrationVariant::Observed, 1.0, 1.0),
                s(&[0], CalibrationVariant::Stale, 1.0, 1.0),
            ],
            ..Default::default()
        };
        let r = evaluate_sigma_calibration(&i, &[0.5, 1.5], 1, "m", 1.0).unwrap();
        assert_eq!(r.populations.len(), 4);
        assert_eq!(r.populations.iter().map(|p| p.observed).sum::<usize>(), 3);
        assert_eq!(r.populations.iter().map(|p| p.stale).sum::<usize>(), 1);
        assert!(
            r.populations
                .iter()
                .any(|p| p.key.providers == vec![ProviderId::new(0), ProviderId::new(1)])
        );
        assert!(
            r.populations
                .iter()
                .any(|p| p.key.variant == CalibrationVariant::Stale)
        );
    }
    #[test]
    fn coverage_and_out_of_range_samples_are_never_binned() {
        let i = CalibrationInput {
            samples: vec![s(&[0], CalibrationVariant::Observed, 3.0, 2.0)],
            unobserved: 2,
            out_of_domain: 1,
        };
        let r = evaluate_sigma_calibration(&i, &[0.5, 2.0], 1, "m", 1.0).unwrap();
        assert_eq!(
            (
                r.coverage.unobserved,
                r.coverage.out_of_domain,
                r.coverage.out_of_range
            ),
            (2, 1, 1)
        );
        assert_eq!(r.populations[0].bins[0].count, 0);
        assert_eq!(r.coverage.observed_fraction(), 1.0 / 3.0);
    }
    #[test]
    fn band_failures_name_low_and_high_bins_and_no_evidence_is_not_pass() {
        let i = CalibrationInput {
            samples: vec![
                s(&[0], CalibrationVariant::Observed, 1.0, 0.1),
                s(&[0], CalibrationVariant::Observed, 1.0, 0.2),
                s(&[1], CalibrationVariant::Observed, 2.0, 4.0),
                s(&[1], CalibrationVariant::Observed, 2.0, 3.0),
            ],
            ..Default::default()
        };
        let r = evaluate_sigma_calibration(&i, &[0.5, 1.5, 2.5], 2, "m", 1.0).unwrap();
        assert!(
            matches!(r.populations[0].verdict, PopulationVerdict::Fail { ref bins } if bins[0].0 == 0 && bins[0].1 < SIGMA_RATIO_MIN)
        );
        assert!(
            matches!(r.populations[1].verdict, PopulationVerdict::Fail { ref bins } if bins[0].0 == 1 && bins[0].1 > SIGMA_RATIO_MAX)
        );
        let empty =
            evaluate_sigma_calibration(&CalibrationInput::default(), &[0.5, 1.5], 1, "m", 1.0)
                .unwrap();
        assert!(empty.populations.is_empty());
    }
    #[test]
    fn insufficient_bins_scale_metadata_and_invalid_inputs() {
        let i = CalibrationInput {
            samples: vec![s(&[0], CalibrationVariant::Observed, 1.0, 1.0)],
            ..Default::default()
        };
        let r = evaluate_sigma_calibration(&i, &[0.5, 1.5], 2, "model-v2", 1.25).unwrap();
        assert_eq!(r.sigma_scale, 1.25);
        assert_eq!(r.populations[0].verdict, PopulationVerdict::NoEvidence);
        assert_eq!(r.populations[0].bins[0].verdict, BinVerdict::Insufficient);
        let rendered = r.to_string();
        assert!(rendered.contains("declared σ scale (not applied): 1.25"));
        let unit_scale = evaluate_sigma_calibration(&i, &[0.5, 1.5], 2, "model-v2", 1.0).unwrap();
        assert!(
            !unit_scale
                .to_string()
                .contains("declared σ scale (not applied)")
        );
        for edges in [
            &[][..],
            &[1.0][..],
            &[1.0, 1.0][..],
            &[f64::NAN, 2.0][..],
            &[0.0, 2.0][..],
        ] {
            assert_eq!(
                evaluate_sigma_calibration(&i, edges, 1, "m", 1.0),
                Err(CalibrationError::InvalidEdges)
            );
        }
        let bad = CalibrationInput {
            samples: vec![s(&[0], CalibrationVariant::Observed, f64::INFINITY, 1.0)],
            ..Default::default()
        };
        assert_eq!(
            evaluate_sigma_calibration(&bad, &[0.5, 1.5], 1, "m", 1.0),
            Err(CalibrationError::InvalidSigma)
        );
        for sigma in [0.0, -1.0] {
            let bad = CalibrationInput {
                samples: vec![s(&[0], CalibrationVariant::Observed, sigma, 1.0)],
                ..Default::default()
            };
            assert_eq!(
                evaluate_sigma_calibration(&bad, &[0.5, 1.5], 1, "m", 1.0),
                Err(CalibrationError::InvalidSigma)
            );
        }
        let bad = CalibrationInput {
            samples: vec![s(&[0], CalibrationVariant::Observed, 1.0, f64::NAN)],
            ..Default::default()
        };
        assert_eq!(
            evaluate_sigma_calibration(&bad, &[0.5, 1.5], 1, "m", 1.0),
            Err(CalibrationError::InvalidError)
        );
    }

    #[test]
    fn finite_statistics_with_overflowing_ratio_are_rejected() {
        let input = CalibrationInput {
            samples: vec![s(&[0], CalibrationVariant::Observed, 3e-162, 1e154)],
            ..Default::default()
        };
        assert_eq!(
            evaluate_sigma_calibration(&input, &[1e-163, 1e-161], 1, "m", 1.0),
            Err(CalibrationError::StatisticOverflow)
        );
    }

    #[test]
    fn finite_rms_does_not_overflow_when_squared_norm_does() {
        let input = CalibrationInput {
            samples: vec![
                s(&[0], CalibrationVariant::Observed, 1.0e308, 1.0e308),
                s(&[0], CalibrationVariant::Observed, 1.0e308, 1.0e308),
            ],
            ..Default::default()
        };
        let report = evaluate_sigma_calibration(&input, &[9.0e307, 1.1e308], 2, "m", 1.0)
            .expect("finite RMS values must not overflow during accumulation");
        let bin = &report.populations[0].bins[0];
        assert_eq!(bin.rmse_m, Some(1.0e308));
        assert_eq!(bin.sigma_rms_m, Some(1.0e308));
        assert_eq!(bin.ratio, Some(1.0));
    }
    #[test]
    fn gt_points_adapter_runs_on_real_dem_and_preserves_fused_sources() {
        use auga_core::ground_truth::GroundTruthFile;
        use auga_core::map::{BlockId, Map, MapParams, SDF_FIXED_ONE, Voxel, VoxelIndex};
        use auga_core::{Duration, Timestamp};
        use auga_fusion::dem::{DemSigmaInputs, DemView, DemViewParams};
        let mut map = Map::new(MapParams {
            voxel_size: 0.1,
            truncation_voxels: 1.0,
            block_capacity: 2,
            bounds: None,
        })
        .unwrap();
        let id = BlockId::new(0, 0, 0);
        let stamp = Timestamp::ORIGIN;
        let block = map.allocate(id, stamp).unwrap();
        for (z, sdf) in [(5_u8, SDF_FIXED_ONE), (4, -SDF_FIXED_ONE)] {
            block.set_voxel(
                VoxelIndex::new(0, 0, z).unwrap(),
                Voxel {
                    sdf,
                    weight: 1,
                    sources: 0b11,
                    ..Voxel::default()
                },
            );
        }
        map.record_observation(id, stamp);
        let mut view = DemView::new(
            DemViewParams {
                stale_after: Duration::from_secs(1),
                sigma: DemSigmaInputs::new(0.0, 0.0, 0.0).unwrap(),
            },
            stamp,
        )
        .unwrap();
        view.rebuild(&map);
        let file = GroundTruthFile::parse(GT_POINT).unwrap();
        let report =
            evaluate_sigma_calibration_from_gt(&file, &view, 0.1, &[0.001, 1.0], 1, "dem-v1", 1.0)
                .unwrap();
        assert_eq!(report.coverage.observed, 1);
        assert_eq!(
            report.populations[0].key.providers,
            vec![ProviderId::new(0), ProviderId::new(1)]
        );
    }

    /// A 0.1 m-voxel view with one surface crossing in each of columns (0, 0) and (1, 0),
    /// both from provider 0; every other column of block (0, 0, 0) is unobserved.
    fn two_column_view() -> DemView {
        use auga_core::map::{BlockId, Map, MapParams, SDF_FIXED_ONE, Voxel, VoxelIndex};
        use auga_core::{Duration, Timestamp};
        use auga_fusion::dem::{DemSigmaInputs, DemViewParams};
        let mut map = Map::new(MapParams {
            voxel_size: 0.1,
            truncation_voxels: 1.0,
            block_capacity: 2,
            bounds: None,
        })
        .unwrap();
        let id = BlockId::new(0, 0, 0);
        let stamp = Timestamp::ORIGIN;
        let block = map.allocate(id, stamp).unwrap();
        for x in [0_u8, 1] {
            for (z, sdf) in [(5_u8, SDF_FIXED_ONE), (4, -SDF_FIXED_ONE)] {
                block.set_voxel(
                    VoxelIndex::new(x, 0, z).unwrap(),
                    Voxel {
                        sdf,
                        weight: 1,
                        sources: 0b1,
                        ..Voxel::default()
                    },
                );
            }
        }
        map.record_observation(id, stamp);
        let mut view = DemView::new(
            DemViewParams {
                stale_after: Duration::from_secs(1),
                sigma: DemSigmaInputs::new(0.0, 0.0, 0.0).unwrap(),
            },
            stamp,
        )
        .unwrap();
        view.rebuild(&map);
        view
    }

    #[test]
    fn a_cell_scores_once_with_its_mean_truth_and_largest_sigma_gt_in_column_order() {
        let view = two_column_view();
        let (a, b) = (DemColumn::new(0, 0), DemColumn::new(1, 0));
        let height = |column| match view.cell(column) {
            Some(DemCell::Observed { estimate, .. }) => f64::from(estimate.height),
            other => panic!("fixture column {column:?} must be Observed, got {other:?}"),
        };
        let (ha, hb) = (height(a), height(b));
        let template = GroundTruthFile::parse(GT_POINT).unwrap();
        let point = |x: f64, z: f64, sigma_gt_m: f64| {
            let mut point = template.points[0].clone();
            point.position_m = [x, 0.05, z];
            point.sigma_gt_m = sigma_gt_m;
            point
        };
        let mut file = template.clone();
        // Column (1, 0) comes first in the file: the output order must come from the
        // column, not from the file.
        file.points = vec![
            point(0.15, hb + 0.5, 0.004),
            point(0.02, ha - 0.25, 0.002),
            point(0.17, hb + 0.5, 0.001),
            point(0.05, ha, 0.005),
            point(0.08, ha + 0.5, 0.003),
        ];

        let grouped = gt_calibration_cells(&file, &view, 0.1).unwrap();

        assert_eq!((grouped.unobserved, grouped.out_of_domain), (0, 0));
        let layout: Vec<_> = grouped.cells.iter().map(|c| (c.column, c.points)).collect();
        assert_eq!(layout, vec![(a, 3), (b, 2)], "one entry per cell, x then y");
        let [first, second] = grouped.cells.as_slice() else {
            panic!("two measured cells expected, got {:?}", grouped.cells);
        };
        // Cell (0, 0): truths h−0.25, h, h+0.5 average to h + 0.25/3, so the residual is
        // −0.25/3 = −1/12 m; its σ_gt is the largest of 2, 5 and 3 mm, not 5/√3 mm.
        assert!(
            (first.sample.error_m + 1.0 / 12.0).abs() < 1e-12,
            "{}",
            first.sample.error_m
        );
        assert!((first.truth_m - (ha + 0.25 / 3.0)).abs() < 1e-12);
        assert_eq!(first.sigma_gt_m, 0.005);
        // Cell (1, 0): two truths at h+0.5, residual exactly −0.5 m; σ_gt max(4, 1) mm.
        assert_eq!(second.sample.error_m, -0.5);
        assert_eq!(second.sigma_gt_m, 0.004);
        for cell in [first, second] {
            assert_eq!(cell.sample.providers, vec![ProviderId::new(0)]);
            assert_eq!(cell.sample.variant, CalibrationVariant::Observed);
        }
    }

    const GT_POINT: &str = r#"format_version = 2
unplanned_points = 0
coverage = []

[header]
tool = "auga capture ground-truth"
tool_version = "0.1.0"
body = 3

[header.protocol_identity]
schema_version = 1
protocol_id = "test-protocol"
protocol_version = "1"
definition_hash = "0000000000000000000000000000000000000000000000000000000000000000"

[header.material]
material_id = "test-material"
penetration_sigma_m = 0.001
maturity = "provisional"
characterisation_hash = "1111111111111111111111111111111111111111111111111111111111111111"

[header.session]
config_hash = "0000000000000000000000000000000000000000000000000000000000000000"
calibration_hash = "1111111111111111111111111111111111111111111111111111111111111111"
stream_hash = "2222222222222222222222222222222222222222222222222222222222222222"

[header.pivot_artifact]
tip_offset_m = [0.1, 0.0, 0.2]
rms_m = 1e-6
rotation_spread = 0.44
sample_count = 60
session_config_hash = "0000000000000000000000000000000000000000000000000000000000000000"
session_calibration_hash = "1111111111111111111111111111111111111111111111111111111111111111"
session_stream_hash = "3333333333333333333333333333333333333333333333333333333333333333"

[header.config.dwell]
radius_m = 0.005
min_duration_s = 0.5
min_samples = 5
max_gap_s = 0.05

[header.config.plan.grid]
x_min_m = 0.0
x_max_m = 1.0
y_min_m = 0.0
y_max_m = 1.0
rows = 1
cols = 1
target_per_cell = 1

[[points]]
position_m = [0.0, 0.0, 0.0]
sigma_gt_m = 0.001
stratum = "grid:r0:c0"
t_start_ns = 0
t_end_ns = 1

[points.sigma]
scatter_m = 0.0
mean_marker_error_m = 0.0
tracking_m = 0.0
pivot_m = 0.0
penetration_m = 0.001

[points.dwell]
samples = 60
duration_s = 0.59
scatter_m = 0.0
"#;
}
