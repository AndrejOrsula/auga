//! Scoring a captured **ground-truth artifact** against an extracted DEM.
//!
//! # The population, stated first, because it is the whole point
//!
//! Everything in this module is a statistic over **ground-truth points** —
//! the [`GtPoint`]s of one [`GroundTruthFile`], each a wand contact with its
//! own `(x, y, z)` and its own `sigma_gt_m`. That is **not** the population
//! of [`DemAccuracy`](super::harness::DemAccuracy) next door, which is a
//! statistic over **DEM cells** of a rectangular region scored against a
//! closed-form scene. The two answer different questions and are not
//! comparable, so they are different types with different names.
//! Ground-truth accuracy and uncertainty calibration use distinct measurements;
//! conflating them would make a lenient gate look strict.
//!
//! **What is shared is the *convention*, not the type**: `harness`'s own
//! `nearest_rank` (`index = ceil(q·n) − 1` on ascending-sorted `|error|`)
//! and its `fraction` (`0/0 → 0.0`) are called by both — one definition
//! each, `pub(super)` for exactly this reason — so a percentile or a
//! fraction cannot come to mean two things.
//!
//! **When the two coincide, exactly** — measured, not argued: place one
//! ground-truth point at the centre of every column of an
//! [`EvalRegion`](super::harness::EvalRegion), give it the same closed-form
//! truth, and this module's RMS is *bit-identical* to
//! [`evaluate_dem`](super::harness::evaluate_dem)'s over the same view, with
//! the same `Observed` count. Move those same points four tenths of a cell
//! off centre — same map, same columns, same population size — and the RMS
//! rises about **fivefold** while the noise term does not move at all,
//! because the DEM is **piecewise constant per column** and a point away
//! from the centre picks up a sub-cell term `≈ |∇h · offset|`, which is
//! *bias*. Both runs are in `tests/gt_accuracy.rs`. That term is a property
//! of comparing a cell-wise product against a point measurement — it is not
//! an error of the map, and it is not removed by interpolating between
//! columns, which would be gap-filling across cells whose state may be
//! `Unobserved`.
//!
//! # The DEM at a point's own `(x, y)`
//!
//! Each ground-truth point is compared against the DEM at its `(x, y)`.
//! The DEM's value at `(x, y)` is the cell of the column that
//! **contains** the point — `⌊x/v⌋, ⌊y/v⌋`, the same global-voxel mapping
//! [`auga_core::map::locate_point`] uses — never a blend of neighbouring
//! columns. A point whose column the view never extracted is out of domain
//! and is counted, never scored ([`DemView::cell`] returns `None` there).
//!
//! # Evaluation scope
//!
//! This scorer compares each ground-truth point with the extracted DEM column
//! containing it. It does not query TSDF distance at arbitrary 3-D positions,
//! so surfaces the DEM cannot represent are not evaluated.
//!
//! # Reporting requirements
//!
//! - No headline figure exists without its population size and its σ_gt:
//!   [`GtPointErrorStats`] carries `n` and [`GtPointErrorStats::sigma_gt`]
//!   **inside** the statistic, so even a caller that reads a field out of
//!   the struct has both in hand.
//! - [`GtPointErrorStats`] deliberately has **no `Display`**, so the only
//!   printing boundary is [`GtPointAccuracy`]'s, which always prints the
//!   cell-state accounting with its fractions, the σ_gt summary and the
//!   coverage-against-plan line. `format!("{}", stats)` does not compile;
//!   there is a `compile_fail` example on the type, paired with a compiling
//!   one that differs from it by the format string alone.
//! - `Some` iff the population is non-empty: a state with no point yields
//!   `None`, never a fabricated number and never a `NaN`.
//! - Coverage is reported even when every planned count is met: each result
//!   includes captured and targeted totals, the number of short strata, and
//!   the largest shortfall when one exists.

use auga_core::ground_truth::{GroundTruthFile, GtPoint};
use auga_core::{DemCell, DemColumn};
use auga_fusion::dem::DemView;

use super::AccuracyError;
use super::harness::{finite_mean, fraction, nearest_rank, standard_deviation};

/// One ground-truth point after scoring: its signed height error and the
/// σ_gt it arrived with. The pair travels together so a statistic can never
/// be computed over one without the other.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Scored {
    /// DEM height minus ground-truth height, metres (positive = DEM above
    /// truth — the same sign convention as
    /// [`ErrorStats::bias_m`](super::harness::ErrorStats::bias_m)).
    error_m: f64,
    /// The point's own `sigma_gt_m`, metres.
    sigma_gt_m: f64,
}

/// The σ_gt of a population of ground-truth points, metres.
///
/// `rms_m` is the term to compare an RMS error against; the min/median/max say whether that single number describes a
/// tight population or a mixed one. The median uses the same nearest-rank
/// convention as every percentile here.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SigmaGtSummary {
    /// Number of points summarised (never zero — the summary of an empty
    /// population is `None`, not a value).
    pub n: usize,
    /// Root mean square of the points' `sigma_gt_m`.
    pub rms_m: f64,
    /// Smallest `sigma_gt_m` in the population.
    pub min_m: f64,
    /// Median `sigma_gt_m` (nearest rank).
    pub median_m: f64,
    /// Largest `sigma_gt_m` in the population.
    pub max_m: f64,
}

impl SigmaGtSummary {
    /// Summarises a population's σ_gt; `None` for an empty population.
    fn over(sigmas: &[f64]) -> Option<Self> {
        if sigmas.is_empty() {
            return None;
        }
        let mut sorted = sigmas.to_vec();
        sorted.sort_unstable_by(f64::total_cmp);
        let rms_m = root_mean_square(&sorted);
        Some(Self {
            n: sorted.len(),
            rms_m,
            min_m: *sorted.first()?,
            median_m: nearest_rank(&sorted, 0.50),
            max_m: *sorted.last()?,
        })
    }
}

/// Root mean square without squaring values at their original scale.
fn root_mean_square(values: &[f64]) -> f64 {
    if values.iter().any(|value| value.is_nan()) {
        return f64::NAN;
    }
    let scale = values.iter().map(|value| value.abs()).fold(0.0, f64::max);
    if scale == 0.0 || !scale.is_finite() {
        return scale;
    }
    #[allow(clippy::cast_precision_loss)] // artifact point counts ≪ 2^52
    let n = values.len() as f64;
    let safe_square_limit = (f64::MAX / n).sqrt() * 0.5;
    if scale <= safe_square_limit {
        return (values.iter().map(|value| value * value).sum::<f64>() / n).sqrt();
    }
    let mean_scaled_squares = values
        .iter()
        .map(|value| {
            let scaled = value / scale;
            scaled * scaled
        })
        .sum::<f64>()
        / n;
    scale * mean_scaled_squares.sqrt()
}

impl core::fmt::Display for SigmaGtSummary {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "RMS {:.4} mm (min {:.4} / median {:.4} / max {:.4} mm over {} points)",
            self.rms_m * 1e3,
            self.min_m * 1e3,
            self.median_m * 1e3,
            self.max_m * 1e3,
            self.n,
        )
    }
}

/// Error statistics over one **population of ground-truth points**, metres.
///
/// Percentiles use the deterministic nearest-rank convention on sorted
/// `|error|` (`index = ceil(q·n) − 1`) — literally `harness::nearest_rank`,
/// the same function the cell-population harness calls.
///
/// `n` and [`sigma_gt`](Self::sigma_gt) are part of the statistic, not
/// context around it: a figure from this type always arrives with the size
/// of the population it came from and that population's ground-truth
/// uncertainty.
///
/// **There is no `Display` for this type, deliberately** — printing goes
/// through [`GtPointAccuracy`], which cannot omit the observability
/// fractions or σ_gt:
///
/// ```compile_fail,E0277
/// # use auga_bench::accuracy::{GtPointErrorStats, SigmaGtSummary};
/// let sigma = SigmaGtSummary { n: 1, rms_m: 3e-3, min_m: 3e-3, median_m: 3e-3, max_m: 3e-3 };
/// let stats = GtPointErrorStats {
///     n: 1, rms_m: 1e-3, mae_m: 1e-3, bias_m: 1e-3, std_m: 0.0, p95_m: 1e-3, max_m: 1e-3,
///     sigma_gt: sigma,
/// };
/// println!("{}", stats); // headline figure with no observability fraction: refused by the compiler
/// ```
///
/// The control for that example, differing from it by the format string
/// alone — `Debug` is available and names every field, so the refusal above
/// is the missing `Display`, not a broken snippet:
///
/// ```
/// # use auga_bench::accuracy::{GtPointErrorStats, SigmaGtSummary};
/// let sigma = SigmaGtSummary { n: 1, rms_m: 3e-3, min_m: 3e-3, median_m: 3e-3, max_m: 3e-3 };
/// let stats = GtPointErrorStats {
///     n: 1, rms_m: 1e-3, mae_m: 1e-3, bias_m: 1e-3, std_m: 0.0, p95_m: 1e-3, max_m: 1e-3,
///     sigma_gt: sigma,
/// };
/// let shown = format!("{:?}", stats);
/// assert!(shown.contains("rms_m"), "{shown}");
/// assert!(shown.contains("sigma_gt"), "the σ_gt travels inside the statistic: {shown}");
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GtPointErrorStats {
    /// Number of ground-truth points in this population (never zero).
    pub n: usize,
    /// Root-mean-square height error.
    pub rms_m: f64,
    /// Mean absolute height error.
    pub mae_m: f64,
    /// Mean signed error — the **bias**, a calibration or anchoring fault
    /// rather than noise. Positive = DEM above ground truth.
    pub bias_m: f64,
    /// Spread about the bias — the **noise** term, reported separately from
    /// it: `rms² = bias² + std²`.
    pub std_m: f64,
    /// 95th-percentile absolute error (nearest rank).
    pub p95_m: f64,
    /// Maximum absolute error.
    pub max_m: f64,
    /// The σ_gt of exactly these `n` points.
    pub sigma_gt: SigmaGtSummary,
}

impl GtPointErrorStats {
    /// The statistics of a population, or `None` when it is empty —
    /// **never a fabricated number and never a `NaN`**.
    fn over(scored: &[Scored]) -> Option<Self> {
        if scored.is_empty() {
            return None;
        }
        let errors: Vec<f64> = scored.iter().map(|s| s.error_m).collect();
        let bias_m = finite_mean(&errors);
        let rms_m = root_mean_square(&errors);
        let mut abs: Vec<f64> = scored.iter().map(|s| s.error_m.abs()).collect();
        // Summed in point order, before the sort below reorders them.
        let mae_m = finite_mean(&abs);
        let std_m = standard_deviation(&errors, bias_m);
        abs.sort_unstable_by(f64::total_cmp);
        let sigmas: Vec<f64> = scored.iter().map(|s| s.sigma_gt_m).collect();
        Some(Self {
            n: scored.len(),
            rms_m,
            mae_m,
            bias_m,
            std_m,
            p95_m: nearest_rank(&abs, 0.95),
            max_m: *abs.last()?,
            sigma_gt: SigmaGtSummary::over(&sigmas)?,
        })
    }

    /// Whether the RMS error is below the σ_gt RMS of the same points:
    /// an accuracy claim smaller than its own ground-truth uncertainty is not
    /// a claim.
    ///
    /// Reported, never acted on: nothing here refuses a figure, and the
    /// caveat line of [`GtPointAccuracy`]'s `Display` is the report.
    #[must_use]
    pub fn is_below_sigma_gt(&self) -> bool {
        self.rms_m < self.sigma_gt.rms_m
    }
}

/// One stratum that captured fewer points than its plan asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoverageShortfall {
    /// The stratum's label, as the artifact spells it.
    pub stratum: String,
    /// The plan's target count.
    pub target: u32,
    /// Points actually captured.
    pub captured: u32,
}

/// Coverage of the capture plan, summarised from the artifact's own
/// `coverage` rows — *"how few there were"*, at stratum granularity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoverageSummary {
    /// Planned strata (coverage rows).
    pub strata: usize,
    /// Sum of every stratum's `target`.
    pub target_total: u64,
    /// Sum of every stratum's `captured`.
    pub captured_total: u64,
    /// Strata whose `captured` is below their `target`.
    pub short_strata: usize,
    /// The largest shortfall, or `None` when every stratum met its target.
    /// Ties keep the first row in file order.
    pub worst_shortfall: Option<CoverageShortfall>,
    /// Points matching no planned stratum, from the artifact.
    pub unplanned_points: u32,
}

impl CoverageSummary {
    /// Summarises the artifact's coverage rows.
    fn of(file: &GroundTruthFile) -> Self {
        let mut target_total = 0_u64;
        let mut captured_total = 0_u64;
        let mut short_strata = 0_usize;
        let mut worst: Option<CoverageShortfall> = None;
        let mut worst_gap = 0_u32;
        for row in &file.coverage {
            // Saturating: a u64 sum of u32 rows cannot reach the bound with
            // any representable Vec, and a silent wrap would be worse.
            target_total = target_total.saturating_add(u64::from(row.target));
            captured_total = captured_total.saturating_add(u64::from(row.captured));
            if row.captured < row.target {
                short_strata += 1;
                let gap = row.target - row.captured;
                if gap > worst_gap {
                    worst_gap = gap;
                    worst = Some(CoverageShortfall {
                        stratum: row.stratum.clone(),
                        target: row.target,
                        captured: row.captured,
                    });
                }
            }
        }
        Self {
            strata: file.coverage.len(),
            target_total,
            captured_total,
            short_strata,
            worst_shortfall: worst,
            unplanned_points: file.unplanned_points,
        }
    }
}

impl core::fmt::Display for CoverageSummary {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "coverage against plan: {} captured of {} targeted over {} strata; {} short of target",
            self.captured_total, self.target_total, self.strata, self.short_strata,
        )?;
        if let Some(worst) = &self.worst_shortfall {
            write!(
                f,
                " (worst `{}`: {} of {})",
                worst.stratum, worst.captured, worst.target
            )?;
        }
        write!(f, "; {} unplanned points", self.unplanned_points)
    }
}

/// The judgement of one ground-truth artifact against one DEM: error
/// statistics **split by the cell state each point landed in**, with the
/// point-state accounting, the σ_gt of every evaluated point and the
/// coverage-against-plan line that no `Display` can drop.
///
/// ```
/// # use auga_bench::accuracy::{CoverageSummary, GtPointAccuracy, SigmaGtSummary};
/// let accuracy = GtPointAccuracy {
///     observed: 0,
///     stale: 0,
///     unobserved: 2,
///     outside_domain: 1,
///     observed_errors: None,
///     stale_errors: None,
///     sigma_gt: Some(SigmaGtSummary {
///         n: 2, rms_m: 3e-3, min_m: 3e-3, median_m: 3e-3, max_m: 3e-3,
///     }),
///     penetration_sigma_m: 3e-3,
///     coverage: CoverageSummary {
///         strata: 1,
///         target_total: 10,
///         captured_total: 2,
///         short_strata: 1,
///         worst_shortfall: None,
///         unplanned_points: 0,
///     },
/// };
/// let shown = accuracy.to_string();
/// // No Observed point, so no number is invented …
/// assert!(shown.contains("no error statistic"), "{shown}");
/// // … and the accounting, the σ_gt and the coverage are printed anyway.
/// assert!(shown.contains("Observed 0 (0.00%)"), "{shown}");
/// assert!(shown.contains("Unobserved 2 (100.00%; 1 outside"), "{shown}");
/// assert!(shown.contains("σ_gt over all 2 evaluated points"), "{shown}");
/// assert!(shown.contains("coverage against plan: 2 captured of 10"), "{shown}");
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct GtPointAccuracy {
    /// Points whose DEM column was `Observed` (the headline population —
    /// terrain accuracy is stated over `Observed` cells).
    pub observed: usize,
    /// Points whose DEM column was `Stale`: measured but older than the
    /// caller's threshold. Scored **separately**, never merged into the
    /// headline.
    pub stale: usize,
    /// Points with no estimate to compare against: an `Unobserved` column
    /// or one the view never extracted at all.
    pub unobserved: usize,
    /// The subset of [`unobserved`](Self::unobserved) whose column the view
    /// never extracted — the point lay outside the DEM's domain entirely,
    /// which is a different fact from a mapped column that was never seen.
    /// Always `<= unobserved`; it is a breakdown, not a fourth state.
    pub outside_domain: usize,
    /// Statistics over the `Observed` points; `None` iff `observed == 0`.
    pub observed_errors: Option<GtPointErrorStats>,
    /// Statistics over the `Stale` points; `None` iff `stale == 0`.
    pub stale_errors: Option<GtPointErrorStats>,
    /// σ_gt over **every** evaluated point, scored or not; `None` iff the
    /// artifact carries no point at all.
    pub sigma_gt: Option<SigmaGtSummary>,
    /// The artifact header's material σ
    /// (`header.material.penetration_sigma_m`) — the characterised σ term
    /// common to every point.
    pub penetration_sigma_m: f64,
    /// Coverage of the capture plan.
    pub coverage: CoverageSummary,
}

impl GtPointAccuracy {
    /// Total evaluated points (every point in the artifact), or `None` if
    /// the public counters cannot be added without overflowing.
    #[must_use]
    pub const fn total(&self) -> Option<usize> {
        checked_total(self.observed, self.stale, self.unobserved)
    }

    /// The **observability fraction**: `Observed` share of the evaluated
    /// points, or `None` if the public counters overflow.
    #[must_use]
    pub fn observed_fraction(&self) -> Option<f64> {
        self.total().map(|total| fraction(self.observed, total))
    }

    /// `Stale` share of the evaluated points, or `None` if the public counters
    /// overflow.
    #[must_use]
    pub fn stale_fraction(&self) -> Option<f64> {
        self.total().map(|total| fraction(self.stale, total))
    }

    /// Share of evaluated points with no estimate, or `None` if the public
    /// counters overflow.
    #[must_use]
    pub fn unobserved_fraction(&self) -> Option<f64> {
        self.total().map(|total| fraction(self.unobserved, total))
    }
}

const fn checked_total(observed: usize, stale: usize, unobserved: usize) -> Option<usize> {
    match observed.checked_add(stale) {
        Some(state_total) => state_total.checked_add(unobserved),
        None => None,
    }
}

/// Writes one population's line, or the refusal when there is none.
fn write_population(
    f: &mut core::fmt::Formatter<'_>,
    state: &str,
    count: usize,
    stats: Option<&GtPointErrorStats>,
) -> core::fmt::Result {
    match stats {
        Some(e) => {
            writeln!(
                f,
                "over {} ground-truth points in {state} cells: RMS {:.4} mm, MAE {:.4} mm, \
                 |err| p95 {:.4} / max {:.4} mm; bias {:+.4} mm reported separately from noise \
                 (std about bias {:.4} mm)",
                e.n,
                e.rms_m * 1e3,
                e.mae_m * 1e3,
                e.p95_m * 1e3,
                e.max_m * 1e3,
                e.bias_m * 1e3,
                e.std_m * 1e3,
            )?;
            writeln!(f, "  their σ_gt: {}", e.sigma_gt)
        }
        None => writeln!(
            f,
            "over {count} ground-truth points in {state} cells: no error statistic"
        ),
    }
}

impl core::fmt::Display for GtPointAccuracy {
    /// Prints, always and in this order: the `Observed` population's line,
    /// the `Stale` population's line, the point-state accounting with its
    /// fractions, the σ_gt of every evaluated point with the header's
    /// penetration σ, and the coverage-against-plan line — followed by the
    /// caveat when a reported RMS is below its own σ_gt. None of it
    /// is conditional on the numbers being flattering.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let total = self.total().ok_or(core::fmt::Error)?;
        let observed_fraction = self.observed_fraction().ok_or(core::fmt::Error)?;
        let stale_fraction = self.stale_fraction().ok_or(core::fmt::Error)?;
        let unobserved_fraction = self.unobserved_fraction().ok_or(core::fmt::Error)?;
        write_population(f, "Observed", self.observed, self.observed_errors.as_ref())?;
        write_population(f, "Stale", self.stale, self.stale_errors.as_ref())?;
        writeln!(
            f,
            "point cell states (gaps never silently excluded): Observed {} ({:.2}%), Stale {} \
             ({:.2}%), Unobserved {} ({:.2}%; {} outside the DEM's extracted domain) of {} \
             evaluated points",
            self.observed,
            observed_fraction * 100.0,
            self.stale,
            stale_fraction * 100.0,
            self.unobserved,
            unobserved_fraction * 100.0,
            self.outside_domain,
            total,
        )?;
        match &self.sigma_gt {
            Some(s) => writeln!(
                f,
                "σ_gt over all {} evaluated points: {}; header penetration σ {:.4} mm",
                total,
                s,
                self.penetration_sigma_m * 1e3,
            )?,
            None => writeln!(
                f,
                "σ_gt over all 0 evaluated points: none — the artifact carries no ground-truth \
                 point; header penetration σ {:.4} mm",
                self.penetration_sigma_m * 1e3,
            )?,
        }
        write!(f, "{}", self.coverage)?;
        for (state, stats) in [
            ("Observed", self.observed_errors.as_ref()),
            ("Stale", self.stale_errors.as_ref()),
        ] {
            if let Some(e) = stats
                && e.is_below_sigma_gt()
            {
                write!(
                    f,
                    "\nσ_gt caveat: the {state} RMS {:.4} mm is below the σ_gt RMS \
                     {:.4} mm of the same points — an accuracy claim smaller than its own \
                     ground-truth uncertainty is not a claim",
                    e.rms_m * 1e3,
                    e.sigma_gt.rms_m * 1e3,
                )?;
            }
        }
        Ok(())
    }
}

/// The DEM column **containing** `(x, y)`: `⌊x/v⌋, ⌊y/v⌋`, the global-voxel
/// mapping of [`auga_core::map::locate_point`]. `None` when a coordinate is
/// not finite or its voxel coordinate lies outside this helper's inclusive
/// `[-9e18, 9e18]` guard before conversion to `i64`.
fn column_containing(x: f64, y: f64, voxel_size: f64) -> Option<DemColumn> {
    let axis = |c: f64| -> Option<i64> {
        // The two guards overlap and that is deliberate rather than
        // accidental: `NaN`/`±∞` divided and floored is still `NaN`/`±∞`,
        // and a range check is false for both, so the second guard alone
        // would also refuse them.
        // A range check alone does not explain handling of NaN or infinity.
        // Reject both before grid arithmetic.
        if !c.is_finite() {
            return None;
        }
        let g = (c / voxel_size).floor();
        if !(-9.0e18..=9.0e18).contains(&g) {
            return None;
        }
        #[allow(clippy::cast_possible_truncation)] // guarded above; exact in range
        Some(g as i64)
    };
    Some(DemColumn::new(axis(x)?, axis(y)?))
}

/// Scores every ground-truth point of `file` against `view`'s DEM, at each
/// point's own `(x, y)`, splitting the statistics by the cell
/// state the point landed in.
///
/// The complete [`GroundTruthFile`] is taken so callers cannot separate its
/// points from σ_gt, the header's penetration σ, or the coverage table when
/// assembling a headline figure.
///
/// # Errors
///
/// [`AccuracyError::InvalidParams`] when `voxel_size` is not finite and
/// positive; [`AccuracyError::VoxelSizeMismatch`] when the size is not
/// bit-equal to the map recorded by `view`, or the view is unpopulated;
/// [`AccuracyError::UnscorablePoint`] naming the offending point's
/// index when its position is not finite or lies outside the representable
/// column range, or when its `sigma_gt_m` is negative or not finite. The
/// same variant also carries `error_of`'s refusal of a non-finite DEM
/// height — **no longer reachable through a [`DemView`]** since
/// `auga_fusion::dem::classify` gained its finiteness check, and kept as
/// defence rather than as a documented outcome (that function's own doc
/// has the writer set). Nothing is scored partially: a refused artifact
/// yields no statistic at all.
pub fn evaluate_gt_points(
    file: &GroundTruthFile,
    view: &DemView,
    voxel_size: f32,
) -> Result<GtPointAccuracy, AccuracyError> {
    let v = f64::from(voxel_size);
    if !(v.is_finite() && v > 0.0) {
        return Err(AccuracyError::InvalidParams {
            what: "voxel_size must be finite and > 0",
        });
    }
    let view_voxel_size = view.voxel_size();
    if !view_voxel_size
        .is_some_and(|map_voxel_size| map_voxel_size.to_bits() == voxel_size.to_bits())
    {
        return Err(AccuracyError::VoxelSizeMismatch {
            requested: voxel_size,
            view: view_voxel_size,
        });
    }
    let mut observed: Vec<Scored> = Vec::new();
    let mut stale: Vec<Scored> = Vec::new();
    let mut sigmas: Vec<f64> = Vec::new();
    let mut unobserved = 0_usize;
    let mut outside_domain = 0_usize;
    for (index, point) in file.points.iter().enumerate() {
        let sigma_gt_m = check_sigma(index, point)?;
        sigmas.push(sigma_gt_m);
        let [x, y, truth_z] = point.position_m;
        let Some(column) = column_containing(x, y, v) else {
            return Err(AccuracyError::UnscorablePoint {
                index,
                what: "position x/y must be finite and within the representable column range",
            });
        };
        if !truth_z.is_finite() {
            return Err(AccuracyError::UnscorablePoint {
                index,
                what: "position z must be finite",
            });
        }
        let Some(cell) = view.cell(column) else {
            // Out of domain: the view never extracted this column at all.
            unobserved += 1;
            outside_domain += 1;
            continue;
        };
        match cell {
            DemCell::Observed { estimate, .. } => observed.push(Scored {
                error_m: error_of(index, f64::from(estimate.height), truth_z)?,
                sigma_gt_m,
            }),
            DemCell::Stale { estimate, .. } => stale.push(Scored {
                error_m: error_of(index, f64::from(estimate.height), truth_z)?,
                sigma_gt_m,
            }),
            DemCell::Unobserved { .. } => unobserved += 1,
            // `DemCell` is *not* `#[non_exhaustive]`, so the arms above
            // are exhaustive and this one is unreachable today — which is
            // why the `allow` is needed at all. Kept as defence against a
            // fourth variant, not because a wildcard is required.
            #[allow(unreachable_patterns)]
            _ => unobserved += 1,
        }
    }
    Ok(GtPointAccuracy {
        observed: observed.len(),
        stale: stale.len(),
        unobserved,
        outside_domain,
        observed_errors: GtPointErrorStats::over(&observed),
        stale_errors: GtPointErrorStats::over(&stale),
        sigma_gt: SigmaGtSummary::over(&sigmas),
        penetration_sigma_m: file.header.material.penetration_sigma_m,
        coverage: CoverageSummary::of(file),
    })
}

/// A point's σ_gt, refused rather than repaired when it is not a usable
/// uncertainty. Zero is admitted: exact synthetic truth has no
/// probe and no penetration error.
fn check_sigma(index: usize, point: &GtPoint) -> Result<f64, AccuracyError> {
    let sigma = point.sigma_gt_m;
    if !(sigma.is_finite() && sigma >= 0.0) {
        return Err(AccuracyError::UnscorablePoint {
            index,
            what: "sigma_gt_m must be finite and >= 0",
        });
    }
    Ok(sigma)
}

//DEM classification rejects heights that cannot be represented as finite f32
//values before they enter accuracy statistics.
fn error_of(index: usize, dem_height_m: f64, truth_z_m: f64) -> Result<f64, AccuracyError> {
    let error = dem_height_m - truth_z_m;
    if !error.is_finite() {
        return Err(AccuracyError::UnscorablePoint {
            index,
            what: "the DEM height is not finite",
        });
    }
    Ok(error)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn total_refuses_counter_overflow() {
        assert_eq!(checked_total(usize::MAX, 1, 0), None);
        assert_eq!(checked_total(usize::MAX - 1, 1, 0), Some(usize::MAX));
    }

    /// A population from `(error, σ_gt)` pairs, in metres.
    fn population(pairs: &[(f64, f64)]) -> Vec<Scored> {
        pairs
            .iter()
            .map(|&(error_m, sigma_gt_m)| Scored {
                error_m,
                sigma_gt_m,
            })
            .collect()
    }

    #[test]
    fn a_point_is_scored_in_the_column_that_contains_it() {
        let v = 0.01;
        // Centre, lower corner and just inside the upper edge all land in
        // the same column; the cell is piecewise constant across it.
        for (x, y) in [(0.005, 0.005), (0.0, 0.0), (0.0099, 0.0099)] {
            assert_eq!(
                column_containing(x, y, v),
                Some(DemColumn::new(0, 0)),
                "({x}, {y})"
            );
        }
        // Euclidean floor, so a negative coordinate is not truncated to 0.
        assert_eq!(
            column_containing(-0.001, -0.001, v),
            Some(DemColumn::new(-1, -1))
        );
        // The column boundary belongs to the upper cell.
        assert_eq!(column_containing(0.01, 0.02, v), Some(DemColumn::new(1, 2)));
        // x and y are not interchangeable.
        assert_eq!(
            column_containing(0.035, -0.045, v),
            Some(DemColumn::new(3, -5))
        );
    }

    #[test]
    fn a_position_that_cannot_be_placed_is_refused_not_saturated() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e30, -1e30] {
            assert_eq!(
                column_containing(bad, 0.0, 0.01),
                None,
                "{bad} must not be placed in a column"
            );
            assert_eq!(column_containing(0.0, bad, 0.01), None, "{bad} on y");
        }
    }

    #[test]
    fn the_statistics_are_the_hand_computed_ones() {
        // errors (mm): +1, +3, −2, +6; σ_gt 3 mm each.
        let scored = population(&[(1e-3, 3e-3), (3e-3, 3e-3), (-2e-3, 3e-3), (6e-3, 3e-3)]);
        let e = GtPointErrorStats::over(&scored).expect("non-empty");
        assert_eq!(e.n, 4);
        // bias = (1 + 3 − 2 + 6)/4 = 2 mm
        assert!((e.bias_m - 2e-3).abs() < 1e-15, "{}", e.bias_m);
        // MAE = (1 + 3 + 2 + 6)/4 = 3 mm
        assert!((e.mae_m - 3e-3).abs() < 1e-15, "{}", e.mae_m);
        // RMS = sqrt((1 + 9 + 4 + 36)/4) = sqrt(12.5) mm
        assert!(
            (e.rms_m - 12.5_f64.sqrt() * 1e-3).abs() < 1e-15,
            "{}",
            e.rms_m
        );
        // std about the bias = sqrt(((−1)² + 1² + (−4)² + 4²)/4) = sqrt(8.5)
        assert!(
            (e.std_m - 8.5_f64.sqrt() * 1e-3).abs() < 1e-15,
            "{}",
            e.std_m
        );
        // rms² = bias² + std²  (12.5 = 4 + 8.5) — bias separated from noise.
        assert!(
            (e.rms_m * e.rms_m - (e.bias_m * e.bias_m + e.std_m * e.std_m)).abs() < 1e-18,
            "rms² must decompose into bias² + std²"
        );
        // |err| sorted = [1, 2, 3, 6]; ceil(0.95·4) − 1 = 3 → 6 mm.
        assert!((e.p95_m - 6e-3).abs() < 1e-15, "{}", e.p95_m);
        assert!((e.max_m - 6e-3).abs() < 1e-15, "{}", e.max_m);
        assert_eq!(e.sigma_gt.n, 4);
    }

    #[test]
    fn standard_deviation_scales_only_after_finite_calculation_overflows() {
        let large = [1e308, -1e308];
        let plain = (large
            .iter()
            .map(|value| {
                let deviation = value - 0.0;
                deviation * deviation
            })
            .sum::<f64>()
            / 2.0)
            .sqrt();
        assert!(plain.is_infinite(), "fixture must overflow the direct sum");
        assert_eq!(standard_deviation(&large, 0.0), 1e308);

        let ordinary = [1e-3, 3e-3, -2e-3, 6e-3];
        let bias = finite_mean(&ordinary);
        let plain = (ordinary
            .iter()
            .map(|value| {
                let deviation = value - bias;
                deviation * deviation
            })
            .sum::<f64>()
            / ordinary.len() as f64)
            .sqrt();
        assert_eq!(standard_deviation(&ordinary, bias), plain);
    }

    #[test]
    fn finite_error_and_sigma_rms_do_not_overflow_while_squaring() {
        let before_fix = ([1e200, 1e200]
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            / 2.0)
            .sqrt();
        assert!(before_fix.is_infinite(), "squaring finite errors overflows");

        let stats = GtPointErrorStats::over(&population(&[(1e200, 1e200), (1e200, 1e200)]))
            .expect("non-empty");
        assert_eq!(stats.rms_m, 1e200);
        assert_eq!(stats.sigma_gt.rms_m, 1e200);

        let ordinary = [1e-3, -3e-3, 2e-3];
        let old_rms = (ordinary.iter().map(|value| value * value).sum::<f64>() / 3.0).sqrt();
        assert_eq!(root_mean_square(&ordinary), old_rms);
    }

    #[test]
    fn finite_error_bias_and_mae_do_not_overflow_while_summing() {
        let before_fix = [1e308, 1e308].iter().sum::<f64>() / 2.0;
        assert!(
            before_fix.is_infinite(),
            "the unscaled calculation overflows"
        );

        let stats = GtPointErrorStats::over(&population(&[(1e308, 1e-3), (1e308, 1e-3)]))
            .expect("non-empty");
        assert_eq!(stats.bias_m, 1e308);
        assert_eq!(stats.mae_m, 1e308);
        assert_eq!(stats.rms_m, 1e308);
        assert_eq!(stats.std_m, 0.0);

        let stats = GtPointErrorStats::over(&population(&[(-1e308, 1e-3), (-1e308, 1e-3)]))
            .expect("non-empty");
        assert_eq!(stats.bias_m, -1e308);
        assert_eq!(stats.mae_m, 1e308);
    }

    #[test]
    fn ordinary_bias_and_mae_are_bit_identical_to_the_plain_mean() {
        let errors = [1e-3, -3e-3, 2e-3, 7e-4, -1.1e-2];
        let pairs: Vec<(f64, f64)> = errors.iter().map(|&e| (e, 2e-3)).collect();
        let stats = GtPointErrorStats::over(&population(&pairs)).expect("non-empty");
        #[allow(clippy::cast_precision_loss)] // five points
        let n = errors.len() as f64;
        let plain_bias = errors.iter().sum::<f64>() / n;
        let plain_mae = errors.iter().map(|e| e.abs()).sum::<f64>() / n;
        assert_eq!(stats.bias_m.to_bits(), plain_bias.to_bits());
        assert_eq!(stats.mae_m.to_bits(), plain_mae.to_bits());
    }

    #[test]
    fn the_percentile_is_the_shared_nearest_rank_convention() {
        // Four points, |err| = 1..4 mm: the nearest-rank p95 of a
        // four-point population is its maximum, ceil(0.95·4) − 1 = 3.
        let scored = population(&[(1e-3, 1e-3), (2e-3, 1e-3), (3e-3, 1e-3), (4e-3, 1e-3)]);
        let e = GtPointErrorStats::over(&scored).expect("non-empty");
        assert!((e.p95_m - nearest_rank(&[1e-3, 2e-3, 3e-3, 4e-3], 0.95)).abs() < 1e-18);
        // Twenty points: ceil(0.95·20) − 1 = 18, the second largest.
        let many: Vec<(f64, f64)> = (1..=20).map(|i| (f64::from(i) * 1e-3, 1e-3)).collect();
        let e = GtPointErrorStats::over(&population(&many)).expect("non-empty");
        assert!((e.p95_m - 19e-3).abs() < 1e-15, "{}", e.p95_m);
        assert!((e.max_m - 20e-3).abs() < 1e-15, "{}", e.max_m);
    }

    #[test]
    fn an_empty_population_has_no_statistic_at_all() {
        assert_eq!(GtPointErrorStats::over(&[]), None);
        assert_eq!(SigmaGtSummary::over(&[]), None);
    }

    #[test]
    fn the_sigma_gt_summary_is_over_the_same_points_as_the_figure() {
        let scored = population(&[(1e-3, 2e-3), (1e-3, 4e-3), (1e-3, 6e-3)]);
        let e = GtPointErrorStats::over(&scored).expect("non-empty");
        assert_eq!(e.sigma_gt.n, e.n);
        assert!((e.sigma_gt.min_m - 2e-3).abs() < 1e-15);
        assert!((e.sigma_gt.max_m - 6e-3).abs() < 1e-15);
        // median: ceil(0.5·3) − 1 = 1 → the middle value.
        assert!((e.sigma_gt.median_m - 4e-3).abs() < 1e-15);
        // RMS of 2, 4, 6 mm = sqrt(56/3) mm — not the mean (4 mm).
        assert!(
            (e.sigma_gt.rms_m - (56.0_f64 / 3.0).sqrt() * 1e-3).abs() < 1e-15,
            "{}",
            e.sigma_gt.rms_m
        );
    }

    #[test]
    fn the_sigma_gt_caveat_fires_only_below_the_ground_truths_own_uncertainty() {
        // 1 mm errors under 3 mm σ_gt: the claim is smaller than its truth.
        let small = GtPointErrorStats::over(&population(&[(1e-3, 3e-3)])).expect("non-empty");
        assert!(small.is_below_sigma_gt());
        // 9 mm errors under the same σ_gt: it is not.
        let large = GtPointErrorStats::over(&population(&[(9e-3, 3e-3)])).expect("non-empty");
        assert!(!large.is_below_sigma_gt());
        // Equal is not below — the boundary, stated.
        let equal = GtPointErrorStats::over(&population(&[(3e-3, 3e-3)])).expect("non-empty");
        assert!(!equal.is_below_sigma_gt());
    }

    #[test]
    fn a_dem_height_that_cannot_be_represented_is_unobserved_at_the_seam() {
        use auga_core::map::{BlockId, Map, MapParams, SDF_FIXED_ONE, Voxel, VoxelIndex};
        use auga_core::{Duration, Timestamp};
        use auga_fusion::dem::{DemSigmaInputs, DemView, DemViewParams};

        /// One observed column with a sign change between the voxels at
        /// `lz = 4` and `lz = 5`, extracted at the stamp it was written —
        /// so the crossing is fresh, hence `Observed`.
        fn crossing_view(voxel_size: f32) -> DemView {
            let mut map = Map::new(MapParams {
                voxel_size,
                truncation_voxels: 1.0,
                block_capacity: 4,
                bounds: None,
            })
            .expect("finite, positive voxel_size is all MapParams asks");
            let id = BlockId::new(0, 0, 0);
            let stamp = Timestamp::ORIGIN;
            let block = map.allocate(id, stamp).expect("capacity 4");
            for (lz, sdf) in [(5_u8, SDF_FIXED_ONE), (4, -SDF_FIXED_ONE)] {
                block.set_voxel(
                    VoxelIndex::new(0, 0, lz).expect("coordinates below 8"),
                    Voxel {
                        sdf,
                        weight: 10,
                        sources: 0b1,
                        ..Voxel::default()
                    },
                );
            }
            map.record_observation(id, stamp);
            let mut view = DemView::new(
                DemViewParams {
                    stale_after: Duration::from_secs(60),
                    sigma: DemSigmaInputs::new(0.0, 0.0, 0.0).expect("finite, non-negative"),
                },
                stamp,
            )
            .expect("valid params");
            view.rebuild(&map);
            view
        }

        // One point at the origin — column (0, 0) at either voxel size —
        // with a finite truth z, so nothing but the DEM height can be the
        // non-finite operand.
        let file = GroundTruthFile::parse(ONE_POINT_AT_THE_ORIGIN).expect("valid artifact");

        // 1. The seam refuses at the source, naming what happened: a
        //    crossing was found and its height cannot be reported.
        let view = crossing_view(1e38);
        let cell = view
            .cell(DemColumn::new(0, 0))
            .expect("the column was extracted");
        assert_eq!(
            cell,
            DemCell::Unobserved {
                reason: auga_core::UnobservedReason::HeightNotRepresentable,
            },
            "classify must not report a height it cannot narrow, and must not \
             call it NoCrossing"
        );
        assert!(
            cell.estimate().is_none(),
            "the expected DEM cell has no estimate"
        );

        // 2. So the evaluation succeeds and counts the point honestly —
        //    one unobserved point, no observed population, no statistic.
        let scored = evaluate_gt_points(&file, &view, 1e38).expect("nothing left to refuse");
        assert_eq!(
            (scored.observed, scored.stale, scored.unobserved),
            (0, 0, 1)
        );
        assert_eq!(scored.outside_domain, 0, "the column *was* extracted");
        assert!(
            scored.observed_errors.is_none(),
            "no Observed point, so no error statistic — never a zero-filled one"
        );

        // 3. What that is worth: had the height reached the population,
        //    one such error would be a headline figure of `inf` — a number
        //    with an honest type and no measurement behind it.
        let unguarded =
            GtPointErrorStats::over(&population(&[(f64::INFINITY, 0.0)])).expect("non-empty");
        for (name, value) in [
            ("rms", unguarded.rms_m),
            ("mae", unguarded.mae_m),
            ("bias", unguarded.bias_m),
            ("max", unguarded.max_m),
        ] {
            assert!(!value.is_finite(), "{name} would be {value}, not a figure");
        }

        // 4. Control: one decade down the same construction is finite, and
        //    the same artifact is scored rather than refused.
        let control = crossing_view(1e37);
        let cell = control
            .cell(DemColumn::new(0, 0))
            .expect("the column was extracted");
        let DemCell::Observed { estimate, .. } = cell else {
            panic!("a fresh crossing is Observed, not {cell:?}");
        };
        assert!(estimate.height.is_finite(), "control: {}", estimate.height);
        let scored = evaluate_gt_points(&file, &control, 1e37).expect("nothing to refuse");
        assert_eq!(scored.observed, 1);
        assert!(
            scored
                .observed_errors
                .expect("observed > 0")
                .rms_m
                .is_finite()
        );
    }

    /// The instrument on [`error_of`]'s guard, called directly because
    /// nothing reaches it any more (see that function's doc).
    ///
    /// It claims exactly what it measures: **the guard works when it is
    /// called**, not that any path calls it. The second half is the
    /// other half of the same claim and the reason the guard has exactly
    /// one trigger — with `dem_height_m` bounded by `f32::MAX` (it is
    /// always an `f64::from(f32)`) and `truth_z_m` finite (the caller
    /// checks it), the subtraction cannot overflow to `±inf`, at either
    /// extreme of both operands.
    #[test]
    fn error_of_refuses_only_a_non_finite_height() {
        for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            assert_eq!(
                error_of(7, bad, 0.0),
                Err(AccuracyError::UnscorablePoint {
                    index: 7,
                    what: "the DEM height is not finite",
                }),
                "{bad} must not become an error statistic"
            );
        }
        // The widest operands the caller can hand it, both signs, are
        // scored rather than refused: no false positive hides in here.
        for (height, truth) in [
            (f64::from(f32::MAX), f64::MIN),
            (f64::from(f32::MIN), f64::MAX),
            (f64::from(f32::MAX), f64::MAX),
            (f64::from(f32::MIN), f64::MIN),
            (0.0, 0.0),
        ] {
            let error = error_of(0, height, truth).expect("finite − finite cannot overflow here");
            assert!(error.is_finite(), "{height} − {truth} = {error}");
        }
        // The predicate is on the *difference*, not on either operand:
        // two finite `f64`s whose difference overflows are refused too.
        // That case is what the `f32::MAX` bound above rules out for
        // every caller — it is why the guard has one trigger and not two.
        assert!(error_of(0, f64::MAX, f64::MIN).is_err());
        assert_eq!(error_of(0, 2.5, 0.5), Ok(2.0));
    }

    /// A minimal valid ground-truth artifact: one point at the origin with
    /// 1 mm material σ_gt, no coverage plan. Used by the seam test above,
    /// where the only quantity that
    /// could have been non-finite is the DEM's own height.
    const ONE_POINT_AT_THE_ORIGIN: &str = r#"format_version = 2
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
