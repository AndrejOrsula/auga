//! Session integration and DEM accuracy evaluation.
//!
//! The harness exposes each stage separately. The golden test composes them
//! using hand-picked evidence:
//!
//! 1. [`crate::analytic::generate`] creates exact analytic observations. The
//!    depth path renders nadir views with [`NadirCamera`].
//! 2. [`integrate_session`] runs the real [`CpuIntegrator`] with explicit
//!    parameters. [`extract_dem`] builds the real [`DemView`] over every
//!    allocated block.
//! 3. [`evaluate_dem`] compares `Observed` cells with
//!    [`AnalyticScene::dem_height`] at each column centre.
//!
//! - RMS and percentiles use `Observed` cells only because gaps have no height
//!   to score. [`DemAccuracy`] also carries and prints the `Unobserved` and
//!   `Stale` counts and fractions for the evaluated region.
//! - With no `Observed` cells, the result reports `errors: None`, not zero or
//!   `NaN`.

use auga_core::map::{Map, MapParams};
use auga_core::{
    DemCell, DemColumn, Duration, GeometryObs, Intrinsics, Pose, PositiveFinite, Rotation, Sensor,
    SourceId, Timestamp, World,
};
use auga_fusion::cpu::{CpuIntegrator, IntegrateStats, IntegratorParams};
use auga_fusion::dem::{DemSigmaInputs, DemView, DemViewParams};
use auga_fusion::response::ResponseParams;

use super::AccuracyError;
use crate::analytic::AnalyticScene;

/// A straight-down (nadir) pinhole camera: the optical frame's `+z`
/// (forward) maps to world `−z`, `+x` stays world `+x`, `+y` maps to
/// world `−y`.
///
/// The exact rational quaternion `(w, x, y, z) = (0, 1, 0, 0)` rotates π about
/// x. It avoids `Rotation::from_axis_angle`, whose `sin`/`cos` rounding depends
/// on libm and could vary the tier-1 golden across platforms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NadirCamera {
    /// Image width, pixels.
    pub width: u32,
    /// Image height, pixels.
    pub height: u32,
    /// Focal length in pixels (`fx = fy`); the principal point is the
    /// image centre.
    pub focal_px: f64,
    /// World-frame camera position (above the surface).
    pub position: [f64; 3],
}

impl NadirCamera {
    /// The camera's intrinsics (centre principal point).
    ///
    /// # Errors
    ///
    /// [`AccuracyError::Invalid`] when `focal_px` is not strictly
    /// positive and finite or a dimension is zero.
    pub fn intrinsics(&self) -> Result<Intrinsics, AccuracyError> {
        let f = PositiveFinite::new(self.focal_px)?;
        Ok(Intrinsics::new(
            self.width,
            self.height,
            f,
            f,
            f64::from(self.width) / 2.0,
            f64::from(self.height) / 2.0,
        )?)
    }

    /// The nadir view pose (module docs: exact rational quaternion).
    ///
    /// # Errors
    ///
    /// [`AccuracyError::Core`] only if quaternion validation rejects the
    /// exact unit `(0, 1, 0, 0)` — unreachable in practice, propagated
    /// rather than unwrapped; [`AccuracyError::Pose`] for a
    /// non-finite camera position.
    pub fn view(&self, source: SourceId) -> Result<Pose<Sensor, World>, AccuracyError> {
        let rot = Rotation::from_quaternion(0.0, 1.0, 0.0, 0.0)?;
        Ok(Pose::from_parts(source, (), self.position, rot)?)
    }
}

/// Stated (never defaulted) parameters of one fusion session.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SessionParams {
    /// Voxel edge, metres.
    pub voxel_size: f32,
    /// Truncation distance in voxels.
    pub truncation_voxels: f32,
    /// Slab-pool capacity, blocks.
    pub block_capacity: usize,
    /// Weight cap `W_max`, integer weight units.
    pub w_max: u16,
    /// Provider weight `w_provider`, integer weight units.
    pub w_provider: u16,
    /// Free-space carving along observed sight-lines.
    pub carve: bool,
}

impl SessionParams {
    fn map_params(&self) -> MapParams {
        MapParams {
            voxel_size: self.voxel_size,
            truncation_voxels: self.truncation_voxels,
            block_capacity: self.block_capacity,
            bounds: None,
        }
    }
}

/// The fused result of one session: the map plus the accumulated
/// integrator counters.
#[derive(Debug)]
pub struct SessionOutput {
    /// The fused map.
    pub map: Map,
    /// Field-wise sum of each observation's [`IntegrateStats`].
    pub stats: IntegrateStats,
    /// Number of observations integrated.
    pub observations: usize,
}

/// Field-wise accumulation of per-observation counters.
fn add_stats(total: &mut IntegrateStats, s: &IntegrateStats) -> Result<(), AccuracyError> {
    macro_rules! add_checked {
        ($field:ident) => {
            total.$field =
                total
                    .$field
                    .checked_add(s.$field)
                    .ok_or(AccuracyError::InvalidParams {
                        what: "integrator statistics overflow",
                    })?;
        };
    }
    add_checked!(fused_updates);
    add_checked!(updated_blocks);
    add_checked!(skipped_invalid);
    add_checked!(skipped_degenerate);
    add_checked!(rejected_stale_blocks);
    add_checked!(faded_out_blocks);
    Ok(())
}

/// # Errors
///
/// [`AccuracyError::Map`] on invalid map parameters or pool exhaustion;
/// [`AccuracyError::Integrate`] when the integrator rejects parameters or
/// an observation.
pub fn integrate_session(
    params: &SessionParams,
    observations: &[GeometryObs],
) -> Result<SessionOutput, AccuracyError> {
    let mut map = Map::new(params.map_params())?;
    let mut cpu = CpuIntegrator::with_response(
        IntegratorParams {
            w_max: params.w_max,
            w_provider: params.w_provider,
        },
        ResponseParams {
            carve: params.carve,
            ..ResponseParams::NEUTRAL
        },
    )?;
    let mut stats = IntegrateStats::default();
    for obs in observations {
        let s = cpu.integrate(&mut map, obs)?;
        add_stats(&mut stats, &s)?;
    }
    Ok(SessionOutput {
        map,
        stats,
        observations: observations.len(),
    })
}

/// Extracts a digital elevation model from the fused map using the stated pose and calibration uncertainty.
///
/// # Errors
///
/// [`AccuracyError::Dem`] when `stale_after` is negative.
pub fn extract_dem(
    map: &Map,
    now: Timestamp,
    stale_after: Duration,
) -> Result<DemView, AccuracyError> {
    let mut view = DemView::new(
        DemViewParams {
            stale_after,
            sigma: DemSigmaInputs::new(0.0, 0.0, 0.0)?,
        },
        now,
    )?;
    let _ = view.rebuild(map);
    Ok(view)
}

/// A rectangular set of DEM columns to score, inclusive in column
/// indices: every column whose centre `(gx + ½)·v, (gy + ½)·v` lies
/// inside the stated metre rectangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvalRegion {
    x_lo: i64,
    x_hi: i64,
    y_lo: i64,
    y_hi: i64,
    voxel_size_bits: u32,
    column_count: usize,
}

impl EvalRegion {
    /// The columns of `[x_min, x_max] × [y_min, y_max]` (metres) at voxel
    /// size `voxel_size`.
    ///
    /// # Errors
    ///
    /// [`AccuracyError::InvalidParams`] on non-finite or unrepresentable
    /// bounds, `min > max`, a non-positive voxel size, an empty column set,
    /// or overflowing region dimensions.
    pub fn from_metres(
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
        voxel_size: f32,
    ) -> Result<Self, AccuracyError> {
        let v = f64::from(voxel_size);
        if !(v.is_finite() && v > 0.0) {
            return Err(AccuracyError::InvalidParams {
                what: "voxel_size must be finite and > 0",
            });
        }
        if ![x_min, x_max, y_min, y_max].iter().all(|b| b.is_finite()) {
            return Err(AccuracyError::InvalidParams {
                what: "region bounds must be finite",
            });
        }
        if x_min > x_max || y_min > y_max {
            return Err(AccuracyError::InvalidParams {
                what: "region bounds must satisfy min <= max",
            });
        }
        let lo = |min: f64| -> Result<i64, AccuracyError> {
            // First column whose centre (g + 0.5)·v >= min.
            checked_index((min / v - 0.5).ceil())
        };
        let hi = |max: f64| -> Result<i64, AccuracyError> {
            // Last column whose centre (g + 0.5)·v <= max.
            checked_index((max / v - 0.5).floor())
        };
        let region = Self {
            x_lo: lo(x_min)?,
            x_hi: hi(x_max)?,
            y_lo: lo(y_min)?,
            y_hi: hi(y_max)?,
            voxel_size_bits: voxel_size.to_bits(),
            column_count: 0,
        };
        if region.x_lo > region.x_hi || region.y_lo > region.y_hi {
            return Err(AccuracyError::InvalidParams {
                what: "region contains no column centre",
            });
        }
        let nx = inclusive_len(region.x_lo, region.x_hi)?;
        let ny = inclusive_len(region.y_lo, region.y_hi)?;
        let column_count = nx.checked_mul(ny).ok_or(AccuracyError::InvalidParams {
            what: "region column count overflows usize",
        })?;
        Ok(Self {
            column_count,
            ..region
        })
    }

    /// Number of columns in the region.
    #[must_use]
    pub fn len(&self) -> usize {
        self.column_count
    }

    /// The voxel size used to derive this region's column indices.
    #[must_use]
    pub const fn voxel_size(&self) -> f32 {
        f32::from_bits(self.voxel_size_bits)
    }

    /// Whether the region holds no column (unreachable via
    /// [`EvalRegion::from_metres`], kept for API completeness).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The columns in ascending `(x, y)` order.
    pub fn columns(&self) -> impl Iterator<Item = DemColumn> + '_ {
        (self.x_lo..=self.x_hi)
            .flat_map(move |gx| (self.y_lo..=self.y_hi).map(move |gy| DemColumn::new(gx, gy)))
    }
}

fn checked_index(index: f64) -> Result<i64, AccuracyError> {
    // Centre coordinates are evaluated as `(g as f64 + 0.5) * v` below.
    // At |g| >= 2^52, f64 cannot represent that half-voxel offset reliably.
    const EXACT_CENTRE_LIMIT: f64 = 4_503_599_627_370_496.0; // 2^52, exclusive
    if !index.is_finite() || index <= -EXACT_CENTRE_LIMIT || index >= EXACT_CENTRE_LIMIT {
        return Err(AccuracyError::InvalidParams {
            what: "region bound maps outside exactly representable column centres",
        });
    }
    #[allow(clippy::cast_possible_truncation)] // bounded integral f64
    Ok(index as i64)
}

fn inclusive_len(lo: i64, hi: i64) -> Result<usize, AccuracyError> {
    let width = i128::from(hi) - i128::from(lo) + 1;
    usize::try_from(width).map_err(|_| AccuracyError::InvalidParams {
        what: "region dimension overflows usize",
    })
}

/// Error statistics over the `Observed` cells of an evaluation.
///
/// Values are metres. Percentiles use deterministic nearest-rank order
/// on sorted absolute error (`index = ceil(q·n) − 1`).
///
/// This population is DEM cells. Per-point errors use
/// [`GtPointErrorStats`](crate::accuracy::gt_points::GtPointErrorStats).
/// Both use nearest-rank percentiles, but their RMS values are not
/// comparable.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErrorStats {
    /// Root-mean-square error.
    pub rms_m: f64,
    /// Mean signed error (bias; positive = DEM above truth).
    pub bias_m: f64,
    /// Median absolute error.
    pub p50_m: f64,
    /// 90th-percentile absolute error.
    pub p90_m: f64,
    /// 99th-percentile absolute error.
    pub p99_m: f64,
    /// Maximum absolute error.
    pub max_m: f64,
}

/// The judgement of one evaluation region: error statistics over
/// `Observed` cells plus the ALWAYS-reported gap accounting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DemAccuracy {
    /// Cells classified `Observed` (the scored set).
    pub observed: usize,
    /// Cells classified `Stale` (measured but old; not scored, counted).
    pub stale: usize,
    /// Cells with no estimate: `Unobserved` (**any** reason — the count is
    /// reason-agnostic and `UnobservedReason` is `#[non_exhaustive]`) or
    /// never extracted at all.
    pub unobserved: usize,
    /// Error statistics over the `Observed` cells; `None` iff
    /// `observed == 0`.
    pub errors: Option<ErrorStats>,
}

impl DemAccuracy {
    /// Total evaluated cells, or `None` if the caller-built counts overflow.
    #[must_use]
    pub const fn total(&self) -> Option<usize> {
        match self.observed.checked_add(self.stale) {
            Some(partial) => partial.checked_add(self.unobserved),
            None => None,
        }
    }

    /// `Observed` fraction, or `None` if caller-built counts overflow.
    #[must_use]
    pub fn observed_fraction(&self) -> Option<f64> {
        self.total().map(|total| fraction(self.observed, total))
    }

    /// `Stale` fraction, or `None` if caller-built counts overflow.
    #[must_use]
    pub fn stale_fraction(&self) -> Option<f64> {
        self.total().map(|total| fraction(self.stale, total))
    }

    /// `Unobserved` fraction, or `None` if caller-built counts overflow.
    #[must_use]
    pub fn unobserved_fraction(&self) -> Option<f64> {
        self.total().map(|total| fraction(self.unobserved, total))
    }
}

/// `part / total`, with `0/0 → 0.0`.
///
/// Shared by cell and point accuracy reports so both use the same fraction
/// convention.
pub(super) fn fraction(part: usize, total: usize) -> f64 {
    if total == 0 {
        0.0
    } else {
        #[allow(clippy::cast_precision_loss)] // cell counts ≪ 2^52
        {
            part as f64 / total as f64
        }
    }
}

impl core::fmt::Display for DemAccuracy {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match &self.errors {
            Some(e) => writeln!(
                f,
                "over Observed cells: RMS {:.4} mm, bias {:+.4} mm; |err| p50 {:.4} / p90 {:.4} \
                 / p99 {:.4} / max {:.4} mm",
                e.rms_m * 1e3,
                e.bias_m * 1e3,
                e.p50_m * 1e3,
                e.p90_m * 1e3,
                e.p99_m * 1e3,
                e.max_m * 1e3,
            )?,
            None => writeln!(
                f,
                "no Observed cell in the evaluated region — no error statistic"
            )?,
        }
        match self.total() {
            Some(total) => write!(
                f,
                "cell states (gaps never silently excluded): Observed {} ({:.2}%), Stale {} \
                 ({:.2}%), Unobserved {} ({:.2}%) of {} evaluated cells",
                self.observed,
                fraction(self.observed, total) * 100.0,
                self.stale,
                fraction(self.stale, total) * 100.0,
                self.unobserved,
                fraction(self.unobserved, total) * 100.0,
                total,
            ),
            None => write!(
                f,
                "invalid DEM cell counts (total overflows usize): Observed {}, Stale {}, Unobserved {}",
                self.observed, self.stale, self.unobserved,
            ),
        }
    }
}

/// Nearest-rank percentile of an ascending-sorted slice; `q ∈ (0, 1]`.
///
/// `pub(super)` so [`crate::accuracy::gt_points`] computes its p95 and its
/// median σ_gt through this one definition. The two harnesses score
/// **different populations** — cells here, ground-truth points there — but
/// a percentile must not come to mean two things, so the *convention*
/// (`index = ceil(q·n) − 1`) is shared even though the statistic is not.
pub(super) fn nearest_rank(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0; // unreachable: callers guard observed > 0
    }
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    // n ≪ 2^52; ceil of a value in (0, n] truncates safely
    let idx = ((q * sorted.len() as f64).ceil() as usize).max(1) - 1;
    sorted[idx.min(sorted.len() - 1)]
}

/// Arithmetic mean that preserves the plain sum when it stays finite and
/// scales finite inputs only when summing them overflows.
pub(super) fn finite_mean(values: &[f64]) -> f64 {
    #[allow(clippy::cast_precision_loss)] // accuracy populations are far below 2^52
    let n = values.len() as f64;
    let sum = values.iter().sum::<f64>();
    if sum.is_finite() || values.iter().any(|value| !value.is_finite()) {
        return sum / n;
    }
    let scale = values.iter().map(|value| value.abs()).fold(0.0, f64::max);
    scale * (values.iter().map(|value| value / scale).sum::<f64>() / n)
}

/// Standard deviation around a known mean, retaining the direct calculation
/// whenever its deviations and squared sum stay finite.
pub(super) fn standard_deviation(values: &[f64], mean: f64) -> f64 {
    #[allow(clippy::cast_precision_loss)] // accuracy populations are far below 2^52
    let n = values.len() as f64;
    let squared_sum = values
        .iter()
        .map(|value| {
            let deviation = value - mean;
            deviation * deviation
        })
        .sum::<f64>();
    if squared_sum.is_finite() {
        return (squared_sum / n).sqrt();
    }
    if values.iter().any(|value| !value.is_finite()) || !mean.is_finite() {
        return (squared_sum / n).sqrt();
    }

    let scale = values
        .iter()
        .map(|value| value.abs())
        .fold(mean.abs(), f64::max);
    if scale == 0.0 {
        return 0.0;
    }
    let mean_scaled = mean / scale;
    let mean_scaled_squares = values
        .iter()
        .map(|value| {
            let deviation = value / scale - mean_scaled;
            deviation * deviation
        })
        .sum::<f64>()
        / n;
    scale * mean_scaled_squares.sqrt()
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
    #[allow(clippy::cast_precision_loss)] // accuracy populations are far below 2^52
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

/// Scores the view's DEM against closed-form truth over `region`.
/// The `voxel_size` argument is retained for compatibility; truth lookup
/// uses the voxel size stored in `region` so indices and coordinates agree.
///
/// `DemView` heights come from `classify`, which marks unrepresentable
/// crossings `Unobserved(HeightNotRepresentable)`. This function reads no
/// other DEM height source, so another height check would be redundant.
/// `AnalyticScene::dem_height` has no finiteness contract; a non-finite truth
/// value can still produce a non-finite statistic.
///
/// # Errors
///
/// [`AccuracyError::VoxelSizeMismatch`] if `region` or `voxel_size` uses a
/// voxel size different from the map that populated `view`, or if `view` is
/// unpopulated; [`AccuracyError::InvalidParams`] if result buffers cannot be
/// reserved.
pub fn evaluate_dem(
    view: &DemView,
    scene: &impl AnalyticScene,
    region: &EvalRegion,
    voxel_size: f32,
) -> Result<DemAccuracy, AccuracyError> {
    // The region owns the voxel size used to derive its columns. Check both
    // it and the API argument against the map that populated the view.
    let requested_voxel_size = region.voxel_size();
    let view_voxel_size = view.voxel_size();
    if !view_voxel_size
        .is_some_and(|map_voxel_size| map_voxel_size.to_bits() == requested_voxel_size.to_bits())
    {
        return Err(AccuracyError::VoxelSizeMismatch {
            requested: requested_voxel_size,
            view: view_voxel_size,
        });
    }
    if !view_voxel_size
        .is_some_and(|map_voxel_size| map_voxel_size.to_bits() == voxel_size.to_bits())
    {
        return Err(AccuracyError::VoxelSizeMismatch {
            requested: voxel_size,
            view: view_voxel_size,
        });
    }
    let v = f64::from(requested_voxel_size);
    let mut signed: Vec<f64> = Vec::new();
    signed
        .try_reserve_exact(region.len())
        .map_err(|_| AccuracyError::InvalidParams {
            what: "DEM evaluation result allocation failed",
        })?;
    let mut stale = 0_usize;
    let mut unobserved = 0_usize;
    for column in region.columns() {
        #[allow(clippy::cast_precision_loss)] // column indices ≪ 2^52
        let (x, y) = ((column.x as f64 + 0.5) * v, (column.y as f64 + 0.5) * v);
        match view.cell(column) {
            Some(DemCell::Observed { estimate, .. }) => {
                signed.push(f64::from(estimate.height) - scene.dem_height(x, y));
            }
            Some(DemCell::Stale { .. }) => stale += 1,
            Some(DemCell::Unobserved { .. }) | None => unobserved += 1,
            // `DemCell` is *not* `#[non_exhaustive]`, so the arms above
            // are exhaustive and this one is unreachable today — which is
            // why the `allow` is needed at all. Kept as defence against a
            // fourth variant, not because a wildcard is required.
            #[allow(unreachable_patterns)]
            Some(_) => unobserved += 1,
        }
    }
    let observed = signed.len();
    let errors = if observed == 0 {
        None
    } else {
        let rms_m = root_mean_square(&signed);
        let bias_m = finite_mean(&signed);
        let mut abs: Vec<f64> = Vec::new();
        abs.try_reserve_exact(signed.len())
            .map_err(|_| AccuracyError::InvalidParams {
                what: "DEM evaluation result allocation failed",
            })?;
        abs.extend(signed.iter().map(|e| e.abs()));
        abs.sort_unstable_by(f64::total_cmp);
        Some(ErrorStats {
            rms_m,
            bias_m,
            p50_m: nearest_rank(&abs, 0.50),
            p90_m: nearest_rank(&abs, 0.90),
            p99_m: nearest_rank(&abs, 0.99),
            max_m: abs[abs.len() - 1],
        })
    };
    Ok(DemAccuracy {
        observed,
        stale,
        unobserved,
        errors,
    })
}

/// The complete depth-evidence accuracy run: render exact nadir depth
/// maps of `scene` from every camera (ascending stamps,
/// `stamp_step_nanos` apart), fuse them, and extract the DEM classified
/// at the last observation's stamp.
///
/// # Errors
///
/// Any stage's error, propagated — see [`integrate_session`],
/// [`extract_dem`] and the generator docs.
#[allow(clippy::too_many_arguments)]
pub fn run_depth_session(
    scene: &impl AnalyticScene,
    cameras: &[NadirCamera],
    params: &SessionParams,
    max_range: f64,
    provider: auga_core::ProviderId,
    first_stamp_nanos: i64,
    stamp_step_nanos: i64,
    stale_after: Duration,
) -> Result<(SessionOutput, DemView), AccuracyError> {
    if stamp_step_nanos <= 0 {
        return Err(AccuracyError::InvalidParams {
            what: "stamp_step_nanos must be > 0",
        });
    }
    let sigma = crate::analytic::SigmaModel::truth()?;
    let source = SourceId::new(1);
    let mut observations = Vec::with_capacity(cameras.len());
    let mut stamp_nanos = first_stamp_nanos;
    let mut last_stamp_nanos = first_stamp_nanos;
    for (index, camera) in cameras.iter().enumerate() {
        let ctx = crate::analytic::EvidenceCtx {
            provider,
            stamp: Timestamp::from_nanos(stamp_nanos),
            frame: sigma.frame_uncertainty()?,
            sigma,
        };
        let intrinsics = camera.intrinsics()?;
        let view = camera.view(source)?;
        observations.push(crate::analytic::generate::depth_map(
            scene,
            &ctx,
            &intrinsics,
            &view,
            max_range,
        )?);
        last_stamp_nanos = stamp_nanos;
        if index + 1 < cameras.len() {
            stamp_nanos =
                stamp_nanos
                    .checked_add(stamp_step_nanos)
                    .ok_or(AccuracyError::InvalidParams {
                        what: "observation timestamps overflow i64",
                    })?;
        }
    }
    let output = integrate_session(params, &observations)?;
    let now_nanos = if cameras.is_empty() {
        first_stamp_nanos
            .checked_sub(stamp_step_nanos)
            .ok_or(AccuracyError::InvalidParams {
                what: "empty-session timestamp underflows i64",
            })?
    } else {
        last_stamp_nanos
    };
    let now = Timestamp::from_nanos(now_nanos);
    let view = extract_dem(&output.map, now, stale_after)?;
    Ok((output, view))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nadir_view_refuses_non_finite_translation() {
        let camera = NadirCamera {
            width: 1,
            height: 1,
            focal_px: 1.0,
            position: [0.0, f64::NAN, 1.0],
        };
        assert!(matches!(
            camera.view(SourceId::new(1)),
            Err(AccuracyError::Pose(
                auga_core::PoseBuildError::NonFiniteTranslation { axis: 1 }
            ))
        ));
    }

    #[test]
    fn eval_region_columns_are_centre_inclusive() {
        // [0, 0.1] at 10 mm: centres 0.005..0.095 → columns 0..=9.
        let r = EvalRegion::from_metres(0.0, 0.1, 0.0, 0.1, 0.01).expect("valid");
        assert_eq!(r.len(), 100);
        let first = r.columns().next().expect("non-empty");
        assert_eq!(first, DemColumn::new(0, 0));
    }

    #[test]
    fn eval_region_rejects_degenerate_input() {
        assert!(EvalRegion::from_metres(0.0, 1.0, 0.0, 1.0, 0.0).is_err());
        assert!(EvalRegion::from_metres(1.0, 0.0, 0.0, 1.0, 0.01).is_err());
        assert!(EvalRegion::from_metres(f64::NAN, 1.0, 0.0, 1.0, 0.01).is_err());
        // A sliver narrower than one voxel holds no centre.
        assert!(EvalRegion::from_metres(0.001, 0.002, 0.0, 1.0, 0.01).is_err());
    }

    #[test]
    fn eval_region_rejects_unrepresentable_indices() {
        assert!(EvalRegion::from_metres(f64::MAX, f64::MAX, 0.0, 1.0, f32::MIN_POSITIVE).is_err());
    }

    #[test]
    fn eval_region_rejects_indices_whose_centres_are_not_exact_f64() {
        // At this scale, the half-voxel centre is lost in f64 arithmetic.
        let bound = 9_007_199_254_740_992.0; // 2^53
        assert!(EvalRegion::from_metres(bound, bound, 0.5, 0.5, 1.0).is_err());
    }

    #[test]
    fn eval_region_rejects_area_overflow() {
        assert!(EvalRegion::from_metres(0.0, 4_294_967_296.0, 0.0, 4_294_967_296.0, 1.0).is_err());
    }

    #[test]
    fn eval_region_retains_the_voxel_size_used_to_make_indices() {
        let region = EvalRegion::from_metres(0.0, 0.1, 0.0, 0.1, 0.01).expect("valid");
        assert_eq!(region.voxel_size(), 0.01);
    }

    #[test]
    fn dem_evaluation_uses_the_region_voxel_size() {
        use crate::analytic::InclinedPlane;
        use auga_core::Timestamp;
        use auga_core::map::{BlockId, Map, MapParams, SDF_FIXED_ONE, Voxel, VoxelIndex};
        use auga_fusion::dem::{DemSigmaInputs, DemView, DemViewParams};

        let voxel_size = 0.1;
        let mut map = Map::new(MapParams {
            voxel_size,
            truncation_voxels: 1.0,
            block_capacity: 2,
            bounds: None,
        })
        .expect("valid map");
        let stamp = Timestamp::ORIGIN;
        let id = BlockId::new(0, 0, 0);
        let block = map.allocate(id, stamp).expect("block");
        for (z, sdf) in [(5_u8, SDF_FIXED_ONE), (4, -SDF_FIXED_ONE)] {
            block.set_voxel(
                VoxelIndex::new(0, 0, z).expect("voxel index"),
                Voxel {
                    sdf,
                    weight: 1,
                    sources: 1,
                    ..Voxel::default()
                },
            );
        }
        map.record_observation(id, stamp);
        let mut view = DemView::new(
            DemViewParams {
                stale_after: Duration::from_secs(1),
                sigma: DemSigmaInputs::new(0.0, 0.0, 0.0).expect("sigma"),
            },
            stamp,
        )
        .expect("view");
        view.rebuild(&map);
        let scene = InclinedPlane::new(1.0, 2.0, 1.0).expect("non-vacuous plane");
        let mismatched_region =
            EvalRegion::from_metres(0.0, 0.01, 0.0, 0.01, 0.01).expect("valid mismatched region");
        assert!(matches!(
            evaluate_dem(&view, &scene, &mismatched_region, 0.01),
            Err(AccuracyError::VoxelSizeMismatch {
                requested,
                view: Some(actual),
            }) if requested.to_bits() == 0.01_f32.to_bits()
                && actual.to_bits() == voxel_size.to_bits()
        ));
        let region = EvalRegion::from_metres(0.0, 0.1, 0.0, 0.1, voxel_size).expect("valid region");

        assert!(matches!(
            evaluate_dem(&view, &scene, &region, 0.01),
            Err(AccuracyError::VoxelSizeMismatch {
                requested,
                view: Some(actual),
            }) if requested.to_bits() == 0.01_f32.to_bits()
                && actual.to_bits() == voxel_size.to_bits()
        ));
        let matching =
            evaluate_dem(&view, &scene, &region, voxel_size).expect("evaluation succeeds");
        assert!(
            matching.observed > 0,
            "fixture must contain an observed cell"
        );
    }

    #[test]
    fn nearest_rank_is_the_documented_convention() {
        let sorted = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(nearest_rank(&sorted, 0.50), 2.0);
        assert_eq!(nearest_rank(&sorted, 0.90), 4.0);
        assert_eq!(nearest_rank(&sorted, 1.0), 4.0);
        assert_eq!(nearest_rank(&sorted, 0.01), 1.0);
    }

    #[test]
    fn finite_mean_scales_only_after_finite_sum_overflows() {
        let ordinary = [1e-3, -3e-3, 2e-3];
        let plain = ordinary.iter().sum::<f64>() / ordinary.len() as f64;
        assert_eq!(finite_mean(&ordinary), plain);

        let large = [f64::MAX, f64::MAX];
        assert!(large.iter().sum::<f64>().is_infinite());
        assert_eq!(finite_mean(&large), f64::MAX);
    }

    #[test]
    fn fractions_sum_to_one_and_empty_total_is_zero() {
        let a = DemAccuracy {
            observed: 3,
            stale: 1,
            unobserved: 4,
            errors: None,
        };
        let sum = a.observed_fraction().unwrap()
            + a.stale_fraction().unwrap()
            + a.unobserved_fraction().unwrap();
        assert!((sum - 1.0).abs() < 1e-12);
        let empty = DemAccuracy {
            observed: 0,
            stale: 0,
            unobserved: 0,
            errors: None,
        };
        assert_eq!(empty.observed_fraction(), Some(0.0));
    }

    #[test]
    fn dem_accuracy_reports_overflowing_counts_as_invalid() {
        let accuracy = DemAccuracy {
            observed: usize::MAX,
            stale: 1,
            unobserved: 0,
            errors: None,
        };
        assert_eq!(accuracy.total(), None);
        assert_eq!(accuracy.observed_fraction(), None);
        assert_eq!(accuracy.stale_fraction(), None);
        assert_eq!(accuracy.unobserved_fraction(), None);
        assert!(accuracy.to_string().contains("invalid DEM cell counts"));
    }

    #[test]
    fn dem_evaluation_reports_region_allocation_failure() {
        use crate::analytic::InclinedPlane;
        use auga_core::Timestamp;
        use auga_fusion::dem::{DemSigmaInputs, DemView, DemViewParams};

        let view = DemView::new(
            DemViewParams {
                stale_after: Duration::from_secs(1),
                sigma: DemSigmaInputs::new(0.0, 0.0, 0.0).expect("valid sigma"),
            },
            Timestamp::ORIGIN,
        )
        .expect("valid view");
        let scene = InclinedPlane::new(1.0, 2.0, 1.0).expect("valid plane");
        let region = EvalRegion::from_metres(0.0, 4_294_967_296.0, 0.0, 1_073_741_824.0, 1.0)
            .expect("representable region");

        let result = evaluate_dem(&view, &scene, &region, 1.0);
        assert!(result.is_err(), "large region allocation must be fallible");
    }

    #[test]
    fn depth_session_rejects_non_positive_step() {
        use crate::analytic::InclinedPlane;

        let scene = InclinedPlane::new(1.0, 0.0, 1.0).expect("valid plane");
        let params = SessionParams {
            voxel_size: 0.1,
            truncation_voxels: 1.0,
            block_capacity: 1024,
            w_max: 10,
            w_provider: 1,
            carve: false,
        };
        let camera = NadirCamera {
            width: 1,
            height: 1,
            focal_px: 1.0,
            position: [0.0, 0.0, 1.0],
        };
        for step in [0, -1] {
            let result = run_depth_session(
                &scene,
                &[camera],
                &params,
                2.0,
                auga_core::ProviderId::new(1),
                0,
                step,
                Duration::from_secs(1),
            );
            assert!(
                matches!(
                    &result,
                    Err(AccuracyError::InvalidParams {
                        what: "stamp_step_nanos must be > 0",
                    })
                ),
                "step {step} result: {result:?}"
            );
        }
    }

    #[test]
    fn depth_session_rejects_timestamp_step_overflow() {
        use crate::analytic::InclinedPlane;

        let scene = InclinedPlane::new(1.0, 0.0, 1.0).expect("valid plane");
        let params = SessionParams {
            voxel_size: 0.1,
            truncation_voxels: 1.0,
            block_capacity: 1024,
            w_max: 10,
            w_provider: 1,
            carve: false,
        };
        let camera = NadirCamera {
            width: 1,
            height: 1,
            focal_px: 1.0,
            position: [0.0, 0.0, 1.0],
        };
        let result = run_depth_session(
            &scene,
            &[camera, camera],
            &params,
            2.0,
            auga_core::ProviderId::new(1),
            i64::MAX,
            1,
            Duration::from_secs(1),
        );
        assert!(
            matches!(
                &result,
                Err(AccuracyError::InvalidParams {
                    what: "observation timestamps overflow i64",
                })
            ),
            "overflow result: {result:?}"
        );
    }

    #[test]
    fn finite_error_rms_does_not_overflow_while_squaring() {
        let errors = [1e200, 1e200];
        let before_fix = (errors.iter().map(|e| e * e).sum::<f64>() / 2.0).sqrt();
        assert!(before_fix.is_infinite(), "squaring finite errors overflows");
        assert_eq!(root_mean_square(&errors), 1e200);

        let ordinary = [1e-3, -3e-3, 2e-3];
        let old_rms = (ordinary.iter().map(|e| e * e).sum::<f64>() / 3.0).sqrt();
        assert_eq!(root_mean_square(&ordinary), old_rms);
    }
}
