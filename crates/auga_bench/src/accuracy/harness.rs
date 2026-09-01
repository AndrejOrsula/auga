//! The session runner and the DEM accuracy evaluation.
//!
//! One accuracy run is three explicit stages, each usable on its own (the
//! golden test composes them around hand-picked evidence):
//!
//! 1. **Evidence** — exact analytic observations from
//!    [`crate::analytic::generate`] (the harness's depth path renders
//!    nadir views with [`NadirCamera`]);
//!
//! - RMS/percentiles are computed over **`Observed` cells only** — a gap
//!   has no height to score — but the `Unobserved` and `Stale` counts and
//!   fractions of the evaluated region are ALWAYS carried in the same
//!   [`DemAccuracy`] and printed by its `Display`; no consumer can read
//!   the error numbers without seeing the gaps.
//! - A region with zero `Observed` cells yields `errors: None`, never a
//!   fabricated statistic and never `NaN`.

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
/// The rotation is the **exact rational quaternion** `(w, x, y, z) =
/// (0, 1, 0, 0)` — π about the x axis — deliberately not
/// [`Rotation::from_axis_angle`], whose `sin`/`cos` last-ulp behaviour is
/// a libm property the tier-1 golden must not depend on.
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
    /// rather than unwrapped.
    pub fn view(&self, source: SourceId) -> Result<Pose<Sensor, World>, AccuracyError> {
        let rot = Rotation::from_quaternion(0.0, 1.0, 0.0, 0.0)?;
        Ok(Pose::from_parts(source, (), self.position, rot))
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
    /// Field-wise sum of every observation's [`IntegrateStats`].
    pub stats: IntegrateStats,
    /// Number of observations integrated.
    pub observations: usize,
}

/// Field-wise accumulation of per-observation counters.
fn add_stats(total: &mut IntegrateStats, s: &IntegrateStats) {
    total.fused_updates += s.fused_updates;
    total.updated_blocks += s.updated_blocks;
    total.skipped_invalid += s.skipped_invalid;
    total.skipped_degenerate += s.skipped_degenerate;
    total.rejected_stale_blocks += s.rejected_stale_blocks;
    total.faded_out_blocks += s.faded_out_blocks;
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
        add_stats(&mut stats, &s);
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
}

impl EvalRegion {
    /// The columns of `[x_min, x_max] × [y_min, y_max]` (metres) at voxel
    /// size `voxel_size`.
    ///
    /// # Errors
    ///
    /// [`AccuracyError::InvalidParams`] on non-finite bounds, `min > max`,
    /// a non-positive voxel size, or an empty column set.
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
        let lo = |min: f64| -> i64 {
            // First column whose centre (g + 0.5)·v >= min.
            #[allow(clippy::cast_possible_truncation)] // scene-scale metres / voxel
            {
                (min / v - 0.5).ceil() as i64
            }
        };
        let hi = |max: f64| -> i64 {
            // Last column whose centre (g + 0.5)·v <= max.
            #[allow(clippy::cast_possible_truncation)] // scene-scale metres / voxel
            {
                (max / v - 0.5).floor() as i64
            }
        };
        let region = Self {
            x_lo: lo(x_min),
            x_hi: hi(x_max),
            y_lo: lo(y_min),
            y_hi: hi(y_max),
        };
        if region.x_lo > region.x_hi || region.y_lo > region.y_hi {
            return Err(AccuracyError::InvalidParams {
                what: "region contains no column centre",
            });
        }
        Ok(region)
    }

    /// Number of columns in the region.
    #[must_use]
    pub fn len(&self) -> usize {
        let nx = (self.x_hi - self.x_lo + 1).unsigned_abs() as usize;
        let ny = (self.y_hi - self.y_lo + 1).unsigned_abs() as usize;
        nx * ny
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
    /// `observed == 0` — never a fabricated number.
    pub errors: Option<ErrorStats>,
}

impl DemAccuracy {
    /// Total evaluated cells.
    #[must_use]
    pub const fn total(&self) -> usize {
        self.observed + self.stale + self.unobserved
    }

    /// `Observed` fraction of the evaluated region.
    #[must_use]
    pub fn observed_fraction(&self) -> f64 {
        fraction(self.observed, self.total())
    }

    /// `Stale` fraction of the evaluated region.
    #[must_use]
    pub fn stale_fraction(&self) -> f64 {
        fraction(self.stale, self.total())
    }

    /// `Unobserved` fraction of the evaluated region.
    #[must_use]
    pub fn unobserved_fraction(&self) -> f64 {
        fraction(self.unobserved, self.total())
    }
}

/// `part / total`, with `0/0 → 0.0`.
///
/// `pub(super)` so [`crate::accuracy::gt_points`] reports its
/// point-population fractions through this one definition: the two
/// harnesses have different populations, and the *convention* for turning a
/// count into a fraction is deliberately not one of the differences.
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
        write!(
            f,
            "cell states (gaps never silently excluded): Observed {} ({:.2}%), Stale {} \
             ({:.2}%), Unobserved {} ({:.2}%) of {} evaluated cells",
            self.observed,
            self.observed_fraction() * 100.0,
            self.stale,
            self.stale_fraction() * 100.0,
            self.unobserved,
            self.unobserved_fraction() * 100.0,
            self.total(),
        )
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

//DEM classification rejects heights that cannot be represented as finite f32
//values before they enter accuracy statistics.
#[must_use]
pub fn evaluate_dem(
    view: &DemView,
    scene: &impl AnalyticScene,
    region: &EvalRegion,
    voxel_size: f32,
) -> DemAccuracy {
    let v = f64::from(voxel_size);
    let mut signed: Vec<f64> = Vec::with_capacity(region.len());
    let mut stale = 0_usize;
    let mut unobserved = 0_usize;
    for column in region.columns() {
        #[allow(clippy::cast_precision_loss)] // column indices ≪ 2^52
        let (x, y) = ((column.x as f64 + 0.5) * v, (column.y as f64 + 0.5) * v);
        match view.cell(column) {
            Some(DemCell::Observed { estimate, .. }) => {
                // Unchecked on purpose, not by omission: `classify` is the
                // whole writer set of this height and it validates — see
                // this function's doc for why a guard here would be dead
                // code and why the open inlet is `scene.dem_height`.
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
        #[allow(clippy::cast_precision_loss)] // cell counts ≪ 2^52
        let n = observed as f64;
        let rms_m = (signed.iter().map(|e| e * e).sum::<f64>() / n).sqrt();
        let bias_m = signed.iter().sum::<f64>() / n;
        let mut abs: Vec<f64> = signed.iter().map(|e| e.abs()).collect();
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
    DemAccuracy {
        observed,
        stale,
        unobserved,
        errors,
    }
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
    let sigma = crate::analytic::SigmaModel::truth()?;
    let source = SourceId::new(1);
    let mut observations = Vec::with_capacity(cameras.len());
    let mut stamp_nanos = first_stamp_nanos;
    for camera in cameras {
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
        stamp_nanos += stamp_step_nanos;
    }
    let output = integrate_session(params, &observations)?;
    let now = Timestamp::from_nanos(stamp_nanos - stamp_step_nanos);
    let view = extract_dem(&output.map, now, stale_after)?;
    Ok((output, view))
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn nearest_rank_is_the_documented_convention() {
        let sorted = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(nearest_rank(&sorted, 0.50), 2.0);
        assert_eq!(nearest_rank(&sorted, 0.90), 4.0);
        assert_eq!(nearest_rank(&sorted, 1.0), 4.0);
        assert_eq!(nearest_rank(&sorted, 0.01), 1.0);
    }

    #[test]
    fn fractions_sum_to_one_and_empty_total_is_zero() {
        let a = DemAccuracy {
            observed: 3,
            stale: 1,
            unobserved: 4,
            errors: None,
        };
        let sum = a.observed_fraction() + a.stale_fraction() + a.unobserved_fraction();
        assert!((sum - 1.0).abs() < 1e-12);
        let empty = DemAccuracy {
            observed: 0,
            stale: 0,
            unobserved: 0,
            errors: None,
        };
        assert_eq!(empty.observed_fraction(), 0.0);
    }
}
