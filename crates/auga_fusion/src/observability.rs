//! DEM observability from resolved scene-camera samples.
//!
//! The map reports which caller-qualified scene sources observe each
//! measured DEM cell, their incidence, and the fraction of supplied samples
//! in which each cell is visible. This module computes the observability map;
//! health products and sinks require core `Product` variants not yet available.
//!
//! A sample is a source frame at its acquisition instant. Its
//! [`ResolvedView`] already contains the sensor pose resolved at that instant
//! by `sensor_pose_at`; this module never queries or caches a pose. A DEM
//! surface comes only from `Observed` or `Stale` measurements. The
//! camera convention is positive `z` forward, as in the geometry convention. A blocked ray takes precedence over an unknown ray. Exclusion
//! volumes and uncovered body windows are the zero-length dynamics-policy
//! result associated with that sample instant.
//!
//! The map preserves DEM cell order, rows are ordered by `SourceId`, and
//! each source's sample order is the caller's order. Inputs and traversal
//! sizes have explicit caps; allocation failures and invalid coordinates are
//! typed errors.

use auga_core::{DemColumn, DemProduct, ExclusionVolume, Intrinsics, ResolvedView, SourceId};

use crate::dynamics::HullMask;

const MAX_EVALUATION_LIMIT: usize = 1_000_000;
const MAX_EVALUATION_WORK: usize = 50_000_000;

/// One sample of one source at its acquisition instant.
#[derive(Debug, Clone)]
pub struct Sample<'a> {
    /// The view resolved at this sample's acquisition instant.
    pub view: ResolvedView,
    /// Time-indexed exclusions and body placements not covered by dynamics.
    pub occluders: SampleOccluders<'a>,
}

/// Dynamics evidence attached to a sample instant.
#[derive(Debug, Clone, Default)]
pub struct SampleOccluders<'a> {
    /// Exclusion volumes emitted by dynamics policy.
    pub exclusions: Vec<ExclusionVolume>,
    /// Bodies whose placement was uncovered at this sample instant.
    pub uncovered_bodies: Vec<auga_core::BodyId>,
    /// Borrowed policy result, when using the source dynamics product.
    dynamics: Option<&'a HullMask>,
}

impl<'a> From<&'a HullMask> for SampleOccluders<'a> {
    fn from(mask: &'a HullMask) -> Self {
        Self {
            exclusions: Vec::new(),
            uncovered_bodies: Vec::new(),
            dynamics: Some(mask),
        }
    }
}

impl SampleOccluders<'_> {
    fn exclusions(
        &self,
        stamp: auga_core::Timestamp,
    ) -> impl Iterator<Item = ExclusionVolume> + '_ {
        self.exclusions.iter().copied().chain(
            self.dynamics
                .into_iter()
                .flat_map(|mask| mask.exclusions().iter().map(|item| item.volume))
                .filter(move |volume| stamp >= volume.from && stamp <= volume.until),
        )
    }

    /// Items one visibility test may scan: caller exclusions plus the
    /// policy mask's exclusions and uncovered windows. `None` on overflow.
    fn scan_items(&self) -> Option<usize> {
        let (mask_exclusions, mask_windows) = self.dynamics.map_or((0, 0), |mask| {
            (mask.exclusions().len(), mask.uncovered().len())
        });
        self.exclusions
            .len()
            .checked_add(mask_exclusions)?
            .checked_add(mask_windows)
    }

    fn has_uncovered_body(&self, stamp: auga_core::Timestamp) -> bool {
        !self.uncovered_bodies.is_empty()
            || self.dynamics.is_some_and(|mask| {
                mask.uncovered()
                    .iter()
                    .any(|window| stamp >= window.from && stamp <= window.until)
            })
    }
}

/// A source and its acquisition-ordered samples.
#[derive(Debug, Clone)]
pub struct SourceSamples<'a> {
    /// Stable source identity.
    pub source: SourceId,
    /// Calibrated pinhole intrinsics for this source.
    pub intrinsics: Intrinsics,
    /// Samples in caller-provided acquisition order.
    pub samples: Vec<Sample<'a>>,
}

/// Evaluation limits and the DEM column pitch in metres.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObservabilityParams {
    voxel_size_m: f64,
    max_cells: usize,
    max_sources: usize,
    max_samples: usize,
    max_ray_steps: usize,
}

impl ObservabilityParams {
    /// Creates bounded evaluation parameters.
    ///
    /// `voxel_size_m` is the horizontal pitch of the DEM's global voxel
    /// lattice. Limits bound output allocation and worst-case ray traversal.
    ///
    /// # Errors
    ///
    /// Returns [`ObservabilityError::InvalidParams`] for non-positive or
    /// non-finite pitch, or a zero limit.
    pub fn new(
        voxel_size_m: f64,
        max_cells: usize,
        max_sources: usize,
        max_samples: usize,
        max_ray_steps: usize,
    ) -> Result<Self, ObservabilityError> {
        if !(voxel_size_m.is_finite() && voxel_size_m > 0.0)
            || max_cells == 0
            || max_sources == 0
            || max_samples == 0
            || max_ray_steps == 0
            || max_cells > MAX_EVALUATION_LIMIT
            || max_sources > MAX_EVALUATION_LIMIT
            || max_samples > MAX_EVALUATION_LIMIT
            || max_ray_steps > MAX_EVALUATION_LIMIT
        {
            return Err(ObservabilityError::InvalidParams);
        }
        Ok(Self {
            voxel_size_m,
            max_cells,
            max_sources,
            max_samples,
            max_ray_steps,
        })
    }
}

/// Per-source observability counts for one measured surface.
#[derive(Debug, Clone, PartialEq)]
pub struct SourceObservability {
    /// Source identity; rows are sorted by this value.
    pub source: SourceId,
    /// Whether the caller declared this source qualified.
    pub qualified: bool,
    /// Supplied samples for this source.
    pub samples: u64,
    /// Samples in which this cell was visible.
    pub visible: u64,
    /// Samples whose ray coverage was unknown and not blocked.
    pub unknown: u64,
    /// `visible / samples`, including unknown samples in the denominator.
    /// `None` when there were no samples.
    pub visible_fraction: Option<f64>,
    /// Minimum incidence among visible samples with a derived normal.
    pub incidence_min_rad: Option<f64>,
    /// Mean incidence among visible samples with a derived normal.
    pub incidence_mean_rad: Option<f64>,
    /// Visible samples for which no normal could be derived.
    pub visible_without_normal: u64,
}

/// Observability result in stable DEM order.
#[derive(Debug, Clone, PartialEq)]
pub struct ObservabilityMap {
    /// One result per DEM column, preserving product order.
    pub cells: Vec<ObservabilityCell>,
}

/// Result for one DEM column.
#[derive(Debug, Clone, PartialEq)]
pub enum ObservabilityCell {
    /// The DEM has no measured surface in this column.
    NoSurface {
        /// DEM column identity.
        column: DemColumn,
    },
    /// The column has an `Observed` or `Stale` measured surface.
    Surface {
        /// DEM column identity.
        column: DemColumn,
        /// Qualified sources with at least one visible sample.
        qualified_sensor_count: u32,
        /// Source rows sorted by `SourceId`, including nonqualified sources.
        per_source: Vec<SourceObservability>,
    },
}

/// Why observability evaluation refused its inputs or bounded work.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ObservabilityError {
    /// Evaluation limits or DEM pitch are invalid.
    #[error("observability parameters must have finite positive pitch and nonzero limits")]
    InvalidParams,
    /// A supplied collection exceeds its configured limit.
    #[error("observability input exceeds configured {what} limit {limit}")]
    LimitExceeded {
        /// Collection or traversal that exceeded its cap.
        what: &'static str,
        /// Configured limit.
        limit: usize,
    },
    /// A source was listed more than once.
    #[error("source {source_id:?} occurs more than once")]
    DuplicateSource {
        /// Repeated source identity.
        source_id: SourceId,
    },
    /// A resolved view belongs to another source or uses different intrinsics.
    #[error("sample view does not match source {source_id:?} or its intrinsics")]
    MismatchedView {
        /// Expected source identity.
        source_id: SourceId,
    },
    /// Input or an intermediate calculation is not representable as finite f64.
    #[error("non-finite observability geometry")]
    NonFiniteGeometry,
    /// A required allocation failed.
    #[error("could not reserve observability output memory")]
    Allocation,
}

/// Evaluates each measured DEM surface against the supplied resolved views.
///
/// `qualified` is caller policy, not computed here. Every supplied source is
/// included in result rows, even when it is not qualified. `Observed` and
/// `Stale` cells carry their measured heights; `Unobserved` cells produce
/// `NoSurface`.
///
/// A ray uses a 2-D Amanatides–Woo traversal over the DEM column lattice.
/// Within each traversed column, a measured height blocks only when it is
/// above the ray's maximum height across that column. Missing measured
/// columns are unknown. Leaving the DEM's rectangular extent while below its
/// highest measured height is also unknown. A block wins over any unknown
/// condition on the ray.
pub fn evaluate(
    dem: &DemProduct,
    sources: &[SourceSamples<'_>],
    qualified: &[SourceId],
    params: &ObservabilityParams,
) -> Result<ObservabilityMap, ObservabilityError> {
    if dem.len() > params.max_cells {
        return Err(ObservabilityError::LimitExceeded {
            what: "cells",
            limit: params.max_cells,
        });
    }
    if sources.len() > params.max_sources {
        return Err(ObservabilityError::LimitExceeded {
            what: "sources",
            limit: params.max_sources,
        });
    }
    let mut total_samples = 0_usize;
    for source in sources {
        total_samples = total_samples.checked_add(source.samples.len()).ok_or(
            ObservabilityError::LimitExceeded {
                what: "samples",
                limit: params.max_samples,
            },
        )?;
    }
    if total_samples > params.max_samples {
        return Err(ObservabilityError::LimitExceeded {
            what: "samples",
            limit: params.max_samples,
        });
    }
    if qualified.len() > params.max_sources {
        return Err(ObservabilityError::LimitExceeded {
            what: "qualified sources",
            limit: params.max_sources,
        });
    }
    let estimated_work = dem
        .len()
        .checked_mul(total_samples.saturating_add(sources.len()))
        .ok_or(ObservabilityError::LimitExceeded {
            what: "evaluation work",
            limit: MAX_EVALUATION_WORK,
        })?;
    if estimated_work > MAX_EVALUATION_WORK {
        return Err(ObservabilityError::LimitExceeded {
            what: "evaluation work",
            limit: MAX_EVALUATION_WORK,
        });
    }
    // Each cell × sample visibility test also scans that sample's occluders
    // (caller exclusions, mask exclusions and uncovered windows), so their
    // total counts toward the same evaluation-work bound.
    let occluder_work_limit = ObservabilityError::LimitExceeded {
        what: "occluder scan work",
        limit: MAX_EVALUATION_WORK,
    };
    let mut occluder_items = 0_usize;
    for sample in sources.iter().flat_map(|source| source.samples.iter()) {
        occluder_items = sample
            .occluders
            .scan_items()
            .and_then(|items| occluder_items.checked_add(items))
            .ok_or(occluder_work_limit.clone())?;
    }
    let occluder_work = dem
        .len()
        .checked_mul(occluder_items)
        .ok_or(occluder_work_limit.clone())?;
    if occluder_work > MAX_EVALUATION_WORK {
        return Err(occluder_work_limit);
    }
    let estimated_ray_work = estimated_work.checked_mul(params.max_ray_steps).ok_or(
        ObservabilityError::LimitExceeded {
            what: "ray traversal work",
            limit: MAX_EVALUATION_WORK,
        },
    )?;
    if estimated_ray_work > MAX_EVALUATION_WORK {
        return Err(ObservabilityError::LimitExceeded {
            what: "ray traversal work",
            limit: MAX_EVALUATION_WORK,
        });
    }

    let mut ordered: Vec<&SourceSamples<'_>> = Vec::new();
    ordered
        .try_reserve(sources.len())
        .map_err(|_| ObservabilityError::Allocation)?;
    ordered.extend(sources.iter());
    ordered.sort_unstable_by_key(|source| source.source);
    for pair in ordered.windows(2) {
        if let [a, b] = pair
            && a.source == b.source
        {
            return Err(ObservabilityError::DuplicateSource {
                source_id: a.source,
            });
        }
    }
    let mut qualified_ordered = Vec::new();
    qualified_ordered
        .try_reserve(qualified.len())
        .map_err(|_| ObservabilityError::Allocation)?;
    qualified_ordered.extend_from_slice(qualified);
    qualified_ordered.sort_unstable();
    qualified_ordered.dedup();
    for source in &ordered {
        for sample in &source.samples {
            if sample.occluders.exclusions.len() > params.max_samples
                || sample.occluders.dynamics.is_some_and(|mask| {
                    mask.exclusions().len() > params.max_samples
                        || mask.uncovered().len() > params.max_samples
                })
                || sample.occluders.uncovered_bodies.len() > params.max_samples
            {
                return Err(ObservabilityError::LimitExceeded {
                    what: "sample occluders",
                    limit: params.max_samples,
                });
            }
            if sample.view.source != source.source
                || sample.view.intrinsics != Some(source.intrinsics)
                || !finite_pose(&sample.view)
            {
                return Err(ObservabilityError::MismatchedView {
                    source_id: source.source,
                });
            }
        }
    }

    let mut cells = Vec::new();
    cells
        .try_reserve(dem.len())
        .map_err(|_| ObservabilityError::Allocation)?;
    let bounds = dem_bounds(dem, params.voxel_size_m)?;
    for (column, cell) in dem.cells() {
        let Some(surface) = cell.estimate() else {
            cells.push(ObservabilityCell::NoSurface { column: *column });
            continue;
        };
        let target = column_point(*column, f64::from(surface.height), params.voxel_size_m)?;
        let normal = derive_normal(dem, *column, params.voxel_size_m)?;
        let mut per_source = Vec::new();
        per_source
            .try_reserve(ordered.len())
            .map_err(|_| ObservabilityError::Allocation)?;
        let mut qualified_sensor_count = 0_u32;
        for source in &ordered {
            let qualified_source = qualified_ordered.binary_search(&source.source).is_ok();
            let mut row = SourceObservability {
                source: source.source,
                qualified: qualified_source,
                samples: u64::try_from(source.samples.len())
                    .map_err(|_| ObservabilityError::NonFiniteGeometry)?,
                visible: 0,
                unknown: 0,
                visible_fraction: None,
                incidence_min_rad: None,
                incidence_mean_rad: None,
                visible_without_normal: 0,
            };
            let mut incidence_sum = 0.0;
            let mut incidence_count = 0_u64;
            for sample in &source.samples {
                match sample_visibility(dem, *column, target, normal, sample, bounds, params)? {
                    Visibility::Visible(incidence) => {
                        row.visible = row
                            .visible
                            .checked_add(1)
                            .ok_or(ObservabilityError::NonFiniteGeometry)?;
                        if let Some(angle) = incidence {
                            row.incidence_min_rad =
                                Some(row.incidence_min_rad.map_or(angle, |old| old.min(angle)));
                            incidence_sum += angle;
                            incidence_count = incidence_count
                                .checked_add(1)
                                .ok_or(ObservabilityError::NonFiniteGeometry)?;
                        } else {
                            row.visible_without_normal = row
                                .visible_without_normal
                                .checked_add(1)
                                .ok_or(ObservabilityError::NonFiniteGeometry)?;
                        }
                    }
                    Visibility::Unknown => {
                        row.unknown = row
                            .unknown
                            .checked_add(1)
                            .ok_or(ObservabilityError::NonFiniteGeometry)?;
                    }
                    Visibility::Blocked | Visibility::OutsideImage | Visibility::Behind => {}
                }
            }
            row.visible_fraction =
                (row.samples > 0).then(|| row.visible as f64 / row.samples as f64);
            if incidence_count > 0 {
                row.incidence_mean_rad = Some(incidence_sum / incidence_count as f64);
            }
            if qualified_source && row.visible > 0 {
                qualified_sensor_count = qualified_sensor_count.checked_add(1).ok_or(
                    ObservabilityError::LimitExceeded {
                        what: "qualified source count",
                        limit: params.max_sources,
                    },
                )?;
            }
            per_source.push(row);
        }
        cells.push(ObservabilityCell::Surface {
            column: *column,
            qualified_sensor_count,
            per_source,
        });
    }
    Ok(ObservabilityMap { cells })
}

#[derive(Clone, Copy)]
struct Bounds {
    min_x: i64,
    max_x: i64,
    min_y: i64,
    max_y: i64,
    max_height: f64,
}

fn dem_bounds(dem: &DemProduct, pitch: f64) -> Result<Option<Bounds>, ObservabilityError> {
    let Some((first, _)) = dem.cells().first() else {
        return Ok(None);
    };
    let mut bounds = Bounds {
        min_x: first.x,
        max_x: first.x,
        min_y: first.y,
        max_y: first.y,
        max_height: f64::NEG_INFINITY,
    };
    for (column, cell) in dem.cells() {
        bounds.min_x = bounds.min_x.min(column.x);
        bounds.max_x = bounds.max_x.max(column.x);
        bounds.min_y = bounds.min_y.min(column.y);
        bounds.max_y = bounds.max_y.max(column.y);
        if let Some(estimate) = cell.estimate() {
            bounds.max_height = bounds.max_height.max(f64::from(estimate.height));
        }
    }
    if bounds.max_height == f64::NEG_INFINITY {
        // No measured cell: every cell is `NoSurface` and no ray is traced.
        return Ok(None);
    }
    let x0 = (checked_i64_f64(bounds.min_x)? + 0.5) * pitch;
    let x1 = (checked_i64_f64(bounds.max_x)? + 0.5) * pitch;
    let y0 = (checked_i64_f64(bounds.min_y)? + 0.5) * pitch;
    let y1 = (checked_i64_f64(bounds.max_y)? + 0.5) * pitch;
    if ![x0, x1, y0, y1, bounds.max_height]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err(ObservabilityError::NonFiniteGeometry);
    }
    Ok(Some(bounds))
}

fn column_point(column: DemColumn, z: f64, pitch: f64) -> Result<[f64; 3], ObservabilityError> {
    let point = [
        (checked_i64_f64(column.x)? + 0.5) * pitch,
        (checked_i64_f64(column.y)? + 0.5) * pitch,
        z,
    ];
    point
        .iter()
        .all(|v| v.is_finite())
        .then_some(point)
        .ok_or(ObservabilityError::NonFiniteGeometry)
}

fn finite_pose(view: &ResolvedView) -> bool {
    view.view.translation().iter().all(|v| v.is_finite())
        && view
            .view
            .rotation()
            .quaternion()
            .iter()
            .all(|v| v.is_finite())
}

fn checked_i64_f64(value: i64) -> Result<f64, ObservabilityError> {
    // Beyond 2^53, f64 cannot distinguish adjacent integer lattice cells.
    const EXACT_LIMIT: i64 = 9_007_199_254_740_992;
    if !(-EXACT_LIMIT..=EXACT_LIMIT).contains(&value) {
        return Err(ObservabilityError::NonFiniteGeometry);
    }
    Ok(value as f64)
}

/// Central-difference normal of a measured cell.
///
/// `Ok(None)` only when a neighbour is outside the grid or has no surface. The normal is `(-Δhₓ, -Δh_y, 2·pitch)` normalised, which is the
/// gradient form `(-∂h/∂x, -∂h/∂y, 1)` scaled by `2·pitch`, so no division by
/// the pitch can overflow; any remaining non-finite or degenerate result is a
/// typed error, never a missing normal.
fn derive_normal(
    dem: &DemProduct,
    column: DemColumn,
    pitch: f64,
) -> Result<Option<[f64; 3]>, ObservabilityError> {
    let height = |x: Option<i64>, y: Option<i64>| {
        dem.get(DemColumn::new(x?, y?))?
            .estimate()
            .map(|e| f64::from(e.height))
    };
    let (x, y) = (column.x, column.y);
    let neighbours = (
        height(x.checked_add(1), Some(y)),
        height(x.checked_sub(1), Some(y)),
        height(Some(x), y.checked_add(1)),
        height(Some(x), y.checked_sub(1)),
    );
    let (Some(east), Some(west), Some(north), Some(south)) = neighbours else {
        return Ok(None);
    };
    let unnormalised = [-(east - west), -(north - south), 2.0 * pitch];
    let length = crate::detmath::norm3(unnormalised[0], unnormalised[1], unnormalised[2]);
    let normal = unnormalised.map(|v| v / length);
    if !length.is_finite() || length == 0.0 || normal.iter().any(|v| !v.is_finite()) {
        return Err(ObservabilityError::NonFiniteGeometry);
    }
    Ok(Some(normal))
}

enum Visibility {
    Visible(Option<f64>),
    Unknown,
    Blocked,
    OutsideImage,
    Behind,
}

fn sample_visibility(
    dem: &DemProduct,
    target_column: DemColumn,
    target: [f64; 3],
    normal: Option<[f64; 3]>,
    sample: &Sample,
    bounds: Option<Bounds>,
    params: &ObservabilityParams,
) -> Result<Visibility, ObservabilityError> {
    let sensor_from_world = sample.view.view.inverse();
    let local = sensor_from_world.transform_point(target);
    if !local.iter().all(|v| v.is_finite()) {
        return Err(ObservabilityError::NonFiniteGeometry);
    }
    if local[2] <= 0.0 {
        return Ok(Visibility::Behind);
    }
    let u = sample
        .view
        .intrinsics
        .map(|i| i.fx() * local[0] / local[2] + i.cx());
    let v = sample
        .view
        .intrinsics
        .map(|i| i.fy() * local[1] / local[2] + i.cy());
    let (Some(u), Some(v)) = (u, v) else {
        return Err(ObservabilityError::MismatchedView {
            source_id: sample.view.source,
        });
    };
    let intr = sample
        .view
        .intrinsics
        .ok_or(ObservabilityError::MismatchedView {
            source_id: sample.view.source,
        })?;
    if !(u.is_finite() && v.is_finite()) {
        return Err(ObservabilityError::NonFiniteGeometry);
    }
    if !(u >= 0.0 && u < f64::from(intr.width()) && v >= 0.0 && v < f64::from(intr.height())) {
        return Ok(Visibility::OutsideImage);
    }
    let camera = sample.view.view.translation();
    let toward_camera = [
        camera[0] - target[0],
        camera[1] - target[1],
        camera[2] - target[2],
    ];
    let toward_length = crate::detmath::norm3(toward_camera[0], toward_camera[1], toward_camera[2]);
    if !toward_length.is_finite() || toward_length == 0.0 {
        return Err(ObservabilityError::NonFiniteGeometry);
    }
    let incidence = if let Some(n) = normal {
        let dot = n[0] * toward_camera[0] / toward_length
            + n[1] * toward_camera[1] / toward_length
            + n[2] * toward_camera[2] / toward_length;
        if !dot.is_finite() {
            return Err(ObservabilityError::NonFiniteGeometry);
        }
        if dot <= 0.0 {
            return Ok(Visibility::OutsideImage);
        }
        Some(libm::acos(dot.clamp(-1.0, 1.0)))
    } else {
        None
    };

    let mut blocked = false;
    let mut unknown = false;
    let stamp = sample.view.stamp;
    for exclusion in sample.occluders.exclusions(sample.view.stamp) {
        if stamp >= exclusion.from
            && stamp <= exclusion.until
            && segment_intersects_aabb(
                camera,
                target,
                exclusion.volume.min(),
                exclusion.volume.max(),
            )?
        {
            blocked = true;
            break;
        }
    }
    if !blocked {
        unknown |= sample.occluders.has_uncovered_body(stamp);
        match traverse_columns(dem, camera, target, target_column, bounds, params)? {
            RayState::Blocked => blocked = true,
            RayState::Unknown => unknown = true,
            RayState::Clear => {}
        }
    }
    if blocked {
        Ok(Visibility::Blocked)
    } else if unknown {
        Ok(Visibility::Unknown)
    } else {
        Ok(Visibility::Visible(incidence))
    }
}

enum RayState {
    Clear,
    Unknown,
    Blocked,
}

fn traverse_columns(
    dem: &DemProduct,
    camera: [f64; 3],
    target: [f64; 3],
    target_column: DemColumn,
    bounds: Option<Bounds>,
    params: &ObservabilityParams,
) -> Result<RayState, ObservabilityError> {
    let Some(bounds) = bounds else {
        return Ok(RayState::Unknown);
    };
    let dx = target[0] - camera[0];
    let dy = target[1] - camera[1];
    if !(dx.is_finite() && dy.is_finite()) {
        return Err(ObservabilityError::NonFiniteGeometry);
    }
    let mut x = floor_i64(camera[0] / params.voxel_size_m)?;
    let mut y = floor_i64(camera[1] / params.voxel_size_m)?;
    let step_x = if dx > 0.0 {
        1_i64
    } else if dx < 0.0 {
        -1
    } else {
        0
    };
    let step_y = if dy > 0.0 {
        1_i64
    } else if dy < 0.0 {
        -1
    } else {
        0
    };
    let delta_x = if step_x == 0 {
        f64::INFINITY
    } else {
        params.voxel_size_m / dx.abs()
    };
    let delta_y = if step_y == 0 {
        f64::INFINITY
    } else {
        params.voxel_size_m / dy.abs()
    };
    let mut t_max_x = if step_x > 0 {
        ((checked_i64_f64(
            x.checked_add(1)
                .ok_or(ObservabilityError::NonFiniteGeometry)?,
        )? * params.voxel_size_m)
            - camera[0])
            / dx
    } else if step_x < 0 {
        ((checked_i64_f64(x)? * params.voxel_size_m) - camera[0]) / dx
    } else {
        f64::INFINITY
    };
    let mut t_max_y = if step_y > 0 {
        ((checked_i64_f64(
            y.checked_add(1)
                .ok_or(ObservabilityError::NonFiniteGeometry)?,
        )? * params.voxel_size_m)
            - camera[1])
            / dy
    } else if step_y < 0 {
        ((checked_i64_f64(y)? * params.voxel_size_m) - camera[1]) / dy
    } else {
        f64::INFINITY
    };
    let mut unknown = false;
    let mut t_enter = 0.0;
    for _ in 0..params.max_ray_steps {
        if x == target_column.x && y == target_column.y {
            break;
        }
        let t_exit = t_max_x.min(t_max_y).min(1.0).max(t_enter);
        let z0 = camera[2] + (target[2] - camera[2]) * t_enter;
        let z1 = camera[2] + (target[2] - camera[2]) * t_exit;
        let ray_max_height = z0.max(z1);
        let ray_min_height = z0.min(z1);
        if x < bounds.min_x || x > bounds.max_x || y < bounds.min_y || y > bounds.max_y {
            if ray_min_height < bounds.max_height {
                unknown = true;
            }
        } else {
            let column = DemColumn::new(x, y);
            if let Some(cell) = dem.get(column) {
                if let Some(surface) = cell.estimate() {
                    if f64::from(surface.height) > ray_max_height {
                        return Ok(RayState::Blocked);
                    }
                } else {
                    unknown = true;
                }
            } else {
                unknown = true;
            }
        }
        if t_exit >= 1.0 {
            break;
        }
        let cross_x = t_max_x <= t_max_y;
        let cross_y = t_max_y <= t_max_x;
        if cross_x {
            x = x
                .checked_add(step_x)
                .ok_or(ObservabilityError::NonFiniteGeometry)?;
            t_max_x += delta_x;
        }
        if cross_y {
            y = y
                .checked_add(step_y)
                .ok_or(ObservabilityError::NonFiniteGeometry)?;
            t_max_y += delta_y;
        }
        t_enter = t_exit;
    }
    if x != target_column.x || y != target_column.y {
        return Err(ObservabilityError::LimitExceeded {
            what: "ray steps",
            limit: params.max_ray_steps,
        });
    }
    Ok(if unknown {
        RayState::Unknown
    } else {
        RayState::Clear
    })
}

fn floor_i64(v: f64) -> Result<i64, ObservabilityError> {
    if !v.is_finite() {
        return Err(ObservabilityError::NonFiniteGeometry);
    }
    let f = v.floor();
    if f < i64::MIN as f64 || f >= i64::MAX as f64 {
        return Err(ObservabilityError::NonFiniteGeometry);
    }
    i64::try_from(f as i128).map_err(|_| ObservabilityError::NonFiniteGeometry)
}

fn segment_intersects_aabb(
    a: [f64; 3],
    b: [f64; 3],
    min: [f32; 3],
    max: [f32; 3],
) -> Result<bool, ObservabilityError> {
    let mut t_min: f64 = 0.0;
    let mut t_max: f64 = 1.0;
    for axis in 0..3 {
        let delta = b[axis] - a[axis];
        if !delta.is_finite() {
            return Err(ObservabilityError::NonFiniteGeometry);
        }
        let lo = f64::from(min[axis]);
        let hi = f64::from(max[axis]);
        if delta == 0.0 {
            if a[axis] < lo || a[axis] > hi {
                return Ok(false);
            }
        } else {
            let mut t0 = (lo - a[axis]) / delta;
            let mut t1 = (hi - a[axis]) / delta;
            if !(t0.is_finite() && t1.is_finite()) {
                return Err(ObservabilityError::NonFiniteGeometry);
            }
            if t0 > t1 {
                core::mem::swap(&mut t0, &mut t1);
            }
            t_min = t_min.max(t0);
            t_max = t_max.min(t1);
            if t_min > t_max {
                return Ok(false);
            }
        }
    }
    Ok(true)
}
