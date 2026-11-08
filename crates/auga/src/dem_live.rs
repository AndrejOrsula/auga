//! Each [`ExtDepthFrame`] becomes one
//! [`GeometryEvidence::DepthMap`] observation, integrated by the CPU
//! integrator into a sparse TSDF [`Map`] whose voxel size is the requested
//! DEM resolution. [`DemLive::dem`] rebuilds the [`DemView`] at the newest
//! integrated stamp and returns its cells; [`DemLive::point_cloud`] (`ros`
//! feature) encodes the measured cells as `sensor_msgs/msg/PointCloud2`.
//!
//! **Maturity: demonstrator.** Two documented limitations:
//!
//! - The per-frame pose and calibration covariances are **zero**: the wire
//!   format carries one range σ per frame and nothing about the camera pose
//!   or calibration uncertainty, so the published variance is the TSDF's
//!   own and understates the error budget.
//! - Every frame is attributed to one provider, [`DEM_LIVE_PROVIDER`]; the
//!   camera serial is carried by the sensor frame identity only.
//!
//! Frames are processed in the order the caller supplies them. No clock is
//! read here: the view's `now` is the newest integrated frame stamp.

use std::collections::{BTreeMap, BTreeSet};

use auga_core::map::{BlockId, Map, MapError, MapParams, VOXELS_PER_SIDE, Voxel, VoxelIndex};
use auga_core::{
    Buf, Covariance6, DemCell, DemColumn, DepthUncertainty, Duration, FrameTransformUncertainty,
    GeometryEvidence, GeometryObs, Intrinsics, Pose, PositiveFinite, ProviderId, Rotation, Sensor,
    SourceId, Timestamp, ValidityMask, World,
};
use auga_fusion::cpu::{CpuIntegrator, IntegrateError, IntegrateStats, IntegratorParams};
use auga_fusion::dem::{DemError, DemSigmaInputs, DemView, DemViewParams};
use auga_fusion::response::{RESP_ONE, ResponseParams};
use auga_io::ext_change::ExtChangeReport;
use auga_io::ext_depth::ExtDepthFrame;

/// Fixed maximum number of outstanding change-marked columns.
pub const MAX_CHANGE_COLUMNS: usize = 1_048_576;

/// Per-report work budget: column visits plus duplicate-membership checks.
/// Prevents highly overlapping wire boxes from monopolising the live loop.
/// Reports over this bound are refused before allocation or mark mutation.
pub const MAX_CHANGE_WORK: usize = 4 * MAX_CHANGE_COLUMNS;

/// The provider id every external depth frame is integrated under.
pub const DEM_LIVE_PROVIDER: ProviderId = ProviderId::new(0);

/// Construction parameters for [`DemLive`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DemLiveParams {
    /// DEM cell and TSDF voxel edge, metres; finite and positive.
    pub resolution_m: f32,
    /// TSDF truncation band, in voxels.
    pub truncation_voxels: f32,
    /// Fixed block-pool capacity; integration refuses a frame that would
    /// exhaust it, leaving the map untouched.
    pub block_capacity: usize,
    /// Integrator weight cap `W_max`.
    pub w_max: u16,
    /// Measured cells older than this, relative to the newest integrated
    /// stamp, are reported `Stale`. `None` never ages a cell.
    pub stale_after: Option<Duration>,
    /// Contradiction decay `λ` in `[0, 1]`: on a strict sign flip the
    /// stored voxel weight is multiplied by `λ` before averaging, so newer
    /// evidence of a changed surface outweighs the older surface.
    pub contradiction_lambda: f32,
    /// Whether later depth clears earlier voxels in marked columns; false only marks them stale.
    pub change_reset: bool,
}

/// Why the assembly refused a parameter or a frame.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum DemLiveError {
    /// A parameter is out of range.
    #[error("invalid parameter: {0}")]
    Params(&'static str),
    /// The TSDF map refused its parameters.
    #[error("map: {0}")]
    Map(#[from] MapError),
    /// The integrator refused its parameters or the observation.
    #[error("integrate: {0}")]
    Integrate(#[from] IntegrateError),
    /// The DEM view refused its parameters.
    #[error("dem view: {0}")]
    Dem(#[from] DemError),
    /// A frame value is outside a core type's domain.
    #[error("frame: {0}")]
    Frame(String),
    /// A buffer could not be reserved.
    #[error("allocation of {0} elements failed")]
    Allocation(usize),
    /// A report has invalid boxes, an unrepresentable extent or would exceed
    /// the fixed change-column bound. No marks were changed.
    #[error("change report exceeds the column bound or has invalid extents")]
    ChangeLimit,
    /// A report exceeds the fixed preflight/column-visit work budget.
    /// No marks were changed.
    #[error("change report exceeds the work bound")]
    ChangeWorkLimit,
    /// The point cloud could not be encoded.
    #[cfg(feature = "ros")]
    #[error("point cloud: {0}")]
    Encode(#[from] auga_io::ros::RosEncodeError),
}

/// What one integrated frame contributed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameOutcome {
    /// Pixels with finite, positive depth.
    pub valid_pixels: usize,
    /// The integrator's counters for the frame.
    pub stats: IntegrateStats,
}

/// Cell counts of one DEM snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DemCounts {
    /// Cells with a current measurement.
    pub observed: usize,
    /// Cells stale from age or a change mark.
    pub stale: usize,
    /// Extracted columns with no measurement.
    pub unobserved: usize,
}

/// The live map, integrator and DEM view.
#[derive(Debug)]
pub struct DemLive {
    map: Map,
    integrator: CpuIntegrator,
    view: DemView,
    resolution_m: f32,
    newest: Option<Timestamp>,
    frames: u64,
    change_marks: BTreeMap<DemColumn, Timestamp>,
    change_refused: u64,
    change_stale: usize,
    change_reset: bool,
    reset_columns: u64,
}

impl DemLive {
    /// An empty map at `params.resolution_m`.
    ///
    /// # Errors
    ///
    /// [`DemLiveError::Params`] for a non-finite or non-positive resolution
    /// or a negative stale horizon; the map, integrator and view errors for
    /// parameters they refuse.
    pub fn new(params: DemLiveParams) -> Result<Self, DemLiveError> {
        if !(params.resolution_m.is_finite() && params.resolution_m > 0.0) {
            return Err(DemLiveError::Params(
                "resolution must be finite and positive",
            ));
        }
        let map = Map::new(MapParams {
            voxel_size: params.resolution_m,
            truncation_voxels: params.truncation_voxels,
            block_capacity: params.block_capacity,
            bounds: None,
        })?;
        if !(params.contradiction_lambda.is_finite()
            && (0.0..=1.0).contains(&params.contradiction_lambda))
        {
            return Err(DemLiveError::Params(
                "contradiction lambda must be within [0, 1]",
            ));
        }
        let integrator = CpuIntegrator::with_response(
            IntegratorParams {
                w_max: params.w_max,
                w_provider: 1,
            },
            ResponseParams {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                // λ ∈ [0, 1] checked above ⇒ product ∈ [0, 65536]
                lambda_q16: (f64::from(params.contradiction_lambda) * f64::from(RESP_ONE)).round()
                    as u32,
                ..ResponseParams::NEUTRAL
            },
        )?;
        let stale_after = params
            .stale_after
            .unwrap_or_else(|| Duration::from_secs(i64::MAX / 1_000_000_000));
        let view = DemView::new(
            DemViewParams {
                stale_after,
                sigma: DemSigmaInputs::new(0.0, 0.0, 0.0)?,
            },
            Timestamp::ORIGIN,
        )?;
        Ok(Self {
            map,
            integrator,
            view,
            resolution_m: params.resolution_m,
            newest: None,
            frames: 0,
            change_marks: BTreeMap::new(),
            change_refused: 0,
            change_stale: 0,
            change_reset: params.change_reset,
            reset_columns: 0,
        })
    }

    /// Change-marked columns whose earlier evidence `change_reset` has
    /// cleared so far (a re-observed marked column without earlier evidence
    /// is not counted).
    #[must_use]
    pub const fn reset_columns(&self) -> u64 {
        self.reset_columns
    }

    /// The DEM resolution, metres.
    #[must_use]
    pub const fn resolution_m(&self) -> f32 {
        self.resolution_m
    }

    /// Frames integrated so far.
    #[must_use]
    pub const fn frames(&self) -> u64 {
        self.frames
    }

    /// The newest integrated frame stamp.
    #[must_use]
    pub const fn newest(&self) -> Option<Timestamp> {
        self.newest
    }

    /// Allocated TSDF blocks.
    #[must_use]
    pub fn blocks(&self) -> usize {
        self.map.len()
    }

    /// Outstanding marked columns, including columns without a view cell.
    pub fn change_marked_columns(&self) -> usize {
        self.change_marks.len()
    }

    /// Reports refused by the mark store.
    pub const fn change_reports_refused(&self) -> u64 {
        self.change_refused
    }

    /// Observed cells overridden by change marks in the last DEM rebuild.
    pub const fn change_stale_cells(&self) -> usize {
        self.change_stale
    }

    /// Marks column centres within Motive boxes, retaining the newest stamp.
    ///
    /// The store is bounded by [`MAX_CHANGE_COLUMNS`]. Each box extent and
    /// the union with existing marks and the [`MAX_CHANGE_WORK`] budget
    /// are checked before any allocation or
    /// mutation; refusals increment [`Self::change_reports_refused`].
    /// No age-derived observation clock is used: DEM ages refer to supporting
    /// blocks. Only a strictly later accepted pixel in a column clears it.
    ///
    /// A delayed report, or a first observation after a report, can leave a
    /// cell conservatively stale until the next later frame observes it.
    /// Marks never create cells, and never alter Stale or Unobserved cells.
    pub fn apply_change(&mut self, report: &ExtChangeReport) -> Result<(), DemLiveError> {
        let result = self.check_change(report);
        if result.is_err() {
            self.change_refused = self.change_refused.saturating_add(1);
        }
        result?;
        let stamp = Timestamp::from_nanos(report.stamp_ns);
        for &b in &report.boxes {
            if let Some(range) = column_range(b, self.resolution_m)? {
                for column in range.columns() {
                    self.change_marks
                        .entry(column)
                        .and_modify(|t| *t = (*t).max(stamp))
                        .or_insert(stamp);
                }
            }
        }
        Ok(())
    }

    fn check_change(&self, report: &ExtChangeReport) -> Result<(), DemLiveError> {
        if report.boxes.len() > auga_io::ext_change::MAX_BOXES
            || report.provenance.len() > auga_io::ext_change::MAX_PROVENANCE
        {
            return Err(DemLiveError::ChangeLimit);
        }
        // Validate every extent before iterating even the first range.
        let mut upper = self.change_marks.len();
        let mut visits = 0_usize;
        for &b in &report.boxes {
            if let Some(range) = column_range(b, self.resolution_m)? {
                let count = range.count()?;
                upper = upper.saturating_add(count);
                visits = visits
                    .checked_add(count)
                    .filter(|&n| n <= MAX_CHANGE_WORK)
                    .ok_or(DemLiveError::ChangeWorkLimit)?;
            }
        }
        if upper <= MAX_CHANGE_COLUMNS {
            return Ok(());
        }
        // Exact union count, without scratch allocation. The fast upper-bound
        // path above avoids this scan for ordinary small reports.
        let mut total = self.change_marks.len();
        let mut work = visits;
        for (i, &b) in report.boxes.iter().enumerate() {
            if let Some(range) = column_range(b, self.resolution_m)? {
                for column in range.columns() {
                    if self.change_marks.contains_key(&column) {
                        continue;
                    }
                    let mut duplicate = false;
                    for &prior in report.boxes.iter().take(i) {
                        work = work
                            .checked_add(1)
                            .filter(|&n| n <= MAX_CHANGE_WORK)
                            .ok_or(DemLiveError::ChangeWorkLimit)?;
                        if column_range(prior, self.resolution_m)?
                            .is_some_and(|r| r.contains(column))
                        {
                            duplicate = true;
                            break;
                        }
                    }
                    if !duplicate {
                        total = total.checked_add(1).ok_or(DemLiveError::ChangeLimit)?;
                        if total > MAX_CHANGE_COLUMNS {
                            return Err(DemLiveError::ChangeLimit);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Integrates one frame. A frame without a single valid pixel is
    /// counted and adds nothing.
    ///
    /// # Errors
    ///
    /// [`DemLiveError::Frame`] when the frame cannot form a core
    /// observation; [`DemLiveError::Integrate`] when the integrator refuses
    /// it (the map is then untouched).
    pub fn integrate(&mut self, frame: &ExtDepthFrame) -> Result<FrameOutcome, DemLiveError> {
        let observation = observation_from_frame(frame)?;
        let valid_pixels = frame
            .depth
            .iter()
            .filter(|z| z.is_finite() && **z > 0.0)
            .count();
        // Marked columns this frame observes later than their mark. Match
        // depth_hit_world: pixel centres, f64 projection/pose, then f32
        // world coordinates.
        let mut observed_marks = BTreeSet::new();
        if !self.change_marks.is_empty()
            && let GeometryEvidence::DepthMap {
                depth,
                intrinsics,
                view,
                ..
            } = &observation.evidence
        {
            let width = intrinsics.width() as usize;
            for (i, &z) in depth.as_slice().iter().enumerate() {
                if !z.is_finite() || z <= 0.0 {
                    continue;
                }
                let (u, v) = (i % width, i / width);
                let z = f64::from(z);
                let x = (u as f64 + 0.5 - intrinsics.cx()) / intrinsics.fx() * z;
                let y = (v as f64 + 0.5 - intrinsics.cy()) / intrinsics.fy() * z;
                let p = view.transform_point([x, y, z]);
                let point = p.map(|c| c as f32);
                if let Ok((block, voxel)) = self.map.locate(point) {
                    let [x, y, _] = block.global_voxel(voxel);
                    let column = DemColumn::new(x, y);
                    if self
                        .change_marks
                        .get(&column)
                        .is_some_and(|mark| observation.stamp > *mark)
                    {
                        observed_marks.insert(column);
                    }
                }
            }
        }
        let (cleared, reset) = if self.change_reset && !observed_marks.is_empty() {
            clear_columns(&mut self.map, &observed_marks)?
        } else {
            (Vec::new(), 0)
        };
        let stats = match self.integrator.integrate(&mut self.map, &observation) {
            Ok(stats) => stats,
            Err(error) => {
                // A refused frame leaves the map untouched: restore the
                // cleared voxels.
                for (id, vi, voxel) in cleared {
                    if let Some(block) = self.map.block_mut(id) {
                        block.set_voxel(vi, voxel);
                    }
                }
                return Err(error.into());
            }
        };
        self.reset_columns = self.reset_columns.saturating_add(reset);
        for column in &observed_marks {
            self.change_marks.remove(column);
        }
        self.frames = self.frames.saturating_add(1);
        self.newest = Some(
            self.newest
                .map_or(observation.stamp, |t| t.max(observation.stamp)),
        );
        Ok(FrameOutcome {
            valid_pixels,
            stats,
        })
    }

    /// Rebuilds the DEM at the newest integrated stamp and returns every
    /// extracted cell in ascending column order.
    ///
    /// # Errors
    ///
    /// [`DemLiveError::Allocation`] when the returned copy cannot be
    /// reserved.
    pub fn dem(&mut self) -> Result<Vec<(DemColumn, DemCell)>, DemLiveError> {
        if let Some(now) = self.newest {
            self.view.set_now(now);
        }
        let view = self.view.rebuild(&self.map);
        let cells = view.cells();
        let mut out = Vec::new();
        out.try_reserve_exact(cells.len())
            .map_err(|_| DemLiveError::Allocation(cells.len()))?;
        self.change_stale = 0;
        if self.change_marks.is_empty() {
            out.extend_from_slice(cells);
            return Ok(out);
        }
        out.extend(cells.iter().map(|&(column, cell)| {
            let cell = match cell {
                DemCell::Observed { estimate, age } if self.change_marks.contains_key(&column) => {
                    self.change_stale += 1;
                    DemCell::Stale { estimate, age }
                }
                cell => cell,
            };
            (column, cell)
        }));
        Ok(out)
    }

    /// Encodes the measured cells of `cells` as a point cloud stamped at the
    /// newest integrated stamp, or `None` when nothing is extracted.
    ///
    /// # Errors
    ///
    /// [`DemLiveError::Encode`] when the window or a cell is not
    /// representable.
    #[cfg(feature = "ros")]
    pub fn point_cloud(
        &self,
        cells: &[(DemColumn, DemCell)],
        frame_id: &str,
    ) -> Result<Option<auga_io::ros::PointCloud2>, DemLiveError> {
        let Some(window) = auga_io::ros::DemWindow::covering(cells, f64::from(self.resolution_m))?
        else {
            return Ok(None);
        };
        let header = auga_io::ros::header(self.newest.unwrap_or(Timestamp::ORIGIN), frame_id)?;
        Ok(Some(auga_io::ros::point_cloud2(&window, cells, header)?))
    }
}

#[derive(Clone, Copy)]
struct ColumnRange {
    xmin: i64,
    xmax: i64,
    ymin: i64,
    ymax: i64,
}

impl ColumnRange {
    fn count(self) -> Result<usize, DemLiveError> {
        let x = self
            .xmax
            .checked_sub(self.xmin)
            .and_then(|n| n.checked_add(1));
        let y = self
            .ymax
            .checked_sub(self.ymin)
            .and_then(|n| n.checked_add(1));
        x.zip(y)
            .and_then(|(x, y)| x.checked_mul(y))
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n <= MAX_CHANGE_COLUMNS)
            .ok_or(DemLiveError::ChangeLimit)
    }

    fn contains(self, c: DemColumn) -> bool {
        (self.xmin..=self.xmax).contains(&c.x) && (self.ymin..=self.ymax).contains(&c.y)
    }

    fn columns(self) -> impl Iterator<Item = DemColumn> {
        (self.xmin..=self.xmax)
            .flat_map(move |x| (self.ymin..=self.ymax).map(move |y| DemColumn::new(x, y)))
    }
}

fn column_range(
    [xmin, xmax, zmin, zmax]: [f64; 4],
    resolution: f32,
) -> Result<Option<ColumnRange>, DemLiveError> {
    if ![xmin, xmax, zmin, zmax].iter().all(|v| v.is_finite()) || xmin > xmax || zmin > zmax {
        return Err(DemLiveError::ChangeLimit);
    }
    let s = f64::from(resolution);
    let bounds = [
        (xmin / s - 0.5).ceil(),
        (xmax / s - 0.5).floor(),
        (-zmax / s - 0.5).ceil(),
        (-zmin / s - 0.5).floor(),
    ];
    // Use the same representable global lattice as Map (i32 blocks × 8).
    let lo = f64::from(i32::MIN) * 8.0;
    let hi = f64::from(i32::MAX) * 8.0 + 7.0;
    if bounds.iter().any(|v| !v.is_finite() || *v < lo || *v > hi) {
        return Err(DemLiveError::ChangeLimit);
    }
    let [mut ixmin, mut ixmax, mut iymin, mut iymax] = bounds.map(|v| v as i64);
    // Division can round a closed boundary by one index. Test the actual
    // lattice centre (the public DemColumn definition) to correct it.
    let centre = |i: i64| (i as f64 + 0.5) * s;
    let adjust = |low: &mut i64, high: &mut i64, min: f64, max: f64| {
        if centre(*low - 1) >= min {
            *low -= 1;
        }
        if centre(*low) < min {
            *low += 1;
        }
        if centre(*high + 1) <= max {
            *high += 1;
        }
        if centre(*high) > max {
            *high -= 1;
        }
    };
    adjust(&mut ixmin, &mut ixmax, xmin, xmax);
    adjust(&mut iymin, &mut iymax, -zmax, -zmin);
    let (xmin, xmax, ymin, ymax) = (ixmin, ixmax, iymin, iymax);
    if xmin > xmax || ymin > ymax {
        return Ok(None);
    }
    let range = ColumnRange {
        xmin,
        xmax,
        ymin,
        ymax,
    };
    range.count()?;
    Ok(Some(range))
}

/// A voxel `clear_columns` reset, with its previous state.
type ClearedVoxel = (BlockId, VoxelIndex, Voxel);

/// Clears every voxel of `columns` in every allocated block. Returns the
/// previous state of each cleared voxel (for restoration) and the number of
/// columns that held evidence.
///
/// Two passes: the snapshot is taken read-only, so an allocation failure
/// returns before any voxel changes; the clearing pass cannot fail.
fn clear_columns(
    map: &mut Map,
    columns: &BTreeSet<DemColumn>,
) -> Result<(Vec<ClearedVoxel>, u64), DemLiveError> {
    let side = i64::from(VOXELS_PER_SIDE);
    // (block x, block y) -> in-block (x, y) of each column.
    let mut wanted: BTreeMap<(i32, i32), Vec<(u8, u8)>> = BTreeMap::new();
    for column in columns {
        let block = (
            i32::try_from(column.x.div_euclid(side)),
            i32::try_from(column.y.div_euclid(side)),
        );
        let local = (
            u8::try_from(column.x.rem_euclid(side)),
            u8::try_from(column.y.rem_euclid(side)),
        );
        if let ((Ok(bx), Ok(by)), (Ok(vx), Ok(vy))) = (block, local) {
            wanted.entry((bx, by)).or_default().push((vx, vy));
        }
    }
    let mut cleared: Vec<ClearedVoxel> = Vec::new();
    let mut with_evidence: BTreeSet<(i32, i32, u8, u8)> = BTreeSet::new();
    for (id, _, block) in map.iter_sorted() {
        let Some(locals) = wanted.get(&(id.x, id.y)) else {
            continue;
        };
        for &(vx, vy) in locals {
            for vz in 0..VOXELS_PER_SIDE as u8 {
                let Some(vi) = VoxelIndex::new(vx, vy, vz) else {
                    continue;
                };
                let voxel = block.voxel(vi);
                if voxel.weight != 0 {
                    cleared
                        .try_reserve(1)
                        .map_err(|_| DemLiveError::Allocation(cleared.len().saturating_add(1)))?;
                    cleared.push((id, vi, voxel));
                    with_evidence.insert((id.x, id.y, vx, vy));
                }
            }
        }
    }
    for &(id, vi, _) in &cleared {
        if let Some(block) = map.block_mut(id) {
            block.set_voxel(vi, Voxel::default());
        }
    }
    Ok((cleared, with_evidence.len() as u64))
}

/// Counts the cell states of a DEM snapshot.
#[must_use]
pub fn count_cells(cells: &[(DemColumn, DemCell)]) -> DemCounts {
    let mut counts = DemCounts::default();
    for (_, cell) in cells {
        match cell {
            DemCell::Observed { .. } => counts.observed += 1,
            DemCell::Stale { .. } => counts.stale += 1,
            DemCell::Unobserved { .. } => counts.unobserved += 1,
        }
    }
    counts
}

/// Builds the core observation for one frame (module docs).
///
/// # Errors
///
/// [`DemLiveError::Frame`] when an intrinsic, the pose or σ falls outside
/// its core type's domain; [`DemLiveError::Allocation`] when a per-pixel
/// buffer cannot be reserved.
pub fn observation_from_frame(frame: &ExtDepthFrame) -> Result<GeometryObs, DemLiveError> {
    let pixels = frame.depth.len();
    let frame_error = |what: &str, error: &dyn core::fmt::Display| {
        DemLiveError::Frame(format!("serial {} {what}: {error}", frame.serial))
    };
    let mut depth = Vec::new();
    depth
        .try_reserve_exact(pixels)
        .map_err(|_| DemLiveError::Allocation(pixels))?;
    for &z in &frame.depth {
        depth.push(if z.is_finite() && z > 0.0 {
            z
        } else {
            f32::NAN
        });
    }
    // A pixel is valid exactly when its depth was kept (not NaN above).
    let validity = ValidityMask::try_from_fn(pixels, |i| depth.get(i).is_some_and(|z| !z.is_nan()))
        .map_err(|_| DemLiveError::Allocation(pixels))?;
    let sigma = PositiveFinite::new(frame.sigma_m).map_err(|e| frame_error("sigma_m", &e))?;
    let mut sigmas = Vec::new();
    sigmas
        .try_reserve_exact(pixels)
        .map_err(|_| DemLiveError::Allocation(pixels))?;
    sigmas.resize(pixels, sigma);
    let intrinsics = Intrinsics::new(
        frame.width,
        frame.height,
        PositiveFinite::new(frame.fx).map_err(|e| frame_error("fx", &e))?,
        PositiveFinite::new(frame.fy).map_err(|e| frame_error("fy", &e))?,
        frame.cx,
        frame.cy,
    )
    .map_err(|e| frame_error("intrinsics", &e))?;
    let (translation, rotation) = world_pose(frame).map_err(|e| frame_error("rotation", &e))?;
    let view =
        Pose::<Sensor, World>::from_parts(SourceId::new(frame.serial), (), translation, rotation)
            .map_err(|e| frame_error("pose", &e))?;
    let zero = Covariance6::from_row_major([0.0; 36]).map_err(|e| frame_error("covariance", &e))?;
    let stamp_std_dev = PositiveFinite::new(1e-6_f64).map_err(|e| frame_error("stamp σ", &e))?;
    Ok(GeometryObs {
        provider: DEM_LIVE_PROVIDER,
        stamp: Timestamp::from_nanos(frame.stamp_ns),
        evidence: GeometryEvidence::DepthMap {
            depth: Buf::from_vec(depth),
            intrinsics,
            view,
            uncertainty: DepthUncertainty {
                range_std_dev: Buf::from_vec(sigmas),
                view: FrameTransformUncertainty {
                    pose_covariance: zero,
                    calibration_covariance: zero,
                    stamp_std_dev,
                },
            },
        },
        validity,
    })
}

/// The frame's `World` translation and rotation.
fn world_pose(frame: &ExtDepthFrame) -> Result<([f64; 3], Rotation), auga_core::Error> {
    // Motive (x right, y up, z toward the operator) to auga `World` (x
    // right, y forward, z up): `(x, y, z) ↦ (x, −z, y)`, the change of frame
    // of `auga_io::world_point_from_motive`, applied to both R and C.
    let [a, b, c, d, e, f, g, h, i] = frame.r_world_from_opt;
    let m = [a, b, c, -g, -h, -i, d, e, f];
    let [w, x, y, z] = quaternion_from_matrix(&m);
    let rotation = Rotation::from_quaternion(w, x, y, z)?;
    let [cx, cy, cz] = frame.centre;
    Ok(([cx, -cz, cy], rotation))
}

/// `(w, x, y, z)` of a proper rotation matrix (row-major), by the largest
/// diagonal pivot so no branch divides by a small number.
fn quaternion_from_matrix(m: &[f64; 9]) -> [f64; 4] {
    let [m00, m01, m02, m10, m11, m12, m20, m21, m22] = *m;
    let trace = m00 + m11 + m22;
    if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        [0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s]
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        [(m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s]
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        [(m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s]
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        [(m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s]
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test fixture contracts")]
mod tests {
    use super::quaternion_from_matrix;

    fn matrix_from_quaternion([w, x, y, z]: [f64; 4]) -> [f64; 9] {
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ]
    }

    #[test]
    fn quaternion_round_trips_through_every_pivot_branch() {
        let h = core::f64::consts::FRAC_1_SQRT_2;
        // Identity (trace branch), 180° about x, y and z (each diagonal
        // branch), and a generic rotation.
        let n = (0.3_f64 * 0.3 + 0.5 * 0.5 + 0.7 * 0.7 + 0.4 * 0.4).sqrt();
        for q in [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [h, h, 0.0, 0.0],
            [0.3 / n, -0.5 / n, 0.7 / n, 0.4 / n],
        ] {
            let back = quaternion_from_matrix(&matrix_from_quaternion(q));
            let sign = if back[0] * q[0] + back[1] * q[1] + back[2] * q[2] + back[3] * q[3] < 0.0 {
                -1.0
            } else {
                1.0
            };
            for (a, b) in back.iter().zip(q) {
                assert!((sign * a - b).abs() < 1e-12, "{q:?} -> {back:?}");
            }
        }
    }

    fn live() -> super::DemLive {
        super::DemLive::new(super::DemLiveParams {
            resolution_m: 0.125,
            truncation_voxels: 4.0,
            block_capacity: 128,
            w_max: 100,
            stale_after: None,
            contradiction_lambda: 1.0,
            change_reset: false,
        })
        .unwrap()
    }

    fn live_with_lambda(lambda: f32) -> super::DemLive {
        super::DemLive::new(super::DemLiveParams {
            resolution_m: 0.125,
            truncation_voxels: 4.0,
            block_capacity: 128,
            w_max: 100,
            stale_after: None,
            contradiction_lambda: lambda,
            change_reset: false,
        })
        .unwrap()
    }

    fn column_height(live: &mut super::DemLive, x: i64, y: i64) -> f32 {
        let cells = live.dem().unwrap();
        let cell = cells
            .iter()
            .find(|(c, _)| *c == auga_core::DemColumn::new(x, y))
            .unwrap()
            .1;
        cell.estimate().unwrap().height
    }

    #[test]
    fn contradiction_lambda_is_validated() {
        for lambda in [-0.01, 1.01, f32::NAN, f32::INFINITY] {
            assert!(matches!(
                super::DemLive::new(super::DemLiveParams {
                    resolution_m: 0.125,
                    truncation_voxels: 4.0,
                    block_capacity: 128,
                    w_max: 100,
                    stale_after: None,
                    contradiction_lambda: lambda,
                    change_reset: false,
                }),
                Err(super::DemLiveError::Params(_))
            ));
        }
    }

    // A surface 0.25 m above the first one in the same column: with the
    // neutral response the two fuse into a weighted mean; with λ = 0 the
    // newer observations replace the contradicted voxels and the
    // column height moves most of the way to the new surface.
    #[test]
    fn contradiction_decay_lets_a_raised_surface_replace_the_old_one() {
        let mut heights = Vec::new();
        for lambda in [1.0, 0.0] {
            let mut live = live_with_lambda(lambda);
            live.integrate(&pixel(2, 3, 10)).unwrap();
            let base = column_height(&mut live, 2, 3);
            for stamp in [20, 30] {
                let mut raised = pixel(2, 3, stamp);
                raised.depth = vec![0.75];
                live.integrate(&raised).unwrap();
            }
            heights.push((base, column_height(&mut live, 2, 3)));
        }
        let (base, neutral) = heights[0];
        let (_, decayed) = heights[1];
        let target = base + 0.25;
        // Neutral: the 1 : 2 weighted mean of the two surfaces.
        assert!(
            (neutral - (base + 0.25 * 2.0 / 3.0)).abs() < 0.01,
            "{neutral}"
        );
        // λ = 0: the flipped voxels are replaced. Voxels above the new
        // surface do not flip and still average, so a pull towards the old
        // surface remains (0.2625 against 0.3125 here).
        assert!(decayed > neutral + 0.02, "{decayed} vs {neutral}");
        assert!(decayed <= target + 0.01, "{decayed} vs {target}");
    }

    fn live_reset(change_reset: bool, block_capacity: usize) -> super::DemLive {
        super::DemLive::new(super::DemLiveParams {
            resolution_m: 0.125,
            truncation_voxels: 4.0,
            block_capacity,
            w_max: 100,
            stale_after: None,
            contradiction_lambda: 1.0,
            change_reset,
        })
        .unwrap()
    }

    fn raised(x: i64, y: i64, stamp: i64, depth: f32) -> auga_io::ext_depth::ExtDepthFrame {
        let mut frame = pixel(x, y, stamp);
        frame.depth = vec![depth];
        frame
    }

    // A change mark followed by a later observation: with change_reset the
    // new surface replaces the old one exactly (a single observation), and
    // the column counts as reset; without it the two fuse.
    #[test]
    fn change_reset_replaces_a_marked_column_on_reobservation() {
        let mut fused = live_reset(false, 128);
        let mut replaced = live_reset(true, 128);
        let mut fresh = live_reset(false, 128);
        for live in [&mut fused, &mut replaced] {
            live.integrate(&pixel(2, 3, 10)).unwrap();
            live.apply_change(&mark(2, 3, 15)).unwrap();
            live.integrate(&raised(2, 3, 20, 0.75)).unwrap();
            assert_eq!(live.change_marked_columns(), 0);
        }
        fresh.integrate(&raised(2, 3, 20, 0.75)).unwrap();
        let only_new = column_height(&mut fresh, 2, 3);
        assert_eq!(column_height(&mut replaced, 2, 3), only_new);
        assert!((column_height(&mut fused, 2, 3) - only_new).abs() > 0.05);
        assert_eq!(replaced.reset_columns(), 1);
        assert_eq!(fused.reset_columns(), 0);
    }

    // Marks only reset columns that are observed later than the mark: an
    // unobserved marked column and an earlier-stamped observation keep the
    // old evidence.
    #[test]
    fn change_reset_needs_a_later_observation_of_the_column() {
        let mut live = live_reset(true, 128);
        live.integrate(&pixel(2, 3, 10)).unwrap();
        live.integrate(&pixel(5, 3, 10)).unwrap();
        let before = column_height(&mut live, 2, 3);
        live.apply_change(&mark(2, 3, 15)).unwrap();
        live.integrate(&raised(5, 3, 20, 0.75)).unwrap(); // other column
        live.integrate(&raised(2, 3, 15, 0.75)).unwrap(); // not later than the mark
        assert_eq!(live.reset_columns(), 0);
        assert_eq!(live.change_marked_columns(), 1);
        assert!(column_height(&mut live, 2, 3) > before); // fused, not replaced
    }

    // Weighted voxels of one DEM column, over every allocated block.
    fn column_evidence(live: &super::DemLive, x: i64, y: i64) -> usize {
        let side = super::VOXELS_PER_SIDE as u8;
        let mut n = 0;
        for (id, _, block) in live.map.iter_sorted() {
            for vx in 0..side {
                for vy in 0..side {
                    for vz in 0..side {
                        let vi = super::VoxelIndex::new(vx, vy, vz).unwrap();
                        let [gx, gy, _] = id.global_voxel(vi);
                        if gx == x && gy == y && block.voxel(vi).weight != 0 {
                            n += 1;
                        }
                    }
                }
            }
        }
        n
    }

    // A negative column (block -1, -2; in-block 5, 7) whose new surface lies
    // two blocks above the old one: the reset clears the old evidence in
    // the lower block although the new frame never reaches it, leaves the
    // unmarked neighbour in the same block alone, and counts one column.
    // Without the reset the old surface's voxels stay as well.
    #[test]
    fn change_reset_clears_every_block_of_a_negative_column() {
        let high = |x, y, stamp| {
            let mut frame = pixel(x, y, stamp);
            frame.centre[1] = 3.0625; // surface at 2.0625 m instead of 0.0625 m
            frame
        };
        for reset in [false, true] {
            let mut live = live_reset(reset, 128);
            live.integrate(&pixel(-3, -9, 10)).unwrap();
            live.integrate(&pixel(-4, -9, 10)).unwrap();
            let old = column_evidence(&live, -3, -9);
            let neighbour = column_evidence(&live, -4, -9);
            assert!(old > 0 && neighbour > 0);
            live.apply_change(&mark(-3, -9, 15)).unwrap();
            let frame = high(-3, -9, 20);
            live.integrate(&frame).unwrap();
            let after = column_evidence(&live, -3, -9);
            assert_eq!(column_evidence(&live, -4, -9), neighbour);
            if reset {
                let fresh = {
                    let mut fresh = live_reset(false, 128);
                    fresh.integrate(&frame).unwrap();
                    column_evidence(&fresh, -3, -9)
                };
                assert_eq!(after, fresh);
                assert_eq!(live.reset_columns(), 1);
            } else {
                assert!(after > old);
                assert_eq!(live.reset_columns(), 0);
            }
        }
    }

    // A re-observed marked column without earlier evidence is reset
    // trivially and not counted.
    #[test]
    fn change_reset_counts_only_columns_with_earlier_evidence() {
        let mut live = live_reset(true, 128);
        live.apply_change(&mark(2, 3, 15)).unwrap();
        live.integrate(&pixel(2, 3, 20)).unwrap();
        assert_eq!(live.change_marked_columns(), 0);
        assert_eq!(live.reset_columns(), 0);
    }

    // A frame the integrator refuses leaves the map as it was, including
    // the voxels the reset had cleared, and keeps the mark.
    #[test]
    fn change_reset_is_undone_when_the_integrator_refuses_the_frame() {
        let mut probe = live_reset(true, 128);
        probe.integrate(&pixel(2, 3, 10)).unwrap();
        let capacity = probe.blocks();
        let mut live = live_reset(true, capacity);
        live.integrate(&pixel(2, 3, 10)).unwrap();
        let before = live.dem().unwrap();
        live.apply_change(&mark(2, 3, 15)).unwrap();
        // A surface 0.75 m higher needs a block the full pool cannot give.
        assert!(live.integrate(&raised(2, 3, 20, 0.25)).is_err());
        assert_eq!(live.change_marked_columns(), 1);
        assert_eq!(live.reset_columns(), 0);
        let mut after = live.dem().unwrap();
        // The mark makes the cell Stale; its estimate is unchanged.
        for (_, cell) in &mut after {
            if let auga_core::DemCell::Stale { estimate, age } = *cell {
                *cell = auga_core::DemCell::Observed { estimate, age };
            }
        }
        assert_eq!(before, after);
    }

    // One downward pixel whose hit is the centre of the requested column.
    fn pixel(x: i64, y: i64, stamp: i64) -> auga_io::ext_depth::ExtDepthFrame {
        auga_io::ext_depth::ExtDepthFrame {
            serial: 1,
            seq: 0,
            stamp_ns: stamp,
            width: 1,
            height: 1,
            fx: 8.0,
            fy: 8.0,
            cx: 0.5,
            cy: 0.5,
            r_world_from_opt: [1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0],
            centre: [(x as f64 + 0.5) * 0.125, 1.0625, -(y as f64 + 0.5) * 0.125],
            sigma_m: 0.001,
            provenance: "unit".into(),
            depth: vec![1.0],
        }
    }

    fn mark(x: i64, y: i64, stamp: i64) -> auga_io::ext_change::ExtChangeReport {
        let x = (x as f64 + 0.5) * 0.125;
        let z = -(y as f64 + 0.5) * 0.125;
        auga_io::ext_change::ExtChangeReport {
            source: 42,
            seq: 1,
            stamp_ns: stamp,
            provenance: "unit".into(),
            boxes: vec![[x, x, z, z]],
        }
    }

    #[test]
    fn change_preserves_estimate_age_and_unobserved_cells() {
        use auga_core::{DemCell, DemColumn};
        let mut live = live();
        live.integrate(&pixel(2, 3, 10)).unwrap();
        let before = live.dem().unwrap();
        let column = DemColumn::new(2, 3);
        assert!(matches!(
            before.iter().find(|(c, _)| *c == column).unwrap().1,
            DemCell::Observed { .. }
        ));
        assert!(
            before
                .iter()
                .any(|(_, c)| matches!(c, DemCell::Unobserved { .. }))
        );
        live.apply_change(&mark(2, 3, 20)).unwrap();
        // Also mark the complete extracted block: unobserved cells stay unchanged.
        let mut report = mark(2, 3, 20);
        report.boxes = vec![[0.0, 1.0, -1.0, 0.0]];
        live.apply_change(&report).unwrap();
        let after = live.dem().unwrap();
        assert_eq!(before.len(), after.len());
        let mut changed = 0;
        for ((c, a), (d, b)) in before.iter().zip(&after) {
            assert_eq!(c, d);
            match *a {
                DemCell::Observed { estimate, age } => {
                    assert_eq!(*b, DemCell::Stale { estimate, age });
                    changed += 1;
                }
                _ => assert_eq!(a, b),
            }
        }
        assert!(changed > 0);
        assert_eq!(live.change_stale_cells(), changed);
    }

    #[test]
    fn equal_and_earlier_frames_do_not_clear_change() {
        use auga_core::{DemCell, DemColumn};
        let mut live = live();
        live.integrate(&pixel(2, 3, 10)).unwrap();
        live.apply_change(&mark(2, 3, 20)).unwrap();
        for stamp in [19, 20] {
            live.integrate(&pixel(2, 3, stamp)).unwrap();
            assert!(live.change_marks.contains_key(&DemColumn::new(2, 3)));
            assert!(matches!(
                live.dem()
                    .unwrap()
                    .iter()
                    .find(|(c, _)| *c == DemColumn::new(2, 3))
                    .unwrap()
                    .1,
                DemCell::Stale { .. }
            ));
        }
        live.integrate(&pixel(2, 3, 21)).unwrap();
        assert!(!live.change_marks.contains_key(&DemColumn::new(2, 3)));
        assert!(matches!(
            live.dem()
                .unwrap()
                .iter()
                .find(|(c, _)| *c == DemColumn::new(2, 3))
                .unwrap()
                .1,
            DemCell::Observed { .. }
        ));
    }

    #[test]
    fn same_block_neighbour_does_not_clear_mark() {
        use auga_core::{DemCell, DemColumn};
        let mut live = live();
        live.integrate(&pixel(2, 3, 10)).unwrap();
        live.apply_change(&mark(2, 3, 20)).unwrap();
        let a = super::observation_from_frame(&pixel(2, 3, 10)).unwrap();
        let b = super::observation_from_frame(&pixel(5, 3, 30)).unwrap();
        let hit = |obs: &auga_core::GeometryObs| {
            if let auga_core::GeometryEvidence::DepthMap { view, .. } = &obs.evidence {
                view.transform_point([0.0, 0.0, 1.0]).map(|v| v as f32)
            } else {
                panic!("depth fixture");
            }
        };
        assert_eq!(
            live.map.locate(hit(&a)).unwrap().0,
            live.map.locate(hit(&b)).unwrap().0
        );
        live.integrate(&pixel(5, 3, 30)).unwrap();
        let cells = live.dem().unwrap();
        let cell = cells
            .iter()
            .find(|(c, _)| *c == DemColumn::new(2, 3))
            .unwrap()
            .1;
        assert!(
            matches!(cell, DemCell::Stale { age, .. } if age == auga_core::Duration::ZERO),
            "{cell:?}"
        );
        live.integrate(&pixel(2, 3, 31)).unwrap();
        assert!(matches!(
            live.dem()
                .unwrap()
                .iter()
                .find(|(c, _)| *c == DemColumn::new(2, 3))
                .unwrap()
                .1,
            DemCell::Observed { .. }
        ));
    }

    #[test]
    fn refused_and_invalid_frames_clear_nothing() {
        let mut live = live();
        live.apply_change(&mark(2, 3, 20)).unwrap();
        let before = live.change_marks.clone();
        let mut bad = pixel(2, 3, 30);
        bad.width = 2;
        assert!(live.integrate(&bad).is_err());
        assert_eq!(live.change_marks, before);
        let mut invalid = pixel(2, 3, 30);
        invalid.depth = vec![f32::NAN];
        live.integrate(&invalid).unwrap();
        assert_eq!(live.change_marks, before);
    }

    #[test]
    fn outside_box_and_delayed_report_are_conservative() {
        use auga_core::{DemCell, DemColumn};
        let mut live = live();
        live.integrate(&pixel(2, 3, 30)).unwrap();
        let before = live.dem().unwrap();
        live.apply_change(&mark(-20, -30, 40)).unwrap();
        assert_eq!(live.dem().unwrap(), before);
        live.apply_change(&mark(2, 3, 20)).unwrap();
        live.apply_change(&mark(2, 3, 10)).unwrap();
        assert_eq!(
            live.change_marks
                .get(&DemColumn::new(2, 3))
                .unwrap()
                .as_nanos(),
            20
        );
        assert!(matches!(
            live.dem()
                .unwrap()
                .iter()
                .find(|(c, _)| *c == DemColumn::new(2, 3))
                .unwrap()
                .1,
            DemCell::Stale { .. }
        ));
        live.integrate(&pixel(2, 3, 31)).unwrap();
        assert!(matches!(
            live.dem()
                .unwrap()
                .iter()
                .find(|(c, _)| *c == DemColumn::new(2, 3))
                .unwrap()
                .1,
            DemCell::Observed { .. }
        ));
    }

    #[test]
    fn mark_bound_refuses_atomically_and_allows_overlapping_refresh() {
        use auga_core::{DemColumn, Timestamp};
        let mut live = live();
        // A fixed-bound store, with only the final slot still available.
        for x in 0..super::MAX_CHANGE_COLUMNS - 1 {
            live.change_marks
                .insert(DemColumn::new(x as i64, 0), Timestamp::from_nanos(10));
        }
        let mut first = mark(-1, 0, 20);
        first.boxes.push(first.boxes[0]);
        live.apply_change(&first).unwrap();
        assert_eq!(live.change_marked_columns(), super::MAX_CHANGE_COLUMNS);
        let mut repeat = mark(-1, 0, 30);
        repeat.boxes.push(repeat.boxes[0]);
        live.apply_change(&repeat).unwrap();
        assert_eq!(live.change_marks[&DemColumn::new(-1, 0)].as_nanos(), 30);
        let before = live.change_marks.clone();
        let mut too_many = mark(-1, 0, 40);
        too_many.boxes.extend(mark(-2, 0, 40).boxes);
        assert!(live.apply_change(&too_many).is_err());
        assert_eq!(live.change_marks, before);
        let mut huge = mark(0, 0, 40);
        huge.boxes = vec![[0.0, 1e300, -1e300, 0.0]];
        assert!(live.apply_change(&huge).is_err());
        assert_eq!(live.change_marks, before);
        huge.boxes = vec![[0.0, 1024.0, -1024.0, 0.0]];
        assert!(live.apply_change(&huge).is_err());
        assert_eq!(live.change_marks, before);
        huge.boxes = vec![[-1e9, 1e9, -1e9, 1e9]];
        assert!(live.apply_change(&huge).is_err());
        assert_eq!(live.change_marks, before);
        assert_eq!(live.change_reports_refused(), 4);
    }

    #[test]
    fn column_centres_include_boundaries_and_negative_motive_z() {
        let r = super::column_range([-0.0625, 0.0625, -0.0625, 0.0625], 0.125)
            .unwrap()
            .unwrap();
        assert_eq!(
            r.columns().collect::<Vec<_>>(),
            vec![
                auga_core::DemColumn::new(-1, -1),
                auga_core::DemColumn::new(-1, 0),
                auga_core::DemColumn::new(0, -1),
                auga_core::DemColumn::new(0, 0)
            ]
        );
        assert!(super::column_range([0.0; 4], 0.125).unwrap().is_none());
    }
    #[test]
    fn decimal_resolution_closed_centres_are_included_exactly() {
        for resolution in [0.02_f32, 0.025, 1e-6, 1000.1] {
            for i in [
                -17179869180_i64,
                -10000,
                -9,
                -1,
                0,
                1,
                7,
                10000,
                17179869170,
            ] {
                let centre = (i as f64 + 0.5) * f64::from(resolution);
                let r = super::column_range([centre, centre, -centre, -centre], resolution)
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    r.columns().collect::<Vec<_>>(),
                    vec![auga_core::DemColumn::new(i, i)]
                );
            }
        }
    }

    #[test]
    fn report_work_bound_refuses_without_mutating_marks() {
        let mut live = live();
        live.apply_change(&mark(0, 0, 1)).unwrap();
        let before = live.change_marks.clone();
        let mut r = mark(0, 0, 2);
        r.boxes = vec![[0.0, 128.0, -128.0, 0.0]; 5];
        assert!(matches!(
            live.apply_change(&r),
            Err(super::DemLiveError::ChangeWorkLimit)
        ));
        assert_eq!(live.change_marks, before);
        assert_eq!(live.change_reports_refused(), 1);
    }
    #[test]
    fn marks_wait_without_creating_cells_and_preserve_natural_stale() {
        use auga_core::{DemCell, DemColumn};
        let mut live = live();
        live.apply_change(&mark(2, 3, 20)).unwrap();
        assert_eq!(live.change_marked_columns(), 1);
        assert!(live.dem().unwrap().is_empty());
        live.integrate(&pixel(2, 3, 10)).unwrap();
        assert!(matches!(
            live.dem()
                .unwrap()
                .iter()
                .find(|(c, _)| *c == DemColumn::new(2, 3))
                .unwrap()
                .1,
            DemCell::Stale { .. }
        ));
        live.integrate(&pixel(2, 3, 21)).unwrap();
        assert_eq!(live.change_marked_columns(), 0);

        let mut aged = super::DemLive::new(super::DemLiveParams {
            resolution_m: 0.125,
            truncation_voxels: 4.0,
            block_capacity: 128,
            w_max: 100,
            stale_after: Some(auga_core::Duration::ZERO),
            contradiction_lambda: 1.0,
            change_reset: false,
        })
        .unwrap();
        aged.integrate(&pixel(2, 3, 10)).unwrap();
        aged.integrate(&pixel(30, 3, 30)).unwrap();
        let before = aged.dem().unwrap();
        assert!(matches!(
            before
                .iter()
                .find(|(c, _)| *c == DemColumn::new(2, 3))
                .unwrap()
                .1,
            DemCell::Stale { .. }
        ));
        aged.apply_change(&mark(2, 3, 40)).unwrap();
        assert_eq!(aged.dem().unwrap(), before);
        assert_eq!(aged.change_stale_cells(), 0);
    }
}
