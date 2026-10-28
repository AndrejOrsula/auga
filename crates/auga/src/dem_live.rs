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

use auga_core::map::{Map, MapError, MapParams};
use auga_core::{
    Buf, Covariance6, DemCell, DemColumn, DepthUncertainty, Duration, FrameTransformUncertainty,
    GeometryEvidence, GeometryObs, Intrinsics, Pose, PositiveFinite, ProviderId, Rotation, Sensor,
    SourceId, Timestamp, ValidityMask, World,
};
use auga_fusion::cpu::{CpuIntegrator, IntegrateError, IntegrateStats, IntegratorParams};
use auga_fusion::dem::{DemError, DemSigmaInputs, DemView, DemViewParams};
use auga_io::ext_depth::ExtDepthFrame;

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
    /// Cells whose measurement is older than `stale_after`.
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
        let integrator = CpuIntegrator::new(IntegratorParams {
            w_max: params.w_max,
            w_provider: 1,
        })?;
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
        })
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
        let stats = self.integrator.integrate(&mut self.map, &observation)?;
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
        out.extend_from_slice(cells);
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
}
