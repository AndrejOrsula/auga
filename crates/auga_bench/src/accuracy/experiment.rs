//! Committed analytic scenarios and their structured evidence report.
//!
//! The claim is ≤1 mm RMS DEM error on analytic geometry sent directly to the
//! TSDF. It measures fusion only, without perception or rendering. The
//! extracted [`DemView`](auga_fusion::dem::DemView) is compared with closed
//! form truth in `Observed` cells.
//!
//! [`InclinedPlane`] detects SDF sign, x/y swap, metric scale, and half-voxel
//! shift errors, but not curvature. [`SphereOnPlane`] adds curvature and a
//! compact interior (`cx != cy`). At committed `r = 0.8 m`, the evaluated
//! square stays on a smooth apex dome; the silhouette rim is outside it.
//! Millimetre SDF error can still create ~150 mm DEM cliffs at discontinuities.
//! The DEM representation limit is separate from SDF quantisation,
//! interpolation, and integration error. The scenarios score DEM cells where ground truth is defined.
use auga_core::map::MapStateHash;
use auga_core::{Duration, ProviderId};
use auga_fusion::cpu::IntegrateStats;

use super::AccuracyError;
use super::harness::{
    DemAccuracy, EvalRegion, NadirCamera, SessionParams, evaluate_dem, run_depth_session,
};
use super::memory::MemoryReport;
use super::timing::{EnvLabel, Stopwatch};
use crate::analytic::{AnalyticScene, InclinedPlane, SphereOnPlane};

/// RMS error must stay at or below 1 mm over `Observed` cells.
pub const A2A_TARGET_RMS_M: f64 = 1e-3;

/// A committed analytic scene choice.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SceneSpec {
    /// `z = a·x + b·y + c`.
    InclinedPlane {
        /// x-slope.
        a: f64,
        /// y-slope.
        b: f64,
        /// Height offset.
        c: f64,
    },
    /// A sphere tangent on a horizontal plane.
    SphereOnPlane {
        /// Ground height.
        ground_z: f64,
        /// Sphere centre x.
        cx: f64,
        /// Sphere centre y.
        cy: f64,
        /// Sphere radius.
        radius: f64,
    },
}

impl SceneSpec {
    /// Constructs the scene (non-vacuity enforced by the constructors).
    ///
    /// # Errors
    ///
    /// [`AccuracyError::Analytic`] when the stated parameters are invalid
    /// or vacuous.
    pub fn build(&self) -> Result<BuiltScene, AccuracyError> {
        Ok(match *self {
            Self::InclinedPlane { a, b, c } => BuiltScene::Plane(InclinedPlane::new(a, b, c)?),
            Self::SphereOnPlane {
                ground_z,
                cx,
                cy,
                radius,
            } => BuiltScene::Sphere(SphereOnPlane::new(ground_z, cx, cy, radius)?),
        })
    }
}

impl core::fmt::Display for SceneSpec {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InclinedPlane { a, b, c } => {
                write!(f, "InclinedPlane a={a} b={b} c={c}")
            }
            Self::SphereOnPlane {
                ground_z,
                cx,
                cy,
                radius,
            } => write!(
                f,
                "SphereOnPlane ground_z={ground_z} centre=({cx}, {cy}) r={radius}"
            ),
        }
    }
}

/// A constructed scene, dispatching the [`AnalyticScene`] contract.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BuiltScene {
    /// An inclined plane.
    Plane(InclinedPlane),
    /// A sphere on a plane.
    Sphere(SphereOnPlane),
}

impl AnalyticScene for BuiltScene {
    fn sdf(&self, p: [f64; 3]) -> f64 {
        match self {
            Self::Plane(s) => s.sdf(p),
            Self::Sphere(s) => s.sdf(p),
        }
    }

    fn dem_height(&self, x: f64, y: f64) -> f64 {
        match self {
            Self::Plane(s) => s.dem_height(x, y),
            Self::Sphere(s) => s.dem_height(x, y),
        }
    }

    fn surface_point_and_normal(&self, x: f64, y: f64) -> ([f64; 3], [f64; 3]) {
        match self {
            Self::Plane(s) => s.surface_point_and_normal(x, y),
            Self::Sphere(s) => s.surface_point_and_normal(x, y),
        }
    }

    fn raycast(&self, origin: [f64; 3], dir: [f64; 3]) -> Option<f64> {
        match self {
            Self::Plane(s) => s.raycast(origin, dir),
            Self::Sphere(s) => s.raycast(origin, dir),
        }
    }
}

/// One committed analytic scenario: scene × voxel size × stated evidence and
/// session configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct Scenario {
    /// Stable scenario name used in analytic accuracy results.
    pub name: &'static str,
    /// The scene.
    pub scene: SceneSpec,
    /// Voxel edge, metres.
    pub voxel_size: f32,
    /// Truncation distance, voxels.
    pub truncation_voxels: f32,
    /// Slab-pool capacity, blocks.
    pub block_capacity: usize,
    /// Evaluated rectangle `[x_min, x_max] × [y_min, y_max]`, metres.
    pub eval_bounds: [f64; 4],
    /// The nadir cameras (one exact depth map each, ascending stamps).
    pub cameras: Vec<NadirCamera>,
    /// Depth clamp for the synthetic views, metres.
    pub max_range: f64,
    /// Sight-line carving ([`SessionParams`] docs): stated per scenario.
    pub carve: bool,
}

/// Three slightly offset nadir views with f = 1100 px over 416 px:
/// pixel footprint ≈ range/1100 (≈ 1.8–3.3 mm at the committed working
/// ranges — well under both voxel sizes), span ≈ 0.38·range, covering
/// the 0.6 m evaluation square with margin for the truncation band. The
/// per-scene height keeps ≈ 2 m of range to the highest surface; the
/// lateral offsets decorrelate the per-view pixel-association error so
/// averaging reduces it.
fn standard_cameras(height_m: f64) -> Vec<NadirCamera> {
    [[0.0, 0.01], [-0.02, -0.015], [0.015, -0.02]]
        .into_iter()
        .map(|[x, y]| NadirCamera {
            width: 416,
            height: 416,
            focal_px: 1100.0,
            position: [x, y, height_m],
        })
        .collect()
}

/// The committed analytic accuracy matrix: 2 scenes × 2 voxel sizes.
#[must_use]
pub fn a2a_matrix() -> Vec<Scenario> {
    let plane = SceneSpec::InclinedPlane {
        a: 0.12,
        b: -0.07,
        c: 0.30,
    };
    let sphere = SceneSpec::SphereOnPlane {
        ground_z: 0.10,
        cx: 0.03,
        cy: -0.04,
        radius: 0.80,
    };
    let eval = [-0.30, 0.30, -0.30, 0.30];
    let mut scenarios = Vec::with_capacity(4);
    for (scene_name, scene, camera_z) in [("plane", plane, 2.05), ("sphere", sphere, 3.70)] {
        for (voxel_name, voxel_size) in [("10mm", 0.010_f32), ("5mm", 0.005)] {
            let block_capacity = match (scene_name, voxel_name) {
                ("plane", "10mm") => 2048,
                ("plane", _) => 4096,
                (_, "10mm") => 4096,
                _ => 8192,
            };
            let cameras = standard_cameras(camera_z);
            scenarios.push(Scenario {
                name: match (scene_name, voxel_name) {
                    ("plane", "10mm") => "plane-10mm",
                    ("plane", "5mm") => "plane-5mm",
                    ("sphere", "10mm") => "sphere-10mm",
                    _ => "sphere-5mm",
                },
                scene,
                voxel_size,
                truncation_voxels: 4.0,
                block_capacity,
                eval_bounds: eval,
                cameras,
                max_range: 5.0,
                carve: false,
            });
        }
    }
    scenarios
}

/// Analytic scenario results: DEM accuracy, memory, integrator counters, map hash, observations, timings, and environment.
#[derive(Debug, Clone, PartialEq)]
pub struct ScenarioReport {
    /// The scenario's stable name.
    pub name: &'static str,
    /// The scene, echoed.
    pub scene: SceneSpec,
    /// Voxel edge, metres.
    pub voxel_size: f32,
    /// The accuracy judgement (RMS/percentiles + gap fractions).
    pub accuracy: DemAccuracy,
    /// The memory measurement.
    pub memory: MemoryReport,
    /// Accumulated integrator counters (rejections stay visible).
    pub stats: IntegrateStats,
    /// The canonical map-state hash of the fused map.
    pub map_hash: MapStateHash,
    /// Observations integrated.
    pub observations: usize,
    /// Wall-clock for evidence generation + integration, bench exemption.
    pub integrate_wall: core::time::Duration,
    /// Wall-clock for the DEM extraction, bench exemption.
    pub dem_wall: core::time::Duration,
    /// The device/environment label.
    pub env: EnvLabel,
}

impl ScenarioReport {
    /// Whether the measured RMS meets the 1 mm RMS target (`false` also when
    /// no cell was `Observed` — an unmeasured claim never passes).
    #[must_use]
    pub fn meets_a2a(&self) -> bool {
        self.accuracy
            .errors
            .as_ref()
            .is_some_and(|e| e.rms_m <= A2A_TARGET_RMS_M)
    }
}

impl core::fmt::Display for ScenarioReport {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        writeln!(
            f,
            "analytic scenario `{}` ({}; voxel {:.0} mm)",
            self.name,
            self.scene,
            f64::from(self.voxel_size) * 1e3,
        )?;
        writeln!(
            f,
            "  path: analytic depth evidence -> CpuIntegrator (neutral response, stated \
             w_max/w_provider) -> DemView -> closed-form DEM truth (fusion machinery only, \
             no perception or rendering; fusion-only evaluation)",
        )?;
        match &self.accuracy.errors {
            Some(e) => writeln!(
                f,
                "  Analytic accuracy: measured RMS {:.4} mm (target <= {:.0} mm) — {}",
                e.rms_m * 1e3,
                A2A_TARGET_RMS_M * 1e3,
                if self.meets_a2a() { "PASS" } else { "FAIL" },
            )?,
            None => writeln!(
                f,
                "  Analytic accuracy: NO Observed cell — nothing measured, NOT a pass"
            )?,
        }
        writeln!(f, "  {}", self.accuracy)?;
        writeln!(f, "  map-state hash: {}", self.map_hash)?;
        writeln!(f, "  {}", self.memory)?;
        writeln!(
            f,
            "  integrator counters: {} voxel updates over {} block updates in {} \
             observations; skipped invalid {} / degenerate {}; stale-rejected {} / faded {}",
            self.stats.fused_updates,
            self.stats.updated_blocks,
            self.observations,
            self.stats.skipped_invalid,
            self.stats.skipped_degenerate,
            self.stats.rejected_stale_blocks,
            self.stats.faded_out_blocks,
        )?;
        #[allow(clippy::cast_precision_loss)] // observation counts ≪ 2^52
        let per_obs = self.integrate_wall.as_secs_f64() / self.observations.max(1) as f64;
        writeln!(
            f,
            "  latency (benchmark wall-clock): evidence+integrate \
             {:.3} s ({per_obs:.3} s/obs), DEM extraction {:.3} s",
            self.integrate_wall.as_secs_f64(),
            self.dem_wall.as_secs_f64(),
        )?;
        write!(f, "  environment: {}", self.env)
    }
}

/// Runs one scenario end to end and assembles its report.
///
/// # Errors
///
/// Any harness stage's error, propagated.
pub fn run_scenario(scenario: &Scenario, env: EnvLabel) -> Result<ScenarioReport, AccuracyError> {
    let scene = scenario.scene.build()?;
    let params = SessionParams {
        voxel_size: scenario.voxel_size,
        truncation_voxels: scenario.truncation_voxels,
        block_capacity: scenario.block_capacity,
        w_max: 64,
        w_provider: 1,
        carve: scenario.carve,
    };
    let watch = Stopwatch::start();
    let (output, view) = run_depth_session(
        &scene,
        &scenario.cameras,
        &params,
        scenario.max_range,
        ProviderId::new(1),
        1_000_000,
        1_000_000,
        Duration::from_secs(60),
    )?;
    let integrate_wall = watch.elapsed();
    let region = EvalRegion::from_metres(
        scenario.eval_bounds[0],
        scenario.eval_bounds[1],
        scenario.eval_bounds[2],
        scenario.eval_bounds[3],
        scenario.voxel_size,
    )?;
    let watch = Stopwatch::start();
    let accuracy = evaluate_dem(&view, &scene, &region, scenario.voxel_size);
    let dem_wall = watch.elapsed();
    let memory = MemoryReport::measure(&output.map, accuracy.observed);
    Ok(ScenarioReport {
        name: scenario.name,
        scene: scenario.scene,
        voxel_size: scenario.voxel_size,
        accuracy,
        memory,
        stats: output.stats,
        map_hash: output.map.state_hash(),
        observations: output.observations,
        integrate_wall,
        dem_wall,
        env,
    })
}
