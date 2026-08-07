//! The exact same machinery runs: the observations are built as
//! [`GeometryEvidence::DepthMap`] with the identical `truth()` uncertainty
//! model, fused by [`integrate_session`](crate::accuracy::integrate_session)
//! with the neutral response triad (`w_max = 64`, `w_provider = 1`,
//! `carve = false`), the DEM extracted by
//! [`extract_dem`](crate::accuracy::extract_dem) and scored by
//! [`evaluate_dem`](crate::accuracy::evaluate_dem) over `Observed` cells with
//! the same honest gap accounting. The ONLY difference from the analytic accuracy
//! is the *source of the depth values*: Blender/Cycles renders them here,
//! closed-form raycasts produce them there. The offline render even reproduces
//! the analytic `NadirCamera` optical pose exactly (quaternion `(0,1,0,0)`), so
//! there is no convention drift between the two experiments.
//!
//! # Honesty
//!
//! This is the pipeline's own noise floor on *synthetic* geometry — never a
//! real-world-accuracy claim. There is no sensor-noise model.

use std::path::{Path, PathBuf};

use auga_core::map::MapStateHash;
use auga_core::{
    Buf, Duration, GeometryEvidence, GeometryObs, Intrinsics, Pose, PositiveFinite, ProviderId,
    Rotation, Sensor, SourceId, Timestamp, ValidityMask, World,
};
use auga_fusion::cpu::IntegrateStats;

use crate::accuracy::{
    A2A_TARGET_RMS_M, DemAccuracy, EvalRegion, SessionParams, evaluate_dem, extract_dem,
    integrate_session,
};
use crate::analytic::{AnalyticScene, SigmaModel};
use crate::synthetic::{Dem, SessionFixture, SyntheticError};

/// One rendered nadir frame: the pinhole camera plus its planar metric depth
/// and per-pixel validity (the lean committed pass set — no RGB, normals or
/// Position needed for the fidelity measurement).
#[derive(Debug, Clone)]
pub struct FidelityFrame {
    /// Frame index within the session.
    pub index: usize,
    /// The projecting pinhole camera model (from Blender, exact).
    pub intrinsics: Intrinsics,
    /// The acquisition-time viewpoint `Pose<Sensor, World>`.
    pub view: Pose<Sensor, World>,
    /// Image width, pixels.
    pub width: u32,
    /// Image height, pixels.
    pub height: u32,
    /// Row-major planar metric depth, metres. `0.0` at invalid pixels — the
    /// mask is authoritative.
    pub depth: Vec<f32>,
    /// Row-major per-pixel validity: a primary ray that hit scene geometry.
    pub valid: Vec<bool>,
}

impl FidelityFrame {
    /// Wraps this rendered frame as a [`GeometryEvidence::DepthMap`]
    /// observation, exactly as [`crate::analytic::generate::depth_map`] wraps
    /// analytic depth — same evidence shape, same `sigma` uncertainty model —
    /// so the fusion machinery treats rendered and analytic depth identically.
    ///
    /// # Errors
    ///
    /// [`SyntheticError`] if the σ model rejects its (constant) inputs.
    pub fn depth_obs(
        &self,
        provider: ProviderId,
        stamp: Timestamp,
        sigma: &SigmaModel,
    ) -> Result<GeometryObs, SyntheticError> {
        let n = (self.width as usize) * (self.height as usize);
        let range_std_dev = Buf::from_vec(vec![sigma.range_std_m; n]);
        Ok(GeometryObs {
            provider,
            stamp,
            evidence: GeometryEvidence::DepthMap {
                depth: Buf::from_vec(self.depth.clone()),
                intrinsics: self.intrinsics,
                view: self.view,
                uncertainty: auga_core::DepthUncertainty {
                    range_std_dev,
                    view: sigma.frame_uncertainty()?,
                },
            },
            validity: ValidityMask::from_bools(&self.valid),
        })
    }
}

/// A loaded twin-fidelity session: the rendered nadir frames.
#[derive(Debug, Clone)]
pub struct FidelitySession {
    /// Image resolution `(width, height)`.
    pub resolution: (u32, u32),
    /// The rendered frames, in session order.
    pub frames: Vec<FidelityFrame>,
}

impl FidelitySession {
    /// The committed fixture directory (`crates/auga_bench/fixtures/…`).
    #[must_use]
    pub fn committed_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/fidelity_session")
    }

    /// Loads the committed twin-fidelity fixture.
    ///
    /// # Errors
    ///
    /// [`SyntheticError`] if any fixture file is missing or malformed.
    pub fn load_committed() -> Result<Self, SyntheticError> {
        Self::load(&Self::committed_dir())
    }

    /// Loads a twin-fidelity session (manifest + per-frame depth + validity)
    /// from `dir`.
    ///
    /// # Errors
    ///
    /// [`SyntheticError`] on any I/O, parse, or validation failure.
    pub fn load(dir: &Path) -> Result<Self, SyntheticError> {
        let manifest = std::fs::read_to_string(dir.join("session.manifest"))?;
        let (resolution, frame_lines) = parse_manifest(&manifest)?;
        let (w, h) = resolution;
        let n = (w as usize) * (h as usize);

        let mut frames = Vec::with_capacity(frame_lines.len());
        for fl in frame_lines {
            let depth = read_f32(&dir.join(format!("frame_{}.depth_f32", fl.index)), n)?;
            let valid_bytes = read_bytes(&dir.join(format!("frame_{}.valid_u8", fl.index)))?;
            if valid_bytes.len() != n {
                return Err(SyntheticError::Parse(format!(
                    "frame {} validity: expected {n} bytes, found {}",
                    fl.index,
                    valid_bytes.len()
                )));
            }
            let valid: Vec<bool> = valid_bytes.iter().map(|&b| b != 0).collect();
            let f = PositiveFinite::new(fl.fx)?;
            let fy = PositiveFinite::new(fl.fy)?;
            let intrinsics = Intrinsics::new(w, h, f, fy, fl.cx, fl.cy)?;
            let rot = Rotation::from_quaternion(fl.qw, fl.qx, fl.qy, fl.qz)?;
            let view =
                Pose::<Sensor, World>::from_parts(SourceId::new(1), (), [fl.tx, fl.ty, fl.tz], rot);
            frames.push(FidelityFrame {
                index: fl.index,
                intrinsics,
                view,
                width: w,
                height: h,
                depth,
                valid,
            });
        }
        if frames.is_empty() {
            return Err(SyntheticError::Parse("manifest lists no frame".to_owned()));
        }
        Ok(Self { resolution, frames })
    }
}

/// The committed analytic DEM ([`Dem`]) exposed as an [`AnalyticScene`] so the
/// accuracy evaluator can score against it.
///
/// **Only [`AnalyticScene::dem_height`] is a substantive oracle** — it is the
/// exact analytic heightfield the bed was displaced from
/// (`heightfield.dem_from_heightmap`), bilinearly sampled, clamped to the bed
/// footprint. The other trait methods exist solely to satisfy the trait;
/// [`evaluate_dem`] calls none of them (the depth evidence comes from the
/// renderer, never from this scene), so a heightfield-consistent stub (sdf =
/// height above the surface, upward normal, no raycast) is honest here.
#[derive(Debug, Clone)]
pub struct DemScene {
    dem: Dem,
}

impl DemScene {
    /// Wraps a committed analytic [`Dem`] as truth.
    #[must_use]
    pub const fn new(dem: Dem) -> Self {
        Self { dem }
    }

    /// The wrapped DEM.
    #[must_use]
    pub const fn dem(&self) -> &Dem {
        &self.dem
    }

    /// Bed elevation at `(x, y)`, clamping to the footprint edge so a column
    /// centre a hair outside the bed still returns the nearest defined height
    /// rather than a gap (the evaluated region is deep inside the bed, so this
    /// only guards the boundary numerically).
    fn height_clamped(&self, x: f64, y: f64) -> f64 {
        let (hx, hy) = self.dem.footprint();
        // Nudge strictly inside so `height_at`'s open upper bound accepts it.
        let eps = 1e-9;
        let xc = x.clamp(-hx + eps, hx - eps);
        let yc = y.clamp(-hy + eps, hy - eps);
        self.dem.height_at(xc, yc).unwrap_or(0.0)
    }
}

impl AnalyticScene for DemScene {
    fn sdf(&self, p: [f64; 3]) -> f64 {
        // Heightfield sign convention (positive above the surface). Not a true
        // Euclidean distance and never used by the evaluator; kept sign-correct
        // for any incidental caller.
        p[2] - self.height_clamped(p[0], p[1])
    }

    fn dem_height(&self, x: f64, y: f64) -> f64 {
        self.height_clamped(x, y)
    }

    fn surface_point_and_normal(&self, x: f64, y: f64) -> ([f64; 3], [f64; 3]) {
        ([x, y, self.height_clamped(x, y)], [0.0, 0.0, 1.0])
    }

    fn raycast(&self, _origin: [f64; 3], _dir: [f64; 3]) -> Option<f64> {
        // The twin renders the depth; this scene is a DEM-height oracle only.
        None
    }
}

/// The target the twin-fusion RMS must meet: the 1 mm RMS limit itself
/// (≤ 1 mm RMS). Re-exported from the accuracy harness so the fidelity check
/// asserts against the *same* number the accuracy test does.
pub const A2A_GATE_RMS_M: f64 = A2A_TARGET_RMS_M;

/// The structured result of one twin-fidelity scenario.
#[derive(Debug, Clone, PartialEq)]
pub struct FidelityReport {
    /// Stable scenario name (e.g. `bed-nadir-10mm`).
    pub name: String,
    /// Voxel edge, metres.
    pub voxel_size: f32,
    /// The accuracy judgement (RMS/percentiles + gap fractions) of the
    /// twin-fused DEM against the analytic DEM.
    pub accuracy: DemAccuracy,
    /// Accumulated integrator counters (rejections stay visible).
    pub stats: IntegrateStats,
    /// The canonical map-state hash of the fused map (the determinism pin).
    pub map_hash: MapStateHash,
    /// Observations (rendered depth maps) integrated.
    pub observations: usize,
}

impl FidelityReport {
    /// Whether the measured twin-fusion RMS meets the 1 mm RMS limit.
    #[must_use]
    pub fn meets_a2a(&self) -> bool {
        self.accuracy
            .errors
            .as_ref()
            .is_some_and(|e| e.rms_m <= A2A_GATE_RMS_M)
    }
}

impl core::fmt::Display for FidelityReport {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        writeln!(
            f,
            "twin-fidelity accuracy `{}` (voxel {:.0} mm)",
            self.name,
            f64::from(self.voxel_size) * 1e3,
        )?;
        writeln!(
            f,
            "  path: RENDERED nadir depth (Blender/Cycles) -> CpuIntegrator \
             (neutral response, w_max 64 / w_provider 1, carve false) -> DemView \
             -> exact analytic DEM truth (heightfield.dem_from_heightmap)",
        )?;
        match &self.accuracy.errors {
            Some(e) => writeln!(
                f,
                "  Analytic accuracy: measured RMS {:.4} mm (gate <= {:.0} mm) — {}",
                e.rms_m * 1e3,
                A2A_GATE_RMS_M * 1e3,
                if self.meets_a2a() { "PASS" } else { "FAIL" },
            )?,
            None => writeln!(
                f,
                "  Analytic accuracy: NO Observed cell — nothing measured, NOT a pass"
            )?,
        }
        writeln!(f, "  {}", self.accuracy)?;
        writeln!(f, "  map-state hash: {}", self.map_hash)?;
        write!(
            f,
            "  integrator counters: {} voxel updates over {} block updates in {} \
             observations; skipped invalid {} / degenerate {}",
            self.stats.fused_updates,
            self.stats.updated_blocks,
            self.observations,
            self.stats.skipped_invalid,
            self.stats.skipped_degenerate,
        )
    }
}

/// Stated (never defaulted) evaluation parameters of one fidelity scenario.
#[derive(Debug, Clone, Copy)]
pub struct FidelityScenario {
    /// Stable scenario name.
    pub name: &'static str,
    /// Voxel edge, metres.
    pub voxel_size: f32,
    /// Truncation distance, voxels.
    pub truncation_voxels: f32,
    /// Slab-pool capacity, blocks.
    pub block_capacity: usize,
    /// Evaluated rectangle `[x_min, x_max] × [y_min, y_max]`, metres — a
    /// central bed patch fully inside the imaged footprint.
    pub eval_bounds: [f64; 4],
}

/// The committed fidelity matrix: the arena bed at the two analytic accuracy voxel sizes, one scene (the twin has one
/// bed). The evaluated 0.24 m square sits inside the ~0.36 m nadir footprint.
#[must_use]
pub fn fidelity_matrix() -> Vec<FidelityScenario> {
    let eval = [-0.12, 0.12, -0.12, 0.12];
    vec![
        FidelityScenario {
            name: "bed-nadir-10mm",
            voxel_size: 0.010,
            truncation_voxels: 4.0,
            block_capacity: 4096,
            eval_bounds: eval,
        },
        FidelityScenario {
            name: "bed-nadir-5mm",
            voxel_size: 0.005,
            truncation_voxels: 4.0,
            block_capacity: 8192,
            eval_bounds: eval,
        },
    ]
}

/// Runs one twin-fidelity scenario end to end: build rendered-depth
/// observations, fuse through the real `CpuIntegrator`, extract the DEM, score
/// it against the analytic DEM.
///
/// `first_stamp_nanos`/`stamp_step_nanos` place the observations on a session
/// timeline; `stale_after` classifies the DEM at the last stamp — all stated,
/// none defaulted.
///
/// # Errors
///
/// [`SyntheticError`] if an observation cannot be built, or the propagated
/// accuracy-harness error (map/integrator/DEM/region), wrapped as a parse
/// error string so this crate keeps one fixture-error type on this path.
#[allow(clippy::too_many_arguments)]
pub fn run_fidelity(
    session: &FidelitySession,
    dem: &DemScene,
    scenario: &FidelityScenario,
    provider: ProviderId,
    first_stamp_nanos: i64,
    stamp_step_nanos: i64,
    stale_after: Duration,
) -> Result<FidelityReport, SyntheticError> {
    let sigma = SigmaModel::truth().map_err(SyntheticError::Invalid)?;
    let mut observations = Vec::with_capacity(session.frames.len());
    let mut stamp = first_stamp_nanos;
    for frame in &session.frames {
        observations.push(frame.depth_obs(provider, Timestamp::from_nanos(stamp), &sigma)?);
        stamp += stamp_step_nanos;
    }
    let params = SessionParams {
        voxel_size: scenario.voxel_size,
        truncation_voxels: scenario.truncation_voxels,
        block_capacity: scenario.block_capacity,
        w_max: 64,
        w_provider: 1,
        carve: false,
    };
    let output = integrate_session(&params, &observations).map_err(harness_err)?;
    let now = Timestamp::from_nanos(stamp - stamp_step_nanos);
    let view = extract_dem(&output.map, now, stale_after).map_err(harness_err)?;
    let region = EvalRegion::from_metres(
        scenario.eval_bounds[0],
        scenario.eval_bounds[1],
        scenario.eval_bounds[2],
        scenario.eval_bounds[3],
        scenario.voxel_size,
    )
    .map_err(harness_err)?;
    let accuracy = evaluate_dem(&view, dem, &region, scenario.voxel_size);
    Ok(FidelityReport {
        name: scenario.name.to_owned(),
        voxel_size: scenario.voxel_size,
        accuracy,
        stats: output.stats,
        map_hash: output.map.state_hash(),
        observations: output.observations,
    })
}

fn harness_err(e: crate::accuracy::AccuracyError) -> SyntheticError {
    SyntheticError::Parse(format!("accuracy harness: {e}"))
}

struct FrameLine {
    index: usize,
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    tx: f64,
    ty: f64,
    tz: f64,
    qw: f64,
    qx: f64,
    qy: f64,
    qz: f64,
}

fn parse_manifest(text: &str) -> Result<((u32, u32), Vec<FrameLine>), SyntheticError> {
    let mut resolution: Option<(u32, u32)> = None;
    let mut frames = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let tok: Vec<&str> = line.split_whitespace().collect();
        match tok.first().copied() {
            Some("resolution") => {
                resolution = Some((parse_at::<u32>(&tok, 1)?, parse_at::<u32>(&tok, 2)?));
            }
            Some("frame") => {
                let get = |key: &str| -> Result<f64, SyntheticError> {
                    let p = tok
                        .iter()
                        .position(|&t| t == key)
                        .ok_or_else(|| SyntheticError::Parse(format!("missing key {key}")))?;
                    parse_at::<f64>(&tok, p + 1)
                };
                frames.push(FrameLine {
                    index: parse_at::<usize>(&tok, 1)?,
                    fx: get("fx")?,
                    fy: get("fy")?,
                    cx: get("cx")?,
                    cy: get("cy")?,
                    tx: get("tx")?,
                    ty: get("ty")?,
                    tz: get("tz")?,
                    qw: get("qw")?,
                    qx: get("qx")?,
                    qy: get("qy")?,
                    qz: get("qz")?,
                });
            }
            _ => {}
        }
    }
    let resolution =
        resolution.ok_or_else(|| SyntheticError::Parse("manifest has no resolution".to_owned()))?;
    Ok((resolution, frames))
}

fn parse_at<T: core::str::FromStr>(tok: &[&str], i: usize) -> Result<T, SyntheticError> {
    tok.get(i)
        .ok_or_else(|| SyntheticError::Parse(format!("missing token at index {i}")))?
        .parse::<T>()
        .map_err(|_| SyntheticError::Parse(format!("unparseable token at index {i}")))
}

fn read_bytes(path: &Path) -> Result<Vec<u8>, SyntheticError> {
    Ok(std::fs::read(path)?)
}

fn read_f32(path: &Path, n: usize) -> Result<Vec<f32>, SyntheticError> {
    let bytes = read_bytes(path)?;
    if bytes.len() != 4 * n {
        return Err(SyntheticError::Parse(format!(
            "{}: expected {} f32 ({} bytes), found {} bytes",
            path.display(),
            n,
            4 * n,
            bytes.len()
        )));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

/// Loads the included analytic elevation model used by the synthetic fidelity check.
///
/// # Errors
///
/// [`SyntheticError`] on any I/O or parse failure.
pub fn committed_analytic_dem() -> Result<Dem, SyntheticError> {
    Dem::load(&SessionFixture::committed_dir())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn committed_fixture_loads_with_expected_shape() {
        let s = FidelitySession::load_committed().expect("fidelity fixture loads");
        assert_eq!(s.resolution, (160, 160));
        assert_eq!(s.frames.len(), 3);
        for (i, fr) in s.frames.iter().enumerate() {
            assert_eq!(fr.index, i);
            assert_eq!(fr.depth.len(), 160 * 160);
            assert_eq!(fr.valid.len(), 160 * 160);
            // The nadir patch hits the bed at every pixel.
            assert!(fr.valid.iter().all(|&v| v), "nadir patch fully hits bed");
        }
    }

    #[test]
    fn dem_scene_height_matches_underlying_dem() {
        let dem = committed_analytic_dem().expect("dem loads");
        let scene = DemScene::new(dem.clone());
        // Inside the footprint the oracle is exactly the bilinear DEM.
        for (x, y) in [(0.0, 0.0), (0.1, -0.07), (-0.2, 0.15)] {
            assert_eq!(scene.dem_height(x, y), dem.height_at(x, y).unwrap());
        }
    }
}
