//! The exact same machinery runs: the observations are built as
//! [`GeometryEvidence::DepthMap`] with the identical `truth()` uncertainty
//! model, fused by [`integrate_session`] with the neutral response triad
//! (`w_max = 64`, `w_provider = 1`, `carve = false`), the DEM extracted by
//! [`extract_dem`] and scored by [`evaluate_dem`] over `Observed` cells with
//! the same honest gap accounting. Both experiments use the same fusion and
//! DEM-scoring machinery, but their session geometry differs: this fixture
//! uses 160×160 rendered frames at 880 px focal length, while the analytic
//! accuracy matrix uses 416×416 views at 1100 px. The scored regions differ too:
//! this fixture evaluates the central `[-0.12, 0.12]²` m square, the analytic accuracy
//! matrix `[-0.30, 0.30]²` m. Both use the exact nadir
//! orientation quaternion `(0,1,0,0)`, so their orientation convention agrees;
//! their camera positions are not the same.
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
use crate::synthetic::{
    Dem, SessionFixture, SyntheticError, check_frame_count, checked_fixture_product,
    checked_image_pixels, fallible_vec, line_tokens, parse_at, read_bounded, read_f32,
    read_fixture_text, reserve_frame_line, validity_flags,
};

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
    /// [`SyntheticError::Parse`] if the dimensions overflow or the depth or
    /// validity buffer does not hold one sample per pixel;
    /// [`SyntheticError::Invalid`] if the observation's buffers cannot be
    /// reserved or the σ model rejects its (constant) inputs.
    pub fn depth_obs(
        &self,
        provider: ProviderId,
        stamp: Timestamp,
        sigma: &SigmaModel,
    ) -> Result<GeometryObs, SyntheticError> {
        let n = checked_image_pixels(self.width, self.height)?;
        let _depth_bytes = checked_fixture_product(n, 4, "depth byte size")?;
        // The fields are public, so the dimensions are not known to describe
        // the buffers; checking first bounds every allocation below by data
        // the frame already holds.
        if self.depth.len() != n || self.valid.len() != n {
            return Err(SyntheticError::Parse(format!(
                "frame {} holds {} depth and {} validity samples for {n} pixels",
                self.index,
                self.depth.len(),
                self.valid.len()
            )));
        }
        let mut range_std_dev = reserve_exact(n)?;
        range_std_dev.resize(n, sigma.range_std_m);
        let mut depth = reserve_exact(n)?;
        depth.extend_from_slice(&self.depth);
        let validity =
            ValidityMask::try_from_fn(n, |index| self.valid.get(index).copied().unwrap_or(false))?;
        Ok(GeometryObs {
            provider,
            stamp,
            evidence: GeometryEvidence::DepthMap {
                depth: Buf::from_vec(depth),
                intrinsics: self.intrinsics,
                view: self.view,
                uncertainty: auga_core::DepthUncertainty {
                    range_std_dev: Buf::from_vec(range_std_dev),
                    view: sigma.frame_uncertainty()?,
                },
            },
            validity,
        })
    }
}

/// An empty vector with room for exactly `count` elements, or
/// [`InvalidValue::AllocationFailed`](auga_core::InvalidValue::AllocationFailed).
fn reserve_exact<T>(count: usize) -> Result<Vec<T>, SyntheticError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| auga_core::InvalidValue::AllocationFailed)?;
    Ok(values)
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
        let manifest = read_fixture_text(&dir.join("session.manifest"))?;
        let (resolution, declared_frames, frame_lines) = parse_manifest(&manifest)?;
        let (w, h) = resolution;
        let n = checked_image_pixels(w, h)?;

        let mut frames = fallible_vec(frame_lines.len(), "frame list")?;
        for fl in frame_lines {
            let depth = read_f32(&dir.join(format!("frame_{}.depth_f32", fl.index)), n)?;
            let valid_bytes = read_bounded(&dir.join(format!("frame_{}.valid_u8", fl.index)), n)?;
            if valid_bytes.len() != n {
                return Err(SyntheticError::Parse(format!(
                    "frame {} validity: expected {n} bytes, found {}",
                    fl.index,
                    valid_bytes.len()
                )));
            }
            let valid = validity_flags(&valid_bytes)?;
            let f = PositiveFinite::new(fl.fx)?;
            let fy = PositiveFinite::new(fl.fy)?;
            let intrinsics = Intrinsics::new(w, h, f, fy, fl.cx, fl.cy)?;
            let rot = Rotation::from_quaternion(fl.qw, fl.qx, fl.qy, fl.qz)?;
            let view = Pose::<Sensor, World>::from_parts(
                SourceId::new(1),
                (),
                [fl.tx, fl.ty, fl.tz],
                rot,
            )?;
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
        if frames.len() != declared_frames {
            return Err(SyntheticError::Parse(format!(
                "manifest declares {declared_frames} frames but lists {}",
                frames.len()
            )));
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
    /// only guards the boundary numerically). A footprint whose half-extent is
    /// at or below the clamp's `1e-9` m nudge returns its centre height for
    /// every non-`NaN` coordinate instead (see `clamp_inside`).
    ///
    /// On a finite footprint `±∞` clamps to the edge like any other far
    /// coordinate. A `NaN` coordinate has no height and gives `NaN`, as
    /// [`InclinedPlane`](crate::analytic::InclinedPlane) does for the same
    /// input; so does any point [`Dem::height_at`] still refuses after the
    /// clamp, such as an infinite coordinate on the infinite footprint
    /// [`Dem::load`] admits. A fabricated `0.0` would score as a real truth
    /// height; `NaN` makes any RMS it reaches non-finite, so a
    /// gate fails rather than passes on it.
    fn height_clamped(&self, x: f64, y: f64) -> f64 {
        let (hx, hy) = self.dem.footprint();
        self.dem
            .height_at(clamp_inside(x, hx), clamp_inside(y, hy))
            .unwrap_or(f64::NAN)
    }
}

/// Clamps `v` into `[-half + ε, half - ε]` (`ε = 1e-9` m), nudged inside
/// [`Dem::height_at`]'s closed footprint so rounding in its grid mapping
/// cannot carry an edge coordinate past the last row or column. Where `half`
/// is so large that subtracting `ε` rounds back to `half`, the bound is the
/// edge itself, which `height_at` still accepts.
///
/// A half-extent at or below `ε` (a full width at or below `2ε`;
/// [`Dem::load`] accepts any positive extent) leaves no such interval, so
/// every non-`NaN` coordinate maps to the footprint centre instead of handing
/// `f64::clamp` reversed bounds (a panic). The centre height comes from the
/// DEM's stored samples (bilinearly interpolated where the centre falls
/// between them), though the centre is not the nearest point to a far
/// query. `NaN` stays `NaN`.
fn clamp_inside(v: f64, half: f64) -> f64 {
    const EPS: f64 = 1e-9;
    if v.is_nan() {
        v
    } else if half > EPS {
        v.clamp(-half + EPS, half - EPS)
    } else {
        0.0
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
    if session.frames.len() > 1 && stamp_step_nanos <= 0 {
        return Err(SyntheticError::Parse(
            "fidelity stamp step must be positive when session has multiple frames".to_owned(),
        ));
    }
    let sigma = SigmaModel::truth().map_err(SyntheticError::Invalid)?;
    let mut observations = reserve_exact(session.frames.len())?;
    let mut stamp = first_stamp_nanos;
    for (i, frame) in session.frames.iter().enumerate() {
        observations.push(frame.depth_obs(provider, Timestamp::from_nanos(stamp), &sigma)?);
        if i + 1 < session.frames.len() {
            stamp = stamp.checked_add(stamp_step_nanos).ok_or_else(|| {
                SyntheticError::Parse("fidelity observation timestamp overflow".to_owned())
            })?;
        }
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
    let now = Timestamp::from_nanos(stamp);
    let view = extract_dem(&output.map, now, stale_after).map_err(harness_err)?;
    let region = EvalRegion::from_metres(
        scenario.eval_bounds[0],
        scenario.eval_bounds[1],
        scenario.eval_bounds[2],
        scenario.eval_bounds[3],
        scenario.voxel_size,
    )
    .map_err(harness_err)?;
    let accuracy = evaluate_dem(&view, dem, &region, scenario.voxel_size).map_err(|error| {
        SyntheticError::Parse(format!("DEM accuracy evaluation failed: {error}"))
    })?;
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

type ParsedManifest = ((u32, u32), usize, Vec<FrameLine>);

fn parse_manifest(text: &str) -> Result<ParsedManifest, SyntheticError> {
    let mut resolution: Option<(u32, u32)> = None;
    let mut declared_frames: Option<usize> = None;
    let mut frames = Vec::new();
    let mut frame_indexes = std::collections::HashSet::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let tok = line_tokens(line)?;
        match tok.first().copied() {
            Some("resolution") => {
                resolution = Some((parse_at::<u32>(&tok, 1)?, parse_at::<u32>(&tok, 2)?));
            }
            Some("frames") => {
                let count = parse_at::<usize>(&tok, 1)?;
                check_frame_count(count)?;
                declared_frames = Some(count);
            }
            Some("frame") => {
                let index = parse_at::<usize>(&tok, 1)?;
                check_frame_count(frames.len().saturating_add(1))?;
                reserve_frame_line(&mut frames, &mut frame_indexes)?;
                if !frame_indexes.insert(index) {
                    return Err(SyntheticError::Parse(format!(
                        "duplicate frame index {index}"
                    )));
                }
                let get = |key: &str| -> Result<f64, SyntheticError> {
                    let p = tok
                        .iter()
                        .position(|&t| t == key)
                        .ok_or_else(|| SyntheticError::Parse(format!("missing key {key}")))?;
                    parse_at::<f64>(&tok, p + 1)
                };
                frames.push(FrameLine {
                    index,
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
    let declared_frames = declared_frames
        .ok_or_else(|| SyntheticError::Parse("manifest has no frame count".to_owned()))?;
    Ok((resolution, declared_frames, frames))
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

    struct TempFixture(PathBuf);

    impl TempFixture {
        fn copy_committed(label: &str) -> Self {
            let path =
                std::env::temp_dir().join(format!("auga-fidelity-{label}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("create temporary fixture directory");
            for entry in std::fs::read_dir(FidelitySession::committed_dir())
                .expect("read committed fixture directory")
            {
                let entry = entry.expect("read committed fixture entry");
                std::fs::copy(entry.path(), path.join(entry.file_name()))
                    .expect("copy committed fixture file");
            }
            Self(path)
        }
    }

    impl Drop for TempFixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn loader_rejects_non_finite_pose_translation() {
        let fixture = TempFixture::copy_committed("non-finite-pose");
        let manifest_path = fixture.0.join("session.manifest");
        let manifest = std::fs::read_to_string(&manifest_path).expect("read manifest");
        for (axis, key) in [(0_u8, "tx"), (1, "ty"), (2, "tz")] {
            for value in ["NaN", "inf", "-inf"] {
                let malformed = manifest
                    .lines()
                    .map(|line| {
                        if !line.starts_with("frame 0 ") {
                            return line.to_owned();
                        }
                        let mut tokens: Vec<_> = line.split_whitespace().collect();
                        let at = tokens
                            .iter()
                            .position(|token| *token == key)
                            .expect("translation key");
                        tokens[at + 1] = value;
                        tokens.join(" ")
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                assert_ne!(malformed, manifest);
                std::fs::write(&manifest_path, malformed).expect("write malformed pose");
                let error = FidelitySession::load(&fixture.0).err();
                assert!(
                    matches!(error, Some(SyntheticError::Pose(auga_core::PoseBuildError::NonFiniteTranslation { axis: found })) if found == axis),
                    "{error:?}"
                );
            }
        }
        std::fs::write(&manifest_path, manifest).expect("restore manifest");
        assert!(FidelitySession::load(&fixture.0).is_ok());
    }

    #[test]
    fn loader_rejects_frame_counts_over_the_limit() {
        let fixture = TempFixture::copy_committed("declared-frames-bound");
        let manifest_path = fixture.0.join("session.manifest");
        let manifest = std::fs::read_to_string(&manifest_path).expect("read manifest");
        std::fs::write(&manifest_path, manifest.replace("frames 3", "frames 4097"))
            .expect("write oversized frame declaration");
        let result = FidelitySession::load(&fixture.0);
        assert!(
            matches!(result, Err(SyntheticError::Parse(ref message)) if message.contains("exceeds the 4096-frame limit")),
            "got {result:?}"
        );

        let mut listed = String::from("resolution 160 160\n");
        for index in 0..=crate::synthetic::MAX_FIXTURE_FRAMES {
            listed.push_str(&format!(
                "frame {index} fx 1 fy 1 cx 0 cy 0 tx 0 ty 0 tz 0 qw 1 qx 0 qy 0 qz 0\n"
            ));
        }
        let error = parse_manifest(&listed).err();
        assert!(
            matches!(error, Some(SyntheticError::Parse(ref message)) if message.contains("exceeds the 4096-frame limit")),
            "got {error:?}"
        );
    }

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

    #[test]
    fn loader_rejects_manifest_frame_count_mismatch() {
        let fixture = TempFixture::copy_committed("frame-count");
        let manifest_path = fixture.0.join("session.manifest");
        let manifest = std::fs::read_to_string(&manifest_path).expect("read fixture manifest");
        std::fs::write(&manifest_path, manifest.replace("frames 3", "frames 4"))
            .expect("write mismatched fixture manifest");

        let result = FidelitySession::load(&fixture.0);
        assert!(
            matches!(result, Err(SyntheticError::Parse(ref message)) if message.contains("declares 4 frames") && message.contains("lists 3")),
            "loader should reject declared/listed frame-count mismatch, got {result:?}"
        );
    }

    #[test]
    fn loader_rejects_duplicate_frame_indexes() {
        let fixture = TempFixture::copy_committed("duplicate-index");
        let manifest_path = fixture.0.join("session.manifest");
        let manifest = std::fs::read_to_string(&manifest_path).expect("read fixture manifest");
        let first_frame = manifest.find("frame 0 ").expect("frame 0 entry");
        let manifest = format!(
            "{}{}",
            &manifest[..first_frame],
            manifest[first_frame..].replacen("frame 0 ", "frame 1 ", 1)
        );
        std::fs::write(&manifest_path, manifest).expect("write duplicate manifest");

        let result = FidelitySession::load(&fixture.0);
        assert!(
            matches!(result, Err(SyntheticError::Parse(ref message)) if message.contains("duplicate frame index 1")),
            "got {result:?}"
        );
    }

    #[test]
    fn loader_rejects_fixture_product_overflow() {
        let fixture = TempFixture::copy_committed("product-overflow");
        let manifest_path = fixture.0.join("session.manifest");
        let manifest = std::fs::read_to_string(&manifest_path).expect("read fixture manifest");
        std::fs::write(
            &manifest_path,
            manifest.replace("resolution 160 160", "resolution 4294967295 4294967295"),
        )
        .expect("write oversized dimensions");

        let result = FidelitySession::load(&fixture.0);
        assert!(
            matches!(result, Err(SyntheticError::Parse(ref message)) if message.contains("f32 byte size overflow")),
            "got {result:?}"
        );
    }

    #[test]
    fn loader_rejects_zero_dimensions() {
        let fixture = TempFixture::copy_committed("zero-dimensions");
        let manifest_path = fixture.0.join("session.manifest");
        let manifest = std::fs::read_to_string(&manifest_path).expect("read fixture manifest");
        std::fs::write(
            &manifest_path,
            manifest.replace("resolution 160 160", "resolution 0 160"),
        )
        .expect("write zero dimensions");

        let result = FidelitySession::load(&fixture.0);
        assert!(
            matches!(result, Err(SyntheticError::Parse(ref message)) if message.contains("dimensions must be nonzero")),
            "got {result:?}"
        );
    }

    #[test]
    fn depth_obs_rejects_oversized_dimensions() {
        let session = FidelitySession::load_committed().expect("fidelity fixture loads");
        let mut frame = session.frames[0].clone();
        frame.width = u32::MAX;
        frame.height = u32::MAX;
        let sigma = SigmaModel::truth().expect("truth sigma model");

        let result = frame.depth_obs(ProviderId::new(1), Timestamp::from_nanos(0), &sigma);
        assert!(
            matches!(result, Err(SyntheticError::Parse(ref message)) if message.contains("depth byte size overflow")),
            "got {result:?}"
        );
    }

    #[test]
    fn depth_obs_rejects_dimensions_its_buffers_do_not_fill() {
        let session = FidelitySession::load_committed().expect("fidelity fixture loads");
        let mut frame = session.frames[0].clone();
        // One pixel more than the frame's 160 x 160 buffers hold. Without the
        // check this returned an observation whose σ buffer outgrew its
        // depth, and 1e9 x 1 sized a 1e9-sample σ buffer before any refusal.
        frame.width = 160 * 160 + 1;
        frame.height = 1;
        let sigma = SigmaModel::truth().expect("truth sigma model");

        let result = frame.depth_obs(ProviderId::new(1), Timestamp::from_nanos(0), &sigma);
        assert!(
            matches!(result, Err(SyntheticError::Parse(ref message)) if message.contains("samples for 25601 pixels")),
            "got {result:?}"
        );
    }

    #[test]
    fn dem_scene_has_no_height_at_a_nan_coordinate() {
        let scene = DemScene::new(committed_analytic_dem().expect("dem loads"));
        assert!(scene.dem_height(0.0, 0.0).is_finite());
        // Clamped onto the footprint edge, still defined.
        for (x, y) in [
            (1e9, -1e9),
            (f64::INFINITY, 0.0),
            (0.0, f64::NEG_INFINITY),
            (f64::NEG_INFINITY, f64::INFINITY),
        ] {
            assert!(scene.dem_height(x, y).is_finite(), "({x}, {y}) clamps");
        }
        for (x, y) in [(f64::NAN, 0.0), (0.0, f64::NAN), (f64::NAN, f64::NAN)] {
            assert!(scene.dem_height(x, y).is_nan(), "({x}, {y}) has no height");
        }
    }

    #[test]
    fn dem_scene_clamps_into_a_footprint_narrower_than_the_nudge() {
        let root = std::env::temp_dir().join(format!(
            "auga-bench-dem-narrow-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&root).expect("create scratch dir");
        // One row, two columns over a 1 nm × 1 nm bed: both half-extents are
        // below the 1e-9 m nudge, so the clamp interval would be reversed.
        std::fs::write(
            root.join("dem.meta"),
            "rows 1\ncols 2\narena_x 1e-9\narena_y 1e-9\n",
        )
        .expect("write dem.meta");
        let payload: Vec<u8> = [0.25f64, 0.75]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        std::fs::write(root.join("dem.f64"), payload).expect("write dem.f64");
        let dem = Dem::load(&root);
        std::fs::remove_dir_all(&root).expect("remove scratch dir");
        assert!(!root.exists(), "scratch dir removed");
        let scene = DemScene::new(dem.expect("a positive footprint loads"));

        for (x, y) in [(0.0, 0.0), (1.0, -1.0), (f64::INFINITY, 0.0)] {
            let h = scene.dem_height(x, y);
            assert!(
                (h - 0.5).abs() < 1e-12,
                "({x}, {y}) clamps to the centre: {h}"
            );
        }
        assert!(scene.dem_height(f64::NAN, 0.0).is_nan());
    }

    #[test]
    fn run_fidelity_rejects_timestamp_overflow() {
        let session = FidelitySession::load_committed().expect("fidelity fixture loads");
        let dem = DemScene::new(committed_analytic_dem().expect("dem loads"));

        let result = run_fidelity(
            &session,
            &dem,
            &fidelity_matrix()[0],
            ProviderId::new(1),
            i64::MAX - 1,
            1,
            Duration::from_nanos(1),
        );
        assert!(
            matches!(result, Err(SyntheticError::Parse(ref message)) if message.contains("timestamp overflow")),
            "run_fidelity should reject timestamp overflow, got {result:?}"
        );
    }

    #[test]
    fn run_fidelity_rejects_nonpositive_step_only_for_multiple_frames() {
        let mut session = FidelitySession::load_committed().expect("fidelity fixture loads");
        let dem = DemScene::new(committed_analytic_dem().expect("dem loads"));

        for step in [0, -1] {
            let result = run_fidelity(
                &session,
                &dem,
                &fidelity_matrix()[0],
                ProviderId::new(1),
                0,
                step,
                Duration::from_nanos(1),
            );
            assert!(
                matches!(result, Err(SyntheticError::Parse(ref message)) if message.contains("stamp step must be positive")),
                "run_fidelity should reject step {step} for multiple frames, got {result:?}"
            );
        }

        session.frames.truncate(1);
        let result = run_fidelity(
            &session,
            &dem,
            &fidelity_matrix()[0],
            ProviderId::new(1),
            0,
            0,
            Duration::from_nanos(1),
        );
        assert!(
            result.is_ok(),
            "single-frame session should allow a zero step, got {result:?}"
        );
    }
}
