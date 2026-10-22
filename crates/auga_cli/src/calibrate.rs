//! Wand tip-offset calibration by pivot fit.
//!
//! The wand is a tracked rigid body whose tip sits at a fixed but unknown
//! offset `p` in the body frame. During calibration the tip rests on a fixed
//! but unknown world point `c` while the body pivots, so every tracked pose
//! `(R_i, t_i)` satisfies, up to tracking noise,
//!
//! ```text
//! R_i · p + t_i = c
//! ```
//!
//! which is linear in the joint unknowns `(p, c)`. This module solves that
//! least-squares problem — the algebraic form of the
//! "sphere fit": the tip traces a sphere of unknown centre `c` — over the
//! pose samples of one chosen body replayed from a recorded `AUGASES`
//! session, and reports the RMS of `‖R_i p + t_i − c‖` at the solution.
//! The acceptance gate is [`MAX_RMS_M`],
//! and there is no path that turns a failing residual into an accepted exit.
//!
//! # The solve, exactly
//!
//! Minimise `J(p, c) = Σ_i ‖R_i p + t_i − c‖²`. Stationarity in `c` gives
//! `c* = S̄ p + t̄` with `S̄ = (1/n) Σ R_i` and `t̄ = (1/n) Σ t_i`.
//! Substituting `c*` back leaves `J(p) = Σ_i ‖(R_i − S̄) p + (t_i − t̄)‖²`
//! with the 3×3 normal equation
//!
//! ```text
//! G p = h,   G = (1/n) Σ (R_i − S̄)ᵀ(R_i − S̄) = I − S̄ᵀS̄,
//!            h = −(1/n) Σ (R_i − S̄)ᵀ(t_i − t̄),
//! ```
//!
//! where `G = I − S̄ᵀS̄` uses `R_iᵀR_i = I` and `Σ (R_i − S̄) = 0`. Block
//! elimination of a least-squares normal system is exact, so whenever `G` is
//! invertible this `(p, c*)` **is** the joint 6-unknown least-squares
//! solution, not an approximation to it. `G` is solved through its
//! symmetric eigendecomposition, which doubles as the degeneracy detector.
//!
//! # Degeneracy detection
//!
//! `λ_min(G) = 1 − σ_max(S̄)²` (eigenvalues of `I − S̄ᵀS̄` are `1 − σ_j²`
//! of the singular values of `S̄`) measures how far the rotation set is from
//! sharing a fixed axis:
//!
//! - **one shared axis `u`**: `R_i u = u` for every `i`, so `S̄ u = u`,
//!   `σ_max = 1` and `λ_min(G) = 0` *exactly* — the component of `p` along
//!   `u` is unobservable, and the residual can be tiny while the tip is
//!   wrong by centimetres along `u`;
//! - **all rotations equal** (a special case of the above for every axis):
//!   `G = 0`, nothing about `p` is observable;
//! - **two samples**: the axis of the relative rotation `R_1ᵀR_2` is always
//!   shared, so `λ_min(G) = 0` again — two poses never determine a pivot.
//!
//! A solve with `λ_min(G) <` [`MIN_ROTATION_SPREAD`] is therefore refused
//! with a named reason ([`CalibrateError::DegenerateRotations`]), never
//! returned as a small-residual success. At the floor, per-sample tracking
//! noise of RMS ε amplifies into a worst-axis tip-offset error of at most
//! about `ε / √λ_min` (the reduced stacked matrix has smallest singular
//! value `√(n·λ_min)`), i.e. ≤ ~7 ε at `λ_min = 0.02` — bounded, and small
//! against the centimetres a single-axis pivot can silently hide.

use std::io::{self, Write};
use std::path::Path;

use auga_core::{Body, BodyId, Pose, RigidBodySample, SessionEvent, Timestamp, World};
use auga_io::session::SessionReplayer;
use nalgebra::{Matrix3, SymmetricEigen, Vector3};

/// Acceptance threshold on the RMS pivot residual, metres. A fit above it is rejected with a nonzero exit; no flag
/// overrides it.
pub const MAX_RMS_M: f64 = 0.5e-3;

/// Fewest samples a pivot solve accepts. Three is the count below which the
/// 6-unknown problem cannot be determined even by generic rotations (two
/// poses always share the relative-rotation axis); real degeneracy among
/// `n ≥ 3` samples is caught by [`MIN_ROTATION_SPREAD`] instead.
pub const MIN_SAMPLES: usize = 3;

/// Floor on the rotation-spread measure `λ_min(I − S̄ᵀS̄)` below which the
/// configuration is refused as degenerate (see the [module docs](self)).
///
/// `0` exactly for a shared-axis pivot; `1` for rotations spread uniformly
/// over SO(3). At this floor the worst-axis noise amplification into the
/// tip offset is ≈ `1/√0.02` ≈ 7× the per-sample noise.
pub const MIN_ROTATION_SPREAD: f64 = 0.02;

/// Iteration cap for the 3×3 symmetric eigendecomposition; far beyond what
/// a 3×3 Jacobi/QL sweep needs, so hitting it is reported as a numerical
/// failure rather than looping forever.
const EIGEN_MAX_ITER: usize = 256;

/// An accepted-or-not pivot fit: the solution and its evidence. Acceptance
/// itself is the caller's comparison of [`rms_m`](Self::rms_m) against
/// [`MAX_RMS_M`] — the solve reports, the gate decides.
#[derive(Debug, Clone, Copy)]
pub struct PivotFit {
    /// Fitted tip offset `p` in the body frame, metres.
    pub tip_offset_m: [f64; 3],
    /// Fitted pivot point `c` in the world frame, metres.
    pub pivot_world_m: [f64; 3],
    /// Number of pose samples the fit used.
    pub sample_count: usize,
    /// RMS of `‖R_i p + t_i − c‖` at the solution, metres.
    pub rms_m: f64,
    /// The rotation-spread measure `λ_min(I − S̄ᵀS̄)` the solve was gated
    /// on; reported so a near-floor calibration is visible as such.
    pub rotation_spread: f64,
}

impl PivotFit {
    /// Whether the fit meets the acceptance gate
    /// ([`rms_m`](Self::rms_m) ≤ [`MAX_RMS_M`]).
    #[must_use]
    pub fn accepted(&self) -> bool {
        self.rms_m <= MAX_RMS_M
    }
}

/// Why a wand-pivot calibration produced no accepted tip offset.
///
/// Every refusal is named; a degenerate configuration is never folded into
/// a small-residual success, and a failing residual is never folded into an
/// accepted exit.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum CalibrateError {
    /// Fewer pose samples than the pivot problem determines.
    #[error(
        "refused: {found} pose sample(s) for the chosen body, but a pivot \
         solve needs at least {MIN_SAMPLES} — record a longer pivot"
    )]
    TooFewSamples {
        /// Samples actually available.
        found: usize,
    },
    /// The poses pivot about (at most) a single fixed axis, so the tip
    /// offset is unobservable along it — the residual would be small and
    /// the answer wrong.
    #[error(
        "refused: degenerate pivot — rotation spread {spread:.3e} is below \
         the {MIN_ROTATION_SPREAD:.0e} floor, so the poses rotate about (at \
         most) one axis and the tip offset is unobservable along it; sweep \
         the wand over more than one axis and re-record"
    )]
    DegenerateRotations {
        /// The measured `λ_min(I − S̄ᵀS̄)`.
        spread: f64,
    },
    /// A pose sample carries a non-finite translation; nothing is fitted
    /// from data that is not a measurement.
    #[error("refused: pose sample {index} has a non-finite translation")]
    NonFiniteSample {
        /// Zero-based index of the offending sample.
        index: usize,
    },
    /// The eigendecomposition did not converge — numerically implausible
    /// for a 3×3 symmetric matrix, reported rather than looped on.
    #[error("numerical failure: symmetric eigendecomposition did not converge")]
    NumericalFailure,
    /// The session replays no pose sample for the requested body at all.
    #[error(
        "body {} has no pose samples in this session (bodies present: {seen})",
        .body.get()
    )]
    BodyNotFound {
        /// The body that was requested.
        body: BodyId,
        /// Comma-separated ids of the bodies that do appear, or `"none"`;
        /// at most 32 ids, then `…`.
        seen: String,
    },
    /// The allocator could not hold a session-sized working set.
    #[error("refused: cannot allocate {count} {what}")]
    AllocationFailed {
        /// What was being allocated.
        what: &'static str,
        /// How many elements were requested.
        count: usize,
    },
    /// The fit solved but misses the acceptance gate. The CLI reports and rejects it; it is
    /// never accepted.
    #[error(
        "tip calibration rejected: RMS pivot residual {:.4} mm exceeds the \
         {:.1} mm acceptance threshold over {samples} samples",
        .rms_m * 1e3,
        MAX_RMS_M * 1e3
    )]
    ResidualAboveThreshold {
        /// The RMS residual actually achieved, metres.
        rms_m: f64,
        /// Samples the fit used.
        samples: usize,
    },
    /// The session file could not be read.
    #[error("cannot read session {path}: {message}")]
    SessionRead {
        /// The path that failed.
        path: String,
        /// The underlying I/O error.
        message: String,
    },
    /// The session bytes are not a valid `AUGASES` container.
    #[error("invalid session {path}: {message}")]
    SessionFormat {
        /// The path that failed.
        path: String,
        /// The container error.
        message: String,
    },
}

/// Solves the pivot least-squares problem over `poses` (see the
/// [module docs](self) for the mathematics).
///
/// Pure and deterministic: no clock, no RNG, no I/O — the CLI seam calls
/// it, tests attack it directly.
///
/// # Errors
///
/// [`CalibrateError::TooFewSamples`], [`CalibrateError::NonFiniteSample`],
/// [`CalibrateError::DegenerateRotations`],
/// [`CalibrateError::NumericalFailure`] or
/// [`CalibrateError::AllocationFailed`]. The residual gate is deliberately
/// **not** applied here — the solve reports the fit, the caller applies
/// [`MAX_RMS_M`] — so a rejected fit can still be inspected.
pub fn solve_pivot(poses: &[Pose<Body, World>]) -> Result<PivotFit, CalibrateError> {
    let n = poses.len();
    if n < MIN_SAMPLES {
        return Err(CalibrateError::TooFewSamples { found: n });
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "sample counts are far below 2^52"
    )]
    let n_f = n as f64;

    let mut samples: Vec<(Matrix3<f64>, Vector3<f64>)> = Vec::new();
    samples
        .try_reserve_exact(n)
        .map_err(|_| CalibrateError::AllocationFailed {
            what: "pivot sample(s)",
            count: n,
        })?;
    let mut s_bar = Matrix3::zeros();
    let mut t_bar = Vector3::zeros();
    for (index, pose) in poses.iter().enumerate() {
        let t = Vector3::from(pose.translation());
        if !(t.x.is_finite() && t.y.is_finite() && t.z.is_finite()) {
            return Err(CalibrateError::NonFiniteSample { index });
        }
        let r = rotation_matrix(pose);
        s_bar += r;
        t_bar += t;
        samples.push((r, t));
    }
    s_bar /= n_f;
    t_bar /= n_f;

    // G = I − S̄ᵀS̄, symmetric positive semidefinite; its smallest
    // eigenvalue is the observability measure (module docs).
    let g = Matrix3::identity() - s_bar.transpose() * s_bar;
    let eigen = SymmetricEigen::try_new(g, f64::EPSILON, EIGEN_MAX_ITER)
        .ok_or(CalibrateError::NumericalFailure)?;
    let spread = eigen.eigenvalues.min();
    if !(spread.is_finite() && spread >= MIN_ROTATION_SPREAD) {
        return Err(CalibrateError::DegenerateRotations { spread });
    }

    // h = −(1/n) Σ (R_i − S̄)ᵀ (t_i − t̄)
    let mut h = Vector3::zeros();
    for (r, t) in &samples {
        h -= (r - s_bar).transpose() * (t - t_bar);
    }
    h /= n_f;

    // p = Q Λ⁻¹ Qᵀ h — every eigenvalue is ≥ MIN_ROTATION_SPREAD here, so
    // the inversion is conditioned by construction, not by luck.
    let qt_h = eigen.eigenvectors.transpose() * h;
    let scaled = Vector3::new(
        qt_h.x / eigen.eigenvalues.x,
        qt_h.y / eigen.eigenvalues.y,
        qt_h.z / eigen.eigenvalues.z,
    );
    let p = eigen.eigenvectors * scaled;
    let c = s_bar * p + t_bar;

    let mut sum_sq = 0.0;
    for (r, t) in &samples {
        sum_sq += (r * p + t - c).norm_squared();
    }
    let rms_m = (sum_sq / n_f).sqrt();
    if !rms_m.is_finite() {
        return Err(CalibrateError::NumericalFailure);
    }

    Ok(PivotFit {
        tip_offset_m: p.into(),
        pivot_world_m: c.into(),
        sample_count: n,
        rms_m,
        rotation_spread: spread,
    })
}

/// The rotation matrix of a pose, column by column: `R e_j` is column `j`.
fn rotation_matrix(pose: &Pose<Body, World>) -> Matrix3<f64> {
    Matrix3::from_columns(&[
        Vector3::from(pose.transform_vector([1.0, 0.0, 0.0])),
        Vector3::from(pose.transform_vector([0.0, 1.0, 0.0])),
        Vector3::from(pose.transform_vector([0.0, 0.0, 1.0])),
    ])
}

/// Collects the pose samples of `body` from a replayed session, in the
/// container's canonical event order.
///
/// Tracking-invalid frames are already absent by the seam contract, so every sample present
/// is a tracking-valid measurement.
///
/// # Errors
///
/// [`CalibrateError::BodyNotFound`] when the session replays no pose sample
/// for `body` at all; the error names the bodies that do appear so a wrong
/// `--body` is a one-look fix. [`CalibrateError::AllocationFailed`] when the
/// allocator cannot hold the body's samples.
pub fn wand_poses(
    replayer: &SessionReplayer,
    body: BodyId,
) -> Result<Vec<Pose<Body, World>>, CalibrateError> {
    let samples = body_samples(replayer, body).count();
    if samples == 0 {
        return Err(CalibrateError::BodyNotFound {
            body,
            seen: bodies_present(replayer),
        });
    }
    let mut poses = Vec::new();
    poses
        .try_reserve_exact(samples)
        .map_err(|_| CalibrateError::AllocationFailed {
            what: "pose sample(s) for the chosen body",
            count: samples,
        })?;
    poses.extend(body_samples(replayer, body).map(|(_, sample)| sample.pose));
    Ok(poses)
}

/// Every pose sample of `body` in replay order, with the stamp of the
/// observation record that carries it.
pub(crate) fn body_samples(
    replayer: &SessionReplayer,
    body: BodyId,
) -> impl Iterator<Item = (Timestamp, &RigidBodySample)> + '_ {
    replayer
        .events()
        .iter()
        .filter_map(|event| match event {
            SessionEvent::Observation(obs) => match &obs.payload {
                auga_core::Payload::Poses(samples) => Some((obs.stamp, samples)),
                _ => None,
            },
            _ => None,
        })
        .flat_map(|(stamp, samples)| samples.iter().map(move |sample| (stamp, sample)))
        .filter(move |(_, sample)| sample.body == body)
}

/// Most body ids a body-not-found refusal lists.
pub(crate) const MAX_LISTED_BODIES: usize = 32;

/// The ids of the bodies the session carries pose samples for, ascending
/// and comma-separated: `"none"` when there are none, and the smallest
/// [`MAX_LISTED_BODIES`] followed by `…` when there are more, so the
/// refusal's size does not grow with the session.
pub(crate) fn bodies_present(replayer: &SessionReplayer) -> String {
    let mut seen = std::collections::BTreeSet::new();
    let mut more = false;
    for event in replayer.events() {
        if let SessionEvent::Observation(obs) = event
            && let auga_core::Payload::Poses(samples) = &obs.payload
        {
            for sample in samples {
                seen.insert(sample.body.get());
                if seen.len() > MAX_LISTED_BODIES {
                    seen.pop_last();
                    more = true;
                }
            }
        }
    }
    if seen.is_empty() {
        return "none".to_owned();
    }
    let mut listed = seen
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    if more {
        listed.push_str(", …");
    }
    listed
}

/// Solves the wand pivot from raw session bytes and applies the acceptance
/// gate: the composition the CLI runs, separated from `main` so tests can
/// drive it without a process.
///
/// # Errors
///
/// Everything [`wand_poses`] and [`solve_pivot`] refuse, plus
/// [`CalibrateError::SessionFormat`] for bytes that are not a valid
/// container and [`CalibrateError::ResidualAboveThreshold`] for a fit that
/// misses [`MAX_RMS_M`].
pub fn calibrate_wand_pivot(
    session_bytes: &[u8],
    path: &Path,
    body: BodyId,
) -> Result<PivotFit, CalibrateError> {
    let replayer =
        SessionReplayer::open(session_bytes).map_err(|e| CalibrateError::SessionFormat {
            path: path.display().to_string(),
            message: e.to_string(),
        })?;
    let poses = wand_poses(&replayer, body)?;
    let fit = solve_pivot(&poses)?;
    if !fit.accepted() {
        return Err(CalibrateError::ResidualAboveThreshold {
            rms_m: fit.rms_m,
            samples: fit.sample_count,
        });
    }
    Ok(fit)
}

/// The `auga calibrate wand-pivot` entry point: reads the session file,
/// calibrates, prints an accepted fit to `out`, and — when `output` is
/// given — writes the pivot artifact ([`crate::pivot_artifact`]).
///
/// The artifact is written **only on acceptance**: every refusal and
/// rejection returns before the write, so an artifact's existence implies
/// an accepted fit.
///
/// # Errors
///
/// Every [`CalibrateError`] and, on the `--output` path, every
/// [`crate::pivot_artifact::ArtifactError`], rendered to the `String` that
/// `main` puts on stderr with a nonzero exit.
pub fn run_wand_pivot(
    session: &Path,
    body: BodyId,
    output: Option<&Path>,
    out: &mut dyn Write,
) -> Result<(), String> {
    let bytes = std::fs::read(session).map_err(|e| {
        CalibrateError::SessionRead {
            path: session.display().to_string(),
            message: e.to_string(),
        }
        .to_string()
    })?;
    // The single acceptance path: `calibrate_wand_pivot` applies the gate;
    // an `Ok` fit here is an accepted fit by construction.
    let fit = calibrate_wand_pivot(&bytes, session, body).map_err(|e| e.to_string())?;
    if let Some(path) = output {
        // Reopening the already-validated bytes cannot fail differently;
        // mapped anyway rather than unwrapped.
        let replayer = SessionReplayer::open(&bytes).map_err(|e| {
            CalibrateError::SessionFormat {
                path: session.display().to_string(),
                message: e.to_string(),
            }
            .to_string()
        })?;
        let artifact = crate::pivot_artifact::PivotArtifact::from_accepted(&fit, body, &replayer)
            .map_err(|e| e.to_string())?;
        let text = artifact.to_toml().map_err(|e| e.to_string())?;
        write_artifact(path, |file| file.write_all(text.as_bytes()))?;
    }
    let [px, py, pz] = fit.tip_offset_m;
    let [cx, cy, cz] = fit.pivot_world_m;
    writeln!(out, "wand pivot calibration: accepted")
        .and_then(|()| writeln!(out, "  body:                   {}", body.get()))
        .and_then(|()| writeln!(out, "  samples:                {}", fit.sample_count))
        .and_then(|()| {
            writeln!(
                out,
                "  tip offset (body, m):   [{px:+.6}, {py:+.6}, {pz:+.6}]"
            )
        })
        .and_then(|()| {
            writeln!(
                out,
                "  pivot point (world, m): [{cx:+.6}, {cy:+.6}, {cz:+.6}]"
            )
        })
        .and_then(|()| {
            writeln!(
                out,
                "  rms residual:           {:.4} mm (threshold {:.1} mm)",
                fit.rms_m * 1e3,
                MAX_RMS_M * 1e3
            )
        })
        .and_then(|()| {
            writeln!(
                out,
                "  rotation spread:        {:.3} (refusal floor {MIN_ROTATION_SPREAD})",
                fit.rotation_spread
            )
        })
        .and_then(|()| {
            if let Some(path) = output {
                writeln!(out, "  artifact written:       {}", path.display())
            } else {
                Ok(())
            }
        })
        .map_err(|e| e.to_string())
}

/// Writes the new pivot artifact at `path` through
/// [`crate::write_new_file`]: created without replacing anything, synced
/// before success, and on a failed write or sync left in place and named rather than removed by path.
fn write_artifact(
    path: &Path,
    write: impl FnOnce(&mut dyn Write) -> io::Result<()>,
) -> Result<(), String> {
    crate::write_new_file(path, write)
        .map_err(|e| format!("cannot write pivot artifact {}: {e}", path.display()))
}

#[cfg(test)]
mod output_cleanup_tests {
    use std::io;

    #[test]
    fn failed_pivot_write_leaves_partial_file_and_names_it() {
        let path = std::env::temp_dir().join(format!(
            "auga-pivot-write-failure-{}-{}.toml",
            std::process::id(),
            std::thread::current().name().unwrap_or("test")
        ));
        let result = super::write_artifact(&path, |file| {
            file.write_all(b"partial")?;
            Err(io::Error::other("injected writer failure"))
        });
        let shown = path.display().to_string();
        assert_eq!(
            result.expect_err("injected writer fails"),
            format!(
                "cannot write pivot artifact {shown}: injected writer failure; a partial \
                 file remains at {shown} and must be removed before retrying"
            )
        );
        assert_eq!(
            std::fs::read(&path).expect("the partial artifact remains"),
            b"partial"
        );
        std::fs::remove_file(&path).expect("remove test output");
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "tests may panic on a failed contract")]

    use auga_core::config::ConfigHash;
    use auga_core::{
        Observation, Payload, Recorder, RigidBodySample, Rotation, SourceId, Timestamp,
    };
    use auga_io::session::{SessionHeader, SessionRecorder};
    use nalgebra::{Matrix3, Matrix6, Vector3, Vector6};

    use super::*;

    /// The wand body id used throughout; `9` is the decoy body.
    const WAND: u32 = 3;

    /// A deterministic LCG (Knuth MMIX constants) for reproducible synthetic
    /// noise: seeded, no `rand`, no wall clock.
    struct Lcg(u64);

    impl Lcg {
        /// A uniform draw in `[-1, 1)`.
        fn next_unit(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            #[allow(clippy::cast_precision_loss, reason = "53-bit mantissa fill")]
            let unit = (self.0 >> 11) as f64 / (1u64 << 53) as f64;
            2.0 * unit - 1.0
        }
    }

    /// A wand pose from an axis-angle rotation and a world translation.
    fn pose(axis: [f64; 3], angle: f64, t: [f64; 3]) -> Pose<Body, World> {
        Pose::from_parts(
            BodyId::new(WAND),
            (),
            t,
            Rotation::from_axis_angle(axis, angle).unwrap(),
        )
        .expect("finite pose")
    }

    /// `n` well-spread rotations (Fibonacci-sphere axes, varying angles).
    fn spread_rotations(n: usize) -> Vec<Rotation> {
        let golden = core::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
        (0..n)
            .map(|i| {
                #[allow(clippy::cast_precision_loss, reason = "small test counts")]
                let k = i as f64;
                #[allow(clippy::cast_precision_loss, reason = "small test counts")]
                let n_f = n as f64;
                // Axes over the unit sphere, angles sweeping 0.4..1.4 rad.
                let z = 1.0 - 2.0 * (k + 0.5) / n_f;
                let r = (1.0 - z * z).sqrt();
                let phi = golden * k;
                let axis = [r * phi.cos(), r * phi.sin(), z];
                let angle = 0.4 + (k / n_f);
                Rotation::from_axis_angle(axis, angle).unwrap()
            })
            .collect()
    }

    /// Exact synthetic pivot: poses whose translations satisfy
    /// `t_i = c − R_i p` exactly, plus per-axis noise of scale `noise`
    /// (metres) when nonzero.
    fn pivot_poses(p: [f64; 3], c: [f64; 3], n: usize, noise: f64) -> Vec<Pose<Body, World>> {
        let mut rng = Lcg(0x5eed_1234_5678_9abc);
        spread_rotations(n)
            .into_iter()
            .map(|rot| {
                let rp = rot.rotate_vector(p);
                let mut t = [c[0] - rp[0], c[1] - rp[1], c[2] - rp[2]];
                if noise != 0.0 {
                    for value in &mut t {
                        *value += noise * rng.next_unit();
                    }
                }
                Pose::from_parts(BodyId::new(WAND), (), t, rot).expect("finite pose")
            })
            .collect()
    }

    /// Ground truth used by most tests: a realistic ~25 cm wand tip.
    const P_TRUE: [f64; 3] = [0.123_4, -0.056_7, 0.210_0];
    const C_TRUE: [f64; 3] = [1.5, -2.25, 0.8];

    /// 1. Exact recovery: zero noise, well-spread rotations → `p` and `c`
    ///    to 1e-10 m, residual ≈ 0, accepted.
    ///
    /// Tolerance argument: the reduced normal matrix is conditioned by the
    /// asserted spread (λ_min ≥ 0.3 here, condition number ≤ ~7), values
    /// are O(1 m), so the f64 solve error is O(κ·ε_machine) ≈ 1e-15 m;
    /// 1e-10 m leaves four orders of headroom while sitting six orders
    /// below the 0.5 mm acceptance quantity.
    #[test]
    fn exact_pivot_recovers_offset_to_numerical_precision() {
        let fit = solve_pivot(&pivot_poses(P_TRUE, C_TRUE, 60, 0.0)).unwrap();
        for axis in 0..3 {
            assert!(
                (fit.tip_offset_m[axis] - P_TRUE[axis]).abs() < 1e-10,
                "{fit:?}"
            );
            assert!(
                (fit.pivot_world_m[axis] - C_TRUE[axis]).abs() < 1e-10,
                "{fit:?}"
            );
        }
        assert!(fit.rms_m < 1e-12, "{fit:?}");
        assert!(fit.accepted(), "{fit:?}");
        assert_eq!(fit.sample_count, 60);
        // The well-spread configuration sits far above the refusal floor —
        // the degeneracy gate is not riding the edge on good data.
        assert!(fit.rotation_spread > 0.3, "{fit:?}");
    }

    /// The RMS acceptance boundary is inclusive: a fit exactly at the
    /// documented threshold is accepted.
    #[test]
    fn fit_at_residual_threshold_is_accepted() {
        let fit = PivotFit {
            tip_offset_m: P_TRUE,
            pivot_world_m: C_TRUE,
            sample_count: MIN_SAMPLES,
            rms_m: MAX_RMS_M,
            rotation_spread: MIN_ROTATION_SPREAD,
        };

        assert!(fit.accepted());
    }

    /// The reduced 3×3 solve equals the joint 6-unknown least squares: the
    /// block-elimination claim, checked against an independently built 6×6
    /// normal system `[[I, −S̄ᵀ], [−S̄, I]] (p, c) = (−mean RᵢᵀtᵢT, t̄)`.
    #[test]
    fn reduced_solve_equals_joint_six_by_six_normal_equations() {
        let poses = pivot_poses(P_TRUE, C_TRUE, 40, 5e-4);
        let fit = solve_pivot(&poses).unwrap();

        let n = poses.len();
        #[allow(clippy::cast_precision_loss, reason = "small test counts")]
        let n_f = n as f64;
        let mut s_bar = Matrix3::zeros();
        let mut rhs_top = Vector3::zeros();
        let mut t_bar = Vector3::zeros();
        for pose in &poses {
            let r = super::rotation_matrix(pose);
            let t = Vector3::from(pose.translation());
            s_bar += r / n_f;
            rhs_top -= r.transpose() * t / n_f;
            t_bar += t / n_f;
        }
        let mut m = Matrix6::identity();
        m.fixed_view_mut::<3, 3>(0, 3)
            .copy_from(&(-s_bar.transpose()));
        m.fixed_view_mut::<3, 3>(3, 0).copy_from(&(-s_bar));
        let mut b = Vector6::zeros();
        b.fixed_rows_mut::<3>(0).copy_from(&rhs_top);
        b.fixed_rows_mut::<3>(3).copy_from(&t_bar);
        let x = m.lu().solve(&b).unwrap();

        for axis in 0..3 {
            assert!(
                (fit.tip_offset_m[axis] - x[axis]).abs() < 1e-10,
                "{fit:?} vs {x}"
            );
            assert!(
                (fit.pivot_world_m[axis] - x[axis + 3]).abs() < 1e-10,
                "{fit:?} vs {x}"
            );
        }
    }

    /// 2a. Noise behaves: the reported RMS grows monotonically with the
    ///     injected noise scale, below-threshold noise stays accepted, and
    ///     above-threshold noise is not accepted.
    #[test]
    fn residual_is_monotone_in_noise_and_gates_at_half_a_millimetre() {
        let rms_at = |noise: f64| solve_pivot(&pivot_poses(P_TRUE, C_TRUE, 80, noise)).unwrap();

        let small = rms_at(1e-5);
        let medium = rms_at(1e-4);
        let large = rms_at(5e-3);
        assert!(small.rms_m > 0.0);
        assert!(
            small.rms_m < medium.rms_m,
            "{} {}",
            small.rms_m,
            medium.rms_m
        );
        assert!(
            medium.rms_m < large.rms_m,
            "{} {}",
            medium.rms_m,
            large.rms_m
        );

        assert!(small.accepted(), "rms {}", small.rms_m);
        assert!(medium.accepted(), "rms {}", medium.rms_m);
        assert!(!large.accepted(), "rms {}", large.rms_m);
        assert!(large.rms_m > MAX_RMS_M);
    }

    /// The rejection is a named error on the calibration path, not just
    /// a bool: the documented error behaviour at the API seam.
    #[test]
    fn above_threshold_fit_is_rejected_with_the_residual_named() {
        let bytes = session_bytes(&pivot_poses(P_TRUE, C_TRUE, 80, 5e-3));
        let err = calibrate_wand_pivot(&bytes, Path::new("noisy"), BodyId::new(WAND)).unwrap_err();
        match err {
            CalibrateError::ResidualAboveThreshold { rms_m, samples } => {
                assert!(rms_m > MAX_RMS_M);
                assert_eq!(samples, 80);
            }
            other => panic!("expected ResidualAboveThreshold, got {other:?}"),
        }
    }

    /// 3a. Single-axis pivot refused **although its residual would pass**:
    ///     the data is exactly consistent (a naive fit would report ≈ 0
    ///     residual), and the tip offset is provably unobservable along the
    ///     axis (shifting `p` and `c` by 5 cm along it leaves the data
    ///     exactly consistent too) — so the refusal is doing real work, not
    ///     riding on the threshold.
    #[test]
    fn single_axis_pivot_is_refused_despite_a_passing_residual() {
        let axis = [0.0, 0.0, 1.0];
        let n = 50;
        let poses: Vec<Pose<Body, World>> = (0..n)
            .map(|i| {
                #[allow(clippy::cast_precision_loss, reason = "small test counts")]
                let angle = 2.0 * core::f64::consts::PI * (i as f64) / (n as f64);
                let rot = Rotation::from_axis_angle(axis, angle).unwrap();
                let rp = rot.rotate_vector(P_TRUE);
                pose(
                    axis,
                    angle,
                    [C_TRUE[0] - rp[0], C_TRUE[1] - rp[1], C_TRUE[2] - rp[2]],
                )
            })
            .collect();

        // The data admits an exact fit — and admits it for a whole family
        // of tip offsets differing by centimetres along the axis.
        for shift in [0.0, 0.05] {
            let p_shifted = [P_TRUE[0], P_TRUE[1], P_TRUE[2] + shift];
            let c_shifted = [C_TRUE[0], C_TRUE[1], C_TRUE[2] + shift];
            for pose in &poses {
                let world_tip = pose.transform_point(p_shifted);
                for axis in 0..3 {
                    assert!((world_tip[axis] - c_shifted[axis]).abs() < 1e-12);
                }
            }
        }

        // So the solver must refuse, by name, not accept a tiny residual.
        match solve_pivot(&poses).unwrap_err() {
            CalibrateError::DegenerateRotations { spread } => {
                assert!(spread < 1e-9, "spread {spread}");
            }
            other => panic!("expected DegenerateRotations, got {other:?}"),
        }
    }

    /// 3b. Near-degenerate is refused too: a single-axis pivot with a small
    ///     axis wobble (±1°) stays below the spread floor.
    #[test]
    fn near_single_axis_wobble_is_still_refused() {
        let n = 50;
        let poses: Vec<Pose<Body, World>> = (0..n)
            .map(|i| {
                #[allow(clippy::cast_precision_loss, reason = "small test counts")]
                let k = i as f64;
                let wobble = 0.017 * (k * 1.7).sin();
                let axis = [wobble.sin(), 0.0, wobble.cos()];
                #[allow(clippy::cast_precision_loss, reason = "small test counts")]
                let angle = 2.0 * core::f64::consts::PI * k / (n as f64);
                let rot = Rotation::from_axis_angle(axis, angle).unwrap();
                let rp = rot.rotate_vector(P_TRUE);
                Pose::from_parts(
                    BodyId::new(WAND),
                    (),
                    [C_TRUE[0] - rp[0], C_TRUE[1] - rp[1], C_TRUE[2] - rp[2]],
                    rot,
                )
                .expect("finite pose")
            })
            .collect();
        assert!(matches!(
            solve_pivot(&poses).unwrap_err(),
            CalibrateError::DegenerateRotations { .. }
        ));
    }

    /// 3c. Too few samples refused by count with its own name — zero, one,
    ///     and two (two poses are *always* degenerate, but the count check
    ///     names the actionable cause first).
    #[test]
    fn too_few_samples_are_refused_by_name() {
        let poses = pivot_poses(P_TRUE, C_TRUE, 8, 0.0);
        for n in 0..MIN_SAMPLES {
            assert_eq!(
                solve_pivot(&poses[..n]).unwrap_err(),
                CalibrateError::TooFewSamples { found: n },
            );
        }
    }

    /// The minimum accepted sample count succeeds when its three rotations
    /// are well-conditioned; the count floor is inclusive.
    #[test]
    fn exactly_minimum_well_conditioned_samples_are_accepted() {
        let poses = pivot_poses(P_TRUE, C_TRUE, MIN_SAMPLES, 0.0);

        let fit = solve_pivot(&poses).unwrap();

        assert_eq!(fit.sample_count, MIN_SAMPLES);
        assert!(fit.rotation_spread >= MIN_ROTATION_SPREAD, "{fit:?}");
        assert!(fit.rms_m < 1e-12, "{fit:?}");
    }

    /// 3d. All-identical rotations (a static wand) are refused as
    ///     degenerate even with plenty of samples.
    #[test]
    fn identical_rotations_are_refused_as_degenerate() {
        let poses: Vec<Pose<Body, World>> = (0..20)
            .map(|_| pose([1.0, 0.0, 0.0], 0.7, [1.0, 2.0, 3.0]))
            .collect();
        assert!(matches!(
            solve_pivot(&poses).unwrap_err(),
            CalibrateError::DegenerateRotations { .. }
        ));
    }

    /// A non-finite translation is refused by index, never fitted through.
    #[test]
    fn non_finite_translation_is_refused() {
        let mut poses = pivot_poses(P_TRUE, C_TRUE, 10, 0.0);
        // Constructors and composition refuse non-finite translations;
        // inversion is still infallible, and rotating the finite
        // translation (MAX, MAX, 0) by a quarter turn about z reaches
        // (-MAX·sqrt 2, ...) — not finite. That is the remaining route to a
        // non-finite pose sample, so the solver's own check stays tested.
        let offset =
            Pose::<World, World>::from_parts((), (), [f64::MAX, 0.0, 0.0], Rotation::identity())
                .expect("finite offset");
        assert!(matches!(
            pose([0.0, 1.0, 0.0], 0.5, [f64::MAX, 0.0, 0.0]).then(&offset),
            Err(auga_core::Error::NonFiniteComposition)
        ));
        let world_from_body = Pose::<World, Body>::from_parts(
            (),
            BodyId::new(WAND),
            [f64::MAX, f64::MAX, 0.0],
            Rotation::from_axis_angle([0.0, 0.0, 1.0], core::f64::consts::FRAC_PI_4).unwrap(),
        )
        .expect("finite pose");
        poses[7] = world_from_body.inverse();
        assert!(!poses[7].translation().iter().all(|c| c.is_finite()));
        assert_eq!(
            solve_pivot(&poses).unwrap_err(),
            CalibrateError::NonFiniteSample { index: 7 },
        );
    }

    /// World-frame equivariance: translating every sample by `d` moves the
    /// pivot by `d` and leaves the body-frame tip offset unchanged.
    #[test]
    fn tip_offset_is_invariant_under_world_translation() {
        let poses = pivot_poses(P_TRUE, C_TRUE, 40, 1e-4);
        let d = [10.0, -7.0, 3.5];
        let shifted: Vec<Pose<Body, World>> = poses
            .iter()
            .map(|pose| {
                let t = pose.translation();
                Pose::from_parts(
                    BodyId::new(WAND),
                    (),
                    [t[0] + d[0], t[1] + d[1], t[2] + d[2]],
                    pose.rotation(),
                )
                .expect("finite pose")
            })
            .collect();
        let base = solve_pivot(&poses).unwrap();
        let moved = solve_pivot(&shifted).unwrap();
        for (axis, shift) in d.iter().enumerate() {
            assert!((moved.tip_offset_m[axis] - base.tip_offset_m[axis]).abs() < 1e-9);
            assert!((moved.pivot_world_m[axis] - (base.pivot_world_m[axis] + shift)).abs() < 1e-9);
        }
        assert!((moved.rms_m - base.rms_m).abs() < 1e-12);
    }

    // -- session plumbing -------------------------------------------------

    /// Records `poses` as the wand body (plus decoy body 9 pose samples and
    /// an interleaved two-sample event) through the real `SessionRecorder`.
    fn session_bytes(poses: &[Pose<Body, World>]) -> Vec<u8> {
        let header = SessionHeader::new(ConfigHash::from_bytes([0; 32]), String::new());
        let mut recorder = SessionRecorder::new(header).unwrap();
        for (i, pose) in poses.iter().enumerate() {
            let stamp = Timestamp::from_nanos(1_000_000 * i as i64);
            let wand_sample = RigidBodySample {
                body: BodyId::new(WAND),
                stamp,
                pose: *pose,
                mean_marker_error: 1.0e-4,
            };
            // The decoy body rides in the same event vector for even
            // events and its own event for odd ones — extraction must
            // filter by body, not by event shape.
            let decoy_sample = RigidBodySample {
                body: BodyId::new(9),
                stamp,
                pose: Pose::from_parts(BodyId::new(9), (), [0.0, 0.0, 1.0], Rotation::identity())
                    .expect("finite pose"),
                mean_marker_error: 2.0e-4,
            };
            let payloads: Vec<Vec<RigidBodySample>> = if i % 2 == 0 {
                vec![vec![wand_sample, decoy_sample]]
            } else {
                vec![vec![wand_sample], vec![decoy_sample]]
            };
            for (j, samples) in payloads.into_iter().enumerate() {
                recorder
                    .record(&SessionEvent::Observation(Observation {
                        source: SourceId::new(1),
                        seq: (2 * i + j) as u64,
                        stamp,
                        payload: Payload::Poses(samples),
                    }))
                    .unwrap();
            }
        }
        recorder.finish().unwrap()
    }

    /// 4a. The real container round-trip: record with `SessionRecorder`,
    ///     replay with `SessionReplayer`, solve from the replayed events —
    ///     the recovered fit matches both the direct solve and the ground
    ///     truth.
    #[test]
    fn session_round_trip_reproduces_the_direct_solve() {
        let poses = pivot_poses(P_TRUE, C_TRUE, 30, 0.0);
        let bytes = session_bytes(&poses);
        let replayer = SessionReplayer::open(&bytes).unwrap();
        let replayed = wand_poses(&replayer, BodyId::new(WAND)).unwrap();
        assert_eq!(replayed.len(), poses.len());

        let direct = solve_pivot(&poses).unwrap();
        let via_session = solve_pivot(&replayed).unwrap();
        for axis in 0..3 {
            // The container records the quaternion's canonical
            // representative (≤ a few ULP from the input), so "identical
            // modulo codec representation" is 1e-12 here, not bit equality.
            assert!((via_session.tip_offset_m[axis] - direct.tip_offset_m[axis]).abs() < 1e-12);
            assert!((via_session.tip_offset_m[axis] - P_TRUE[axis]).abs() < 1e-10);
            assert!((via_session.pivot_world_m[axis] - C_TRUE[axis]).abs() < 1e-10);
        }
        assert!(via_session.accepted());
    }

    /// 4c. The refusal lists at most `MAX_LISTED_BODIES` ids — the smallest,
    ///     whatever order they arrive in — so its size does not grow with
    ///     the session.
    #[test]
    fn absent_body_refusal_lists_a_bounded_number_of_bodies() {
        let header = SessionHeader::new(ConfigHash::from_bytes([0; 32]), String::new());
        let mut recorder = SessionRecorder::new(header).unwrap();
        let samples = (100..141_u32)
            .rev()
            .map(|id| RigidBodySample {
                body: BodyId::new(id),
                stamp: Timestamp::from_nanos(0),
                pose: Pose::from_parts(BodyId::new(id), (), [0.0; 3], Rotation::identity())
                    .expect("finite pose"),
                mean_marker_error: 1.0e-4,
            })
            .collect();
        recorder
            .record(&SessionEvent::Observation(Observation {
                source: SourceId::new(1),
                seq: 0,
                stamp: Timestamp::from_nanos(0),
                payload: Payload::Poses(samples),
            }))
            .unwrap();
        let bytes = recorder.finish().unwrap();
        let replayer = SessionReplayer::open(&bytes).unwrap();
        let expected = (100..132_u32)
            .map(|id| id.to_string())
            .collect::<Vec<_>>()
            .join(", ")
            + ", …";
        match wand_poses(&replayer, BodyId::new(7)).unwrap_err() {
            CalibrateError::BodyNotFound { seen, .. } => assert_eq!(seen, expected),
            other => panic!("expected BodyNotFound, got {other:?}"),
        }
    }

    /// 4b. An absent body id is an error naming the bodies that exist —
    ///     never a fit from nothing.
    #[test]
    fn absent_body_is_an_error_naming_present_bodies() {
        let bytes = session_bytes(&pivot_poses(P_TRUE, C_TRUE, 10, 0.0));
        let err = calibrate_wand_pivot(&bytes, Path::new("fixture"), BodyId::new(42)).unwrap_err();
        match err {
            CalibrateError::BodyNotFound { body, seen } => {
                assert_eq!(body, BodyId::new(42));
                assert_eq!(seen, "3, 9");
            }
            other => panic!("expected BodyNotFound, got {other:?}"),
        }
    }

    /// 4c. A session whose chosen body has too few samples is a refusal,
    ///     not a fabricated fit: the decoy body appears in every event but
    ///     its two-sample history cannot determine a pivot.
    #[test]
    fn too_few_session_samples_are_refused_not_fitted() {
        let bytes = session_bytes(&pivot_poses(P_TRUE, C_TRUE, 2, 0.0));
        let err =
            calibrate_wand_pivot(&bytes, Path::new("fixture"), BodyId::new(WAND)).unwrap_err();
        assert_eq!(err, CalibrateError::TooFewSamples { found: 2 });
    }

    /// 4d. Bytes that are not a session are a named format error.
    #[test]
    fn garbage_bytes_are_a_session_format_error() {
        let err = calibrate_wand_pivot(b"not a session", Path::new("junk"), BodyId::new(WAND))
            .unwrap_err();
        assert!(
            matches!(err, CalibrateError::SessionFormat { .. }),
            "{err:?}"
        );
    }

    /// A degenerate session refuses through the full calibration path with
    /// the degeneracy named — proving the refusal survives the plumbing.
    #[test]
    fn single_axis_session_refuses_through_the_full_path() {
        let n = 40;
        let poses: Vec<Pose<Body, World>> = (0..n)
            .map(|i| {
                #[allow(clippy::cast_precision_loss, reason = "small test counts")]
                let angle = 2.0 * core::f64::consts::PI * (i as f64) / (n as f64);
                let rot = Rotation::from_axis_angle([0.0, 0.0, 1.0], angle).unwrap();
                let rp = rot.rotate_vector(P_TRUE);
                pose(
                    [0.0, 0.0, 1.0],
                    angle,
                    [C_TRUE[0] - rp[0], C_TRUE[1] - rp[1], C_TRUE[2] - rp[2]],
                )
            })
            .collect();
        let bytes = session_bytes(&poses);
        let err =
            calibrate_wand_pivot(&bytes, Path::new("fixture"), BodyId::new(WAND)).unwrap_err();
        assert!(
            matches!(err, CalibrateError::DegenerateRotations { .. }),
            "{err:?}"
        );
    }
}
