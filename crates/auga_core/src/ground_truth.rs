//! The on-disk **ground-truth artifact** format: the
//! versioned TOML file `auga capture ground-truth` writes and the evaluation
//! harness reads.
//!
//! This module is the format and nothing else — plain data with `serde`
//! derives plus [`GroundTruthFile::parse`], the reader.
//!
//! # What the core takes on, and what it does not
//!
//! Nothing here reads a clock, a file or a socket.
//! [`GroundTruthFile::parse`] takes text the caller already holds, exactly
//! as [`crate::map::persist`] takes the `std::io` traits rather than a path;
//! the filesystem half lives with the consumer (`auga_bench`). The types are
//! behind the default-on `serde` feature and the reader behind `config`
//! (which is where `toml` already is), so the `--no-default-features` and
//! `wasm32` builds see none of it. **No dependency is added**: `serde` and
//! `toml` were already declared by this crate.
//!
//! # The serialised form is the contract
//!
//! Field names, the flat `stratum` string, `#[serde(deny_unknown_fields)]`
//! on every struct, `#[serde(default)]` on [`PlanEcho::cluster`] and the
//! value of [`OUTPUT_FORMAT_VERSION`] are all things a reader of an
//! already-written file depends on, so none of them may move without a
//! format-version bump. Round-trip checks preserve compatibility with existing files, while
//! dedicated checks cover unknown fields and omitted cluster data.

use serde::{Deserialize, Serialize};

pub const OUTPUT_FORMAT_VERSION: u32 = 1;

/// The versioned ground-truth output file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroundTruthFile {
    /// The output format version ([`OUTPUT_FORMAT_VERSION`]).
    pub format_version: u32,
    /// Points matching no planned stratum — data, just unplanned.
    pub unplanned_points: u32,
    /// Provenance: tool, inputs, and the σ terms the run used.
    pub header: GroundTruthHeader,
    /// The captured contact points, in capture (time) order.
    pub points: Vec<GtPoint>,
    /// Coverage against the configured plan, one row per planned stratum.
    pub coverage: Vec<CoverageRow>,
}

/// The output header: every identity a reader needs to trace the points.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroundTruthHeader {
    /// The producing tool.
    pub tool: String,
    /// The producing tool's crate version.
    pub tool_version: String,
    /// The wand body id (from the pivot artifact).
    pub body: u32,
    pub penetration_sigma_m: f64,
    /// Identity of the capture session.
    pub session: SessionIdentity,
    /// Identity of the pivot artifact consumed.
    pub pivot_artifact: PivotArtifactIdentity,
    /// The validated capture config, echoed verbatim (identity by content).
    pub config: ConfigEcho,
}

/// The identity of a recorded `AUGASES` session: the two hashes its header
/// carries plus the stream hash of its canonical event encoding. All three
/// as 64-char lowercase hex.
///
/// It is **also** the pivot artifact's `session` field — that format records
/// the same identity, and `auga_cli::pivot_artifact` re-exports this type
/// rather than declaring a second copy of it. The constructor that derives
/// one from an opened session stays there
/// (`auga_cli::pivot_artifact::session_identity`): building it needs
/// `auga_io`, which the core deliberately cannot reach.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionIdentity {
    /// The session's recorded config hash (BLAKE3 of its config text).
    pub config_hash: String,
    /// The session's recorded calibration hash.
    pub calibration_hash: String,
    /// BLAKE3 over the canonical encoding of the session's event stream —
    /// the container's own identity.
    pub stream_hash: String,
}

/// The pivot artifact's identity as echoed into the output header: its fit
/// and the hashes of the session it was solved from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PivotArtifactIdentity {
    /// The artifact's fitted tip offset (body frame, metres).
    pub tip_offset_m: [f64; 3],
    /// The artifact's RMS pivot residual, metres (= the pivot σ component).
    pub rms_m: f64,
    /// A consumer judging an accuracy claim against
    /// σ_gt should read this field: the closer to the floor, the more of the pivot
    /// contribution [`rms_m`](Self::rms_m) is failing to account for.
    pub rotation_spread: f64,
    /// The artifact's sample count.
    pub sample_count: usize,
    /// The pivot session's config hash.
    pub session_config_hash: String,
    /// The pivot session's calibration hash.
    pub session_calibration_hash: String,
    /// The pivot session's stream hash.
    pub session_stream_hash: String,
}

/// The capture config echoed into the output header. Structurally the
/// validated `auga_cli::capture::CaptureConfig`; a separate
/// (de)serialisable mirror so the
/// output file round-trips without making the validated config
/// deserialisable-unvalidated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfigEcho {
    /// `[dwell]` echo.
    pub dwell: DwellEcho,
    /// `[sigma]` echo.
    pub sigma: SigmaEcho,
    /// `[plan]` echo.
    pub plan: PlanEcho,
}

/// `[dwell]` as echoed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DwellEcho {
    /// See `auga_cli::capture::DwellConfig::radius_m`.
    pub radius_m: f64,
    /// See `auga_cli::capture::DwellConfig::min_duration_s`.
    pub min_duration_s: f64,
    /// See `auga_cli::capture::DwellConfig::min_samples`.
    pub min_samples: usize,
    /// See `auga_cli::capture::DwellConfig::max_gap_s`.
    pub max_gap_s: f64,
}

/// `[sigma]` as echoed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SigmaEcho {
    /// See `auga_cli::capture::SigmaConfig::penetration_m`.
    pub penetration_m: f64,
}

/// `[plan]` as echoed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanEcho {
    /// See `auga_cli::capture::PlanConfig::grid`.
    pub grid: GridPlan,
    /// See `auga_cli::capture::PlanConfig::cluster`.
    #[serde(default)]
    pub cluster: Vec<ClusterPlan>,
}

/// A `rows × cols` grid over the bed extent with a per-cell target count.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GridPlan {
    /// Bed extent lower `x` bound, metres.
    pub x_min_m: f64,
    /// Bed extent upper `x` bound, metres.
    pub x_max_m: f64,
    /// Bed extent lower `y` bound, metres.
    pub y_min_m: f64,
    /// Bed extent upper `y` bound, metres.
    pub y_max_m: f64,
    /// Number of grid rows (along `y`), ≥ 1.
    pub rows: u32,
    /// Number of grid columns (along `x`), ≥ 1.
    pub cols: u32,
    /// Target captured points per cell.
    pub target_per_cell: u32,
}

/// A named cluster region: a label, a rectangular extent, and a target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClusterPlan {
    /// The cluster's name (unique across clusters; e.g. `crater_rim`).
    pub label: String,
    /// Extent lower `x` bound, metres.
    pub x_min_m: f64,
    /// Extent upper `x` bound, metres.
    pub x_max_m: f64,
    /// Extent lower `y` bound, metres.
    pub y_min_m: f64,
    /// Extent upper `y` bound, metres.
    pub y_max_m: f64,
    /// Target captured points in this cluster.
    pub target: u32,
}

/// One ground-truth contact point. `sigma_gt_m` is non-optional: this
/// schema cannot express a point without its uncertainty.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GtPoint {
    /// Contact position in the mocap/world frame, metres.
    pub position_m: [f64; 3],
    /// The composed ground-truth σ, metres.
    pub sigma_gt_m: f64,
    /// The assigned stratum label (`cluster:<l>`, `grid:r<r>:c<c>`,
    /// `unplanned`).
    pub stratum: String,
    /// First dwell sample instant, nanoseconds on the session timeline.
    pub t_start_ns: i64,
    /// Last dwell sample instant, nanoseconds on the session timeline.
    pub t_end_ns: i64,
    /// The named component breakdown behind `sigma_gt_m`.
    pub sigma: SigmaComponents,
    /// Dwell statistics behind this point.
    pub dwell: DwellStats,
}

/// The named components of one point's σ_gt, all metres. Serialised into
/// every output point so the composition is auditable per point.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SigmaComponents {
    /// The dwell's positional RMS about its centroid.
    pub scatter_m: f64,
    /// Mean tracker marker residual over the dwell.
    pub mean_marker_error_m: f64,
    /// Tracking component: `√(scatter² + mean_marker_error²)`.
    pub tracking_m: f64,
    /// Pivot component: the artifact's RMS pivot residual.
    pub pivot_m: f64,
    pub penetration_m: f64,
}

/// The dwell statistics carried by every output point.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DwellStats {
    /// Number of samples in the dwell.
    pub samples: usize,
    /// Dwell duration `t_end − t_start`, seconds.
    pub duration_s: f64,
    /// RMS distance of the dwell samples from the centroid, metres.
    pub scatter_m: f64,
}

/// One row of the coverage-against-plan report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoverageRow {
    /// The stratum's label (`cluster:<label>` or `grid:r<row>:c<col>`).
    pub stratum: String,
    /// The plan's target count for this stratum.
    pub target: u32,
    /// Points actually captured in this stratum.
    pub captured: u32,
}

/// Why a ground-truth artifact could not be read.
///
/// Refusals are named rather than repaired: a file this build cannot read
/// completely is never read partially.
#[cfg(feature = "config")]
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum GroundTruthError {
    /// The text is not the TOML this format defines — bad syntax, a missing
    /// field, a wrongly-typed value, or a key no struct here declares (every
    /// struct is `deny_unknown_fields`, so a typo is refused rather than
    /// silently dropped).
    #[error("invalid ground-truth artifact: {message}")]
    Parse {
        /// The underlying TOML/serde error.
        message: String,
    },
    /// The file declares a format version this build does not read.
    ///
    /// Deserialisation or version validation rejects unsupported data before
    /// returning it.
    #[error(
        "refused: ground-truth artifact declares format_version {found}, and \
         this build reads version {expected} only"
    )]
    UnsupportedVersion {
        /// The version the file declares.
        found: u32,
        /// The only version this build reads ([`OUTPUT_FORMAT_VERSION`]).
        expected: u32,
    },
}

#[cfg(feature = "config")]
impl GroundTruthFile {
    /// Parses a ground-truth artifact from the TOML text of a written file.
    ///
    /// The reader half of the format: the writer is `toml::to_string` on the
    /// same types, in `auga_cli::capture`. No path and no filesystem — the
    /// caller owns where the bytes came from.
    ///
    /// # Errors
    ///
    /// [`GroundTruthError::Parse`] if the text is not this format;
    /// [`GroundTruthError::UnsupportedVersion`] if it parses but declares a
    /// `format_version` other than [`OUTPUT_FORMAT_VERSION`].
    ///
    /// # Examples
    ///
    /// ```
    /// use auga_core::ground_truth::GroundTruthFile;
    ///
    /// let text = r#"format_version = 1
    /// unplanned_points = 0
    ///
    /// [header]
    /// tool = "auga capture ground-truth"
    /// tool_version = "0.1.0"
    /// body = 3
    /// penetration_sigma_m = 0.003
    ///
    /// [header.session]
    /// config_hash = "0000000000000000000000000000000000000000000000000000000000000000"
    /// calibration_hash = "0000000000000000000000000000000000000000000000000000000000000000"
    /// stream_hash = "0000000000000000000000000000000000000000000000000000000000000000"
    ///
    /// [header.pivot_artifact]
    /// tip_offset_m = [0.1, 0.0, 0.2]
    /// rms_m = 1e-6
    /// rotation_spread = 0.44
    /// sample_count = 60
    /// session_config_hash = "0000000000000000000000000000000000000000000000000000000000000000"
    /// session_calibration_hash = "0000000000000000000000000000000000000000000000000000000000000000"
    /// session_stream_hash = "0000000000000000000000000000000000000000000000000000000000000000"
    ///
    /// [header.config.dwell]
    /// radius_m = 0.005
    /// min_duration_s = 0.5
    /// min_samples = 5
    /// max_gap_s = 0.05
    ///
    /// [header.config.sigma]
    /// penetration_m = 0.003
    ///
    /// [header.config.plan.grid]
    /// x_min_m = 0.0
    /// x_max_m = 2.0
    /// y_min_m = 0.0
    /// y_max_m = 2.0
    /// rows = 2
    /// cols = 2
    /// target_per_cell = 10
    ///
    /// [[points]]
    /// position_m = [0.75, 0.75, 0.1]
    /// sigma_gt_m = 0.003
    /// stratum = "grid:r0:c0"
    /// t_start_ns = 0
    /// t_end_ns = 590000000
    ///
    /// [points.sigma]
    /// scatter_m = 0.0
    /// mean_marker_error_m = 0.0002
    /// tracking_m = 0.0002
    /// pivot_m = 1e-6
    /// penetration_m = 0.003
    ///
    /// [points.dwell]
    /// samples = 60
    /// duration_s = 0.59
    /// scatter_m = 0.0
    ///
    /// [[coverage]]
    /// stratum = "grid:r0:c0"
    /// target = 10
    /// captured = 1
    /// "#;
    ///
    /// let file = GroundTruthFile::parse(text).unwrap();
    /// assert_eq!(file.format_version, 1);
    /// assert_eq!(file.points.len(), 1);
    /// // The stratum is a flat label on the point, not a nested table.
    /// assert_eq!(file.points[0].stratum, "grid:r0:c0");
    /// ```
    pub fn parse(text: &str) -> Result<Self, GroundTruthError> {
        let file: Self = toml::from_str(text).map_err(|error| GroundTruthError::Parse {
            message: error.to_string(),
        })?;
        if file.format_version != OUTPUT_FORMAT_VERSION {
            return Err(GroundTruthError::UnsupportedVersion {
                found: file.format_version,
                expected: OUTPUT_FORMAT_VERSION,
            });
        }
        let identity_hashes = [
            (
                "header.session.config_hash",
                file.header.session.config_hash.as_str(),
            ),
            (
                "header.session.calibration_hash",
                file.header.session.calibration_hash.as_str(),
            ),
            (
                "header.session.stream_hash",
                file.header.session.stream_hash.as_str(),
            ),
            (
                "header.pivot_artifact.session_config_hash",
                file.header.pivot_artifact.session_config_hash.as_str(),
            ),
            (
                "header.pivot_artifact.session_calibration_hash",
                file.header.pivot_artifact.session_calibration_hash.as_str(),
            ),
            (
                "header.pivot_artifact.session_stream_hash",
                file.header.pivot_artifact.session_stream_hash.as_str(),
            ),
        ];
        for (field, hash) in identity_hashes {
            if hash.len() != 64
                || !hash
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
            {
                return Err(GroundTruthError::Parse {
                    message: format!("{field} must be 64 lowercase hexadecimal characters"),
                });
            }
        }
        Ok(file)
    }
}

#[cfg(all(test, feature = "config"))]
mod tests {
    #![allow(clippy::unwrap_used, reason = "tests may panic on a failed contract")]

    use super::*;

    /// A complete ground-truth artifact **written by the binary that
    /// predates this module** — an earlier `auga capture ground-truth`,
    /// where the schema was `pub` inside `auga_cli`'s bin target. Copied
    /// verbatim out of that run's output file (the `chain_gt.toml` of
    /// `capture_ground_truth_runs_the_full_chain`).
    ///
    /// It exercises every struct the format has: three points spanning a
    /// cluster stratum, a grid stratum and an unplanned one, five coverage
    /// rows, and every nested table.
    const PRE_RELOCATION_FILE: &str = r#"format_version = 1
unplanned_points = 1

[header]
tool = "auga capture ground-truth"
tool_version = "0.1.0"
body = 3
penetration_sigma_m = 0.003

[header.session]
config_hash = "0000000000000000000000000000000000000000000000000000000000000000"
calibration_hash = "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
stream_hash = "acb40725fdc630be3467a554961f11ec2215f368edfd842fe3845e4c2d0488e1"

[header.pivot_artifact]
tip_offset_m = [0.12339999999999993, -0.05669999999999999, 0.20999999999999994]
rms_m = 0.00000000000000043118028398592294
rotation_spread = 0.4496540488790522
sample_count = 60
session_config_hash = "0000000000000000000000000000000000000000000000000000000000000000"
session_calibration_hash = "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
session_stream_hash = "732a7262a8c9e9dce6c8ea320eb34727c5052cb1d2a2982999d4543c0bf34b2f"

[header.config.dwell]
radius_m = 0.005
min_duration_s = 0.5
min_samples = 5
max_gap_s = 0.05

[header.config.sigma]
penetration_m = 0.003

[header.config.plan.grid]
x_min_m = 0.0
x_max_m = 2.0
y_min_m = 0.0
y_max_m = 2.0
rows = 2
cols = 2
target_per_cell = 10

[[header.config.plan.cluster]]
label = "crater_rim"
x_min_m = 0.5
x_max_m = 1.0
y_min_m = 0.5
y_max_m = 1.0
target = 20

[[points]]
position_m = [0.75, 0.75, 0.09999999999999988]
sigma_gt_m = 0.0030066592756745818
stratum = "cluster:crater_rim"
t_start_ns = 0
t_end_ns = 590000000

[points.sigma]
scatter_m = 0.00000000000000006938893903907228
mean_marker_error_m = 0.0002000000000000001
tracking_m = 0.0002000000000000001
pivot_m = 0.00000000000000043118028398592294
penetration_m = 0.003

[points.dwell]
samples = 60
duration_s = 0.5900000000000001
scatter_m = 0.00000000000000006938893903907228

[[points]]
position_m = [1.5, 1.5, 0.04999999999999994]
sigma_gt_m = 0.0030066592756745818
stratum = "grid:r1:c1"
t_start_ns = 800000000
t_end_ns = 1390000000

[points.sigma]
scatter_m = 0.000000000000000020816681711721685
mean_marker_error_m = 0.0002000000000000001
tracking_m = 0.0002000000000000001
pivot_m = 0.00000000000000043118028398592294
penetration_m = 0.003

[points.dwell]
samples = 60
duration_s = 0.5900000000000001
scatter_m = 0.000000000000000020816681711721685

[[points]]
position_m = [5.0, 5.0, -0.00000000000000005551115123125783]
sigma_gt_m = 0.0030066592756745818
stratum = "unplanned"
t_start_ns = 1600000000
t_end_ns = 2190000000

[points.sigma]
scatter_m = 0.0
mean_marker_error_m = 0.0002000000000000001
tracking_m = 0.0002000000000000001
pivot_m = 0.00000000000000043118028398592294
penetration_m = 0.003

[points.dwell]
samples = 60
duration_s = 0.5900000000000001
scatter_m = 0.0

[[coverage]]
stratum = "cluster:crater_rim"
target = 20
captured = 1

[[coverage]]
stratum = "grid:r0:c0"
target = 10
captured = 0

[[coverage]]
stratum = "grid:r0:c1"
target = 10
captured = 0

[[coverage]]
stratum = "grid:r1:c0"
target = 10
captured = 0

[[coverage]]
stratum = "grid:r1:c1"
target = 10
captured = 1
"#;

    /// The relocation must not have moved the serialised form. A file the
    /// **pre-relocation** binary wrote parses here and re-serialises to the
    /// same bytes — which pins, in one assertion, every field name, every
    /// field *order in the emitted file* (declaration order is a separate
    /// question and the module doc measures it), the flat `stratum` string,
    /// the nesting, and (because
    /// [`GroundTruthFile::parse`] compares it) the value of
    /// [`OUTPUT_FORMAT_VERSION`].
    #[test]
    fn a_pre_relocation_file_round_trips_byte_for_byte() {
        let file = GroundTruthFile::parse(PRE_RELOCATION_FILE).unwrap();
        let text = toml::to_string(&file).unwrap();
        assert_eq!(text, PRE_RELOCATION_FILE);
    }

    /// Round-tripping is not vacuous: the parse really did read the file.
    /// Without this a reader could not tell the round-trip test from one
    /// that copied its input.
    #[test]
    fn the_parsed_values_are_the_ones_on_disk() {
        let file = GroundTruthFile::parse(PRE_RELOCATION_FILE).unwrap();
        assert_eq!(file.format_version, OUTPUT_FORMAT_VERSION);
        assert_eq!(file.unplanned_points, 1);
        assert_eq!(file.header.body, 3);
        assert_eq!(file.header.tool, "auga capture ground-truth");
        assert_eq!(file.header.session.config_hash.len(), 64);
        assert_eq!(file.header.config.plan.cluster.len(), 1);
        assert_eq!(file.header.config.plan.cluster[0].label, "crater_rim");
        assert_eq!(file.points.len(), 3);
        assert_eq!(file.points[0].stratum, "cluster:crater_rim");
        assert_eq!(file.points[1].stratum, "grid:r1:c1");
        assert_eq!(file.points[2].stratum, "unplanned");
        assert_eq!(file.points[0].dwell.samples, 60);
        assert_eq!(file.points[0].sigma.penetration_m, 0.003);
        assert_eq!(file.coverage.len(), 5);
        assert_eq!(file.coverage[0].stratum, "cluster:crater_rim");
        assert_eq!(file.coverage[0].target, 20);
        assert_eq!(file.coverage[0].captured, 1);
    }

    /// `deny_unknown_fields` on **every** struct of the format, checked one
    /// struct at a time: a typo'd or invented key is refused rather than
    /// silently dropped. The `ConfigEcho` and `PlanEcho` cases have to
    /// introduce their table headers, because those two structs carry no
    /// scalars of their own and so emit no header of their own.
    ///
    /// Control: the unmutated fixture parses (asserted first). Without it a
    /// refusal could mean the fixture itself had gone bad.
    #[test]
    fn an_unknown_key_is_refused_in_every_struct_of_the_format() {
        assert!(GroundTruthFile::parse(PRE_RELOCATION_FILE).is_ok());
        let cases = [
            (
                "format_version = 1",
                "format_version = 1\nauga_unknown_key = 1",
                "GroundTruthFile",
            ),
            (
                "[header]",
                "[header]\nauga_unknown_key = 1",
                "GroundTruthHeader",
            ),
            (
                "[header.session]",
                "[header.session]\nauga_unknown_key = 1",
                "SessionIdentity",
            ),
            (
                "[header.pivot_artifact]",
                "[header.pivot_artifact]\nauga_unknown_key = 1",
                "PivotArtifactIdentity",
            ),
            (
                "[header.config.dwell]",
                "[header.config]\nauga_unknown_key = 1\n\n[header.config.dwell]",
                "ConfigEcho",
            ),
            (
                "[header.config.dwell]",
                "[header.config.dwell]\nauga_unknown_key = 1",
                "DwellEcho",
            ),
            (
                "[header.config.sigma]",
                "[header.config.sigma]\nauga_unknown_key = 1",
                "SigmaEcho",
            ),
            (
                "[header.config.plan.grid]",
                "[header.config.plan]\nauga_unknown_key = 1\n\n[header.config.plan.grid]",
                "PlanEcho",
            ),
            (
                "[header.config.plan.grid]",
                "[header.config.plan.grid]\nauga_unknown_key = 1",
                "GridPlan",
            ),
            (
                "[[header.config.plan.cluster]]",
                "[[header.config.plan.cluster]]\nauga_unknown_key = 1",
                "ClusterPlan",
            ),
            ("[[points]]", "[[points]]\nauga_unknown_key = 1", "GtPoint"),
            (
                "[points.sigma]",
                "[points.sigma]\nauga_unknown_key = 1",
                "SigmaComponents",
            ),
            (
                "[points.dwell]",
                "[points.dwell]\nauga_unknown_key = 1",
                "DwellStats",
            ),
            (
                "[[coverage]]",
                "[[coverage]]\nauga_unknown_key = 1",
                "CoverageRow",
            ),
        ];
        for (needle, replacement, struct_name) in cases {
            let mutated = PRE_RELOCATION_FILE.replacen(needle, replacement, 1);
            assert_ne!(mutated, PRE_RELOCATION_FILE, "{struct_name}: no anchor");
            let error = GroundTruthFile::parse(&mutated)
                .expect_err(&format!("{struct_name} accepted an unknown key"));
            assert!(
                matches!(error, GroundTruthError::Parse { .. }),
                "{struct_name}: {error}"
            );
        }
    }
    /// A missing `cluster` key parses via `#[serde(default)]`; this test also covers
    /// `--all-targets` runs, which omit doctests.
    #[test]
    fn a_plan_with_no_clusters_still_reads() {
        let start = PRE_RELOCATION_FILE
            .find("[[header.config.plan.cluster]]")
            .unwrap();
        let end = PRE_RELOCATION_FILE.find("[[points]]").unwrap();
        let mut mutated = String::from(&PRE_RELOCATION_FILE[..start]);
        mutated.push_str(&PRE_RELOCATION_FILE[end..]);
        assert!(!mutated.contains("[[header.config.plan.cluster]]"));
        assert!(!mutated.contains("label = "));

        let file = GroundTruthFile::parse(&mutated).unwrap();
        assert!(file.header.config.plan.cluster.is_empty());
        // The rest of the file is unaffected — the control that says the
        // excision removed the cluster block and nothing else.
        assert_eq!(file.points.len(), 3);
        assert_eq!(file.coverage.len(), 5);
    }

    #[test]
    fn a_point_without_its_sigma_gt_is_unrepresentable() {
        let mutated = PRE_RELOCATION_FILE.replacen("sigma_gt_m = 0.0030066592756745818\n", "", 1);
        assert_ne!(mutated, PRE_RELOCATION_FILE);
        let error = GroundTruthFile::parse(&mutated).unwrap_err();
        assert!(matches!(error, GroundTruthError::Parse { .. }), "{error}");
    }

    #[test]
    fn a_format_version_this_build_does_not_read_is_refused_by_name() {
        let mutated = PRE_RELOCATION_FILE.replacen("format_version = 1", "format_version = 2", 1);
        let error = GroundTruthFile::parse(&mutated).unwrap_err();
        assert_eq!(
            error,
            GroundTruthError::UnsupportedVersion {
                found: 2,
                expected: OUTPUT_FORMAT_VERSION,
            }
        );
        assert!(error.to_string().contains("format_version 2"), "{error}");
    }

    #[test]
    fn every_identity_hash_must_be_64_lowercase_hex_characters() {
        let fields = [
            "config_hash",
            "calibration_hash",
            "stream_hash",
            "session_config_hash",
            "session_calibration_hash",
            "session_stream_hash",
        ];
        for field in fields {
            for invalid in ["00", &"A".repeat(64), &"g".repeat(64)] {
                let key = format!("{field} = \"");
                let source = PRE_RELOCATION_FILE
                    .lines()
                    .map(|line| {
                        if line.starts_with(&key) {
                            format!("{field} = \"{invalid}\"")
                        } else {
                            line.to_owned()
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                assert_ne!(
                    source, PRE_RELOCATION_FILE,
                    "{field}: fixture missing field"
                );
                assert!(
                    matches!(
                        GroundTruthFile::parse(&source),
                        Err(GroundTruthError::Parse { .. })
                    ),
                    "{field} accepted {invalid:?}"
                );
            }
        }
    }

    #[test]
    fn text_that_is_not_the_format_is_refused() {
        for text in ["", "not toml at all {{", "format_version = 1"] {
            let error = GroundTruthFile::parse(text).unwrap_err();
            assert!(matches!(error, GroundTruthError::Parse { .. }), "{error}");
        }
    }
}
