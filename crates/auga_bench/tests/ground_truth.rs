//! Process-level tests write a ground-truth artifact, load it from disk through
//! [`auga_bench::ground_truth::load`], and check its contents. They do not
//! evaluate accuracy.

#![allow(
    clippy::unwrap_used,
    reason = "the artifact integration test unwraps only its own validated fixture values"
)]

use std::path::PathBuf;

use auga_bench::ground_truth::{LoadError, load};
use auga_core::ground_truth::{GroundTruthError, OUTPUT_FORMAT_VERSION};

/// A complete, minimal ground-truth artifact: one contact point in one grid
/// stratum, with its σ_gt and its component breakdown, and the coverage row
/// for that stratum. Written in the `auga capture ground-truth` output
/// shape — scalars before sub-tables, flat `stratum` label.
const ARTIFACT: &str = r#"format_version = 2
unplanned_points = 2

[header]
tool = "auga capture ground-truth"
tool_version = "0.1.0"
body = 3

[header.protocol_identity]
schema_version = 1
protocol_id = "probe-contact"
protocol_version = "1"
definition_hash = "0000000000000000000000000000000000000000000000000000000000000000"

[header.material]
material_id = "loose-regolith"
penetration_sigma_m = 0.003
maturity = "provisional"
characterisation_hash = "1111111111111111111111111111111111111111111111111111111111111111"

[header.session]
config_hash = "0000000000000000000000000000000000000000000000000000000000000000"
calibration_hash = "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
stream_hash = "acb40725fdc630be3467a554961f11ec2215f368edfd842fe3845e4c2d0488e1"

[header.pivot_artifact]
tip_offset_m = [0.1234, -0.0567, 0.21]
rms_m = 4.3118028398592294e-16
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
position_m = [1.5, 1.5, 0.05]
sigma_gt_m = 0.0030066592756745818
stratum = "grid:r1:c1"
t_start_ns = 800000000
t_end_ns = 1390000000

[points.sigma]
scatter_m = 2.0816681711721685e-17
mean_marker_error_m = 0.0002
tracking_m = 0.0002
pivot_m = 4.3118028398592294e-16
penetration_m = 0.003

[points.dwell]
samples = 60
duration_s = 0.59
scatter_m = 2.0816681711721685e-17

[[coverage]]
stratum = "grid:r1:c1"
target = 10
captured = 1
"#;

/// Writes `text` under `CARGO_TARGET_TMPDIR` as `<name>` and returns it.
fn write_file(name: &str, text: &str) -> PathBuf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::write(&path, text).unwrap();
    path
}

#[test]
fn a_ground_truth_artifact_on_disk_is_readable_from_auga_bench() {
    let path = write_file("gt_readable.toml", ARTIFACT);
    let file = load(&path).unwrap();

    assert_eq!(file.format_version, OUTPUT_FORMAT_VERSION);
    assert_eq!(file.unplanned_points, 2);
    assert_eq!(file.header.tool, "auga capture ground-truth");
    assert_eq!(file.header.tool_version, "0.1.0");
    assert_eq!(file.header.body, 3);
    assert_eq!(file.header.protocol_identity.protocol_id, "probe-contact");
    assert_eq!(file.header.material.material_id, "loose-regolith");
    assert_eq!(file.header.material.penetration_sigma_m, 0.003);
    assert_eq!(
        file.header.session.config_hash,
        "0000000000000000000000000000000000000000000000000000000000000000"
    );
    assert_eq!(
        file.header.session.calibration_hash,
        "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
    );
    assert_eq!(
        file.header.session.stream_hash,
        "acb40725fdc630be3467a554961f11ec2215f368edfd842fe3845e4c2d0488e1"
    );
    let pivot = &file.header.pivot_artifact;
    assert_eq!(pivot.tip_offset_m, [0.1234, -0.0567, 0.21]);
    assert_eq!(pivot.rms_m, 4.3118028398592294e-16);
    assert_eq!(pivot.rotation_spread, 0.4496540488790522);
    assert_eq!(pivot.sample_count, 60);
    assert_eq!(
        pivot.session_config_hash,
        "0000000000000000000000000000000000000000000000000000000000000000"
    );
    assert_eq!(
        pivot.session_calibration_hash,
        "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
    );
    assert_eq!(
        pivot.session_stream_hash,
        "732a7262a8c9e9dce6c8ea320eb34727c5052cb1d2a2982999d4543c0bf34b2f"
    );
    assert_eq!(file.header.config.dwell.radius_m, 0.005);
    assert_eq!(file.header.config.dwell.min_duration_s, 0.5);
    assert_eq!(file.header.config.dwell.min_samples, 5);
    assert_eq!(file.header.config.dwell.max_gap_s, 0.05);
    let grid = &file.header.config.plan.grid;
    assert_eq!(grid.x_min_m, 0.0);
    assert_eq!(grid.x_max_m, 2.0);
    assert_eq!(grid.y_min_m, 0.0);
    assert_eq!(grid.y_max_m, 2.0);
    assert_eq!(file.header.config.plan.grid.rows, 2);
    assert_eq!(grid.cols, 2);
    assert_eq!(grid.target_per_cell, 10);
    assert_eq!(file.header.config.plan.cluster.len(), 1);
    let cluster = &file.header.config.plan.cluster[0];
    assert_eq!(cluster.label, "crater_rim");
    assert_eq!(cluster.x_min_m, 0.5);
    assert_eq!(cluster.x_max_m, 1.0);
    assert_eq!(cluster.y_min_m, 0.5);
    assert_eq!(cluster.y_max_m, 1.0);
    assert_eq!(cluster.target, 20);

    assert_eq!(file.points.len(), 1);
    let point = &file.points[0];
    assert_eq!(point.position_m, [1.5, 1.5, 0.05]);
    assert_eq!(point.sigma_gt_m, 0.0030066592756745818);
    assert_eq!(point.stratum, "grid:r1:c1");
    assert_eq!(point.t_start_ns, 800_000_000);
    assert_eq!(point.t_end_ns, 1_390_000_000);
    assert_eq!(point.sigma.scatter_m, 2.0816681711721685e-17);
    assert_eq!(point.sigma.mean_marker_error_m, 0.0002);
    assert_eq!(point.sigma.tracking_m, 0.0002);
    assert_eq!(point.sigma.pivot_m, 4.3118028398592294e-16);
    assert_eq!(point.sigma.penetration_m, 0.003);
    assert_eq!(point.dwell.samples, 60);
    assert_eq!(point.dwell.duration_s, 0.59);
    assert_eq!(point.dwell.scatter_m, 2.0816681711721685e-17);

    assert_eq!(file.coverage.len(), 1);
    assert_eq!(file.coverage[0].stratum, "grid:r1:c1");
    assert_eq!(file.coverage[0].target, 10);
    assert_eq!(file.coverage[0].captured, 1);
}

/// A path that is not there is refused with the path in the message — a
/// harness pointed at the wrong file must say which file.
#[test]
fn an_absent_file_is_refused_with_its_path_named() {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("gt_absent.toml");
    let _ = std::fs::remove_file(&path);
    let error = load(&path).unwrap_err();
    assert!(matches!(error, LoadError::Read { .. }), "{error}");
    assert!(
        error.to_string().contains("gt_absent.toml"),
        "the path is not in the message: {error}"
    );
}

/// Invalid UTF-8 inside a TOML string is a read failure, even though lossy
/// decoding would replace it with valid string content and let the file parse.
#[test]
fn invalid_utf8_in_a_valid_artifact_is_refused_as_a_read_error() {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("gt_invalid_utf8.toml");
    let mut bytes = ARTIFACT.as_bytes().to_vec();
    let marker = b"tool = \"auga capture ground-truth\"";
    let start = bytes
        .windows(marker.len())
        .position(|window| window == marker)
        .expect("fixture contains tool string");
    bytes[start + b"tool = \"".len()] = 0xff;
    std::fs::write(&path, bytes).unwrap();

    let error = load(&path).unwrap_err();
    match error {
        LoadError::Read {
            path: error_path, ..
        } => {
            assert!(error_path.contains("gt_invalid_utf8.toml"), "{error_path}");
        }
        other => panic!("expected invalid UTF-8 read refusal, got {other}"),
    }
}

/// A file that is not this format is refused rather than half-read, and the
/// refusal carries the format error underneath it.
#[test]
fn a_file_that_is_not_a_ground_truth_artifact_is_refused() {
    let path = write_file("gt_not_an_artifact.toml", "hello = \"world\"\n");
    let error = load(&path).unwrap_err();
    match &error {
        LoadError::Format { path, source } => {
            assert!(path.contains("gt_not_an_artifact.toml"), "{error}");
            assert!(matches!(source, GroundTruthError::Parse { .. }), "{error}");
        }
        other => panic!("expected a format refusal for a readable file, got {other}"),
    }
}

/// A future format version is refused by name, not read on the assumption
/// that the fields it does understand still mean the same thing.
#[test]
fn a_format_version_this_build_does_not_read_is_refused() {
    let path = write_file(
        "gt_future_version.toml",
        &ARTIFACT.replacen("format_version = 2", "format_version = 3", 1),
    );
    let error = load(&path).unwrap_err();
    match &error {
        LoadError::Format { source, .. } => assert_eq!(
            *source,
            GroundTruthError::UnsupportedVersion {
                found: 3,
                expected: OUTPUT_FORMAT_VERSION,
            }
        ),
        other => panic!("expected a version refusal for a readable file, got {other}"),
    }
}
