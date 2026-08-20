#![allow(clippy::unwrap_used, reason = "tests may panic on a failed contract")]

use std::path::PathBuf;
use std::process::Command;

use auga_core::config::ConfigHash;
use auga_core::{
    Body, BodyId, Observation, Payload, Pose, Recorder, RigidBodySample, Rotation, SessionEvent,
    SourceId, Timestamp, World,
};
use auga_io::session::{SessionHeader, SessionRecorder};

/// Runs the compiled `auga` binary with `args`.
fn auga(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_auga"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn config_schema_prints_documented_fields_and_ranges() {
    let output = auga(&["config", "schema"]);
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    // A documented field with its full path, type and unit…
    assert!(stdout.contains("map.voxel: f64 [m]"), "{stdout}");
    assert!(stdout.contains("voxel edge length"), "{stdout}");
    // …and its range and default.
    assert!(stdout.contains("min 0.001"), "{stdout}");
    assert!(stdout.contains("max 1.0"), "{stdout}");
    assert!(stdout.contains("default 0.01"), "{stdout}");
}

#[test]
fn unknown_subcommand_fails_with_nonzero_exit() {
    let output = auga(&["frobnicate"]);
    assert!(!output.status.success());
    assert!(!output.stderr.is_empty());
}

/// The wand body id recorded into the fixtures.
const WAND: u32 = 3;

/// Ground-truth tip offset (body frame, m) and pivot point (world, m).
const P_TRUE: [f64; 3] = [0.123_4, -0.056_7, 0.210_0];
const C_TRUE: [f64; 3] = [1.5, -2.25, 0.8];

/// A deterministic LCG (Knuth MMIX constants) for reproducible noise.
struct Lcg(u64);

impl Lcg {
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

/// `n` exact pivot poses (Fibonacci-sphere axes, varying angles), with
/// optional per-axis translation noise of scale `noise` metres. When
/// `single_axis` is set, every rotation is about world +z instead — the
/// degenerate configuration whose data is nonetheless exactly consistent.
fn pivot_poses(n: usize, noise: f64, single_axis: bool) -> Vec<Pose<Body, World>> {
    let golden = core::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let mut rng = Lcg(0x5eed_1234_5678_9abc);
    (0..n)
        .map(|i| {
            #[allow(clippy::cast_precision_loss, reason = "small test counts")]
            let k = i as f64;
            #[allow(clippy::cast_precision_loss, reason = "small test counts")]
            let n_f = n as f64;
            let (axis, angle) = if single_axis {
                ([0.0, 0.0, 1.0], 2.0 * core::f64::consts::PI * k / n_f)
            } else {
                let z = 1.0 - 2.0 * (k + 0.5) / n_f;
                let r = (1.0 - z * z).sqrt();
                let phi = golden * k;
                ([r * phi.cos(), r * phi.sin(), z], 0.4 + k / n_f)
            };
            let rot = Rotation::from_axis_angle(axis, angle).unwrap();
            let rp = rot.rotate_vector(P_TRUE);
            let mut t = [C_TRUE[0] - rp[0], C_TRUE[1] - rp[1], C_TRUE[2] - rp[2]];
            if noise != 0.0 {
                for value in &mut t {
                    *value += noise * rng.next_unit();
                }
            }
            Pose::from_parts(BodyId::new(WAND), (), t, rot)
        })
        .collect()
}

/// Records `poses` through the real `SessionRecorder` and writes the
/// container image under `CARGO_TARGET_TMPDIR` as `<name>.augases`.
fn write_session(name: &str, poses: &[Pose<Body, World>]) -> PathBuf {
    let header = SessionHeader::new(ConfigHash::from_bytes([0; 32]), String::new());
    let mut recorder = SessionRecorder::new(header).unwrap();
    for (i, pose) in poses.iter().enumerate() {
        recorder
            .record(&SessionEvent::Observation(Observation {
                source: SourceId::new(1),
                seq: i as u64,
                stamp: Timestamp::from_nanos(1_000_000 * i as i64),
                payload: Payload::Poses(vec![RigidBodySample {
                    body: BodyId::new(WAND),
                    stamp: Timestamp::from_nanos(1_000_000 * i as i64),
                    pose: *pose,
                    mean_marker_error: 1.0e-4,
                }]),
            }))
            .unwrap();
    }
    let bytes = recorder.finish().unwrap();
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}.augases"));
    std::fs::write(&path, bytes).unwrap();
    path
}

/// Accepted end-to-end: exit 0 and the numbers — tip offset, pivot point,
/// sample count, RMS — on stdout.
#[test]
fn wand_pivot_accepts_a_good_session_with_the_numbers_on_stdout() {
    let path = write_session("pivot_good", &pivot_poses(60, 0.0, false));
    let output = auga(&[
        "calibrate",
        "wand-pivot",
        "--session",
        path.to_str().unwrap(),
        "--body",
        "3",
    ]);
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("accepted"), "{stdout}");
    assert!(stdout.contains("samples:                60"), "{stdout}");
    // Ground truth to the printed µm precision.
    assert!(
        stdout.contains("tip offset (body, m):   [+0.123400, -0.056700, +0.210000]"),
        "{stdout}"
    );
    assert!(
        stdout.contains("pivot point (world, m): [+1.500000, -2.250000, +0.800000]"),
        "{stdout}"
    );
    assert!(stdout.contains("rms residual:"), "{stdout}");
    assert!(stdout.contains("threshold 0.5 mm"), "{stdout}");
}

/// Rejected end-to-end: a residual above 0.5 mm is a nonzero exit with the
/// reason on stderr, asserted as a
/// process-level fact.
#[test]
fn wand_pivot_rejects_an_above_threshold_residual_with_nonzero_exit() {
    let path = write_session("pivot_noisy", &pivot_poses(60, 5e-3, false));
    let output = auga(&[
        "calibrate",
        "wand-pivot",
        "--session",
        path.to_str().unwrap(),
        "--body",
        "3",
    ]);
    assert!(!output.status.success(), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("rejected"), "{stderr}");
    assert!(
        stderr.contains("exceeds the 0.5 mm acceptance threshold"),
        "{stderr}"
    );
}

/// Degenerate end-to-end: the single-axis pivot — whose residual would
/// pass — is refused by name with a nonzero exit.
#[test]
fn wand_pivot_refuses_a_single_axis_session_with_nonzero_exit() {
    let path = write_session("pivot_single_axis", &pivot_poses(60, 0.0, true));
    let output = auga(&[
        "calibrate",
        "wand-pivot",
        "--session",
        path.to_str().unwrap(),
        "--body",
        "3",
    ]);
    assert!(!output.status.success(), "{output:?}");
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("degenerate pivot"), "{stderr}");
    assert!(stderr.contains("one axis"), "{stderr}");
}

/// An absent body id exits nonzero and names the bodies that exist.
#[test]
fn wand_pivot_fails_for_an_absent_body() {
    let path = write_session("pivot_absent_body", &pivot_poses(20, 0.0, false));
    let output = auga(&[
        "calibrate",
        "wand-pivot",
        "--session",
        path.to_str().unwrap(),
        "--body",
        "42",
    ]);
    assert!(!output.status.success(), "{output:?}");
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("body 42 has no pose samples"), "{stderr}");
    assert!(stderr.contains("bodies present: 3"), "{stderr}");
}

/// A missing session file is an error exit, not a panic.
#[test]
fn wand_pivot_fails_for_a_missing_session_file() {
    let output = auga(&[
        "calibrate",
        "wand-pivot",
        "--session",
        "/nonexistent/nowhere.augases",
        "--body",
        "3",
    ]);
    assert!(!output.status.success(), "{output:?}");
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("cannot read session"), "{stderr}");
}

/// Writes `text` under `CARGO_TARGET_TMPDIR` as `<name>` and returns it.
fn write_file(name: &str, text: &str) -> PathBuf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::write(&path, text).unwrap();
    path
}

/// A path under `CARGO_TARGET_TMPDIR` guaranteed not to exist yet.
fn fresh_path(name: &str) -> PathBuf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    if path.exists() {
        std::fs::remove_file(&path).unwrap();
    }
    path
}

const CAPTURE_CONFIG: &str = r#"
[dwell]
radius_m = 0.005
min_duration_s = 0.5
min_samples = 5
max_gap_s = 0.05

[sigma]
penetration_m = 0.003

[plan.grid]
x_min_m = 0.0
x_max_m = 2.0
y_min_m = 0.0
y_max_m = 2.0
rows = 2
cols = 2
target_per_cell = 10

[[plan.cluster]]
label = "crater_rim"
x_min_m = 0.5
x_max_m = 1.0
y_min_m = 0.5
y_max_m = 1.0
target = 20
"#;

/// Records a capture session: the wand dwells at each of `targets` for 60
/// samples at 100 Hz, travelling between them. Identity rotations, so the
/// tip position is `P_TRUE + t` and the body translation for a tip target
/// is `target − P_TRUE`.
fn write_capture_session(name: &str, targets: &[[f64; 3]]) -> PathBuf {
    let header = SessionHeader::new(ConfigHash::from_bytes([0; 32]), String::new());
    let mut recorder = SessionRecorder::new(header).unwrap();
    let mut ms = 0i64;
    let mut seq = 0u64;
    let record = |recorder: &mut SessionRecorder, ms: i64, tip: [f64; 3], seq: u64| {
        let stamp = Timestamp::from_nanos(ms * 1_000_000);
        recorder
            .record(&SessionEvent::Observation(Observation {
                source: SourceId::new(1),
                seq,
                stamp,
                payload: Payload::Poses(vec![RigidBodySample {
                    body: BodyId::new(WAND),
                    stamp,
                    pose: Pose::<Body, World>::from_parts(
                        BodyId::new(WAND),
                        (),
                        [tip[0] - P_TRUE[0], tip[1] - P_TRUE[1], tip[2] - P_TRUE[2]],
                        Rotation::identity(),
                    ),
                    mean_marker_error: 2.0e-4,
                }]),
            }))
            .unwrap();
    };
    for (index, target) in targets.iter().enumerate() {
        if index > 0 {
            // Travel: 20 samples stepping 5 cm, well beyond the dwell radius.
            for step in 1..=20 {
                record(
                    &mut recorder,
                    ms,
                    [target[0] + 0.05 * f64::from(step), target[1], target[2]],
                    seq,
                );
                ms += 10;
                seq += 1;
            }
        }
        for _ in 0..60 {
            record(&mut recorder, ms, *target, seq);
            ms += 10;
            seq += 1;
        }
    }
    let bytes = recorder.finish().unwrap();
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}.augases"));
    std::fs::write(&path, bytes).unwrap();
    path
}

#[test]
fn wand_pivot_output_writes_the_artifact_on_acceptance() {
    let session = write_session("pivot_artifact_good", &pivot_poses(60, 0.0, false));
    let artifact = fresh_path("pivot_good.toml");
    let output = auga(&[
        "calibrate",
        "wand-pivot",
        "--session",
        session.to_str().unwrap(),
        "--body",
        "3",
        "--output",
        artifact.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        stdout.contains("wand pivot calibration: accepted"),
        "{stdout}"
    );
    assert!(
        stdout.contains("tip offset (body, m):   [+0.123400, -0.056700, +0.210000]"),
        "{stdout}"
    );
    assert!(stdout.contains("artifact written:"), "{stdout}");

    let text = std::fs::read_to_string(&artifact).unwrap();
    assert!(text.contains("format_version = 1"), "{text}");
    assert!(text.contains("body = 3"), "{text}");
    assert!(text.contains("tip_offset_m"), "{text}");
    assert!(text.contains("rms_m"), "{text}");
    assert!(text.contains("rotation_spread"), "{text}");
    assert!(text.contains("sample_count = 60"), "{text}");
    assert!(text.contains("config_hash"), "{text}");
    assert!(text.contains("calibration_hash"), "{text}");
    assert!(text.contains("stream_hash"), "{text}");
}

#[test]
fn wand_pivot_without_output_writes_nothing_and_says_nothing() {
    let session = write_session("pivot_artifact_none", &pivot_poses(60, 0.0, false));
    let output = auga(&[
        "calibrate",
        "wand-pivot",
        "--session",
        session.to_str().unwrap(),
        "--body",
        "3",
    ]);
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(!stdout.contains("artifact"), "{stdout}");
}

/// A rejected or refused fit writes **no** artifact: the file's existence
/// must imply an accepted fit.
#[test]
fn refused_and_rejected_fits_write_no_artifact() {
    let cases = [
        (
            "pivot_artifact_noisy",
            pivot_poses(60, 5e-3, false),
            "rejected",
        ),
        (
            "pivot_artifact_degenerate",
            pivot_poses(60, 0.0, true),
            "degenerate pivot",
        ),
    ];
    for (name, poses, expected) in cases {
        let session = write_session(name, &poses);
        let artifact = fresh_path(&format!("{name}.toml"));
        let output = auga(&[
            "calibrate",
            "wand-pivot",
            "--session",
            session.to_str().unwrap(),
            "--body",
            "3",
            "--output",
            artifact.to_str().unwrap(),
        ]);
        assert!(!output.status.success(), "{name}: {output:?}");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains(expected), "{name}: {stderr}");
        assert!(!artifact.exists(), "{name}: artifact written for a bad fit");
    }
}

/// The full chain: a real artifact from `calibrate wand-pivot --output`,
/// a recorded capture session and a config produce ground-truth points
/// that all carry σ_gt, with coverage against the plan.
#[test]
fn capture_ground_truth_runs_the_full_chain() {
    let pivot_session = write_session("chain_pivot", &pivot_poses(60, 0.0, false));
    let artifact = fresh_path("chain_pivot.toml");
    let calibrate = auga(&[
        "calibrate",
        "wand-pivot",
        "--session",
        pivot_session.to_str().unwrap(),
        "--body",
        "3",
        "--output",
        artifact.to_str().unwrap(),
    ]);
    assert!(calibrate.status.success(), "{calibrate:?}");

    // Two planned dwells (cluster, grid r1c1) and one off the bed.
    let session = write_capture_session(
        "chain_capture",
        &[[0.75, 0.75, 0.1], [1.5, 1.5, 0.05], [5.0, 5.0, 0.0]],
    );
    let config = write_file("chain_capture.toml", CAPTURE_CONFIG);
    let output = fresh_path("chain_gt.toml");
    let run = auga(&[
        "capture",
        "ground-truth",
        "--session",
        session.to_str().unwrap(),
        "--pivot",
        artifact.to_str().unwrap(),
        "--config",
        config.to_str().unwrap(),
        "--output",
        output.to_str().unwrap(),
    ]);
    assert!(run.status.success(), "{run:?}");
    let stdout = String::from_utf8(run.stdout).unwrap();
    assert!(stdout.contains("3 contact point(s)"), "{stdout}");
    assert!(stdout.contains("unplanned points:    1"), "{stdout}");

    let text = std::fs::read_to_string(&output).unwrap();
    // Every emitted point carries σ_gt.
    let points = text.matches("[[points]]").count();
    assert_eq!(points, 3, "{text}");
    assert_eq!(text.matches("sigma_gt_m").count(), 3, "{text}");
    assert!(text.contains("penetration_sigma_m = 0.003"), "{text}");
    let artifact_text = std::fs::read_to_string(&artifact).unwrap();
    let spread = artifact_text
        .lines()
        .find_map(|line| line.strip_prefix("rotation_spread = "))
        .expect("the artifact records a rotation spread");
    assert!(
        text.contains(&format!("rotation_spread = {spread}")),
        "artifact spread {spread} absent from the output header:\n{text}"
    );
    assert!(text.contains("stratum = \"cluster:crater_rim\""), "{text}");
    assert!(text.contains("stratum = \"grid:r1:c1\""), "{text}");
    assert!(text.contains("stratum = \"unplanned\""), "{text}");
    assert!(text.contains("unplanned_points = 1"), "{text}");
    // The plan is reproducible from config: every planned stratum has a
    // coverage row, including the ones nothing landed in.
    for stratum in [
        "cluster:crater_rim",
        "grid:r0:c0",
        "grid:r0:c1",
        "grid:r1:c0",
        "grid:r1:c1",
    ] {
        assert!(text.contains(&format!("stratum = \"{stratum}\"")), "{text}");
    }
}

#[test]
fn capture_without_penetration_sigma_refuses_by_name() {
    let session = write_capture_session("nosigma_capture", &[[0.75, 0.75, 0.1]]);
    let pivot_session = write_session("nosigma_pivot", &pivot_poses(60, 0.0, false));
    let artifact = fresh_path("nosigma_pivot.toml");
    assert!(
        auga(&[
            "calibrate",
            "wand-pivot",
            "--session",
            pivot_session.to_str().unwrap(),
            "--body",
            "3",
            "--output",
            artifact.to_str().unwrap(),
        ])
        .status
        .success()
    );

    for (name, config_text) in [
        (
            "nosigma_missing.toml",
            CAPTURE_CONFIG.replace("[sigma]\npenetration_m = 0.003\n", ""),
        ),
        (
            "nosigma_zero.toml",
            CAPTURE_CONFIG.replace("penetration_m = 0.003", "penetration_m = 0.0"),
        ),
    ] {
        let config = write_file(name, &config_text);
        let output = fresh_path(&format!("{name}.gt"));
        let run = auga(&[
            "capture",
            "ground-truth",
            "--session",
            session.to_str().unwrap(),
            "--pivot",
            artifact.to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
            "--output",
            output.to_str().unwrap(),
        ]);
        assert!(!run.status.success(), "{name}: {run:?}");
        let stderr = String::from_utf8(run.stderr).unwrap();
        assert!(stderr.contains("penetration"), "{name}: {stderr}");
        assert!(!output.exists(), "{name}: output written after a refusal");
    }
}

/// Records a capture session from explicit `(payload stamp ms, tip)` pairs,
/// with the container's **record** stamps strictly increasing in entry
/// order regardless of the payload stamps — the shape the ordering refusal
/// exists for.
fn write_stamped_session(name: &str, samples: &[(i64, [f64; 3])]) -> PathBuf {
    let header = SessionHeader::new(ConfigHash::from_bytes([0; 32]), String::new());
    let mut recorder = SessionRecorder::new(header).unwrap();
    for (i, (ms, tip)) in samples.iter().enumerate() {
        recorder
            .record(&SessionEvent::Observation(Observation {
                source: SourceId::new(1),
                seq: i as u64,
                stamp: Timestamp::from_nanos(i as i64 * 10_000_000),
                payload: Payload::Poses(vec![RigidBodySample {
                    body: BodyId::new(WAND),
                    stamp: Timestamp::from_nanos(ms * 1_000_000),
                    pose: Pose::<Body, World>::from_parts(
                        BodyId::new(WAND),
                        (),
                        [tip[0] - P_TRUE[0], tip[1] - P_TRUE[1], tip[2] - P_TRUE[2]],
                        Rotation::identity(),
                    ),
                    mean_marker_error: 2.0e-4,
                }]),
            }))
            .unwrap();
    }
    let bytes = recorder.finish().unwrap();
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}.augases"));
    std::fs::write(&path, bytes).unwrap();
    path
}

/// Writes an accepted pivot artifact through the real `calibrate` path.
fn write_artifact(name: &str) -> PathBuf {
    let pivot_session = write_session(&format!("{name}_pivot"), &pivot_poses(60, 0.0, false));
    let artifact = fresh_path(&format!("{name}_pivot.toml"));
    let calibrate = auga(&[
        "calibrate",
        "wand-pivot",
        "--session",
        pivot_session.to_str().unwrap(),
        "--body",
        "3",
        "--output",
        artifact.to_str().unwrap(),
    ]);
    assert!(calibrate.status.success(), "{calibrate:?}");
    artifact
}

/// Runs `capture ground-truth` over a session and returns the invocation
/// plus the output path.
fn run_capture_cli(
    name: &str,
    session: &std::path::Path,
    artifact: &std::path::Path,
) -> (std::process::Output, PathBuf) {
    let config = write_file(&format!("{name}_config.toml"), CAPTURE_CONFIG);
    let output = fresh_path(&format!("{name}_gt.toml"));
    let run = auga(&[
        "capture",
        "ground-truth",
        "--session",
        session.to_str().unwrap(),
        "--pivot",
        artifact.to_str().unwrap(),
        "--config",
        config.to_str().unwrap(),
        "--output",
        output.to_str().unwrap(),
    ]);
    (run, output)
}

/// The NULL control is the same 300 samples at rest: one contact point.
/// Only the speed differs, so what changed the verdict is the traverse.
#[test]
fn capture_publishes_nothing_for_a_dragged_wand() {
    let artifact = write_artifact("sweep");
    for (name, speed_m_s, expected_points) in
        [("sweep_moving", 0.0099_f64, 0), ("sweep_still", 0.0, 1)]
    {
        let samples: Vec<(i64, [f64; 3])> = (0..300)
            .map(|i| {
                (
                    10 * i64::from(i),
                    [0.75 + speed_m_s * 0.01 * f64::from(i), 0.75, 0.1],
                )
            })
            .collect();
        let session = write_stamped_session(name, &samples);
        let (run, output) = run_capture_cli(name, &session, &artifact);
        assert!(run.status.success(), "{name}: {run:?}");
        let stdout = String::from_utf8(run.stdout).unwrap();
        assert!(
            stdout.contains(&format!("{expected_points} contact point(s)")),
            "{name}: {stdout}"
        );
        let text = std::fs::read_to_string(&output).unwrap();
        assert_eq!(
            text.matches("[[points]]").count(),
            expected_points,
            "{name}"
        );
    }
}

/// The container is canonical throughout (record stamps strictly
/// increasing); only `RigidBodySample::stamp` is displaced. The NULL
/// control is the same session undisplaced: exit 0 and one point.
#[test]
fn capture_refuses_a_session_whose_sample_stamps_are_out_of_order() {
    let artifact = write_artifact("order");
    let tip = [0.75, 0.75, 0.1];
    // The case a check inside the dwell scan cannot see: the *last* sample
    // of the accepted window displaced 1 ms back.
    let displaced: Vec<(i64, [f64; 3])> = (0..60)
        .map(|i| (if i == 59 { 579 } else { 10 * i }, tip))
        .collect();
    let session = write_stamped_session("order_bad", &displaced);
    let (run, output) = run_capture_cli("order_bad", &session, &artifact);
    assert!(!run.status.success(), "{run:?}");
    assert!(run.stdout.is_empty(), "{run:?}");
    let stderr = String::from_utf8(run.stderr).unwrap();
    assert!(stderr.contains("non-decreasing in time"), "{stderr}");
    assert!(stderr.contains("wand sample 59"), "{stderr}");
    assert!(!output.exists(), "output written after a refusal");

    // NULL control: the same session in order.
    let ordered: Vec<(i64, [f64; 3])> = (0..60).map(|i| (10 * i, tip)).collect();
    let session = write_stamped_session("order_good", &ordered);
    let (run, output) = run_capture_cli("order_good", &session, &artifact);
    assert!(run.status.success(), "{run:?}");
    let text = std::fs::read_to_string(&output).unwrap();
    assert_eq!(text.matches("[[points]]").count(), 1, "{text}");
}

/// A missing or tampered pivot artifact is a nonzero exit with the reason
/// named, and no output file.
#[test]
fn capture_refuses_a_missing_or_tampered_artifact() {
    let session = write_capture_session("badartifact_capture", &[[0.75, 0.75, 0.1]]);
    let config = write_file("badartifact_config.toml", CAPTURE_CONFIG);

    let pivot_session = write_session("badartifact_pivot", &pivot_poses(60, 0.0, false));
    let good = fresh_path("badartifact_pivot.toml");
    assert!(
        auga(&[
            "calibrate",
            "wand-pivot",
            "--session",
            pivot_session.to_str().unwrap(),
            "--body",
            "3",
            "--output",
            good.to_str().unwrap(),
        ])
        .status
        .success()
    );
    let good_text = std::fs::read_to_string(&good).unwrap();
    let tampered = write_file(
        "badartifact_tampered.toml",
        &good_text.replace("format_version = 1", "format_version = 99"),
    );

    for (artifact, expected) in [
        (
            PathBuf::from("/nonexistent/nowhere.toml"),
            "cannot read pivot artifact",
        ),
        (tampered, "format version 99"),
    ] {
        let output = fresh_path("badartifact_gt.toml");
        let run = auga(&[
            "capture",
            "ground-truth",
            "--session",
            session.to_str().unwrap(),
            "--pivot",
            artifact.to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
            "--output",
            output.to_str().unwrap(),
        ]);
        assert!(!run.status.success(), "{artifact:?}: {run:?}");
        let stderr = String::from_utf8(run.stderr).unwrap();
        assert!(stderr.contains(expected), "{artifact:?}: {stderr}");
        assert!(
            !output.exists(),
            "{artifact:?}: output written after a refusal"
        );
    }
}
