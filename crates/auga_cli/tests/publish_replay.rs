#![allow(
    clippy::unwrap_used,
    reason = "process fixtures may panic on a failed contract"
)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use auga::config::DeploymentConfig;
use auga_core::config::ConfigHash;
use auga_core::{
    Body, BodyId, ClockModel, Duration as CoreDuration, Observation, Payload, Pose, Probability,
    Recorder, RigidBodySample, Rotation, SessionEvent, SourceId, Timestamp, World,
};
use auga_io::session::{SessionHeader, SessionRecorder};

static TEMP_SEQUENCE: AtomicUsize = AtomicUsize::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("publish-replay-{}-{sequence}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn run_bounded(args: &[&str], zenoh_config: Option<&Path>) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_auga"));
    command
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(path) = zenoh_config {
        command.env("ZENOH_CONFIG", path);
    }
    let mut child = command.spawn().unwrap();
    let deadline = Instant::now() + Duration::from_secs(8);
    loop {
        if child.try_wait().unwrap().is_some() {
            return child.wait_with_output().unwrap();
        }
        if Instant::now() >= deadline {
            child.kill().unwrap();
            let output = child.wait_with_output().unwrap();
            panic!("child exceeded 8-second bound: args={args:?}, output={output:?}");
        }
        thread::sleep(Duration::from_millis(10));
    }
}

fn invalid_singleton_session() -> Vec<u8> {
    let mut config = DeploymentConfig::example();
    config.body.id = 7;
    config.identity = auga::config::IdentityConfig {
        application_name: "loopback".to_owned(),
        server_version: "1.0.0.0".to_owned(),
        protocol_version: "4.1.0.0".to_owned(),
        high_res_clock_frequency: 1_000_000,
        modeldef_digest: "00".repeat(32),
        server_endpoint: "127.0.0.1:1510".to_owned(),
    };
    config.clock.observed_tier = 2;
    "unestimated:insufficient_samples".clone_into(&mut config.clock.observed_basis);
    config.clock.observed_sigma_secs = 0.005;
    let header = SessionHeader::new(
        ConfigHash::of(&config).unwrap(),
        config.canonical_toml().unwrap(),
    );
    let mut recorder = SessionRecorder::new(header).unwrap();
    recorder
        .record(&SessionEvent::Clock {
            source: SourceId::new(1),
            model: ClockModel {
                offset: CoreDuration::ZERO,
                drift_ppm: 0.0,
                confidence: Probability::new(0.5).unwrap(),
                updated: Timestamp::ORIGIN,
            },
        })
        .unwrap();
    let stamp = Timestamp::ORIGIN;
    recorder
        .record(&SessionEvent::Observation(Observation {
            source: SourceId::new(1),
            seq: 0,
            stamp,
            payload: Payload::Poses(vec![RigidBodySample {
                body: BodyId::new(7),
                stamp,
                pose: Pose::<Body, World>::from_parts(
                    BodyId::new(7),
                    (),
                    [0.0; 3],
                    Rotation::identity(),
                )
                .expect("finite pose"),
                mean_marker_error: 0.001,
            }]),
        }))
        .unwrap();
    recorder.finish().unwrap()
}

fn valid_replay_session() -> Vec<u8> {
    let mut config = DeploymentConfig::example();
    config.body.id = 7;
    config.ros.rate_hz = 10.0;
    config.pose.max_extrapolation_ms = 3_000;
    config.health.max_frame_interval_ms = 5_000;
    config.health.down_after_ms = 10_000;
    config.identity = auga::config::IdentityConfig {
        application_name: "loopback".to_owned(),
        server_version: "1.0.0.0".to_owned(),
        protocol_version: "4.1.0.0".to_owned(),
        high_res_clock_frequency: 1_000_000,
        modeldef_digest: "00".repeat(32),
        server_endpoint: "127.0.0.1:1510".to_owned(),
    };
    config.clock.observed_tier = 2;
    "unestimated:insufficient_samples".clone_into(&mut config.clock.observed_basis);
    config.clock.observed_sigma_secs = 0.005;
    let header = SessionHeader::new(
        ConfigHash::of(&config).unwrap(),
        config.canonical_toml().unwrap(),
    );
    let mut recorder = SessionRecorder::new(header).unwrap();
    recorder
        .record(&SessionEvent::Clock {
            source: SourceId::new(1),
            model: ClockModel {
                offset: CoreDuration::ZERO,
                drift_ppm: 0.0,
                confidence: Probability::new(0.5).unwrap(),
                updated: Timestamp::ORIGIN,
            },
        })
        .unwrap();
    for seq in 0..24_u64 {
        let nanos = i64::try_from(seq).unwrap() * 100_000_000;
        let stamp = Timestamp::from_nanos(nanos);
        recorder
            .record(&SessionEvent::Observation(Observation {
                source: SourceId::new(1),
                seq,
                stamp,
                payload: Payload::Poses(vec![RigidBodySample {
                    body: BodyId::new(7),
                    stamp,
                    pose: Pose::<Body, World>::from_parts(
                        BodyId::new(7),
                        (),
                        [nanos as f64 * 1.0e-11, 0.0, 0.0],
                        Rotation::identity(),
                    )
                    .expect("finite pose"),
                    mean_marker_error: 0.001,
                }]),
            }))
            .unwrap();
    }
    recorder.finish().unwrap()
}

#[test]
fn help_documents_publish_replay_and_required_positional_session() {
    let root_help = run_bounded(&["--help"], None);
    assert!(root_help.status.success(), "{root_help:?}");
    let root_stdout = String::from_utf8(root_help.stdout).unwrap();
    assert!(root_stdout.contains("publish-replay"), "{root_stdout}");

    let command_help = run_bounded(&["publish-replay", "--help"], None);
    assert!(command_help.status.success(), "{command_help:?}");
    let command_stdout = String::from_utf8(command_help.stdout).unwrap();
    assert!(command_stdout.contains("<SESSION>"), "{command_stdout}");
    assert!(command_stdout.contains("--node-name"), "{command_stdout}");
    assert!(command_stdout.contains("auga_replay"), "{command_stdout}");
    assert!(command_stdout.contains("--no-graph"), "{command_stdout}");
    assert!(
        command_stdout.contains("publish-replay"),
        "{command_stdout}"
    );

    let missing = run_bounded(&["publish-replay"], None);
    assert!(!missing.status.success(), "{missing:?}");
    let missing_stderr = String::from_utf8(missing.stderr).unwrap();
    assert!(missing_stderr.contains("<SESSION>"), "{missing_stderr}");
}

#[test]
fn invalid_complete_session_fails_before_reading_zenoh_config() {
    let temp = TempDir::new();
    let session_path = temp.path().join("singleton.augases");
    fs::write(&session_path, invalid_singleton_session()).unwrap();
    let config_path = temp.path().join("invalid-zenoh.json5");
    fs::write(&config_path, "this is not valid JSON5 {").unwrap();

    let output = run_bounded(
        &["publish-replay", session_path.to_str().unwrap()],
        Some(&config_path),
    );
    assert!(!output.status.success(), "{output:?}");
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("fewer than two valid pose records"),
        "expected facade validation cause before transport setup; stderr={stderr:?}"
    );
    assert!(
        !stderr.contains("JSON5") && !stderr.contains("zenoh config"),
        "transport config was read before complete replay validation: {stderr}"
    );
}

#[test]
fn valid_replay_publishes_each_snapshot_to_all_three_topics() {
    let temp = TempDir::new();
    let session_path = temp.path().join("valid-replay.augases");
    fs::write(&session_path, valid_replay_session()).unwrap();
    let config_path = temp.path().join("zenoh-loopback.json5");
    fs::write(
        &config_path,
        r"{
            listen: { endpoints: [] },
            connect: { endpoints: [] },
            scouting: { multicast: { enabled: false }, gossip: { enabled: false } }
        }",
    )
    .unwrap();

    let output = run_bounded(
        &["publish-replay", session_path.to_str().unwrap()],
        Some(&config_path),
    );
    assert!(
        output.status.success(),
        "publish-replay failed: stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        stdout.contains("snapshots=24 scheduled_samples=24 skipped_deadlines=0 gap_observations=0 accepted_puts_dem=24 accepted_puts_cloud=24 accepted_puts_health=24 subscriber_receipts=unmeasured"),
        "unexpected publication summary: {stdout}"
    );
}

#[test]
fn replay_graph_name_is_validated_and_opt_out_uses_legacy_path() {
    let temp = TempDir::new();
    let session_path = temp.path().join("graph-options.augases");
    fs::write(&session_path, valid_replay_session()).unwrap();
    let config_path = temp.path().join("zenoh.json5");
    fs::write(
        &config_path,
        r"{
        listen: { endpoints: [] }, connect: { endpoints: [] },
        scouting: { multicast: { enabled: false }, gossip: { enabled: false } }
    }",
    )
    .unwrap();
    let invalid = run_bounded(
        &[
            "publish-replay",
            session_path.to_str().unwrap(),
            "--node-name",
            "/invalid",
        ],
        Some(&config_path),
    );
    assert!(!invalid.status.success(), "{invalid:?}");
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("invalid ROS node name"));
    let legacy = run_bounded(
        &[
            "publish-replay",
            session_path.to_str().unwrap(),
            "--node-name",
            "/ignored",
            "--no-graph",
        ],
        Some(&config_path),
    );
    assert!(legacy.status.success(), "{legacy:?}");
    assert!(String::from_utf8_lossy(&legacy.stdout).contains("accepted_puts_cloud=24"));
}
