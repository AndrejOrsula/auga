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
    config.clock.observed_basis = "unestimated:insufficient_samples".to_owned();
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
                ),
                mean_marker_error: 0.001,
            }]),
        }))
        .unwrap();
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
