#![allow(clippy::unwrap_used, reason = "tests may panic on a failed contract")]

use std::net::{Ipv4Addr, SocketAddrV4, UdpSocket};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;
use std::time::Duration as StdDuration;

use auga::config::DeploymentConfig;
use auga_core::config::ConfigHash;
use auga_core::{
    Body, BodyId, ClockModel, Duration, Observation, Payload, Pose, Probability, Recorder,
    RigidBodySample, Rotation, SessionEvent, SourceId, Timestamp, World,
};
use auga_io::session::{SessionHeader, SessionRecorder, SessionReplayer, stream_hash};
use natnet::{
    ConnectionInfo, DataSet, ModelDef, RigidBodyDef, ServerInfo, SyntheticServer, Version,
};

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

/// A complete corrected-stamp session for the compiled replay/export
/// process checks. The body moves and one empty pose frame records a gap;
/// no terrain product is fabricated.
fn write_pipeline_session(name: &str) -> PathBuf {
    let mut config = DeploymentConfig::example();
    config.body.id = 7;
    "loopback".clone_into(&mut config.identity.application_name);
    "1.0.0.0".clone_into(&mut config.identity.server_version);
    "4.1.0.0".clone_into(&mut config.identity.protocol_version);
    config.identity.modeldef_digest = "00".repeat(32);
    "127.0.0.1:1510".clone_into(&mut config.identity.server_endpoint);
    config.clock.observed_tier = 2;
    "unestimated:insufficient_samples".clone_into(&mut config.clock.observed_basis);
    config.clock.observed_sigma_secs = 0.005;
    let canonical = config.canonical_toml().unwrap();
    let hash = ConfigHash::of(&config).unwrap();
    let header = SessionHeader::new(hash, canonical).with_calibration(Vec::new());
    let mut recorder = SessionRecorder::new(header).unwrap();
    recorder
        .record(&SessionEvent::Clock {
            source: SourceId::new(1),
            model: ClockModel {
                offset: Duration::ZERO,
                drift_ppm: 0.0,
                confidence: Probability::new(0.5).unwrap(),
                updated: Timestamp::ORIGIN,
            },
        })
        .unwrap();
    for (seq, nanos) in [0_i64, 10_000_000, 20_000_000, 50_000_000]
        .into_iter()
        .enumerate()
    {
        let payload = if seq == 2 {
            Payload::Poses(Vec::new())
        } else {
            Payload::Poses(vec![RigidBodySample {
                body: BodyId::new(7),
                stamp: Timestamp::from_nanos(nanos),
                pose: Pose::<Body, World>::from_parts(
                    BodyId::new(7),
                    (),
                    [seq as f64 * 0.01, 0.0, 0.0],
                    Rotation::identity(),
                ),
                mean_marker_error: 0.001,
            }])
        };
        recorder
            .record(&SessionEvent::Observation(Observation {
                source: SourceId::new(1),
                seq: seq as u64,
                stamp: Timestamp::from_nanos(nanos),
                payload,
            }))
            .unwrap();
        recorder
            .record(&SessionEvent::Observation(Observation {
                source: SourceId::new(1),
                seq: seq as u64,
                stamp: Timestamp::from_nanos(nanos),
                payload: Payload::Markers(Vec::new()),
            }))
            .unwrap();
    }
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}.augases"));
    std::fs::write(&path, recorder.finish().unwrap()).unwrap();
    path
}

#[test]
fn compiled_replay_and_export_are_repeatable_and_nonempty() {
    let session = write_pipeline_session("spine_process");
    let replay_out = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("spine_replay.augaexp");
    let export_out = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("spine_export.augaexp");
    let replay = auga(&[
        "replay",
        "--session",
        session.to_str().unwrap(),
        "--output",
        replay_out.to_str().unwrap(),
    ]);
    assert!(replay.status.success(), "{replay:?}");
    let export = auga(&[
        "export",
        "--session",
        session.to_str().unwrap(),
        "--output",
        export_out.to_str().unwrap(),
    ]);
    assert!(export.status.success(), "{export:?}");
    let replay_bytes = std::fs::read(replay_out).unwrap();
    let export_bytes = std::fs::read(export_out).unwrap();
    assert!(replay_bytes.starts_with(b"AUGAEXP/1"));
    assert!(!replay_bytes.is_empty());
    assert_eq!(replay_bytes, export_bytes);
    let products = auga::replay_session(&std::fs::read(&session).unwrap()).unwrap();
    assert_eq!(products.poses.count, 3);
    assert_eq!(products.exclusions.count, 5);
    assert_eq!(products.health.count, 1);
    assert_eq!(products.ros.count, 3);
    assert_eq!(
        u32::from_le_bytes(products.poses.records[0..4].try_into().unwrap()),
        7
    );
    assert_eq!(
        i64::from_le_bytes(products.poses.records[4..12].try_into().unwrap()),
        0
    );
    assert_eq!(
        f64::from_bits(u64::from_le_bytes(
            products.poses.records[12..20].try_into().unwrap()
        )),
        0.0
    );
    let third = 2 * 76;
    assert_eq!(
        i64::from_le_bytes(
            products.poses.records[third + 4..third + 12]
                .try_into()
                .unwrap()
        ),
        50_000_000
    );
    assert_eq!(
        f64::from_bits(u64::from_le_bytes(
            products.poses.records[third + 12..third + 20]
                .try_into()
                .unwrap()
        )),
        0.03
    );
    let stdout = String::from_utf8(export.stdout).unwrap();
    assert!(stdout.contains("poses="), "{stdout}");
    assert!(stdout.contains("session_hash="), "{stdout}");
    assert!(
        stdout
            .contains("pose_hash=bedce4118b0f5cb308d1b5dd3c70fe35aa6ae00ad1632c4e3449dd0eb22678c8")
    );
    assert!(stdout.contains(
        "exclusion_hash=14aa038715fd3a08ab4f46930bb114da9efea9f952866335ba50ec7d3ac39919"
    ));
    assert!(
        stdout.contains(
            "health_hash=b08bc139c128189f0c467d2ad55e44ece5c0a37dab52a6537180e85f22c5963a"
        )
    );
    assert!(
        stdout
            .contains("ros_hash=c0512d26fcbaeedae82f01b7213d6e5233d5c85471d5e904b525b41a78bef4dc")
    );
    assert!(stdout.contains("ros_records=3"), "{stdout}");
}

#[test]
fn compiled_run_uses_loopback_serverinfo_modeldef_and_data_peer() {
    let command_server =
        UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::new(127, 0, 0, 2), 0)).unwrap();
    let command_addr = match command_server.local_addr().unwrap() {
        std::net::SocketAddr::V4(addr) => addr,
        other => panic!("unexpected command address {other}"),
    };
    let data_server = UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::new(127, 0, 0, 2), 0)).unwrap();
    let data_port = match data_server.local_addr().unwrap() {
        std::net::SocketAddr::V4(addr) => addr.port(),
        other => panic!("unexpected data address {other}"),
    };
    command_server
        .set_read_timeout(Some(StdDuration::from_secs(2)))
        .unwrap();
    let info = ServerInfo {
        application_name: "LoopbackMotive".to_owned(),
        server_version: Version::new(3, 1, 2, 1),
        protocol_version: Version::V4_1,
        // The loopback server intentionally has no usable source clock. The
        // run path must therefore use its documented deterministic receive
        // seam, which we set below to 20 Hz so the source-time dropout gap
        // remains wider than the pose reach bound.
        high_res_clock_frequency: 0,
        connection: ConnectionInfo {
            data_port,
            multicast: false,
            multicast_group: [0, 0, 0, 0],
        },
    };
    let modeldef = ModelDef {
        datasets: vec![DataSet::RigidBody(RigidBodyDef {
            name: "loop-body".to_owned(),
            id: 7,
            parent_id: -1,
            offset: [0.0; 3],
            tail: vec![0, 0, 0, 0],
        })],
    };
    let info_datagram = info.to_datagram().unwrap();
    let modeldef_datagram = modeldef.to_datagram(Version::V4_1).unwrap();
    let command_thread = thread::spawn(move || {
        let mut request = vec![0_u8; 65_507];
        let (_, peer) = command_server.recv_from(&mut request).unwrap();
        command_server.send_to(&info_datagram, peer).unwrap();
        let (_, peer) = command_server.recv_from(&mut request).unwrap();
        command_server.send_to(&modeldef_datagram, peer).unwrap();
        thread::sleep(StdDuration::from_millis(60));
        let source = SyntheticServer::new(Version::V4_1, 0);
        for (frame, time) in [
            (0_i32, 0.00_f64),
            (1, 0.05),
            (2, 0.10),
            (3, 0.15),
            (4, 0.20),
            (5, 0.25),
        ] {
            let wire = if matches!(frame, 2 | 3) {
                source
                    .datagram(frame, time, &[natnet::PlannedBody::dropout(7)])
                    .unwrap()
            } else {
                source
                    .datagram(
                        frame,
                        time,
                        &[natnet::PlannedBody::tracked(
                            7,
                            [frame as f32 * 0.01, 0.0, 0.0],
                            [0.0, 0.0, 0.0, 1.0],
                        )],
                    )
                    .unwrap()
            };
            data_server
                .send_to(&wire, SocketAddrV4::new(Ipv4Addr::LOCALHOST, data_port))
                .unwrap();
        }
    });
    let mut config = DeploymentConfig::example();
    config.source.interface = "127.0.0.1".to_owned();
    config.source.server = "127.0.0.2".to_owned();
    config.source.command_port = command_addr.port();
    config.source.data_port = data_port;
    config.source.body_name = "loop-body".to_owned();
    config.body.name = "loop-body".to_owned();
    config.source.nominal_rate_hz = 20.0;
    config.pose.max_extrapolation_ms = 60;
    config.limits.max_frames = 6;
    let config_path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("loopback_run.toml");
    let session_path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("loopback_run.augases");
    remove_file_if_present(&session_path);
    std::fs::write(&config_path, config.canonical_toml().unwrap()).unwrap();
    let run = auga(&[
        "run",
        "--config",
        config_path.to_str().unwrap(),
        "--output",
        session_path.to_str().unwrap(),
    ]);
    command_thread.join().unwrap();
    assert!(run.status.success(), "{run:?}");
    let run_stdout = String::from_utf8(run.stdout).unwrap();
    assert!(
        run_stdout.contains("recorded frames=6 valid_poses=4"),
        "{run_stdout}"
    );
    assert!(
        session_path.is_file(),
        "run did not create {session_path:?}"
    );
    let session = std::fs::read(&session_path).unwrap();
    assert!(session.starts_with(b"AUGASES\0"));
    assert!(session.len() > 100);
    let session_replayer = SessionReplayer::open(&session).unwrap();
    let expected_config_hash =
        *blake3::hash(session_replayer.header().config_toml.as_bytes()).as_bytes();
    assert!(session_replayer.header().calibration.is_empty());
    let expected_calibration_hash = *blake3::hash(&[]).as_bytes();
    let expected_session_hash = stream_hash(session_replayer.events()).unwrap();
    assert_eq!(
        expected_config_hash,
        *session_replayer.config_hash().as_bytes()
    );
    assert_eq!(
        expected_calibration_hash,
        *session_replayer.calibration_hash().as_bytes()
    );

    // Both compiled consumers read the exact AUGASES image emitted by the
    // compiled run. The export process is not fed a direct fixture or the
    // replay process's derived bytes: those bytes are AUGAEXP, not AUGASES.
    let replay_path =
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("loopback_run_replay.augaexp");
    let replay_repeat_path =
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("loopback_run_replay_repeat.augaexp");
    let export_path =
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("loopback_run_export.augaexp");
    remove_file_if_present(&replay_path);
    remove_file_if_present(&replay_repeat_path);
    remove_file_if_present(&export_path);
    let replay = auga(&[
        "replay",
        "--session",
        session_path.to_str().unwrap(),
        "--output",
        replay_path.to_str().unwrap(),
    ]);
    let replay_repeat = auga(&[
        "replay",
        "--session",
        session_path.to_str().unwrap(),
        "--output",
        replay_repeat_path.to_str().unwrap(),
    ]);
    let export = auga(&[
        "export",
        "--session",
        session_path.to_str().unwrap(),
        "--output",
        export_path.to_str().unwrap(),
    ]);
    assert!(replay.status.success(), "{replay:?}");
    assert!(replay_repeat.status.success(), "{replay_repeat:?}");
    assert!(export.status.success(), "{export:?}");
    let replay_bytes = std::fs::read(&replay_path).unwrap();
    let replay_repeat_bytes = std::fs::read(&replay_repeat_path).unwrap();
    let export_bytes = std::fs::read(&export_path).unwrap();
    assert!(replay_bytes.starts_with(b"AUGAEXP/1"));
    assert_eq!(replay_bytes, replay_repeat_bytes);
    assert_eq!(replay_bytes, export_bytes);

    // This is the run-derived oracle. The supplemental fixture above proves
    // the same product family encoders, but cannot prove that run wrote the
    // corrected observations that the compiled consumers then read.
    let replay_export = parse_export(&replay_bytes).unwrap();
    let exported_export = parse_export(&export_bytes).unwrap();
    assert_eq!(replay_export, exported_export);
    assert_eq!(replay_export.source_id, 1);
    assert_eq!(replay_export.body_id, 7);
    assert_eq!(replay_export.high_res_clock_frequency, 0);
    assert_eq!(replay_export.identity[0], "loop-body");
    assert_eq!(replay_export.identity[1], "4.1.0.0");
    assert_eq!(replay_export.identity[2], "LoopbackMotive");
    assert_eq!(replay_export.identity[3], "3.1.2.1");
    assert_eq!(
        replay_export.identity[4],
        "50e34e8dd8af03e196b4ff3c06f9d292b283097e61f2931da229665dffe89db9"
    );
    assert_eq!(
        replay_export.identity[5],
        format!("127.0.0.2:{}", command_addr.port())
    );
    assert_eq!(replay_export.config_hash, expected_config_hash);
    assert_eq!(
        replay_export.config_hash,
        *session_replayer.config_hash().as_bytes()
    );
    assert_eq!(replay_export.calibration_hash, expected_calibration_hash);
    assert_eq!(
        replay_export.calibration_hash,
        *session_replayer.calibration_hash().as_bytes()
    );
    assert_eq!(
        replay_export.session_hash,
        *expected_session_hash.as_bytes()
    );

    let expected_poses = expected_pose_records();
    let expected_exclusions = expected_exclusion_records();
    let expected_health = expected_health_records();
    let poses = replay_export.family(1);
    let exclusions = replay_export.family(2);
    let health = replay_export.family(3);
    let ros = replay_export.family(4);
    assert_eq!(poses.count, 4);
    assert_eq!(exclusions.count, 25);
    assert_eq!(health.count, 1);
    assert_eq!(ros.count, 3);
    assert_eq!(poses.records, expected_poses);
    assert_eq!(exclusions.records, expected_exclusions);
    assert_eq!(health.records, expected_health);
    assert_eq!(family_hash(1, poses.records), poses.hash);
    assert_eq!(family_hash(2, exclusions.records), exclusions.hash);
    assert_eq!(family_hash(3, health.records), health.hash);
    assert_eq!(
        digest_hex(&poses.hash),
        "47ae34e75f3c71da0d155ab83324b2c782223624a97ff39c2c87dd50fb77019c"
    );
    assert_eq!(
        digest_hex(&exclusions.hash),
        "468dff233602bdf856da9515a21d85ae928c5572cddf3a9fc90971dd99eaeeb4"
    );
    assert_eq!(
        digest_hex(&health.hash),
        "b1d293efe90c14a3c6240774e6a0d1e1a8a81a972d2c5f702abdbb865c8722e2"
    );
    assert_eq!(
        digest_hex(&ros.hash),
        "d0115f6facc80251034d337242a9a77da0b21dea0789e2259fbe77e42eeed1a6"
    );

    let pose_stamps: Vec<i64> = expected_poses
        .chunks_exact(76)
        .map(|record| i64::from_le_bytes(record[4..12].try_into().unwrap()))
        .collect();
    assert_eq!(pose_stamps, [0, 50_000_000, 200_000_000, 250_000_000]);
    let gaps = pose_gap_windows(exclusions.records);
    assert!(!gaps.is_empty(), "the dropout gap must be materialized");
    assert_eq!(gaps.first().unwrap().0, 50_000_000);
    assert_eq!(gaps.last().unwrap().1, 200_000_000);
    assert!(gaps.iter().all(|(_, _, reason)| *reason == 1));
    assert_eq!(gaps.len(), 15);
    parse_ros_records(ros.records);

    let replay_stdout = String::from_utf8(replay.stdout).unwrap();
    let export_stdout = String::from_utf8(export.stdout).unwrap();
    for stdout in [&replay_stdout, &export_stdout] {
        assert!(
            stdout.contains("exported poses=4 exclusions=25 health_records=1 ros_records=3"),
            "{stdout}"
        );
        assert!(stdout.contains(&format!(
            "session_hash={}",
            digest_hex(&replay_export.session_hash)
        )));
        assert!(stdout.contains(&format!("pose_hash={}", digest_hex(&poses.hash))));
        assert!(stdout.contains(&format!("exclusion_hash={}", digest_hex(&exclusions.hash))));
        assert!(stdout.contains(&format!("health_hash={}", digest_hex(&health.hash))));
        assert!(stdout.contains(&format!("ros_hash={}", digest_hex(&ros.hash))));
    }
}

#[derive(Debug, PartialEq, Eq)]
struct ParsedExport<'a> {
    config_hash: [u8; 32],
    calibration_hash: [u8; 32],
    session_hash: [u8; 32],
    source_id: u32,
    body_id: u32,
    high_res_clock_frequency: u64,
    identity: Vec<String>,
    families: Vec<ParsedFamily<'a>>,
}

impl ParsedExport<'_> {
    fn family(&self, tag: u8) -> &ParsedFamily<'_> {
        self.families
            .iter()
            .find(|family| family.tag == tag)
            .unwrap_or_else(|| panic!("missing AUGAEXP family tag {tag}"))
    }
}

#[derive(Debug, PartialEq, Eq)]
struct ParsedFamily<'a> {
    tag: u8,
    count: u64,
    hash: [u8; 32],
    records: &'a [u8],
}

struct ExportReader<'a> {
    bytes: &'a [u8],
    cursor: usize,
}

impl<'a> ExportReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, cursor: 0 }
    }

    fn take(&mut self, length: usize) -> Result<&'a [u8], String> {
        let end = self
            .cursor
            .checked_add(length)
            .ok_or_else(|| "AUGAEXP cursor overflow".to_owned())?;
        if end > self.bytes.len() {
            return Err(format!(
                "AUGAEXP truncated at {}: need {length} bytes, have {}",
                self.cursor,
                self.bytes.len().saturating_sub(self.cursor)
            ));
        }
        let result = &self.bytes[self.cursor..end];
        self.cursor = end;
        Ok(result)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], String> {
        self.take(N).and_then(|bytes| {
            bytes
                .try_into()
                .map_err(|_| format!("AUGAEXP expected {N} bytes"))
        })
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.array::<1>()?[0])
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn string(&mut self) -> Result<String, String> {
        let length = usize::try_from(self.u32()?)
            .map_err(|_| "AUGAEXP string length overflow".to_owned())?;
        if length > 1024 {
            return Err(format!("AUGAEXP string exceeds test bound: {length}"));
        }
        String::from_utf8(self.take(length)?.to_vec())
            .map_err(|error| format!("AUGAEXP identity is not UTF-8: {error}"))
    }

    fn is_empty(&self) -> bool {
        self.cursor == self.bytes.len()
    }
}

/// Parse and validate the complete bounded AUGAEXP payload, including the
/// family bytes and their domain-separated hashes. Header metadata alone is
/// not sufficient: every family must have the expected framing and payload.
fn parse_export(bytes: &[u8]) -> Result<ParsedExport<'_>, String> {
    let mut reader = ExportReader::new(bytes);
    if reader.array::<9>()? != *b"AUGAEXP/1" {
        return Err("AUGAEXP magic/version mismatch".to_owned());
    }
    if reader.u32()? != 1 {
        return Err("AUGAEXP wire version mismatch".to_owned());
    }
    let config_hash = reader.array()?;
    let calibration_hash = reader.array()?;
    let session_hash = reader.array()?;
    let source_id = reader.u32()?;
    let body_id = reader.u32()?;
    let high_res_clock_frequency = reader.u64()?;
    let identity = (0..6)
        .map(|_| reader.string())
        .collect::<Result<Vec<_>, _>>()?;
    let family_count = reader.u32()?;
    if family_count != 4 {
        return Err(format!(
            "AUGAEXP family count is {family_count}, expected 4"
        ));
    }
    let mut families = Vec::with_capacity(4);
    for _ in 0..family_count {
        let tag = reader.u8()?;
        let count = reader.u64()?;
        let hash = reader.array()?;
        let length = usize::try_from(reader.u64()?)
            .map_err(|_| "AUGAEXP family length overflow".to_owned())?;
        let records = reader.take(length)?;
        if !matches!(tag, 1..=4) {
            return Err(format!("AUGAEXP unknown family tag {tag}"));
        }
        if family_hash(tag, records) != hash {
            return Err(format!(
                "AUGAEXP family {tag} hash does not cover its payload"
            ));
        }
        families.push(ParsedFamily {
            tag,
            count,
            hash,
            records,
        });
    }
    if !reader.is_empty() {
        return Err("AUGAEXP has trailing bytes".to_owned());
    }
    let tags: Vec<u8> = families.iter().map(|family| family.tag).collect();
    if tags != [1, 2, 3, 4] {
        return Err(format!(
            "AUGAEXP family tags are {tags:?}; expected canonical serialized order [1, 2, 3, 4]"
        ));
    }
    Ok(ParsedExport {
        config_hash,
        calibration_hash,
        session_hash,
        source_id,
        body_id,
        high_res_clock_frequency,
        identity,
        families,
    })
}

fn family_hash(tag: u8, records: &[u8]) -> [u8; 32] {
    let domain = match tag {
        1 => b"AUGAEXP/1/poses".as_slice(),
        2 => b"AUGAEXP/1/exclusions".as_slice(),
        3 => b"AUGAEXP/1/health".as_slice(),
        4 => b"AUGAEXP/1/ros-cdr".as_slice(),
        other => panic!("unknown AUGAEXP family tag {other}"),
    };
    let mut hasher = blake3::Hasher::new();
    hasher.update(domain);
    hasher.update(&[0]);
    hasher.update(records);
    *hasher.finalize().as_bytes()
}

fn expected_pose_records() -> Vec<u8> {
    let mut records = Vec::with_capacity(4 * 76);
    let h = core::f64::consts::FRAC_1_SQRT_2;
    for (stamp, frame) in [
        (0_i64, 0.0_f32),
        (50_000_000, 1.0_f32),
        (200_000_000, 4.0_f32),
        (250_000_000, 5.0_f32),
    ] {
        put_u32(&mut records, 7);
        put_i64(&mut records, stamp);
        let x = f64::from(frame * 0.01_f32);
        for value in [x, 0.0, 0.0, h, h, 0.0, 0.0, 0.0] {
            put_u64(&mut records, value.to_bits());
        }
    }
    records
}

struct ExpectedExclusionVolume {
    from: i64,
    until: i64,
    min: [u32; 3],
    max: [u32; 3],
    bridge: u64,
    inflation: u64,
}

fn expected_exclusion_records() -> Vec<u8> {
    // Independent expected AABB bytes for the 10 covered 10-ms substeps.
    // The 15 following rows are the deliberate 50--200 ms pose-gap windows.
    let volumes = [
        ExpectedExclusionVolume {
            from: 0,
            until: 10_000_000,
            min: [0xbf03a28b, 0xbebb7e6d, 0xbed51806],
            max: [0x3f04a8af, 0x3ebb7e6d, 0x3ed51806],
            bridge: 0x3fc0bec710278623,
            inflation: 0x3fc154072909ad80,
        },
        ExpectedExclusionVolume {
            from: 10_000_000,
            until: 20_000_000,
            min: [0xbf109d44, 0xbed67a04, 0xbef0139d],
            max: [0x3f12a98d, 0x3ed67a04, 0x3ef0139d],
            bridge: 0x3fc0bec710278623,
            inflation: 0x3fc812ecef2ead14,
        },
        ExpectedExclusionVolume {
            from: 20_000_000,
            until: 30_000_000,
            min: [0xbf109d44, 0xbed67a04, 0xbef0139d],
            max: [0x3f132ca0, 0x3ed67a04, 0x3ef0139d],
            bridge: 0x3fc0bec710278623,
            inflation: 0x3fc812ecef2ead14,
        },
        ExpectedExclusionVolume {
            from: 30_000_000,
            until: 40_000_000,
            min: [0xbf101a31, 0xbed67a04, 0xbef0139d],
            max: [0x3f132ca0, 0x3ed67a04, 0x3ef0139d],
            bridge: 0x3fc0bec710278623,
            inflation: 0x3fc812ecef2ead13,
        },
        ExpectedExclusionVolume {
            from: 40_000_000,
            until: 50_000_000,
            min: [0xbf021953, 0xbebb7e6d, 0xbed51806],
            max: [0x3f0631e7, 0x3ebb7e6d, 0x3ed51806],
            bridge: 0x3fc0bec710278623,
            inflation: 0x3fc154072909ad80,
        },
        ExpectedExclusionVolume {
            from: 200_000_000,
            until: 210_000_000,
            min: [0xbef2ca33, 0xbebb7e6d, 0xbed51806],
            max: [0x3f0ee620, 0x3ebb7e6d, 0x3ed51806],
            bridge: 0x3fc0bec710278623,
            inflation: 0x3fc154072909ad80,
        },
        ExpectedExclusionVolume {
            from: 210_000_000,
            until: 220_000_000,
            min: [0xbf065fd3, 0xbed67a04, 0xbef0139d],
            max: [0x3f1ce6fe, 0x3ed67a04, 0x3ef0139d],
            bridge: 0x3fc0bec710278623,
            inflation: 0x3fc812ecef2ead11,
        },
        ExpectedExclusionVolume {
            from: 220_000_000,
            until: 230_000_000,
            min: [0xbf065fd3, 0xbed67a04, 0xbef0139d],
            max: [0x3f1d6a10, 0x3ed67a04, 0x3ef0139d],
            bridge: 0x3fc0bec710278623,
            inflation: 0x3fc812ecef2ead11,
        },
        ExpectedExclusionVolume {
            from: 230_000_000,
            until: 240_000_000,
            min: [0xbf05dcc1, 0xbed67a04, 0xbef0139d],
            max: [0x3f1d6a10, 0x3ed67a04, 0x3ef0139d],
            bridge: 0x3fc0bec710278623,
            inflation: 0x3fc812ecef2ead11,
        },
        ExpectedExclusionVolume {
            from: 240_000_000,
            until: 250_000_000,
            min: [0xbeefb7c5, 0xbebb7e6d, 0xbed51806],
            max: [0x3f106f57, 0x3ebb7e6d, 0x3ed51806],
            bridge: 0x3fc0bec710278623,
            inflation: 0x3fc154072909ad78,
        },
    ];
    let mut records = Vec::with_capacity(940);
    for volume in volumes {
        records.extend_from_slice(&[1]);
        put_u32(&mut records, 7);
        put_i64(&mut records, volume.from);
        put_i64(&mut records, volume.until);
        for bits in volume.min.into_iter().chain(volume.max) {
            put_u32(&mut records, bits);
        }
        put_u64(&mut records, volume.bridge);
        put_u64(&mut records, volume.inflation);
    }
    for from in (50_000_000_i64..200_000_000).step_by(10_000_000) {
        records.extend_from_slice(&[2]);
        put_u32(&mut records, 7);
        put_i64(&mut records, from);
        put_i64(&mut records, from + 10_000_000);
        records.push(1);
    }
    records
}

fn expected_health_records() -> Vec<u8> {
    let mut records = Vec::with_capacity(418);
    records.extend_from_slice(b"CLK1");
    records.push(3);
    let basis = b"unestimated:no_source_stamp";
    put_u32(&mut records, basis.len() as u32);
    records.extend_from_slice(basis);
    put_u64(&mut records, 0x3f77a5f4d3ebc68b);
    put_u32(&mut records, 1);
    for value in [12_u64, 6, 0, 0, 0, 6, 0, 0, 0] {
        put_u64(&mut records, value);
    }
    put_option_u64(&mut records, Some(0));
    put_option_u64(&mut records, Some(5));
    put_option_i64(&mut records, Some(50_000_000));
    for _ in 0..3 {
        records.extend_from_slice(&[1]);
        for value in [0_u64, 0, 0, 6, 6] {
            put_u64(&mut records, value);
        }
    }
    put_option_u64(&mut records, Some(0));
    put_option_i64(&mut records, Some(250_000_000));
    put_u64(&mut records, 1);
    put_u32(&mut records, 7);
    records.push(1);
    put_i64(&mut records, 250_000_000);
    put_u64(&mut records, 5);
    for value in [6_u64, 4, 2, 2, 0, 0] {
        put_u64(&mut records, value);
    }
    records.push(1);
    put_u64(&mut records, 0);
    records.push(1);
    put_u64(&mut records, 0);
    put_i64(&mut records, 0);
    put_i64(&mut records, 250_000_000);
    records.push(1);
    put_i64(&mut records, 200_000_000);
    records.extend_from_slice(&[0; 10]);
    records
}

fn parse_ros_records(records: &[u8]) {
    let mut reader = ExportReader::new(records);
    for (name, length) in [
        ("grid_map_msgs/msg/GridMap", 504_usize),
        ("sensor_msgs/msg/PointCloud2", 161),
        ("diagnostic_msgs/msg/DiagnosticArray", 730),
    ] {
        let found = reader.string().unwrap();
        assert_eq!(found, name);
        let payload_length = usize::try_from(reader.u64().unwrap()).unwrap();
        assert_eq!(payload_length, length);
        assert!(
            !reader.take(payload_length).unwrap().is_empty(),
            "ROS CDR payload for {name} is empty"
        );
    }
    assert!(reader.is_empty(), "ROS family has trailing bytes");
}

fn put_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_i64(out: &mut Vec<u8>, value: i64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_option_u64(out: &mut Vec<u8>, value: Option<u64>) {
    match value {
        Some(value) => {
            out.push(1);
            put_u64(out, value);
        }
        None => out.push(0),
    }
}

fn put_option_i64(out: &mut Vec<u8>, value: Option<i64>) {
    match value {
        Some(value) => {
            out.push(1);
            put_i64(out, value);
        }
        None => out.push(0),
    }
}

fn remove_file_if_present(path: &Path) {
    match std::fs::remove_file(path) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => panic!("cannot remove stale fixture {}: {error}", path.display()),
    }
    assert!(
        !path.exists(),
        "fixture path still exists: {}",
        path.display()
    );
}

/// Hex rendering for the fixed-width family digests printed by the CLI.
fn digest_hex(digest: &[u8; 32]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Decodes the bounded exclusion-family records enough to prove the gap arm.
/// Tag 2 is `UncoveredWindow`; its final byte is the explicit `PoseGap`
/// reason. The test does not treat a nonempty family as proof of a gap.
fn pose_gap_windows(records: &[u8]) -> Vec<(i64, i64, u8)> {
    let mut cursor = 0_usize;
    let mut gaps = Vec::new();
    while cursor < records.len() {
        let tag = records[cursor];
        cursor += 1;
        match tag {
            1 => {
                assert!(records.len() - cursor >= 60, "truncated exclusion record");
                cursor += 60;
            }
            2 => {
                assert!(records.len() - cursor >= 21, "truncated gap record");
                let body = u32::from_le_bytes(records[cursor..cursor + 4].try_into().unwrap());
                assert_eq!(body, 7);
                let from = i64::from_le_bytes(records[cursor + 4..cursor + 12].try_into().unwrap());
                let until =
                    i64::from_le_bytes(records[cursor + 12..cursor + 20].try_into().unwrap());
                let reason = records[cursor + 20];
                gaps.push((from, until, reason));
                cursor += 21;
            }
            other => panic!("unknown exclusion record tag {other}"),
        }
    }
    gaps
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
