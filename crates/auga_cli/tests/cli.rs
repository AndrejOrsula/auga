//! Process tests for `auga`: config schema, wand-pivot outcomes, pivot output,
//! and ground-truth capture with σ_gt points. Failures report their reason on
//! stderr and exit nonzero.
#![allow(clippy::unwrap_used, reason = "tests may panic on a failed contract")]

use std::net::{Ipv4Addr, SocketAddrV4, UdpSocket};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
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
    ConnectionInfo, DataSet, ModelDef, NAT_MESSAGESTRING, RigidBodyDef, ServerInfo,
    SyntheticServer, Version,
};

static TEMP_PATH_COUNTER: AtomicU64 = AtomicU64::new(0);

/// This test process's scratch directory under `CARGO_TARGET_TMPDIR`.
/// `create_dir` refuses an existing directory, so files left by an earlier
/// run that had the same process id can never collide with this run's paths.
fn scratch_dir() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
        (0..1_000_u32)
            .map(|attempt| root.join(format!("cli-{}-{attempt}", std::process::id())))
            .find(|dir| std::fs::create_dir(dir).is_ok())
            .unwrap()
    })
}

/// A path stem unique within this test process's scratch directory.
fn fresh_stem(name: &str) -> PathBuf {
    let counter = TEMP_PATH_COUNTER.fetch_add(1, Ordering::Relaxed);
    scratch_dir().join(format!("{name}-{counter}"))
}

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
    assert!(stdout.contains("hull.occupied_weight_q16"), "{stdout}");
    assert!(stdout.contains("max 65536"), "{stdout}");
}

#[test]
fn config_schema_help_names_both_printed_schemas() {
    let output = auga(&["config", "schema", "--help"]);
    assert!(output.status.success(), "{output:?}");
    let help = String::from_utf8(output.stdout).unwrap();
    assert!(
        help.contains("both the demo and deployment configurations"),
        "{help}"
    );
}

#[test]
fn unknown_subcommand_fails_with_nonzero_exit() {
    let output = auga(&["frobnicate"]);
    assert!(!output.status.success());
    assert!(!output.stderr.is_empty());
}

/// Corrected-stamp replay/export fixture with a moving body and one empty
/// pose frame. The gap produces no terrain.
fn write_pipeline_session(name: &str) -> PathBuf {
    write_pipeline_session_with(name, |_| {})
}

/// [`write_pipeline_session`] with a caller adjustment to the recorded config.
fn write_pipeline_session_with(name: &str, adjust: impl FnOnce(&mut DeploymentConfig)) -> PathBuf {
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
    adjust(&mut config);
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
                )
                .expect("finite pose"),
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
    let path = fresh_path(&format!("{name}.augases"));
    std::fs::write(&path, recorder.finish().unwrap()).unwrap();
    path
}

/// Decode the deterministic exclusion fixture's semantic gap records. The
/// live loopback test below checks receive timing only; interval-dropout meaning is
/// pinned here on a recorded session with a fixed interval schedule.
fn pose_gap_windows(records: &[u8]) -> Vec<(i64, i64, u8)> {
    let mut cursor = 0_usize;
    let mut gaps = Vec::new();
    while cursor < records.len() {
        let tag = records[cursor];
        cursor += 1;
        match tag {
            1 => {
                assert!(records.len() - cursor >= 60, "truncated volume exclusion");
                cursor += 60;
            }
            2 => {
                assert!(records.len() - cursor >= 21, "truncated uncovered interval");
                let body = u32::from_le_bytes(records[cursor..cursor + 4].try_into().unwrap());
                assert_eq!(body, 7, "fixture gap body changed");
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

/// Independent reference calculation for a box with half extents
/// [0.25,0.15,0.10] and identity rotation, reach sqrt(0.095), sigma_t=0.001 m,
/// sigma_r=1e-6 rad.
/// Inflation=.02+.01+3*(.001+1e-6*sqrt(.095)); bridge=
/// (20+20*sqrt(.095))*.01/2. The endpoint x coordinates are 0 and .01 m.
/// These six face bits are the resulting bounds rounded outward to f32.
/// One [0,10] ms volume survives. The outside 10–50 ms dropout cannot
/// impeach its 10 ms endpoint. Four interior windows report code 7.
fn expected_pipeline_exclusions(reason: u8) -> Vec<u8> {
    let mut records = vec![1];
    records.extend_from_slice(&7_u32.to_le_bytes());
    records.extend_from_slice(&0_i64.to_le_bytes());
    records.extend_from_slice(&10_000_000_i64.to_le_bytes());
    for bits in [
        0xbed3_e09c_u32,
        0xbea0_ad69,
        0xbe87_13cf,
        0x3ed8_ff54,
        0x3ea0_ad69,
        0x3e87_13cf,
    ] {
        records.extend_from_slice(&bits.to_le_bytes());
    }
    records.extend_from_slice(&0.130_822_070_014_844_9_f64.to_le_bytes());
    records.extend_from_slice(&0.033_000_924_662_100_445_f64.to_le_bytes());
    for (from, until) in [
        (10_000_000_i64, 20_000_000_i64),
        (20_000_000, 30_000_000),
        (30_000_000, 40_000_000),
        (40_000_000, 50_000_000),
    ] {
        records.push(2);
        records.extend_from_slice(&7_u32.to_le_bytes());
        records.extend_from_slice(&from.to_le_bytes());
        records.extend_from_slice(&until.to_le_bytes());
        records.push(reason);
    }
    records
}

#[test]
fn compiled_replay_and_export_are_repeatable_and_nonempty() {
    let session = write_pipeline_session("spine_process");
    let replay_out = fresh_path("spine_replay.augaexp");
    let export_out = fresh_path("spine_export.augaexp");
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
    let expected = expected_pipeline_exclusions(7);
    assert_eq!(products.exclusions.records, expected);
    assert_eq!(
        digest_hex(&family_hash(2, &expected)),
        "12a26842ec9e088e3bcb004160c60406bfdd5ec777ededc12e1f0758413394a1"
    );
    // The identical hand-derived list with the former reason bytes also
    // reproduces the old pin, isolating the change to those four bytes.
    assert_eq!(
        digest_hex(&family_hash(2, &expected_pipeline_exclusions(1))),
        "14aa038715fd3a08ab4f46930bb114da9efea9f952866335ba50ec7d3ac39919"
    );
    assert_eq!(products.health.count, 1);
    assert_eq!(products.ros.count, 3);
    assert_eq!(
        pose_gap_windows(&products.exclusions.records),
        vec![
            (10_000_000, 20_000_000, 7),
            (20_000_000, 30_000_000, 7),
            (30_000_000, 40_000_000, 7),
            (40_000_000, 50_000_000, 7),
        ]
    );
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
        "exclusion_hash=12a26842ec9e088e3bcb004160c60406bfdd5ec777ededc12e1f0758413394a1"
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
fn replay_and_export_refuse_existing_outputs_without_changing_them() {
    let session = write_pipeline_session("output_collision_session");
    let session_bytes = std::fs::read(&session).unwrap();
    let original = b"sentinel output must survive";
    let same_input = auga(&[
        "replay",
        "--session",
        session.to_str().unwrap(),
        "--output",
        session.to_str().unwrap(),
    ]);
    assert!(!same_input.status.success(), "{same_input:?}");
    assert_eq!(std::fs::read(&session).unwrap(), session_bytes);
    assert!(
        String::from_utf8(same_input.stderr)
            .unwrap()
            .contains(&session.display().to_string()),
        "output error must name the path"
    );

    let sentinel = fresh_path("output_collision_sentinel");
    std::fs::write(&sentinel, original).unwrap();
    let export = auga(&[
        "export",
        "--session",
        session.to_str().unwrap(),
        "--output",
        sentinel.to_str().unwrap(),
    ]);
    assert!(!export.status.success(), "{export:?}");
    assert_eq!(std::fs::read(&sentinel).unwrap(), original);

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let target = fresh_path("output_collision_symlink_target");
        std::fs::write(&target, original).unwrap();
        let alias = fresh_path("output_collision_symlink");
        symlink(&target, &alias).unwrap();
        let replay = auga(&[
            "replay",
            "--session",
            session.to_str().unwrap(),
            "--output",
            alias.to_str().unwrap(),
        ]);
        assert!(!replay.status.success(), "{replay:?}");
        assert_eq!(std::fs::read(&target).unwrap(), original);

        let hardlink = fresh_path("output_collision_hardlink");
        std::fs::hard_link(&target, &hardlink).unwrap();
        let export = auga(&[
            "export",
            "--session",
            session.to_str().unwrap(),
            "--output",
            hardlink.to_str().unwrap(),
        ]);
        assert!(!export.status.success(), "{export:?}");
        assert_eq!(std::fs::read(&target).unwrap(), original);
    }
}

/// Wait for `auga run` to bind `127.0.0.1:port` before sending a loopback
/// frame. Binding follows MODELDEF; a fixed delay lost the test frame.
fn wait_for_child_data_socket(port: u16) {
    match data_socket_polls(port, 5_000) {
        Ok(Some(_)) => {}
        Ok(None) => panic!("auga run did not bind 127.0.0.1:{port} within 5,000 polls"),
        Err(_) => thread::sleep(StdDuration::from_millis(60)),
    }
}

/// Polls `/proc/net/udp` up to `max_polls` times, 2 ms apart, for a UDP
/// socket bound on `127.0.0.1:port`. `Ok(Some(n))` means it was seen after
/// `n` sleeps; `Ok(None)` means it never appeared; `Err` means the table
/// could not be read.
fn data_socket_polls(port: u16, max_polls: u32) -> std::io::Result<Option<u32>> {
    let local = format!(
        "{:08X}:{port:04X}",
        u32::from_ne_bytes(Ipv4Addr::LOCALHOST.octets())
    );
    for polls in 0..max_polls {
        let table = std::fs::read_to_string("/proc/net/udp")?;
        if table
            .lines()
            .skip(1)
            .any(|line| line.split_whitespace().nth(1) == Some(local.as_str()))
        {
            return Ok(Some(polls));
        }
        thread::sleep(StdDuration::from_millis(2));
    }
    Ok(None)
}

/// The first poll can see the socket before the child reports ready. Confirm
/// the process is alive and the socket remains bound before sending data.
#[cfg(target_os = "linux")]
#[test]
fn child_data_socket_wait_sees_a_bound_loopback_socket() {
    let server = UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::new(127, 0, 0, 2), 0)).unwrap();
    let port = server.local_addr().unwrap().port();
    assert_eq!(data_socket_polls(port, 3).unwrap(), None);
    let child = UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port)).unwrap();
    assert_eq!(data_socket_polls(port, 5_000).unwrap(), Some(0));
    drop(child);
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
        // run path must therefore use the measured monotonic receive time;
        // nominal_rate_hz below remains provenance only.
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
    // Motive re-announces itself on the data channel when another client
    // enables streaming, with a different application name and data port.
    let mut announced = info.clone();
    "Motive".clone_into(&mut announced.application_name);
    announced.connection.data_port = 1511;
    let announced_datagram = announced.to_datagram().unwrap();
    let modeldef_datagram = modeldef.to_datagram(Version::V4_1).unwrap();
    let command_thread = thread::spawn(move || {
        let mut request = vec![0_u8; 65_507];
        let (_, peer) = command_server.recv_from(&mut request).unwrap();
        command_server.send_to(&info_datagram, peer).unwrap();
        let (_, peer) = command_server.recv_from(&mut request).unwrap();
        command_server.send_to(&modeldef_datagram, peer).unwrap();
        wait_for_child_data_socket(data_port);
        let source = SyntheticServer::new(Version::V4_1, 0);
        data_server
            .send_to(
                &info_datagram,
                SocketAddrV4::new(Ipv4Addr::LOCALHOST, data_port),
            )
            .unwrap();
        data_server
            .send_to(
                &announced_datagram,
                SocketAddrV4::new(Ipv4Addr::LOCALHOST, data_port),
            )
            .unwrap();
        // A frame from another port on the server's address is a different
        // peer: the receiver skips and counts it instead of ending the take.
        let stranger = UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::new(127, 0, 0, 2), 0)).unwrap();
        stranger
            .send_to(
                &source
                    .datagram(
                        0,
                        0.0,
                        &[natnet::PlannedBody::tracked(
                            7,
                            [9.0, 9.0, 9.0],
                            [0.0, 0.0, 0.0, 1.0],
                        )],
                    )
                    .unwrap(),
                SocketAddrV4::new(Ipv4Addr::LOCALHOST, data_port),
            )
            .unwrap();
        // UDP from two sockets may be delivered out of order; give the
        // stranger's datagram time to land before the six counted frames.
        thread::sleep(StdDuration::from_millis(20));
        let mut message_string = NAT_MESSAGESTRING.to_le_bytes().to_vec();
        message_string.extend_from_slice(&5_u16.to_le_bytes());
        message_string.extend_from_slice(b"hello");
        data_server
            .send_to(
                &message_string,
                SocketAddrV4::new(Ipv4Addr::LOCALHOST, data_port),
            )
            .unwrap();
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
    "127.0.0.1".clone_into(&mut config.source.interface);
    "127.0.0.2".clone_into(&mut config.source.server);
    config.source.command_port = command_addr.port();
    config.source.data_port = data_port;
    "loop-body".clone_into(&mut config.source.body_name);
    "loop-body".clone_into(&mut config.body.name);
    config.source.nominal_rate_hz = 20.0;
    config.pose.max_extrapolation_ms = 60;
    config.limits.max_frames = 6;
    let stem = fresh_stem("loopback_run");
    let config_path = stem.with_extension("toml");
    let session_path = stem.with_extension("augases");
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
    assert!(run_stdout.contains("stop=frame_limit"), "{run_stdout}");
    let run_stderr = String::from_utf8(run.stderr).unwrap();
    assert!(
        run_stderr
            .contains("skipped NatNet datagrams: server_info=2 message_string=1 wrong_peer=1"),
        "{run_stderr}"
    );
    // No negative-ID body was sent, so the output has no dropped-body line.
    assert!(!run_stderr.contains("dropped NatNet"), "{run_stderr}");
    assert!(
        run_stderr.contains(&format!(
            "NatNet server info changed mid-session in fields that do not affect decoding or \
             timing (not recorded in the session file): differing fields: application name: \"LoopbackMotive\" -> \"Motive\"; data port: {data_port} -> 1511"
        )),
        "{run_stderr}"
    );
    assert!(
        run_stderr.contains("body=loop-body natnet_id=7"),
        "{run_stderr}"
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
    let mut recorded_pose_samples = Vec::new();
    for event in session_replayer.events() {
        if let SessionEvent::Observation(observation) = event
            && let Payload::Poses(samples) = &observation.payload
        {
            for sample in samples {
                assert_eq!(
                    sample.stamp, observation.stamp,
                    "contained rigid-body stamp must equal its observation stamp"
                );
                recorded_pose_samples.push((sample.body.get(), observation.stamp.as_nanos()));
            }
        }
    }
    assert_eq!(recorded_pose_samples.len(), 4);

    // Both compiled consumers read the exact AUGASES image emitted by the
    // compiled run. The export process is not fed a direct fixture or the
    // replay process's derived bytes: those bytes are AUGAEXP, not AUGASES.
    let replay_path = fresh_path("loopback_run_replay.augaexp");
    let replay_repeat_path = fresh_path("loopback_run_replay_repeat.augaexp");
    let export_path = fresh_path("loopback_run_export.augaexp");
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

    // Compare products from the actual run; the fixture above tests only the
    // encoders, not the observations that run wrote.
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

    let poses = replay_export.family(1);
    let exclusions = replay_export.family(2);
    let health = replay_export.family(3);
    let ros = replay_export.family(4);
    assert_eq!(poses.count, 4);
    assert!(exclusions.count > 0);
    assert_eq!(health.count, 1);
    assert_eq!(ros.count, 3);
    assert!(!poses.records.is_empty());
    assert!(!exclusions.records.is_empty());
    assert!(!health.records.is_empty());
    assert_eq!(family_hash(1, poses.records), poses.hash);
    assert_eq!(family_hash(2, exclusions.records), exclusions.hash);
    assert_eq!(family_hash(3, health.records), health.hash);
    let pose_stamps: Vec<i64> = poses
        .records
        .chunks_exact(76)
        .map(|record| i64::from_le_bytes(record[4..12].try_into().unwrap()))
        .collect();
    let exported_pose_samples: Vec<(u32, i64)> = poses
        .records
        .chunks_exact(76)
        .map(|record| {
            (
                u32::from_le_bytes(record[0..4].try_into().unwrap()),
                i64::from_le_bytes(record[4..12].try_into().unwrap()),
            )
        })
        .collect();
    assert_eq!(
        exported_pose_samples, recorded_pose_samples,
        "exported pose stamps must retain the observation/sample chain"
    );
    assert_eq!(pose_stamps.len(), 4);
    assert!(
        pose_stamps[0] > 0,
        "first stamp must be measured after origin"
    );
    assert!(pose_stamps.windows(2).all(|pair| pair[1] >= pair[0]));
    assert!(
        pose_stamps.last().unwrap() - pose_stamps[0] < 100_000_000,
        "loopback receive span must not be synthesized from the 20 Hz nominal rate"
    );
    parse_ros_records(ros.records);

    let replay_stdout = String::from_utf8(replay.stdout).unwrap();
    let export_stdout = String::from_utf8(export.stdout).unwrap();
    for stdout in [&replay_stdout, &export_stdout] {
        assert!(
            stdout.contains(&format!(
                "exported poses={} exclusions={} health_records={} ros_records={}",
                poses.count, exclusions.count, health.count, ros.count
            )),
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

/// Runs a short loopback take, allowing the sender to stop before the
/// configured frame limit or the recorder to reach a deliberately small cap.
fn run_short_loopback_take(
    name: &str,
    max_frames: usize,
    max_events: usize,
    sent_frames: &[(i32, f64, bool)],
) -> (std::process::Output, PathBuf) {
    run_short_loopback_take_with(name, max_frames, max_events, sent_frames, &[])
}

/// [`run_short_loopback_take`] with extra `auga run` arguments.
fn run_short_loopback_take_with(
    name: &str,
    max_frames: usize,
    max_events: usize,
    sent_frames: &[(i32, f64, bool)],
    extra_args: &[&str],
) -> (std::process::Output, PathBuf) {
    let sent_frames: Vec<(i32, f64, Vec<natnet::PlannedBody>)> = sent_frames
        .iter()
        .map(|&(frame, time, valid)| {
            let body = if valid {
                natnet::PlannedBody::tracked(
                    7,
                    [frame as f32 * 0.01, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                )
            } else {
                natnet::PlannedBody::dropout(7)
            };
            (frame, time, vec![body])
        })
        .collect();
    run_loopback_take_with_bodies(name, max_frames, max_events, &sent_frames, extra_args)
}

/// [`run_short_loopback_take_with`] sending each frame's bodies as given.
fn run_loopback_take_with_bodies(
    name: &str,
    max_frames: usize,
    max_events: usize,
    sent_frames: &[(i32, f64, Vec<natnet::PlannedBody>)],
    extra_args: &[&str],
) -> (std::process::Output, PathBuf) {
    run_loopback_take_with_bodies_configured(
        name,
        max_frames,
        max_events,
        sent_frames,
        extra_args,
        |_| {},
    )
}

/// [`run_loopback_take_with_bodies`] with a caller adjustment to the config.
fn run_loopback_take_with_bodies_configured(
    name: &str,
    max_frames: usize,
    max_events: usize,
    sent_frames: &[(i32, f64, Vec<natnet::PlannedBody>)],
    extra_args: &[&str],
    adjust: impl FnOnce(&mut DeploymentConfig),
) -> (std::process::Output, PathBuf) {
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
    let sent_frames = sent_frames.to_vec();
    let command_thread = thread::spawn(move || {
        let mut request = vec![0_u8; 65_507];
        let (_, peer) = command_server.recv_from(&mut request).unwrap();
        command_server.send_to(&info_datagram, peer).unwrap();
        let (_, peer) = command_server.recv_from(&mut request).unwrap();
        command_server.send_to(&modeldef_datagram, peer).unwrap();
        wait_for_child_data_socket(data_port);
        let source = SyntheticServer::new(Version::V4_1, 0);
        for (frame, time, bodies) in sent_frames {
            let wire = source.datagram(frame, time, &bodies).unwrap();
            data_server
                .send_to(&wire, SocketAddrV4::new(Ipv4Addr::LOCALHOST, data_port))
                .unwrap();
        }
    });
    let mut config = DeploymentConfig::example();
    "127.0.0.1".clone_into(&mut config.source.interface);
    "127.0.0.2".clone_into(&mut config.source.server);
    config.source.command_port = command_addr.port();
    config.source.data_port = data_port;
    "loop-body".clone_into(&mut config.source.body_name);
    "loop-body".clone_into(&mut config.body.name);
    config.source.nominal_rate_hz = 20.0;
    config.limits.max_frames = max_frames;
    config.limits.max_events = max_events;
    config.limits.timeout_ms = 120;
    adjust(&mut config);
    let stem = fresh_stem(name);
    let config_path = stem.with_extension("toml");
    let session_path = stem.with_extension("augases");
    remove_file_if_present(&session_path);
    std::fs::write(&config_path, config.canonical_toml().unwrap()).unwrap();
    let mut args = vec![
        "run",
        "--config",
        config_path.to_str().unwrap(),
        "--output",
        session_path.to_str().unwrap(),
    ];
    args.extend_from_slice(extra_args);
    let run = auga(&args);
    command_thread.join().unwrap();
    (run, session_path)
}

/// Stop-time summary observes silence past the configured down threshold.
#[test]
fn run_stop_summary_reports_known_health_after_down_threshold() {
    let (run, session_path) = run_loopback_take_with_bodies_configured(
        "run_stop_health_down",
        6,
        4096,
        &[(
            0,
            0.0,
            vec![natnet::PlannedBody::tracked(
                7,
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            )],
        )],
        &[],
        |config| config.health.down_after_ms = 20,
    );
    assert!(!run.status.success(), "{run:?}");
    let stdout = String::from_utf8(run.stdout).unwrap();
    assert!(stdout.contains("stop=early"), "{stdout}");
    assert!(stdout.trim_end().ends_with("health=down"), "{stdout}");
    remove_file_if_present(&session_path);
}

#[test]
fn run_reports_bodies_dropped_for_a_negative_streaming_id() {
    let tracked = |frame: i32| {
        natnet::PlannedBody::tracked(7, [frame as f32 * 0.01, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
    };
    let negative =
        |id: i32| natnet::PlannedBody::tracked(id, [9.0, 9.0, 9.0], [0.0, 0.0, 0.0, 1.0]);
    // One negative body in frame 0, none in frame 1, two in frame 2 and none
    // in frame 3: 1 + 0 + 2 + 0 = 3.
    let (run, session_path) = run_loopback_take_with_bodies(
        "run_negative_body_ids",
        4,
        4096,
        &[
            (0, 0.00, vec![negative(-3), tracked(0)]),
            (1, 0.05, vec![tracked(1)]),
            (2, 0.10, vec![tracked(2), negative(-1), negative(-2)]),
            (3, 0.15, vec![tracked(3)]),
        ],
        &[],
    );
    assert!(run.status.success(), "{run:?}");
    let stdout = String::from_utf8(run.stdout).unwrap();
    assert!(
        stdout.contains("recorded frames=4 valid_poses=4"),
        "{stdout}"
    );
    let stderr = String::from_utf8(run.stderr).unwrap();
    assert!(
        stderr.contains("dropped NatNet rigid bodies: negative_streaming_id=3\n"),
        "{stderr}"
    );
    // Only body 7 reaches the session, and the summary's byte count is the
    // size of the streamed file.
    let session = std::fs::read(&session_path).unwrap();
    assert!(
        stdout.contains(&format!(" bytes={} ", session.len())),
        "{stdout}"
    );
    let replayer = SessionReplayer::open(&session).unwrap();
    let mut bodies = Vec::new();
    for event in replayer.events() {
        if let SessionEvent::Observation(observation) = event
            && let Payload::Poses(samples) = &observation.payload
        {
            bodies.extend(samples.iter().map(|sample| sample.body.get()));
        }
    }
    assert_eq!(bodies, [7, 7, 7, 7]);
}

#[test]
fn run_counts_non_finite_translations_and_records_tracking_gaps() {
    let body = |id, position| natnet::PlannedBody::tracked(id, position, [0.0, 0.0, 0.0, 1.0]);
    let (run, session_path) = run_loopback_take_with_bodies(
        "run_non_finite_translations",
        4,
        4096,
        &[
            (
                0,
                0.00,
                vec![body(7, [f32::NAN, 0.0, 0.0]), body(9, [0.0; 3])],
            ),
            (1, 0.05, vec![body(7, [0.0; 3])]),
            (
                2,
                0.10,
                vec![
                    body(7, [f32::INFINITY, 0.0, 0.0]),
                    body(9, [0.0, f32::NEG_INFINITY, 0.0]),
                ],
            ),
            (3, 0.15, vec![body(7, [0.0; 3])]),
        ],
        &[],
    );
    assert!(run.status.success(), "{run:?}");
    let stdout = String::from_utf8(run.stdout).unwrap();
    assert!(
        stdout.contains("recorded frames=4 valid_poses=2"),
        "{stdout}"
    );
    assert!(stdout.contains("stop=frame_limit"), "{stdout}");
    let stderr = String::from_utf8(run.stderr).unwrap();
    assert!(
        stderr.contains("dropped NatNet rigid bodies: non_finite_translation=3\n"),
        "{stderr}"
    );
    let bytes = std::fs::read(&session_path).unwrap();
    let replay = SessionReplayer::open(&bytes).unwrap();
    let frames: Vec<_> = replay
        .events()
        .iter()
        .filter_map(|event| {
            let SessionEvent::Observation(observation) = event else {
                return None;
            };
            let Payload::Poses(poses) = &observation.payload else {
                return None;
            };
            Some(
                poses
                    .iter()
                    .map(|sample| sample.body.get())
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    assert_eq!(frames, [vec![9], vec![7], vec![], vec![7]]);
    remove_file_if_present(&session_path);
}

#[test]
fn run_timeout_writes_and_replays_the_received_frames() {
    let (run, session_path) = run_short_loopback_take(
        "run_early_stop",
        6,
        4096,
        &[(0, 0.0, true), (1, 0.05, true)],
    );
    assert!(!run.status.success(), "{run:?}");
    let stdout = String::from_utf8(run.stdout).unwrap();
    assert!(
        stdout.contains("recorded frames=2 valid_poses=2"),
        "{stdout}"
    );
    assert!(stdout.contains("stop=early"), "{stdout}");
    let stderr = String::from_utf8(run.stderr).unwrap();
    assert!(stderr.contains("transport"), "{stderr}");
    assert!(
        stderr.contains(&session_path.display().to_string()),
        "{stderr}"
    );
    let image = std::fs::read(&session_path).unwrap();
    let replay = SessionReplayer::open(&image).unwrap();
    let pose_count = replay
        .events()
        .iter()
        .filter_map(|event| match event {
            SessionEvent::Observation(observation) => match &observation.payload {
                Payload::Poses(samples) => Some(samples.len()),
                _ => None,
            },
            _ => None,
        })
        .sum::<usize>();
    assert_eq!(pose_count, 2);
    let replay_path = fresh_path("run_early_replay.augaexp");
    remove_file_if_present(&replay_path);
    let replay_run = auga(&[
        "replay",
        "--session",
        session_path.to_str().unwrap(),
        "--output",
        replay_path.to_str().unwrap(),
    ]);
    assert!(replay_run.status.success(), "{replay_run:?}");
}

#[test]
fn run_recorder_limit_writes_accepted_events_and_reports_early_stop() {
    let (run, session_path) = run_short_loopback_take(
        "run_recorder_limit",
        6,
        2,
        &[(0, 0.0, true), (1, 0.05, true), (2, 0.10, true)],
    );
    assert!(!run.status.success(), "{run:?}");
    let stdout = String::from_utf8(run.stdout).unwrap();
    assert!(stdout.contains("stop=early"), "{stdout}");
    assert!(
        String::from_utf8(run.stderr)
            .unwrap()
            .contains("recorder full")
    );
    let image = std::fs::read(session_path).unwrap();
    let replay = SessionReplayer::open(&image).unwrap();
    assert_eq!(replay.events().len(), 2);
    // The reported pose count must match the poses actually written, even
    // though the recorder refused the rest of the frame.
    let pose_count = replay
        .events()
        .iter()
        .filter_map(|event| match event {
            SessionEvent::Observation(observation) => match &observation.payload {
                Payload::Poses(samples) => Some(samples.len()),
                _ => None,
            },
            _ => None,
        })
        .sum::<usize>();
    assert_eq!(pose_count, 1);
    assert!(
        stdout.contains("recorded frames=1 valid_poses=1"),
        "{stdout}"
    );
}

#[test]
fn run_recorder_refusal_before_pose_reports_no_recorded_frame() {
    // With room for one event the first frame's clock event is accepted and its
    // pose observation refused: the session holds no frame, and the summary
    // must not claim one.
    let (run, session_path) = run_short_loopback_take(
        "run_recorder_refusal_before_pose",
        6,
        1,
        &[(0, 0.0, true), (1, 0.05, true)],
    );
    assert!(!run.status.success(), "{run:?}");
    let stdout = String::from_utf8(run.stdout).unwrap();
    assert!(
        stdout.contains("recorded frames=0 valid_poses=0"),
        "{stdout}"
    );
    assert!(stdout.contains("stop=early"), "{stdout}");
    let image = std::fs::read(session_path).unwrap();
    let replay = SessionReplayer::open(&image).unwrap();
    assert_eq!(replay.events().len(), 1);
    assert!(
        replay
            .events()
            .iter()
            .all(|event| !matches!(event, SessionEvent::Observation(_)))
    );
}

#[cfg(unix)]
#[test]
fn run_dangling_output_symlink_is_refused_before_contacting_server() {
    let command_server =
        UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::new(127, 0, 0, 2), 0)).unwrap();
    command_server
        .set_read_timeout(Some(StdDuration::from_millis(100)))
        .unwrap();
    let command_port = match command_server.local_addr().unwrap() {
        std::net::SocketAddr::V4(addr) => addr.port(),
        other => panic!("unexpected command address {other}"),
    };
    let mut config = DeploymentConfig::example();
    "127.0.0.1".clone_into(&mut config.source.interface);
    "127.0.0.2".clone_into(&mut config.source.server);
    config.source.command_port = command_port;
    "loop-body".clone_into(&mut config.source.body_name);
    "loop-body".clone_into(&mut config.body.name);
    let stem = fresh_stem("run_dangling_output");
    let config_path = stem.with_extension("toml");
    let output_path = stem.with_extension("augases");
    let missing_target = stem.with_extension("missing");
    remove_file_if_present(&output_path);
    remove_file_if_present(&missing_target);
    std::fs::write(&config_path, config.canonical_toml().unwrap()).unwrap();
    std::os::unix::fs::symlink(&missing_target, &output_path).unwrap();
    let run = auga(&[
        "run",
        "--config",
        config_path.to_str().unwrap(),
        "--output",
        output_path.to_str().unwrap(),
    ]);
    assert!(!run.status.success(), "{run:?}");
    assert!(
        String::from_utf8(run.stderr)
            .unwrap()
            .contains("already exists")
    );
    assert!(!missing_target.exists());
    let mut packet = [0_u8; 64];
    assert!(command_server.recv_from(&mut packet).is_err());
    std::fs::remove_file(&output_path).unwrap();
}

#[test]
fn run_existing_output_is_refused_before_contacting_server() {
    let command_server =
        UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::new(127, 0, 0, 2), 0)).unwrap();
    command_server
        .set_read_timeout(Some(StdDuration::from_millis(100)))
        .unwrap();
    let command_port = match command_server.local_addr().unwrap() {
        std::net::SocketAddr::V4(addr) => addr.port(),
        other => panic!("unexpected command address {other}"),
    };
    let mut config = DeploymentConfig::example();
    "127.0.0.1".clone_into(&mut config.source.interface);
    "127.0.0.2".clone_into(&mut config.source.server);
    config.source.command_port = command_port;
    "loop-body".clone_into(&mut config.source.body_name);
    "loop-body".clone_into(&mut config.body.name);
    let config_path = fresh_path("run_existing_output.toml");
    let output_path = fresh_path("run_existing_output.augases");
    let original = b"preserve existing file";
    std::fs::write(&config_path, config.canonical_toml().unwrap()).unwrap();
    std::fs::write(&output_path, original).unwrap();
    let run = auga(&[
        "run",
        "--config",
        config_path.to_str().unwrap(),
        "--output",
        output_path.to_str().unwrap(),
    ]);
    assert!(!run.status.success(), "{run:?}");
    assert!(
        String::from_utf8(run.stderr)
            .unwrap()
            .contains("already exists")
    );
    assert_eq!(std::fs::read(&output_path).unwrap(), original);
    let mut packet = [0_u8; 64];
    assert!(command_server.recv_from(&mut packet).is_err());
}

#[test]
fn run_zero_valid_poses_writes_session_but_exits_nonzero() {
    let (run, session_path) =
        run_short_loopback_take("run_zero_poses", 1, 4096, &[(0, 0.0, false)]);
    assert!(!run.status.success(), "{run:?}");
    let stdout = String::from_utf8(run.stdout).unwrap();
    let stderr = String::from_utf8(run.stderr).unwrap();
    assert!(
        stdout.contains("recorded frames=1 valid_poses=0"),
        "stdout: {stdout}\nstderr: {stderr}"
    );
    assert!(
        stdout.contains("stop=frame_limit"),
        "stdout: {stdout}\nstderr: {stderr}"
    );
    assert!(stderr.contains("no valid pose"), "stderr: {stderr}");
    let image = std::fs::read(session_path).unwrap();
    assert!(SessionReplayer::open(&image).is_ok());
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
            Pose::from_parts(BodyId::new(WAND), (), t, rot).expect("finite pose")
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
    let path = fresh_path(&format!("{name}.augases"));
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
    let path = fresh_path(name);
    std::fs::write(&path, text).unwrap();
    path
}

/// A path under `CARGO_TARGET_TMPDIR` guaranteed not to exist yet.
fn fresh_path(name: &str) -> PathBuf {
    let template = Path::new(name);
    let stem = template
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or(name);
    let path = fresh_stem(stem);
    match template.extension() {
        Some(extension) => path.with_extension(extension),
        None => path,
    }
}

/// The capture config the process tests share: a 2×2 grid over a 2 m × 2 m
/// bed plus one named cluster, with measured material data loaded from a
/// characterisation file.
const CAPTURE_CONFIG: &str = r#"
[dwell]
radius_m = 0.005
min_duration_s = 0.5
min_samples = 5
max_gap_s = 0.05

[material]
characterisation = "{characterisation}"
material_id = "sand"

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

const CAPTURE_CHARACTERISATION: &str = r#"
[protocol]
schema_version = 1
protocol_id = "repeated-contact"
protocol_version = "1.0"
description = "Repeated contact penetration measurement"
contact_force_levels_n = [1.0, 2.0, 3.0]
repeats_per_location = 10

[[materials]]
material_id = "sand"
penetration_sigma_m = 0.003
maturity = "accepted-measurement"
"#;

/// Writes a valid characterisation and returns capture config text pointing
/// to it. Each caller gets a distinct file so process tests can run in parallel.
fn capture_config_text() -> String {
    let characterisation = fresh_path("capture_characterisation.toml");
    std::fs::write(&characterisation, CAPTURE_CHARACTERISATION).unwrap();
    CAPTURE_CONFIG.replace("{characterisation}", characterisation.to_str().unwrap())
}

fn write_capture_config(name: &str) -> PathBuf {
    write_file(name, &capture_config_text())
}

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
                    )
                    .expect("finite pose"),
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
    let path = fresh_path(&format!("{name}.augases"));
    std::fs::write(&path, bytes).unwrap();
    path
}

/// For accepted fits, `--output` writes the pivot artifact; stdout adds one
/// line with its path.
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
fn wand_pivot_refuses_existing_output_and_session_alias() {
    let session = write_session("pivot_output_collision", &pivot_poses(60, 0.0, false));
    let session_bytes = std::fs::read(&session).unwrap();
    let sentinel = fresh_path("pivot_output_collision_sentinel.toml");
    let original = b"keep this calibration";
    std::fs::write(&sentinel, original).unwrap();
    for output_path in [&sentinel, &session] {
        let output = auga(&[
            "calibrate",
            "wand-pivot",
            "--session",
            session.to_str().unwrap(),
            "--body",
            "3",
            "--output",
            output_path.to_str().unwrap(),
        ]);
        assert!(!output.status.success(), "{output:?}");
        assert!(
            String::from_utf8(output.stderr)
                .unwrap()
                .contains(&output_path.display().to_string()),
            "output error must name the path"
        );
    }
    assert_eq!(std::fs::read(&sentinel).unwrap(), original);
    assert_eq!(std::fs::read(&session).unwrap(), session_bytes);
}

/// Without `--output`, the command writes no file or artifact line.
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

/// Rejected and refused fits write no artifact; its presence implies an
/// accepted fit.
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

/// A pivot fit, capture session, and config produce σ_gt points with plan
/// coverage.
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
    let config = write_capture_config("chain_capture.toml");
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
    assert!(text.contains("format_version = 2\n"), "{text}");
    assert!(text.contains("[header.protocol_identity]"), "{text}");
    assert!(
        text.contains("protocol_id = \"repeated-contact\""),
        "{text}"
    );
    assert!(text.contains("[header.material]"), "{text}");
    assert!(text.contains("material_id = \"sand\""), "{text}");
    assert!(text.contains("penetration_sigma_m = 0.003"), "{text}");
    assert!(
        text.contains("maturity = \"accepted-measurement\""),
        "{text}"
    );
    assert!(text.contains("characterisation_hash = "), "{text}");
    assert!(!text.contains("[sigma]"), "{text}");
    let header = text
        .split_once("[header]\n")
        .unwrap()
        .1
        .split_once("\n\n[header.")
        .unwrap()
        .0;
    assert!(!header.contains("penetration_sigma_m"), "{header}");
    assert!(!text.contains("[header.config.sigma]"), "{text}");
    // Every emitted point carries σ_gt.
    let points = text.matches("[[points]]").count();
    assert_eq!(points, 3, "{text}");
    assert_eq!(text.matches("sigma_gt_m").count(), 3, "{text}");
    // Rotation spread copies unchanged from the pivot file to ground
    // truth.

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
fn ground_truth_refuses_existing_output_and_session_alias() {
    let pivot_session = write_session("capture_collision_pivot", &pivot_poses(60, 0.0, false));
    let artifact = fresh_path("capture_collision_pivot.toml");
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

    let session = write_capture_session("capture_output_collision", &[[0.75, 0.75, 0.1]]);
    let session_bytes = std::fs::read(&session).unwrap();
    let config = write_capture_config("capture_output_collision.toml");
    let sentinel = fresh_path("capture_output_collision_sentinel.toml");
    let original = b"keep this capture";
    std::fs::write(&sentinel, original).unwrap();
    for output_path in [&sentinel, &session] {
        let output = auga(&[
            "capture",
            "ground-truth",
            "--session",
            session.to_str().unwrap(),
            "--pivot",
            artifact.to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
            "--output",
            output_path.to_str().unwrap(),
        ]);
        assert!(!output.status.success(), "{output:?}");
        assert!(
            String::from_utf8(output.stderr)
                .unwrap()
                .contains(&output_path.display().to_string()),
            "output error must name the path"
        );
    }
    assert_eq!(std::fs::read(&sentinel).unwrap(), original);
    assert_eq!(std::fs::read(&session).unwrap(), session_bytes);
}

/// A config using the retired `[sigma]` input is rejected rather than
/// silently accepted alongside the material characterisation contract.
#[test]
fn capture_refuses_the_retired_sigma_config() {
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

    let legacy_sigma_config = CAPTURE_CONFIG.replace(
        "[material]\ncharacterisation = \"{characterisation}\"\nmaterial_id = \"sand\"",
        "[sigma]\npenetration_m = 0.003",
    );
    let name = "legacy_penetration_config.toml";
    let config = write_file(name, &legacy_sigma_config);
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
    assert!(stderr.contains("sigma"), "{name}: {stderr}");
    assert!(!output.exists(), "{name}: output written after a refusal");
}

/// Ground-truth help reports the command's characterisation-backed material source.
#[test]
fn ground_truth_help_documents_characterisation_material_source() {
    let output = auga(&["capture", "ground-truth", "--help"]);
    assert!(output.status.success(), "{output:?}");
    let help = String::from_utf8(output.stdout).unwrap();
    assert!(
        help.contains(
            "the material's positive finite penetration σ and maturity are taken from that file"
        ),
        "{help}"
    );
    assert!(
        help.contains("resolved relative to the capture config's directory"),
        "{help}"
    );
    assert!(!help.contains("is open"), "{help}");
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
                    )
                    .expect("finite pose"),
                    mean_marker_error: 2.0e-4,
                }]),
            }))
            .unwrap();
    }
    let bytes = recorder.finish().unwrap();
    let path = fresh_path(&format!("{name}.augases"));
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
    let config = write_capture_config(&format!("{name}_config.toml"));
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
    let config = write_capture_config("badartifact_config.toml");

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

/// Frames 0..22 at the fixture's 20 Hz nominal rate: one periodic progress
/// report after the connection report.
fn progress_take_frames() -> Vec<(i32, f64, bool)> {
    (0..22).map(|f| (f, f64::from(f) * 0.05, true)).collect()
}

/// Off a terminal (and with `--plain`) `auga run` keeps its line protocol:
/// the connection line, then `progress …` lines, with no terminal control.
#[test]
fn run_progress_lines_are_plain_off_a_terminal_and_with_plain() {
    for (name, extra) in [
        ("run_progress_pipe", &[][..]),
        ("run_progress_plain", &["--plain"][..]),
    ] {
        let (run, session_path) =
            run_short_loopback_take_with(name, 22, 4096, &progress_take_frames(), extra);
        assert!(run.status.success(), "{name}: {run:?}");
        let stderr = String::from_utf8(run.stderr).unwrap();
        let lines: Vec<&str> = stderr.lines().collect();
        assert_eq!(
            lines.first().copied(),
            Some("connected body=loop-body natnet_id=7"),
            "{name}: {stderr}"
        );
        assert!(
            lines
                .iter()
                .any(|line| line.starts_with("progress frames=20 valid_poses=20 events=")),
            "{name}: {stderr}"
        );
        assert!(!stderr.contains('\x1b'), "{name}: {stderr:?}");
        let stdout = String::from_utf8(run.stdout).unwrap();
        assert!(
            stdout.contains("recorded frames=22 valid_poses=22"),
            "{stdout}"
        );
        remove_file_if_present(&session_path);
    }
}

#[test]
fn inspect_reports_a_recorded_session_and_writes_html() {
    let session = write_pipeline_session("inspect_spine");
    let html = fresh_path("inspect_spine.html");
    remove_file_if_present(&html);
    let output = auga(&[
        "inspect",
        "--session",
        session.to_str().unwrap(),
        "--html",
        html.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        stdout.contains("replay        ACCEPTED: poses=3"),
        "{stdout}"
    );
    assert!(stdout.contains("(NatNet id 7)"), "{stdout}");
    assert!(
        stdout.contains("gaps          1 runs, 1 frames"),
        "{stdout}"
    );
    assert!(stdout.contains("every map cell is Unobserved"), "{stdout}");
    // The header carries the first frame's clock report; the most recent
    // clock-model snapshot appears beside it.
    assert!(
        stdout.contains(
            "  clock         tier 2, basis unestimated:insufficient_samples, σ 5.000 ms (first frame's report)"
        ),
        "{stdout}"
    );
    assert!(
        stdout.contains(
            "  clock model   offset 0.000000 s, drift 0.000 ppm, confidence 0.500, updated at 0.000 s"
        ),
        "{stdout}"
    );
    assert!(
        stdout.contains(&format!("HTML report written to {}", html.display())),
        "{stdout}"
    );
    // The report keeps its own lines; only injected line feeds are escaped.
    let lines: Vec<&str> = stdout.lines().collect();
    assert!(lines.len() > 20, "{stdout}");
    assert!(!stdout.contains(r"\u{000A}"), "{stdout}");
    let report = std::fs::read_to_string(&html).unwrap();
    assert!(report.starts_with("<!doctype html>"), "{report}");
    assert!(report.contains("default-src 'none'"), "{report}");
    assert!(report.contains("ACCEPTED"), "{report}");
    assert!(
        report.contains("<tr><th>latest clock model</th><td>offset 0.000000 s, drift 0.000 ppm, confidence 0.500, updated at 0.000 s</td></tr>"),
        "{report}"
    );
    // Self-contained: nothing is fetched from anywhere.
    assert!(!report.contains("http://") && !report.contains("https://"));
    remove_file_if_present(&html);
}

#[test]
fn inspect_html_escapes_a_hostile_body_name() {
    let hostile = "<script>alert(\"x\")</script>&'";
    let session = write_pipeline_session_with("inspect_hostile", |config| {
        hostile.clone_into(&mut config.body.name);
        hostile.clone_into(&mut config.source.body_name);
    });
    let html = fresh_path("inspect_hostile.html");
    remove_file_if_present(&html);
    let output = auga(&[
        "inspect",
        "--session",
        session.to_str().unwrap(),
        "--html",
        html.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "{output:?}");
    let report = std::fs::read_to_string(&html).unwrap();
    assert!(!report.contains(hostile), "{report}");
    assert!(!report.contains("<script>alert"), "{report}");
    assert!(report.contains("&lt;script&gt;alert"), "{report}");
    remove_file_if_present(&html);
}

#[test]
fn inspect_text_report_cannot_carry_terminal_escapes() {
    let hostile = "leo\u{1b}[2J\u{1b}]0;owned\u{7}";
    let session = write_pipeline_session_with("inspect_escape", |config| {
        hostile.clone_into(&mut config.body.name);
        hostile.clone_into(&mut config.source.body_name);
    });
    let output = auga(&["inspect", "--session", session.to_str().unwrap()]);
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        !stdout.contains('\u{1b}') && !stdout.contains('\u{7}'),
        "{stdout:?}"
    );
    assert!(
        stdout.contains(r"leo\u{001B}[2J\u{001B}]0;owned\u{0007}"),
        "{stdout}"
    );
}

#[test]
fn inspect_text_report_cannot_forge_lines() {
    let forged = "\n  replay        ACCEPTED: poses=9";
    let session = write_pipeline_session_with("inspect_forged", |config| {
        config.body.name = format!("leo{forged}");
        config.source.body_name = format!("leo{forged}");
    });
    let html = fresh_path(&format!("inspect_forged{forged}"));
    remove_file_if_present(&html);
    let output = auga(&[
        "inspect",
        "--session",
        session.to_str().unwrap(),
        "--html",
        html.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    let replay_lines: Vec<&str> = stdout
        .lines()
        .filter(|line| line.starts_with("  replay"))
        .collect();
    assert_eq!(replay_lines.len(), 1, "{stdout}");
    assert!(!replay_lines[0].contains("poses=9"), "{stdout}");
    assert!(
        stdout.contains(r"leo\u{000A}  replay        ACCEPTED: poses=9"),
        "{stdout}"
    );
    assert!(
        stdout.contains(r"inspect_forged\u{000A}  replay        ACCEPTED: poses=9"),
        "{stdout}"
    );
    assert!(html.exists(), "{}", html.display());
    remove_file_if_present(&html);
}

#[test]
fn inspect_refuses_an_existing_html_path() {
    let session = write_pipeline_session("inspect_existing");
    let html = fresh_path("inspect_existing.html");
    std::fs::write(&html, b"keep me").unwrap();
    let output = auga(&[
        "inspect",
        "--session",
        session.to_str().unwrap(),
        "--html",
        html.to_str().unwrap(),
    ]);
    assert!(!output.status.success(), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("already exists"), "{stderr}");
    assert_eq!(std::fs::read(&html).unwrap(), b"keep me");
    remove_file_if_present(&html);
}

#[test]
fn inspect_fails_on_a_corrupt_session() {
    let path = fresh_path("inspect_corrupt.augases");
    std::fs::write(&path, b"not an AUGASES container").unwrap();
    let output = auga(&["inspect", "--session", path.to_str().unwrap()]);
    assert!(!output.status.success(), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    assert!(!output.stderr.is_empty(), "{output:?}");
}
