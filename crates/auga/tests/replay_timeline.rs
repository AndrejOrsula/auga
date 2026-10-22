#![cfg(feature = "ros")]
#![allow(
    clippy::unwrap_used,
    reason = "integration fixtures may panic on a failed contract"
)]

use auga::config::DeploymentConfig;
use auga::{ReplayTimeline, replay_session, replay_timeline};
use auga_core::config::ConfigHash;
use auga_core::{
    Body, BodyId, ClockModel, Duration, Observation, Payload, Pose, Probability, Recorder,
    RigidBodySample, Rotation, SessionEvent, SourceId, Timestamp, World,
};
use auga_io::ros::msg::{DIAGNOSTIC_OK, DIAGNOSTIC_WARN};
use auga_io::ros::sink::RosMessage;
use auga_io::session::{SessionHeader, SessionRecorder};

const BODY: u32 = 7;

fn fixture_config(rate_hz: f64) -> DeploymentConfig {
    let mut config = DeploymentConfig::example();
    config.body.id = BODY;
    config.ros.rate_hz = rate_hz;
    // These fixtures exercise timestamp scheduling across sparse input
    // groups; keep the pose seam's interpolation bound above those gaps.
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
    config
}

fn record_clock(recorder: &mut SessionRecorder, stamp: i64) {
    recorder
        .record(&SessionEvent::Clock {
            source: SourceId::new(1),
            model: ClockModel {
                offset: Duration::ZERO,
                drift_ppm: 0.0,
                confidence: Probability::new(0.5).unwrap(),
                updated: Timestamp::from_nanos(stamp),
            },
        })
        .unwrap();
}

fn record_observation(recorder: &mut SessionRecorder, seq: u64, stamp: i64, has_pose: bool) {
    let stamp = Timestamp::from_nanos(stamp);
    let payload = if has_pose {
        Payload::Poses(vec![RigidBodySample {
            body: BodyId::new(BODY),
            stamp,
            pose: Pose::<Body, World>::from_parts(
                BodyId::new(BODY),
                (),
                [stamp.as_nanos() as f64 * 1.0e-11, 0.0, 0.0],
                Rotation::identity(),
            )
            .expect("finite pose"),
            mean_marker_error: 0.001,
        }])
    } else {
        // Existing AUGASES v1 representation for a recorded tracking gap.
        Payload::Poses(Vec::new())
    };
    recorder
        .record(&SessionEvent::Observation(Observation {
            source: SourceId::new(1),
            seq,
            stamp,
            payload,
        }))
        .unwrap();
}

fn record_other_body_observation(recorder: &mut SessionRecorder, seq: u64, stamp: i64) {
    let stamp = Timestamp::from_nanos(stamp);
    recorder
        .record(&SessionEvent::Observation(Observation {
            source: SourceId::new(1),
            seq,
            stamp,
            payload: Payload::Poses(vec![RigidBodySample {
                body: BodyId::new(BODY + 1),
                stamp,
                pose: Pose::<Body, World>::from_parts(
                    BodyId::new(BODY + 1),
                    (),
                    [0.0, 0.0, 0.0],
                    Rotation::identity(),
                )
                .expect("finite pose"),
                mean_marker_error: 0.001,
            }]),
        }))
        .unwrap();
}

fn record_mixed_body_observation(recorder: &mut SessionRecorder, seq: u64, stamp: i64) {
    let stamp = Timestamp::from_nanos(stamp);
    let selected = BodyId::new(BODY);
    let other = BodyId::new(BODY + 1);
    recorder
        .record(&SessionEvent::Observation(Observation {
            source: SourceId::new(1),
            seq,
            stamp,
            payload: Payload::Poses(vec![
                RigidBodySample {
                    body: selected,
                    stamp,
                    pose: Pose::<Body, World>::from_parts(
                        selected,
                        (),
                        [0.0, 0.0, 0.0],
                        Rotation::identity(),
                    )
                    .expect("finite pose"),
                    mean_marker_error: 0.001,
                },
                RigidBodySample {
                    body: other,
                    stamp,
                    pose: Pose::<Body, World>::from_parts(
                        other,
                        (),
                        [0.0, 0.0, 0.0],
                        Rotation::identity(),
                    )
                    .expect("finite pose"),
                    mean_marker_error: 0.001,
                },
            ]),
        }))
        .unwrap();
}

fn record_marker_observation(recorder: &mut SessionRecorder, seq: u64, stamp: i64) {
    recorder
        .record(&SessionEvent::Observation(Observation {
            source: SourceId::new(1),
            seq,
            stamp: Timestamp::from_nanos(stamp),
            payload: Payload::Markers(Vec::new()),
        }))
        .unwrap();
}

fn session(
    config: &DeploymentConfig,
    observations: &[(i64, bool)],
    trailing_clock: Option<i64>,
) -> Vec<u8> {
    let canonical = config.canonical_toml().unwrap();
    let header = SessionHeader::new(ConfigHash::of(config).unwrap(), canonical);
    let mut recorder = SessionRecorder::new(header).unwrap();
    record_clock(&mut recorder, 0);
    for (seq, &(stamp, has_pose)) in observations.iter().enumerate() {
        record_observation(&mut recorder, seq as u64, stamp, has_pose);
    }
    if let Some(stamp) = trailing_clock {
        record_clock(&mut recorder, stamp);
    }
    recorder.finish().unwrap()
}

fn diag_level(snapshot: &auga::ReplaySnapshot) -> u8 {
    let RosMessage::DiagnosticArray(diagnostics) = &snapshot.ros_products.diagnostics else {
        panic!("snapshot diagnostics has wrong ROS type");
    };
    diagnostics
        .status
        .iter()
        .find(|status| status.name == "mocap health")
        .unwrap()
        .level
}

fn diag_message(snapshot: &auga::ReplaySnapshot) -> String {
    let RosMessage::DiagnosticArray(diagnostics) = &snapshot.ros_products.diagnostics else {
        panic!("snapshot diagnostics has wrong ROS type");
    };
    diagnostics
        .status
        .iter()
        .find(|status| status.name == "mocap health")
        .unwrap()
        .message
        .clone()
}

fn serialized_bytes(timeline: &ReplayTimeline) -> usize {
    timeline
        .snapshots
        .iter()
        .flat_map(|snapshot| &snapshot.ros_products.serialized)
        .map(Vec::len)
        .sum()
}

#[test]
fn three_hz_uses_ceiling_nanosecond_boundaries() {
    let config = fixture_config(3.0);
    let bytes = session(
        &config,
        &[
            (0, true),
            (333_333_333, true),
            (333_333_334, true),
            (666_666_666, true),
            (666_666_667, true),
            (1_000_000_000, true),
        ],
        None,
    );

    let timeline = replay_timeline(&bytes).unwrap();
    let stamps: Vec<_> = timeline
        .snapshots
        .iter()
        .map(|snapshot| snapshot.stamp.as_nanos())
        .collect();
    assert_eq!(stamps, [0, 333_333_334, 666_666_667, 1_000_000_000]);
    assert_eq!(timeline.scheduled_samples, 4);
    assert_eq!(timeline.skipped_deadlines, 0);
    assert_eq!(timeline.gap_observations, 0);
}

#[test]
fn noninteger_rate_uses_exact_boundary_and_sparse_jump_counts_coalesced_deadlines() {
    let config = fixture_config(2.3);
    let boundary_bytes = session(
        &config,
        &[(0, true), (434_782_608, true), (434_782_609, true)],
        None,
    );

    let boundary = replay_timeline(&boundary_bytes).unwrap();
    let boundary_stamps: Vec<_> = boundary
        .snapshots
        .iter()
        .map(|snapshot| snapshot.stamp.as_nanos())
        .collect();
    assert_eq!(boundary_stamps, [0, 434_782_609]);
    assert_eq!(boundary.scheduled_samples, 2);
    assert_eq!(boundary.skipped_deadlines, 0);

    let sparse_bytes = session(&config, &[(0, true), (2_000_000_000, true)], None);
    let sparse = replay_timeline(&sparse_bytes).unwrap();
    let sparse_stamps: Vec<_> = sparse
        .snapshots
        .iter()
        .map(|snapshot| snapshot.stamp.as_nanos())
        .collect();
    assert_eq!(sparse_stamps, [0, 2_000_000_000]);
    assert_eq!(sparse.scheduled_samples, 2);
    assert_eq!(sparse.skipped_deadlines, 3);
}

#[test]
fn equal_stamp_group_is_folded_and_clock_only_tail_adds_no_snapshot() {
    let config = fixture_config(1.0);
    let canonical = config.canonical_toml().unwrap();
    let header = SessionHeader::new(ConfigHash::of(&config).unwrap(), canonical);
    let mut recorder = SessionRecorder::new(header).unwrap();
    record_clock(&mut recorder, 0);
    record_observation(&mut recorder, 0, 0, true);
    record_marker_observation(&mut recorder, 1, 0);
    record_observation(&mut recorder, 2, 1_000_000_000, true);
    record_observation(&mut recorder, 3, 1_000_000_000, false);
    record_marker_observation(&mut recorder, 4, 1_000_000_000);
    record_observation(&mut recorder, 5, 2_000_000_000, true);
    record_marker_observation(&mut recorder, 6, 2_000_000_000);
    record_observation(&mut recorder, 7, 2_100_000_000, true);
    record_marker_observation(&mut recorder, 8, 2_100_000_000);
    record_observation(&mut recorder, 9, 2_200_000_000, true);
    record_marker_observation(&mut recorder, 10, 2_200_000_000);
    record_clock(&mut recorder, 10_000_000_000);
    let bytes = recorder.finish().unwrap();

    let timeline = replay_timeline(&bytes).unwrap();
    let stamps: Vec<_> = timeline
        .snapshots
        .iter()
        .map(|snapshot| snapshot.stamp.as_nanos())
        .collect();
    assert_eq!(stamps, [0, 1_000_000_000, 2_000_000_000, 2_200_000_000]);
    assert_eq!(timeline.scheduled_samples, 3);
    assert_eq!(timeline.gap_observations, 1);
    assert_eq!(diag_level(&timeline.snapshots[0]), DIAGNOSTIC_OK);
    assert_eq!(diag_level(&timeline.snapshots[1]), DIAGNOSTIC_WARN);
    assert_eq!(
        diag_level(&timeline.snapshots[3]),
        DIAGNOSTIC_OK,
        "{}",
        diag_message(&timeline.snapshots[3])
    );
}

#[test]
fn gap_counter_includes_pose_observations_without_the_selected_body() {
    let config = fixture_config(1.0);
    let canonical = config.canonical_toml().unwrap();
    let header = SessionHeader::new(ConfigHash::of(&config).unwrap(), canonical);
    let mut recorder = SessionRecorder::new(header).unwrap();
    record_clock(&mut recorder, 0);
    record_observation(&mut recorder, 0, 0, true);
    record_other_body_observation(&mut recorder, 1, 1_000_000_000);
    record_mixed_body_observation(&mut recorder, 2, 2_000_000_000);
    record_observation(&mut recorder, 3, 3_000_000_000, true);
    let timeline = replay_timeline(&recorder.finish().unwrap()).unwrap();
    assert_eq!(timeline.gap_observations, 1);
}

#[test]
fn final_observation_is_forced_once_and_does_not_inflate_cadence_count() {
    let config = fixture_config(2.0);
    let bytes = session(
        &config,
        &[(0, true), (250_000_000, true), (400_000_000, true)],
        None,
    );

    let timeline = replay_timeline(&bytes).unwrap();
    let stamps: Vec<_> = timeline
        .snapshots
        .iter()
        .map(|snapshot| snapshot.stamp.as_nanos())
        .collect();
    assert_eq!(stamps, [0, 400_000_000]);
    assert_eq!(timeline.scheduled_samples, 1);
    assert_eq!(timeline.skipped_deadlines, 0);
}

#[test]
fn final_products_match_unchanged_replay_and_snapshot_cdr_bound_is_aggregate() {
    let observations: Vec<_> = (0..24)
        .map(|index| (i64::from(index) * 100_000_000, true))
        .collect();
    let unbounded = fixture_config(10.0);
    let bytes = session(&unbounded, &observations, None);
    let baseline = replay_timeline(&bytes).unwrap();
    let aggregate = serialized_bytes(&baseline);
    assert!(aggregate > baseline.final_products.export.bytes.len());
    let replayed = replay_session(&bytes).unwrap();
    assert_eq!(baseline.final_products.export, replayed.export);
    assert_eq!(baseline.final_products.poses, replayed.poses);
    assert_eq!(baseline.final_products.exclusions, replayed.exclusions);
    assert_eq!(baseline.final_products.health, replayed.health);
    assert_eq!(baseline.final_products.ros, replayed.ros);
    assert_eq!(
        baseline.final_products.ros_products.serialized,
        replayed.ros_products.serialized
    );

    let mut exact_config = unbounded.clone();
    exact_config.limits.max_export_bytes = aggregate;
    let exact_bytes = session(&exact_config, &observations, None);
    let exact = replay_timeline(&exact_bytes).unwrap();
    assert_eq!(serialized_bytes(&exact), aggregate);

    let mut one_short_config = exact_config;
    one_short_config.limits.max_export_bytes = aggregate - 1;
    let one_short_bytes = session(&one_short_config, &observations, None);
    let error = replay_timeline(&one_short_bytes).unwrap_err();
    assert!(matches!(error, auga::ExportError::SnapshotLimit { limit } if limit == aggregate - 1));
}

#[test]
fn empty_and_singleton_sessions_keep_existing_replay_invalidity() {
    let config = fixture_config(5.0);
    let empty = session(&config, &[], None);
    let singleton = session(&config, &[(0, true)], None);
    for bytes in [&empty, &singleton] {
        assert!(replay_session(bytes).is_err());
        assert!(replay_timeline(bytes).is_err());
    }
}
