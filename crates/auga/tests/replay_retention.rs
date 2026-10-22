#![cfg(feature = "ros")]
//! Replay retains the full session pose history.
//!
//! Live buffers default to 10 s and 65,536 samples. Replay plans exclusions
//! after ingesting the whole session, so applying live bounds would lose early
//! poses and create `PoseOther` coverage holes. These tests exceed both bounds
//! and compare export with a buffer that retains all poses.
#![allow(
    clippy::unwrap_used,
    reason = "integration fixtures may panic on a failed contract"
)]

use std::num::NonZeroUsize;

use auga::config::DeploymentConfig;
use auga::replay_session;
use auga_core::config::ConfigHash;
use auga_core::hull::{BoxShape, GeometryProvenance, Hull, HullPart, InflationPolicy, Primitive};
use auga_core::{
    Body, BodyId, ClockModel, Duration, Observation, Payload, Pose, PoseBuffer, PoseSource,
    PositiveFinite, Recorder, RigidBodySample, Rotation, SessionEvent, SourceId, Timestamp, World,
};
use auga_fusion::dynamics::{GapPolicy, HullMask, HullPolicyParams, MocapHull, UncoveredReason};
use auga_io::clock::confidence_from_sigma;
use auga_io::session::{SessionHeader, SessionRecorder};

const BODY: u32 = 7;
/// First pose stamp, ns.
const BASE_NS: i64 = 1_000_000_000;
/// Exclusion record: tag, body, from, until, 3 + 3 `f32`, 2 `f64`.
const EXCLUSION_LEN: usize = 1 + 4 + 8 + 8 + 12 + 12 + 8 + 8;
/// Uncovered record: tag, body, from, until, reason.
const UNCOVERED_LEN: usize = 1 + 4 + 8 + 8 + 1;

/// A recorded session: pose samples `0..=last`, `step_ns` apart from
/// [`BASE_NS`].
#[derive(Clone, Copy)]
struct Fixture {
    step_ns: i64,
    last: i64,
}

impl Fixture {
    fn stamp(self, i: i64) -> Timestamp {
        Timestamp::from_nanos(BASE_NS + i * self.step_ns)
    }

    /// The `i`-th pose sample: the body moves along +x at 0.1 m/s.
    fn sample(self, i: i64) -> RigidBodySample {
        let body = BodyId::new(BODY);
        let stamp = self.stamp(i);
        RigidBodySample {
            body,
            stamp,
            pose: Pose::<Body, World>::from_parts(
                body,
                (),
                [0.1 * (i * self.step_ns) as f64 * 1.0e-9, 0.0, 0.0],
                Rotation::identity(),
            )
            .expect("finite pose"),
            mean_marker_error: 0.001,
        }
    }
}

fn config() -> DeploymentConfig {
    let mut config = DeploymentConfig::example();
    config.body.id = BODY;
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

fn session(config: &DeploymentConfig, fixture: Fixture) -> Vec<u8> {
    let canonical = config.canonical_toml().unwrap();
    let header = SessionHeader::new(ConfigHash::of(config).unwrap(), canonical);
    let mut recorder = SessionRecorder::new(header).unwrap();
    recorder
        .record(&SessionEvent::Clock {
            source: SourceId::new(config.source.source_id),
            model: ClockModel {
                offset: Duration::ZERO,
                drift_ppm: 0.0,
                confidence: confidence_from_sigma(config.clock.observed_sigma_secs),
                updated: Timestamp::from_nanos(0),
            },
        })
        .unwrap();
    for i in 0..=fixture.last {
        let sample = fixture.sample(i);
        recorder
            .record(&SessionEvent::Observation(Observation {
                source: SourceId::new(config.source.source_id),
                seq: u64::try_from(i).unwrap(),
                stamp: sample.stamp,
                payload: Payload::Poses(vec![sample]),
            }))
            .unwrap();
    }
    recorder.finish().unwrap()
}

/// The exclusion plan of the same session from a buffer that retains
/// everything, built here rather than taken from the pipeline.
fn plan_with_everything_retained(config: &DeploymentConfig, fixture: Fixture) -> HullMask {
    let positive = |value: f64| PositiveFinite::new(value).unwrap();
    let mut poses = PoseBuffer::new()
        .with_retention(
            Duration::from_secs(3_600),
            NonZeroUsize::new(1 << 20).unwrap(),
        )
        .with_max_extrapolation(Duration::from_millis(
            i64::try_from(config.pose.max_extrapolation_ms).unwrap(),
        ))
        .with_motion_envelope(
            positive(config.pose.max_speed_m_s),
            positive(config.pose.max_angular_rate_rad_s),
            positive(config.pose.max_acceleration_m_s2),
            positive(config.pose.max_angular_acceleration_rad_s2),
        );
    for i in 0..=fixture.last {
        poses.ingest(fixture.sample(i)).unwrap();
    }
    let part = HullPart::new(
        config.body.hull_label.clone(),
        Primitive::Box(BoxShape::new(config.hull.half_extents).unwrap()),
        [0.0; 3],
        Rotation::identity(),
        GeometryProvenance::Assumed,
    )
    .unwrap();
    let hulls = [Hull::new(
        BodyId::new(BODY),
        config.body.hull_label.clone(),
        vec![part],
        InflationPolicy::new(
            config.hull.margin_m,
            config.hull.hull_error_m,
            config.hull.k_sigma,
        )
        .unwrap(),
    )
    .unwrap()];
    let params = HullPolicyParams::new(
        Duration::from_millis(i64::try_from(config.hull.max_substep_ms).unwrap()),
        config.hull.max_substeps,
        GapPolicy::DropCoverage,
        config.hull.occupied_weight_q16,
    )
    .unwrap();
    MocapHull::new(&hulls, &poses, params).plan(fixture.stamp(0), fixture.stamp(fixture.last))
}

/// Canonical bits as the export writes them: one NaN, and `+0` for `±0`.
fn f32_bits(value: f32) -> u32 {
    if value.is_nan() {
        f32::NAN.to_bits()
    } else if value == 0.0 {
        0
    } else {
        value.to_bits()
    }
}

fn f64_bits(value: f64) -> u64 {
    if value.is_nan() {
        f64::NAN.to_bits()
    } else if value == 0.0 {
        0
    } else {
        value.to_bits()
    }
}

/// The `AUGAEXP/1` exclusions family records of `mask`: exclusion records
/// (tag 1) in plan order, then uncovered records (tag 2).
fn encode(mask: &HullMask) -> Vec<u8> {
    let mut out = Vec::new();
    for exclusion in mask.exclusions() {
        out.push(1);
        out.extend_from_slice(&exclusion.body.get().to_le_bytes());
        out.extend_from_slice(&exclusion.volume.from.as_nanos().to_le_bytes());
        out.extend_from_slice(&exclusion.volume.until.as_nanos().to_le_bytes());
        for value in exclusion
            .volume
            .volume
            .min()
            .into_iter()
            .chain(exclusion.volume.volume.max())
        {
            out.extend_from_slice(&f32_bits(value).to_le_bytes());
        }
        out.extend_from_slice(&f64_bits(exclusion.bridge_m).to_le_bytes());
        out.extend_from_slice(&f64_bits(exclusion.max_inflation_m).to_le_bytes());
    }
    for uncovered in mask.uncovered() {
        out.push(2);
        out.extend_from_slice(&uncovered.body.get().to_le_bytes());
        out.extend_from_slice(&uncovered.from.as_nanos().to_le_bytes());
        out.extend_from_slice(&uncovered.until.as_nanos().to_le_bytes());
        out.push(match uncovered.reason {
            UncoveredReason::PoseGap => 1,
            UncoveredReason::PoseExtrapolation => 2,
            UncoveredReason::UnknownBody => 3,
            UncoveredReason::PoseOther => 4,
            UncoveredReason::Bounds => 5,
            UncoveredReason::EvictedHistory => 6,
            UncoveredReason::Interval(auga_core::GapReason::Dropout) => 7,
            UncoveredReason::Interval(auga_core::GapReason::Falsified) => 8,
            UncoveredReason::Interval(auga_core::GapReason::Unassessable) => 9,
            UncoveredReason::PlanBudgetExceeded => 10,
            _ => 255,
        });
    }
    out
}

fn i64_at(records: &[u8], at: usize) -> i64 {
    i64::from_le_bytes(records[at..at + 8].try_into().unwrap())
}

/// Splits exclusions-family records into exclusion windows `(from, until)`
/// and uncovered windows `(from, until, reason)`.
#[allow(clippy::type_complexity, reason = "a test-local tuple decoding")]
fn decode(records: &[u8]) -> (Vec<(i64, i64)>, Vec<(i64, i64, u8)>) {
    let (mut exclusions, mut uncovered) = (Vec::new(), Vec::new());
    let mut at = 0;
    while at < records.len() {
        match records[at] {
            1 => {
                exclusions.push((i64_at(records, at + 5), i64_at(records, at + 13)));
                at += EXCLUSION_LEN;
            }
            2 => {
                uncovered.push((
                    i64_at(records, at + 5),
                    i64_at(records, at + 13),
                    records[at + 21],
                ));
                at += UNCOVERED_LEN;
            }
            tag => panic!("unknown exclusions record tag {tag} at byte {at}"),
        }
    }
    (exclusions, uncovered)
}

/// Replays `fixture` and checks its exclusions family: no `PoseOther` hole,
/// exactly the hand-derived sub-step windows, and byte for byte the plan of
/// a buffer that retains everything — the family the AUGAEXP/1 package
/// carries.
fn assert_replay_keeps_everything(config: &DeploymentConfig, fixture: Fixture, substeps: i64) {
    let products = replay_session(&session(config, fixture)).unwrap();
    let records = &products.exclusions.records;
    let (exclusions, uncovered) = decode(records);

    let pose_other: Vec<_> = uncovered
        .iter()
        .filter(|(_, _, reason)| *reason == 4)
        .collect();
    assert!(
        pose_other.is_empty(),
        "replay exported {} PoseOther holes for recorded instants, first {:?}",
        pose_other.len(),
        pose_other.first()
    );
    assert!(uncovered.is_empty(), "uncovered windows {uncovered:?}");
    // Sub-step boundary k is BASE + ⌊span·k / substeps⌋ (`SubStepPlan`).
    let span = i128::from(fixture.last * fixture.step_ns);
    let boundary =
        |k: i64| BASE_NS + i64::try_from(span * i128::from(k) / i128::from(substeps)).unwrap();
    let expected_windows: Vec<(i64, i64)> = (0..substeps)
        .map(|k| (boundary(k), boundary(k + 1)))
        .collect();
    assert_eq!(exclusions, expected_windows);
    let substep_count = usize::try_from(substeps).unwrap();
    assert_eq!(products.exclusions.count, u64::try_from(substeps).unwrap());
    assert_eq!(records.len(), substep_count * EXCLUSION_LEN);

    // The same plan from a buffer that retains everything, encoded here:
    // byte for byte the exported family.
    let expected = encode(&plan_with_everything_retained(config, fixture));
    assert_eq!(*records, expected);
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"AUGAEXP/1/exclusions");
    hasher.update(&[0]);
    hasher.update(&expected);
    assert_eq!(products.exclusions.hash, *hasher.finalize().as_bytes());

    // …and that family is what the AUGAEXP/1 package carries.
    let packaged = products
        .export
        .families
        .iter()
        .find(|family| family.tag == 2)
        .unwrap();
    assert_eq!(packaged.records, expected);
    assert_eq!(packaged.hash, products.exclusions.hash);
    assert!(
        products
            .export
            .bytes
            .windows(expected.len())
            .any(|window| window == expected.as_slice()),
        "the package bytes carry the exclusions records"
    );
}

#[test]
fn a_replay_longer_than_the_live_retention_window_keeps_its_early_history() {
    // 121 samples 100 ms apart: a 12 s session, past the 10 s live window.
    let fixture = Fixture {
        step_ns: 100_000_000,
        last: 120,
    };
    let mut config = config();
    // Samples are 100 ms apart, so the buffer must bridge 100 ms.
    config.pose.max_extrapolation_ms = 200;
    // 100 ms sub-steps: ⌈12 s / 100 ms⌉ = 120 sub-steps (≤ max_substeps
    // 1024), boundary k at BASE + k·100 ms — each a sample instant. Under
    // the live 10 s default the samples before BASE + 2 s (12 s − 10 s) are
    // evicted, so sub-steps 0..20 would be `PoseOther` holes.
    config.hull.max_substep_ms = 100;
    config.limits.max_frames = 1_000;
    assert_replay_keeps_everything(&config, fixture, 120);
}

#[test]
fn a_replay_with_more_samples_than_the_live_count_bound_keeps_its_early_history() {
    // 65,600 samples 100 µs apart: 6.5599 s, inside the 10 s window, but 64
    // samples past the live 65,536-sample bound.
    let fixture = Fixture {
        step_ns: 100_000,
        last: 65_599,
    };
    let mut config = config();
    // 10 ms sub-steps: ⌈6.5599 s / 10 ms⌉ = 656 (≤ 1024). Under the live
    // count default the first 64 samples (to BASE + 6.3 ms) are evicted, so
    // boundary 0 (BASE) is refused and sub-step 0 would be a `PoseOther`
    // hole; boundary 1 is BASE + ⌊6,559,900,000/656⌋ ns ≈ BASE + 10 ms.
    config.hull.max_substep_ms = 10;
    config.limits.max_frames = 70_000;
    config.limits.max_events = 70_000;
    config.limits.max_export_bytes = 16 << 20;
    assert_replay_keeps_everything(&config, fixture, 656);
}
