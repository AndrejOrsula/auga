//! # What the pinned hash is, and is not
//!
//! [`PINNED_STREAM_HASH`] is BLAKE3 over the canonical encoding of the
//! replayed event stream. It is a hash of **serialised recorded values**,
//! which keeps portable, not of a computed float result. See
//! `cross_machine_claim_is_about_serialisation` below: the
//! cross-machine property is asserted by construction, not measured.

use auga_core::config::{ConfigHash, demo::DemoConfig, to_canonical_toml};
use auga_core::{
    Body, BodyId, BoundedText, Buf, CalibrationHash, Covariance6, DepthBuf, Duration, ImageBuf,
    MarkerSample, MountProvenance, Observation, Payload, PixelFormat, Pose, PoseBuffer, PoseError,
    PoseSource, PositiveFinite, Recorder, Replayer, RigidBodySample, Rotation, Sensor, SensorMount,
    SessionError, SessionEvent, SourceId, Timestamp, ValidityMask, World,
};
use auga_io::clock::{
    ClockDeclaration, ClockEstimator, natnet_delay_sample, natnet_stamp_evidence,
};
use auga_io::session::{
    CHECKSUM_LEN, DEFAULT_MAX_EVENTS, FORMAT_VERSION, HEADER_LEN, MAGIC, SessionFinishError,
    SessionFormatError, SessionHeader, SessionRecorder, SessionReplayer, stream_hash,
};
use auga_io::synthetic::SyntheticNatNetSource;
use natnet::{Decoder, Message, Version};

// The pinned artifacts

/// BLAKE3 over the canonical encoding of the replayed event stream of
/// [`fixture_events`].
const PINNED_STREAM_HASH: &str = "c1a05c64861b7fe5066c7bcaa22755b05dc7fbf31a1d9976ce1236a57359e5d2";

/// BLAKE3 over the whole container image (header, config, calibration,
/// canonically ordered events, checksum) written from [`fixture_events`].
const PINNED_CONTAINER_HASH: &str =
    "0a1cdfdb05f7de759175d5136d3678eea23a84d0ba5902265ceb5cce06008a63";

const PINNED_CALIBRATION_HASH: &str =
    "cbe49905739bcd0777bb5950a1e84b9f6c9dc3f363aec58a5205958d7c7d438d";

// The session fixture

/// Synthetic NatNet source: a round `10 MHz` clock value and deliberately
/// injected 30 ms software-clock offset make a deterministic clock-estimation
/// regression. These values describe no recorded stream.
const MOCAP_SOURCE: u32 = 1;
const MARKER_SOURCE: u32 = 2;
/// A scene-imaging-shaped source, exercising the image/depth/illumination
/// payload encodings.
const SCENE_SOURCE: u32 = 7;

const CAMERA_CLOCK_HZ: u64 = 10_000_000;
const INJECTED_OFFSET_SECS: f64 = 0.030;
const FRAME_PERIOD_SECS: f64 = 1.0 / 120.0;
const FRAMES: i32 = 12;

const ROVER: u32 = 3;
const TOOL: u32 = 4;

/// The rover's constant orientation, built from an unnormalised quaternion so
/// the value is a genuine normalisation result rather than an axis-aligned
/// special case — and computed with divisions and one `sqrt` only, i.e. no
/// transcendental function anywhere in the fixture's float path.
fn rover_rotation() -> Rotation {
    Rotation::from_quaternion(1.0, 2.0, 3.0, 4.0).expect("finite, non-zero norm")
}

/// The rover's `World` pose at `t` seconds: a straight line at 0.5 m/s along
/// +X at a fixed height, with constant orientation. Closed form, so the
/// fixture has exact ground truth and no integrator of its own.
fn rover_pose(t: f64) -> Pose<Body, World> {
    Pose::<Body, World>::from_parts(
        BodyId::new(ROVER),
        (),
        [0.5 * (t - 1.0), -0.25, 0.75],
        rover_rotation(),
    )
    .expect("finite pose")
}

/// The synthetic NatNet datagrams of the fixture session, in emission order.
fn mocap_datagrams() -> Vec<Vec<u8>> {
    let source = SyntheticNatNetSource::new(
        SourceId::new(MOCAP_SOURCE),
        Version::V4_1,
        CAMERA_CLOCK_HZ,
        INJECTED_OFFSET_SECS,
    );
    (0..FRAMES)
        .map(|i| {
            let t = 1.0 + f64::from(i) * FRAME_PERIOD_SECS;
            // The tool drops out on two frames — an honest gap, never a stale
            // repeat. The decoder omits it, so those frames carry
            // one pose instead of two.
            let tool_tracked = i != 3 && i != 7;
            source
                .datagram(
                    1_000 + i,
                    t,
                    &[
                        (BodyId::new(ROVER), Some(rover_pose(t))),
                        (
                            BodyId::new(TOOL),
                            tool_tracked.then(|| {
                                Pose::<Body, World>::from_parts(
                                    BodyId::new(TOOL),
                                    (),
                                    [0.1, 0.2, 0.3],
                                    Rotation::identity(),
                                )
                                .expect("finite pose")
                            }),
                        ),
                    ],
                )
                .expect("checked synthetic datagram")
        })
        .collect()
}

/// The mocap observations, decoded back through the strict negotiated decoder.
fn mocap_observations() -> Vec<SessionEvent> {
    let source = SyntheticNatNetSource::new(
        SourceId::new(MOCAP_SOURCE),
        Version::V4_1,
        CAMERA_CLOCK_HZ,
        INJECTED_OFFSET_SECS,
    );
    mocap_datagrams()
        .iter()
        .map(|dg| SessionEvent::Observation(source.decode(dg).expect("synthetic bytes decode")))
        .collect()
}

/// The estimator reads no clock: `local_receive` is supplied by this fixture
/// as the true frame instant plus a per-frame transport delay whose *minimum*
/// is the quantity the min-delay envelope recovers.
fn mocap_clock_event() -> SessionEvent {
    let datagrams = mocap_datagrams();
    let decoder = Decoder::new(Version::V4_1).expect("supported NatNet layout");
    let first_decoded = decoder
        .parse(&datagrams[0])
        .expect("strictly parse first frame");
    let first = match first_decoded.message() {
        Message::FrameOfData(frame) => frame.as_ref(),
        other => panic!("expected FrameOfData, got {other:?}"),
    };
    let evidence = natnet_stamp_evidence(first, CAMERA_CLOCK_HZ);
    let declaration = ClockDeclaration::new(1e-6, 5e-3).expect("positive, finite");
    let mut estimator = ClockEstimator::new(SourceId::new(MOCAP_SOURCE), evidence, declaration);

    for (i, dg) in datagrams.iter().enumerate() {
        let decoded = decoder.parse(dg).expect("strictly parse frame");
        let frame = match decoded.message() {
            Message::FrameOfData(frame) => frame.as_ref(),
            other => panic!("expected FrameOfData, got {other:?}"),
        };
        // A one-sided jitter pattern: every frame is at least 2 ms late and
        // some are later. Fixed, not random — the fixture carries no RNG.
        let jitter_us = [0_i64, 350, 90, 1_200, 40, 700, 0, 220, 980, 60, 130, 410][i % 12];
        let true_secs = 1.0 + (i as f64) * FRAME_PERIOD_SECS;
        let receive_ns = ((true_secs + 0.002) * 1e9) as i64 + jitter_us * 1_000;
        let sample = natnet_delay_sample(frame, Timestamp::from_nanos(receive_ns), CAMERA_CLOCK_HZ)
            .expect("the synthetic clock yields a delay sample");
        estimator.observe(sample);
    }
    estimator.report().session_event()
}

/// Marker diagnostics: never terrain geometry, recorded as raw
/// evidence like any other observation.
fn marker_observation() -> SessionEvent {
    SessionEvent::Observation(Observation {
        source: SourceId::new(MARKER_SOURCE),
        seq: 41,
        stamp: Timestamp::from_nanos(1_004_000_000),
        payload: Payload::Markers(vec![
            MarkerSample {
                position: [0.125, -0.25, 0.5],
                label: Some(17),
            },
            MarkerSample {
                position: [-1.5, 0.0, 2.25],
                label: None,
            },
        ]),
    })
}

/// The ordering key [`marker_observation`] and [`full_key_collisions`] all
/// share: same stamp, same source, same sequence number, same record kind.
const COLLIDING_KEY_NS: i64 = 1_004_000_000;
const COLLIDING_KEY_SEQ: u64 = 41;

/// Two further records colliding with [`marker_observation`] on the
/// **entire** ordering key `(stamp, source, seq, kind)` and differing only in
/// their payloads.
///
/// The canonical order's `(stamp, source_id, seq, kind)` key cannot separate
/// these; only the full-encoding tie-break can. That tie-break is what makes
/// the order a *total* order and is the whole arrival-independence argument.
/// This test rejects a mutant that drops the tie-break.
fn full_key_collisions() -> Vec<SessionEvent> {
    [3_u32, 5]
        .into_iter()
        .map(|label| {
            SessionEvent::Observation(Observation {
                source: SourceId::new(MARKER_SOURCE),
                seq: COLLIDING_KEY_SEQ,
                stamp: Timestamp::from_nanos(COLLIDING_KEY_NS),
                payload: Payload::Markers(vec![MarkerSample {
                    position: [0.125, -0.25, 0.5],
                    label: Some(label),
                }]),
            })
        })
        .collect()
}

/// A residual a **real** tracker reports: the mean marker error of a rigid
/// body fit, in metres.
///
/// A non-zero mean marker error is not, and cannot be, produced by this fixture's
/// mocap path.
/// That is precisely why a codec writing a constant `0.0` for this field
/// would pass if every recorded sample were
/// structurally zero. So the sample below is **constructed directly**, and
/// [`mean_marker_error_is_recorded_not_defaulted`] pins it.
const DIAGNOSTIC_MEAN_MARKER_ERROR: f64 = 0.001_25;

/// A pose observation carrying a non-zero [`DIAGNOSTIC_MEAN_MARKER_ERROR`].
fn diagnostic_pose_observation() -> SessionEvent {
    SessionEvent::Observation(Observation {
        source: SourceId::new(MOCAP_SOURCE),
        seq: 9_001,
        stamp: Timestamp::from_nanos(1_005_000_000),
        payload: Payload::Poses(vec![RigidBodySample {
            body: BodyId::new(TOOL),
            stamp: Timestamp::from_nanos(1_005_000_000),
            pose: Pose::<Body, World>::from_parts(
                BodyId::new(TOOL),
                (),
                [0.1, 0.2, 0.3],
                // A rotation the *search* has to work for: built from an
                // axis and an angle, the constructor whose output candidate
                // axis and angle exercise canonicalization.
                Rotation::from_axis_angle([0.25, -0.5, 0.75], 2.531).expect("finite, non-zero"),
            )
            .expect("finite pose"),
            mean_marker_error: DIAGNOSTIC_MEAN_MARKER_ERROR,
        }]),
    })
}

/// A 3×3 mono image and a 3×3 depth map with a mixed validity mask — nine
/// samples, so the packed mask spans two bytes with a partial tail, and the
/// `Unobserved` pixels are stated rather than zero-filled.
fn scene_observations() -> Vec<SessionEvent> {
    let image = ImageBuf::new(
        3,
        3,
        PixelFormat::Mono8,
        Buf::from_vec(vec![0, 1, 2, 3, 4, 5, 6, 7, 255]),
    )
    .expect("3 × 3 × 1 byte");
    let depth = DepthBuf::new(
        3,
        3,
        Buf::from_vec(vec![
            1.0,
            1.5,
            f32::NAN,
            2.0,
            -0.0,
            2.5,
            3.0,
            f32::INFINITY,
            3.5,
        ]),
        ValidityMask::from_bools(&[true, true, false, true, false, true, true, false, true]),
    )
    .expect("3 × 3 samples and mask");
    vec![
        SessionEvent::Observation(Observation {
            source: SourceId::new(SCENE_SOURCE),
            seq: 5,
            stamp: Timestamp::from_nanos(1_002_000_000),
            payload: Payload::Image(image),
        }),
        SessionEvent::Observation(Observation {
            source: SourceId::new(SCENE_SOURCE),
            seq: 6,
            stamp: Timestamp::from_nanos(1_002_000_000),
            payload: Payload::Depth(depth),
        }),
        SessionEvent::Observation(Observation {
            source: SourceId::new(SCENE_SOURCE),
            seq: 7,
            stamp: Timestamp::from_nanos(1_002_000_000),
            payload: Payload::Illumination(auga_core::IlluminationSample::new()),
        }),
    ]
}

/// The whole synthetic fixture session, in its declared production order.
fn fixture_events() -> Vec<SessionEvent> {
    let mut events = vec![mocap_clock_event()];
    events.extend(mocap_observations());
    events.push(marker_observation());
    events.extend(full_key_collisions());
    events.push(diagnostic_pose_observation());
    events.extend(scene_observations());
    events
}

/// The fixture's calibration: one sensor rigidly mounted to the rover, with a
/// stated extrinsics covariance. Calibration is recorded, never inferred from
/// a body pose.
fn fixture_calibration() -> Vec<SensorMount> {
    let mut rows = [0.0_f64; 36];
    // Translation-first, m² / rad². Deliberately anisotropic so a transposed
    // or block-swapped layout would not round-trip.
    for (i, v) in [1e-6, 2e-6, 3e-6, 4e-8, 5e-8, 6e-8].iter().enumerate() {
        rows[i * 6 + i] = *v;
    }
    // A symmetric off-diagonal pair (row 0, column 1 and its mirror).
    rows[1] = 1e-7;
    rows[6] = 1e-7;
    let covariance = Covariance6::from_row_major(rows).expect("symmetric, non-negative diagonal");
    let make = |sensor: u32, offset: [f64; 3], rotation, calibration, provenance| {
        let id = SourceId::new(sensor);
        SensorMount::new(
            id,
            BodyId::new(ROVER),
            Pose::<Sensor, Body>::from_parts(id, BodyId::new(ROVER), offset, rotation)
                .expect("finite pose"),
            covariance,
            calibration,
            provenance,
        )
        .expect("valid mount")
    };
    vec![
        make(
            SCENE_SOURCE,
            [0.125, 0.0, 0.375],
            Rotation::identity(),
            CalibrationHash([3; 32]),
            MountProvenance::Calibrated {
                tool: BoundedText::new("test-calibration").expect("valid fixture text"),
                tool_version: BoundedText::new("1").expect("valid fixture text"),
            },
        ),
        make(
            SCENE_SOURCE + 1,
            [0.0, 0.125, 0.375],
            Rotation::identity(),
            CalibrationHash([4; 32]),
            MountProvenance::Calibrated {
                tool: BoundedText::new("test-calibration").expect("valid fixture text"),
                tool_version: BoundedText::new("2").expect("valid fixture text"),
            },
        ),
        make(
            SCENE_SOURCE + 2,
            [0.0, 0.0, 0.125],
            Rotation::identity(),
            CalibrationHash([5; 32]),
            MountProvenance::StaticTransform {
                parent_frame: BoundedText::new("base_link").expect("valid fixture text"),
                child_frame: BoundedText::new("camera_link").expect("valid fixture text"),
            },
        ),
        make(
            SCENE_SOURCE + 3,
            [0.125, 0.125, 0.0],
            Rotation::identity(),
            CalibrationHash([6; 32]),
            MountProvenance::StaticTransform {
                parent_frame: BoundedText::new("odom").expect("valid fixture text"),
                child_frame: BoundedText::new("depth_camera").expect("valid fixture text"),
            },
        ),
    ]
}

/// The fixture header: the **full** config text, its hash and the
/// calibration — everything records that is not a timed event.
fn fixture_header() -> SessionHeader {
    let config = DemoConfig::example();
    SessionHeader::new(
        ConfigHash::of(&config).expect("valid demo config"),
        to_canonical_toml(&config).expect("valid demo config"),
    )
    .with_calibration(fixture_calibration())
}

fn documented_v2_mount_bytes() -> Vec<u8> {
    let mounts = fixture_calibration();
    let mut expected = Vec::new();
    for mount in &mounts {
        expected.extend_from_slice(&mount.sensor.get().to_le_bytes());
        expected.extend_from_slice(&mount.body.get().to_le_bytes());
        for value in mount.body_from_sensor.translation() {
            expected.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        for value in mount.body_from_sensor.rotation().quaternion() {
            expected.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        for value in mount.covariance.as_row_major() {
            expected.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        expected.extend_from_slice(&mount.calibration.0);
        let (tag, first, second): (u8, &str, &str) = match &mount.provenance {
            MountProvenance::Calibrated { tool, tool_version } => {
                (1, tool.as_str(), tool_version.as_str())
            }
            MountProvenance::StaticTransform {
                parent_frame,
                child_frame,
            } => (2, parent_frame.as_str(), child_frame.as_str()),
            _ => unreachable!("fixture provenance variants are exhaustive in this test"),
        };
        expected.push(tag);
        for value in [first, second] {
            expected.extend_from_slice(
                &u16::try_from(value.len())
                    .expect("≤256 bytes")
                    .to_le_bytes(),
            );
            expected.extend_from_slice(value.as_bytes());
        }
    }
    expected
}

#[test]
fn v2_mount_bytes_match_the_documented_layout_independently() {
    let expected = documented_v2_mount_bytes();
    let actual = fixture_header().calibration_bytes().expect("encodes");
    assert_eq!(actual, expected);
    assert_eq!(
        blake3::hash(&expected).to_hex().as_str(),
        PINNED_CALIBRATION_HASH
    );
}

#[test]
fn v2_container_pin_reassembles_from_documented_sections() {
    let events = fixture_events();
    let actual = record(&events);
    let header = fixture_header();
    let config = header.config_toml.as_bytes();
    let calibration = documented_v2_mount_bytes();
    let actual_cal_start = HEADER_LEN + config.len();
    let actual_events_start = actual_cal_start + calibration.len();
    let checksum_start = actual.len() - CHECKSUM_LEN;
    let event_bytes = &actual[actual_events_start..checksum_start];

    // Assemble each fixed header field and section from the module table.
    let mut expected = Vec::new();
    expected.extend_from_slice(&MAGIC);
    expected.extend_from_slice(&2_u32.to_le_bytes());
    expected.extend_from_slice(&0_u32.to_le_bytes());
    expected.extend_from_slice(header.config_hash.as_bytes());
    expected.extend_from_slice(blake3::hash(&calibration).as_bytes());
    expected.extend_from_slice(
        &u32::try_from(config.len())
            .expect("config length fits u32")
            .to_le_bytes(),
    );
    expected.extend_from_slice(
        &u32::try_from(header.calibration.len())
            .expect("count fits u32")
            .to_le_bytes(),
    );
    expected.extend_from_slice(
        &u64::try_from(events.len())
            .expect("event count fits u64")
            .to_le_bytes(),
    );
    expected.extend_from_slice(config);
    expected.extend_from_slice(&calibration);
    expected.extend_from_slice(event_bytes);
    let checksum = *blake3::hash(&expected).as_bytes();
    expected.extend_from_slice(&checksum);
    assert_eq!(actual, expected);
    assert_eq!(
        blake3::hash(&expected).to_hex().as_str(),
        PINNED_CONTAINER_HASH
    );
}

/// Records `events` in the given arrival order and returns the container.
fn record(events: &[SessionEvent]) -> Vec<u8> {
    let mut recorder = SessionRecorder::new(fixture_header()).expect("header encodes");
    for event in events {
        recorder.record(event).expect("event records");
    }
    recorder.finish().expect("container finishes")
}

fn replay(container: &[u8]) -> Vec<SessionEvent> {
    let mut replayer = SessionReplayer::open(container).expect("container opens");
    core::iter::from_fn(|| replayer.next()).collect()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Doubles the four `f64` quaternion components that follow the 24
/// translation bytes at `translation_at`. The reader normalises, so the
/// doubled components decode to the very same rotation, which the writer
/// would encode as the original bytes: a noncanonical encoding.
fn double_quaternion_after(bytes: &mut [u8], translation_at: usize) {
    for k in 0..4 {
        let at = translation_at + 24 + 8 * k;
        let v = f64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes"));
        bytes[at..at + 8].copy_from_slice(&(2.0 * v).to_le_bytes());
    }
}

fn find(haystack: &[u8], needle: &[u8]) -> usize {
    let hits: Vec<usize> = haystack
        .windows(needle.len())
        .enumerate()
        .filter(|(_, w)| *w == needle)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(hits.len(), 1, "the needle must be unique in the container");
    hits[0]
}

fn reseal(container: &mut [u8]) {
    let body_len = container.len() - 32;
    let checksum = *blake3::hash(&container[..body_len]).as_bytes();
    container[body_len..].copy_from_slice(&checksum);
}

fn fixture_calibration_start(container: &[u8]) -> usize {
    let config_len =
        u32::from_le_bytes(container[80..84].try_into().expect("header field")) as usize;
    HEADER_LEN + config_len
}

// Byte lengths independently computed from the documented v2 record layout:
// 352 fixed legacy bytes + 32 digest + tag + two u16 lengths + UTF-8 strings.
const FIXTURE_CALIBRATION_SECTION_LEN: usize = 406 + 406 + 409 + 405;

#[test]
fn stored_pose_sample_refuses_non_finite_translation_on_load() {
    let container = record(&[diagnostic_pose_observation()]);
    let translation: Vec<u8> = [0.1_f64, 0.2, 0.3]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let at = find(&container, &translation);
    assert!(SessionReplayer::open(&container).is_ok());
    for axis in 0_u8..3 {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut broken = container.clone();
            let offset = at + usize::from(axis) * 8;
            broken[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
            reseal(&mut broken);
            assert!(
                matches!(SessionReplayer::open(&broken), Err(SessionFormatError::InvalidPose(auga_core::PoseBuildError::NonFiniteTranslation { axis: found })) if found == axis)
            );
        }
    }
}

#[test]
fn stored_sensor_mount_refuses_non_finite_translation_on_load() {
    let container = record(&[]);
    let start = fixture_calibration_start(&container);
    let at = start + 8;
    let section_end = start + FIXTURE_CALIBRATION_SECTION_LEN;
    let old_hash = *blake3::hash(&container[start..section_end]).as_bytes();
    let hash_at = 48;
    assert_eq!(&container[hash_at..hash_at + 32], &old_hash);
    assert!(SessionReplayer::open(&container).is_ok());
    for axis in 0_u8..3 {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut broken = container.clone();
            let offset = at + usize::from(axis) * 8;
            broken[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
            let hash = *blake3::hash(&broken[start..section_end]).as_bytes();
            broken[hash_at..hash_at + 32].copy_from_slice(&hash);
            reseal(&mut broken);
            assert!(
                matches!(SessionReplayer::open(&broken), Err(SessionFormatError::InvalidPose(auga_core::PoseBuildError::NonFiniteTranslation { axis: found })) if found == axis)
            );
        }
    }
}

#[test]
fn a_noncanonical_event_encoding_is_refused() {
    let container = record(&[diagnostic_pose_observation()]);
    let translation: Vec<u8> = [0.1_f64, 0.2, 0.3]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let at = find(&container, &translation);
    let mut broken = container.clone();
    double_quaternion_after(&mut broken, at);
    reseal(&mut broken);
    assert!(
        matches!(
            SessionReplayer::open(&broken),
            Err(SessionFormatError::NonCanonicalRecord {
                what: "event record",
                index: 0
            })
        ),
        "{:?}",
        SessionReplayer::open(&broken).err()
    );
    assert!(
        SessionReplayer::open(&container).is_ok(),
        "the canonical original opens"
    );
}

#[test]
fn a_noncanonical_calibration_encoding_is_refused() {
    // One mount: sensor and body ids (8 bytes), translation, quaternion and
    // covariance, 352 bytes; its translation is unique in the container.
    let container = record(&[]);
    let start = fixture_calibration_start(&container);
    let at = start + 8;
    let section_end = start + FIXTURE_CALIBRATION_SECTION_LEN;
    let old_hash = *blake3::hash(&container[start..section_end]).as_bytes();
    let mut broken = container.clone();
    double_quaternion_after(&mut broken, at);
    let new_hash = *blake3::hash(&broken[start..section_end]).as_bytes();
    let hash_at = 48;
    assert_eq!(&broken[hash_at..hash_at + 32], &old_hash);
    broken[hash_at..hash_at + 32].copy_from_slice(&new_hash);
    reseal(&mut broken);
    assert!(
        matches!(
            SessionReplayer::open(&broken),
            Err(SessionFormatError::NonCanonicalRecord {
                what: "calibration record",
                index: 0
            })
        ),
        "{:?}",
        SessionReplayer::open(&broken).err()
    );
}

// Regression: a recorded session replays to a bit-identical stream

/// The acceptance criterion, and the pinned artifact that makes it evidence
/// rather than a claim: record → replay → hash, compared against a committed
/// constant, plus the container image's own hash and the calibration hash.
#[test]
fn recorded_session_replays_to_the_pinned_stream_hash() {
    let events = fixture_events();
    let container = record(&events);
    let replayed = replay(&container);

    assert_eq!(
        replayed.len(),
        events.len(),
        "replay returns every recorded event"
    );

    let hash = stream_hash(replayed.iter()).expect("replayed events encode");
    assert_eq!(
        hash.to_hex(),
        PINNED_STREAM_HASH,
        "replayed stream hash changed — either the codec, the canonical order \
         or a producer's output moved; none of them may move silently"
    );
    assert_eq!(
        hex(blake3::hash(&container).as_bytes()),
        PINNED_CONTAINER_HASH,
        "container image changed"
    );
    assert_eq!(
        SessionReplayer::open(&container)
            .expect("opens")
            .calibration_hash()
            .to_hex(),
        PINNED_CALIBRATION_HASH,
        "calibration hash changed"
    );
}

/// The stream really is **bit**-identical, not merely equal-looking: the
/// replayed events re-encode to exactly the container's event section, so a
/// second recording pass over the replay reproduces the container byte for
/// byte.
///
/// **What this does and does not rule out.** It rules out an *asymmetric*
/// loss — a value the writer records but the reader reconstructs differently,
/// such as a quaternion the reader renormalises. It does **not** rule out a
/// symmetric loss: both sides here are the same codec, so a field the encoder
/// never writes is invisible to this test. A mutant writing a constant `0.0` for `mean_marker_error`
/// passed all 65 of its tests. That gap is closed by
/// [`mean_marker_error_is_recorded_not_defaulted`], which compares against a
/// value stated in the fixture rather than against the codec's own output.
#[test]
fn replay_re_records_to_a_byte_identical_container() {
    let container = record(&fixture_events());
    let replayed = replay(&container);
    assert_eq!(record(&replayed), container);

    // And idempotently: replay of the re-recorded container is the same
    // stream again.
    assert_eq!(
        stream_hash(replay(&record(&replayed)).iter()).expect("encodes"),
        stream_hash(replayed.iter()).expect("encodes")
    );
}

#[test]
fn container_is_version_stamped_with_config_and_calibration_hashes() {
    let container = record(&fixture_events());
    assert_eq!(&container[..8], &MAGIC, "magic identifies the auga format");

    let replayer = SessionReplayer::open(&container).expect("opens");
    assert_eq!(replayer.format_version(), FORMAT_VERSION);
    assert_eq!(replayer.config_hash(), fixture_header().config_hash);
    assert_eq!(
        replayer.calibration_hash(),
        fixture_header()
            .calibration_hash()
            .expect("hashes calibration")
    );

    // The full config is recorded, not just its hash — and the two agree.
    assert!(replayer.config_hash_matches_config());
    assert_eq!(replayer.header().config_toml, fixture_header().config_toml);

    // Calibration survives verbatim, covariance included.
    let stored = &replayer.header().calibration;
    let expected = fixture_calibration();
    assert_eq!(stored.len(), 4);
    assert_eq!(stored[0].sensor, expected[0].sensor);
    assert_eq!(stored[0].body, expected[0].body);
    assert_eq!(
        stored[0].body_from_sensor.translation(),
        expected[0].body_from_sensor.translation()
    );
    assert_eq!(
        stored[0].covariance.as_row_major(),
        expected[0].covariance.as_row_major()
    );
    assert_eq!(stored[0].calibration, expected[0].calibration);
    assert_eq!(stored[0].provenance, expected[0].provenance);
    assert_eq!(stored[1].provenance, expected[1].provenance);
    assert_eq!(stored[2].provenance, expected[2].provenance);
    assert_eq!(stored[3].provenance, expected[3].provenance);
}

/// The low-level v1 reader remains able to inspect an older recorded image;
/// timing provenance is a facade concern and is not certified by opening the
/// container alone.
const HISTORICAL_V1_FIXTURE_HEX: &str = "41554741534553000100000000000000813d151348b9504206940a7b03eaa17a88cb1089324e1d0428bae9a2ca1b8069af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f32623d0000000000000002000000000000005b636c6f636b5d0a7374616d705f70726f76656e616e6365203d2022617567612d73657373696f6e2d7374616d702d636f727265637465642d7631220a00010000000000200001000000000000000000000018000000eb32a4f8ffffffff000000000089a3c0000000000000d03f01ffffffffffffff7f01000000040000000000000051000000030100000007000000ffffffffffffff7f000000000000f03f00000000000000c00000000000000840000000000000f03f000000000000000000000000000000000000000000000000000000000000c03f6e322ef6c6924afee4e7afa543f00c3187eb625b1464e914d7498f07757fc36c";

#[test]
fn low_level_reader_keeps_legacy_v1_container_readable() {
    let container: Vec<u8> = HISTORICAL_V1_FIXTURE_HEX
        .as_bytes()
        .chunks_exact(2)
        .map(|pair| {
            u8::from_str_radix(std::str::from_utf8(pair).expect("fixture ASCII"), 16)
                .expect("fixture hex")
        })
        .collect();
    assert_eq!(container.len(), 344);
    assert_eq!(
        blake3::hash(&container).to_hex().to_string(),
        "0d93b192d351656d4a31827590546ffa865fc5d4ebf8a0b138ef3d69ce3fdb5b"
    );

    let replayer =
        SessionReplayer::open(&container).expect("low-level v1 reader opens legacy image");
    assert_eq!(replayer.format_version(), 1);
    assert_eq!(
        replayer.header().config_toml,
        "[clock]\nstamp_provenance = \"auga-session-stamp-corrected-v1\"\n"
    );
    assert!(replayer.config_hash_matches_config());
    assert_eq!(replayer.events().len(), 2);
    match &replayer.events()[0] {
        SessionEvent::Clock { source, model } => {
            assert_eq!(*source, SourceId::new(1));
            assert_eq!(model.offset, Duration::from_nanos(-123_456_789));
            assert_eq!(model.drift_ppm.to_bits(), (-2_500.5_f64).to_bits());
            assert_eq!(model.confidence.get().to_bits(), 0.25_f64.to_bits());
            assert_eq!(model.updated, Timestamp::from_nanos(9_007_199_254_740_993));
        }
        other => panic!("unexpected legacy clock event {other:?}"),
    }
    match &replayer.events()[1] {
        SessionEvent::Observation(observation) => {
            assert_eq!(observation.source, SourceId::new(1));
            assert_eq!(observation.seq, 4);
            assert_eq!(observation.stamp, Timestamp::from_nanos(i64::MAX));
            let Payload::Poses(samples) = &observation.payload else {
                panic!("unexpected legacy payload");
            };
            assert_eq!(samples.len(), 1);
            assert_eq!(samples[0].body, BodyId::new(7));
            assert_eq!(samples[0].stamp, Timestamp::from_nanos(i64::MAX));
            assert_eq!(samples[0].pose.translation(), [1.0, -2.0, 3.0]);
            assert_eq!(samples[0].pose.rotation(), Rotation::identity());
            assert_eq!(samples[0].mean_marker_error.to_bits(), 0.125_f64.to_bits());
        }
        other => panic!("unexpected legacy event {other:?}"),
    }
}

#[test]
fn version_one_mount_is_refused_for_missing_calibration_identity() {
    let v2 = record(&[]);
    let start = fixture_calibration_start(&v2);
    let old_record_len = 352usize;
    let legacy_mount = &v2[start..start + old_record_len];
    let section_end = start + FIXTURE_CALIBRATION_SECTION_LEN;
    let mut v1 = Vec::new();
    v1.extend_from_slice(&v2[..start]);
    v1.extend_from_slice(legacy_mount);
    v1.extend_from_slice(&v2[section_end..v2.len() - CHECKSUM_LEN]);
    v1[8..12].copy_from_slice(&1_u32.to_le_bytes());
    v1[48..80].copy_from_slice(blake3::hash(legacy_mount).as_bytes());
    v1[84..88].copy_from_slice(&1_u32.to_le_bytes());
    let checksum = *blake3::hash(&v1).as_bytes();
    v1.extend_from_slice(&checksum);
    assert!(matches!(
        SessionReplayer::open(&v1),
        Err(SessionFormatError::VersionOneMountLacksCalibrationProvenance)
    ));
}

#[test]
fn malformed_v2_provenance_is_refused_with_checked_lengths() {
    let mount = fixture_calibration().remove(0);
    let mut bytes = SessionRecorder::new(
        SessionHeader::new(ConfigHash::from_bytes([1; 32]), String::new())
            .with_calibration(vec![mount]),
    )
    .expect("header encodes")
    .finish()
    .expect("session finishes");
    // The first string-length field follows 352 existing mount bytes, the
    // 32-byte artifact hash and one provenance tag.
    let section_start = HEADER_LEN;
    let first_length = section_start + 352 + 32 + 1;
    bytes[first_length..first_length + 2].copy_from_slice(&257_u16.to_le_bytes());
    let section_end = bytes.len() - CHECKSUM_LEN;
    let calibration_hash = *blake3::hash(&bytes[section_start..section_end]).as_bytes();
    bytes[48..80].copy_from_slice(&calibration_hash);
    reseal(&mut bytes);
    assert!(matches!(
        SessionReplayer::open(&bytes),
        Err(SessionFormatError::InvalidMountProvenance)
    ));

    let mount = fixture_calibration().remove(0);
    let mut truncated = SessionRecorder::new(
        SessionHeader::new(ConfigHash::from_bytes([1; 32]), String::new())
            .with_calibration(vec![mount]),
    )
    .expect("header encodes")
    .finish()
    .expect("session finishes");
    let checksum_start = truncated.len() - CHECKSUM_LEN;
    truncated.drain(checksum_start - 1..checksum_start);
    let section_end = truncated.len() - CHECKSUM_LEN;
    let calibration_hash = *blake3::hash(&truncated[section_start..section_end]).as_bytes();
    truncated[48..80].copy_from_slice(&calibration_hash);
    reseal(&mut truncated);
    assert!(matches!(
        SessionReplayer::open(&truncated),
        Err(SessionFormatError::Truncated {
            what: "calibration record"
        })
    ));
}

// Regression: `(stamp, source_id, seq)` order, no arrival dependence

/// Three genuinely different arrival orders of one event multiset, and one
/// container image.
///
/// The permutations are chosen to break every plausible accidental
/// dependence, not merely to shuffle:
///
/// - **reversed** — the exact opposite of the natural order;
/// - **per-source batched** — every source's events grouped together, which
///   is what a per-socket receive thread with its own buffer would deliver
///   and is the realistic way arrival order diverges from stamp order;
/// - **odd-then-even** — an interleave that leaves neither the first nor the
///   last event where a stable sort would find it.
///
/// A test that replayed what it recorded in the order it recorded it would
/// prove none of this.
#[test]
fn arrival_order_does_not_reach_the_container() {
    let natural = fixture_events();

    let reversed: Vec<SessionEvent> = natural.iter().rev().cloned().collect();

    let mut batched: Vec<SessionEvent> = natural.clone();
    batched.sort_by_key(|e| match e {
        SessionEvent::Observation(o) => (o.source.get(), u64::MAX - o.seq),
        SessionEvent::Clock { source, .. } => (source.get(), 0),
        _ => unreachable!("fixture uses only the two frozen variants"),
    });

    let interleaved: Vec<SessionEvent> = natural
        .iter()
        .skip(1)
        .step_by(2)
        .chain(natural.iter().step_by(2))
        .cloned()
        .collect();

    // The arrival orders really are different — otherwise the assertions
    // below would be vacuous.
    let fingerprint =
        |events: &[SessionEvent]| stream_hash(events.iter()).expect("encodes").to_hex();
    let natural_fp = fingerprint(&natural);
    for (name, order) in [
        ("reversed", &reversed),
        ("batched", &batched),
        ("interleaved", &interleaved),
    ] {
        assert_ne!(
            fingerprint(order),
            natural_fp,
            "{name} must be a genuinely different arrival order"
        );
    }

    // …and every one of them produces the identical container image, so the
    // replayed stream is byte-identical a fortiori.
    let expected = record(&natural);
    for (name, order) in [
        ("reversed", &reversed),
        ("batched", &batched),
        ("interleaved", &interleaved),
    ] {
        assert_eq!(
            record(order),
            expected,
            "{name} changed the container image"
        );
        assert_eq!(
            stream_hash(replay(&record(order)).iter()).expect("encodes"),
            stream_hash(replay(&expected).iter()).expect("encodes"),
            "{name} changed the replayed stream"
        );
    }
    assert_eq!(
        stream_hash(replay(&expected).iter())
            .expect("encodes")
            .to_hex(),
        PINNED_STREAM_HASH
    );
}

/// The delivered order **is** `(stamp, source_id, seq)` — checked directly on
/// the replayed sequence, not inferred from the hash matching.
#[test]
fn replay_order_is_stamp_source_seq() {
    let container = record(&fixture_events());
    let replayed = replay(&container);

    let key = |event: &SessionEvent| match event {
        SessionEvent::Observation(o) => (o.stamp.as_nanos(), o.source.get(), o.seq, 1_u8),
        SessionEvent::Clock { source, model } => (model.updated.as_nanos(), source.get(), 0, 0_u8),
        _ => unreachable!("fixture uses only the two frozen variants"),
    };
    let keys: Vec<_> = replayed.iter().map(key).collect();
    let mut sorted = keys.clone();
    sorted.sort_unstable();
    assert_eq!(keys, sorted, "events are delivered in canonical order");

    // The fixture actually exercises ties and out-of-order arrival: several
    // events share a stamp, and the natural arrival order is not the
    // canonical one (otherwise the ordering assertion above would be free).
    let stamps: Vec<i64> = keys.iter().map(|k| k.0).collect();
    let mut unique = stamps.clone();
    unique.dedup();
    assert!(
        unique.len() < stamps.len(),
        "fixture must contain stamp ties for the tie-break rule to be tested"
    );
    let arrival: Vec<_> = fixture_events().iter().map(key).collect();
    assert_ne!(arrival, keys, "fixture arrival order is not already sorted");
}

/// Rejecting non-canonical record order prevents malformed containers from being silently repaired.
#[test]
fn non_canonical_container_is_refused() {
    // Two events at distinct stamps, written by a deliberately naive writer
    // that appends in arrival order. Built by swapping the two records of a
    // real two-event container and repairing the checksum.
    let events = vec![
        SessionEvent::Observation(Observation {
            source: SourceId::new(1),
            seq: 0,
            stamp: Timestamp::from_nanos(10),
            payload: Payload::Poses(Vec::new()),
        }),
        SessionEvent::Observation(Observation {
            source: SourceId::new(1),
            seq: 1,
            stamp: Timestamp::from_nanos(20),
            payload: Payload::Poses(Vec::new()),
        }),
    ];
    let container = record(&events);
    let body_len = container.len() - 32;
    // Both records are the same fixed size here (empty pose payload).
    let record_len = 25 + 1 + 4;
    let events_start = body_len - 2 * record_len;
    let mut broken = container.clone();
    broken[events_start..events_start + record_len]
        .copy_from_slice(&container[events_start + record_len..body_len]);
    broken[events_start + record_len..body_len]
        .copy_from_slice(&container[events_start..events_start + record_len]);
    let checksum = *blake3::hash(&broken[..body_len]).as_bytes();
    broken[body_len..].copy_from_slice(&checksum);

    assert!(
        matches!(
            SessionReplayer::open(&broken),
            Err(SessionFormatError::NonCanonicalOrder { index: 1 })
        ),
        "a non-canonical container must be refused, not re-sorted"
    );
}

// What is recorded, and what deliberately is not

/// Derived products are **recomputed** from the replayed raw evidence, never
/// read out of the container.
///
/// The proof has two halves. First, the container is searched for the bytes
/// of a derived answer that a session *could* have cached — the interpolated
/// pose and its σ at an instant strictly between two samples — and they are
/// absent. Second, that answer is reconstructed from the replay alone and
/// matches the one computed from the direct synthetic stream, bit for bit.
#[test]
fn derived_products_are_recomputed_not_recorded() {
    let container = record(&fixture_events());

    // The query instant sits between two mocap frames, so the answer exists
    // only as an interpolation — nothing recorded it.
    let query = Timestamp::from_nanos(1_034_000_000);

    let direct = pose_at(&fixture_events(), query).expect("direct buffer answers");
    let replayed = pose_at(&replay(&container), query).expect("replayed buffer answers");

    assert_eq!(
        replayed.pose.translation(),
        direct.pose.translation(),
        "the recomputed pose is bit-identical to the direct result"
    );
    assert_eq!(
        replayed.sigma_t.get().to_bits(),
        direct.sigma_t.get().to_bits()
    );
    assert_eq!(
        replayed.sigma_r.get().to_bits(),
        direct.sigma_r.get().to_bits()
    );
    assert!(replayed.interpolated, "the query is genuinely interpolated");

    // …and the derived answer's own bytes never appear in the container.
    for (what, bits) in [
        ("interpolated x", direct.pose.translation()[0].to_bits()),
        ("sigma_t", direct.sigma_t.get().to_bits()),
        ("sigma_r", direct.sigma_r.get().to_bits()),
    ] {
        let needle = bits.to_le_bytes();
        assert!(
            !container.windows(8).any(|w| w == needle),
            "{what} is a derived product and must not appear in the container"
        );
    }
}

/// Rebuilds a [`PoseBuffer`] from an event stream and answers `at(query)`.
///
/// - `max_speed = 2.0 m/s` — 4× the fixture's actual speed;
/// - `max_angular_rate = 3.0 rad/s` (≈ 0.5 rev/s) — the fixture rotates not
///   at all, and half a revolution per second bounds a slewing or
///   hand-carried body;
/// - `max_acceleration = 5.0 m/s²` (≈ 0.5 g) — the fixture accelerates not at
///   all; 0.5 g is several times what a tracked lab platform puts down
///   through its contact patch;
/// - `max_angular_acceleration = 10.0 rad/s²` — reaches the declared angular
///   rate in 0.3 s.
///
/// σ is monotone non-decreasing in all four, so over-declaring is the safe
/// direction (`PoseBuffer::with_motion_envelope`); every value here
/// over-declares against the fixture's own closed-form motion.
fn pose_at(events: &[SessionEvent], query: Timestamp) -> Result<auga_core::PoseSample, PoseError> {
    let positive = |v: f64| PositiveFinite::new(v).expect("positive and finite");
    let mut buffer = PoseBuffer::new().with_motion_envelope(
        positive(2.0),
        positive(3.0),
        positive(5.0),
        positive(10.0),
    );
    for event in events {
        if let SessionEvent::Observation(obs) = event
            && let Payload::Poses(samples) = &obs.payload
        {
            for sample in samples {
                if sample.body == BodyId::new(ROVER) {
                    buffer.ingest(*sample).expect("valid pose sample");
                }
            }
        }
    }
    buffer.at(BodyId::new(ROVER), query)
}

/// The clock model is recorded so that replay applies the identical mapping, and the
/// recorded clock-model parameters are preserved bit for bit.
#[test]
fn clock_models_round_trip_bit_for_bit() {
    let container = record(&fixture_events());
    let replayed = replay(&container);

    let recorded = match mocap_clock_event() {
        SessionEvent::Clock { source, model } => (source, model),
        _ => unreachable!(),
    };
    let played = replayed
        .iter()
        .find_map(|e| match e {
            SessionEvent::Clock { source, model } => Some((*source, *model)),
            _ => None,
        })
        .expect("the session records a clock model");

    assert_eq!(played.0, recorded.0);
    assert_eq!(played.1.offset, recorded.1.offset);
    assert_eq!(played.1.updated, recorded.1.updated);
    assert_eq!(played.1.drift_ppm.to_bits(), recorded.1.drift_ppm.to_bits());
    assert_eq!(
        played.1.confidence.get().to_bits(),
        recorded.1.confidence.get().to_bits()
    );

    // The estimator really did have something to fit: the recorded affine
    // intercept is not zero left over from an unestimated source.
    assert_ne!(
        recorded.1.offset,
        auga_core::Duration::ZERO,
        "the fixture's injected offset must reach the recorded model"
    );
}

/// Every payload kind the format defines survives the round trip exactly,
/// including the values a lossy codec would quietly normalise: NaN, negative
/// zero, infinity, an absent marker label and a partially valid mask.
#[test]
fn every_payload_kind_round_trips_exactly() {
    let container = record(&fixture_events());
    let replayed = replay(&container);

    let depth = replayed
        .iter()
        .find_map(|e| match e {
            SessionEvent::Observation(o) => match &o.payload {
                Payload::Depth(d) => Some(d),
                _ => None,
            },
            _ => None,
        })
        .expect("the fixture records a depth payload");
    let expected = match &scene_observations()[1] {
        SessionEvent::Observation(o) => match &o.payload {
            Payload::Depth(d) => d.clone(),
            _ => unreachable!(),
        },
        _ => unreachable!(),
    };
    let played: Vec<u32> = depth.depth().iter().map(|v| v.to_bits()).collect();
    let want: Vec<u32> = expected.depth().iter().map(|v| v.to_bits()).collect();
    assert_eq!(played, want, "NaN payload, −0.0 and ∞ survive verbatim");
    assert_eq!(depth.validity(), expected.validity());
    assert_eq!(depth.validity().count_valid(), 6);

    // The two-marker payload specifically: the fixture also carries two
    // single-marker records colliding with it on the entire ordering key
    // (see `full_key_collisions`), and those sort ahead of it.
    let markers = replayed
        .iter()
        .find_map(|e| match e {
            SessionEvent::Observation(o) => match &o.payload {
                Payload::Markers(m) if m.len() == 2 => Some(m.clone()),
                _ => None,
            },
            _ => None,
        })
        .expect("the fixture records markers");
    assert_eq!(markers[0].label, Some(17));
    assert_eq!(markers[1].label, None, "an absent label stays absent");

    let images = replayed
        .iter()
        .filter(|e| {
            matches!(
                e,
                SessionEvent::Observation(Observation {
                    payload: Payload::Image(_),
                    ..
                })
            )
        })
        .count();
    let illuminations = replayed
        .iter()
        .filter(|e| {
            matches!(
                e,
                SessionEvent::Observation(Observation {
                    payload: Payload::Illumination(_),
                    ..
                })
            )
        })
        .count();
    assert_eq!((images, illuminations), (1, 1));
}

// Integrity, refusal, and the honest statement of the cross-machine claim

/// Foreign input is identified by magic before the reader checks a session
/// checksum. Valid-magic corruption and short-input errors keep their order.
#[test]
fn magic_precedes_checksum_without_changing_other_validation() {
    let mut foreign = b"AUGACAP\0".to_vec();
    foreign.resize(96 + 32, 0);
    assert!(matches!(
        SessionReplayer::open(&foreign),
        Err(SessionFormatError::BadMagic)
    ));

    let packet = SyntheticNatNetSource::new(SourceId::new(1), Version::V4_1, 10_000_000, 0.0)
        .datagram(0, 0.0, &[])
        .expect("encode synthetic NatNet packet");
    assert!(matches!(
        SessionReplayer::open(&packet),
        Err(SessionFormatError::BadMagic)
    ));

    let container = record(&fixture_events());
    let mut bad_magic_without_checksum_repair = container.clone();
    bad_magic_without_checksum_repair[0] ^= 1;
    assert!(matches!(
        SessionReplayer::open(&bad_magic_without_checksum_repair),
        Err(SessionFormatError::BadMagic)
    ));

    let mut corrupt_valid_magic = container;
    corrupt_valid_magic[96] ^= 1;
    assert!(matches!(
        SessionReplayer::open(&corrupt_valid_magic),
        Err(SessionFormatError::ChecksumMismatch)
    ));

    assert!(matches!(
        SessionReplayer::open(b"AUGASES"),
        Err(SessionFormatError::Truncated { .. })
    ));
}

#[test]
fn corruption_and_truncation_are_refused() {
    let container = record(&fixture_events());

    let mut bad_magic = container.clone();
    bad_magic[0] = b'X';
    let mut fixed = bad_magic.clone();
    let body = fixed.len() - 32;
    let sum = *blake3::hash(&fixed[..body]).as_bytes();
    fixed[body..].copy_from_slice(&sum);
    assert!(matches!(
        SessionReplayer::open(&fixed),
        Err(SessionFormatError::BadMagic)
    ));

    let mut wrong_version = container.clone();
    wrong_version[8] = 99;
    let body = wrong_version.len() - 32;
    let sum = *blake3::hash(&wrong_version[..body]).as_bytes();
    wrong_version[body..].copy_from_slice(&sum);
    assert!(matches!(
        SessionReplayer::open(&wrong_version),
        Err(SessionFormatError::UnsupportedVersion { found: 99 })
    ));

    // A single flipped bit anywhere in the body — including in a field no
    // decoder would otherwise notice — fails the checksum.
    let mut flipped = container.clone();
    let midpoint = flipped.len() / 2;
    flipped[midpoint] ^= 0x01;
    assert!(matches!(
        SessionReplayer::open(&flipped),
        Err(SessionFormatError::ChecksumMismatch)
    ));

    for cut in [0, 1, 32, 95, container.len() - 1] {
        assert!(
            SessionReplayer::open(&container[..cut]).is_err(),
            "a container truncated to {cut} bytes must be refused"
        );
    }
}

/// An empty session is a real, well-formed session — not an error and not an
/// absence.
#[test]
fn empty_session_round_trips() {
    let container = record(&[]);
    let replayer = SessionReplayer::open(&container).expect("opens");
    assert_eq!(replayer.events().len(), 0);
    assert_eq!(replayer.format_version(), FORMAT_VERSION);
    assert_eq!(
        stream_hash(core::iter::empty()).expect("encodes"),
        stream_hash(replay(&container).iter()).expect("encodes")
    );
}

/// The recorder is **bounded**: it refuses past its declared capacity rather
/// than growing without limit, and reports the refusal.
#[test]
fn recorder_is_bounded_and_refuses_honestly() {
    let mut recorder =
        SessionRecorder::with_limits(fixture_header(), 2, usize::MAX).expect("header encodes");
    let event = SessionEvent::Observation(Observation {
        source: SourceId::new(1),
        seq: 0,
        stamp: Timestamp::ORIGIN,
        payload: Payload::Poses(Vec::new()),
    });
    assert!(recorder.record(&event).is_ok());
    assert!(recorder.record(&event).is_ok());
    match recorder.record(&event) {
        Err(SessionError::Storage(msg)) => assert!(msg.contains("full"), "{msg}"),
        other => panic!("expected a storage refusal, got {other:?}"),
    }

    let mut tiny =
        SessionRecorder::with_limits(fixture_header(), usize::MAX, 8).expect("header encodes");
    assert!(
        matches!(tiny.record(&event), Err(SessionError::Storage(_))),
        "the byte bound refuses too"
    );
}

/// The cross-machine claim, made honestly.
///
/// Repeated exports are checked for identical image bytes and hashes.
#[test]
fn cross_machine_claim_is_about_serialisation() {
    let container = record(&fixture_events());

    // 1. Fixed endianness and no `usize`: the header's declared sizes are
    //    exactly the little-endian bytes, whatever the host's byte order.
    assert_eq!(
        u32::from_le_bytes([container[8], container[9], container[10], container[11]]),
        FORMAT_VERSION
    );
    let event_count = u64::from_le_bytes(container[88..96].try_into().expect("8 bytes"));
    assert_eq!(event_count as usize, fixture_events().len());

    // 2. Purity: recording the same values twice gives the same bytes, and
    //    the hash is a function of those bytes alone.
    assert_eq!(record(&fixture_events()), container);
    assert_eq!(
        hex(blake3::hash(&container).as_bytes()),
        PINNED_CONTAINER_HASH
    );

    // 3. Float bit patterns, not decimal text: a value with no exact decimal
    //    form round-trips exactly, and its recorded bytes are its `to_bits`.
    //
    //    This is also where the codec's one piece of arithmetic is pinned.
    //    `Rotation::from_quaternion` normalises, and the first normalisation
    //    of `(1, 2, 3, 4)` is **not** its own fixed point — the components
    //    move by one ulp on a second pass. A recorder that stored the
    //    quaternion naively would therefore fail
    //    `encode(decode(bytes)) == bytes`, so the codec records a canonical
    //    representative instead.
    let once = rover_rotation().quaternion();
    assert_ne!(
        once,
        normalise(once),
        "the fixture deliberately contains a rotation whose own components \
         are NOT canonical — if this ever becomes true, the canonical-form \
         machinery stops being exercised"
    );

    // The calibration mount's rotation is recorded verbatim (no wire round
    // trip), so whatever the writer chose must be findable in the image as a
    // bit pattern — and it must be canonical, i.e. the reader's normalisation
    // is the identity on it. The replayed mount *is* the recorded value, so
    // no second guess at the writer's choice is needed and no loop over
    // normalisation passes appears here: `q ← normalise(q)` is not a
    // terminating construction (see `codec::canonical_quaternion`).
    let recorded = SessionReplayer::open(&container)
        .expect("opens")
        .header()
        .calibration[0]
        .body_from_sensor
        .rotation()
        .quaternion();
    assert_eq!(
        recorded,
        normalise(recorded),
        "the recorded mount rotation is canonical: reading it back is the \
         identity, not a renormalisation"
    );
    assert!(
        container
            .windows(8)
            .any(|w| w == recorded[0].to_bits().to_le_bytes()),
        "the recorded mount rotation appears as its IEEE-754 bit pattern"
    );
    let supplied = fixture_calibration()[0]
        .body_from_sensor
        .rotation()
        .quaternion();
    if recorded != supplied {
        assert!(
            !container
                .windows(8)
                .any(|w| w == supplied[0].to_bits().to_le_bytes()),
            "the non-canonical form is never what gets recorded"
        );
    }
}

/// One pass of the core's normalising quaternion constructor.
fn normalise([w, x, y, z]: [f64; 4]) -> [f64; 4] {
    Rotation::from_quaternion(w, x, y, z)
        .expect("finite, non-zero norm")
        .quaternion()
}

// Serialization regression cases

/// **Rotation canonicalization.** `record()` accepts *every* valid rotation, and every one of
/// them survives the replay round trip.
///
/// The committed fixture's three rotations all happened to converge, so thirteen green
/// tests saw nothing.
///
/// This sweep is deliberately much larger than the fixture and drawn from the
/// populations that fail: a bound-based mechanism cannot pass it.
#[test]
fn record_accepts_every_rotation_and_replays_it_unchanged() {
    // A fixed multiplier and seed: reproducible by construction, no RNG crate.

    let mut state = 0x2026_0807_1234_u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1_u64 << 53) as f64 * 2.0 - 1.0
    };

    let mut rotations = Vec::with_capacity(120_000);
    for _ in 0..60_000 {
        let axis = [next(), next(), next()];
        let angle = next() * core::f64::consts::PI;
        if let Ok(rotation) = Rotation::from_axis_angle(axis, angle) {
            rotations.push(rotation);
        }
        let raw = [next(), next(), next(), next()];
        if let Ok(rotation) = Rotation::from_quaternion(raw[0], raw[1], raw[2], raw[3]) {
            rotations.push(rotation);
        }
    }
    assert!(
        rotations.len() >= 100_000,
        "only {} rotations generated",
        rotations.len()
    );

    let mut recorder = SessionRecorder::new(fixture_header()).expect("header encodes");
    for (i, rotation) in rotations.iter().enumerate() {
        let event = SessionEvent::Observation(Observation {
            source: SourceId::new(MOCAP_SOURCE),
            seq: i as u64,
            stamp: Timestamp::from_nanos(i as i64),
            payload: Payload::Poses(vec![RigidBodySample {
                body: BodyId::new(ROVER),
                stamp: Timestamp::from_nanos(i as i64),
                pose: Pose::<Body, World>::from_parts(BodyId::new(ROVER), (), [0.0; 3], *rotation)
                    .expect("finite pose"),
                mean_marker_error: 0.0,
            }]),
        });
        recorder
            .record(&event)
            .unwrap_or_else(|e| panic!("rotation {i} of {:?} refused: {e}", rotation.quaternion()));
    }
    let container = recorder.finish().expect("container finishes");
    let replayed = replay(&container);
    assert_eq!(replayed.len(), rotations.len());

    // Every recorded rotation reads back as exactly the bits the container
    // holds, and re-recording the replay reproduces the image byte for byte.
    let mut moved = 0_usize;
    for (rotation, event) in rotations.iter().zip(replayed.iter()) {
        let SessionEvent::Observation(Observation {
            payload: Payload::Poses(samples),
            ..
        }) = event
        else {
            unreachable!("only pose observations were recorded")
        };
        let back = samples[0].pose.rotation().quaternion();
        assert_eq!(
            back,
            normalise(back),
            "a replayed rotation must be canonical, else a second recording \
             pass would move it"
        );
        if back != rotation.quaternion() {
            moved += 1;
        }
    }
    let mut again = SessionRecorder::new(fixture_header()).expect("header encodes");
    for event in &replayed {
        again.record(event).expect("a replayed event re-records");
    }
    assert_eq!(again.finish().expect("finishes"), container);

    // Non-vacuity: the sweep really does contain rotations whose own
    // components are noncanonical.
    assert!(
        moved > 0,
        "the sweep must contain rotations the writer had to move, or it \
         proves nothing"
    );
}

#[test]
fn record_accepts_every_rotation_from_the_real_synthetic_source() {
    let source = SyntheticNatNetSource::new(
        SourceId::new(MOCAP_SOURCE),
        Version::V4_1,
        CAMERA_CLOCK_HZ,
        INJECTED_OFFSET_SECS,
    );
    let mut recorder = SessionRecorder::new(fixture_header()).expect("header encodes");
    let mut recorded = 0_usize;
    let mut not_canonical = 0_usize;
    for i in 0..20_000_i32 {
        let t = 1.0 + f64::from(i) * FRAME_PERIOD_SECS;
        // A rotation that sweeps the whole sphere as the frame index rises,
        // so consecutive frames are genuinely different orientations.
        let angle = f64::from(i) * 0.000_617_2;
        let axis = [
            (f64::from(i % 977) - 488.0) / 977.0,
            (f64::from(i % 601) - 300.0) / 601.0,
            (f64::from(i % 389) - 194.0) / 389.0,
        ];
        let Ok(rotation) = Rotation::from_axis_angle(axis, angle) else {
            continue;
        };
        let pose = Pose::<Body, World>::from_parts(
            BodyId::new(ROVER),
            (),
            [0.5 * (t - 1.0), -0.25, 0.75],
            rotation,
        )
        .expect("finite pose");
        let datagram = source
            .datagram(1_000 + i, t, &[(BodyId::new(ROVER), Some(pose))])
            .expect("checked synthetic datagram");
        let observation = source.decode(&datagram).expect("synthetic bytes decode");
        if let Payload::Poses(samples) = &observation.payload {
            for sample in samples {
                let q = sample.pose.rotation().quaternion();
                if q != normalise(q) {
                    not_canonical += 1;
                }
            }
        }
        recorder
            .record(&SessionEvent::Observation(observation))
            .unwrap_or_else(|e| panic!("frame {i} refused: {e}"));
        recorded += 1;
    }
    assert!(recorded >= 20_000, "only {recorded} frames recorded");
    // Non-vacuity: the stream really does contain the rotations that were
    // refused by the bounded search.
    assert!(
        not_canonical > 0,
        "no frame in this stream carried a non-canonical rotation, so the \
         test proves nothing about the defect it exists for"
    );

    let container = recorder.finish().expect("container finishes");
    let replayed = replay(&container);
    let mut again = SessionRecorder::new(fixture_header()).expect("header encodes");
    for event in &replayed {
        again.record(event).expect("a replayed event re-records");
    }
    assert_eq!(
        again.finish().expect("finishes"),
        container,
        "the real synthetic-source stream is a fixed point of record → replay"
    );
}

/// **Calibration ordering.** The calibration hash is a property of the mounts' values,
/// not of the caller's `Vec` — *including* when two mounts share
/// `(sensor, body)` and differ only in transform or covariance.
///
/// Sorting on `(sensor, body)` alone is not a total order: two mounts sharing that key
/// kept their arrival order, so this exact pair produced two different calibration
/// sections and two
/// different hashes depending on arrival. The documented contract requires the
/// calibration hash to be stamped into every session; an arrival-dependent
/// hash is not one.
#[test]
fn calibration_hash_does_not_depend_on_the_callers_vec() {
    let mount = |x: f64, diagonal: f64| {
        let mut rows = [0.0_f64; 36];
        for i in 0..6 {
            rows[i * 6 + i] = diagonal;
        }
        SensorMount::new(
            SourceId::new(1),
            BodyId::new(2),
            Pose::<Sensor, Body>::from_parts(
                SourceId::new(1),
                BodyId::new(2),
                [x, 0.0, 0.0],
                Rotation::identity(),
            )
            .expect("finite pose"),
            Covariance6::from_row_major(rows).expect("valid"),
            CalibrationHash([4; 32]),
            MountProvenance::Calibrated {
                tool: BoundedText::new("test-calibration").expect("valid fixture text"),
                tool_version: BoundedText::new("1").expect("valid fixture text"),
            },
        )
        .expect("valid mount")
    };
    // Two mounts sharing the whole `(sensor, body)` key, differing only in
    // the transform; and a third sharing it and differing only in the
    // covariance — the case a key-only sort cannot separate at all.
    let a = mount(1.0, 1e-6);
    let b = mount(2.0, 1e-6);
    let c = mount(1.0, 4e-6);

    let bytes = |mounts: Vec<SensorMount>| {
        SessionHeader::new(ConfigHash::from_bytes([7; 32]), "[map]\n".to_owned())
            .with_calibration(mounts)
            .calibration_bytes()
            .expect("encodes calibration")
    };
    let hash = |mounts: Vec<SensorMount>| {
        SessionHeader::new(ConfigHash::from_bytes([7; 32]), "[map]\n".to_owned())
            .with_calibration(mounts)
            .calibration_hash()
            .expect("hashes calibration")
    };

    // Non-vacuity: the three mounts really are different records that really
    // do share the key a `(sensor, body)` sort would use.
    assert_eq!((a.sensor, a.body), (b.sensor, b.body));
    assert_eq!((a.sensor, a.body), (c.sensor, c.body));
    assert_ne!(bytes(vec![a.clone()]), bytes(vec![b.clone()]));
    assert_ne!(bytes(vec![a.clone()]), bytes(vec![c.clone()]));

    let expected = bytes(vec![a.clone(), b.clone(), c.clone()]);
    let expected_hash = hash(vec![a.clone(), b.clone(), c.clone()]);
    for order in [
        vec![a.clone(), c.clone(), b.clone()],
        vec![b.clone(), a.clone(), c.clone()],
        vec![b.clone(), c.clone(), a.clone()],
        vec![c.clone(), a.clone(), b.clone()],
        vec![c.clone(), b.clone(), a.clone()],
    ] {
        assert_eq!(bytes(order.clone()), expected, "calibration bytes moved");
        assert_eq!(hash(order), expected_hash, "calibration hash moved");
    }

    // …and the hash the container stamps is the same one.
    let mut recorder = SessionRecorder::new(
        SessionHeader::new(ConfigHash::from_bytes([7; 32]), "[map]\n".to_owned())
            .with_calibration(vec![c.clone(), b.clone(), a.clone()]),
    )
    .expect("header encodes");
    let event = SessionEvent::Observation(Observation {
        source: SourceId::new(1),
        seq: 0,
        stamp: Timestamp::ORIGIN,
        payload: Payload::Poses(Vec::new()),
    });
    recorder.record(&event).expect("records");
    let container = recorder.finish().expect("finishes");
    assert_eq!(
        SessionReplayer::open(&container)
            .expect("opens")
            .calibration_hash(),
        expected_hash
    );
}

/// Records that collide on the **entire** ordering key are
/// still ordered by their own bytes, so arrival cannot reach the container.
///
/// The `(stamp, source_id, seq, kind)` key cannot separate these three
/// records; only the full-encoding tie-break can. Dropping that tie-break
/// is detected by this test.
#[test]
fn full_key_collisions_are_ordered_by_their_encoding() {
    let mut colliding = vec![marker_observation()];
    colliding.extend(full_key_collisions());

    // Non-vacuity: same key for all three, and three genuinely different
    // records.
    let key = |event: &SessionEvent| match event {
        SessionEvent::Observation(o) => (o.stamp.as_nanos(), o.source.get(), o.seq),
        _ => unreachable!(),
    };
    assert_eq!(key(&colliding[0]), key(&colliding[1]));
    assert_eq!(key(&colliding[0]), key(&colliding[2]));
    for i in 0..3 {
        for j in (i + 1)..3 {
            assert_ne!(
                stream_hash([&colliding[i]]).expect("encodes"),
                stream_hash([&colliding[j]]).expect("encodes"),
                "records {i} and {j} must differ, or this test proves nothing"
            );
        }
    }

    // All six arrival orders produce one container image.
    let expected = record(&colliding);
    for permutation in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let order: Vec<SessionEvent> = permutation.iter().map(|i| colliding[*i].clone()).collect();
        assert_eq!(
            record(&order),
            expected,
            "arrival order {permutation:?} reached the container"
        );
    }

    // …and the replayed stream is one stream, which the reader accepts as
    // canonical rather than refusing.
    assert_eq!(replay(&expected).len(), 3);
}

/// `mean_marker_error` is recorded, not defaulted.
///
/// Compared against a value the *fixture* states, not against the codec's own
/// output: `replay_re_records_to_a_byte_identical_container` compares two
/// runs of the same codec, so a field the encoder never writes is invisible
/// to it.
#[test]
fn mean_marker_error_is_recorded_not_defaulted() {
    assert_ne!(
        DIAGNOSTIC_MEAN_MARKER_ERROR, 0.0,
        "a zero fixture value would make this test vacuous"
    );

    let replayed = replay(&record(&fixture_events()));
    let sample = replayed
        .iter()
        .find_map(|e| match e {
            SessionEvent::Observation(o) => match &o.payload {
                Payload::Poses(samples) => {
                    samples.iter().find(|s| s.mean_marker_error != 0.0).copied()
                }
                _ => None,
            },
            _ => None,
        })
        .expect("the fixture records a non-zero mean marker error");
    assert_eq!(
        sample.mean_marker_error.to_bits(),
        DIAGNOSTIC_MEAN_MARKER_ERROR.to_bits(),
        "the recorded residual is the fixture's value, bit for bit"
    );

    let synthetic_zero = mocap_observations().iter().all(|e| match e {
        SessionEvent::Observation(o) => match &o.payload {
            Payload::Poses(samples) => samples.iter().all(|s| s.mean_marker_error == 0.0),
            _ => true,
        },
        _ => true,
    });
    assert!(
        synthetic_zero,
        "the source is expected to emit a non-zero mean \
         marker error; if that changed, this test's rationale changed too"
    );
}

#[test]
fn finish_to_matches_in_memory_container_bytes() {
    let events = fixture_events();
    let mut in_memory = SessionRecorder::new(fixture_header()).expect("header");
    let mut streaming = SessionRecorder::new(fixture_header()).expect("header");
    for event in &events {
        in_memory.record(event).expect("record");
        streaming.record(event).expect("record");
    }
    let expected = in_memory.finish().expect("finish");
    let mut actual = Vec::new();
    streaming.finish_to(&mut actual).expect("streaming finish");
    assert!(
        actual == expected,
        "streaming output differs byte-for-byte from finish"
    );
}

#[test]
fn finish_to_matches_empty_session_bytes() {
    let expected = SessionRecorder::new(fixture_header())
        .expect("header")
        .finish()
        .expect("finish");
    let mut actual = Vec::new();
    SessionRecorder::new(fixture_header())
        .expect("header")
        .finish_to(&mut actual)
        .expect("streaming finish");
    assert_eq!(actual, expected);
}

#[test]
fn finish_to_preserves_mid_write_io_failure() {
    struct FailsAfter(usize);
    impl std::io::Write for FailsAfter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            if self.0 == 0 {
                return Err(std::io::Error::other("injected write failure"));
            }
            let written = bytes.len().min(self.0);
            self.0 -= written;
            Ok(written)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let mut recorder = SessionRecorder::new(fixture_header()).expect("header");
    recorder.record(&fixture_events()[0]).expect("record");
    assert!(matches!(
        recorder.finish_to(FailsAfter(HEADER_LEN + 4)),
        Err(SessionFinishError::Io(_))
    ));
}

/// A header declaring a huge event count over an empty event section is
/// refused by the input-derived bound (an empty section holds no 26-byte
/// record), before the event list is reserved. `open` has no fixed event
/// cap, so the limit reported is the input's, 0.
#[test]
fn reader_rejects_huge_declared_event_count_by_input_derived_bound() {
    let mut bytes = record(&[]);
    let count = u64::try_from(DEFAULT_MAX_EVENTS + 1).expect("test count fits u64");
    bytes[88..96].copy_from_slice(&count.to_le_bytes());
    let checksum_at = bytes.len() - 32;
    let checksum = *blake3::hash(&bytes[..checksum_at]).as_bytes();
    bytes[checksum_at..].copy_from_slice(&checksum);
    assert!(matches!(
        SessionReplayer::open(&bytes),
        Err(SessionFormatError::BudgetExceeded {
            what: "event count",
            actual,
            limit: 0,
        }) if actual == DEFAULT_MAX_EVENTS + 1
    ));
}

/// A session written at the recorder's byte limit
/// opens with `open`, although it decodes to more bytes than it encodes.
///
/// Expected values are counted by hand. One one-sample pose record is a
/// 25-byte prefix, a payload tag, a `u32` sample count and one 76-byte pose
/// sample: 25 + 1 + 4 + 76 = 106 bytes. A 65,536-byte limit admits
/// 65,536 / 106 = 618 of them (65,508 bytes); the 619th would make 65,614.
#[test]
fn session_at_the_recorders_byte_limit_opens_although_it_decodes_larger() {
    const BYTE_LIMIT: usize = 65_536;
    const RECORD_LEN: usize = 25 + 1 + 4 + 76;
    const ADMITTED: usize = 618;
    assert_eq!(BYTE_LIMIT / RECORD_LEN, ADMITTED);

    let header = SessionHeader::new(ConfigHash::from_bytes([5; 32]), String::new());
    let mut recorder =
        SessionRecorder::with_limits(header, DEFAULT_MAX_EVENTS, BYTE_LIMIT).expect("header");
    let mut recorded = Vec::new();
    let refusal = loop {
        let seq = u64::try_from(recorded.len()).expect("small count");
        let stamp = Timestamp::from_nanos(i64::try_from(seq).expect("small count") * 1_000);
        let event = SessionEvent::Observation(Observation {
            source: SourceId::new(MOCAP_SOURCE),
            seq,
            stamp,
            payload: Payload::Poses(vec![RigidBodySample {
                body: BodyId::new(ROVER),
                stamp,
                pose: rover_pose(1.0),
                mean_marker_error: 0.0,
            }]),
        });
        match recorder.record(&event) {
            Ok(()) => recorded.push(event),
            Err(refusal) => break refusal,
        }
    };
    assert_eq!(recorded.len(), ADMITTED);
    assert!(
        refusal.to_string().contains("event bytes"),
        "the byte limit, not the event limit, stopped the recorder: {refusal}"
    );

    // Non-vacuity: the decoded events and samples outweigh the encoded
    // event section, so a decoded cap equal to the encoded one would refuse.
    let decoded =
        ADMITTED * (core::mem::size_of::<SessionEvent>() + core::mem::size_of::<RigidBodySample>());
    assert!(
        decoded > BYTE_LIMIT,
        "{decoded} decoded bytes must exceed the {BYTE_LIMIT}-byte limit"
    );

    let bytes = recorder.finish().expect("finishes");
    let replayer = SessionReplayer::open(&bytes).expect("a recorder-written session opens");
    assert_eq!(replayer.events().len(), ADMITTED);
    assert_eq!(
        stream_hash(replayer.events()).expect("hashes"),
        stream_hash(&recorded).expect("hashes"),
        "the replayed stream is the recorded stream"
    );
}

#[test]
fn reader_rejects_event_count_not_justified_by_remaining_wire_bytes() {
    let mut bytes = record(&[]);
    bytes[88..96].copy_from_slice(&1_u64.to_le_bytes());
    let checksum_at = bytes.len() - 32;
    let checksum = *blake3::hash(&bytes[..checksum_at]).as_bytes();
    bytes[checksum_at..].copy_from_slice(&checksum);
    assert!(matches!(
        SessionReplayer::open(&bytes),
        Err(SessionFormatError::BudgetExceeded {
            what: "event count",
            actual: 1,
            limit: 0,
        })
    ));
}

#[test]
fn reader_accepts_event_count_at_minimum_wire_boundary() {
    let event = SessionEvent::Observation(Observation {
        source: SourceId::new(0),
        seq: 0,
        stamp: Timestamp::ORIGIN,
        payload: Payload::Illumination(auga_core::IlluminationSample::new()),
    });
    let bytes = record(&[event]);
    assert_eq!(bytes.len() - record(&[]).len(), 26);
    assert_eq!(
        SessionReplayer::open(&bytes)
            .expect("opens boundary")
            .events()
            .len(),
        1
    );
}

/// A minimal one-record observation: a 25-byte record prefix and a 1-byte
/// illumination payload tag, 26 bytes in all (counted by hand from the
/// event-section layout in the module documentation).
fn illumination_at(ns: i64) -> SessionEvent {
    SessionEvent::Observation(Observation {
        source: SourceId::new(0),
        seq: 0,
        stamp: Timestamp::from_nanos(ns),
        payload: Payload::Illumination(auga_core::IlluminationSample::new()),
    })
}

fn stamp_of(event: &SessionEvent) -> i64 {
    match event {
        SessionEvent::Observation(observation) => observation.stamp.as_nanos(),
        other => panic!("expected an observation, got {other:?}"),
    }
}

/// `len` and `is_empty` count accepted events exactly, and a refused event
/// is not counted.
#[test]
fn recorder_len_and_is_empty_count_accepted_events_only() {
    let header = SessionHeader::new(ConfigHash::from_bytes([1; 32]), String::new());
    let mut recorder = SessionRecorder::with_limits(header, 3, usize::MAX).expect("header encodes");
    assert_eq!(recorder.len(), 0);
    assert!(recorder.is_empty());

    recorder.record(&illumination_at(10)).expect("first event");
    assert_eq!(recorder.len(), 1);
    assert!(!recorder.is_empty());

    recorder.record(&illumination_at(20)).expect("second event");
    recorder.record(&illumination_at(30)).expect("third event");
    assert_eq!(recorder.len(), 3);

    assert!(
        recorder.record(&illumination_at(40)).is_err(),
        "the event bound is 3"
    );
    assert_eq!(recorder.len(), 3, "a refused event is not counted");
    assert!(!recorder.is_empty());
}

/// The byte bound admits an event that fills it **exactly**: two 26-byte
/// records under a 52-byte bound are both accepted, and a third is refused.
#[test]
fn recorder_byte_bound_admits_an_event_that_fills_it_exactly() {
    const RECORD_LEN: usize = 25 + 1;
    let header = SessionHeader::new(ConfigHash::from_bytes([1; 32]), String::new());
    let mut recorder =
        SessionRecorder::with_limits(header, usize::MAX, 2 * RECORD_LEN).expect("header encodes");
    recorder
        .record(&illumination_at(10))
        .expect("26 of 52 bytes");
    recorder
        .record(&illumination_at(20))
        .expect("52 of 52 bytes: exactly at the bound is within it");
    match recorder.record(&illumination_at(30)) {
        Err(SessionError::Storage(msg)) => {
            assert!(msg.contains("78 event bytes (limit 52)"), "{msg}");
        }
        other => panic!("expected the byte bound to refuse, got {other:?}"),
    }
    let bytes = recorder.finish().expect("finishes");
    assert_eq!(
        bytes.len(),
        96 + 2 * RECORD_LEN + 32,
        "header, two records, checksum"
    );
}

/// The two length checks before the checksum, at their exact boundaries:
/// eight bytes is a whole magic (so a foreign one is `BadMagic` and our own
/// is a truncated *header*), and 96 + 32 = 128 bytes is a whole header plus
/// checksum (so the smallest possible session opens and one byte less is a
/// truncated header, not a checksum failure).
#[test]
fn open_length_checks_are_exact_at_magic_and_header_boundaries() {
    assert_eq!(
        SessionReplayer::open(b"AUGASES").map(|_| ()),
        Err(SessionFormatError::Truncated {
            what: "session magic"
        })
    );
    assert_eq!(
        SessionReplayer::open(b"AUGACAP\0").map(|_| ()),
        Err(SessionFormatError::BadMagic),
        "eight bytes of foreign magic are a whole magic"
    );
    assert_eq!(
        SessionReplayer::open(&MAGIC).map(|_| ()),
        Err(SessionFormatError::Truncated {
            what: "session header"
        }),
        "eight bytes of our magic are a whole magic and nothing more"
    );

    // No config text, no calibration, no events: header and checksum only.
    let header = SessionHeader::new(ConfigHash::from_bytes([1; 32]), String::new());
    let minimal = SessionRecorder::new(header)
        .expect("header encodes")
        .finish()
        .expect("finishes");
    assert_eq!(minimal.len(), 96 + 32);
    let replayer = SessionReplayer::open(&minimal).expect("the smallest session opens");
    assert!(replayer.events().is_empty());
    assert!(replayer.header().calibration.is_empty());

    // One byte short of a header plus checksum, with valid magic: refused as
    // a truncated header before any checksum is computed.
    let mut short = MAGIC.to_vec();
    short.resize(96 + 32 - 1, 0);
    assert_eq!(
        SessionReplayer::open(&short).map(|_| ()),
        Err(SessionFormatError::Truncated {
            what: "session header"
        })
    );
}

/// Byte-identical calibration mounts are a legal header (the calibration is
/// a plain `Vec` with no duplicate rejection), so the reader must reopen what
/// the writer wrote: equal neighbours are canonical order, not a violation.
#[test]
fn duplicate_calibration_mounts_reopen() {
    let mount = fixture_calibration().remove(0);
    let header = SessionHeader::new(ConfigHash::from_bytes([1; 32]), String::new())
        .with_calibration(vec![mount.clone(), mount]);
    let bytes = SessionRecorder::new(header)
        .expect("header encodes")
        .finish()
        .expect("finishes");
    let replayer = SessionReplayer::open(&bytes).expect("a recorder-written session opens");
    assert_eq!(replayer.header().calibration.len(), 2);
}

/// The same event recorded twice is two byte-identical records, adjacent in
/// canonical order; the reader must reopen them rather than call equal
/// neighbours out of order.
#[test]
fn duplicate_events_reopen() {
    let header = SessionHeader::new(ConfigHash::from_bytes([1; 32]), String::new());
    let mut recorder = SessionRecorder::new(header).expect("header encodes");
    recorder.record(&illumination_at(10)).expect("records");
    recorder.record(&illumination_at(10)).expect("records");
    let bytes = recorder.finish().expect("finishes");
    let replayer = SessionReplayer::open(&bytes).expect("a recorder-written session opens");
    assert_eq!(replayer.events().len(), 2);
}

/// A recorded hash that is not the BLAKE3 of the recorded text is reported
/// as such; the matching hash is reported as matching.
#[test]
fn config_hash_check_reports_a_hash_that_does_not_describe_the_text() {
    let text = "[map]\nvoxel_m = 0.05\n";
    let open_with = |hash: ConfigHash| {
        let bytes = SessionRecorder::new(SessionHeader::new(hash, text.to_owned()))
            .expect("header encodes")
            .finish()
            .expect("finishes");
        SessionReplayer::open(&bytes).expect("opens")
    };
    let matching = ConfigHash::from_bytes(*blake3::hash(text.as_bytes()).as_bytes());
    assert!(open_with(matching).config_hash_matches_config());
    assert!(!open_with(ConfigHash::from_bytes([7; 32])).config_hash_matches_config());
}

/// `remaining` is the not-yet-replayed suffix of the canonical stream.
#[test]
fn remaining_is_the_unreplayed_suffix() {
    let header = SessionHeader::new(ConfigHash::from_bytes([1; 32]), String::new());
    let mut recorder = SessionRecorder::new(header).expect("header encodes");
    for ns in [30, 10, 20] {
        recorder.record(&illumination_at(ns)).expect("records");
    }
    let bytes = recorder.finish().expect("finishes");
    let mut replayer = SessionReplayer::open(&bytes).expect("opens");

    let stamps = |events: &[SessionEvent]| events.iter().map(stamp_of).collect::<Vec<_>>();
    assert_eq!(stamps(replayer.remaining()), [10, 20, 30]);
    assert_eq!(replayer.next().map(|e| stamp_of(&e)), Some(10));
    assert_eq!(stamps(replayer.remaining()), [20, 30]);
    assert_eq!(replayer.next().map(|e| stamp_of(&e)), Some(20));
    assert_eq!(replayer.next().map(|e| stamp_of(&e)), Some(30));
    assert!(replayer.remaining().is_empty());
    assert!(replayer.next().is_none());
    assert_eq!(
        stamps(replayer.events()),
        [10, 20, 30],
        "events() is not consumed"
    );
}
