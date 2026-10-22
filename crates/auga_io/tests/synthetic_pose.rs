//! This exercises the *whole* pose path — the same decode the live NatNet
//! source uses — not a shortcut: poses go out as bytes and come back as
//! `RigidBodySample`s. Both the schedule
//! and the emitted byte stream are pinned by a digest.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "tests may panic on violated preconditions"
)]

use auga_bench::analytic::{CircleTrajectory, SyntheticPoseSession};
use auga_core::{
    Body, BodyId, Duration, Payload, Pose, PoseBuffer, PoseError, PoseSource, Rotation, Timestamp,
    World,
};
use auga_io::SyntheticNatNetSource;
use auga_io::mocap::NatNetDecoder;
use natnet::Version;

const OFFSET_MS: i64 = 5;
const DT_MS: i64 = 10;
const N_FRAMES: usize = 20;
const DROPOUT: core::ops::Range<usize> = 8..12;

// Determinism pins (filled from the first green run; a change to the
// trajectory, scheduling or wire encoding moves them — LOUDLY).
const PINNED_SCHEDULE_DIGEST: u64 = 16_596_717_001_735_813_524;
const PINNED_STREAM_DIGEST: u64 = 11_845_099_769_600_214_237;

fn trajectory() -> CircleTrajectory {
    // Radius 1 m, 2 rad/s, spherical hull 0.2 m — a genuinely curved path.
    CircleTrajectory::new(BodyId::new(3), [0.0, 0.0, 0.5], 1.0, 2.0, 0.0, 0.2).unwrap()
}

fn session() -> SyntheticPoseSession {
    SyntheticPoseSession::from_circle(
        &trajectory(),
        Timestamp::ORIGIN,
        Duration::from_millis(DT_MS),
        N_FRAMES,
        DROPOUT,
        Duration::from_millis(OFFSET_MS),
    )
    .unwrap()
}

/// Emit every scheduled frame to bytes, decode them back, and ingest into a
/// buffer. Returns the buffer and an FNV-1a digest over the concatenated wire
/// bytes (the stream determinism pin).
fn ingest_session(sess: &SyntheticPoseSession) -> (PoseBuffer, u64) {
    let src = SyntheticNatNetSource::new(
        auga_core::SourceId::new(1),
        Version::V4_1,
        1_000_000,
        sess.clock_offset().as_secs_f64(),
    );
    let mut buf = PoseBuffer::new(); // default 20 ms max_extrapolation
    let mut stream = Fnv::new();
    for f in sess.frames() {
        let dg = src
            .datagram(f.frame_number, f.true_time.as_secs_f64(), &f.bodies)
            .expect("checked synthetic datagram");
        stream.write_bytes(&dg);
        let obs = src.decode(&dg).expect("emitted bytes decode");
        if let Payload::Poses(poses) = obs.payload {
            for s in poses {
                buf.ingest(s).expect("valid pose sample");
            }
        }
    }
    (buf, stream.finish())
}

#[test]
fn decoded_stream_pins_are_stable() {
    let sess = session();
    assert_eq!(
        sess.digest(),
        PINNED_SCHEDULE_DIGEST,
        "schedule digest moved"
    );
    let (_buf, stream_digest) = ingest_session(&sess);
    assert_eq!(
        stream_digest, PINNED_STREAM_DIGEST,
        "wire-stream digest moved"
    );
    // Same inputs, same bytes.
    let (_buf2, again) = ingest_session(&sess);
    assert_eq!(stream_digest, again, "emission is deterministic");
}

#[test]
fn exact_sample_instants_recover_the_closed_form_pose() {
    let sess = session();
    let (buf, _) = ingest_session(&sess);
    let traj = trajectory();

    // Frame 5 is tracked; its decoded stamp is true_time + offset.
    let true_time = Timestamp::from_nanos(5 * DT_MS * 1_000_000);
    let query = true_time + Duration::from_millis(OFFSET_MS);
    let ans = buf
        .at(BodyId::new(3), query)
        .expect("tracked instant answered");

    // Ground truth on the TRUE timeline (the offset is a clock artefact).
    let truth = traj.pose_at(true_time).unwrap();
    let d = dist(ans.pose.translation(), truth.translation());
    let rotation_err = ans
        .pose
        .rotation()
        .then(&truth.rotation().inverse())
        .angle();
    assert!(
        d < 1e-5,
        "decoded sample within f32 wire precision, got {d:e} m"
    );
    assert!(
        rotation_err < 1e-5,
        "exact-sample rotation error {rotation_err:e} rad"
    );
    assert!(ans.sigma_t.get() > 0.0 && ans.sigma_r.get() > 0.0);
}

#[test]
fn interior_query_interpolates_close_to_truth() {
    let sess = session();
    let (buf, _) = ingest_session(&sess);
    let traj = trajectory();

    // Samples sit at 5, 15, 25… ms buffer time (true·10 ms + 5 ms offset);
    // 20 ms falls strictly between the i=1 and i=2 samples.
    let query = Timestamp::from_nanos(20 * 1_000_000); // 20 ms buffer time
    let ans = buf.at(BodyId::new(3), query).expect("interior answered");
    assert!(ans.interpolated);

    let true_instant = query - Duration::from_millis(OFFSET_MS); // 15 ms true
    let truth = traj.pose_at(true_instant).unwrap();
    let err = dist(ans.pose.translation(), truth.translation());
    let rotation_err = ans
        .pose
        .rotation()
        .then(&truth.rotation().inverse())
        .angle();
    // A 10 ms interval on this circle → sub-mm interpolation error; the
    // reported σ must still bound it (the folded-curvature guarantee).
    assert!(err < 5e-4, "interior interpolation error {err:e} m");
    // The trajectory's yaw changes linearly, so SLERP is exact; 10 µrad
    // allows for f32 quaternion quantization in the NatNet wire samples.
    assert!(
        rotation_err < 1e-5,
        "interior interpolation rotation error {rotation_err:e} rad"
    );
    assert!(
        ans.sigma_t.get() >= err,
        "σ_t {:e} must bound interpolation error {err:e}",
        ans.sigma_t.get(),
    );
}

#[test]
fn a_query_inside_the_dropout_is_a_gap() {
    let sess = session();
    let (buf, _) = ingest_session(&sess);
    // Dropout frames 8..12 (true 80..110 ms) → tracked stamps jump 75 ms →
    // 125 ms (buffer time, incl. 5 ms offset): a 50 ms gap > 20 ms bound.
    let inside = Timestamp::from_nanos(105 * 1_000_000);
    assert_eq!(
        buf.at(BodyId::new(3), inside).expect_err("inside dropout"),
        PoseError::Gap,
    );
    // A normal 10 ms interval outside the dropout still interpolates (30 ms
    // buffer time lies between the 25 ms and 35 ms samples).
    let normal = Timestamp::from_nanos(30 * 1_000_000);
    assert!(buf.at(BodyId::new(3), normal).unwrap().interpolated);
}

#[test]
fn nonfinite_tracked_wire_position_leaves_a_gap() {
    let source = SyntheticNatNetSource::new(auga_core::SourceId::new(1), Version::V4_1, 0, 0.0);
    let finite =
        Pose::<Body, World>::from_parts(BodyId::new(3), (), [1.0, 2.0, 3.0], Rotation::identity())
            .expect("finite pose");
    let bytes = source
        .datagram(1, 0.0, &[(BodyId::new(3), Some(finite))])
        .expect("finite wire frame");
    let decoder = NatNetDecoder::new(auga_core::SourceId::new(1), Version::V4_1);
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut frame = decoder.parse_frame(&bytes).expect("parse finite frame");
        frame.rigid_bodies[0].position[0] = value;
        let malformed = frame
            .to_datagram(Version::V4_1)
            .expect("encode malformed frame");
        let observation = source
            .decode(&malformed)
            .expect("invalid position leaves a gap");
        let auga_core::Payload::Poses(poses) = observation.payload else {
            panic!("pose payload");
        };
        assert!(poses.is_empty());
        let decoded = decoder
            .decode_frame_with_stats(&malformed)
            .expect("frame continues");
        assert_eq!(decoded.dropped_non_finite_translations, 1);
    }
}

#[test]
fn direct_natnet_decoder_rejects_invalid_timestamps_and_negative_frame_ids() {
    let source = SyntheticNatNetSource::new(auga_core::SourceId::new(1), Version::V4_1, 0, 0.0);
    let finite =
        Pose::<Body, World>::from_parts(BodyId::new(3), (), [1.0, 2.0, 3.0], Rotation::identity())
            .expect("finite pose");
    let bytes = source
        .datagram(1, 1.25, &[(BodyId::new(3), Some(finite))])
        .expect("finite wire frame");
    let decoder = NatNetDecoder::new(auga_core::SourceId::new(1), Version::V4_1);
    assert_eq!(decoder.decode_frame(&bytes).expect("valid decode").seq, 1);
    assert!(decoder.decode_markers(&bytes).is_ok());

    for seconds in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MAX,
        -f64::MAX,
    ] {
        let mut frame = decoder.parse_frame(&bytes).expect("parse finite frame");
        frame.timing.timestamp = seconds;
        let malformed = frame
            .to_datagram(Version::V4_1)
            .expect("encode timestamp trigger");
        assert!(
            decoder.decode_frame(&malformed).is_err(),
            "timestamp {seconds}"
        );
        assert!(
            decoder.decode_markers(&malformed).is_err(),
            "timestamp {seconds}"
        );
    }

    for seconds in [1.0e10_f64, -1.0e10_f64] {
        assert!((seconds * 1.0e9).is_finite());
        let mut frame = decoder.parse_frame(&bytes).expect("parse finite frame");
        frame.timing.timestamp = seconds;
        let malformed = frame
            .to_datagram(Version::V4_1)
            .expect("encode finite out-of-range timestamp");
        assert!(
            decoder.decode_frame(&malformed).is_err(),
            "timestamp {seconds}"
        );
        assert!(
            decoder.decode_markers(&malformed).is_err(),
            "timestamp {seconds}"
        );
    }

    let mut negative_time = decoder.parse_frame(&bytes).expect("parse finite frame");
    negative_time.timing.timestamp = -1.25;
    let negative_time = negative_time
        .to_datagram(Version::V4_1)
        .expect("encode representable negative timestamp");
    assert_eq!(
        decoder
            .decode_frame(&negative_time)
            .expect("valid negative decode")
            .stamp
            .as_nanos(),
        -1_250_000_000
    );
    assert_eq!(
        decoder
            .decode_markers(&negative_time)
            .expect("valid negative marker decode")
            .stamp
            .as_nanos(),
        -1_250_000_000
    );

    let mut frame = decoder.parse_frame(&bytes).expect("parse finite frame");
    frame.frame_number = -1;
    let malformed = frame
        .to_datagram(Version::V4_1)
        .expect("encode negative frame id");
    assert!(decoder.decode_frame(&malformed).is_err());
    assert!(decoder.decode_markers(&malformed).is_err());
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// FNV-1a 64-bit over the emitted wire bytes.
struct Fnv(u64);
impl Fnv {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    fn finish(&self) -> u64 {
        self.0
    }
}
