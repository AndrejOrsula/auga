//! External acceptance tests for the NatNet decoder's Motive-to-World mapping.

use auga_core::{Payload, SourceError, SourceId};
use auga_io::mocap::NatNetDecoder;
use natnet::{MarkerSet, PlannedBody, SyntheticServer, Version};

const SOURCE: u32 = 17;

fn server() -> SyntheticServer {
    SyntheticServer::new(Version::V4_1, 0)
}

#[test]
fn tracked_pose_uses_hand_computed_world_translation_and_rotation() {
    let server = server();
    // Motive translation (1, 2, 3) maps to World (1, -3, 2).
    // The Motive +90° Z quaternion, composed after the +90° X frame change,
    // maps local X→World +Z, Y→World -X, and Z→World -Y.
    let body = PlannedBody::tracked(
        23,
        [1.0, 2.0, 3.0],
        [
            0.0,
            0.0,
            core::f32::consts::FRAC_1_SQRT_2,
            core::f32::consts::FRAC_1_SQRT_2,
        ],
    );
    let bytes = server
        .datagram(41, 1.25, &[body])
        .expect("encode NatNet frame");
    let observation = NatNetDecoder::new(SourceId::new(SOURCE), Version::V4_1)
        .decode_frame(&bytes)
        .expect("decode NatNet frame");

    assert_eq!(observation.source, SourceId::new(SOURCE));
    assert_eq!(observation.seq, 41);
    assert_eq!(observation.stamp.as_nanos(), 1_250_000_000);
    let Payload::Poses(poses) = observation.payload else {
        panic!("expected pose payload");
    };
    assert_eq!(poses.len(), 1);
    assert_eq!(poses[0].body.get(), 23);
    assert_eq!(poses[0].stamp.as_nanos(), 1_250_000_000);
    assert_eq!(poses[0].pose.translation(), [1.0, -3.0, 2.0]);
    let rotation = poses[0].pose.rotation();
    assert_vector_close(rotation.rotate_vector([1.0, 0.0, 0.0]), [0.0, 0.0, 1.0]);
    assert_vector_close(rotation.rotate_vector([0.0, 1.0, 0.0]), [-1.0, 0.0, 0.0]);
    assert_vector_close(rotation.rotate_vector([0.0, 0.0, 1.0]), [0.0, -1.0, 0.0]);
}

#[test]
fn marker_positions_are_reexpressed_in_world_coordinates() {
    let server = server();
    let mut frame = server.frame(9, 0.5, &[]);
    frame.marker_sets = vec![
        MarkerSet {
            name: "wand".to_owned(),
            markers: vec![[0.5, -1.0, 2.0], [0.25, 0.125, -0.5]],
        },
        MarkerSet {
            name: "rig".to_owned(),
            markers: vec![[-2.0, 3.0, 4.0]],
        },
    ];
    let bytes = frame
        .to_datagram(Version::V4_1)
        .expect("encode NatNet frame");
    let observation = NatNetDecoder::new(SourceId::new(SOURCE), Version::V4_1)
        .decode_markers(&bytes)
        .expect("decode NatNet markers");

    assert_eq!(observation.stamp.as_nanos(), 500_000_000);
    let Payload::Markers(markers) = observation.payload else {
        panic!("expected marker payload");
    };
    assert_eq!(markers.len(), 3);
    assert_eq!(markers[0].position, [0.5, -2.0, -1.0]);
    assert_eq!(markers[1].position, [0.25, 0.5, 0.125]);
    assert_eq!(markers[2].position, [-2.0, -4.0, 3.0]);
    assert!(markers.iter().all(|marker| marker.label.is_none()));
}

#[test]
fn untracked_body_is_omitted_while_tracked_body_keeps_id_and_stamp() {
    let server = server();
    let bodies = [
        PlannedBody::tracked(31, [4.0, 5.0, 6.0], [0.0, 0.0, 0.0, 1.0]),
        PlannedBody::dropout(32),
    ];
    let bytes = server
        .datagram(77, 2.75, &bodies)
        .expect("encode NatNet frame");
    let observation = NatNetDecoder::new(SourceId::new(SOURCE), Version::V4_1)
        .decode_frame(&bytes)
        .expect("decode NatNet frame");

    assert_eq!(observation.seq, 77);
    assert_eq!(observation.stamp.as_nanos(), 2_750_000_000);
    let Payload::Poses(poses) = observation.payload else {
        panic!("expected pose payload");
    };
    assert_eq!(poses.len(), 1, "invalid body must leave a gap");
    assert_eq!(poses[0].body.get(), 31);
    assert_eq!(poses[0].stamp.as_nanos(), 2_750_000_000);
    assert_eq!(poses[0].pose.translation(), [4.0, -6.0, 5.0]);
}

#[test]
fn decode_frame_with_stats_drops_negative_ids_before_validating_their_data() {
    let server = server();
    // Each negative-ID body carries data that would fail the frame if it
    // were validated: a degenerate (zero) orientation, a non-finite position,
    // a negative residual.
    let degenerate = PlannedBody::tracked(-1, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]);
    let non_finite = PlannedBody::tracked(-2, [f32::NAN, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]);
    let negative_residual = PlannedBody {
        mean_marker_error: -1.0,
        ..PlannedBody::tracked(-3, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
    };
    let valid = PlannedBody::tracked(5, [1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 1.0]);
    let bytes = server
        .datagram(12, 2.5, &[degenerate, valid, non_finite, negative_residual])
        .expect("encode NatNet frame");
    let decoder = NatNetDecoder::new(SourceId::new(SOURCE), Version::V4_1);
    let decoded = decoder
        .decode_frame_with_stats(&bytes)
        .expect("negative-ID bodies never fail the frame");

    assert_eq!(decoded.dropped_body_ids, 3);
    assert_eq!(decoded.observation.source, SourceId::new(SOURCE));
    assert_eq!(decoded.observation.seq, 12);
    assert_eq!(decoded.observation.stamp.as_nanos(), 2_500_000_000);
    let Payload::Poses(poses) = &decoded.observation.payload else {
        panic!("expected pose payload");
    };
    assert_eq!(poses.len(), 1, "only the non-negative body survives");
    assert_eq!(poses[0].body.get(), 5);
    // Motive (1, 2, 3) maps to World (1, -3, 2).
    assert_eq!(poses[0].pose.translation(), [1.0, -3.0, 2.0]);

    // The plain helper decodes the same observation without the count.
    let plain = decoder.decode_frame(&bytes).expect("same frame decodes");
    assert_eq!(plain.seq, decoded.observation.seq);
    assert_eq!(plain.stamp, decoded.observation.stamp);
    let Payload::Poses(plain_poses) = plain.payload else {
        panic!("expected pose payload");
    };
    assert_eq!(plain_poses.len(), 1);
    assert_eq!(plain_poses[0].body.get(), 5);

    // The same malformed data on a non-negative ID still fails decoding.
    let refused = server
        .datagram(
            13,
            2.5,
            &[PlannedBody::tracked(
                6,
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            )],
        )
        .expect("encode NatNet frame");
    assert!(matches!(
        decoder.decode_frame_with_stats(&refused),
        Err(SourceError::Decode(_))
    ));
}

#[test]
fn non_finite_translations_drop_only_that_body_and_count_each_frame() {
    let server = server();
    let decoder = NatNetDecoder::new(SourceId::new(SOURCE), Version::V4_1);
    for axis in 0..3 {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut position = [1.0, 2.0, 3.0];
            position[axis] = value;
            let invalid = PlannedBody::tracked(7, position, [0.0, 0.0, 0.0, 1.0]);
            let valid = PlannedBody::tracked(9, [4.0, 5.0, 6.0], [0.0, 0.0, 0.0, 1.0]);
            let bytes = server
                .datagram(12, 2.5, &[invalid, valid, PlannedBody::dropout(11)])
                .expect("wire frame");
            let mut frame = decoder.parse_frame(&bytes).expect("frame parses");
            assert!(matches!(
                auga_io::mocap::world_pose_from_rigid_body(
                    &frame.rigid_bodies[0],
                    auga_core::BodyId::new(7)
                ),
                Err(SourceError::Decode(_))
            ));
            // Like an untracked body, an invalid translation is omitted before
            // its other data can fail the frame.
            frame.rigid_bodies[0].mean_marker_error = f32::NAN;
            frame.rigid_bodies[0].orientation = [0.0; 4];
            let parsed = decoder
                .decode_parsed_frame_with_stats(&frame, auga_core::Timestamp::from_nanos(123))
                .expect("parsed frame continues");
            assert_eq!(parsed.dropped_non_finite_translations, 1);
            assert_eq!(parsed.observation.stamp.as_nanos(), 123);
            let decoded = decoder
                .decode_frame_with_stats(&bytes)
                .expect("wire frame continues");
            assert_eq!(decoded.dropped_non_finite_translations, 1);
            assert_eq!(decoded.dropped_body_ids, 0);
            assert_eq!(decoded.observation.seq, 12);
            let Payload::Poses(poses) = decoded.observation.payload else {
                panic!("poses payload");
            };
            assert_eq!(poses.len(), 1);
            assert_eq!(poses[0].body.get(), 9);
            assert_eq!(poses[0].pose.translation(), [4.0, -6.0, 5.0]);
            assert_eq!(poses[0].stamp.as_nanos(), 2_500_000_000);
        }
    }
    let valid = PlannedBody::tracked(7, [1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 1.0]);
    let bytes = server.datagram(13, 2.6, &[valid]).expect("next frame");
    let next = decoder
        .decode_frame_with_stats(&bytes)
        .expect("next frame continues");
    assert_eq!(next.dropped_non_finite_translations, 0);
    let Payload::Poses(poses) = next.observation.payload else {
        panic!("poses payload");
    };
    assert_eq!(poses.len(), 1);
    assert_eq!(poses[0].body.get(), 7);
}

fn assert_vector_close(actual: [f64; 3], expected: [f64; 3]) {
    for axis in 0..3 {
        assert!(
            (actual[axis] - expected[axis]).abs() < 1e-6,
            "axis {axis}: {actual:?} != {expected:?}"
        );
    }
}
