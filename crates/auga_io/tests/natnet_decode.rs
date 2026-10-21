//! External acceptance tests for the NatNet decoder's Motive-to-World mapping.

use auga_core::{Payload, SourceId};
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

fn assert_vector_close(actual: [f64; 3], expected: [f64; 3]) {
    for axis in 0..3 {
        assert!(
            (actual[axis] - expected[axis]).abs() < 1e-6,
            "axis {axis}: {actual:?} != {expected:?}"
        );
    }
}
