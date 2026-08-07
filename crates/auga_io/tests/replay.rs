//! Synthetic NatNet replay regressions for the public decoder.
//!
//! Every packet is encoded from typed synthetic protocol values. The tests
//! exercise frame, SERVERINFO and MODELDEF decoding without lab captures.

use auga_core::{Payload, SourceId};
use auga_io::NatNetDecoder;
use natnet::modeldef::{TYPE_CAMERA, TYPE_MARKER_SET, TYPE_RIGID_BODY};
use natnet::{
    CameraDef, ConnectionInfo, DataSet, Decoder, MarkerSet, MarkerSetDef, Message, ModelDef,
    PlannedBody, RigidBodyDef, ServerInfo, SyntheticServer, Version,
};

fn synthetic_frames() -> Vec<Vec<u8>> {
    let version = Version::V4_1;
    let server = SyntheticServer::new(version, 10_000_000);
    (0..25)
        .map(|frame_number| {
            let mut frame = server.frame(
                frame_number,
                frame_number as f64 / 120.0,
                &[PlannedBody::dropout(17)],
            );
            frame.marker_sets = vec![
                MarkerSet {
                    name: "SYNTHETIC wand".to_owned(),
                    markers: vec![[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0]],
                },
                MarkerSet {
                    name: "SYNTHETIC all".to_owned(),
                    markers: vec![[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0]],
                },
            ];
            frame
                .to_datagram(version)
                .expect("encode synthetic NatNet frame")
        })
        .collect()
}

#[test]
fn synthetic_frames_decode_with_continuity_and_marker_sets() {
    let packets = synthetic_frames();
    assert_eq!(
        packets,
        synthetic_frames(),
        "synthetic packets must be deterministic"
    );
    assert_eq!(packets.len(), 25);

    let decoder = Decoder::new(Version::V4_1).expect("supported NatNet layout");
    let mut previous = None;
    for (index, packet) in packets.iter().enumerate() {
        assert_eq!(&packet[..2], &7u16.to_le_bytes(), "frame message id");
        let declared = usize::from(u16::from_le_bytes([packet[2], packet[3]]));
        assert_eq!(declared + 4, packet.len(), "declared payload size");
        let parsed = decoder
            .parse(packet)
            .expect("strictly parse synthetic frame");
        let Message::FrameOfData(frame) = parsed.message() else {
            panic!("expected FrameOfData");
        };
        assert_eq!(frame.frame_number, index as i32);
        if let Some(previous) = previous {
            assert_eq!(frame.frame_number, previous + 1);
        }
        previous = Some(frame.frame_number);
        assert_eq!(frame.rigid_bodies.len(), 1);
        assert_eq!(frame.rigid_bodies[0].id, 17);
        assert!(!frame.rigid_bodies[0].tracking_valid());
        let names: Vec<_> = frame
            .marker_sets
            .iter()
            .map(|set| set.name.as_str())
            .collect();
        assert_eq!(names, ["SYNTHETIC wand", "SYNTHETIC all"]);
    }
    assert_eq!(previous, Some(24));
}

#[test]
fn synthetic_untracked_body_is_a_gap_and_markers_remain_diagnostic() {
    let packets = synthetic_frames();
    let adapter = NatNetDecoder::new(SourceId::new(1), Version::V4_1);
    for packet in &packets {
        match adapter
            .decode_frame(packet)
            .expect("decode synthetic frame")
            .payload
        {
            Payload::Poses(poses) => assert!(poses.is_empty(), "dropout must remain a gap"),
            other => panic!("expected Poses payload, got {other:?}"),
        }
    }
    match adapter
        .decode_markers(&packets[0])
        .expect("decode synthetic markers")
        .payload
    {
        Payload::Markers(markers) => assert_eq!(markers.len(), 6),
        other => panic!("expected Markers payload, got {other:?}"),
    }
}

#[test]
fn synthetic_serverinfo_keeps_nul_terminated_name_and_protocol_fields() {
    let info = ServerInfo {
        application_name: "SYNTHETIC fixture server".to_owned(),
        server_version: Version::new(9, 9, 9, 9),
        protocol_version: Version::V4_1,
        high_res_clock_frequency: 10_000_000,
        connection: ConnectionInfo {
            data_port: 0,
            multicast: false,
            multicast_group: [0; 4],
        },
    };
    let mut packet = info.to_datagram().expect("encode synthetic SERVERINFO");
    let terminator = 4 + info.application_name.len();
    packet[terminator + 1] = b'X'; // Stale bytes after NUL are ignored.

    let decoded = Decoder::new(Version::V4_1)
        .expect("supported NatNet layout")
        .parse(&packet)
        .expect("parse synthetic SERVERINFO");
    let Message::ServerInfo(info) = decoded.message() else {
        panic!("expected SERVERINFO");
    };
    assert_eq!(info.application_name, "SYNTHETIC fixture server");
    assert_eq!(info.server_version, Version::new(9, 9, 9, 9));
    assert_eq!(info.protocol_version, Version::V4_1);
    assert_eq!(info.high_res_clock_frequency, 10_000_000);
    assert_eq!(info.connection.data_port, 0);
    assert!(!info.connection.multicast);
    assert_eq!(info.connection.multicast_group, [0; 4]);
}

#[test]
fn synthetic_modeldef_resolves_name_and_roundtrips_all_declared_dataset_types() {
    let mut datasets = vec![
        DataSet::MarkerSet(MarkerSetDef {
            name: "SYNTHETIC markers".to_owned(),
            marker_names: vec!["SYNTHETIC marker 0".to_owned()],
        }),
        DataSet::RigidBody(RigidBodyDef {
            name: "SYNTHETIC wand".to_owned(),
            id: 17,
            parent_id: -1,
            offset: [0.0; 3],
            tail: 0i32.to_le_bytes().to_vec(),
        }),
    ];
    datasets.extend((0..3).map(|index| {
        DataSet::Camera(CameraDef {
            name: format!("SYNTHETIC camera {index}"),
            position: [index as f32, 0.0, 0.0],
            orientation: [0.0, 0.0, 0.0, 1.0],
        })
    }));
    let model = ModelDef { datasets };
    let packet = model
        .to_datagram(Version::V4_1)
        .expect("encode synthetic MODELDEF");

    let decoded = Decoder::new(Version::V4_1)
        .expect("supported NatNet layout")
        .parse(&packet)
        .expect("parse synthetic MODELDEF");
    let Message::ModelDef(model) = decoded.message() else {
        panic!("expected MODELDEF");
    };
    assert_eq!(model.datasets.len(), 5);
    assert_eq!(model.count_of_type(TYPE_MARKER_SET), 1);
    assert_eq!(model.count_of_type(TYPE_RIGID_BODY), 1);
    assert_eq!(model.count_of_type(TYPE_CAMERA), 3);
    assert_eq!(model.resolve_rigid_body("SYNTHETIC wand"), Some(17));
    assert_eq!(model.resolve_rigid_body("not present"), None);
    assert_eq!(decoded.to_datagram().expect("re-encode MODELDEF"), packet);
}

#[test]
fn malformed_frames_and_unsupported_versions_are_rejected() {
    let packet = synthetic_frames().remove(0);
    let decoder = Decoder::new(Version::V4_1).expect("supported NatNet layout");
    assert!(
        decoder.parse(&packet[..3]).is_err(),
        "short header is invalid"
    );

    let mut wrong_size = packet;
    wrong_size[2..4].copy_from_slice(&0u16.to_le_bytes());
    assert!(
        matches!(decoder.parse(&wrong_size), Ok(decoded) if matches!(decoded.message(), Message::FrameOfData(_))),
        "outer declared length is telemetry, not a parse gate"
    );
    for supported in [
        Version::new(3, 0, 0, 0),
        Version::new(4, 0, 0, 0),
        Version::V4_1,
    ] {
        let server = SyntheticServer::new(supported, 10_000_000);
        let bytes = server
            .datagram(
                4,
                0.25,
                &[PlannedBody::tracked(
                    17,
                    [1.0, 2.0, 3.0],
                    [0.0, 0.0, 0.0, 1.0],
                )],
            )
            .expect("encode supported synthetic layout");
        let decoded = Decoder::new(supported)
            .expect("supported protocol version")
            .parse(&bytes)
            .expect("decode matching layout");
        assert!(matches!(decoded.message(), Message::FrameOfData(_)));
    }
    assert!(
        Decoder::new(Version::new(4, 2, 0, 0)).is_err(),
        "unknown protocol layout must be rejected"
    );
}
