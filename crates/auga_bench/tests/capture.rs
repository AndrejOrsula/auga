use std::net::{Ipv4Addr, SocketAddrV4, UdpSocket};
use std::path::Path;
use std::time::Duration;

use auga_bench::capture::container::{PacketRecord, decode_container, encode_container};
use auga_bench::capture::net::{Bounds, CaptureConfig, Mode, StopReason, run_capture};
use auga_bench::capture::sanitize::{Manifest, SubsetRule, sanitize, verify};
use auga_bench::capture::sha256::{hex, sha256};
use auga_bench::capture::{frame, synthetic};

const LOOPBACK: Ipv4Addr = Ipv4Addr::LOCALHOST;
/// A test-local multicast group (not the NatNet default 239.255.42.99, to make it
/// impossible to mistake these tests for live traffic).
const TEST_GROUP: Ipv4Addr = Ipv4Addr::new(239, 255, 42, 199);

fn bounds(duration_ms: u64, max_packets: usize, max_bytes: usize) -> Bounds {
    Bounds {
        duration: Duration::from_millis(duration_ms),
        max_packets,
        max_bytes,
    }
}

/// The synthetic multicast "server": binds loopback, then sends the given
/// payloads to the group:port at a small spacing.
fn spawn_multicast_sender(port: u16, payloads: Vec<Vec<u8>>) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        // Binding the sender to 127.0.0.1 routes the multicast out of the
        // loopback interface (source-address route selection), and
        // multicast loop delivers it to local group members.
        let sock = UdpSocket::bind(SocketAddrV4::new(LOOPBACK, 0)).expect("sender bind");
        sock.set_multicast_loop_v4(true).expect("mcast loop");
        let dst = SocketAddrV4::new(TEST_GROUP, port);
        // Give the receiver a moment to join.
        std::thread::sleep(Duration::from_millis(60));
        for p in payloads {
            sock.send_to(&p, dst).expect("send");
            std::thread::sleep(Duration::from_millis(2));
        }
    })
}

fn synthetic_stream() -> Vec<Vec<u8>> {
    let mut v: Vec<Vec<u8>> = (0..6).map(synthetic::frame_packet).collect();
    v.push(synthetic::runt_packet());
    v.push(synthetic::lying_size_packet());
    v.push(synthetic::modeldef_packet());
    v
}

/// Distinct port per test: loopback tests must not collide when the
/// harness runs them in parallel.
fn multicast_capture(
    port: u16,
    bounds: Bounds,
    payloads: Vec<Vec<u8>>,
) -> auga_bench::capture::net::Capture {
    let sender = spawn_multicast_sender(port, payloads);
    let cfg = CaptureConfig {
        iface: LOOPBACK,
        mode: Mode::Multicast {
            group: TEST_GROUP,
            port,
        },
        bounds,
    };
    let capture = run_capture(&cfg).expect("multicast capture");
    sender.join().expect("sender thread");
    capture
}

/// Synchronized synthetic unicast sender for byte-bound controls.
///
/// The capture's NAT_CONNECT hello is the readiness handshake. The data
/// socket uses port zero, so these tests do not rely on a reused fixed port
/// or an arbitrary sender sleep.
fn unicast_capture_with_payloads(
    payloads: Vec<Vec<u8>>,
    bounds: Bounds,
) -> auga_bench::capture::net::Capture {
    let server = UdpSocket::bind(SocketAddrV4::new(LOOPBACK, 0)).expect("server bind");
    let server_addr = match server.local_addr().expect("server addr") {
        std::net::SocketAddr::V4(a) => a,
        other => panic!("unexpected addr {other}"),
    };
    let server_thread = std::thread::spawn(move || {
        let mut buf = [0u8; 64];
        server
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("timeout");
        let (len, client) = server.recv_from(&mut buf).expect("hello");
        assert_eq!(
            &buf[..len],
            &[0x00, 0x00, 0x05, 0x00, b'P', b'i', b'n', b'g', 0x00]
        );
        for payload in payloads {
            server.send_to(&payload, client).expect("stream");
        }
    });

    let cfg = CaptureConfig {
        iface: LOOPBACK,
        mode: Mode::Unicast {
            server: server_addr,
            data_port: 0,
        },
        bounds,
    };
    let result = run_capture(&cfg);
    server_thread.join().expect("sender thread");
    result.expect("unicast capture")
}

#[test]
fn multicast_loopback_capture_bounds_hashes_and_sanitizes() {
    let payloads = synthetic_stream();
    let n = payloads.len();
    let capture = multicast_capture(42199, bounds(2_000, n, 1 << 20), payloads.clone());

    // Everything arrived, raw and in order, from a loopback source.
    assert_eq!(capture.stop, StopReason::PacketCount);
    assert_eq!(capture.records.len(), n);
    for (r, sent) in capture.records.iter().zip(&payloads) {
        assert_eq!(&r.bytes, sent, "payload stored verbatim");
        assert_eq!(*r.source.ip(), LOOPBACK);
    }
    // Timestamps are monotonic non-decreasing since capture start.
    for w in capture.records.windows(2) {
        assert!(w[0].recv_mono_ns <= w[1].recv_mono_ns);
    }
    // Telemetry saw the runt and the size liar without dropping either.
    assert_eq!(capture.telemetry.runts, 1);
    assert_eq!(capture.telemetry.declared_size_mismatches, 1);

    // Container: deterministic encode given identical records → stable hash.
    let image = encode_container(&capture.records).expect("encode captured records");
    let image2 = encode_container(&capture.records).expect("encode captured records again");
    assert_eq!(sha256(&image), sha256(&image2));
    assert_eq!(decode_container(&image).expect("decode"), capture.records);

    // Sanitation: subset provably resolves against the full capture.
    let rule = SubsetRule {
        first_frames: 3,
        keep_command_replies: true,
    };
    let s = sanitize(&image, &rule).expect("sanitize");
    verify(&image, &s.subset_container, &s.manifest).expect("subset resolves by hash");
    // 3 frames + the MODELDEF-shaped packet; the runt and liar handling:
    // the liar peeks as id 7 so it is frame-shaped; rule keeps first 3
    // honest frames (0,1,2) — the liar arrives after 6 frames, past N.
    assert_eq!(s.manifest.entries.len(), 4);
}

#[test]
fn multicast_loopback_byte_bound_stops_capture() {
    let payloads: Vec<Vec<u8>> = (0..20).map(synthetic::frame_packet).collect();
    let one = payloads[0].len();
    // Budget for exactly three packets; no fourth datagram may be retained.
    let capture = multicast_capture(42198, bounds(2_000, 1000, 3 * one), payloads.clone());
    assert_eq!(capture.stop, StopReason::ByteBudget);
    let total: usize = capture.records.iter().map(|r| r.bytes.len()).sum();
    assert_eq!(
        total,
        3 * one,
        "stored payloads stay within the byte budget"
    );
    assert_eq!(capture.records.len(), 3);
    assert_eq!(
        capture.records.iter().map(|r| &r.bytes).collect::<Vec<_>>(),
        payloads[..3].iter().collect::<Vec<_>>(),
        "exact-fit records retain raw datagrams in order"
    );
}

#[test]
fn hard_byte_bound_rejects_oversized_payloads_and_stores_exact_fits() {
    let repeated = vec![0xA5; 32];
    let rejected_repeated =
        unicast_capture_with_payloads(vec![repeated.clone()], bounds(2_000, 100, 4));
    assert_eq!(rejected_repeated.stop, StopReason::ByteBudget);
    assert!(rejected_repeated.records.is_empty());

    let exact_repeated =
        unicast_capture_with_payloads(vec![repeated.clone()], bounds(2_000, 100, 32));
    assert_eq!(exact_repeated.stop, StopReason::ByteBudget);
    assert_eq!(exact_repeated.records.len(), 1);
    assert_eq!(exact_repeated.records[0].bytes, repeated);
    assert_eq!(
        exact_repeated
            .records
            .iter()
            .map(|record| record.bytes.len())
            .sum::<usize>(),
        32
    );

    let composed: Vec<u8> = (0..=254).map(|value| value as u8).collect();
    let rejected_composed =
        unicast_capture_with_payloads(vec![composed.clone()], bounds(2_000, 100, 10));
    assert_eq!(rejected_composed.stop, StopReason::ByteBudget);
    assert!(rejected_composed.records.is_empty());

    let exact_composed =
        unicast_capture_with_payloads(vec![composed.clone()], bounds(2_000, 100, 255));
    assert_eq!(exact_composed.stop, StopReason::ByteBudget);
    assert_eq!(exact_composed.records.len(), 1);
    assert_eq!(exact_composed.records[0].bytes, composed);
    assert_eq!(
        exact_composed
            .records
            .iter()
            .map(|record| record.bytes.len())
            .sum::<usize>(),
        255
    );
}

#[test]
fn cumulative_byte_bound_stores_exact_fit_and_omits_first_overflow() {
    let first = vec![0x11; 12];
    let second = vec![0x22; 20];
    let exact =
        unicast_capture_with_payloads(vec![first.clone(), second.clone()], bounds(2_000, 100, 32));
    assert_eq!(exact.stop, StopReason::ByteBudget);
    assert_eq!(exact.records.len(), 2);
    assert_eq!(exact.records[0].bytes, first);
    assert_eq!(exact.records[1].bytes, second);
    assert_eq!(
        exact
            .records
            .iter()
            .map(|record| record.bytes.len())
            .sum::<usize>(),
        32
    );

    let oversized_first = vec![0x33; 20];
    let later_smaller = vec![0x44; 5];
    let overflow =
        unicast_capture_with_payloads(vec![oversized_first, later_smaller], bounds(2_000, 100, 10));
    assert_eq!(overflow.stop, StopReason::ByteBudget);
    assert!(
        overflow.records.is_empty(),
        "the first over-budget datagram stops capture before a later smaller one"
    );
}

#[test]
fn cumulative_byte_bound_rejects_fitting_crossing_packet() {
    let first = vec![0x6A; 6];
    let crossing = vec![0x6B; 6];
    let later = vec![0x6C; 1];
    let capture =
        unicast_capture_with_payloads(vec![first.clone(), crossing, later], bounds(2_000, 100, 10));
    assert_eq!(capture.stop, StopReason::ByteBudget);
    assert_eq!(capture.records.len(), 1);
    assert_eq!(capture.records[0].bytes, first);
    assert_eq!(
        capture
            .records
            .iter()
            .map(|record| record.bytes.len())
            .sum::<usize>(),
        6,
        "the fitting prefix is retained and the crossing packet is omitted"
    );
}

#[test]
fn packet_count_precedes_exact_byte_fit_but_not_oversized_payload() {
    let exact = vec![0x55; 32];
    let packet_limited = unicast_capture_with_payloads(vec![exact.clone()], bounds(2_000, 1, 32));
    assert_eq!(packet_limited.stop, StopReason::PacketCount);
    assert_eq!(packet_limited.records.len(), 1);
    assert_eq!(packet_limited.records[0].bytes, exact);

    let oversized = vec![0x66; 255];
    let byte_limited = unicast_capture_with_payloads(vec![oversized], bounds(2_000, 1, 10));
    assert_eq!(byte_limited.stop, StopReason::ByteBudget);
    assert!(byte_limited.records.is_empty());
}

#[test]
fn zero_length_datagram_counts_as_packet_without_payload_bytes() {
    let capture = unicast_capture_with_payloads(vec![Vec::new()], bounds(2_000, 1, 10));
    assert_eq!(capture.stop, StopReason::PacketCount);
    assert_eq!(capture.records.len(), 1);
    assert!(capture.records[0].bytes.is_empty());
    assert_eq!(
        capture
            .records
            .iter()
            .map(|record| record.bytes.len())
            .sum::<usize>(),
        0
    );
}

#[test]
fn duration_bound_stops_an_idle_capture() {
    // Nobody sends: the duration bound must stop the capture on its own.
    let cfg = CaptureConfig {
        iface: LOOPBACK,
        mode: Mode::Multicast {
            group: TEST_GROUP,
            port: 42197,
        },
        bounds: bounds(120, 1000, 1 << 20),
    };
    let capture = run_capture(&cfg).expect("idle capture");
    assert_eq!(capture.stop, StopReason::Duration);
    assert!(capture.records.is_empty());
}

#[test]
fn refusal_for_each_zero_bound() {
    let cases = [
        bounds(0, 1, 1 << 20),
        bounds(120, 0, 1 << 20),
        bounds(120, 1000, 0),
    ];
    for bounds in cases {
        let cfg = CaptureConfig {
            iface: LOOPBACK,
            mode: Mode::Multicast {
                group: TEST_GROUP,
                port: 0,
            },
            bounds,
        };
        assert!(matches!(
            run_capture(&cfg),
            Err(auga_bench::capture::net::CaptureError::Config(_))
        ));
    }
}

#[test]
fn unicast_loopback_hello_then_capture() {
    // Synthetic command "server": expects exactly the NAT_CONNECT hello,
    // then streams synthetic packets back to the hello's source address.
    let server = UdpSocket::bind(SocketAddrV4::new(LOOPBACK, 0)).expect("server bind");
    let server_addr = match server.local_addr().expect("server addr") {
        std::net::SocketAddr::V4(a) => a,
        other => panic!("unexpected addr {other}"),
    };
    let payloads = vec![
        synthetic::serverinfo_packet(),
        synthetic::response_packet(),
        synthetic::modeldef_packet(),
        synthetic::frame_packet(0),
        synthetic::frame_packet(1),
    ];
    let expect_n = payloads.len();
    let server_thread = std::thread::spawn(move || {
        let mut buf = [0u8; 2048];
        server
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("timeout");
        let (len, client) = server.recv_from(&mut buf).expect("hello");
        // The tool's ONLY permitted transmission: the recipe hello bytes.
        assert_eq!(
            &buf[..len],
            &[0x00, 0x00, 0x05, 0x00, b'P', b'i', b'n', b'g', 0x00]
        );
        for p in &payloads {
            server.send_to(p, client).expect("stream");
            std::thread::sleep(Duration::from_millis(2));
        }
        // The client must send nothing further.
        match server.set_read_timeout(Some(Duration::from_millis(150))) {
            Ok(()) => match server.recv_from(&mut buf) {
                Ok((n, from)) => {
                    panic!("unexpected extra client transmission: {n} bytes from {from}")
                }
                Err(e) => assert!(
                    matches!(
                        e.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ),
                    "unexpected recv error: {e}"
                ),
            },
            Err(e) => panic!("timeout: {e}"),
        }
    });

    let cfg = CaptureConfig {
        iface: LOOPBACK,
        mode: Mode::Unicast {
            server: server_addr,
            data_port: 42196,
        },
        bounds: bounds(3_000, expect_n, 1 << 20),
    };
    let capture = run_capture(&cfg).expect("unicast capture");
    server_thread.join().expect("server thread");

    assert_eq!(capture.stop, StopReason::PacketCount);
    assert_eq!(capture.records.len(), expect_n);
    assert_eq!(*capture.records[0].source.ip(), LOOPBACK);
    assert_eq!(capture.records[0].source.port(), server_addr.port());
    // Framing-peek telemetry sees the shaped ids (1, 3, 5, 7, 7).
    assert_eq!(
        capture.telemetry.per_message_id,
        vec![(1, 1), (3, 1), (5, 1), (7, 2)]
    );

    // The unicast capture sanitizes exactly like the multicast one.
    let image = encode_container(&capture.records).expect("encode captured records");
    let s = sanitize(
        &image,
        &SubsetRule {
            first_frames: 1,
            keep_command_replies: true,
        },
    )
    .expect("sanitize");
    verify(&image, &s.subset_container, &s.manifest).expect("resolves");
    assert_eq!(s.manifest.entries.len(), 4); // serverinfo + response + modeldef + 1 frame
}

#[test]
fn refusal_without_explicit_iface_and_endpoint() {
    // Engine-level refusals (CLI-level refusals are unit-tested in
    // `capture::cli`).
    let cfg = CaptureConfig {
        iface: Ipv4Addr::UNSPECIFIED,
        mode: Mode::Multicast {
            group: TEST_GROUP,
            port: 42195,
        },
        bounds: bounds(100, 1, 1024),
    };
    let err = run_capture(&cfg).expect_err("must refuse wildcard iface");
    assert!(err.to_string().contains("refusing"), "{err}");

    let cfg = CaptureConfig {
        iface: LOOPBACK,
        mode: Mode::Unicast {
            server: SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 1510),
            data_port: 42194,
        },
        bounds: bounds(100, 1, 1024),
    };
    let err = run_capture(&cfg).expect_err("must refuse wildcard server");
    assert!(err.to_string().contains("refusing"), "{err}");
}

#[test]
fn unicast_socket_receives_positive_control_but_not_multicast_decoy() {
    // The positive control, the multicast decoy and a closing unicast fence
    // target the exact same local port, in that order, 100 ms apart. The
    // capture stops on its second packet, so its outcome does not depend on
    // a fixed window: a capture socket that excludes the decoy holds the
    // control and the fence; one that receives the decoy holds the control
    // and the decoy. The duration bound is only a safety cap.
    const PORT: u16 = 42192;
    let server = UdpSocket::bind(SocketAddrV4::new(LOOPBACK, 0)).expect("server bind");
    let server_addr = match server.local_addr().expect("server addr") {
        std::net::SocketAddr::V4(addr) => addr,
        other => panic!("unexpected addr {other}"),
    };
    let positive = b"unicast-positive-control".to_vec();
    let positive_payload = positive.clone();
    let decoy = b"multicast-negative-control".to_vec();
    let decoy_payload = decoy.clone();
    let fence = b"unicast-closing-fence".to_vec();
    let fence_payload = fence.clone();
    let server_thread = std::thread::spawn(move || {
        let mut buf = [0u8; 64];
        server
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("timeout");
        let (len, client) = server.recv_from(&mut buf).expect("hello");
        assert_eq!(
            &buf[..len],
            &[0x00, 0x00, 0x05, 0x00, b'P', b'i', b'n', b'g', 0x00]
        );
        server
            .send_to(&positive_payload, client)
            .expect("positive control");

        std::thread::sleep(Duration::from_millis(100));
        let multicast = UdpSocket::bind(SocketAddrV4::new(LOOPBACK, 0)).expect("decoy bind");
        multicast
            .set_multicast_loop_v4(true)
            .expect("multicast loop");
        multicast
            .send_to(&decoy_payload, SocketAddrV4::new(TEST_GROUP, PORT))
            .expect("multicast decoy");

        // The fence follows the decoy by 100 ms, so a decoy that reaches the
        // capture socket arrives before it.
        std::thread::sleep(Duration::from_millis(100));
        server
            .send_to(&fence_payload, client)
            .expect("closing fence");
    });

    let cfg = CaptureConfig {
        iface: LOOPBACK,
        mode: Mode::Unicast {
            server: server_addr,
            data_port: PORT,
        },
        bounds: bounds(30_000, 2, 1 << 20),
    };
    let capture = run_capture(&cfg).expect("unicast capture");
    server_thread.join().expect("sender thread");

    assert_eq!(capture.stop, StopReason::PacketCount);
    assert!(
        capture.records.iter().all(|record| record.bytes != decoy),
        "unicast socket must not receive the multicast decoy"
    );
    let received: Vec<&[u8]> = capture
        .records
        .iter()
        .map(|record| record.bytes.as_slice())
        .collect();
    assert_eq!(
        received,
        [positive.as_slice(), fence.as_slice()],
        "the capture holds the positive control, then the closing fence"
    );
}

#[test]
fn multicast_socket_receives_group_traffic_but_not_unicast_decoy() {
    // A multicast socket bound to (group, port) rejects unicast datagrams sent
    // to the same port on the capture interface.
    // One sender thread sends a multicast positive control, a unicast decoy
    // to 127.0.0.1 on the capture port and a closing multicast fence, 100 ms
    // apart. The capture stops on its second packet: a socket bound to the
    // group holds the control and the fence; one bound to the wildcard also
    // receives the decoy, which arrives before the fence. The duration
    // bound is only a safety cap.
    const PORT: u16 = 42191;
    let positive = b"multicast-positive-control".to_vec();
    let decoy = b"unicast-negative-control".to_vec();
    let fence = b"multicast-closing-fence".to_vec();
    let (positive_payload, decoy_payload, fence_payload) =
        (positive.clone(), decoy.clone(), fence.clone());
    let sender = std::thread::spawn(move || {
        let sock = UdpSocket::bind(SocketAddrV4::new(LOOPBACK, 0)).expect("sender bind");
        sock.set_multicast_loop_v4(true).expect("mcast loop");
        let group = SocketAddrV4::new(TEST_GROUP, PORT);
        // Give the receiver time to join, as `spawn_multicast_sender` does.
        std::thread::sleep(Duration::from_millis(200));
        sock.send_to(&positive_payload, group)
            .expect("multicast positive control");
        std::thread::sleep(Duration::from_millis(100));
        sock.send_to(&decoy_payload, SocketAddrV4::new(LOOPBACK, PORT))
            .expect("unicast decoy");
        std::thread::sleep(Duration::from_millis(100));
        sock.send_to(&fence_payload, group)
            .expect("multicast closing fence");
    });
    let cfg = CaptureConfig {
        iface: LOOPBACK,
        mode: Mode::Multicast {
            group: TEST_GROUP,
            port: PORT,
        },
        bounds: bounds(30_000, 2, 1 << 20),
    };
    let capture = run_capture(&cfg).expect("multicast capture");
    sender.join().expect("sender thread");

    assert_eq!(capture.stop, StopReason::PacketCount);
    assert!(
        capture.records.iter().all(|record| record.bytes != decoy),
        "multicast socket must not receive the unicast decoy"
    );
    let received: Vec<&[u8]> = capture
        .records
        .iter()
        .map(|record| record.bytes.as_slice())
        .collect();
    assert_eq!(
        received,
        [positive.as_slice(), fence.as_slice()],
        "the capture holds the positive control, then the closing fence"
    );
}

#[test]
fn oversized_and_malformed_datagrams_are_stored_raw_without_panic() {
    // A 9000-byte "jumbo" datagram of garbage, a runt, and a size liar —
    // all must land in the container verbatim.
    let jumbo = vec![0x5Au8; 9000];
    let payloads = vec![
        jumbo.clone(),
        synthetic::runt_packet(),
        synthetic::lying_size_packet(),
    ];
    let capture = multicast_capture(42193, bounds(2_000, 3, 1 << 20), payloads);
    assert_eq!(capture.records.len(), 3);
    assert_eq!(capture.records[0].bytes, jumbo);
    assert_eq!(capture.records[1].bytes, synthetic::runt_packet());
    assert_eq!(capture.records[2].bytes, synthetic::lying_size_packet());
    // The peek treats the jumbo's first 4 bytes as an id it has never
    // heard of — that is fine; it is telemetry, not validation.
    assert!(frame::peek(&capture.records[0].bytes).is_some());
    let image = encode_container(&capture.records).expect("encode captured records");
    assert_eq!(decode_container(&image).expect("decode"), capture.records);
}

// Committed fixtures: byte-identical to their generators, small, labelled.

fn fixture_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/natnet_synthetic")
}

fn read_fixture(name: &str) -> Vec<u8> {
    let path = fixture_dir().join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

#[test]
fn committed_fixtures_match_their_generators_exactly() {
    for (file, records) in [
        (
            "multicast_synthetic.aucap",
            synthetic::multicast_fixture_records(),
        ),
        (
            "unicast_synthetic.aucap",
            synthetic::unicast_fixture_records(),
        ),
    ] {
        let committed = read_fixture(file);
        let regenerated = encode_container(&records).expect("encode fixture records");
        assert_eq!(committed, regenerated, "{file} drifted from its generator");
        // The committed sidecar hash matches the bytes.
        let sidecar = read_fixture(&format!("{file}.sha256"));
        let sidecar = String::from_utf8(sidecar).expect("utf8 sidecar");
        let expect = hex(&sha256(&committed));
        assert!(
            sidecar.starts_with(&expect),
            "{file}.sha256 does not match the container bytes"
        );
    }
}

#[test]
fn committed_fixtures_are_small_and_labelled_synthetic() {
    let mut total = 0u64;
    for entry in std::fs::read_dir(fixture_dir()).expect("fixture dir") {
        let entry = entry.expect("entry");
        total += entry.metadata().expect("metadata").len();
    }
    assert!(
        total < 100 * 1024,
        "fixtures must stay under 100 KB total, found {total} bytes"
    );
    // Every container payload that peeks as a known shaped id carries the
    // SYNTHETIC label somewhere in its bytes.
    for file in ["multicast_synthetic.aucap", "unicast_synthetic.aucap"] {
        let records = decode_container(&read_fixture(file)).expect("fixture parses");
        assert!(!records.is_empty());
        for r in &records {
            if let Some(f) = frame::peek(&r.bytes)
                && matches!(f.message_id, 1 | 3 | 5 | 7)
            {
                let hay = String::from_utf8_lossy(&r.bytes).into_owned();
                assert!(hay.contains("SYNTHETIC"), "{file}: unlabelled packet");
            }
        }
    }
}

#[test]
fn committed_subset_fixture_resolves_against_committed_full_fixture() {
    // The committed sanitation example: subset + manifest generated from
    // the multicast fixture must verify from disk.
    let full = read_fixture("multicast_synthetic.aucap");
    let subset = read_fixture("multicast_synthetic.subset.aucap");
    let manifest_text = read_fixture("multicast_synthetic.manifest.txt");
    let manifest =
        Manifest::parse(&String::from_utf8(manifest_text).expect("utf8")).expect("manifest");
    verify(&full, &subset, &manifest).expect("committed subset resolves by hash");
}

#[test]
fn container_hash_is_a_pure_function_of_records() {
    // Same records serialized twice on different Vec allocations →
    // identical bytes and identical SHA-256 (the determinism claim).
    let records: Vec<PacketRecord> = synthetic::unicast_fixture_records();
    let a = encode_container(&records).expect("encode records");
    let b = encode_container(&records.clone()).expect("encode cloned records");
    assert_eq!(hex(&sha256(&a)), hex(&sha256(&b)));
}
