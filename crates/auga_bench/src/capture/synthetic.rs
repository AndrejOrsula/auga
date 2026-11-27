//! Deterministic **synthetic** NatNet-4.1-*shaped* datagrams and fixture
//! record sets.
//!
//! Everything in this module is fabricated. Nothing here was captured
//! from, or is claimed to match, a real Motive server: the packets are
//! *shaped* like NatNet 4.1 traffic — correct 4-byte `u16 id + u16 size`
//! little-endian framing and plausible `int32 count + int32
//! section_byte_size` section framing — and are loudly labelled
//! `SYNTHETIC` in every embedded string.
//!
//! Generators are pure functions of their arguments: the committed
//! fixture files under `crates/auga_bench/fixtures/natnet_synthetic/` are
//! byte-identical re-encodings of [`multicast_fixture_records`] /
//! [`unicast_fixture_records`] (a test enforces this).

use std::net::{Ipv4Addr, SocketAddrV4};

use super::container::PacketRecord;
use super::frame::{MSG_FRAME_OF_DATA, MSG_MODELDEF, MSG_RESPONSE, MSG_SERVERINFO};

/// The synthetic "server" source stamped on data-channel fixture records.
pub const SYNTHETIC_DATA_SOURCE: SocketAddrV4 =
    SocketAddrV4::new(Ipv4Addr::new(127, 0, 0, 1), 1511);
/// The synthetic "server" source stamped on command-channel fixture records.
pub const SYNTHETIC_COMMAND_SOURCE: SocketAddrV4 =
    SocketAddrV4::new(Ipv4Addr::new(127, 0, 0, 1), 1510);
/// Synthetic inter-frame spacing: 120 f/s expressed in nanoseconds.
pub const SYNTHETIC_FRAME_PERIOD_NS: u64 = 8_333_333;

fn framed(message_id: u16, payload: &[u8]) -> Vec<u8> {
    let mut d = Vec::with_capacity(4 + payload.len());
    d.extend_from_slice(&message_id.to_le_bytes());
    // The declared size matches the payload; `lying_size_packet` changes it.
    d.extend_from_slice(&(payload.len() as u16).to_le_bytes());
    d.extend_from_slice(payload);
    d
}

fn push_cstr_fixed(payload: &mut Vec<u8>, s: &str, width: usize) {
    let bytes = s.as_bytes();
    let take = bytes.len().min(width.saturating_sub(1));
    payload.extend_from_slice(&bytes[..take]);
    payload.resize(payload.len() + (width - take), 0);
}

// Keep the transmittable NAT_CONNECT hello beside its sender in
// [`crate::capture::net::connect_hello`].

/// A SERVERINFO-shaped reply (id 1): 256-byte application-name field
/// (synthetic label), 4-byte version, 4-byte bitstream, `u64` clock
/// frequency, and a connection block (`u16` data port, multicast flag,
/// 4-byte group) — the real reply's shape, fabricated content.
pub fn serverinfo_packet() -> Vec<u8> {
    let mut p = Vec::with_capacity(280);
    push_cstr_fixed(&mut p, "SYNTHETIC", 256);
    p.extend_from_slice(&[9, 9, 9, 9]); // Synthetic version 9.9.9.9.
    p.extend_from_slice(&[4, 1, 0, 0]); // bitstream-shaped 4.1.0.0
    p.extend_from_slice(&10_000_000u64.to_le_bytes()); // clock freq shape
    p.extend_from_slice(&1511u16.to_le_bytes()); // data port
    p.push(1); // multicast flag
    p.extend_from_slice(&Ipv4Addr::new(239, 255, 42, 99).octets());
    framed(MSG_SERVERINFO, &p)
}

/// A NAT_RESPONSE-shaped packet (id 3) carrying a synthetic value string.
pub fn response_packet() -> Vec<u8> {
    framed(MSG_RESPONSE, b"SYNTHETIC-response\0")
}

/// A MODELDEF-shaped reply (id 5): `int32` dataset count, then per
/// dataset `int32 type, int32 block_size, body` (type 1 = rigid-body
/// shape with a synthetic name; type 0 = marker-set shape).
pub fn modeldef_packet() -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&2i32.to_le_bytes()); // dataset count

    // Dataset 0: marker-set shape (type 0): name + int32 marker count + names.
    let mut body = Vec::new();
    body.extend_from_slice(b"SYNTHETIC markerset\0");
    body.extend_from_slice(&1i32.to_le_bytes());
    body.extend_from_slice(b"SYNTHETIC marker\0");
    p.extend_from_slice(&0i32.to_le_bytes());
    p.extend_from_slice(&(body.len() as i32).to_le_bytes());
    p.extend_from_slice(&body);

    // Dataset 1: rigid-body shape (type 1): name + int32 id + filler.
    let mut body = Vec::new();
    body.extend_from_slice(b"SYNTHETIC wand\0");
    body.extend_from_slice(&3i32.to_le_bytes()); // id-shaped field
    body.extend_from_slice(&[0u8; 12]); // offset-shaped filler
    p.extend_from_slice(&1i32.to_le_bytes());
    p.extend_from_slice(&(body.len() as i32).to_le_bytes());
    p.extend_from_slice(&body);

    framed(MSG_MODELDEF, &p)
}

/// Section content is a labelled synthetic filler, never real tracking.
pub fn frame_packet(frame_number: i32) -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&frame_number.to_le_bytes());

    // Section A: "marker-set"-shaped, one entry of 24 synthetic bytes.
    let body_a = b"SYNTHETIC-markers-here!!"; // 24 bytes
    p.extend_from_slice(&1i32.to_le_bytes());
    p.extend_from_slice(&(body_a.len() as i32).to_le_bytes());
    p.extend_from_slice(body_a);

    // Section B: "rigid-body"-shaped, one entry; frame number folded into
    // the filler so every frame's payload (and hash) differs.
    let mut body_b = Vec::new();
    body_b.extend_from_slice(b"SYNTHETIC-rb");
    body_b.extend_from_slice(&frame_number.to_le_bytes());
    p.extend_from_slice(&1i32.to_le_bytes());
    p.extend_from_slice(&(body_b.len() as i32).to_le_bytes());
    p.extend_from_slice(&body_b);

    framed(MSG_FRAME_OF_DATA, &p)
}

/// A runt: shorter than the 4-byte framing header. Must be captured raw
/// and never panic anything.
pub fn runt_packet() -> Vec<u8> {
    vec![0xDE, 0xAD]
}

/// A framing liar: valid id 7 but a declared size that does not match the
/// payload. Per the recipe, declared size is not a contract — this must
/// be captured raw and only *recorded* as inconsistent.
pub fn lying_size_packet() -> Vec<u8> {
    let mut d = frame_packet(999);
    // Overwrite the declared size with nonsense, keep the payload.
    d[2] = 0xFF;
    d[3] = 0x7F;
    d
}

fn record(recv_mono_ns: u64, source: SocketAddrV4, bytes: Vec<u8>) -> PacketRecord {
    PacketRecord {
        recv_mono_ns,
        source,
        bytes,
    }
}

/// The committed **multicast-shaped** fixture set: a short synthetic
/// data-channel session (frames at the synthetic 120 f/s spacing, plus a
/// runt and a size-liar mid-stream). Fixed timestamps — this function is
/// the fixture files' single source of truth.
pub fn multicast_fixture_records() -> Vec<PacketRecord> {
    let src = SYNTHETIC_DATA_SOURCE;
    let mut records = Vec::new();
    for i in 0..8i32 {
        records.push(record(
            (i as u64) * SYNTHETIC_FRAME_PERIOD_NS,
            src,
            frame_packet(i),
        ));
    }
    records.push(record(
        8 * SYNTHETIC_FRAME_PERIOD_NS + 1000,
        src,
        runt_packet(),
    ));
    records.push(record(
        8 * SYNTHETIC_FRAME_PERIOD_NS + 2000,
        src,
        lying_size_packet(),
    ));
    for i in 8..12i32 {
        records.push(record(
            (i as u64 + 1) * SYNTHETIC_FRAME_PERIOD_NS,
            src,
            frame_packet(i),
        ));
    }
    records
}

/// The committed **unicast-shaped** fixture set: the command-channel
/// exchange shape (SERVERINFO reply, NAT_RESPONSE, MODELDEF reply) then a
/// few data frames from the same source — the hello itself is *sent*,
/// never received, so it is not a record here.
pub fn unicast_fixture_records() -> Vec<PacketRecord> {
    let cmd = SYNTHETIC_COMMAND_SOURCE;
    let mut records = vec![
        record(100_000, cmd, serverinfo_packet()),
        record(300_000, cmd, response_packet()),
        record(500_000, cmd, modeldef_packet()),
    ];
    for i in 0..4i32 {
        records.push(record(
            1_000_000 + (i as u64) * SYNTHETIC_FRAME_PERIOD_NS,
            cmd,
            frame_packet(i),
        ));
    }
    records
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::frame;

    #[test]
    fn generators_are_deterministic_and_honestly_framed() {
        assert_eq!(serverinfo_packet(), serverinfo_packet());
        assert_eq!(modeldef_packet(), modeldef_packet());
        assert_eq!(frame_packet(5), frame_packet(5));
        assert_ne!(frame_packet(5), frame_packet(6));
        for d in [serverinfo_packet(), modeldef_packet(), frame_packet(0)] {
            assert_eq!(frame::declared_size_consistent(&d), Some(true));
        }
        assert_eq!(
            frame::declared_size_consistent(&lying_size_packet()),
            Some(false)
        );
        assert_eq!(frame::peek(&runt_packet()), None);
    }

    #[test]
    fn every_synthetic_payload_is_labelled() {
        for d in [
            serverinfo_packet(),
            response_packet(),
            modeldef_packet(),
            frame_packet(0),
        ] {
            let hay = String::from_utf8_lossy(&d).into_owned();
            assert!(hay.contains("SYNTHETIC"), "unlabelled synthetic packet");
        }
    }
}
