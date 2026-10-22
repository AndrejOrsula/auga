//! The versioned little-endian raw-capture container (`.aucap`).
//!
//! # Layout (version 1, all multi-byte integers little-endian)
//!
//! ```text
//! header:
//!   magic     8 B   b"AUGACAP\0"
//!   version   u16   1
//!   reserved  u16   0
//! then zero or more packet records, back to back, until end of file:
//!   recv_mono_ns  u64   receive-time value, nanoseconds since capture
//!                       start when captured; records are written in input
//!                       order, and timestamp order is not validated
//!   src_ip        4 B   the IPv4 source address octets in dotted-quad
//!                       order (198.51.100.20 -> C6 33 64 14)
//!   src_port      u16   UDP source port
//!   length        u32   payload byte count
//!   bytes         length B  the raw datagram payload, verbatim
//! ```
//!
//! No trailer and no in-header packet count: the record stream is
//! self-delimiting and a truncated file is detected (and rejected) by the
//! reader. Serialization is a pure function of the record sequence —
//! **deterministic given identical packet input** — so re-encoding the
//! same records always reproduces the same bytes and therefore the same
//! SHA-256. The receive timestamps are part of that input: capture reads each
//! from the monotonic clock (see [`crate::capture`]); after capture, they are
//! part of the packet data.
//!
//! NatNet framing is limited to the four-byte id and payload-size peek in [`crate::capture::frame`].

use std::net::{Ipv4Addr, SocketAddrV4};

/// Container magic bytes.
pub const MAGIC: [u8; 8] = *b"AUGACAP\0";
/// Container format version written and accepted by this build.
pub const VERSION: u16 = 1;
/// Fixed per-record overhead in bytes (timestamp + source + length).
pub const RECORD_HEADER_LEN: usize = 8 + 4 + 2 + 4;
/// Container header length in bytes.
pub const HEADER_LEN: usize = 8 + 2 + 2;
/// Largest container image accepted from disk (1 GiB bounds hostile reads
/// while allowing long raw capture sessions).
pub const MAX_CONTAINER_BYTES: u64 = 1024 * 1024 * 1024;
/// Largest possible number of records in a bounded container, before parsing
/// its record stream. A record needs at least [`RECORD_HEADER_LEN`] bytes.
pub const MAX_CONTAINER_RECORDS: usize =
    ((MAX_CONTAINER_BYTES as usize) - HEADER_LEN) / RECORD_HEADER_LEN;

/// One captured datagram: receive metadata plus the raw payload bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PacketRecord {
    /// Receive time in nanoseconds since capture start. Live captures produce
    /// nondecreasing values, but containers preserve supplied values without
    /// enforcing their order.
    pub recv_mono_ns: u64,
    /// Datagram source (IPv4 address and UDP port).
    pub source: SocketAddrV4,
    /// The raw datagram payload, verbatim and uninterpreted.
    pub bytes: Vec<u8>,
}

impl PacketRecord {
    /// The encoded size of this record in the container.
    pub fn encoded_len(&self) -> usize {
        RECORD_HEADER_LEN + self.bytes.len()
    }

    /// Append this record's canonical encoding to `out`.
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), ContainerError> {
        let payload_len = payload_len_u32(self.bytes.len())?;
        out.extend_from_slice(&self.recv_mono_ns.to_le_bytes());
        out.extend_from_slice(&self.source.ip().octets());
        out.extend_from_slice(&self.source.port().to_le_bytes());
        out.extend_from_slice(&payload_len.to_le_bytes());
        out.extend_from_slice(&self.bytes);
        Ok(())
    }

    /// The canonical encoding of this record alone (the unit the
    /// per-packet manifest hashes cover).
    pub fn encode(&self) -> Result<Vec<u8>, ContainerError> {
        payload_len_u32(self.bytes.len())?;
        let mut v = Vec::new();
        v.try_reserve_exact(self.encoded_len())
            .map_err(|_| ContainerError::AllocationFailed {
                what: "record encoding",
            })?;
        self.encode_into(&mut v)?;
        Ok(v)
    }
}

/// Refuse an encoded image the decoder would not accept back.
fn require_container_len(total: usize) -> Result<(), ContainerError> {
    if u64::try_from(total).map_or(true, |len| len > MAX_CONTAINER_BYTES) {
        return Err(ContainerError::TooLarge {
            len: total,
            limit: MAX_CONTAINER_BYTES,
        });
    }
    Ok(())
}

fn payload_len_u32(len: usize) -> Result<u32, ContainerError> {
    u32::try_from(len).map_err(|_| ContainerError::PayloadTooLarge { len })
}

/// Encode a full container (header + records) into a byte vector.
///
/// Deterministic: the output depends only on `records`. An image larger
/// than [`MAX_CONTAINER_BYTES`] is refused, so every container this writes
/// can be read back by [`decode_container`] and the `sanitize`/`verify`
/// commands.
pub fn encode_container(records: &[PacketRecord]) -> Result<Vec<u8>, ContainerError> {
    let mut total = HEADER_LEN;
    for record in records {
        payload_len_u32(record.bytes.len())?;
        total = total.saturating_add(record.encoded_len());
    }
    require_container_len(total)?;
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| ContainerError::AllocationFailed {
            what: "container image",
        })?;
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    for r in records {
        r.encode_into(&mut out)?;
    }
    Ok(out)
}

/// Container parse failures. Every variant names the offending field or offset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContainerError {
    /// The file is shorter than the fixed header.
    TruncatedHeader {
        /// Actual length in bytes.
        len: usize,
    },
    /// The container image exceeds the accepted byte limit.
    TooLarge {
        /// Actual length in bytes.
        len: usize,
        /// Maximum accepted length in bytes.
        limit: u64,
    },
    /// The magic bytes do not match [`MAGIC`].
    BadMagic {
        /// The first 8 bytes actually found.
        found: [u8; 8],
    },
    /// The version field is not [`VERSION`].
    UnsupportedVersion {
        /// The version actually found.
        found: u16,
    },
    /// The reserved header word is not zero.
    NonZeroReservedHeader {
        /// The reserved value actually found.
        found: u16,
    },
    /// A packet payload cannot be represented by the container's u32 length.
    PayloadTooLarge {
        /// Actual payload length in bytes.
        len: usize,
    },
    /// A record header or payload extends past end of file.
    TruncatedRecord {
        /// Byte offset at which the truncated record starts.
        offset: usize,
        /// Zero-based index of the truncated record.
        index: usize,
    },
    /// A bounded allocation could not be reserved.
    AllocationFailed {
        /// Allocation purpose.
        what: &'static str,
    },
}

impl core::fmt::Display for ContainerError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::TruncatedHeader { len } => {
                write!(
                    f,
                    "container shorter than the {HEADER_LEN}-byte header ({len} bytes)"
                )
            }
            Self::TooLarge { len, limit } => {
                write!(f, "container length {len} exceeds limit {limit} bytes")
            }
            Self::BadMagic { found } => write!(f, "bad container magic {found:02x?}"),
            Self::UnsupportedVersion { found } => {
                write!(
                    f,
                    "unsupported container version {found} (this build reads {VERSION})"
                )
            }
            Self::NonZeroReservedHeader { found } => {
                write!(f, "nonzero reserved container header value {found}")
            }
            Self::PayloadTooLarge { len } => {
                write!(
                    f,
                    "packet payload length {len} exceeds the u32 container limit"
                )
            }
            Self::TruncatedRecord { offset, index } => {
                write!(f, "truncated record {index} at byte offset {offset}")
            }
            Self::AllocationFailed { what } => write!(f, "could not allocate {what}"),
        }
    }
}

impl std::error::Error for ContainerError {}

/// Parse a container byte image back into its records.
///
/// Rejects bad magic, unknown versions and truncation; a well-formed
/// round trip satisfies `decode(encode(r)) == r`.
pub fn decode_container(bytes: &[u8]) -> Result<Vec<PacketRecord>, ContainerError> {
    if bytes.len() as u64 > MAX_CONTAINER_BYTES {
        return Err(ContainerError::TooLarge {
            len: bytes.len(),
            limit: MAX_CONTAINER_BYTES,
        });
    }
    if bytes.len() < HEADER_LEN {
        return Err(ContainerError::TruncatedHeader { len: bytes.len() });
    }
    let mut magic = [0u8; 8];
    magic.copy_from_slice(&bytes[..8]);
    if magic != MAGIC {
        return Err(ContainerError::BadMagic { found: magic });
    }
    let version = u16::from_le_bytes([bytes[8], bytes[9]]);
    if version != VERSION {
        return Err(ContainerError::UnsupportedVersion { found: version });
    }
    let reserved = u16::from_le_bytes([bytes[10], bytes[11]]);
    if reserved != 0 {
        return Err(ContainerError::NonZeroReservedHeader { found: reserved });
    }
    let mut records = Vec::new();
    let mut off = HEADER_LEN;
    while off < bytes.len() {
        let index = records.len();
        let rest = &bytes[off..];
        if rest.len() < RECORD_HEADER_LEN {
            return Err(ContainerError::TruncatedRecord { offset: off, index });
        }
        let recv_mono_ns = u64::from_le_bytes([
            rest[0], rest[1], rest[2], rest[3], rest[4], rest[5], rest[6], rest[7],
        ]);
        let ip = Ipv4Addr::new(rest[8], rest[9], rest[10], rest[11]);
        let port = u16::from_le_bytes([rest[12], rest[13]]);
        let length = u32::from_le_bytes([rest[14], rest[15], rest[16], rest[17]]) as usize;
        let payload = rest
            .get(RECORD_HEADER_LEN..RECORD_HEADER_LEN + length)
            .ok_or(ContainerError::TruncatedRecord { offset: off, index })?;
        records
            .try_reserve(1)
            .map_err(|_| ContainerError::AllocationFailed {
                what: "container records",
            })?;
        let mut packet_bytes = Vec::new();
        packet_bytes.try_reserve_exact(payload.len()).map_err(|_| {
            ContainerError::AllocationFailed {
                what: "packet payload",
            }
        })?;
        packet_bytes.extend_from_slice(payload);
        records.push(PacketRecord {
            recv_mono_ns,
            source: SocketAddrV4::new(ip, port),
            bytes: packet_bytes,
        });
        off += RECORD_HEADER_LEN + length;
    }
    Ok(records)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoder_refuses_an_image_the_decoder_would_refuse() {
        let limit = usize::try_from(MAX_CONTAINER_BYTES).expect("64-bit target");
        assert_eq!(require_container_len(limit), Ok(()));
        assert_eq!(
            require_container_len(limit + 1),
            Err(ContainerError::TooLarge {
                len: limit + 1,
                limit: MAX_CONTAINER_BYTES,
            })
        );
    }

    fn sample() -> Vec<PacketRecord> {
        vec![
            PacketRecord {
                recv_mono_ns: 0,
                source: SocketAddrV4::new(Ipv4Addr::new(192, 0, 2, 20), 1511),
                bytes: vec![7, 0, 2, 0, 0xAA, 0xBB],
            },
            PacketRecord {
                recv_mono_ns: 8_333_333,
                source: SocketAddrV4::new(Ipv4Addr::new(127, 0, 0, 1), 40000),
                bytes: Vec::new(), // zero-length datagrams are representable
            },
        ]
    }

    #[test]
    fn round_trip() {
        let records = sample();
        let img = encode_container(&records).expect("encode records");
        assert_eq!(decode_container(&img).expect("round trip"), records);
    }

    #[test]
    fn preserves_supplied_timestamp_order_including_descending_and_equal_values() {
        let records = sample();
        let descending = vec![records[1].clone(), records[0].clone()];
        let encoded = encode_container(&descending).expect("encode descending timestamps");
        assert_eq!(decode_container(&encoded).expect("decode"), descending);

        let mut equal = records;
        equal[1].recv_mono_ns = equal[0].recv_mono_ns;
        let encoded = encode_container(&equal).expect("encode equal timestamps");
        assert_eq!(decode_container(&encoded).expect("decode"), equal);
    }

    #[test]
    fn deterministic_encoding() {
        let records = sample();
        assert_eq!(
            encode_container(&records).expect("encode records"),
            encode_container(&records.clone()).expect("encode clone")
        );
    }

    #[test]
    fn rejects_bad_magic_version_and_truncation() {
        let records = sample();
        let img = encode_container(&records).expect("encode records");

        let mut bad = img.clone();
        bad[0] = b'X';
        assert!(matches!(
            decode_container(&bad),
            Err(ContainerError::BadMagic { .. })
        ));

        let mut v2 = img.clone();
        v2[8] = 2;
        assert!(matches!(
            decode_container(&v2),
            Err(ContainerError::UnsupportedVersion { found: 2 })
        ));

        assert!(matches!(
            decode_container(&img[..HEADER_LEN - 1]),
            Err(ContainerError::TruncatedHeader { .. })
        ));
        // Cut inside the second record's payload-length promise.
        assert!(matches!(
            decode_container(&img[..img.len() - 1]),
            Err(ContainerError::TruncatedRecord { index: 1, .. })
        ));
    }

    #[test]
    fn rejects_nonzero_reserved_header_word() {
        let mut img = encode_container(&[]).expect("encode empty container");
        img[10] = 1;
        assert_eq!(
            decode_container(&img),
            Err(ContainerError::NonZeroReservedHeader { found: 1 })
        );
    }

    #[test]
    fn every_partial_record_header_is_rejected() {
        let mut img = encode_container(&[]).expect("encode empty container");
        for len in 1..RECORD_HEADER_LEN {
            img.truncate(HEADER_LEN);
            img.extend(std::iter::repeat_n(0, len));
            assert!(
                matches!(
                    decode_container(&img),
                    Err(ContainerError::TruncatedRecord { .. })
                ),
                "record header fragment of {len} bytes must be rejected"
            );
        }
    }

    #[test]
    fn empty_container_is_valid() {
        let img = encode_container(&[]).expect("encode empty container");
        assert_eq!(img.len(), HEADER_LEN);
        assert_eq!(&img[10..12], &[0, 0]);
        assert!(decode_container(&img).expect("empty").is_empty());
    }

    #[test]
    fn payload_length_conversion_checks_u32_boundary() {
        let max_len = usize::try_from(u32::MAX).expect("usize represents u32::MAX");
        assert_eq!(payload_len_u32(max_len), Ok(u32::MAX));
        if let Ok(too_large) = usize::try_from(u64::from(u32::MAX) + 1) {
            assert_eq!(
                payload_len_u32(too_large),
                Err(ContainerError::PayloadTooLarge { len: too_large })
            );
        }
    }
}
