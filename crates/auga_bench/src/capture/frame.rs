//! The 4-byte NatNet message framing peek — the **entire** decode surface.
//!
//! Capture stores raw bytes. NatNet parsing is limited to the leading little-endian message id and declared payload size used for telemetry and subset selection.
//!
//! Nothing beyond byte offset 3 is ever interpreted. Accordingly [`peek`] never validates
//! payloads and [`declared_size_consistent`] is telemetry only: an
//! inconsistent or unparseable datagram is still stored raw, never
//! dropped, never an error.

/// NAT_CONNECT (client hello) message id.
pub const MSG_CONNECT: u16 = 0;
/// SERVERINFO reply message id.
pub const MSG_SERVERINFO: u16 = 1;
/// NAT_REQUEST message id.
pub const MSG_REQUEST: u16 = 2;
/// NAT_RESPONSE message id.
pub const MSG_RESPONSE: u16 = 3;
/// NAT_REQUEST_MODELDEF message id.
pub const MSG_REQUEST_MODELDEF: u16 = 4;
/// MODELDEF reply message id.
pub const MSG_MODELDEF: u16 = 5;
/// FrameOfData message id.
pub const MSG_FRAME_OF_DATA: u16 = 7;

/// The 4-byte NatNet message framing header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FramingPeek {
    /// Little-endian `u16` at offset 0.
    pub message_id: u16,
    /// Little-endian `u16` at offset 2: the payload size the sender
    /// declared. **Not a contract** — recorded for telemetry only.
    pub declared_size: u16,
}

/// Read the id+size framing from the first four bytes of a datagram.
///
/// Returns `None` for datagrams shorter than four bytes (runts). Runts
/// are still captured raw; this peek only feeds telemetry and sanitation
/// selection.
pub fn peek(datagram: &[u8]) -> Option<FramingPeek> {
    let id = datagram.get(..2)?;
    let size = datagram.get(2..4)?;
    Some(FramingPeek {
        message_id: u16::from_le_bytes([id[0], id[1]]),
        declared_size: u16::from_le_bytes([size[0], size[1]]),
    })
}

/// Whether the declared payload size matches the actual payload length
/// (`datagram.len() - 4`). Telemetry only: a `false` here is *recorded*,
/// never acted on — the datagram stays in the capture verbatim.
pub fn declared_size_consistent(datagram: &[u8]) -> Option<bool> {
    let f = peek(datagram)?;
    Some(usize::from(f.declared_size) == datagram.len() - 4)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peeks_id_and_size_le() {
        let d = [0x07, 0x00, 0x02, 0x01, 0xAA, 0xBB];
        assert_eq!(
            peek(&d),
            Some(FramingPeek {
                message_id: 7,
                declared_size: 0x0102
            })
        );
    }

    #[test]
    fn runt_is_none_not_a_panic() {
        assert_eq!(peek(&[]), None);
        assert_eq!(peek(&[1, 2, 3]), None);
        assert_eq!(declared_size_consistent(&[1, 2, 3]), None);
    }

    #[test]
    fn size_consistency_is_reported_not_enforced() {
        let honest = [0x07, 0x00, 0x02, 0x00, 0xAA, 0xBB];
        let lying = [0x07, 0x00, 0xFF, 0x00, 0xAA, 0xBB];
        assert_eq!(declared_size_consistent(&honest), Some(true));
        assert_eq!(declared_size_consistent(&lying), Some(false));
    }
}
