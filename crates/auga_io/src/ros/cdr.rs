//! Encodes the standard ROS messages defined in [`msg`](super::msg) as
//! little-endian CDR. Alignment starts after the four-byte encapsulation;
//! strings include their terminating NUL in the `u32` byte length, sequences
//! carry a `u32` count, and padding is zero-filled.
//!
//! Encoding refuses invalid time fields, over-limit strings or sequences, and
//! interior NULs. Tests pin captured payload bytes (except unconstrained
//! padding) and cover alignment from the encapsulation origin. Captured
//! default payload sizes are 24 bytes for `DiagnosticArray`, 49 for
//! `PointCloud2`, and 116 for `GridMap` with `rmw_zenoh_cpp` 0.2.0.

use super::msg::{
    DiagnosticArray, DiagnosticStatus, Float32MultiArray, GridMap, Header, MultiArrayLayout,
    PointCloud2,
};
use super::sink::RosMessage;

/// The CDR encapsulation header this module writes: `CDR_LE`, options
/// `0x0000`.
///
/// Verified against live `rmw_zenoh_cpp` traffic — every captured payload
/// begins with these four bytes.
pub const CDR_LE_ENCAPSULATION: [u8; 4] = [0x00, 0x01, 0x00, 0x00];

/// Length of [`CDR_LE_ENCAPSULATION`], and therefore the offset of the
/// alignment origin within the buffer.
pub const ENCAPSULATION_LEN: usize = 4;

/// A refusal to serialise a message to CDR.
///
/// Like [`RosEncodeError`](super::RosEncodeError), every variant is a
/// refusal rather than a substitution: nothing here truncates, rounds or
/// defaults its way to a byte buffer.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum CdrError {
    /// A string field is longer than a CDR `u32` length can describe.
    #[error("string field `{field}` is {len} bytes, which does not fit a CDR u32 length")]
    StringTooLong {
        /// The upstream field path, e.g. `header.frame_id`.
        field: &'static str,
        /// Length in bytes, excluding the terminating NUL.
        len: usize,
    },
    /// A string field contains an interior NUL.
    ///
    /// A ROS 2 `string` is delivered to a C++ consumer as a NUL-terminated
    /// buffer, so an interior NUL would be read as the end of the value.
    #[error("string field `{field}` contains an interior NUL at byte {at}")]
    InteriorNul {
        /// The upstream field path.
        field: &'static str,
        /// Byte offset of the first NUL.
        at: usize,
    },
    /// A sequence has more elements than a CDR `u32` count can describe.
    #[error("sequence `{field}` has {len} elements, which does not fit a CDR u32 count")]
    SequenceTooLong {
        /// The upstream field path.
        field: &'static str,
        /// Number of elements.
        len: usize,
    },
    /// A ROS `Time` has nanoseconds outside the current second.
    #[error("time nanoseconds {nanosec} are outside 0..1_000_000_000")]
    InvalidTimeNanosec {
        /// Nanoseconds supplied by the message.
        nanosec: u32,
    },
    /// An alignment is neither a no-op (0 or 1) nor one of the CDR primitive
    /// alignments supported here (2, 4 or 8).
    #[error("unsupported CDR alignment {align}; expected 0, 1, 2, 4, or 8")]
    UnsupportedAlignment {
        /// Requested alignment.
        align: usize,
    },
}

/// An append-only CDR little-endian buffer.
///
/// Construction writes [`CDR_LE_ENCAPSULATION`]; every alignment decision is
/// then taken against [`body_len`](Self::body_len), which excludes it.
///
/// ```
/// use auga_io::ros::cdr::CdrWriter;
///
/// let mut w = CdrWriter::new();
/// w.u8(1); // body offset 0 -> 1
/// w.u32(7); // aligns 1 -> 4, then writes four bytes
/// assert_eq!(w.body_len(), 8);
/// assert_eq!(
///     w.into_bytes(),
///     vec![0x00, 0x01, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x07, 0x00, 0x00, 0x00]
/// );
/// ```
#[derive(Debug, Clone)]
pub struct CdrWriter {
    buf: Vec<u8>,
}

impl Default for CdrWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl CdrWriter {
    /// A writer holding only the encapsulation header.
    #[must_use]
    pub fn new() -> Self {
        Self {
            buf: CDR_LE_ENCAPSULATION.to_vec(),
        }
    }

    /// Bytes written **after** the encapsulation header — the value every
    /// alignment is taken against.
    #[must_use]
    pub fn body_len(&self) -> usize {
        self.buf.len().saturating_sub(ENCAPSULATION_LEN)
    }

    /// The whole buffer, encapsulation header included.
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.buf
    }

    /// Pads with `0x00` until the body offset is a multiple of `align`.
    ///
    /// - `0` and `1` are no-ops: every offset is 1-aligned, and `0` is never
    ///   used as a divisor.
    /// - `2`, `4` and `8`, the CDR primitive alignments, pad with `0x00`.
    /// - Any other value is refused without changing the buffer.
    ///
    /// # Errors
    ///
    /// [`CdrError::UnsupportedAlignment`] unless `align` is 0, 1, 2, 4 or 8.
    pub fn align_to(&mut self, align: usize) -> Result<(), CdrError> {
        match align {
            0 | 1 => Ok(()),
            2 | 4 | 8 => {
                self.align_valid(align);
                Ok(())
            }
            _ => Err(CdrError::UnsupportedAlignment { align }),
        }
    }

    /// Aligns using a primitive width known to be valid at each call site.
    fn align_valid(&mut self, align: usize) {
        let pad = (align - (self.body_len() % align)) % align;
        for _ in 0..pad {
            self.buf.push(0);
        }
    }

    /// Writes one octet (`byte`, `uint8`, `int8`), alignment 1.
    pub fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    /// Writes a `bool` as `0x00` / `0x01`, alignment 1.
    pub fn bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }

    /// Writes a `uint16`, alignment 2.
    pub fn u16(&mut self, v: u16) {
        self.align_valid(2);
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    /// Writes a `uint32`, alignment 4.
    pub fn u32(&mut self, v: u32) {
        self.align_valid(4);
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    /// Writes an `int32`, alignment 4.
    pub fn i32(&mut self, v: i32) {
        self.align_valid(4);
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    /// Writes a `float32`, alignment 4.
    ///
    /// The bit pattern is written unchanged, so a NaN elevation stays
    /// a NaN on the wire.
    pub fn f32(&mut self, v: f32) {
        self.align_valid(4);
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    /// Writes a `float64`, alignment 8.
    pub fn f64(&mut self, v: f64) {
        self.align_valid(8);
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    /// Writes raw octets with no length prefix and no alignment — the
    /// element run of a `uint8[]` after its count.
    pub fn raw(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    /// Writes a CDR `string`: a `u32` length **including** the terminating
    /// NUL, the bytes, then the NUL.
    ///
    /// # Errors
    ///
    /// [`CdrError::InteriorNul`] if `s` contains a NUL;
    /// [`CdrError::StringTooLong`] if `s.len() + 1` does not fit a `u32`.
    pub fn string(&mut self, field: &'static str, s: &str) -> Result<(), CdrError> {
        if let Some(at) = s.as_bytes().iter().position(|b| *b == 0) {
            return Err(CdrError::InteriorNul { field, at });
        }
        let with_nul = s
            .len()
            .checked_add(1)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or(CdrError::StringTooLong {
                field,
                len: s.len(),
            })?;
        self.u32(with_nul);
        self.raw(s.as_bytes());
        self.u8(0);
        Ok(())
    }

    /// Writes a sequence's `u32` element count.
    ///
    /// # Errors
    ///
    /// [`CdrError::SequenceTooLong`] if `len` does not fit a `u32`.
    pub fn seq_len(&mut self, field: &'static str, len: usize) -> Result<(), CdrError> {
        let n = u32::try_from(len).map_err(|_| CdrError::SequenceTooLong { field, len })?;
        self.u32(n);
        Ok(())
    }
}

/// The returned buffer is exactly what goes in a zenoh sample's payload; it
/// carries the encapsulation header and nothing else around the body.
///
/// # Errors
///
/// A [`CdrError`] when a string or sequence in `message` cannot be
/// represented — see that type. A `RosMessage` variant that
/// does not exist today has no verdict here; adding one breaks the match
/// rather than silently widening this sentence.
///
/// ```
/// use auga_core::Timestamp;
/// use auga_io::ros::{cdr, diagnostics, header, sink::RosMessage};
///
/// let msg = RosMessage::DiagnosticArray(diagnostics::diagnostic_array(
///     header(Timestamp::ORIGIN, "map").unwrap(),
///     Vec::new(),
/// ));
/// let bytes = cdr::encode(&msg).unwrap();
/// // encapsulation | sec | nanosec | len("map")+1 | "map\0" | status count
/// assert_eq!(&bytes[..4], &[0x00, 0x01, 0x00, 0x00]);
/// assert_eq!(bytes.len(), 4 + 4 + 4 + 4 + 4 + 4);
/// ```
pub fn encode(message: &RosMessage) -> Result<Vec<u8>, CdrError> {
    let mut w = CdrWriter::new();
    match message {
        RosMessage::GridMap(m) => write_grid_map(&mut w, m)?,
        RosMessage::PointCloud2(m) => write_point_cloud2(&mut w, m)?,
        RosMessage::DiagnosticArray(m) => write_diagnostic_array(&mut w, m)?,
    }
    Ok(w.into_bytes())
}

/// `std_msgs/msg/Header`: `builtin_interfaces/Time stamp`, `string frame_id`.
fn write_header(w: &mut CdrWriter, h: &Header) -> Result<(), CdrError> {
    if h.stamp.nanosec >= 1_000_000_000 {
        return Err(CdrError::InvalidTimeNanosec {
            nanosec: h.stamp.nanosec,
        });
    }
    w.i32(h.stamp.sec);
    w.u32(h.stamp.nanosec);
    w.string("header.frame_id", &h.frame_id)
}

/// `std_msgs/msg/MultiArrayLayout`.
fn write_layout(w: &mut CdrWriter, l: &MultiArrayLayout) -> Result<(), CdrError> {
    w.seq_len("layout.dim", l.dim.len())?;
    for d in &l.dim {
        w.string("layout.dim[].label", &d.label)?;
        w.u32(d.size);
        w.u32(d.stride);
    }
    w.u32(l.data_offset);
    Ok(())
}

/// `std_msgs/msg/Float32MultiArray`.
fn write_f32_multi_array(w: &mut CdrWriter, a: &Float32MultiArray) -> Result<(), CdrError> {
    write_layout(w, &a.layout)?;
    w.seq_len("data[]", a.data.len())?;
    for v in &a.data {
        w.f32(*v);
    }
    Ok(())
}

/// `grid_map_msgs/msg/GridMap`.
fn write_grid_map(w: &mut CdrWriter, m: &GridMap) -> Result<(), CdrError> {
    write_header(w, &m.header)?;
    // GridMapInfo: three float64 then geometry_msgs/Pose (7 × float64).
    w.f64(m.info.resolution);
    w.f64(m.info.length_x);
    w.f64(m.info.length_y);
    w.f64(m.info.pose.position.x);
    w.f64(m.info.pose.position.y);
    w.f64(m.info.pose.position.z);
    w.f64(m.info.pose.orientation.x);
    w.f64(m.info.pose.orientation.y);
    w.f64(m.info.pose.orientation.z);
    w.f64(m.info.pose.orientation.w);
    w.seq_len("layers", m.layers.len())?;
    for s in &m.layers {
        w.string("layers[]", s)?;
    }
    w.seq_len("basic_layers", m.basic_layers.len())?;
    for s in &m.basic_layers {
        w.string("basic_layers[]", s)?;
    }
    w.seq_len("data", m.data.len())?;
    for a in &m.data {
        write_f32_multi_array(w, a)?;
    }
    w.u16(m.outer_start_index);
    w.u16(m.inner_start_index);
    Ok(())
}

/// `sensor_msgs/msg/PointCloud2`.
fn write_point_cloud2(w: &mut CdrWriter, m: &PointCloud2) -> Result<(), CdrError> {
    write_header(w, &m.header)?;
    w.u32(m.height);
    w.u32(m.width);
    w.seq_len("fields", m.fields.len())?;
    for f in &m.fields {
        w.string("fields[].name", &f.name)?;
        w.u32(f.offset);
        w.u8(f.datatype);
        w.u32(f.count);
    }
    w.bool(m.is_bigendian);
    w.u32(m.point_step);
    w.u32(m.row_step);
    w.seq_len("data", m.data.len())?;
    w.raw(&m.data);
    w.bool(m.is_dense);
    Ok(())
}

/// `diagnostic_msgs/msg/DiagnosticStatus`.
fn write_diagnostic_status(w: &mut CdrWriter, s: &DiagnosticStatus) -> Result<(), CdrError> {
    w.u8(s.level);
    w.string("status[].name", &s.name)?;
    w.string("status[].message", &s.message)?;
    w.string("status[].hardware_id", &s.hardware_id)?;
    w.seq_len("status[].values", s.values.len())?;
    for kv in &s.values {
        w.string("status[].values[].key", &kv.key)?;
        w.string("status[].values[].value", &kv.value)?;
    }
    Ok(())
}

/// `diagnostic_msgs/msg/DiagnosticArray`.
fn write_diagnostic_array(w: &mut CdrWriter, m: &DiagnosticArray) -> Result<(), CdrError> {
    write_header(w, &m.header)?;
    w.seq_len("status", m.status.len())?;
    for s in &m.status {
        write_diagnostic_status(w, s)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ros::msg::{
        DiagnosticStatus, GridMapInfo, Header, KeyValue, MultiArrayDimension, MultiArrayLayout,
        Point, Pose, Quaternion, Time,
    };

    /// A default-constructed header: zero stamp, empty `frame_id` — exactly
    /// what `ros2 topic pub <type> "{}"` sends.
    fn default_header() -> Header {
        Header {
            stamp: Time { sec: 0, nanosec: 0 },
            frame_id: String::new(),
        }
    }

    /// Compares `got` against a payload captured off the wire, allowing
    /// disagreement **only** at `padding`.
    ///
    /// CDR does not constrain the value of a padding byte, and Fast-CDR (the
    /// serialiser behind `rmw_zenoh_cpp`) leaves whatever was in its buffer
    /// there — the captures below carry `6d 73 67` and `cf 6c 8b` in those
    /// slots. So the assertion is: same length, same bytes everywhere else,
    /// and `padding` is exactly the disagreeing set. The second half is what
    /// stops the allowance from being a licence: a padding index that happens
    /// to agree fails the test too.
    fn assert_matches_capture(got: &[u8], capture_hex: &str, padding: &[usize]) {
        let want: Vec<u8> = (0..capture_hex.len() / 2)
            .map(|i| u8::from_str_radix(&capture_hex[i * 2..i * 2 + 2], 16).unwrap())
            .collect();
        assert_eq!(got.len(), want.len(), "payload length");
        let differ: Vec<usize> = (0..want.len()).filter(|i| got[*i] != want[*i]).collect();
        assert_eq!(differ, padding, "disagreeing byte offsets");
    }

    // The oracle that is not this crate's own arithmetic: three payloads
    // serialised by `rmw_zenoh_cpp` 0.2.0 on ROS 2 Jazzy, captured off a
    // zenoh session. Each is a default-constructed message
    // from `ros2 topic pub <type> "{}"`.

    const CAPTURE_DIAGNOSTIC_ARRAY: &str = "0001000000000000000000000100000000cf6c8b00000000";

    const CAPTURE_POINT_CLOUD2: &str = concat!(
        "0001000000000000000000000100000000d9d38f000000000000000000000000001fe52c",
        "00000000000000000000000000"
    );

    const CAPTURE_GRID_MAP: &str = concat!(
        "00010000000000000000000001000000006d736700000000000000000000000000000000",
        "000000000000000000000000000000000000000000000000000000000000000000000000",
        "0000000000000000000000000000000000000000000000000000f03f0000000000000000",
        "0000000000000000"
    );

    #[test]
    fn default_diagnostic_array_reproduces_the_live_capture() {
        let msg = RosMessage::DiagnosticArray(DiagnosticArray {
            header: default_header(),
            status: Vec::new(),
        });
        let got = encode(&msg).unwrap();
        assert_eq!(got.len(), 24);
        assert_matches_capture(&got, CAPTURE_DIAGNOSTIC_ARRAY, &[17, 18, 19]);
    }

    #[test]
    fn default_point_cloud2_reproduces_the_live_capture() {
        let msg = RosMessage::PointCloud2(PointCloud2 {
            header: default_header(),
            height: 0,
            width: 0,
            fields: Vec::new(),
            is_bigendian: false,
            point_step: 0,
            row_step: 0,
            data: Vec::new(),
            is_dense: false,
        });
        let got = encode(&msg).unwrap();
        assert_eq!(got.len(), 49);
        // Two padding runs: after the empty `frame_id`, and after the
        // one-byte `is_bigendian` before `point_step`.
        assert_matches_capture(&got, CAPTURE_POINT_CLOUD2, &[17, 18, 19, 33, 34, 35]);
    }

    #[test]
    fn point_cloud2_bigendian_true_is_encoded_as_one() {
        let msg = RosMessage::PointCloud2(PointCloud2 {
            header: default_header(),
            height: 0,
            width: 0,
            fields: Vec::new(),
            is_bigendian: true,
            point_step: 0,
            row_step: 0,
            data: Vec::new(),
            is_dense: false,
        });
        let bytes = encode(&msg).unwrap();

        // Header ends at body offset 13; height, width and fields count end
        // at body offset 28, where is_bigendian is the next byte.
        assert_eq!(bytes[32], 1, "CDR bool true is encoded as byte one");
    }

    #[test]
    fn default_grid_map_reproduces_the_live_capture() {
        let msg = RosMessage::GridMap(GridMap {
            header: default_header(),
            info: GridMapInfo {
                resolution: 0.0,
                length_x: 0.0,
                length_y: 0.0,
                pose: Pose {
                    position: Point {
                        x: 0.0,
                        y: 0.0,
                        z: 0.0,
                    },
                    orientation: Quaternion::identity(),
                },
            },
            layers: Vec::new(),
            basic_layers: Vec::new(),
            data: Vec::new(),
            outer_start_index: 0,
            inner_start_index: 0,
        });
        let got = encode(&msg).unwrap();
        assert_eq!(got.len(), 116);
        assert_matches_capture(&got, CAPTURE_GRID_MAP, &[17, 18, 19]);
    }

    /// The control on the three tests above, and the reason they are not
    /// vacuous: the `GridMap` capture's 116 bytes are reachable **only** if
    /// alignment is measured from the body, not from the buffer. Aligning the
    /// first `float64` from the buffer origin would pad to buffer offset 24
    /// rather than 20 and put the message at 120 bytes.
    #[test]
    fn alignment_origin_is_the_body_not_the_buffer() {
        let mut w = CdrWriter::new();
        w.u8(1); // body 0..1, buffer 4..5
        w.f64(0.0); // body pads 1 -> 8, seven bytes
        assert_eq!(w.body_len(), 16);
        assert_eq!(w.into_bytes().len(), 20);
        // Had the origin been the buffer start, buffer offset 5 would have
        // padded 5 -> 8, three bytes, and the buffer would be 16 long. The
        // two origins disagree by exactly four bytes here, which is why this
        // shape is the discriminator and `w.u32(0); w.f64(0.0)` is not: at
        // body offset 4 both origins pad to 8.
    }

    #[test]
    fn every_capture_begins_with_the_cdr_le_encapsulation() {
        for hex in [
            CAPTURE_DIAGNOSTIC_ARRAY,
            CAPTURE_POINT_CLOUD2,
            CAPTURE_GRID_MAP,
        ] {
            assert_eq!(&hex[..8], "00010000");
        }
        assert_eq!(CDR_LE_ENCAPSULATION, [0x00, 0x01, 0x00, 0x00]);
        assert_eq!(ENCAPSULATION_LEN, CDR_LE_ENCAPSULATION.len());
    }

    #[test]
    fn a_string_length_includes_its_nul() {
        let mut w = CdrWriter::new();
        w.string("f", "map").unwrap();
        let b = w.into_bytes();
        assert_eq!(&b[4..8], &4_u32.to_le_bytes(), "3 bytes + NUL");
        assert_eq!(&b[8..12], b"map\0");
        assert_eq!(b.len(), 12);
    }

    #[test]
    fn an_empty_string_is_one_byte_of_nul_behind_a_length_of_one() {
        let mut w = CdrWriter::new();
        w.string("f", "").unwrap();
        let b = w.into_bytes();
        assert_eq!(&b[4..8], &1_u32.to_le_bytes());
        assert_eq!(b[8], 0);
        assert_eq!(b.len(), 9);
    }

    #[test]
    fn an_interior_nul_is_refused_and_the_same_text_without_one_is_not() {
        let mut w = CdrWriter::new();
        assert_eq!(
            w.string("status[].name", "a\0b"),
            Err(CdrError::InteriorNul {
                field: "status[].name",
                at: 1
            })
        );
        // The control: refusal is about the NUL, not about the field or the
        // length.
        let mut w = CdrWriter::new();
        assert_eq!(w.string("status[].name", "ab"), Ok(()));
    }

    #[test]
    fn a_nan_elevation_survives_bit_exactly() {
        let a = Float32MultiArray {
            layout: MultiArrayLayout {
                dim: Vec::new(),
                data_offset: 0,
            },
            data: vec![f32::NAN, 1.5],
        };
        let mut w = CdrWriter::new();
        write_f32_multi_array(&mut w, &a).unwrap();
        let b = w.into_bytes();
        // body: dim count (4) + data_offset (4) + data count (4) + 2 f32
        assert_eq!(b.len(), 4 + 12 + 8);
        let first = f32::from_le_bytes(b[16..20].try_into().unwrap());
        assert!(first.is_nan(), "NaN must not be normalised away");
        assert_eq!(
            &b[16..20],
            &f32::NAN.to_le_bytes(),
            "the exact NaN bit pattern"
        );
        assert_eq!(f32::from_le_bytes(b[20..24].try_into().unwrap()), 1.5);
    }

    #[test]
    fn a_populated_diagnostic_array_matches_the_hand_computed_layout() {
        // A representative diagnostic message encodes to 60 bytes with a live
        // `rmw_zenoh_cpp` publisher.

        let msg = RosMessage::DiagnosticArray(DiagnosticArray {
            header: default_header(),
            status: vec![DiagnosticStatus {
                level: 0,
                name: "e2".to_owned(),
                message: "probe".to_owned(),
                hardware_id: String::new(),
                values: Vec::new(),
            }],
        });
        let b = encode(&msg).unwrap();
        assert_eq!(b.len(), 60, "expected serialized diagnostic length");
        // Spot the field boundaries the layout predicts.
        assert_eq!(&b[20..24], &1_u32.to_le_bytes(), "status count");
        assert_eq!(b[24], 0, "level");
        assert_eq!(&b[28..32], &3_u32.to_le_bytes(), "len(\"e2\") + NUL");
        assert_eq!(&b[32..35], b"e2\0");
        assert_eq!(&b[36..40], &6_u32.to_le_bytes(), "len(\"probe\") + NUL");
        assert_eq!(&b[40..46], b"probe\0");
        assert_eq!(&b[48..52], &1_u32.to_le_bytes(), "empty hardware_id");
        assert_eq!(&b[56..60], &0_u32.to_le_bytes(), "values count");
    }

    #[test]
    fn a_key_value_sequence_is_a_count_then_two_strings_each() {
        let msg = RosMessage::DiagnosticArray(DiagnosticArray {
            header: Header {
                stamp: Time { sec: 1, nanosec: 2 },
                frame_id: "map".to_owned(),
            },
            status: vec![DiagnosticStatus {
                level: 2,
                name: "n".to_owned(),
                message: "m".to_owned(),
                hardware_id: String::new(),
                values: vec![KeyValue::new("k", "v")],
            }],
        });
        let b = encode(&msg).unwrap();
        assert_eq!(&b[4..8], &1_i32.to_le_bytes());
        assert_eq!(&b[8..12], &2_u32.to_le_bytes());
        assert_eq!(&b[12..16], &4_u32.to_le_bytes());
        assert_eq!(&b[16..20], b"map\0");
        assert_eq!(&b[20..24], &1_u32.to_le_bytes(), "status count");
        assert_eq!(b[24], 2, "level");
        assert_eq!(&b[28..32], &2_u32.to_le_bytes(), "len(\"n\") + NUL");
        assert_eq!(&b[32..34], b"n\0");
        assert_eq!(&b[36..40], &2_u32.to_le_bytes(), "len(\"m\") + NUL");
        assert_eq!(&b[40..42], b"m\0");
        assert_eq!(&b[44..48], &1_u32.to_le_bytes(), "empty hardware_id");
        assert_eq!(&b[52..56], &1_u32.to_le_bytes(), "values count");
        assert_eq!(&b[56..60], &2_u32.to_le_bytes(), "len(\"k\") + NUL");
        assert_eq!(&b[60..62], b"k\0");
        assert_eq!(&b[64..68], &2_u32.to_le_bytes(), "len(\"v\") + NUL");
        assert_eq!(&b[68..70], b"v\0");
        assert_eq!(b.len(), 70);
    }

    #[test]
    fn cdr_refuses_time_nanoseconds_outside_one_second() {
        let mut header = default_header();
        header.stamp.nanosec = 1_000_000_000;
        let msg = DiagnosticArray {
            header,
            status: Vec::new(),
        };

        assert_eq!(
            encode(&RosMessage::DiagnosticArray(msg)),
            Err(CdrError::InvalidTimeNanosec {
                nanosec: 1_000_000_000,
            })
        );

        let mut header = default_header();
        header.stamp.nanosec = 999_999_999;
        assert!(
            encode(&RosMessage::DiagnosticArray(DiagnosticArray {
                header,
                status: Vec::new(),
            }))
            .is_ok()
        );
    }

    #[test]
    fn a_multi_array_dimension_writes_label_size_stride_in_that_order() {
        let a = Float32MultiArray {
            layout: MultiArrayLayout {
                dim: vec![MultiArrayDimension {
                    label: "column_index".to_owned(),
                    size: 3,
                    stride: 6,
                }],
                data_offset: 0,
            },
            data: vec![0.5],
        };
        let mut w = CdrWriter::new();
        write_f32_multi_array(&mut w, &a).unwrap();
        let b = w.into_bytes();
        assert_eq!(&b[4..8], &1_u32.to_le_bytes(), "dim count");
        assert_eq!(&b[8..12], &13_u32.to_le_bytes(), "12 + NUL");
        assert_eq!(&b[12..25], b"column_index\0");
        assert_eq!(&b[28..32], &3_u32.to_le_bytes(), "size");
        assert_eq!(&b[32..36], &6_u32.to_le_bytes(), "stride");
        assert_eq!(&b[36..40], &0_u32.to_le_bytes(), "data_offset");
        assert_eq!(&b[40..44], &1_u32.to_le_bytes(), "data count");
        assert_eq!(f32::from_le_bytes(b[44..48].try_into().unwrap()), 0.5);
    }

    #[test]
    fn a_uint8_sequence_is_a_count_then_unaligned_octets() {
        let msg = RosMessage::PointCloud2(PointCloud2 {
            header: default_header(),
            height: 1,
            width: 1,
            fields: Vec::new(),
            is_bigendian: false,
            point_step: 3,
            row_step: 3,
            data: vec![0xAA, 0xBB, 0xCC],
            is_dense: true,
        });
        let b = encode(&msg).unwrap();
        assert_eq!(&b[44..48], &3_u32.to_le_bytes(), "data count");
        assert_eq!(&b[48..51], &[0xAA, 0xBB, 0xCC], "no per-octet alignment");
        assert_eq!(b[51], 1, "is_dense follows immediately");
        assert_eq!(b.len(), 52);
    }

    #[test]
    fn padding_bytes_this_encoder_writes_are_zero() {
        let mut w = CdrWriter::new();
        w.u8(0xFF);
        w.f64(0.0);
        let b = w.into_bytes();
        assert_eq!(&b[5..12], &[0; 7], "seven zero pad bytes");
    }

    #[test]
    fn align_to_one_and_zero_are_no_ops() {
        let mut w = CdrWriter::new();
        w.u8(1);
        assert_eq!(w.align_to(1), Ok(()));
        assert_eq!(w.align_to(0), Ok(()));
        assert_eq!(w.body_len(), 1);
    }

    #[test]
    fn align_to_accepts_only_cdr_alignments() {
        let mut w = CdrWriter::new();
        w.u8(1);
        assert_eq!(w.align_to(1), Ok(()));
        assert_eq!(w.body_len(), 1);

        for align in [3, 16, usize::MAX] {
            let before = w.clone().into_bytes();
            assert_eq!(
                w.align_to(align),
                Err(CdrError::UnsupportedAlignment { align })
            );
            assert_eq!(w.clone().into_bytes(), before, "align={align}");
        }

        assert_eq!(w.align_to(2), Ok(()));
        assert_eq!(w.body_len(), 2);
        assert_eq!(w.align_to(4), Ok(()));
        assert_eq!(w.body_len(), 4);
        assert_eq!(w.align_to(8), Ok(()));
        assert_eq!(w.body_len(), 8);
    }
}
