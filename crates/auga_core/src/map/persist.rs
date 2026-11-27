//! Map persistence: [`Map::save`] / [`Map::load`] over the
//! `std::io` [`Write`](io::Write)/[`Read`](io::Read) *traits*.
//!
//! Map persistence lets a multi-session campaign resume from a saved map.
//! This module serialises [`Map`] bytes; the caller chooses their destination.
//! The API uses `Read` and `Write` only, with no filesystem paths, async
//! operations, network access or clock. The `persist` feature also excludes
//! these APIs from `--no-default-features` and wasm32 builds.
//!
//! # Loading a prior
//!
//! A load uses the caller's current geometry and expected source provenance.
//! It checks both before returning the map:
//!
//! - **Provenance mismatch rejects.** A stored voxel size, truncation or
//!   bounds that disagrees with the caller's current [`MapParams`] is an
//!   error. The map is not resampled or reinterpreted. The stored
//!   [`MapSourceProvenance`] must also match what the caller expects. It
//!   identifies the sessions, calibrations and session-time spans that built
//!   the map.
//! - **Weights are attenuated.** Every loaded fusion weight is scaled by an
//!   explicit [`AttenuationFactor`]. There is no default or implicit 1.0,
//!   so loading at full weight requires a caller decision.
//!
//! # Format v2 (versioned, all multi-byte fields little-endian)
//!
//! A stream is `header · session-span records · block records · checksum`.
//! Sizes are fixed, so every read is length-checked and truncated input
//! fails with [`PersistError::TruncatedInput`] — never a partial map.
//!
//! Version 2 added the session-span count and records. Apart from
//! the version field, the first 117 header bytes and the block records are
//! byte-for-byte those version 1 wrote. A version-1 stream carries no
//! source provenance, which is required, so it is refused with
//! [`PersistError::MissingSourceProvenance`] as soon as its version field
//! is read.
//!
//! ## Header (125 bytes)
//!
//! | Offset | Bytes | Content |
//! |---|---|---|
//! | 0 | 8 | magic `b"AUGAMAP\0"` |
//! | 8 | 4 | format version as `u32` (this module writes [`FORMAT_VERSION`] = 2) |
//! | 12 | 4 | `voxel_size` as `f32` bit pattern |
//! | 16 | 4 | `truncation_voxels` as `f32` bit pattern |
//! | 20 | 1 | bounds flag: `0` unbounded, `1` bounded; other values reject |
//! | 21 | 12 | bounds minimum corner, 3 × `f32` bit pattern (+0.0 when unbounded) |
//! | 33 | 12 | bounds maximum corner, 3 × `f32` bit pattern (+0.0 when unbounded) |
//! | 45 | 32 | [`ConfigHash`] of the map config |
//! | 77 | 32 | [`MapStateHash`] of the saved map, before attenuation |
//! | 109 | 8 | block count as `u64` |
//! | 117 | 8 | session-span count as `u64` |
//!
//! ## Session-span record (144 bytes each, ascending stream-hash order)
//!
//! One record per [`SessionSpan`] of the [`MapSourceProvenance`], in its
//! canonical order (strictly ascending session stream hash, compared as
//! bytes — the same order as comparing the lowercase hex). Each
//! [`SessionIdentity`] hash is stored as the 32 bytes its 64 lowercase hex
//! characters encode, so a record has exactly one encoding.
//!
//! | Offset | Bytes | Content |
//! |---|---|---|
//! | 0 | 32 | session stream hash ([`SessionIdentity::stream_hash`]) |
//! | 32 | 32 | session config hash ([`SessionIdentity::config_hash`]) |
//! | 64 | 32 | session calibration hash ([`SessionIdentity::calibration_hash`]) |
//! | 96 | 32 | [`SessionSpan::calibration_hash`] |
//! | 128 | 8 | [`SessionSpan::start`] as `i64` session-time nanoseconds |
//! | 136 | 8 | [`SessionSpan::end`] as `i64` session-time nanoseconds |
//!
//! ## Block record (5144 bytes each, ascending [`BlockId`] order)
//!
//! The persisted-only fields follow:
//!
//! | Offset | Bytes | Content |
//! |---|---|---|
//! | 0 | 12 | `BlockId` `x`,`y`,`z` as `i32` |
//! | 12 | 1024 | 512 × `sdf` as `i16`, x-fastest linear order |
//! | 1036 | 1024 | 512 × `weight` as `u16`, x-fastest linear order |
//! | 2060 | 1024 | 512 × `m2` as `u16`, x-fastest linear order |
//! | 3084 | 512 | 512 × `sources` as `u8`, x-fastest linear order |
//! | 3596 | 1536 | 512 × `rgb` as `[u8; 3]`, x-fastest linear order |
//! | 5132 | 8 | [`BlockMeta::last_update`](super::BlockMeta::last_update) as `i64` nanoseconds |
//! | 5140 | 4 | [`BlockMeta::obs_count`](super::BlockMeta::obs_count) as `u32` |
//!
//! [`BlockState`](super::BlockState) is *not* serialised: formats v1 and
//! v2 define every persisted block as `Active` (the only state that
//! exists). A new block state is a format change and requires a version
//! bump.
//!
//! ## Checksum (32 bytes)
//!
//! BLAKE3 over every preceding byte of the stream (header, session-span
//! records and block records). The header's state-hash field is
//! additionally re-verified against the *reconstructed* map, so a layout
//! drift between writer and reader cannot pass silently either.
//! The checksum covers bytes; it does not replace header validation. `load`
//! validates the magic, version and header fields before reading the records
//! and checksum trailer, and compares each session-span record with the
//! expected one as it is read, so an invalid header or a provenance
//! mismatch returns its specific error even when its changed bytes would
//! also make the checksum differ. The checksum detects accidental
//! corruption; it is not an authenticity check.
//!
//! # Loading behavior
//!
//! - **Only `weight` is attenuated.** `m2` (the Welford spread accumulator)
//!   is stored and restored verbatim; since per-voxel variance is derived
//!   as `M2 / W`, attenuating `W` alone *inflates* the prior's variance by
//!   `1 / factor` — exactly the "less certain than when it was measured"
//!   semantics a prior should have. Scaling `m2` too would preserve the
//!   old confidence and defeat the attenuation.
//! - **Meta does not participate in attenuation.** `last_update` and
//!   `obs_count` are restored verbatim as the historical record of *how*
//!   the prior was built; attenuation is expressed solely through weights.
//!   Note `last_update` is a *previous session's* timeline instant — a
//!   consumer comparing it against the current session's clock must treat
//!   it as prior-session provenance, not freshness.
//! - **Trailing bytes are not read.** `load` consumes exactly the
//!   `header · records · checksum` bytes and leaves the reader positioned
//!   after them, so a map may be embedded in a larger stream.
//! - **The config hash is recorded, not enforced.** [`Map::load`] rejects on
//!   *geometric* disagreement (voxel size, truncation, bounds — the fields
//!   that would reinterpret stored bytes). A resumed campaign may
//!   legitimately run under an updated config; the caller inspects
//!   [`MapProvenance::config_hash`] and applies its own policy.
//! - **Source spans are session time.** [`SessionSpan::start`] and
//!   [`SessionSpan::end`] are instants on that session's own monotonic
//!   [`Timestamp`] timeline — never wall-clock and never Motive host time. Spans of different sessions are not comparable with each
//!   other, which is why each span names its session.
//! - **An empty source provenance is valid.** It states that no recorded
//!   session contributed (a synthetic or hand-built map); it is still
//!   saved, checked and returned like any other.
//!
//! # Example
//!
//! ```
//! use auga_core::config::ConfigHash;
//! use auga_core::ground_truth::SessionIdentity;
//! use auga_core::Timestamp;
//! use auga_core::map::{
//!     AttenuationFactor, BlockId, Map, MapParams, MapSourceProvenance, SessionSpan,
//! };
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let params = MapParams {
//!     voxel_size: 0.05,
//!     truncation_voxels: 4.0,
//!     block_capacity: 8,
//!     bounds: None,
//! };
//! let mut map = Map::new(params)?;
//! map.allocate(BlockId::new(1, 2, 3), Timestamp::ORIGIN)?;
//!
//! // The one session that built the map, the calibration it was fused
//! // under, and the session-time span it covered.
//! let source = MapSourceProvenance::new(vec![SessionSpan {
//!     session: SessionIdentity {
//!         config_hash: "c0".repeat(32),
//!         calibration_hash: "ca".repeat(32),
//!         stream_hash: "5e".repeat(32),
//!     },
//!     calibration_hash: [0xca; 32],
//!     start: Timestamp::ORIGIN,
//!     end: Timestamp::from_nanos(30_000_000_000),
//! }])?;
//!
//! let config_hash = ConfigHash::from_bytes([7; 32]);
//! let mut bytes = Vec::new();
//! map.save(&mut bytes, config_hash, &source)?;
//!
//! // Resuming at full weight is legal, but must be *stated*.
//! let factor = AttenuationFactor::new(1.0)?;
//! let (loaded, provenance) = Map::load(bytes.as_slice(), &params, &source, factor)?;
//! assert_eq!(loaded.state_hash(), map.state_hash());
//! assert_eq!(provenance.state_hash, map.state_hash());
//! assert_eq!(provenance.config_hash, config_hash);
//! assert_eq!(provenance.source, source);
//!
//! // A map expected from a different source is refused, not reinterpreted.
//! let other = MapSourceProvenance::new(Vec::new())?;
//! assert!(Map::load(bytes.as_slice(), &params, &other, factor).is_err());
//! # Ok(())
//! # }
//! ```

use std::io;

use crate::config::ConfigHash;
use crate::ground_truth::SessionIdentity;
use crate::time::Timestamp;

use super::index::VOXELS_PER_BLOCK;
use super::{Aabb, BlockId, Map, MapError, MapParams, MapStateHash, Voxel, VoxelIndex};

/// The map stream magic: `b"AUGAMAP\0"`.
pub const MAGIC: [u8; 8] = *b"AUGAMAP\0";

/// The format version this module writes; the only version it reads.
///
/// Version 2 added the required source provenance; version 1 is
/// refused with [`PersistError::MissingSourceProvenance`].
pub const FORMAT_VERSION: u32 = 2;

/// The format version that predates source provenance.
const VERSION_WITHOUT_PROVENANCE: u32 = 1;

/// Bytes of the magic and version prefix, read and checked before the rest
/// of the header, so a stream of another version is refused by its version
/// even when it ends before a version-2 header would.
const PREFIX_BYTES: usize = 8 + 4;

/// Header size in bytes (see the [module docs](self) for the layout).
const HEADER_BYTES: usize = PREFIX_BYTES + 4 + 4 + 1 + 12 + 12 + 32 + 32 + 8 + 8;

/// One session-span record: stream, config and calibration hashes of the
/// session, the span's calibration hash, then `start` and `end`.
const SPAN_BYTES: usize = 32 + 32 + 32 + 32 + 8 + 8;

/// The session-span record's fields in stored order, with their sizes —
/// names the first field that differs on a provenance mismatch.
const SPAN_FIELDS: [(&str, usize); 6] = [
    ("session.stream_hash", 32),
    ("session.config_hash", 32),
    ("session.calibration_hash", 32),
    ("calibration_hash", 32),
    ("start", 8),
    ("end", 8),
];

/// Byte length of hashed block state: a 12-byte block ID plus seven bytes per voxel.
const STATE_RECORD_BYTES: usize = 12 + VOXELS_PER_BLOCK * (2 + 2 + 2 + 1);

/// Byte length of one stored block record, including voxel RGB and metadata.
const RECORD_BYTES: usize = STATE_RECORD_BYTES + VOXELS_PER_BLOCK * 3 + 8 + 4;

/// Errors from [`Map::save`] / [`Map::load`].
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum PersistError {
    /// The underlying reader or writer failed.
    #[error("i/o failure: {0}")]
    Io(#[from] io::Error),
    /// The input ended before the named part of the stream was complete.
    /// The map under construction is discarded — never a partial map.
    #[error("truncated input while reading {what}")]
    TruncatedInput {
        /// Which part of the stream was cut short.
        what: &'static str,
    },
    /// The stream does not start with the map magic — not a map stream.
    #[error("bad magic: not an auga map stream")]
    BadMagic,
    /// The stream declares a format version this build cannot read.
    #[error("unsupported map format version {found} (supported: {FORMAT_VERSION})")]
    UnsupportedVersion {
        /// The version the stream declared.
        found: u32,
    },
    /// The stream is format version 1, which carries no source provenance.
    /// Provenance is required since version 2, and a version-1
    /// map's sessions, calibration and spans cannot be recovered from its
    /// bytes, so it is refused rather than loaded without them.
    #[error(
        "map format version {found} lacks the required source provenance \
         (supported: {FORMAT_VERSION})"
    )]
    MissingSourceProvenance {
        /// The version the stream declared.
        found: u32,
    },
    /// A header field failed validation (e.g. a non-finite voxel size or
    /// an invalid bounds flag).
    #[error("invalid header: {what}")]
    InvalidHeader {
        /// What was wrong.
        what: &'static str,
    },
    /// The stored voxel size disagrees with the current config. The map is
    /// rejected, never resampled.
    #[error("voxel size mismatch: stored {stored}, expected {expected}")]
    VoxelSizeMismatch {
        /// Voxel size recorded in the stream, metres.
        stored: f32,
        /// Voxel size of the caller's current [`MapParams`].
        expected: f32,
    },
    /// The stored truncation distance (in voxels) disagrees with the
    /// current config. Stored `sdf` values are normalised by the
    /// truncation, so a different truncation would silently reinterpret
    /// every distance — rejected.
    #[error("truncation mismatch: stored {stored} voxels, expected {expected}")]
    TruncationMismatch {
        /// Truncation recorded in the stream, in voxels.
        stored: f32,
        /// Truncation of the caller's current [`MapParams`], in voxels.
        expected: f32,
    },
    /// The stored bounds disagree with the current config (including
    /// bounded vs unbounded). Rejected, never clipped or resampled.
    #[error("bounds mismatch: stored {stored:?}, expected {expected:?}")]
    BoundsMismatch {
        /// Bounds recorded in the stream.
        stored: Option<Aabb>,
        /// Bounds of the caller's current [`MapParams`].
        expected: Option<Aabb>,
    },
    /// The stream holds more blocks than the caller's configured
    /// `block_capacity` can accept.
    #[error("stored block count {stored} exceeds configured capacity {capacity}")]
    CapacityExceeded {
        /// Block count recorded in the stream.
        stored: u64,
        /// The caller's configured block capacity.
        capacity: usize,
    },
    /// Block records are not in strictly ascending [`BlockId`] order (the
    /// canonical order the writer emits); covers duplicates.
    #[error("non-canonical block order at record {index}")]
    NonCanonicalOrder {
        /// Zero-based index of the offending record.
        index: usize,
    },
    /// The map model rejected a stored block (e.g. a block outside the
    /// stream's own declared bounds — corrupt input).
    #[error("map rejected a stored block: {0}")]
    Map(#[from] MapError),
    /// The stream's trailing BLAKE3 checksum does not match its bytes —
    /// corrupt input.
    #[error("stream checksum mismatch: corrupt input")]
    ChecksumMismatch,
    /// The stored state hash differs from the hash recomputed from loaded blocks.
    #[error("state hash mismatch: stored {stored}, recomputed {computed}")]
    StateHashMismatch {
        /// The state hash recorded in the header.
        stored: MapStateHash,
        /// The state hash recomputed from the reconstructed blocks.
        computed: MapStateHash,
    },
    /// The attenuation factor is not finite or not in `[0, 1]`.
    #[error("attenuation factor must be finite and in [0, 1], got {got}")]
    InvalidAttenuation {
        /// The rejected value.
        got: f32,
    },
    /// A [`SessionSpan`]'s session identity hash is not 64 lowercase
    /// hexadecimal characters, so it has no canonical 32-byte encoding.
    #[error("session span {index}: {field} must be 64 lowercase hexadecimal characters")]
    InvalidSessionIdentity {
        /// Zero-based index of the offending span.
        index: usize,
        /// The offending hash, e.g. `session.stream_hash`.
        field: &'static str,
    },
    /// A [`SessionSpan`] starts after it ends.
    #[error("session span {index} starts at {start:?}, after its end {end:?}")]
    InvertedSessionSpan {
        /// Zero-based index of the offending span.
        index: usize,
        /// The span's start, session time.
        start: Timestamp,
        /// The span's end, session time.
        end: Timestamp,
    },
    /// The session spans are not in ascending session stream-hash order:
    /// span `index` sorts before the span preceding it.
    #[error("session span {index} is out of stream-hash order")]
    UnsortedSessionSpans {
        /// Zero-based index of the first out-of-order span.
        index: usize,
    },
    /// Span `index` names the same session (stream hash) as the span
    /// preceding it; a session contributes at most one span.
    #[error("session span {index} repeats the previous span's session")]
    DuplicateSessionSpan {
        /// Zero-based index of the repeated span.
        index: usize,
    },
    /// The stream records a different number of session spans than the
    /// caller's expected [`MapSourceProvenance`]. Rejected.
    #[error("source provenance mismatch: stored {stored} session spans, expected {expected}")]
    SessionSpanCountMismatch {
        /// Span count recorded in the stream.
        stored: u64,
        /// Span count of the caller's expected provenance.
        expected: usize,
    },
    /// A stored session span differs from the caller's expected one.
    /// Rejected.
    #[error("source provenance mismatch: session span {index} differs in {field}")]
    SessionSpanMismatch {
        /// Zero-based index of the first differing span.
        index: usize,
        /// The first differing field, e.g. `session.stream_hash` or `end`.
        field: &'static str,
    },
}

/// One recorded session's contribution to a map: which session,
/// the calibration its observations were fused under, and the span of that
/// session's own time it covered.
///
/// `start` and `end` are monotonic [`Timestamp`]s on the named session's
/// timeline — never wall-clock and never Motive host time; spans of two
/// sessions are not comparable. Validation (hash form, `start <= end`,
/// order) happens when spans are assembled into a [`MapSourceProvenance`].
#[derive(Debug, Clone, PartialEq)]
pub struct SessionSpan {
    /// The session's identity: its recorded config and calibration hashes
    /// and its stream hash, each 64 lowercase hex characters.
    pub session: SessionIdentity,
    /// The 32-byte hash, in the form a session header records, of the
    /// calibration this session's observations were fused into the map
    /// under.
    pub calibration_hash: [u8; 32],
    /// First session-time instant that contributed, inclusive.
    pub start: Timestamp,
    /// Last session-time instant that contributed, inclusive.
    pub end: Timestamp,
}

/// The sessions a map was built from: what [`Map::save`] records,
/// [`Map::load`] checks against the caller's expectation, and
/// [`MapProvenance::source`] returns.
///
/// Construction validates; an invalid provenance is unrepresentable. The
/// spans are kept exactly as given, which must already be the canonical
/// order: strictly ascending session stream hash.
///
/// ```
/// use auga_core::ground_truth::SessionIdentity;
/// use auga_core::map::{MapSourceProvenance, PersistError, SessionSpan};
/// use auga_core::Timestamp;
///
/// let span = |stream: &str, start, end| SessionSpan {
///     session: SessionIdentity {
///         config_hash: "c0".repeat(32),
///         calibration_hash: "ca".repeat(32),
///         stream_hash: stream.repeat(32),
///     },
///     calibration_hash: [0xca; 32],
///     start: Timestamp::from_nanos(start),
///     end: Timestamp::from_nanos(end),
/// };
/// let ok = MapSourceProvenance::new(vec![span("01", 0, 5), span("02", 0, 9)])?;
/// assert_eq!(ok.spans().len(), 2);
/// assert!(matches!(
///     MapSourceProvenance::new(vec![span("02", 0, 9), span("01", 0, 5)]),
///     Err(PersistError::UnsortedSessionSpans { index: 1 })
/// ));
/// assert!(matches!(
///     MapSourceProvenance::new(vec![span("01", 9, 5)]),
///     Err(PersistError::InvertedSessionSpan { index: 0, .. })
/// ));
/// # Ok::<(), PersistError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct MapSourceProvenance {
    spans: Vec<SessionSpan>,
}

impl MapSourceProvenance {
    /// A validated source provenance. An empty `spans` is valid: no
    /// recorded session contributed.
    ///
    /// # Errors
    ///
    /// For the first span, in order, that fails:
    /// [`PersistError::InvalidSessionIdentity`] when a session hash is not
    /// 64 lowercase hex characters; [`PersistError::InvertedSessionSpan`]
    /// when `start > end`; [`PersistError::DuplicateSessionSpan`] when it
    /// repeats the previous span's stream hash;
    /// [`PersistError::UnsortedSessionSpans`] when its stream hash sorts
    /// before the previous one.
    pub fn new(spans: Vec<SessionSpan>) -> Result<Self, PersistError> {
        let mut previous: Option<[u8; 32]> = None;
        for (index, span) in spans.iter().enumerate() {
            let record = encode_span(index, span)?;
            if span.start > span.end {
                return Err(PersistError::InvertedSessionSpan {
                    index,
                    start: span.start,
                    end: span.end,
                });
            }
            let stream: [u8; 32] = take(&record, &mut 0);
            if let Some(previous) = previous {
                match previous.cmp(&stream) {
                    std::cmp::Ordering::Less => {}
                    std::cmp::Ordering::Equal => {
                        return Err(PersistError::DuplicateSessionSpan { index });
                    }
                    std::cmp::Ordering::Greater => {
                        return Err(PersistError::UnsortedSessionSpans { index });
                    }
                }
            }
            previous = Some(stream);
        }
        Ok(Self { spans })
    }

    /// The spans, in canonical (ascending stream-hash) order.
    #[must_use]
    pub fn spans(&self) -> &[SessionSpan] {
        &self.spans
    }
}

/// Decodes 64 lowercase hex characters into 32 bytes; anything else —
/// another length, an uppercase digit, a non-hex byte — is `None`, so each
/// accepted text has exactly one encoding.
fn decode_hex32(text: &str) -> Option<[u8; 32]> {
    fn nibble(c: u8) -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            _ => None,
        }
    }
    let text = text.as_bytes();
    if text.len() != 64 {
        return None;
    }
    let mut out = [0_u8; 32];
    for (byte, pair) in out.iter_mut().zip(text.chunks_exact(2)) {
        let [high, low] = pair else {
            return None;
        };
        *byte = (nibble(*high)? << 4) | nibble(*low)?;
    }
    Some(out)
}

/// Encodes span `index` into its canonical 144-byte record (layout in the
/// [module docs](self)).
fn encode_span(index: usize, span: &SessionSpan) -> Result<[u8; SPAN_BYTES], PersistError> {
    let hash = |field, text: &str| {
        decode_hex32(text).ok_or(PersistError::InvalidSessionIdentity { index, field })
    };
    let stream = hash("session.stream_hash", &span.session.stream_hash)?;
    let config = hash("session.config_hash", &span.session.config_hash)?;
    let calibration = hash("session.calibration_hash", &span.session.calibration_hash)?;
    let mut record = [0_u8; SPAN_BYTES];
    let mut at = 0;
    put(&mut record, &mut at, &stream);
    put(&mut record, &mut at, &config);
    put(&mut record, &mut at, &calibration);
    put(&mut record, &mut at, &span.calibration_hash);
    put(&mut record, &mut at, &span.start.as_nanos().to_le_bytes());
    put(&mut record, &mut at, &span.end.as_nanos().to_le_bytes());
    Ok(record)
}

/// The first field, in stored order, in which two span records differ.
fn first_differing_field(
    stored: &[u8; SPAN_BYTES],
    expected: &[u8; SPAN_BYTES],
) -> Option<&'static str> {
    let mut at = 0;
    for (field, len) in SPAN_FIELDS {
        let end = at + len;
        if stored.get(at..end) != expected.get(at..end) {
            return Some(field);
        }
        at = end;
    }
    None
}

/// The weight-attenuation factor applied to a loaded prior.
///
/// A validated fraction in `[0, 1]`. There is no `Default` implementation
/// or implicit 1.0, so the caller chooses the load weight explicitly.
/// `1.0` resumes at full weight; `0.0` keeps the geometry record and sets
/// every weight to 0, making every voxel unobserved.
///
/// # Rounding and the floor rule
///
/// An attenuated weight is `round(w · factor)` computed in `f64`, rounding
/// to nearest with ties away from zero (inputs are non-negative, so ties
/// round up). The result is **floored at 1 for every nonzero input weight
/// when the factor is nonzero**. A weight of 0 means the voxel was never
/// observed ([`Voxel::weight`]). Rounding a small nonzero weight to 0 would
/// erase that observation, so the floor preserves it at the minimum
/// representable confidence. `factor == 0` explicitly discards all prior
/// confidence.
///
/// ```
/// use auga_core::map::AttenuationFactor;
/// let f = AttenuationFactor::new(0.5)?;
/// assert_eq!(f.apply(1000), 500);
/// assert_eq!(f.apply(3), 2, "1.5 rounds half away from zero");
/// assert_eq!(f.apply(1), 1, "floored: nonzero stays nonzero");
/// assert_eq!(f.apply(0), 0, "unobserved stays unobserved");
/// assert_eq!(AttenuationFactor::new(0.0)?.apply(9), 0, "factor 0 discards");
/// assert!(AttenuationFactor::new(1.5).is_err());
/// # Ok::<(), auga_core::map::PersistError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttenuationFactor(f32);

impl AttenuationFactor {
    /// A validated factor.
    ///
    /// # Errors
    ///
    /// [`PersistError::InvalidAttenuation`] unless `factor` is finite and
    /// `0.0 <= factor <= 1.0`.
    pub fn new(factor: f32) -> Result<Self, PersistError> {
        if factor.is_finite() && (0.0..=1.0).contains(&factor) {
            Ok(Self(factor))
        } else {
            Err(PersistError::InvalidAttenuation { got: factor })
        }
    }

    /// The validated factor value.
    #[must_use]
    pub const fn get(self) -> f32 {
        self.0
    }

    /// Applies the factor to one fusion weight (rounding and floor rule in
    /// the [type docs](Self)).
    #[must_use]
    pub fn apply(self, w: u16) -> u16 {
        if w == 0 || self.0 == 0.0 {
            return 0;
        }
        let scaled = (f64::from(w) * f64::from(self.0)).round();
        // `0 < factor <= 1` and `w <= 65535`, so `scaled` is in
        // `[0, 65535]`; the clamp makes the cast structurally lossless.

        let scaled = scaled.clamp(0.0, f64::from(u16::MAX)) as u16;
        scaled.max(1)
    }
}

/// Provenance of a loaded map: what the prior *is*, where
/// it came from, and how much it was attenuated on this load.
///
/// Returned by [`Map::load`] next to the map itself. The geometric fields
/// are guaranteed equal to the caller's [`MapParams`] and the source equal
/// to the caller's expected [`MapSourceProvenance`] (a mismatch rejects the
/// load); the hashes and the factor are for the caller's policy and
/// records.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct MapProvenance {
    /// The stream's format version (currently always [`FORMAT_VERSION`]).
    pub format_version: u32,
    /// Voxel edge length the map was built with, metres.
    pub voxel_size: f32,
    /// Truncation distance the map was built with, in voxels.
    pub truncation_voxels: f32,
    /// The mapping bounds the map was built with, if any.
    pub bounds: Option<Aabb>,
    /// BLAKE3 hash of the config the map was built under. Recorded,
    /// not enforced — see the [module docs](self).
    pub config_hash: ConfigHash,
    /// After a load with a factor below 1.0 the live
    /// map's [`Map::state_hash`] legitimately differs from this.
    pub state_hash: MapStateHash,
    /// The weight-attenuation factor that was applied on this load.
    pub attenuation: AttenuationFactor,
    /// The sessions, calibrations and session-time spans the map was built
    /// from, as stored and verified equal to the caller's expectation.
    pub source: MapSourceProvenance,
}

/// Copies bytes into a fixed-size buffer at the cursor and advances it.
fn put<const N: usize>(buf: &mut [u8; N], at: &mut usize, bytes: &[u8]) {
    // In-range by construction: each buffer's size is the exact sum of the
    // slices written into it (pinned by the layout tests); the `min` keeps
    // the path structurally panic-free.
    let end = (*at + bytes.len()).min(N);
    buf[*at..end].copy_from_slice(&bytes[..end - *at]);
    *at = end;
}

/// Copies `N` bytes from `buf` at `*at`, advancing the cursor.
fn take<const N: usize, const M: usize>(buf: &[u8; M], at: &mut usize) -> [u8; N] {
    let mut out = [0_u8; N];
    if let Some(src) = buf.get(*at..*at + N) {
        out.copy_from_slice(src);
    }
    // The `get` cannot miss: every parse below consumes exactly the
    // buffer's documented size (pinned by the layout tests); expressed
    // as a checked lookup to keep the path panic-free.
    *at += N;
    out
}

/// Length-checked read: EOF becomes [`PersistError::TruncatedInput`] naming
/// the missing part, any other failure passes through as I/O.
fn read_exact(
    r: &mut impl io::Read,
    buf: &mut [u8],
    what: &'static str,
) -> Result<(), PersistError> {
    r.read_exact(buf).map_err(|e| {
        if e.kind() == io::ErrorKind::UnexpectedEof {
            PersistError::TruncatedInput { what }
        } else {
            PersistError::Io(e)
        }
    })
}

/// Serializes a block and its metadata into a fixed-size record.
fn write_record(
    buf: &mut [u8; RECORD_BYTES],
    id: BlockId,
    meta: &super::BlockMeta,
    block: &super::VoxelBlock,
) {
    let mut at = 0;
    put(buf, &mut at, &id.x.to_le_bytes());
    put(buf, &mut at, &id.y.to_le_bytes());
    put(buf, &mut at, &id.z.to_le_bytes());
    for v in block.sdf() {
        put(buf, &mut at, &v.to_le_bytes());
    }
    for v in block.weight() {
        put(buf, &mut at, &v.to_le_bytes());
    }
    for v in block.m2() {
        put(buf, &mut at, &v.to_le_bytes());
    }
    put(buf, &mut at, block.sources());
    for rgb in block.rgb() {
        put(buf, &mut at, rgb);
    }
    put(buf, &mut at, &meta.last_update.as_nanos().to_le_bytes());
    put(buf, &mut at, &meta.obs_count.to_le_bytes());
}

impl Map {
    /// Serialises this map into `w` as one self-contained, versioned,
    /// little-endian byte stream (format v2 in the [module docs](self)):
    /// header (with `config_hash` and the current [`Map::state_hash`]),
    /// one record per span of `source`, every allocated block in ascending
    /// [`BlockId`] order, and a trailing BLAKE3 checksum of the whole
    /// stream.
    ///
    /// `source` names the
    /// sessions, calibrations and session-time spans the map was built
    /// from; [`Map::load`] refuses the stream unless its caller
    /// expects exactly this source.
    ///
    /// # Errors
    ///
    /// [`PersistError::Io`] when `w` fails; nothing else can fail on save
    /// (`source` was validated when it was constructed).
    pub fn save(
        &self,
        mut w: impl io::Write,
        config_hash: ConfigHash,
        source: &MapSourceProvenance,
    ) -> Result<(), PersistError> {
        let spans = source.spans();
        let mut checksum = blake3::Hasher::new();
        let mut header = [0_u8; HEADER_BYTES];
        let mut at = 0;
        put(&mut header, &mut at, &MAGIC);
        put(&mut header, &mut at, &FORMAT_VERSION.to_le_bytes());
        put(
            &mut header,
            &mut at,
            &self.voxel_size.to_bits().to_le_bytes(),
        );
        put(
            &mut header,
            &mut at,
            &self.truncation_voxels.to_bits().to_le_bytes(),
        );
        put(&mut header, &mut at, &[u8::from(self.bounds.is_some())]);
        let (bmin, bmax) = match &self.bounds {
            Some(b) => (b.min(), b.max()),
            None => ([0.0_f32; 3], [0.0_f32; 3]),
        };
        for c in bmin.iter().chain(bmax.iter()) {
            put(&mut header, &mut at, &c.to_bits().to_le_bytes());
        }
        put(&mut header, &mut at, config_hash.as_bytes());
        put(&mut header, &mut at, self.state_hash().as_bytes());
        // Lossless on every supported target (usize is at most 64 bits).
        put(&mut header, &mut at, &(self.len() as u64).to_le_bytes());
        put(&mut header, &mut at, &(spans.len() as u64).to_le_bytes());
        checksum.update(&header);
        w.write_all(&header)?;

        for (index, span) in spans.iter().enumerate() {
            // `source` was validated at construction, so this encoding
            // cannot fail; `?` keeps the path panic-free.
            let record = encode_span(index, span)?;
            checksum.update(&record);
            w.write_all(&record)?;
        }

        let mut record = [0_u8; RECORD_BYTES];
        for (id, meta, block) in self.iter_sorted() {
            write_record(&mut record, id, meta, block);
            checksum.update(&record);
            w.write_all(&record)?;
        }
        w.write_all(checksum.finalize().as_bytes())?;
        Ok(())
    }

    /// Deserialises a map saved by [`Map::save`], returning it together
    /// with its [`MapProvenance`].
    ///
    /// The stored geometry must match `expected` [`MapParams`] exactly. A
    /// different voxel size, truncation or bounds rejects the load without
    /// resampling. The stored source must match `expected_source`
    /// span for span. Each fusion weight is scaled by the explicit
    /// `attenuation` factor (see [`AttenuationFactor`]), so fresh observations
    /// can update prior terrain. The returned provenance records the factor
    /// actually applied. The provenance's
    /// [`state_hash`](MapProvenance::state_hash) identifies the map **as
    /// saved**, before attenuation, and its
    /// [`source`](MapProvenance::source) is the verified source provenance.
    ///
    /// The map uses `expected`, including its `block_capacity` to size the
    /// pool. It consumes exactly the stream's `header · span records ·
    /// block records · checksum` bytes,
    /// consumed; trailing bytes in `r` are left unread. The stored span
    /// count is compared with `expected_source` before any span is read,
    /// so nothing is allocated from it.
    ///
    /// # Errors
    ///
    /// Errors return no map. The reader reports errors for:
    ///
    /// - [`PersistError::BadMagic`] / [`PersistError::UnsupportedVersion`] /
    ///   [`PersistError::InvalidHeader`] — not a readable map stream;
    /// - [`PersistError::MissingSourceProvenance`] — a version-1 stream,
    ///   refused once its version is read;
    /// - [`PersistError::TruncatedInput`] — the stream ended early
    ///   (anywhere: header, span record, block record, checksum);
    /// - [`PersistError::VoxelSizeMismatch`] /
    ///   [`PersistError::TruncationMismatch`] /
    ///   [`PersistError::BoundsMismatch`] — provenance mismatch with
    ///   `expected` (compared exactly, no tolerance);
    /// - [`PersistError::SessionSpanCountMismatch`] /
    ///   [`PersistError::SessionSpanMismatch`] — source provenance mismatch
    ///   with `expected_source` (compared byte for byte);
    /// - [`PersistError::CapacityExceeded`] /
    ///   [`PersistError::NonCanonicalOrder`] / [`PersistError::Map`] — the
    ///   stream cannot be a map this config accepts;
    /// - [`PersistError::ChecksumMismatch`] /
    ///   [`PersistError::StateHashMismatch`] — corrupt input;
    /// - [`PersistError::InvalidAttenuation`] is never returned here (the
    ///   factor is validated at [`AttenuationFactor::new`]);
    /// - [`PersistError::Io`] — the reader failed.
    pub fn load(
        mut r: impl io::Read,
        expected: &MapParams,
        expected_source: &MapSourceProvenance,
        attenuation: AttenuationFactor,
    ) -> Result<(Self, MapProvenance), PersistError> {
        /// The header after the magic and version.
        const FIELD_BYTES: usize = HEADER_BYTES - PREFIX_BYTES;

        // Validates the caller's params exactly as `Map::new` does.
        let mut map = Self::new(*expected)?;

        let mut checksum = blake3::Hasher::new();
        // Magic and version first, so another version is refused by its
        // version, never as a truncated version-2 header (a cut version-1
        // stream included).
        let mut prefix = [0_u8; PREFIX_BYTES];
        read_exact(&mut r, &mut prefix, "header")?;
        checksum.update(&prefix);

        let mut at = 0;
        if take::<8, PREFIX_BYTES>(&prefix, &mut at) != MAGIC {
            return Err(PersistError::BadMagic);
        }
        let version = u32::from_le_bytes(take(&prefix, &mut at));
        if version == VERSION_WITHOUT_PROVENANCE {
            return Err(PersistError::MissingSourceProvenance { found: version });
        }
        if version != FORMAT_VERSION {
            return Err(PersistError::UnsupportedVersion { found: version });
        }

        let mut header = [0_u8; FIELD_BYTES];
        read_exact(&mut r, &mut header, "header")?;
        checksum.update(&header);

        let mut at = 0;
        let voxel_size = f32::from_bits(u32::from_le_bytes(take(&header, &mut at)));
        let truncation_voxels = f32::from_bits(u32::from_le_bytes(take(&header, &mut at)));
        if !(voxel_size.is_finite() && voxel_size > 0.0) {
            return Err(PersistError::InvalidHeader {
                what: "voxel_size must be finite and positive",
            });
        }
        if !(truncation_voxels.is_finite() && truncation_voxels > 0.0) {
            return Err(PersistError::InvalidHeader {
                what: "truncation_voxels must be finite and positive",
            });
        }
        let [bounds_flag] = take::<1, FIELD_BYTES>(&header, &mut at);
        let mut corners = [0.0_f32; 6];
        for c in &mut corners {
            *c = f32::from_bits(u32::from_le_bytes(take(&header, &mut at)));
        }
        if bounds_flag == 0 && corners.iter().any(|corner| corner.to_bits() != 0) {
            return Err(PersistError::InvalidHeader {
                what: "unbounded bounds corners must be positive zero",
            });
        }
        let bounds = match bounds_flag {
            0 => None,
            1 => Some(
                Aabb::new(
                    [corners[0], corners[1], corners[2]],
                    [corners[3], corners[4], corners[5]],
                )
                .map_err(|_| PersistError::InvalidHeader {
                    what: "stored bounds corners are not a valid aabb",
                })?,
            ),
            _ => {
                return Err(PersistError::InvalidHeader {
                    what: "bounds flag must be 0 or 1",
                });
            }
        };
        let config_hash = ConfigHash::from_bytes(take(&header, &mut at));
        let stored_hash = MapStateHash::from_bytes(take(&header, &mut at));
        let block_count = u64::from_le_bytes(take(&header, &mut at));
        let span_count = u64::from_le_bytes(take(&header, &mut at));

        // Provenance mismatch rejects — exact comparison, no tolerance, no
        // resampling. Bit comparison is value comparison
        // here: both sides are validated finite and positive.
        if voxel_size.to_bits() != expected.voxel_size.to_bits() {
            return Err(PersistError::VoxelSizeMismatch {
                stored: voxel_size,
                expected: expected.voxel_size,
            });
        }
        if truncation_voxels.to_bits() != expected.truncation_voxels.to_bits() {
            return Err(PersistError::TruncationMismatch {
                stored: truncation_voxels,
                expected: expected.truncation_voxels,
            });
        }
        if bounds != expected.bounds {
            return Err(PersistError::BoundsMismatch {
                stored: bounds,
                expected: expected.bounds,
            });
        }
        let capacity = map.block_capacity();
        if block_count > u64::try_from(capacity).unwrap_or(u64::MAX) {
            return Err(PersistError::CapacityExceeded {
                stored: block_count,
                capacity,
            });
        }

        // Source provenance mismatch rejects too: the count before
        // any span is read, then each stored record against the canonical
        // encoding of the expected span.
        let expected_spans = expected_source.spans();
        if u64::try_from(expected_spans.len()).ok() != Some(span_count) {
            return Err(PersistError::SessionSpanCountMismatch {
                stored: span_count,
                expected: expected_spans.len(),
            });
        }
        let mut span_record = [0_u8; SPAN_BYTES];
        for (index, span) in expected_spans.iter().enumerate() {
            read_exact(&mut r, &mut span_record, "session span")?;
            checksum.update(&span_record);
            // `expected_source` is validated, so encoding cannot fail.
            let expected_record = encode_span(index, span)?;
            if let Some(field) = first_differing_field(&span_record, &expected_record) {
                return Err(PersistError::SessionSpanMismatch { index, field });
            }
        }

        let mut record = [0_u8; RECORD_BYTES];
        let mut prev: Option<BlockId> = None;
        // `block_count <= capacity <= u32 range` here, so the loop bound
        // fits usize.
        for index in 0..block_count {
            read_exact(&mut r, &mut record, "block record")?;
            checksum.update(&record);

            let mut at = 0;
            let id = BlockId::new(
                i32::from_le_bytes(take(&record, &mut at)),
                i32::from_le_bytes(take(&record, &mut at)),
                i32::from_le_bytes(take(&record, &mut at)),
            );
            if prev.is_some_and(|p| p >= id) {
                return Err(PersistError::NonCanonicalOrder {
                    // Lossless: index < block_count <= capacity (usize).
                    index: index as usize,
                });
            }
            prev = Some(id);

            // Fixed offsets into the 5144-byte record.

            let mut meta_at = STATE_RECORD_BYTES + VOXELS_PER_BLOCK * 3;
            let last_update =
                Timestamp::from_nanos(i64::from_le_bytes(take(&record, &mut meta_at)));
            let obs_count = u32::from_le_bytes(take(&record, &mut meta_at));

            // Bounds equality was enforced above, so a rejection here means
            // the stream contradicts its own declared bounds — corrupt.
            let block = map.allocate(id, last_update)?;
            for l in 0..VOXELS_PER_BLOCK {
                let Some(vi) = VoxelIndex::from_linear(l) else {
                    // Unreachable: l < 512 by the loop bound; the checked
                    // form keeps the path panic-free.
                    continue;
                };
                let v = Voxel {
                    sdf: i16::from_le_bytes([record[12 + 2 * l], record[13 + 2 * l]]),
                    weight: u16::from_le_bytes([record[1036 + 2 * l], record[1037 + 2 * l]]),
                    m2: u16::from_le_bytes([record[2060 + 2 * l], record[2061 + 2 * l]]),
                    sources: record[3084 + l],
                    rgb: [
                        record[3596 + 3 * l],
                        record[3597 + 3 * l],
                        record[3598 + 3 * l],
                    ],
                };
                block.set_voxel(vi, v);
            }
            // Restore the historical observation count verbatim (meta does
            // not participate in attenuation — module docs). Private access:
            // the map model deliberately has no public obs-count setter.
            if let Some(entry) = map.blocks.get_mut(id) {
                entry.meta.obs_count = obs_count;
            }
        }

        let mut trailer = [0_u8; 32];
        read_exact(&mut r, &mut trailer, "checksum")?;
        if *checksum.finalize().as_bytes() != trailer {
            return Err(PersistError::ChecksumMismatch);
        }

        // Cross-check the reconstruction itself against the recorded
        // identity, before attenuation.
        let computed = map.state_hash();
        if computed != stored_hash {
            return Err(PersistError::StateHashMismatch {
                stored: stored_hash,
                computed,
            });
        }

        // The prior begins attenuated (weights only — module docs).
        let ids = map.blocks.sorted_ids();
        for id in ids {
            if let Some(block) = map.block_mut(id) {
                for l in 0..VOXELS_PER_BLOCK {
                    let Some(vi) = VoxelIndex::from_linear(l) else {
                        // Unreachable: l < 512 by the loop bound.

                        continue;
                    };
                    let mut v = block.voxel(vi);
                    v.weight = attenuation.apply(v.weight);
                    block.set_voxel(vi, v);
                }
            }
        }

        Ok((
            map,
            MapProvenance {
                format_version: version,
                voxel_size,
                truncation_voxels,
                bounds,
                config_hash,
                state_hash: stored_hash,
                attenuation,
                source: expected_source.clone(),
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::super::VoxelBlock;
    use super::*;

    fn params() -> MapParams {
        MapParams {
            voxel_size: 0.05,
            truncation_voxels: 4.0,
            block_capacity: 64,
            bounds: None,
        }
    }

    fn bounded_params() -> MapParams {
        MapParams {
            bounds: Some(Aabb::new([-2.0, -2.0, 0.0], [2.0, 2.0, 1.0]).expect("valid corners")),
            ..params()
        }
    }

    fn cfg() -> ConfigHash {
        ConfigHash::from_bytes([7; 32])
    }

    fn full() -> AttenuationFactor {
        AttenuationFactor::new(1.0).expect("1.0 is in range")
    }

    fn fill(block: &mut VoxelBlock, salt: u16) {
        for l in 0..VOXELS_PER_BLOCK {
            let vi = VoxelIndex::from_linear(l).expect("l < 512 by loop bound");
            block.set_voxel(
                vi,
                Voxel {
                    sdf: (l as i16).wrapping_mul(37).wrapping_sub(salt as i16),
                    weight: (l as u16).wrapping_add(salt),
                    m2: (l as u16).wrapping_mul(3) ^ salt,
                    rgb: [l as u8, salt as u8, 7],
                    sources: (l % 5) as u8,
                },
            );
        }
    }

    /// A deterministic non-trivial fixture with meta history.
    fn fixture(params: MapParams) -> Map {
        let mut map = Map::new(params).expect("valid params");
        for (i, id) in [
            BlockId::new(2, -1, 0),
            BlockId::new(-3, 7, 5),
            BlockId::new(0, 0, 0),
        ]
        .into_iter()
        .enumerate()
        {
            if !map.block_in_bounds(id) {
                continue;
            }
            let block = map
                .allocate(id, Timestamp::from_nanos(i as i64 * 1_000))
                .expect("capacity 64");
            fill(block, i as u16 + 1);
            for k in 0..=i {
                assert!(map.record_observation(id, Timestamp::from_nanos((i + k) as i64 * 2_000)));
            }
        }
        map
    }

    /// Session identity with each hash spelled out as lowercase hex.
    fn identity(config_hash: &str, calibration_hash: &str, stream_hash: &str) -> SessionIdentity {
        SessionIdentity {
            config_hash: config_hash.to_owned(),
            calibration_hash: calibration_hash.to_owned(),
            stream_hash: stream_hash.to_owned(),
        }
    }

    /// The two fixture spans, in canonical (ascending stream-hash) order.
    /// Every hex digit appears in a stream hash, and each field holds a
    /// distinct byte pattern so a misplaced field cannot pass the layout
    /// pins.
    fn fixture_spans() -> Vec<SessionSpan> {
        vec![
            SessionSpan {
                session: identity(
                    &"a0".repeat(32),
                    &"b0".repeat(32),
                    &"0123456789abcdef".repeat(4),
                ),
                calibration_hash: [0xc0; 32],
                start: Timestamp::from_nanos(-5_000),
                end: Timestamp::from_nanos(2_000_000_000),
            },
            SessionSpan {
                session: identity(
                    &"a1".repeat(32),
                    &"b1".repeat(32),
                    &"fedcba9876543210".repeat(4),
                ),
                calibration_hash: [0xc1; 32],
                start: Timestamp::from_nanos(7),
                end: Timestamp::from_nanos(7),
            },
        ]
    }

    fn source() -> MapSourceProvenance {
        MapSourceProvenance::new(fixture_spans()).expect("fixture spans are canonical")
    }

    fn no_source() -> MapSourceProvenance {
        MapSourceProvenance::new(Vec::new()).expect("an empty provenance is valid")
    }

    /// Where block records start in a `saved` stream, derived by hand from
    /// the documented layout: a 125-byte header (117 bytes of the version-1
    /// fields + an 8-byte span count) and two 144-byte span records
    /// (4 × 32 hash bytes + 2 × 8 timestamp bytes).
    const RECORDS_AT: usize = 125 + 2 * 144;

    fn saved(map: &Map) -> Vec<u8> {
        saved_with(map, &source())
    }

    fn saved_with(map: &Map, source: &MapSourceProvenance) -> Vec<u8> {
        let mut bytes = Vec::new();
        map.save(&mut bytes, cfg(), source)
            .expect("Vec write is infallible");
        bytes
    }

    /// Recomputes the trailing checksum after a test tampers with bytes.
    fn refresh_checksum(bytes: &mut [u8]) {
        let body_len = bytes.len() - 32;
        let sum = *blake3::hash(&bytes[..body_len]).as_bytes();
        bytes[body_len..].copy_from_slice(&sum);
    }

    // --- Round trip ------------------------------------------------------

    #[test]
    fn round_trip_preserves_state_hash_and_everything_else() {
        let map = fixture(params());
        let bytes = saved(&map);
        let (loaded, prov) =
            Map::load(bytes.as_slice(), &params(), &source(), full()).expect("round trip");

        // The save→load→hash-identity oracle.
        assert_eq!(loaded.state_hash(), map.state_hash());
        assert_eq!(prov.state_hash, map.state_hash());
        // Persisted-only fields (excluded from the state hash) round-trip
        // too: rgb and meta, block by block.
        assert_eq!(loaded.len(), map.len());
        for (id, meta, block) in map.iter_sorted() {
            assert_eq!(loaded.block(id), Some(block), "voxels incl. rgb");
            assert_eq!(loaded.meta(id), Some(meta), "last_update + obs_count");
        }
        // Provenance carries the persisted session and map fields.
        assert_eq!(prov.format_version, FORMAT_VERSION);
        assert_eq!(prov.voxel_size, params().voxel_size);
        assert_eq!(prov.truncation_voxels, params().truncation_voxels);
        assert_eq!(prov.bounds, None);
        assert_eq!(prov.config_hash, cfg());
        assert_eq!(prov.attenuation, full());
        assert_eq!(prov.source, source());
    }

    #[test]
    fn empty_map_round_trips() {
        let map = Map::new(params()).expect("valid params");
        let bytes = saved(&map);
        assert_eq!(
            bytes.len(),
            125 + 2 * 144 + 32,
            "header + two span records + checksum, no block record"
        );
        let (loaded, prov) =
            Map::load(bytes.as_slice(), &params(), &source(), full()).expect("round trip");
        assert!(loaded.is_empty());
        assert_eq!(loaded.state_hash(), map.state_hash());
        assert_eq!(prov.state_hash, map.state_hash());
    }

    #[test]
    fn bounded_map_round_trips() {
        let map = fixture(bounded_params());
        assert!(!map.is_empty(), "fixture must place blocks in bounds");
        let bytes = saved(&map);
        let (loaded, prov) =
            Map::load(bytes.as_slice(), &bounded_params(), &source(), full()).expect("round trip");
        assert_eq!(loaded.state_hash(), map.state_hash());
        assert_eq!(prov.bounds, bounded_params().bounds);
    }

    #[test]
    fn resumed_map_behaves_identically_under_further_updates() {
        let mut original = fixture(params());
        let bytes = saved(&original);
        let (mut resumed, _) =
            Map::load(bytes.as_slice(), &params(), &source(), full()).expect("round trip");

        // Identical update script on both: mutate an existing block, record
        // observations, allocate a new block, remove one.
        for map in [&mut original, &mut resumed] {
            let block = map.block_mut(BlockId::new(0, 0, 0)).expect("fixture block");
            let vi = VoxelIndex::new(3, 1, 4).expect("in range");
            let mut v = block.voxel(vi);
            v.sdf = v.sdf.wrapping_add(11);
            v.weight = v.weight.saturating_add(5);
            block.set_voxel(vi, v);
            assert!(map.record_observation(BlockId::new(0, 0, 0), Timestamp::from_nanos(9_000)));

            let fresh = map
                .allocate(BlockId::new(4, 4, -4), Timestamp::from_nanos(10_000))
                .expect("capacity");
            fill(fresh, 42);
            assert!(map.remove(BlockId::new(-3, 7, 5)));
        }

        assert_eq!(resumed.state_hash(), original.state_hash());
        for (id, meta, block) in original.iter_sorted() {
            assert_eq!(resumed.block(id), Some(block));
            assert_eq!(resumed.meta(id), Some(meta));
        }
    }

    #[test]
    fn load_consumes_exactly_the_stream_and_leaves_trailing_bytes() {
        let map = fixture(params());
        let mut bytes = saved(&map);
        bytes.extend_from_slice(b"SENTINEL");
        let mut cursor = std::io::Cursor::new(bytes.as_slice());
        let (loaded, _) = Map::load(&mut cursor, &params(), &source(), full()).expect("round trip");
        assert_eq!(loaded.state_hash(), map.state_hash());
        let mut rest = Vec::new();
        std::io::Read::read_to_end(&mut cursor, &mut rest).expect("in-memory read");
        assert_eq!(rest, b"SENTINEL");
    }

    // --- Provenance-mismatch rejection -----------------------------------

    #[test]
    fn voxel_size_mismatch_is_rejected() {
        let bytes = saved(&fixture(params()));
        let other = MapParams {
            voxel_size: 0.04,
            ..params()
        };
        assert!(matches!(
            Map::load(bytes.as_slice(), &other, &source(), full()),
            Err(PersistError::VoxelSizeMismatch { stored, expected })
                if stored == 0.05 && expected == 0.04
        ));
    }

    #[test]
    fn truncation_mismatch_is_rejected() {
        let bytes = saved(&fixture(params()));
        let other = MapParams {
            truncation_voxels: 5.0,
            ..params()
        };
        assert!(matches!(
            Map::load(bytes.as_slice(), &other, &source(), full()),
            Err(PersistError::TruncationMismatch { stored, expected })
                if stored == 4.0 && expected == 5.0
        ));
    }

    #[test]
    fn bounds_mismatch_is_rejected_in_every_direction() {
        // Stored unbounded, expected bounded.
        let bytes = saved(&fixture(params()));
        assert!(matches!(
            Map::load(bytes.as_slice(), &bounded_params(), &source(), full()),
            Err(PersistError::BoundsMismatch {
                stored: None,
                expected: Some(_)
            })
        ));
        // Stored bounded, expected unbounded.
        let bytes = saved(&fixture(bounded_params()));
        assert!(matches!(
            Map::load(bytes.as_slice(), &params(), &source(), full()),
            Err(PersistError::BoundsMismatch {
                stored: Some(_),
                expected: None
            })
        ));
        // Both bounded, different corners.
        let other = MapParams {
            bounds: Some(Aabb::new([-2.0, -2.0, 0.0], [2.0, 2.0, 1.5]).expect("valid corners")),
            ..params()
        };
        assert!(matches!(
            Map::load(bytes.as_slice(), &other, &source(), full()),
            Err(PersistError::BoundsMismatch { .. })
        ));
    }

    #[test]
    fn unbounded_header_nonzero_or_nonfinite_corner_bits_are_rejected() {
        let baseline = saved(&fixture(params()));
        for offset in (21..45).step_by(4) {
            for bits in [1.0_f32.to_bits(), f32::NAN.to_bits(), (-0.0_f32).to_bits()] {
                let mut bytes = baseline.clone();
                bytes[offset..offset + 4].copy_from_slice(&bits.to_le_bytes());
                refresh_checksum(&mut bytes);
                assert!(
                    matches!(
                        Map::load(bytes.as_slice(), &params(), &source(), full()),
                        Err(PersistError::InvalidHeader { .. })
                    ),
                    "corner at offset {offset} with bits {bits:#010x} must be rejected"
                );
            }
        }
    }

    // --- Version / magic / structure rejection ----------------------------

    /// Every version other
    /// than 1 and 2 stays unsupported.
    #[test]
    fn unknown_versions_are_rejected() {
        for version in [0_u32, 3, u32::MAX] {
            let mut bytes = saved(&fixture(params()));
            bytes[8..12].copy_from_slice(&version.to_le_bytes());
            refresh_checksum(&mut bytes);
            assert!(
                matches!(
                    Map::load(bytes.as_slice(), &params(), &source(), full()),
                    Err(PersistError::UnsupportedVersion { found }) if found == version
                ),
                "version {version}"
            );
        }
    }

    #[test]
    fn bad_magic_is_rejected() {
        let mut bytes = saved(&fixture(params()));
        bytes[0] ^= 0xFF;
        refresh_checksum(&mut bytes);
        assert!(matches!(
            Map::load(bytes.as_slice(), &params(), &source(), full()),
            Err(PersistError::BadMagic)
        ));
    }

    #[test]
    fn invalid_header_fields_are_rejected() {
        // Non-finite voxel size.
        let mut bytes = saved(&fixture(params()));
        bytes[12..16].copy_from_slice(&f32::NAN.to_bits().to_le_bytes());
        assert!(matches!(
            Map::load(bytes.as_slice(), &params(), &source(), full()),
            Err(PersistError::InvalidHeader { .. })
        ));
        // Bounds flag out of range.
        let mut bytes = saved(&fixture(params()));
        bytes[20] = 3;
        assert!(matches!(
            Map::load(bytes.as_slice(), &params(), &source(), full()),
            Err(PersistError::InvalidHeader { .. })
        ));
        // Bounded stream whose corners are min > max.
        let mut bytes = saved(&fixture(bounded_params()));
        bytes[21..25].copy_from_slice(&9.0_f32.to_bits().to_le_bytes());
        assert!(matches!(
            Map::load(bytes.as_slice(), &bounded_params(), &source(), full()),
            Err(PersistError::InvalidHeader { .. })
        ));
    }

    #[test]
    fn nonpositive_geometry_header_values_are_rejected() {
        let baseline = saved(&fixture(params()));
        for (offset, name) in [(12, "voxel_size"), (16, "truncation_voxels")] {
            for value in [0.0_f32, -1.0] {
                let mut bytes = baseline.clone();
                bytes[offset..offset + 4].copy_from_slice(&value.to_bits().to_le_bytes());
                assert!(
                    matches!(
                        Map::load(bytes.as_slice(), &params(), &source(), full()),
                        Err(PersistError::InvalidHeader { .. })
                    ),
                    "{name}={value} must be rejected as an invalid header"
                );
            }
        }
    }

    #[test]
    fn load_accepts_block_count_equal_to_capacity() {
        let map = fixture(params());
        let bytes = saved(&map);
        let exact_capacity = MapParams {
            block_capacity: map.len(),
            ..params()
        };

        let (loaded, _) = Map::load(bytes.as_slice(), &exact_capacity, &source(), full())
            .expect("a map that exactly fills capacity must load");
        assert_eq!(loaded.len(), map.len());
        assert_eq!(loaded.state_hash(), map.state_hash());
    }

    #[test]
    fn attenuation_factor_get_returns_the_validated_value() {
        for value in [0.0, 0.25, 1.0] {
            assert_eq!(
                AttenuationFactor::new(value).expect("in range").get(),
                value
            );
        }
    }

    #[test]
    fn capacity_smaller_than_stored_count_is_rejected() {
        let bytes = saved(&fixture(params()));
        let tiny = MapParams {
            block_capacity: 2,
            ..params()
        };
        assert!(matches!(
            Map::load(bytes.as_slice(), &tiny, &source(), full()),
            Err(PersistError::CapacityExceeded {
                stored: 3,
                capacity: 2
            })
        ));
    }

    #[test]
    fn non_canonical_record_order_is_rejected() {
        let map = fixture(params());
        let mut bytes = saved(&map);
        // Swap the first two 5144-byte records (descending order).
        let (a, b) = (RECORDS_AT, RECORDS_AT + 5144);
        let first = bytes[a..a + 5144].to_vec();
        let second = bytes[b..b + 5144].to_vec();
        bytes[a..a + 5144].copy_from_slice(&second);
        bytes[b..b + 5144].copy_from_slice(&first);
        assert!(matches!(
            Map::load(bytes.as_slice(), &params(), &source(), full()),
            Err(PersistError::NonCanonicalOrder { index: 1 })
        ));
        // A duplicated id is the equal case of the same check.
        let mut bytes = saved(&map);
        let first = bytes[a..a + 5144].to_vec();
        bytes[b..b + 5144].copy_from_slice(&first);
        assert!(matches!(
            Map::load(bytes.as_slice(), &params(), &source(), full()),
            Err(PersistError::NonCanonicalOrder { index: 1 })
        ));
    }

    // --- Truncation and corruption ----------------------------------------

    /// Every strict prefix of a valid stream is rejected — this sweeps every
    /// header field boundary, every mid-record cut and the checksum.
    #[test]
    fn every_truncation_is_rejected() {
        let map = fixture(params());
        let bytes = saved(&map);
        assert!(Map::load(bytes.as_slice(), &params(), &source(), full()).is_ok());
        for len in 0..bytes.len() {
            let err = Map::load(&bytes[..len], &params(), &source(), full())
                .map(|_| ())
                .expect_err("a strict prefix must never load");
            let expected_what = if len < 125 {
                "header"
            } else if len < RECORDS_AT {
                "session span"
            } else if len < bytes.len() - 32 {
                "block record"
            } else {
                "checksum"
            };
            assert!(
                matches!(err, PersistError::TruncatedInput { what } if what == expected_what),
                "len {len}: got {err:?}, expected TruncatedInput({expected_what})"
            );
        }
    }

    #[test]
    fn corrupt_bytes_anywhere_fail_the_checksum() {
        let map = fixture(params());
        let baseline = saved(&map);
        // One flip in each region: hashed voxel state (sdf), the
        // hash-excluded rgb region, and the hash-excluded meta region — the
        // stream checksum catches all of them.
        for offset in [
            RECORDS_AT + 12,        // first record, first sdf byte
            RECORDS_AT + 3596,      // first record, first rgb byte
            RECORDS_AT + 5132,      // first record, first meta byte
            RECORDS_AT + 5144 + 40, // second record, mid-sdf
        ] {
            let mut bytes = baseline.clone();
            bytes[offset] ^= 0x01;
            assert!(
                matches!(
                    Map::load(bytes.as_slice(), &params(), &source(), full()),
                    Err(PersistError::ChecksumMismatch)
                ),
                "flip at {offset} must fail the checksum"
            );
        }
    }

    #[test]
    fn stored_state_hash_is_verified_against_the_reconstruction() {
        let map = fixture(params());
        let mut bytes = saved(&map);
        // Tamper with the recorded identity and repair the checksum so only
        // the state-hash cross-check can catch it.
        bytes[77] ^= 0x01;
        refresh_checksum(&mut bytes);
        assert!(matches!(
            Map::load(bytes.as_slice(), &params(), &source(), full()),
            Err(PersistError::StateHashMismatch { .. })
        ));
    }

    // --- Attenuation -------------------------------------------------------

    #[test]
    fn attenuation_is_applied_and_recorded() {
        let mut map = Map::new(params()).expect("valid params");
        let id = BlockId::new(1, 0, 0);
        let block = map.allocate(id, Timestamp::ORIGIN).expect("capacity");
        let cases: [(u16, u16); 5] = [(1000, 500), (3, 2), (1, 1), (2, 1), (0, 0)];
        for (l, (w, _)) in cases.iter().enumerate() {
            let vi = VoxelIndex::from_linear(l).expect("l < 512");
            block.set_voxel(
                vi,
                Voxel {
                    sdf: -7,
                    weight: *w,
                    m2: 99,
                    rgb: [1, 2, 3],
                    sources: 0b10,
                },
            );
        }
        let saved_hash = map.state_hash();
        let bytes = saved(&map);
        let half = AttenuationFactor::new(0.5).expect("in range");
        let (loaded, prov) =
            Map::load(bytes.as_slice(), &params(), &source(), half).expect("round trip");

        for (l, (w, expected)) in cases.iter().enumerate() {
            let vi = VoxelIndex::from_linear(l).expect("l < 512");
            let v = loaded.block(id).expect("present").voxel(vi);
            assert_eq!(v.weight, *expected, "weight {w} at factor 0.5");
            // Everything else is untouched by attenuation.
            assert_eq!((v.sdf, v.m2, v.rgb, v.sources), (-7, 99, [1, 2, 3], 0b10));
        }
        // Provenance records the factor and the *saved* identity; the live
        // hash legitimately differs after attenuation.
        assert_eq!(prov.attenuation, half);
        assert_eq!(prov.state_hash, saved_hash);
        assert_ne!(loaded.state_hash(), saved_hash);
        // Meta does not participate in the attenuation story.
        assert_eq!(loaded.meta(id), map.meta(id));
    }

    #[test]
    fn attenuation_floor_rule_holds() {
        let tiny = AttenuationFactor::new(1.0e-6).expect("in range");
        assert_eq!(tiny.apply(1), 1, "nonzero never rounds to zero");
        assert_eq!(tiny.apply(65535), 1, "…even from the maximum weight");
        assert_eq!(tiny.apply(0), 0, "unobserved stays unobserved");

        let zero = AttenuationFactor::new(0.0).expect("in range");
        assert_eq!(zero.apply(1), 0, "factor 0 is the explicit discard");
        assert_eq!(zero.apply(65535), 0);

        let one = full();
        for w in [0, 1, 2, 999, 65535] {
            assert_eq!(one.apply(w), w, "factor 1.0 is the identity");
        }
    }

    #[test]
    fn factor_zero_load_discards_all_confidence() {
        let map = fixture(params());
        let bytes = saved(&map);
        let zero = AttenuationFactor::new(0.0).expect("in range");
        let (loaded, prov) =
            Map::load(bytes.as_slice(), &params(), &source(), zero).expect("round trip");
        assert_eq!(prov.attenuation.get(), 0.0);
        for (id, _meta, _block) in map.iter_sorted() {
            assert!(
                loaded.block(id).expect("present").is_unobserved(),
                "every weight must be zero"
            );
        }
    }

    #[test]
    fn invalid_attenuation_factors_are_rejected() {
        for bad in [-0.1, 1.0 + f32::EPSILON, f32::NAN, f32::INFINITY] {
            assert!(matches!(
                AttenuationFactor::new(bad),
                Err(PersistError::InvalidAttenuation { .. })
            ));
        }
        assert!(AttenuationFactor::new(0.0).is_ok());
        assert!(AttenuationFactor::new(1.0).is_ok());
    }

    // --- Layout pins -------------------------------------------------------

    #[test]
    fn header_layout_matches_the_documented_offsets() {
        let map = fixture(bounded_params());
        let bytes = saved(&map);
        assert_eq!(HEADER_BYTES, 125);
        assert_eq!(SPAN_BYTES, 144);
        assert_eq!(&bytes[0..8], b"AUGAMAP\0");
        assert_eq!(&bytes[8..12], &2_u32.to_le_bytes());
        assert_eq!(&bytes[12..16], &0.05_f32.to_bits().to_le_bytes());
        assert_eq!(&bytes[16..20], &4.0_f32.to_bits().to_le_bytes());
        assert_eq!(bytes[20], 1);
        assert_eq!(&bytes[21..25], &(-2.0_f32).to_bits().to_le_bytes());
        assert_eq!(&bytes[33..37], &2.0_f32.to_bits().to_le_bytes());
        assert_eq!(&bytes[45..77], cfg().as_bytes());
        assert_eq!(&bytes[77..109], map.state_hash().as_bytes());
        assert_eq!(&bytes[109..117], &(map.len() as u64).to_le_bytes());
        assert_eq!(&bytes[117..125], &2_u64.to_le_bytes(), "two session spans");
    }

    #[test]
    fn record_prefixes_are_exactly_the_state_hash_records() {
        let map = fixture(params());
        let bytes = saved(&map);
        assert_eq!(RECORD_BYTES, 5144);
        assert_eq!(STATE_RECORD_BYTES, 3596);
        let mut hasher = blake3::Hasher::new();
        for i in 0..map.len() {
            let start = RECORDS_AT + i * RECORD_BYTES;
            hasher.update(&bytes[start..start + STATE_RECORD_BYTES]);
        }
        assert_eq!(
            *hasher.finalize().as_bytes(),
            *map.state_hash().as_bytes(),
            "persisted records must reuse the canonical layout"
        );
    }

    #[test]
    fn record_tail_matches_the_documented_offsets() {
        let mut map = Map::new(params()).expect("valid params");
        let id = BlockId::new(0, 0, 0);
        let block = map
            .allocate(id, Timestamp::from_nanos(123_456_789))
            .expect("capacity");
        let vi = VoxelIndex::new(1, 2, 3).expect("in range"); // linear 209
        block.set_voxel(
            vi,
            Voxel {
                sdf: 1,
                weight: 1,
                m2: 0,
                rgb: [0xAA, 0xBB, 0xCC],
                sources: 1,
            },
        );
        assert!(map.record_observation(id, Timestamp::from_nanos(987_654_321)));
        assert!(map.record_observation(id, Timestamp::from_nanos(987_654_322)));
        let bytes = saved(&map);
        let rec = &bytes[RECORDS_AT..RECORDS_AT + RECORD_BYTES];
        let l = vi.linear();
        assert_eq!(&rec[3596 + 3 * l..3596 + 3 * l + 3], &[0xAA, 0xBB, 0xCC]);
        assert_eq!(&rec[5132..5140], &987_654_322_i64.to_le_bytes());
        assert_eq!(&rec[5140..5144], &2_u32.to_le_bytes());
    }

    // --- Source provenance -----------------------------------------

    #[test]
    fn source_provenance_round_trips_and_is_returned() {
        let map = fixture(params());
        for expected in [source(), no_source()] {
            let bytes = saved_with(&map, &expected);
            let (loaded, prov) = Map::load(bytes.as_slice(), &params(), &expected, full())
                .expect("matching provenance loads");
            assert_eq!(prov.source, expected);
            assert_eq!(prov.format_version, 2);
            assert_eq!(loaded.state_hash(), map.state_hash());
        }
    }

    /// Pins the span records byte for byte against values written out by
    /// hand from the fixture's hex text and the documented layout.
    #[test]
    fn span_records_match_the_documented_layout() {
        let bytes = saved(&fixture(params()));
        let first = &bytes[125..125 + 144];
        let second = &bytes[269..269 + 144];

        let ascending = [0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef];
        let descending = [0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10];
        for (record, stream, config, calibration, span_calibration) in [
            (first, ascending, 0xa0, 0xb0, 0xc0),
            (second, descending, 0xa1, 0xb1, 0xc1),
        ] {
            for chunk in record[0..32].chunks(8) {
                assert_eq!(chunk, stream, "stream hash at record offset 0");
            }
            assert_eq!(&record[32..64], &[config; 32], "session config hash");
            assert_eq!(&record[64..96], &[calibration; 32], "session calibration");
            assert_eq!(
                &record[96..128],
                &[span_calibration; 32],
                "span calibration"
            );
        }
        // -5000 = 0xFFFF_FFFF_FFFF_EC78, 2e9 = 0x7735_9400, both little-endian.
        assert_eq!(
            &first[128..136],
            &[0x78, 0xec, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]
        );
        assert_eq!(&first[136..144], &[0x00, 0x94, 0x35, 0x77, 0, 0, 0, 0]);
        assert_eq!(&second[128..136], &[7, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(&second[136..144], &[7, 0, 0, 0, 0, 0, 0, 0]);
    }

    /// The provenance is added beside the map, never into it: the
    /// version-1 header fields after the version, every block-record byte
    /// and the recorded state hash are the same whatever source is saved.
    #[test]
    fn source_provenance_moves_no_block_record_byte_or_state_hash() {
        let map = fixture(params());
        let with = saved_with(&map, &source());
        let without = saved_with(&map, &no_source());
        assert_eq!(
            &with[12..117],
            &without[12..117],
            "fields after the version"
        );
        assert_eq!(&with[77..109], map.state_hash().as_bytes());
        assert_eq!(&without[117..125], &0_u64.to_le_bytes());
        let records = map.len() * RECORD_BYTES;
        assert_eq!(
            &with[RECORDS_AT..RECORDS_AT + records],
            &without[125..125 + records],
            "block records are unchanged by the span records before them"
        );
    }

    #[test]
    fn each_source_provenance_mismatch_is_rejected() {
        let bytes = saved(&fixture(params()));
        let load = |expected: Vec<SessionSpan>| {
            let expected = MapSourceProvenance::new(expected).expect("valid expectation");
            Map::load(bytes.as_slice(), &params(), &expected, full()).map(|_| ())
        };

        // Span count: fewer, none, and more than stored.
        let mut one = fixture_spans();
        one.truncate(1);
        assert!(matches!(
            load(one),
            Err(PersistError::SessionSpanCountMismatch {
                stored: 2,
                expected: 1
            })
        ));
        assert!(matches!(
            load(Vec::new()),
            Err(PersistError::SessionSpanCountMismatch {
                stored: 2,
                expected: 0
            })
        ));
        let mut three = fixture_spans();
        let mut extra = three[1].clone();
        extra.session.stream_hash = "ff".repeat(32);
        three.push(extra);
        assert!(matches!(
            load(three),
            Err(PersistError::SessionSpanCountMismatch {
                stored: 2,
                expected: 3
            })
        ));
        let unsaved = saved_with(&fixture(params()), &no_source());
        assert!(matches!(
            Map::load(unsaved.as_slice(), &params(), &source(), full()),
            Err(PersistError::SessionSpanCountMismatch {
                stored: 0,
                expected: 2
            })
        ));

        // Every field of the second span, one at a time.
        type Edit = fn(&mut SessionSpan);
        let edits: [(&str, Edit); 6] = [
            ("session.stream_hash", |s| {
                s.session.stream_hash = "ff".repeat(32);
            }),
            ("session.config_hash", |s| {
                s.session.config_hash = "a2".repeat(32);
            }),
            ("session.calibration_hash", |s| {
                s.session.calibration_hash = "b2".repeat(32);
            }),
            ("calibration_hash", |s| s.calibration_hash[31] ^= 1),
            ("start", |s| s.start = Timestamp::from_nanos(6)),
            ("end", |s| s.end = Timestamp::from_nanos(8)),
        ];
        for (field, edit) in edits {
            let mut spans = fixture_spans();
            edit(&mut spans[1]);
            match load(spans) {
                Err(PersistError::SessionSpanMismatch {
                    index: 1,
                    field: got,
                }) => {
                    assert_eq!(got, field);
                }
                other => panic!("{field}: expected a span mismatch, got {other:?}"),
            }
        }
    }

    /// A tampered span count is refused before any span is read or any
    /// storage is sized from it.
    #[test]
    fn a_huge_stored_span_count_is_refused_before_reading_spans() {
        let mut bytes = saved(&fixture(params()));
        bytes[117..125].copy_from_slice(&u64::MAX.to_le_bytes());
        refresh_checksum(&mut bytes);
        assert!(matches!(
            Map::load(bytes.as_slice(), &params(), &source(), full()),
            Err(PersistError::SessionSpanCountMismatch {
                stored: u64::MAX,
                expected: 2
            })
        ));
    }

    /// The checksum covers the span records: a span edited into another
    /// valid provenance fails the checksum, and loads once it is repaired.
    #[test]
    fn span_records_are_covered_by_the_checksum() {
        let mut bytes = saved(&fixture(params()));
        let mut edited = fixture_spans();
        edited[1].end = Timestamp::from_nanos(8);
        let edited = MapSourceProvenance::new(edited).expect("still canonical");
        // Second span's `end` lives at 125 + 144 + 136.
        bytes[405..413].copy_from_slice(&8_i64.to_le_bytes());
        assert!(matches!(
            Map::load(bytes.as_slice(), &params(), &edited, full()),
            Err(PersistError::ChecksumMismatch)
        ));
        refresh_checksum(&mut bytes);
        let (_, prov) = Map::load(bytes.as_slice(), &params(), &edited, full())
            .expect("only the checksum stood in the way");
        assert_eq!(prov.source, edited);
    }

    #[test]
    fn unsorted_duplicate_and_inverted_spans_are_refused() {
        let spans = fixture_spans();

        let reversed = vec![spans[1].clone(), spans[0].clone()];
        assert!(matches!(
            MapSourceProvenance::new(reversed),
            Err(PersistError::UnsortedSessionSpans { index: 1 })
        ));

        // Same session twice, even with different spans.
        let mut repeat = spans[0].clone();
        repeat.end = Timestamp::from_nanos(3_000_000_000);
        assert!(matches!(
            MapSourceProvenance::new(vec![spans[0].clone(), repeat]),
            Err(PersistError::DuplicateSessionSpan { index: 1 })
        ));

        let mut inverted = spans[1].clone();
        inverted.start = Timestamp::from_nanos(8);
        assert!(matches!(
            MapSourceProvenance::new(vec![spans[0].clone(), inverted]),
            Err(PersistError::InvertedSessionSpan { index: 1, start, end })
                if start == Timestamp::from_nanos(8) && end == Timestamp::from_nanos(7)
        ));

        // A one-instant span is valid (the fixture's second span), and the
        // order key is the stream hash alone: other hashes may descend.
        let mut a = spans[0].clone();
        a.session.config_hash = "ff".repeat(32);
        let mut b = spans[1].clone();
        b.session.config_hash = "00".repeat(32);
        let accepted = MapSourceProvenance::new(vec![a.clone(), b.clone()])
            .expect("ascending stream hashes are canonical");
        assert_eq!(accepted.spans(), &[a, b]);
    }

    #[test]
    fn non_canonical_session_hashes_are_refused() {
        let bad_texts = [
            "0123456789ABCDEF".repeat(4), // uppercase
            "0".repeat(63),
            "0".repeat(65),
            format!("{}g", "0".repeat(63)),
            String::new(),
        ];
        type Field = fn(&mut SessionSpan) -> &mut String;
        let fields: [(&str, Field); 3] = [
            ("session.stream_hash", |s| &mut s.session.stream_hash),
            ("session.config_hash", |s| &mut s.session.config_hash),
            ("session.calibration_hash", |s| {
                &mut s.session.calibration_hash
            }),
        ];
        for (field, select) in fields {
            for bad in &bad_texts {
                let mut spans = fixture_spans();
                select(&mut spans[1]).clone_from(bad);
                match MapSourceProvenance::new(spans) {
                    Err(PersistError::InvalidSessionIdentity {
                        index: 1,
                        field: got,
                    }) => {
                        assert_eq!(got, field, "{bad:?}");
                    }
                    other => panic!("{field} = {bad:?}: got {other:?}"),
                }
            }
        }
    }

    /// A version-1 stream, written out by hand from the version-1 layout,
    /// is refused by name — whole, or cut right after its version field.
    #[test]
    fn a_version_1_stream_is_refused_as_missing_provenance() {
        let map = Map::new(params()).expect("valid params");
        let mut v1 = Vec::new();
        v1.extend_from_slice(b"AUGAMAP\0");
        v1.extend_from_slice(&1_u32.to_le_bytes());
        v1.extend_from_slice(&0.05_f32.to_bits().to_le_bytes());
        v1.extend_from_slice(&4.0_f32.to_bits().to_le_bytes());
        v1.push(0);
        v1.extend_from_slice(&[0; 24]);
        v1.extend_from_slice(cfg().as_bytes());
        v1.extend_from_slice(map.state_hash().as_bytes());
        v1.extend_from_slice(&0_u64.to_le_bytes());
        assert_eq!(v1.len(), 117, "the version-1 header");
        // Apart from the version, version 2 keeps these bytes unchanged.
        let v2 = saved_with(&map, &no_source());
        assert_eq!(&v2[..8], &v1[..8]);
        assert_eq!(&v2[12..117], &v1[12..117]);
        let checksum = *blake3::hash(&v1).as_bytes();
        v1.extend_from_slice(&checksum);

        for bytes in [&v1[..], &v1[..12]] {
            assert!(
                matches!(
                    Map::load(bytes, &params(), &no_source(), full()),
                    Err(PersistError::MissingSourceProvenance { found: 1 })
                ),
                "{} bytes",
                bytes.len()
            );
        }
    }
}
