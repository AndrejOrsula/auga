//! Records raw observations, clock updates, configuration and calibration for
//! deterministic replay. The `AUGASES\0` container stores raw inputs, not
//! interpolated poses, map state, DEM cells or downstream uncertainty.
//! Replay reapplies the recorded source-to-session clock mapping and reruns
//! the pipeline. Config bytes and the caller-supplied [`ConfigHash`] are
//! preserved verbatim; use [`to_canonical_toml`](auga_core::config::to_canonical_toml)
//! when canonical text is needed. The replayer can separately check whether
//! `SessionReplayer::config_hash_matches_config` confirms the stored config
//! hashes to the supplied value.
//!
//! # Format version 2
//!
//! A stream has a 96-byte header, UTF-8 config, calibration records, ordered
//! event records and a 32-byte BLAKE3 checksum. Multi-byte fields are
//! little-endian. The header contains magic, version, zero reserved field,
//! config and calibration hashes, config byte length, calibration count and
//! event count. The calibration table below defines its fixed fields; records
//! then carry provenance and two bounded UTF-8 strings. Version 1 is accepted
//! only with no calibration records.
//!
//! ## Header (96 bytes)
//!
//! | Offset | Bytes | Content |
//! |---|---|---|
//! | 0 | 8 | magic `b"AUGASES\0"` |
//! | 8 | 4 | format version, `u32` |
//! | 12 | 4 | reserved, written and required to be `0` |
//! | 16 | 32 | [`ConfigHash`] |
//! | 48 | 32 | BLAKE3 hash of calibration records |
//! | 80 | 4 | config byte length, `u32` |
//! | 84 | 4 | calibration record count, `u32` |
//! | 88 | 8 | event record count, `u64` |
//!
//! Config bytes and the supplied hash are preserved verbatim; recording does
//! not canonicalize or verify their relationship. Events sort by stamp,
//! source, sequence, kind and full encoded bytes. Calibration records sort by
//! sensor, body and full bytes. The checksum is verified before header fields
//! are trusted; readers reject invalid hashes, order, lengths, truncation,
//! trailing bytes and records that do not re-encode identically. An event
//! record stores kind, nanosecond stamp, source, sequence, payload length and
//! payload; its fixed prefix permits order checks before payload decoding.
//!
//! Integers use fixed-width little-endian encoding; floats preserve IEEE-754
//! bits, including NaN payloads and signed zero. Quaternion encoding may choose
//! a deterministic representative within 2⁻⁵⁰ so decoding and re-encoding is
//! stable. Identical recorded values and version produce identical bytes; this
//! is a serialization guarantee, not a live-run or reconstruction guarantee.
//!
//! Readers impose no fixed event or byte cap, but bound decoded allocations to
//! eight bytes per input byte and check declared counts before reserving. The
//! minimum event record is 26 bytes: a 25-byte prefix and one payload tag.
//! Recorder event and byte limits are
//! configurable. `finish` builds the complete image; `finish_to` writes the
//! same bytes with less extra memory, but a failed destination write may leave
//! a partial image. Config, hash and calibration are fixed at construction.
//!
//! ## Calibration record fields
//!
//! | Relative offset | Bytes | Content |
//! |---:|---:|---|
//! | 0 | 4 | sensor id, `u32` |
//! | 4 | 4 | body id, `u32` |
//! | 8 | 24 | translation, 3 × `f64` |
//! | 32 | 32 | rotation `(w, x, y, z)`, 4 × `f64` |
//! | 64 | 288 | extrinsics covariance, 36 × `f64` row-major |
//! | 352 | 32 | BLAKE3 calibration-artifact digest |
//! | 384 | 1 | provenance tag: 1 calibrated, 2 static transform |
//! | 385 | 2 | first UTF-8 text byte length, `u16` |
//! | 387 | n | first text: tool or parent frame |
//! | 387+n | 2 | second UTF-8 text byte length, `u16` |
//! | 389+n | m | second text: tool version or child frame |
//!
//! Text lengths are 1–256 bytes, contain no control characters, and make each
//! record 391–901 bytes. All fields are little-endian.

pub(crate) mod codec;

use core::fmt;

use auga_core::config::ConfigHash;
use auga_core::{Recorder, Replayer, SensorMount, SessionError, SessionEvent};

use codec::{CALIBRATION_RECORD_LEN, Cursor, RecordKey};

/// The session-stream magic: `b"AUGASES\0"`.
pub const MAGIC: [u8; 8] = *b"AUGASES\0";

/// The container format version this module writes; the only one it reads.
pub const FORMAT_VERSION: u32 = 1;

/// Fixed header size in bytes.
pub const HEADER_LEN: usize = 8 + 4 + 4 + 32 + 32 + 4 + 4 + 8;

/// Trailing checksum size in bytes.
pub const CHECKSUM_LEN: usize = 32;

/// Byte offset of the header's event-count field. Written as a placeholder
/// when the recorder is created and patched at
/// [`finish`](SessionRecorder::finish), so the header stays a fixed size.
const EVENT_COUNT_OFFSET: usize = 8 + 4 + 4 + 32 + 32 + 4 + 4;

/// Default bound on the number of events one [`SessionRecorder`] accepts
/// before it refuses further writes.
///
/// The recorder buffers accepted, encoded events until `finish` sorts them
/// into canonical order, so the buffer is **explicitly bounded** rather than
/// unbounded: 4 Mi events is over eleven hours of a 100 Hz mocap
/// stream, and exceeding it is reported as [`SessionError::Storage`], never
/// silently dropped.
pub const DEFAULT_MAX_EVENTS: usize = 4 << 20;

/// Default bound on the total encoded event bytes one [`SessionRecorder`]
/// accepts (1 GiB). The companion of [`DEFAULT_MAX_EVENTS`] for payload-heavy
/// sources, where an event count alone bounds nothing useful.
pub const DEFAULT_MAX_BYTES: usize = 1 << 30;

/// A 32-byte BLAKE3 digest produced by this module: the calibration hash of a
/// session header, or the [`stream_hash`] of a replayed event stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SessionHash([u8; 32]);

impl SessionHash {
    /// A hash from raw digest bytes (e.g. read back from a container).
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// The raw 32-byte digest.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// The digest as 64 lowercase hex characters.
    #[must_use]
    pub fn to_hex(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for SessionHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in &self.0 {
            write!(f, "{byte:02x}")?;
        }
        Ok(())
    }
}

/// Everything a session records **besides** its event stream: the full
/// config, the config hash and the calibration.
///
/// Session-scoped facts belong in the container header rather than the [`SessionEvent`] stream.
#[derive(Debug, Clone)]
pub struct SessionHeader {
    /// Hash of the config the session ran under.
    pub config_hash: ConfigHash,
    /// The **full** config as caller-supplied canonical TOML — the config
    /// itself, not a summary of it, so a replay never has to guess what a hash
    /// stood for. Its UTF-8 bytes are preserved verbatim; construction does
    /// not canonicalize the text or verify that `config_hash` describes it.
    pub config_toml: String,
    /// The session's calibration: one [`SensorMount`] per mounted sensor.
    /// Recorded verbatim, covariance included; never inferred from a pose.
    pub calibration: Vec<SensorMount>,
}

impl SessionHeader {
    /// A header for a session running under the caller-supplied `config_hash`
    /// and canonical `config_toml`, with no mounted sensors. Both are stored
    /// as supplied; the hash-to-text match is not checked here.
    #[must_use]
    pub fn new(config_hash: ConfigHash, config_toml: String) -> Self {
        Self {
            config_hash,
            config_toml,
            calibration: Vec::new(),
        }
    }

    /// The same header carrying `calibration`.
    #[must_use]
    pub fn with_calibration(mut self, calibration: Vec<SensorMount>) -> Self {
        self.calibration = calibration;
        self
    }

    /// The canonical bytes of the calibration section: the mounts in
    /// ascending `(sensor, body)` order, ties broken by comparing the
    /// records' **full encodings**, each a fixed 352-byte record.
    ///
    /// # Why the tie-break, and what it fixes
    ///
    /// Sorting on `(sensor, body)` alone is **not a total order**: two mounts
    /// sharing that pair but differing in transform or covariance are
    /// incomparable, so a stable sort leaves them in the caller's order and
    /// an unstable one leaves them wherever it likes — either way the bytes,
    /// and therefore the [`calibration_hash`](Self::calibration_hash), depend
    /// on the caller's `Vec`. [`SessionHeader::calibration`] is a public
    /// `Vec<SensorMount>` with no duplicate rejection, so that is reachable.
    /// Canonical ordering makes output independent of input order.
    ///
    /// Comparing the full encodings after the key makes the order **total on
    /// the values**: two records can only still tie if they are
    /// byte-identical, and byte-identical records are interchangeable, so the
    /// sorted sequence is unique. Two callers that supply the same mounts in
    /// *any* order therefore produce the same bytes and the same hash — the
    /// same argument, and the same mechanism, as the event section's
    /// canonical order (see [`SessionRecorder`]).
    #[must_use]
    pub fn calibration_bytes(&self) -> Vec<u8> {
        let mut encoded: Vec<(u32, u32, Vec<u8>)> = Vec::with_capacity(self.calibration.len());
        for mount in &self.calibration {
            let mut record = Vec::with_capacity(CALIBRATION_RECORD_LEN);
            codec::encode_mount(&mut record, mount);
            encoded.push((mount.sensor.get(), mount.body.get(), record));
        }
        encoded.sort_unstable_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)).then_with(|| a.2.cmp(&b.2)));
        let mut out = Vec::with_capacity(encoded.len() * CALIBRATION_RECORD_LEN);
        for (_, _, record) in &encoded {
            out.extend_from_slice(record);
        }
        out
    }

    /// An empty calibration hashes the empty byte string; that is a real,
    /// distinguishable value, not a missing one.
    #[must_use]
    pub fn calibration_hash(&self) -> SessionHash {
        SessionHash(*blake3::hash(&self.calibration_bytes()).as_bytes())
    }
}

/// A malformed or unrecordable session container.
///
/// `#[non_exhaustive]`: format versions add cases through a recorded
/// decision, never by reinterpreting an existing one.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum SessionFormatError {
    /// The stream ended before the named part was complete. Nothing partial
    /// is returned.
    #[error("truncated session stream while reading {what}")]
    Truncated {
        /// Which part of the stream was cut short.
        what: &'static str,
    },
    /// Bytes remain after the named part was fully read.
    #[error("trailing bytes after {what}")]
    TrailingBytes {
        /// Which part was over-long.
        what: &'static str,
    },
    /// The stream does not start with [`MAGIC`].
    #[error("bad magic: not an auga session stream")]
    BadMagic,
    /// The stream declares a container format version this build cannot read.
    #[error("unsupported session format version {found} (this build reads {FORMAT_VERSION})")]
    UnsupportedVersion {
        /// The version the stream declared.
        found: u32,
    },
    /// The reserved header word is not zero — a stream from a build that used
    /// it for something this one does not understand.
    #[error("reserved header field is {found}, expected 0")]
    ReservedNotZero {
        /// The value actually found.
        found: u32,
    },
    /// A count or length does not fit the format's `u32` (on write) or this
    /// platform's `usize` (on read).
    #[error("{what} count does not fit the container format")]
    CountOverflow {
        /// The count that overflowed.
        what: &'static str,
    },
    /// The config section is not valid UTF-8.
    #[error("config section is not valid UTF-8")]
    ConfigNotUtf8,
    /// The trailing BLAKE3 checksum does not match the stream's bytes.
    #[error("session checksum mismatch: corrupt input")]
    ChecksumMismatch,
    /// The recorded calibration hash does not match the recorded calibration
    /// records — corrupt input or a writer/reader layout drift.
    #[error("calibration hash mismatch: stored {stored}, recomputed {computed}")]
    CalibrationHashMismatch {
        /// The hash recorded in the header.
        stored: SessionHash,
        /// The hash recomputed from the calibration section.
        computed: SessionHash,
    },
    /// Rejecting non-canonical record order prevents malformed containers from being silently repaired.
    #[error("non-canonical event order at record {index}")]
    NonCanonicalOrder {
        /// Zero-based index of the offending record.
        index: usize,
    },
    /// Calibration records are not in canonical `(sensor, body, bytes)` order.
    #[error("non-canonical calibration order at record {index}")]
    NonCanonicalCalibrationOrder {
        /// Zero-based index of the offending record.
        index: usize,
    },
    /// A record decodes, but this writer would encode the decoded value as
    /// different bytes: a noncanonical quaternion representative, padding
    /// bits set in a validity mask, or another encoding the canonical
    /// writer never produces. Refused so that `encode(decode(bytes)) ==
    /// bytes` holds for every accepted stream, not only for streams this
    /// writer produced.
    #[error("non-canonical encoding of {what} {index}")]
    NonCanonicalRecord {
        /// Which section the record belongs to.
        what: &'static str,
        /// Zero-based index of the offending record in its section.
        index: usize,
    },
    /// A record carries a kind tag this format version does not define.
    #[error("unknown event record kind {found}")]
    UnknownRecordKind {
        /// The tag actually found.
        found: u8,
    },
    /// An observation payload carries a kind tag this format version does not
    /// define.
    #[error("unknown observation payload kind {found}")]
    UnknownPayloadKind {
        /// The tag actually found.
        found: u8,
    },
    /// An image record carries a pixel-format tag this format version does
    /// not define.
    #[error("unknown pixel format tag {found}")]
    UnknownPixelFormat {
        /// The tag actually found.
        found: u8,
    },
    /// A boolean-style flag byte is neither 0 nor 1.
    #[error("invalid {what} flag byte {found}")]
    UnknownFlag {
        /// Which flag was malformed.
        what: &'static str,
        /// The byte actually found.
        found: u8,
    },
    /// A [`SessionEvent`] variant added after this format version was frozen.
    /// Refused loudly; a new variant is a format-version bump.
    #[error("session event variant unsupported by format version {FORMAT_VERSION}")]
    UnsupportedEvent,
    /// A [`Payload`](auga_core::Payload) or
    /// [`PixelFormat`](auga_core::PixelFormat) variant added after this
    /// format version was frozen.
    #[error("observation payload unsupported by format version {FORMAT_VERSION}")]
    UnsupportedPayload,
    /// A **stored** rotation is degenerate (non-finite or near-zero norm) —
    /// an orientation that carries no rotation is never fabricated. A read
    /// error only: no live [`Rotation`](auga_core::Rotation) can be
    /// degenerate, and `codec::canonical_quaternion` refuses nothing.
    #[error("degenerate rotation: carries no orientation")]
    DegenerateRotation,
    /// A recorded probability is outside `[0, 1]` or non-finite.
    #[error("recorded confidence is not a valid probability")]
    InvalidProbability,
    /// A recorded covariance fails its symmetry/finiteness invariant.
    #[error("recorded covariance fails its invariant")]
    InvalidCovariance,
    /// A recorded buffer's declared dimensions disagree with its data length.
    #[error("recorded {what} buffer has inconsistent dimensions")]
    InvalidBuffer {
        /// Which buffer was inconsistent.
        what: &'static str,
    },
}

impl From<SessionFormatError> for SessionError {
    /// Maps a container failure onto the **frozen**
    /// [`SessionError`].
    /// `Storage` is the only variant, so the format detail is carried in its
    /// message rather than lost.
    fn from(err: SessionFormatError) -> Self {
        Self::Storage(err.to_string())
    }
}

// Recording

/// The recording half of the session seam over the `AUGASES\0` container.
///
/// # Canonical order is decided here, not at replay
///
/// The replay contract delivers events in `(stamp, source_id, seq)` order "on one
/// logical clock", and also requires "ties broken by that tuple, **never
/// by arrival**". This recorder therefore buffers the encoded records until
/// `finish` sorts them, so the *bytes* — not merely the
/// replayed sequence — are a pure function of the multiset of recorded
/// events:
///
/// - the sort key is `(stamp_ns, source_id, seq, kind)`, all integers read
///   back out of each record's own fixed prefix;
/// - ties are broken by comparing the records' **full encodings**, which
///   makes the order a *total* order on values. Two records can only tie
///   after that if they are byte-identical, and byte-identical records are
///   interchangeable, so the sorted sequence is unique;
/// - therefore no insertion index, no stable-sort assumption and no arrival
///   order can reach the output. `sort_unstable_by` is used deliberately:
///   with a total order, stability is not a property the result depends on.
///
/// The committed test `arrival_order_does_not_reach_the_container` feeds
/// three different arrival permutations of one event multiset and asserts the
/// container images are byte-identical.
///
/// # Bounded, not unbounded
///
/// Reordering requires the encoded events to remain buffered until `finish`,
/// so the buffer is explicitly capped ([`DEFAULT_MAX_EVENTS`],
/// [`DEFAULT_MAX_BYTES`]) and a write past the cap is reported as
/// [`SessionError::Storage`]. A caller that needs an unbounded session splits
/// it into segments; this type never grows without limit and never drops an
/// event it accepted.
///
/// # No clock, no RNG, no `HashMap`
///
/// Nothing on the record path reads a clock (the recorded stamps are data
/// supplied by the caller), draws a random number, or iterates a hash
/// container.
///
/// ```
/// use auga_core::config::ConfigHash;
/// use auga_core::{Observation, Payload, Recorder, Replayer, SessionEvent, SourceId, Timestamp};
/// use auga_io::session::{SessionHeader, SessionRecorder, SessionReplayer};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let header = SessionHeader::new(ConfigHash::from_bytes([3; 32]), "[map]\n".to_owned());
/// let mut recorder = SessionRecorder::new(header)?;
///
/// // Recorded out of order on purpose.
/// for ns in [20_i64, 10] {
///     recorder.record(&SessionEvent::Observation(Observation {
///         source: SourceId::new(1),
///         seq: ns as u64,
///         stamp: Timestamp::from_nanos(ns),
///         payload: Payload::Poses(Vec::new()),
///     }))?;
/// }
/// let bytes = recorder.finish()?;
///
/// // Replayed in canonical order regardless.
/// let mut replayer = SessionReplayer::open(&bytes)?;
/// let stamps: Vec<i64> = core::iter::from_fn(|| replayer.next())
///     .map(|e| match e {
///         SessionEvent::Observation(o) => o.stamp.as_nanos(),
///         _ => unreachable!(),
///     })
///     .collect();
/// assert_eq!(stamps, [10, 20]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct SessionRecorder {
    header_bytes: Vec<u8>,
    records: Vec<Vec<u8>>,
    record_bytes: usize,
    max_events: usize,
    max_bytes: usize,
}

impl SessionRecorder {
    /// A recorder for a session described by `header`, with the default
    /// bounds ([`DEFAULT_MAX_EVENTS`], [`DEFAULT_MAX_BYTES`]).
    ///
    /// The header is encoded eagerly, so a config or calibration that does
    /// not fit the container's `u32` counts fails **before** any event is
    /// accepted rather than at `finish`.
    ///
    /// # Errors
    ///
    /// [`SessionFormatError::CountOverflow`] when the config text is longer,
    /// or the calibration larger, than the format's `u32` counts admit.
    pub fn new(header: SessionHeader) -> Result<Self, SessionFormatError> {
        Self::with_limits(header, DEFAULT_MAX_EVENTS, DEFAULT_MAX_BYTES)
    }

    /// A recorder with caller-chosen bounds. `max_events` and `max_bytes`
    /// both apply; whichever is reached first stops accepting events.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new).
    pub fn with_limits(
        header: SessionHeader,
        max_events: usize,
        max_bytes: usize,
    ) -> Result<Self, SessionFormatError> {
        let calibration = header.calibration_bytes();
        let calibration_hash = SessionHash(*blake3::hash(&calibration).as_bytes());
        let config = header.config_toml.as_bytes();

        let mut out = Vec::with_capacity(HEADER_LEN + config.len() + calibration.len());
        out.extend_from_slice(&MAGIC);
        codec::put_u32(&mut out, FORMAT_VERSION);
        codec::put_u32(&mut out, 0); // reserved
        out.extend_from_slice(header.config_hash.as_bytes());
        out.extend_from_slice(calibration_hash.as_bytes());
        codec::put_u32(
            &mut out,
            u32::try_from(config.len()).map_err(|_| SessionFormatError::CountOverflow {
                what: "config text",
            })?,
        );
        codec::put_u32(
            &mut out,
            u32::try_from(header.calibration.len()).map_err(|_| {
                SessionFormatError::CountOverflow {
                    what: "calibration record",
                }
            })?,
        );
        // Event count is patched in at `finish`; a placeholder keeps the
        // header a fixed size.
        codec::put_u64(&mut out, 0);
        debug_assert_eq!(out.len(), HEADER_LEN);
        out.extend_from_slice(config);
        out.extend_from_slice(&calibration);

        Ok(Self {
            header_bytes: out,
            records: Vec::new(),
            record_bytes: 0,
            max_events,
            max_bytes,
        })
    }

    /// Events accepted so far.
    #[must_use]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Whether no event has been accepted yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Finishes the session and returns the complete container image.
    ///
    /// # Errors
    ///
    /// [`SessionFormatError::CountOverflow`] if the event count does not fit
    /// the format's `u64` — unreachable on any real platform, checked rather
    /// than assumed.
    pub fn finish(mut self) -> Result<Vec<u8>, SessionFormatError> {
        // Canonical order: a total order on the recorded values, so the
        // result does not depend on the order `record` saw them in.
        let mut keyed: Vec<(RecordKey, Vec<u8>)> = Vec::with_capacity(self.records.len());
        for record in self.records.drain(..) {
            keyed.push((RecordKey::of(&record)?, record));
        }
        keyed.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let count = u64::try_from(keyed.len()).map_err(|_| SessionFormatError::CountOverflow {
            what: "event record",
        })?;
        let mut out = self.header_bytes;
        out[EVENT_COUNT_OFFSET..HEADER_LEN].copy_from_slice(&count.to_le_bytes());
        out.reserve(self.record_bytes.saturating_add(CHECKSUM_LEN));
        for (_, record) in &keyed {
            out.extend_from_slice(record);
        }
        let checksum = *blake3::hash(&out).as_bytes();
        out.extend_from_slice(&checksum);
        Ok(out)
    }
}

impl Recorder for SessionRecorder {
    /// Appends one event to the session record.
    ///
    /// The event is encoded immediately, so an unrecordable event is reported
    /// at the call that produced it rather than at `finish`.
    ///
    /// # Errors
    ///
    /// The underlying storage cause is carried in the error message.
    fn record(&mut self, event: &SessionEvent) -> Result<(), SessionError> {
        if self.records.len() >= self.max_events {
            return Err(SessionError::Storage(format!(
                "session recorder full: {} events (limit {})",
                self.records.len(),
                self.max_events
            )));
        }
        let record = codec::encode_event(event)?;
        let total = self.record_bytes.saturating_add(record.len());
        if total > self.max_bytes {
            return Err(SessionError::Storage(format!(
                "session recorder full: {total} event bytes (limit {})",
                self.max_bytes
            )));
        }
        self.record_bytes = total;
        self.records.push(record);
        Ok(())
    }
}

// Replay

/// The replay half of the session seam over the `AUGASES\0` container.
///
/// [`open`](Self::open) validates the whole image up front — magic, version,
/// reserved word, checksum, calibration hash and **canonical record order** —
/// so [`Replayer::next`] is infallible by construction and a corrupt session
/// can never be half-replayed.
///
/// Events are delivered in the container's canonical
/// `(stamp, source_id, seq)` order; because the writer already sorted, replay
/// is a straight scan and adds no ordering opinion of its own.
#[derive(Debug)]
pub struct SessionReplayer {
    header: SessionHeader,
    calibration_hash: SessionHash,
    format_version: u32,
    events: Vec<SessionEvent>,
    next: usize,
}

impl SessionReplayer {
    /// Parses and fully validates a container image.
    ///
    /// # Errors
    ///
    /// [`SessionFormatError`] for a stream shorter than its 8-byte magic
    /// (`Truncated`), a stream with at least 8 bytes of foreign magic
    /// (`BadMagic`), or a valid-magic stream that is truncated, has a bad
    /// checksum, uses an unsupported version, is corrupt (calibration hash),
    /// is out of canonical order, or carries a record this format version
    /// does not define. The checksum of a valid-magic stream is verified
    /// before any other header field is trusted. Nothing partial is returned.
    pub fn open(bytes: &[u8]) -> Result<Self, SessionFormatError> {
        if bytes.len() < MAGIC.len() {
            return Err(SessionFormatError::Truncated {
                what: "session magic",
            });
        }
        if bytes[..MAGIC.len()] != MAGIC {
            return Err(SessionFormatError::BadMagic);
        }
        if bytes.len() < HEADER_LEN + CHECKSUM_LEN {
            return Err(SessionFormatError::Truncated {
                what: "session header",
            });
        }
        let split = bytes.len() - CHECKSUM_LEN;
        let (body, stored_checksum) = bytes.split_at(split);
        if *blake3::hash(body).as_bytes() != stored_checksum {
            return Err(SessionFormatError::ChecksumMismatch);
        }
        let mut cur = Cursor::new(body);
        // The magic was checked above; the checksum now protects all other
        // fields before the cursor reads them.
        let _magic = cur.take("session header", MAGIC.len())?;
        let format_version = cur.u32("session header")?;
        if format_version != FORMAT_VERSION {
            return Err(SessionFormatError::UnsupportedVersion {
                found: format_version,
            });
        }
        let reserved = cur.u32("session header")?;
        if reserved != 0 {
            return Err(SessionFormatError::ReservedNotZero { found: reserved });
        }
        let config_hash = ConfigHash::from_bytes(read_digest(&mut cur, "config hash")?);
        let calibration_hash = SessionHash(read_digest(&mut cur, "calibration hash")?);
        let config_len = read_count(&mut cur, "config text")?;
        let calibration_count = read_count(&mut cur, "calibration record")?;
        let event_count = usize::try_from(cur.u64("session header")?).map_err(|_| {
            SessionFormatError::CountOverflow {
                what: "event record",
            }
        })?;

        let config_toml = core::str::from_utf8(cur.take("config text", config_len)?)
            .map_err(|_| SessionFormatError::ConfigNotUtf8)?
            .to_owned();

        let calibration_section = cur.take(
            "calibration record",
            calibration_count
                .checked_mul(CALIBRATION_RECORD_LEN)
                .ok_or(SessionFormatError::CountOverflow {
                    what: "calibration record",
                })?,
        )?;
        let computed = SessionHash(*blake3::hash(calibration_section).as_bytes());
        if computed != calibration_hash {
            return Err(SessionFormatError::CalibrationHashMismatch {
                stored: calibration_hash,
                computed,
            });
        }
        let mut calibration_cursor = Cursor::new(calibration_section);
        let mut calibration = Vec::with_capacity(calibration_count.min(1 << 12));
        let mut canonical = Vec::with_capacity(CALIBRATION_RECORD_LEN);
        let mut previous_calibration: Option<((u32, u32), &[u8])> = None;
        for index in 0..calibration_count {
            let start = calibration_cursor.position();
            let mount = codec::decode_mount(&mut calibration_cursor)?;
            let record = calibration_section
                .get(start..calibration_cursor.position())
                .ok_or(SessionFormatError::Truncated {
                    what: "calibration record",
                })?;
            canonical.clear();
            codec::encode_mount(&mut canonical, &mount);
            if record != canonical {
                return Err(SessionFormatError::NonCanonicalRecord {
                    what: "calibration record",
                    index,
                });
            }
            let key = (mount.sensor.get(), mount.body.get());
            if let Some((previous_key, previous_record)) = previous_calibration
                && (key, record) < (previous_key, previous_record)
            {
                return Err(SessionFormatError::NonCanonicalCalibrationOrder { index });
            }
            previous_calibration = Some((key, record));
            calibration.push(mount);
        }

        let mut events = Vec::with_capacity(event_count.min(1 << 16));
        let mut previous: Option<(RecordKey, &[u8])> = None;
        let (mut reencoded, mut scratch) = (Vec::new(), Vec::new());
        for index in 0..event_count {
            // Peek the fixed prefix for the payload length, then take the
            // whole record in one slice so the canonical-order check compares
            // exactly the bytes the writer sorted on.
            let payload_len = {
                let prefix = body
                    .get(cur.position()..)
                    .ok_or(SessionFormatError::Truncated {
                        what: "event record",
                    })?;
                let mut peek = Cursor::new(prefix);
                let _ = peek.take("event record", 1 + 8 + 4 + 8)?;
                read_count(&mut peek, "event payload")?
            };
            let len = codec::RECORD_PREFIX_LEN.checked_add(payload_len).ok_or(
                SessionFormatError::CountOverflow {
                    what: "event payload",
                },
            )?;
            let record = cur.take("event record", len)?;

            let key = RecordKey::of(record)?;
            if let Some((prev_key, prev_bytes)) = previous
                && (key, record) < (prev_key, prev_bytes)
            {
                return Err(SessionFormatError::NonCanonicalOrder { index });
            }
            let event = codec::decode_event(record)?;
            codec::encode_event_into(&mut reencoded, &mut scratch, &event)?;
            if reencoded != record {
                return Err(SessionFormatError::NonCanonicalRecord {
                    what: "event record",
                    index,
                });
            }
            events.push(event);
            previous = Some((key, record));
        }
        if cur.remaining() != 0 {
            return Err(SessionFormatError::TrailingBytes {
                what: "event section",
            });
        }

        Ok(Self {
            header: SessionHeader {
                config_hash,
                config_toml,
                calibration,
            },
            calibration_hash,
            format_version,
            events,
            next: 0,
        })
    }

    /// The recorded header: full config, config hash and calibration.
    #[must_use]
    pub fn header(&self) -> &SessionHeader {
        &self.header
    }

    /// The container format version the stream declared.
    #[must_use]
    pub fn format_version(&self) -> u32 {
        self.format_version
    }

    /// The recorded config hash.
    #[must_use]
    pub fn config_hash(&self) -> ConfigHash {
        self.header.config_hash
    }

    /// The recorded calibration hash, re-verified against the calibration
    /// section at [`open`](Self::open).
    #[must_use]
    pub fn calibration_hash(&self) -> SessionHash {
        self.calibration_hash
    }

    /// Whether the recorded [`ConfigHash`] is the BLAKE3 of the recorded
    /// config text.
    ///
    /// Recording both the config **and** its hash makes this checkable rather
    /// than assumed: `false` means the session was recorded with a hash that
    /// does not describe its own config text, which a caller should treat as
    /// broken provenance. It is reported, never repaired — recomputing the
    /// hash would erase the evidence.
    #[must_use]
    pub fn config_hash_matches_config(&self) -> bool {
        *blake3::hash(self.header.config_toml.as_bytes()).as_bytes()
            == *self.header.config_hash.as_bytes()
    }

    /// The remaining events, in canonical order.
    #[must_use]
    pub fn remaining(&self) -> &[SessionEvent] {
        self.events.get(self.next..).unwrap_or(&[])
    }

    /// Every event in the session, in canonical order, without consuming the
    /// replayer.
    #[must_use]
    pub fn events(&self) -> &[SessionEvent] {
        &self.events
    }
}

impl Replayer for SessionReplayer {
    fn next(&mut self) -> Option<SessionEvent> {
        let event = self.events.get(self.next)?.clone();
        self.next += 1;
        Some(event)
    }
}

// Stream hash

/// BLAKE3 over the canonical encoding of an **ordered** session-event stream.
///
/// It hashes the events **in the order given**
/// and re-sorts nothing — that is deliberate, because a hash that sorted its
/// input would be blind to exactly the ordering defect the acceptance
/// criterion exists to catch.
///
/// The encoding is the container's own record encoding, so the hash is
/// architecture-independent for the same reasons the container is (see the
/// [module documentation](self)).
///
/// # Errors
///
/// [`SessionFormatError`] for an event this format version cannot encode.
///
/// ```
/// use auga_core::{Observation, Payload, SessionEvent, SourceId, Timestamp};
/// use auga_io::session::stream_hash;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let event = SessionEvent::Observation(Observation {
///     source: SourceId::new(1),
///     seq: 0,
///     stamp: Timestamp::ORIGIN,
///     payload: Payload::Poses(Vec::new()),
/// });
/// // Stable across runs, builds and machines: a pure function of the bytes.
/// assert_eq!(stream_hash([&event])?, stream_hash([&event])?);
/// # Ok(())
/// # }
/// ```
pub fn stream_hash<'a, I>(events: I) -> Result<SessionHash, SessionFormatError>
where
    I: IntoIterator<Item = &'a SessionEvent>,
{
    let mut hasher = blake3::Hasher::new();
    for event in events {
        hasher.update(&codec::encode_event(event)?);
    }
    Ok(SessionHash(*hasher.finalize().as_bytes()))
}

fn read_digest(cur: &mut Cursor<'_>, what: &'static str) -> Result<[u8; 32], SessionFormatError> {
    cur.take(what, 32)?
        .try_into()
        .map_err(|_| SessionFormatError::Truncated { what })
}

fn read_count(cur: &mut Cursor<'_>, what: &'static str) -> Result<usize, SessionFormatError> {
    usize::try_from(cur.u32(what)?).map_err(|_| SessionFormatError::CountOverflow { what })
}

#[cfg(test)]
mod tests {
    use super::*;
    use auga_core::{BodyId, Covariance6, Pose, Rotation, Sensor, SourceId};

    fn mount(sensor: u32) -> SensorMount {
        SensorMount {
            sensor: SourceId::new(sensor),
            body: BodyId::new(1),
            body_from_sensor: Pose::<Sensor, auga_core::Body>::from_parts(
                SourceId::new(sensor),
                BodyId::new(1),
                [0.0; 3],
                Rotation::identity(),
            ),
            covariance: Covariance6::from_row_major([0.0; 36]).expect("valid covariance"),
        }
    }

    #[test]
    fn reader_rejects_reordered_calibration_with_repaired_hashes() {
        let recorder = SessionRecorder::new(
            SessionHeader::new(ConfigHash::from_bytes([7; 32]), String::new())
                .with_calibration(vec![mount(1), mount(2)]),
        )
        .expect("header encodes");
        let mut bytes = recorder.finish().expect("empty session finishes");
        let first = HEADER_LEN;
        let second = first + CALIBRATION_RECORD_LEN;
        let mut reordered = bytes[first..second + CALIBRATION_RECORD_LEN].to_vec();
        reordered.rotate_left(CALIBRATION_RECORD_LEN);
        bytes[first..second + CALIBRATION_RECORD_LEN].copy_from_slice(&reordered);

        let calibration_hash =
            *blake3::hash(&bytes[first..second + CALIBRATION_RECORD_LEN]).as_bytes();
        bytes[48..80].copy_from_slice(&calibration_hash);
        let checksum_offset = bytes.len() - CHECKSUM_LEN;
        let checksum = *blake3::hash(&bytes[..checksum_offset]).as_bytes();
        bytes[checksum_offset..].copy_from_slice(&checksum);

        assert!(matches!(
            SessionReplayer::open(&bytes),
            Err(SessionFormatError::NonCanonicalCalibrationOrder { index: 1 })
        ));
    }
}
