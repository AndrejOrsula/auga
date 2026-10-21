//! Map persistence: [`Map::save`] / [`Map::load`] over the
//! `std::io` [`Write`](io::Write)/[`Read`](io::Read) *traits*.
//!
//! Persistence is distinct from session recording: terrain persists between
//! sessions, a multi-session reshaping campaign must resume where it
//! stopped, and a finished map is an artifact worth shipping. This module
//! owns only the *byte serialisation* of a [`Map`]; the caller owns where
//! the bytes go. There are no filesystem paths, no async, no network and no
//! clock here — trait-parameterised byte I/O is exactly the seam
//! the architecture assigns to `auga_core`, and the `persist`
//! feature keeps even this surface out of the `--no-default-features` /
//! wasm32 builds.
//!
//! # A loaded map is a prior, not an assertion
//!
//! Loading never re-creates the saved map's authority:
//!
//! - **Provenance mismatch rejects.** A stored voxel size, truncation or
//!   bounds that disagrees with the caller's current [`MapParams`] is an
//!   error — the map is never silently resampled or reinterpreted.
//! - **Weights are attenuated.** Every loaded fusion weight is scaled by an
//!   *explicit* [`AttenuationFactor`] — there is no default and no implicit
//!   1.0, so loading a prior at full weight is a visible caller decision,
//!   never an accident.
//!
//! # Format v1 (versioned, all multi-byte fields little-endian)
//!
//! A stream is `header · block records · checksum`. Sizes are fixed, so
//! every read is length-checked and truncated input fails with
//! [`PersistError::TruncatedInput`] — never a partial map.
//!
//! ## Header (117 bytes)
//!
//! | Offset | Bytes | Content |
//! |---|---|---|
//! | 0 | 8 | magic `b"AUGAMAP\0"` |
//! | 8 | 4 | format version as `u32` (this module writes [`FORMAT_VERSION`] = 1) |
//! | 12 | 4 | `voxel_size` as `f32` bit pattern |
//! | 16 | 4 | `truncation_voxels` as `f32` bit pattern |
//! | 20 | 1 | bounds flag: `0` unbounded, `1` bounded; other values reject |
//! | 21 | 12 | bounds minimum corner, 3 × `f32` bit pattern (+0.0 when unbounded) |
//! | 33 | 12 | bounds maximum corner, 3 × `f32` bit pattern (+0.0 when unbounded) |
//! | 45 | 32 | [`ConfigHash`] of the map config |
//! | 77 | 32 | [`MapStateHash`] of the saved map, before attenuation |
//! | 109 | 8 | block count as `u64` |
//!
//! ## Block record (5144 bytes each, ascending [`BlockId`] order)
//!
//! The first 3596 bytes match the canonical state-hash record in
//! [`state_hash`](super::state_hash) (`id`, `sdf`, `weight`, `m2`, `sources`);
//! persisted-only fields follow:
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
//! [`BlockState`](super::BlockState) is *not* serialised: format v1 defines
//! every persisted block as `Active` (the only state that exists). A new
//! block state is a format change and requires a version bump.
//!
//! ## Checksum (32 bytes)
//!
//! BLAKE3 over every preceding byte of the stream (header + all records).
//! The header's state-hash field is
//! additionally re-verified against the *reconstructed* map, so a layout
//! drift between writer and reader cannot pass silently either.
//! The checksum covers bytes; it does not replace header validation. `load`
//! validates the magic, version and header fields before reading the records
//! and checksum trailer, so an invalid header returns its specific error
//! even when its changed bytes would also make the checksum differ. The
//! checksum detects accidental corruption; it is not an authenticity check.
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
//!
//! # Example
//!
//! ```
//! use auga_core::config::ConfigHash;
//! use auga_core::Timestamp;
//! use auga_core::map::{AttenuationFactor, BlockId, Map, MapParams};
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
//! let config_hash = ConfigHash::from_bytes([7; 32]);
//! let mut bytes = Vec::new();
//! map.save(&mut bytes, config_hash)?;
//!
//! // Resuming at full weight is legal, but must be *stated*.
//! let factor = AttenuationFactor::new(1.0)?;
//! let (loaded, provenance) = Map::load(bytes.as_slice(), &params, factor)?;
//! assert_eq!(loaded.state_hash(), map.state_hash());
//! assert_eq!(provenance.state_hash, map.state_hash());
//! assert_eq!(provenance.config_hash, config_hash);
//! # Ok(())
//! # }
//! ```

use std::io;

use crate::config::ConfigHash;
use crate::time::Timestamp;

use super::index::VOXELS_PER_BLOCK;
use super::{Aabb, BlockId, Map, MapError, MapParams, MapStateHash, Voxel, VoxelIndex};

/// The map stream magic: `b"AUGAMAP\0"`.
pub const MAGIC: [u8; 8] = *b"AUGAMAP\0";

/// The format version this module writes; the only version it reads.
pub const FORMAT_VERSION: u32 = 1;

/// Header size in bytes (see the [module docs](self) for the layout).
const HEADER_BYTES: usize = 8 + 4 + 4 + 4 + 1 + 12 + 12 + 32 + 32 + 8;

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
}

/// The weight-attenuation factor applied to a loaded prior.
///
/// A validated fraction in `[0, 1]`; there is deliberately **no `Default`
/// impl and no implicit 1.0** — loading a prior at full weight must be an
/// explicit caller decision. `1.0` is "resume at full weight,
/// stated"; `0.0` is "keep the geometry record but trust none of it"
/// (every weight becomes 0, i.e. unobserved).
///
/// # Rounding and the floor rule
///
/// An attenuated weight is `round(w · factor)` computed in `f64`, rounding
/// to nearest with ties away from zero (inputs are non-negative, so ties
/// round up) — then **floored at 1 for any nonzero input weight when the
/// factor is nonzero**. The floor keeps an observed voxel observed at the
/// minimum representable confidence. The single exception is `factor == 0`,
/// which is the explicit request to discard all prior confidence.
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
/// are guaranteed equal to the caller's [`MapParams`] (a mismatch rejects
/// the load); the hashes and the factor are for the caller's policy and
/// records.
#[derive(Debug, Clone, Copy, PartialEq)]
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
    /// little-endian byte stream (format v1 in the [module docs](self)):
    /// header (with `config_hash` and the current [`Map::state_hash`]),
    /// every allocated block in ascending [`BlockId`] order, and a trailing
    /// BLAKE3 checksum of the whole stream.
    ///
    /// # Errors
    ///
    /// [`PersistError::Io`] when `w` fails; nothing else can fail on save.
    pub fn save(&self, mut w: impl io::Write, config_hash: ConfigHash) -> Result<(), PersistError> {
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
        checksum.update(&header);
        w.write_all(&header)?;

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
    /// **A loaded map is a prior, not an assertion**: the stored
    /// geometry parameters must match the caller's current `expected`
    /// [`MapParams`] exactly — a mismatched voxel size, truncation or
    /// bounds **rejects** the load, the map is never resampled — and every
    /// loaded fusion weight is scaled by the explicit `attenuation` factor
    /// (rounding and floor rule at [`AttenuationFactor`]), so prior terrain
    /// is a starting point fresh observations can overturn, not an
    /// unforgettable assertion. The factor actually applied is recorded in
    /// the returned provenance; the provenance's
    /// [`state_hash`](MapProvenance::state_hash) identifies the map **as
    /// saved**, before attenuation.
    ///
    /// The returned map is built with `expected` (in particular the
    /// caller's `block_capacity` sizes the pool). Exactly the stream's
    /// `header · records · checksum` bytes are consumed; trailing bytes in
    /// `r` are left unread.
    ///
    /// # Errors
    ///
    /// Every failure returns *no* map — never a partial one:
    ///
    /// - [`PersistError::BadMagic`] / [`PersistError::UnsupportedVersion`] /
    ///   [`PersistError::InvalidHeader`] — not a readable map stream;
    /// - [`PersistError::TruncatedInput`] — the stream ended early
    ///   (anywhere: header, mid-record, checksum);
    /// - [`PersistError::VoxelSizeMismatch`] /
    ///   [`PersistError::TruncationMismatch`] /
    ///   [`PersistError::BoundsMismatch`] — provenance mismatch with
    ///   `expected` (compared exactly, no tolerance);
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
        attenuation: AttenuationFactor,
    ) -> Result<(Self, MapProvenance), PersistError> {
        // Validates the caller's params exactly as `Map::new` does.
        let mut map = Self::new(*expected)?;

        let mut checksum = blake3::Hasher::new();
        let mut header = [0_u8; HEADER_BYTES];
        read_exact(&mut r, &mut header, "header")?;
        checksum.update(&header);

        let mut at = 0;
        if take::<8, HEADER_BYTES>(&header, &mut at) != MAGIC {
            return Err(PersistError::BadMagic);
        }
        let version = u32::from_le_bytes(take(&header, &mut at));
        if version != FORMAT_VERSION {
            return Err(PersistError::UnsupportedVersion { found: version });
        }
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
        let bounds_flag = take::<1, HEADER_BYTES>(&header, &mut at)[0];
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

    fn saved(map: &Map) -> Vec<u8> {
        let mut bytes = Vec::new();
        map.save(&mut bytes, cfg())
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
        let (loaded, prov) = Map::load(bytes.as_slice(), &params(), full()).expect("round trip");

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
    }

    #[test]
    fn empty_map_round_trips() {
        let map = Map::new(params()).expect("valid params");
        let bytes = saved(&map);
        assert_eq!(bytes.len(), 117 + 32, "header + checksum only");
        let (loaded, prov) = Map::load(bytes.as_slice(), &params(), full()).expect("round trip");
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
            Map::load(bytes.as_slice(), &bounded_params(), full()).expect("round trip");
        assert_eq!(loaded.state_hash(), map.state_hash());
        assert_eq!(prov.bounds, bounded_params().bounds);
    }

    #[test]
    fn resumed_map_behaves_identically_under_further_updates() {
        let mut original = fixture(params());
        let bytes = saved(&original);
        let (mut resumed, _) = Map::load(bytes.as_slice(), &params(), full()).expect("round trip");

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
        let (loaded, _) = Map::load(&mut cursor, &params(), full()).expect("round trip");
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
            Map::load(bytes.as_slice(), &other, full()),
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
            Map::load(bytes.as_slice(), &other, full()),
            Err(PersistError::TruncationMismatch { stored, expected })
                if stored == 4.0 && expected == 5.0
        ));
    }

    #[test]
    fn bounds_mismatch_is_rejected_in_every_direction() {
        // Stored unbounded, expected bounded.
        let bytes = saved(&fixture(params()));
        assert!(matches!(
            Map::load(bytes.as_slice(), &bounded_params(), full()),
            Err(PersistError::BoundsMismatch {
                stored: None,
                expected: Some(_)
            })
        ));
        // Stored bounded, expected unbounded.
        let bytes = saved(&fixture(bounded_params()));
        assert!(matches!(
            Map::load(bytes.as_slice(), &params(), full()),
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
            Map::load(bytes.as_slice(), &other, full()),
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
                        Map::load(bytes.as_slice(), &params(), full()),
                        Err(PersistError::InvalidHeader { .. })
                    ),
                    "corner at offset {offset} with bits {bits:#010x} must be rejected"
                );
            }
        }
    }

    // --- Version / magic / structure rejection ----------------------------

    #[test]
    fn unknown_version_is_rejected() {
        let mut bytes = saved(&fixture(params()));
        bytes[8..12].copy_from_slice(&2_u32.to_le_bytes());
        refresh_checksum(&mut bytes);
        assert!(matches!(
            Map::load(bytes.as_slice(), &params(), full()),
            Err(PersistError::UnsupportedVersion { found: 2 })
        ));
    }

    #[test]
    fn bad_magic_is_rejected() {
        let mut bytes = saved(&fixture(params()));
        bytes[0] ^= 0xFF;
        refresh_checksum(&mut bytes);
        assert!(matches!(
            Map::load(bytes.as_slice(), &params(), full()),
            Err(PersistError::BadMagic)
        ));
    }

    #[test]
    fn invalid_header_fields_are_rejected() {
        // Non-finite voxel size.
        let mut bytes = saved(&fixture(params()));
        bytes[12..16].copy_from_slice(&f32::NAN.to_bits().to_le_bytes());
        assert!(matches!(
            Map::load(bytes.as_slice(), &params(), full()),
            Err(PersistError::InvalidHeader { .. })
        ));
        // Bounds flag out of range.
        let mut bytes = saved(&fixture(params()));
        bytes[20] = 3;
        assert!(matches!(
            Map::load(bytes.as_slice(), &params(), full()),
            Err(PersistError::InvalidHeader { .. })
        ));
        // Bounded stream whose corners are min > max.
        let mut bytes = saved(&fixture(bounded_params()));
        bytes[21..25].copy_from_slice(&9.0_f32.to_bits().to_le_bytes());
        assert!(matches!(
            Map::load(bytes.as_slice(), &bounded_params(), full()),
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
                        Map::load(bytes.as_slice(), &params(), full()),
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

        let (loaded, _) = Map::load(bytes.as_slice(), &exact_capacity, full())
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
            Map::load(bytes.as_slice(), &tiny, full()),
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
        let (a, b) = (117, 117 + 5144);
        let first = bytes[a..a + 5144].to_vec();
        let second = bytes[b..b + 5144].to_vec();
        bytes[a..a + 5144].copy_from_slice(&second);
        bytes[b..b + 5144].copy_from_slice(&first);
        assert!(matches!(
            Map::load(bytes.as_slice(), &params(), full()),
            Err(PersistError::NonCanonicalOrder { index: 1 })
        ));
        // A duplicated id is the equal case of the same check.
        let mut bytes = saved(&map);
        let first = bytes[a..a + 5144].to_vec();
        bytes[b..b + 5144].copy_from_slice(&first);
        assert!(matches!(
            Map::load(bytes.as_slice(), &params(), full()),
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
        assert!(Map::load(bytes.as_slice(), &params(), full()).is_ok());
        for len in 0..bytes.len() {
            let err = Map::load(&bytes[..len], &params(), full())
                .map(|_| ())
                .expect_err("a strict prefix must never load");
            let expected_what = if len < 117 {
                "header"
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
            117 + 12,        // first record, first sdf byte
            117 + 3596,      // first record, first rgb byte
            117 + 5132,      // first record, first meta byte
            117 + 5144 + 40, // second record, mid-sdf
        ] {
            let mut bytes = baseline.clone();
            bytes[offset] ^= 0x01;
            assert!(
                matches!(
                    Map::load(bytes.as_slice(), &params(), full()),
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
            Map::load(bytes.as_slice(), &params(), full()),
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
        let (loaded, prov) = Map::load(bytes.as_slice(), &params(), half).expect("round trip");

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
        let (loaded, prov) = Map::load(bytes.as_slice(), &params(), zero).expect("round trip");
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
        assert_eq!(HEADER_BYTES, 117);
        assert_eq!(&bytes[0..8], b"AUGAMAP\0");
        assert_eq!(&bytes[8..12], &1_u32.to_le_bytes());
        assert_eq!(&bytes[12..16], &0.05_f32.to_bits().to_le_bytes());
        assert_eq!(&bytes[16..20], &4.0_f32.to_bits().to_le_bytes());
        assert_eq!(bytes[20], 1);
        assert_eq!(&bytes[21..25], &(-2.0_f32).to_bits().to_le_bytes());
        assert_eq!(&bytes[33..37], &2.0_f32.to_bits().to_le_bytes());
        assert_eq!(&bytes[45..77], cfg().as_bytes());
        assert_eq!(&bytes[77..109], map.state_hash().as_bytes());
        assert_eq!(&bytes[109..117], &(map.len() as u64).to_le_bytes());
    }

    #[test]
    fn record_prefixes_are_exactly_the_state_hash_records() {
        let map = fixture(params());
        let bytes = saved(&map);
        assert_eq!(RECORD_BYTES, 5144);
        assert_eq!(STATE_RECORD_BYTES, 3596);
        let mut hasher = blake3::Hasher::new();
        for i in 0..map.len() {
            let start = HEADER_BYTES + i * RECORD_BYTES;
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
        let rec = &bytes[HEADER_BYTES..HEADER_BYTES + RECORD_BYTES];
        let l = vi.linear();
        assert_eq!(&rec[3596 + 3 * l..3596 + 3 * l + 3], &[0xAA, 0xBB, 0xCC]);
        assert_eq!(&rec[5132..5140], &987_654_322_i64.to_le_bytes());
        assert_eq!(&rec[5140..5144], &2_u32.to_le_bytes());
    }
}
