//! Device block-image layout: the same bytes as
//! [`VoxelBlock`]'s field-major arrays,
//! packed into `u32` storage words.
//!
//! One *block image* is the five field arrays of one block, concatenated
//! in declaration order, each field in x-fastest linear voxel order and
//! **little-endian** within each word (both the host targets and WGSL
//! storage buffers are little-endian; the ungated tests below pin the
//! byte order against hand-written fixtures, in both directions):
//!
//! | field     | element    | bytes | words | word offset |
//! |-----------|------------|-------|-------|-------------|
//! | `sdf`     | `i16`      | 1024  | 256   | [`SDF_WORD_OFFSET`] = 0 |
//! | `weight`  | `u16`      | 1024  | 256   | [`WEIGHT_WORD_OFFSET`] = 256 |
//! | `m2`      | `u16`      | 1024  | 256   | [`M2_WORD_OFFSET`] = 512 |
//! | `rgb`     | `[u8; 3]`  | 1536  | 384   | [`RGB_WORD_OFFSET`] = 768 |
//! | `sources` | `u8`       | 512   | 128   | [`SOURCES_WORD_OFFSET`] = 1152 |
//!
//! Total [`WORDS_PER_BLOCK_IMAGE`] = 1280 words = 5120 bytes per block. A
//! device buffer holds `n` block images back to back, in the sorted
//! candidate order the update pass traverses.
//!
//! **Why the quad ownership unit** ([`geom`](super::geom)): 10 bytes per
//! voxel do not tile `u32` words, but 4 consecutive voxels do — exactly
//! 2 sdf words, 2 weight words, 2 m2 words, 3 rgb words and 1 sources
//! word, with no word shared between quads. One thread per quad therefore
//! owns whole words in every field and no write collision can exist.

use auga_core::map::{VOXELS_PER_BLOCK, Voxel, VoxelBlock, VoxelIndex};

/// `u32` words per device block image (5120 bytes).
pub const WORDS_PER_BLOCK_IMAGE: usize = 1280;

/// Word offset of the `i16` sdf array (256 words).
pub const SDF_WORD_OFFSET: usize = 0;
/// Word offset of the `u16` weight array (256 words).
pub const WEIGHT_WORD_OFFSET: usize = 256;
/// Word offset of the `u16` m2 array (256 words).
pub const M2_WORD_OFFSET: usize = 512;
/// Word offset of the `[u8; 3]` rgb array (384 words).
pub const RGB_WORD_OFFSET: usize = 768;
/// Word offset of the `u8` sources array (128 words).
pub const SOURCES_WORD_OFFSET: usize = 1152;

/// Packs one block's voxel state into a device block image —
/// direction 1 of the asserted layout identity.
///
/// Pure byte re-arrangement: no interpretation, no scaling. The inverse
/// is [`unpack_block`]; the ungated tests assert both compositions are
/// the identity.
pub fn pack_block(block: &VoxelBlock, out: &mut [u32; WORDS_PER_BLOCK_IMAGE]) {
    let sdf = block.sdf();
    let weight = block.weight();
    let m2 = block.m2();
    for w in 0..VOXELS_PER_BLOCK / 2 {
        out[SDF_WORD_OFFSET + w] =
            u32::from(sdf[2 * w] as u16) | (u32::from(sdf[2 * w + 1] as u16) << 16);
        out[WEIGHT_WORD_OFFSET + w] =
            u32::from(weight[2 * w]) | (u32::from(weight[2 * w + 1]) << 16);
        out[M2_WORD_OFFSET + w] = u32::from(m2[2 * w]) | (u32::from(m2[2 * w + 1]) << 16);
    }
    let rgb = block.rgb();
    let rgb_byte = |i: usize| rgb[i / 3][i % 3];
    for w in 0..384 {
        out[RGB_WORD_OFFSET + w] = u32::from_le_bytes([
            rgb_byte(4 * w),
            rgb_byte(4 * w + 1),
            rgb_byte(4 * w + 2),
            rgb_byte(4 * w + 3),
        ]);
    }
    let sources = block.sources();
    for w in 0..VOXELS_PER_BLOCK / 4 {
        out[SOURCES_WORD_OFFSET + w] = u32::from_le_bytes([
            sources[4 * w],
            sources[4 * w + 1],
            sources[4 * w + 2],
            sources[4 * w + 3],
        ]);
    }
}

/// Unpacks a device block image back into a [`VoxelBlock`] —
/// direction 2 of the asserted layout identity.
#[must_use]
pub fn unpack_block(words: &[u32; WORDS_PER_BLOCK_IMAGE]) -> VoxelBlock {
    let mut block = VoxelBlock::default();
    for linear in 0..VOXELS_PER_BLOCK {
        let Some(vi) = VoxelIndex::from_linear(linear) else {
            continue; // unreachable: linear < 512 by loop bound
        };
        let half =
            |word: u32, hi: bool| -> u16 { if hi { (word >> 16) as u16 } else { word as u16 } };
        let hi = linear % 2 == 1;
        let sdf = half(words[SDF_WORD_OFFSET + linear / 2], hi) as i16;
        let weight = half(words[WEIGHT_WORD_OFFSET + linear / 2], hi);
        let m2 = half(words[M2_WORD_OFFSET + linear / 2], hi);
        let byte =
            |flat: usize| -> u8 { (words[RGB_WORD_OFFSET + flat / 4] >> ((flat % 4) * 8)) as u8 };
        let rgb = [byte(3 * linear), byte(3 * linear + 1), byte(3 * linear + 2)];
        let sources = (words[SOURCES_WORD_OFFSET + linear / 4] >> ((linear % 4) * 8)) as u8;
        block.set_voxel(
            vi,
            Voxel {
                sdf,
                weight,
                m2,
                rgb,
                sources,
            },
        );
    }
    block
}

/// Serialises words to the little-endian byte stream a device buffer
/// holds (upload direction). Inverse of [`words_from_le_bytes`].
///
/// # Errors
///
/// Returns [`LayoutAllocationError::Allocation`] if the byte count
/// overflows or the output buffer cannot be reserved.
pub fn words_to_le_bytes(words: &[u32]) -> Result<Vec<u8>, LayoutAllocationError> {
    let byte_len = checked_layout_len(words.len(), 4, "word byte stream")?;
    let mut out = Vec::new();
    out.try_reserve_exact(byte_len)
        .map_err(|_| LayoutAllocationError::Allocation {
            what: "word byte stream",
        })?;
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    Ok(out)
}

/// Deserialises a device byte stream back to words (readback direction).
/// Trailing bytes that do not fill a word are ignored (a well-formed
/// readback never has any; tolerating them keeps the function total).
///
/// # Errors
///
/// Returns [`LayoutAllocationError::Allocation`] if the output buffer
/// cannot be reserved.
pub fn words_from_le_bytes(bytes: &[u8]) -> Result<Vec<u32>, LayoutAllocationError> {
    let words = bytes.chunks_exact(4);
    let mut out = Vec::new();
    out.try_reserve_exact(words.len())
        .map_err(|_| LayoutAllocationError::Allocation {
            what: "word readback",
        })?;
    out.extend(words.map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
    Ok(out)
}

/// A failure while allocating a host-side device-layout conversion buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum LayoutAllocationError {
    /// The output length overflowed or the buffer reservation failed.
    #[error("could not reserve {what}")]
    Allocation {
        /// The buffer or size calculation that failed.
        what: &'static str,
    },
}

fn checked_layout_len(
    len: usize,
    factor: usize,
    what: &'static str,
) -> Result<usize, LayoutAllocationError> {
    len.checked_mul(factor)
        .ok_or(LayoutAllocationError::Allocation { what })
}

/// Maximum source exclusions accepted by one GPU integration call.
///
/// Includes inactive exclusions: masks are refused rather than truncated.
/// Bounds upload to 98,312 bytes and the device containment scan to 4096 boxes.
pub const MAX_MASK_VOLUMES: usize = 4096;

/// A refused GPU mask upload, available without a GPU dependency.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum MaskUploadError {
    /// The source mask exceeds the documented per-call bound.
    #[error("mask has {count} volumes; GPU limit is {limit}")]
    TooManyVolumes {
        /// Source exclusion count (including inactive intervals).
        count: usize,
        /// Maximum accepted count.
        limit: usize,
    },
    /// Fallible reservation of the bounded upload failed.
    #[error("could not reserve GPU mask upload")]
    Allocation,
}

/// Encoded mask buffer, independent of the GPU runtime.
///
/// Little-endian `u32` words: `[active_count, occupied_weight_q16]`, then
/// six IEEE-754 f32 bit patterns per active box, `[lo_x, lo_y, lo_z,
/// hi_x, hi_y, hi_z]`. Closed time intervals are selected on the host with
/// exact timestamps; boxes retain source order and closed spatial faces.
/// Empty uploads still contain the two-word header. No padding or native
/// Rust struct layout crosses the device boundary.
#[derive(Debug)]
pub struct MaskUpload {
    bytes: Vec<u8>,
}

impl MaskUpload {
    /// Encodes active exclusions, refusing an oversized source mask before
    /// allocating. Reservation is fallible; no box is silently dropped.
    pub fn encode(
        mask: &crate::dynamics::HullMask,
        stamp: auga_core::Timestamp,
    ) -> Result<Self, MaskUploadError> {
        let count = mask.exclusions().len();
        if count > MAX_MASK_VOLUMES {
            return Err(MaskUploadError::TooManyVolumes {
                count,
                limit: MAX_MASK_VOLUMES,
            });
        }
        let active = mask
            .exclusions()
            .iter()
            .filter(|e| e.volume.from <= stamp && stamp <= e.volume.until);
        let active_count = active.clone().count();
        let count_word = u32::try_from(active_count).map_err(|_| MaskUploadError::Allocation)?;
        let byte_count = active_count
            .checked_mul(24)
            .and_then(|bytes| bytes.checked_add(8))
            .ok_or(MaskUploadError::Allocation)?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(byte_count)
            .map_err(|_| MaskUploadError::Allocation)?;
        bytes.extend_from_slice(&count_word.to_le_bytes());
        bytes.extend_from_slice(&mask.occupied_weight_q16().to_le_bytes());
        for e in active {
            for coordinate in e
                .volume
                .volume
                .min()
                .into_iter()
                .chain(e.volume.volume.max())
            {
                bytes.extend_from_slice(&coordinate.to_le_bytes());
            }
        }
        Ok(Self { bytes })
    }

    /// Exact storage-buffer bytes, including the two-word header.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test fixtures may panic")]
mod tests {
    use super::*;

    #[test]
    fn mask_upload_pins_bits_order_and_inclusive_time_selection() {
        use crate::gpu::test_support::{mask, volume};
        use auga_core::Timestamp;
        let mut second = volume(20, 30);
        second.volume = auga_core::Aabb::new([-0.0, 0.25, 0.5], [1.0, 2.0, 3.0]).unwrap();
        let mask = mask(vec![volume(10, 20), second, volume(21, 30)], &[], 32768);
        let expected = [
            2,
            32768,
            (-1.0f32).to_bits(),
            (-2.0f32).to_bits(),
            (-3.0f32).to_bits(),
            4.0f32.to_bits(),
            5.0f32.to_bits(),
            6.0f32.to_bits(),
            (-0.0f32).to_bits(),
            0.25f32.to_bits(),
            0.5f32.to_bits(),
            1.0f32.to_bits(),
            2.0f32.to_bits(),
            3.0f32.to_bits(),
        ];
        let upload = MaskUpload::encode(&mask, Timestamp::from_nanos(20)).unwrap();
        assert_eq!(words_from_le_bytes(upload.bytes()).unwrap(), expected);
        assert_eq!(
            MaskUpload::encode(&mask, Timestamp::from_nanos(9))
                .unwrap()
                .bytes(),
            &[0, 0, 0, 0, 0, 128, 0, 0]
        );
        assert_eq!(
            words_from_le_bytes(
                MaskUpload::encode(
                    &crate::dynamics::HullMask::empty(),
                    Timestamp::from_nanos(0)
                )
                .unwrap()
                .bytes()
            )
            .unwrap(),
            [0, 65536]
        );
    }

    #[test]
    fn mask_upload_refuses_over_limit_including_inactive_volumes() {
        use crate::gpu::test_support::{mask, volume};
        use auga_core::Timestamp;
        for stamp in [0, 15] {
            let at_limit = mask(vec![volume(10, 20); MAX_MASK_VOLUMES], &[], 0);
            let upload = MaskUpload::encode(&at_limit, Timestamp::from_nanos(stamp)).unwrap();
            let active = if stamp == 15 { MAX_MASK_VOLUMES } else { 0 };
            assert_eq!(upload.bytes().len(), 8 + active * 24);
            assert_eq!(
                words_from_le_bytes(upload.bytes()).unwrap()[0],
                u32::try_from(active).unwrap()
            );
            let too_many = mask(vec![volume(10, 20); MAX_MASK_VOLUMES + 1], &[], 0);
            assert_eq!(
                MaskUpload::encode(&too_many, Timestamp::from_nanos(stamp)).unwrap_err(),
                MaskUploadError::TooManyVolumes {
                    count: MAX_MASK_VOLUMES + 1,
                    limit: MAX_MASK_VOLUMES
                }
            );
        }
    }

    fn fixture_block() -> VoxelBlock {
        let mut b = VoxelBlock::default();
        for linear in 0..VOXELS_PER_BLOCK {
            let vi = VoxelIndex::from_linear(linear).expect("linear < 512");
            b.set_voxel(
                vi,
                Voxel {
                    sdf: (linear as i16).wrapping_mul(-131),
                    weight: (linear as u16).wrapping_mul(257),
                    m2: (linear as u16) ^ 0xA5A5,
                    rgb: [linear as u8, (linear / 2) as u8, (255 - linear % 256) as u8],
                    sources: (linear % 256) as u8,
                },
            );
        }
        b
    }

    #[test]
    fn pack_then_unpack_is_the_identity_on_voxel_state() {
        let b = fixture_block();
        let mut words = [0_u32; WORDS_PER_BLOCK_IMAGE];
        pack_block(&b, &mut words);
        assert_eq!(
            unpack_block(&words),
            b,
            "direction 1: block → image → block"
        );
    }

    #[test]
    fn unpack_then_pack_is_the_identity_on_device_words() {
        // Direction 2: an arbitrary word image survives the round trip —
        // proves no bit of device state is dropped or aliased.
        let mut words = [0_u32; WORDS_PER_BLOCK_IMAGE];
        let mut x = 0x1234_5678_u32;
        for w in words.iter_mut() {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223); // LCG
            *w = x;
        }
        let mut repacked = [0_u32; WORDS_PER_BLOCK_IMAGE];
        pack_block(&unpack_block(&words), &mut repacked);
        assert_eq!(repacked, words, "direction 2: image → block → image");
    }

    #[test]
    fn byte_order_is_little_endian_by_hand_fixture() {
        // Voxel 0: sdf = 0x0201, voxel 1: sdf = 0x0403 → first sdf word
        // must be 0x04030201 and its LE byte stream 01 02 03 04.
        let mut b = VoxelBlock::default();
        let v0 = VoxelIndex::from_linear(0).expect("0 < 512");
        let v1 = VoxelIndex::from_linear(1).expect("1 < 512");
        b.set_voxel(
            v0,
            Voxel {
                sdf: 0x0201,
                rgb: [0xAA, 0xBB, 0xCC],
                ..Voxel::default()
            },
        );
        b.set_voxel(
            v1,
            Voxel {
                sdf: 0x0403,
                rgb: [0xDD, 0, 0],
                sources: 0x7F,
                ..Voxel::default()
            },
        );
        let mut words = [0_u32; WORDS_PER_BLOCK_IMAGE];
        pack_block(&b, &mut words);
        assert_eq!(words[SDF_WORD_OFFSET], 0x0403_0201);
        // rgb flat bytes: v0 = AA BB CC, v1 = DD 00 00 → first rgb word
        // holds AA BB CC DD (LE), i.e. 0xDDCCBBAA.
        assert_eq!(words[RGB_WORD_OFFSET], 0xDDCC_BBAA);
        // sources: voxel 1's 0x7F sits in byte 1 of the first word.
        assert_eq!(words[SOURCES_WORD_OFFSET], 0x0000_7F00);
        assert_eq!(
            &words_to_le_bytes(&words[..1]).unwrap(),
            &[0x01, 0x02, 0x03, 0x04]
        );
        assert_eq!(
            words_from_le_bytes(&[0x01, 0x02, 0x03, 0x04]).unwrap(),
            vec![0x0403_0201]
        );
    }

    #[test]
    fn layout_byte_size_rejects_overflow() {
        assert_eq!(
            checked_layout_len(usize::MAX, 4, "test word byte stream"),
            Err(LayoutAllocationError::Allocation {
                what: "test word byte stream"
            })
        );
        assert_eq!(checked_layout_len(7, 4, "test word byte stream"), Ok(28));
    }

    #[test]
    fn layout_allocation_error_names_the_buffer() {
        let error = LayoutAllocationError::Allocation {
            what: "word byte stream",
        };
        assert_eq!(error.to_string(), "could not reserve word byte stream");
    }

    #[test]
    fn negative_sdf_survives_halfword_sign_extension() {
        let mut b = VoxelBlock::default();
        for (linear, sdf) in [(0_usize, -32767_i16), (1, -1), (2, 32767), (3, i16::MIN)] {
            let vi = VoxelIndex::from_linear(linear).expect("linear < 512");
            b.set_voxel(
                vi,
                Voxel {
                    sdf,
                    ..Voxel::default()
                },
            );
        }
        let mut words = [0_u32; WORDS_PER_BLOCK_IMAGE];
        pack_block(&b, &mut words);
        let back = unpack_block(&words);
        for linear in 0..4 {
            let vi = VoxelIndex::from_linear(linear).expect("linear < 512");
            assert_eq!(back.voxel(vi).sdf, b.voxel(vi).sdf);
        }
    }
}
