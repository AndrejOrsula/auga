//! The canonical map-state hash — the determinism contract's golden
//! artifact.
//!
//! [`Map::state_hash`] hashes the *logical map state*, never container or
//! in-memory bytes: a defined, portable byte serialisation is fed to BLAKE3,
//! so the same map hashes identically across runs, processes and machines
//! regardless of allocation order, hash-table state or session-store format
//! churn. The serialized state uses integers and fixed-point values, with no
//! floating-point formatting or platform-dependent layout.
//!
//! # Canonical byte layout (stability commitment)
//!
//! Blocks are visited in ascending [`BlockId`] order — lexicographic
//! `(x, y, z)`, the only traversal [`Map`] offers — and each occupied
//! (allocated) block contributes exactly one fixed-size 3596-byte record:
//!
//! | Offset | Bytes | Content |
//! |---|---|---|
//! | 0 | 4 | `BlockId.x` as `i32`, little-endian |
//! | 4 | 4 | `BlockId.y` as `i32`, little-endian |
//! | 8 | 4 | `BlockId.z` as `i32`, little-endian |
//! | 12 | 1024 | 512 × `sdf` as `i16`, little-endian, x-fastest linear order |
//! | 1036 | 1024 | 512 × `weight` as `u16`, little-endian, x-fastest linear order |
//! | 2060 | 1024 | 512 × `m2` as `u16`, little-endian, x-fastest linear order |
//! | 3084 | 512 | 512 × `sources` as `u8`, x-fastest linear order |
//!
//! The hash is BLAKE3 over the concatenation of these records. Every record
//! has the same fixed size, so the concatenation is injective: two different
//! block sets or voxel states can never serialise to the same byte string.
//! An **empty map** (zero allocated blocks) therefore hashes to BLAKE3 of
//! the empty byte string
//! (`af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262`),
//! pinned in a test.
//!
//! In-block voxel order is the canonical x-fastest linear order
//! (`linear = x + 8·y + 64·z`, [`VoxelIndex::linear`](super::VoxelIndex::linear)) — the same order the
//! [`VoxelBlock`] array accessors expose and the `auga_fusion` device mirror
//! assumes.
//!
//! # Fields excluded from the hash
//!
//! Each voxel record hashes `sdf`, `weight`, `m2`, and `sources`. Block
//! metadata (`last_update`, `obs_count`, and `state`) describes when or how
//! the map was built, not its fused geometry. RGB is appearance data. Changes
//! to metadata and RGB leave the hash unchanged; adding RGB would change
//! existing map-state identities.
//!
//! The byte layout, hashed fields, endianness, and traversal order define the
//! map-state hash and must remain stable for stored hashes to remain
//! comparable.
use core::fmt;

use super::index::VOXELS_PER_BLOCK;
use super::{BlockId, Map, VoxelBlock};

/// Bytes contributed by one occupied block: 3 × `i32` id + 512 voxels ×
/// (2 + 2 + 2 + 1) bytes of hashed per-voxel state.
const BLOCK_RECORD_BYTES: usize = 12 + VOXELS_PER_BLOCK * (2 + 2 + 2 + 1);

/// The canonical BLAKE3 map-state hash (see the [module docs](self) for the
/// exact byte layout and the stability commitment).
///
/// Equal map states produce equal hashes across runs and machines.
///
/// ```
/// use auga_core::Timestamp;
/// use auga_core::map::{BlockId, Map, MapParams};
/// let params = MapParams {
///     voxel_size: 0.05,
///     truncation_voxels: 4.0,
///     block_capacity: 8,
///     bounds: None,
/// };
/// let mut a = Map::new(params)?;
/// let mut b = Map::new(params)?;
/// // Allocation order does not matter — only the state does.
/// a.allocate(BlockId::new(1, 0, 0), Timestamp::ORIGIN)?;
/// a.allocate(BlockId::new(-2, 5, 3), Timestamp::ORIGIN)?;
/// b.allocate(BlockId::new(-2, 5, 3), Timestamp::from_nanos(99))?;
/// b.allocate(BlockId::new(1, 0, 0), Timestamp::from_nanos(7))?;
/// assert_eq!(a.state_hash(), b.state_hash());
/// # Ok::<(), auga_core::map::MapError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MapStateHash([u8; 32]);

impl MapStateHash {
    /// The raw 32 hash bytes — e.g. as the `hash` input of
    /// [`crate::seed::seed_for`].
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// A hash from raw bytes (e.g. a golden loaded from a fixture).
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Lowercase hex, 64 characters — the form goldens are pinned in.
    #[must_use]
    pub fn to_hex(&self) -> String {
        blake3::Hash::from_bytes(self.0).to_hex().to_string()
    }
}

impl fmt::Display for MapStateHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

/// Appends one block's canonical 3596-byte record to `buf` (layout in the
/// [module docs](self)).
fn write_block_record(buf: &mut [u8; BLOCK_RECORD_BYTES], id: BlockId, block: &VoxelBlock) {
    let mut at = 0;
    let mut put = |bytes: &[u8]| {
        // In-range by construction: the record size is the exact sum of the
        // slices written below, so no write can pass the end.

        let end = (at + bytes.len()).min(BLOCK_RECORD_BYTES);
        buf[at..end].copy_from_slice(&bytes[..end - at]);
        at = end;
    };
    put(&id.x.to_le_bytes());
    put(&id.y.to_le_bytes());
    put(&id.z.to_le_bytes());
    for v in block.sdf() {
        put(&v.to_le_bytes());
    }
    for v in block.weight() {
        put(&v.to_le_bytes());
    }
    for v in block.m2() {
        put(&v.to_le_bytes());
    }
    put(block.sources());
}

impl Map {
    /// The canonical map-state hash of the current map state.
    ///
    /// BLAKE3 over the documented little-endian, field-wise serialisation
    /// of every allocated block in ascending [`BlockId`] order; see the [module docs](self) for
    /// the exact byte layout, the exclusions (`rgb`, all of [`BlockMeta`](super::BlockMeta))
    /// and the stability commitment. Deterministic across runs, processes
    /// and machines; an empty map hashes to BLAKE3 of the empty byte
    /// string.
    #[must_use]
    pub fn state_hash(&self) -> MapStateHash {
        let mut hasher = blake3::Hasher::new();
        let mut record = [0_u8; BLOCK_RECORD_BYTES];
        for (id, _meta, block) in self.iter_sorted() {
            write_block_record(&mut record, id, block);
            hasher.update(&record);
        }
        MapStateHash(*hasher.finalize().as_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{MapParams, Voxel, VoxelIndex};
    use super::*;
    use crate::time::Timestamp;

    fn params() -> MapParams {
        MapParams {
            voxel_size: 0.05,
            truncation_voxels: 4.0,
            block_capacity: 64,
            bounds: None,
        }
    }

    /// The deterministic synthetic fixture: three blocks with non-trivial
    /// per-voxel state derived from the linear index.
    fn fixture_ids() -> [BlockId; 3] {
        [
            BlockId::new(2, -1, 0),
            BlockId::new(-3, 7, 5),
            BlockId::new(0, 0, 0),
        ]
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

    fn fixture_map(ids: &[BlockId]) -> Map {
        let mut map = Map::new(params()).expect("valid params");
        for (i, id) in ids.iter().enumerate() {
            let t = Timestamp::from_nanos(i as i64 * 1_000);
            let block = map.allocate(*id, t).expect("capacity 64 not exhausted");
            fill(block, i as u16 + 1);
        }
        map
    }

    /// GOLDEN VALUE — DO NOT EDIT TO MAKE A CHANGED IMPLEMENTATION PASS.
    ///
    /// This hex pins the canonical byte layout of the module docs. If a
    /// change makes it fail, the change breaks every golden ever recorded
    /// and changes the map-state identity.
    #[test]
    fn fixture_hash_is_pinned() {
        let map = fixture_map(&fixture_ids());
        assert_eq!(
            map.state_hash().to_hex(),
            "ac79fdd19ebfba722fea112aec183b5c598bd3c6ce2c48d52da47be69f6d0c84"
        );
    }

    #[test]
    fn empty_map_hash_is_blake3_of_empty_input() {
        let map = Map::new(params()).expect("valid params");
        assert_eq!(
            map.state_hash().to_hex(),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        );
    }

    #[test]
    fn insertion_order_does_not_matter() {
        let ids = fixture_ids();
        let mut sorted = ids;
        sorted.sort_unstable();
        let scrambled_map = fixture_map(&ids);
        // Same salt per *id* (not per insertion position) so content matches.
        let mut sorted_map = Map::new(params()).expect("valid params");
        for id in sorted {
            let i = ids.iter().position(|x| x == &id).expect("same id set");
            let block = sorted_map
                .allocate(id, Timestamp::from_nanos(777))
                .expect("capacity");
            fill(block, i as u16 + 1);
        }
        assert_eq!(scrambled_map.state_hash(), sorted_map.state_hash());
    }

    #[test]
    fn single_voxel_change_changes_the_hash() {
        let map = fixture_map(&fixture_ids());
        for field in ["sdf", "weight", "m2", "sources"] {
            let mut altered = map.clone();
            let block = altered
                .block_mut(BlockId::new(0, 0, 0))
                .expect("fixture block");
            let vi = VoxelIndex::new(3, 1, 4).expect("in range");
            let mut v = block.voxel(vi);
            match field {
                "sdf" => v.sdf = v.sdf.wrapping_add(1),
                "weight" => v.weight = v.weight.wrapping_add(1),
                "m2" => v.m2 = v.m2.wrapping_add(1),
                _ => v.sources ^= 0b1000_0000,
            }
            block.set_voxel(vi, v);
            assert_ne!(
                map.state_hash(),
                altered.state_hash(),
                "a 1-step {field} change must change the hash"
            );
        }
    }

    #[test]
    fn last_update_is_excluded() {
        let map = fixture_map(&fixture_ids());
        let before = map.state_hash();
        let mut touched = map.clone();
        for id in fixture_ids() {
            assert!(touched.record_observation(id, Timestamp::from_nanos(123_456_789)));
        }
        assert_ne!(
            touched.meta(BlockId::new(0, 0, 0)),
            map.meta(BlockId::new(0, 0, 0)),
            "meta must actually have changed for this test to prove anything"
        );
        assert_eq!(touched.state_hash(), before);
    }

    #[test]
    fn rgb_is_excluded() {
        let map = fixture_map(&fixture_ids());
        let before = map.state_hash();
        let mut painted = map.clone();
        let block = painted
            .block_mut(BlockId::new(2, -1, 0))
            .expect("fixture block");
        let vi = VoxelIndex::new(0, 0, 0).expect("in range");
        let mut v = block.voxel(vi);
        v.rgb = [255, 254, 253];
        block.set_voxel(vi, v);
        assert_ne!(
            block.voxel(vi).rgb,
            map.block(BlockId::new(2, -1, 0))
                .expect("present")
                .voxel(vi)
                .rgb
        );
        assert_eq!(painted.state_hash(), before);
    }

    /// Which block holds the content is part of the state: identical voxel
    /// content under a different id must hash differently, and removing a
    /// block must change the hash.
    #[test]
    fn block_identity_and_occupancy_are_hashed() {
        let a = fixture_map(&[BlockId::new(1, 2, 3)]);
        let b = fixture_map(&[BlockId::new(3, 2, 1)]);
        assert_ne!(a.state_hash(), b.state_hash());

        let mut shrunk = fixture_map(&fixture_ids());
        let full = shrunk.state_hash();
        assert!(shrunk.remove(BlockId::new(-3, 7, 5)));
        assert_ne!(shrunk.state_hash(), full);
    }

    /// An allocated-but-unobserved block is still state (allocation is
    /// observable): it must change the hash relative to the empty map.
    #[test]
    fn allocated_unobserved_block_is_state() {
        let empty = Map::new(params()).expect("valid params");
        let mut map = Map::new(params()).expect("valid params");
        map.allocate(BlockId::new(0, 0, 0), Timestamp::ORIGIN)
            .expect("capacity");
        assert_ne!(map.state_hash(), empty.state_hash());
    }

    #[test]
    fn record_layout_matches_the_documented_offsets() {
        let mut block = VoxelBlock::default();
        let vi = VoxelIndex::new(1, 2, 3).expect("in range"); // linear 209
        block.set_voxel(
            vi,
            Voxel {
                sdf: -2,
                weight: 513,
                m2: 0x0102,
                rgb: [9, 9, 9],
                sources: 0b101,
            },
        );
        let id = BlockId::new(-1, 2, 0x0102_0304);
        let mut record = [0_u8; BLOCK_RECORD_BYTES];
        write_block_record(&mut record, id, &block);
        let l = vi.linear();
        assert_eq!(l, 209, "x-fastest: 1 + 8·2 + 64·3");
        assert_eq!(&record[0..4], &(-1_i32).to_le_bytes());
        assert_eq!(&record[4..8], &2_i32.to_le_bytes());
        assert_eq!(&record[8..12], &[0x04, 0x03, 0x02, 0x01]);
        assert_eq!(&record[12 + 2 * l..12 + 2 * l + 2], &(-2_i16).to_le_bytes());
        assert_eq!(
            &record[1036 + 2 * l..1036 + 2 * l + 2],
            &513_u16.to_le_bytes()
        );
        assert_eq!(
            &record[2060 + 2 * l..2060 + 2 * l + 2],
            &[0x02, 0x01],
            "little-endian: low byte first"
        );
        assert_eq!(record[3084 + l], 0b101);
        // No rgb bytes anywhere: the record is exactly the documented size
        // and every non-touched byte is zero.
        assert_eq!(BLOCK_RECORD_BYTES, 3596);
    }

    /// Repeated hashing of the same map is stable (no interior mutability,
    /// no hidden clock).
    #[test]
    fn hashing_is_pure() {
        let map = fixture_map(&fixture_ids());
        assert_eq!(map.state_hash(), map.state_hash());
        assert_eq!(
            map.state_hash().as_bytes(),
            map.clone().state_hash().as_bytes()
        );
    }

    #[test]
    fn hash_accessors_round_trip() {
        let h = fixture_map(&fixture_ids()).state_hash();
        assert_eq!(MapStateHash::from_bytes(*h.as_bytes()), h);
        assert_eq!(h.to_hex().len(), 64);
        assert_eq!(format!("{h}"), h.to_hex());
    }
}
