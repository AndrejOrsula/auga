//! When the hashes disagree,
//! [`compare_maps`] localises the disagreement to named [`BlockId`]s and
//! the first differing voxel/field — a golden failure that only says
//! "hash mismatch" is undebuggable.
//!
//! Deliberate limits of this module:
//! - pinned golden data lives in `tests/golden.rs`, not here;
//! - **no measurements** are claimed — this is pure comparison logic,
//!   exercised by unit tests on synthetic in-memory maps;
//! - comparison covers exactly the **hashed** state (sdf/weight/m2/sources
//!   and block occupancy): fields the map-state hash excludes (`rgb`, all
//!   of `BlockMeta`) are excluded here too, so "maps compare equal" and
//!   "hashes agree" can never contradict each other.

use core::fmt;

use auga_core::map::{Map, MapStateHash, VOXELS_PER_BLOCK, VoxelIndex};
use auga_core::{BlockId, Voxel};

/// Outcome of comparing an actual map-state hash against an expected one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HashComparison {
    /// The hashes are identical — the golden criterion of tier 1 holds.
    Match {
        /// The agreed hash.
        hash: MapStateHash,
    },
    /// The hashes differ.
    Mismatch {
        /// The golden (expected) hash.
        expected: MapStateHash,
        /// The hash the run actually produced.
        actual: MapStateHash,
    },
}

impl HashComparison {
    /// `true` when the hashes agree.
    #[must_use]
    pub const fn is_match(&self) -> bool {
        matches!(self, Self::Match { .. })
    }
}

impl fmt::Display for HashComparison {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Match { hash } => write!(f, "golden hash MATCH ({hash})"),
            Self::Mismatch { expected, actual } => {
                write!(f, "golden hash MISMATCH: expected {expected}, got {actual}")
            }
        }
    }
}

/// Compares two canonical map-state hashes (loaded golden vs current run).
#[must_use]
pub fn compare_hashes(expected: MapStateHash, actual: MapStateHash) -> HashComparison {
    if expected == actual {
        HashComparison::Match { hash: actual }
    } else {
        HashComparison::Mismatch { expected, actual }
    }
}

/// One hashed per-voxel field (the exact field set of the map-state hash).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoxelField {
    /// Fixed-point signed distance.
    Sdf,
    /// Accumulated fusion weight.
    Weight,
    /// Welford `M2` accumulator.
    M2,
    /// Provider bitmask.
    Sources,
}

impl fmt::Display for VoxelField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Sdf => "sdf",
            Self::Weight => "weight",
            Self::M2 => "m2",
            Self::Sources => "sources",
        })
    }
}

/// A block present in both maps whose hashed voxel state differs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockDiff {
    /// The block in disagreement.
    pub id: BlockId,
    /// Linear index (x-fastest, `0..512`) of the first differing voxel.
    pub voxel: usize,
    /// The first differing field of that voxel, in canonical field order.
    pub field: VoxelField,
    /// Number of voxels in this block with any hashed-field difference.
    pub differing_voxels: usize,
}

impl fmt::Display for BlockDiff {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "block {}: {} differing voxel(s); first at linear {} in field {}",
            self.id, self.differing_voxels, self.voxel, self.field
        )
    }
}

/// Structured outcome of comparing an actual map against an expected one.
///
/// Produced by [`compare_maps`]; rendered by its `Display` impl as the
/// report a failing golden test prints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MapComparison {
    /// The canonical-hash verdict (authoritative: the golden criterion).
    pub hashes: HashComparison,
    /// Blocks allocated in the expected map but absent from the actual.
    pub missing: Vec<BlockId>,
    /// Blocks allocated in the actual map but absent from the expected.
    pub unexpected: Vec<BlockId>,
    /// Blocks present in both whose hashed voxel state differs, in
    /// ascending [`BlockId`] order.
    pub differing: Vec<BlockDiff>,
}

impl MapComparison {
    /// `true` when the maps agree on all hashed state.
    ///
    /// The canonical hash verdict is authoritative. Block-level lists
    /// localise a mismatch, but cannot overrule it.
    #[must_use]
    pub fn is_match(&self) -> bool {
        self.hashes.is_match()
    }
}

impl fmt::Display for MapComparison {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "{}", self.hashes)?;
        for id in &self.missing {
            writeln!(f, "  missing block (expected, not in actual): {id}")?;
        }
        for id in &self.unexpected {
            writeln!(f, "  unexpected block (actual, not in expected): {id}")?;
        }
        for diff in &self.differing {
            writeln!(f, "  {diff}")?;
        }
        Ok(())
    }
}

/// The first differing hashed field of two voxels, in canonical field
/// order (sdf, weight, m2, sources — the byte-layout order of the hash).
fn first_field_diff(expected: Voxel, actual: Voxel) -> Option<VoxelField> {
    if expected.sdf != actual.sdf {
        Some(VoxelField::Sdf)
    } else if expected.weight != actual.weight {
        Some(VoxelField::Weight)
    } else if expected.m2 != actual.m2 {
        Some(VoxelField::M2)
    } else if expected.sources != actual.sources {
        Some(VoxelField::Sources)
    } else {
        None
    }
}

/// Compares two maps over exactly the hashed state and localises every
/// disagreement to named blocks (module docs list the deliberate
/// exclusions).
///
/// Traversal is sorted-`BlockId` merge on both sides — no hash-order
/// iteration — so the report's order is deterministic.
#[must_use]
pub fn compare_maps(expected: &Map, actual: &Map) -> MapComparison {
    let mut missing = Vec::new();
    let mut unexpected = Vec::new();
    let mut differing = Vec::new();

    let mut exp = expected.iter_sorted().peekable();
    let mut act = actual.iter_sorted().peekable();
    loop {
        match (exp.peek(), act.peek()) {
            (None, None) => break,
            (Some((id, _, _)), None) => {
                missing.push(*id);
                exp.next();
            }
            (None, Some((id, _, _))) => {
                unexpected.push(*id);
                act.next();
            }
            (Some((eid, _, eblock)), Some((aid, _, ablock))) => {
                if eid < aid {
                    missing.push(*eid);
                    exp.next();
                } else if aid < eid {
                    unexpected.push(*aid);
                    act.next();
                } else {
                    let id = *eid;
                    let mut first: Option<(usize, VoxelField)> = None;
                    let mut count = 0_usize;
                    for linear in 0..VOXELS_PER_BLOCK {
                        // Infallible: `linear < 512` by the loop bound.
                        let Some(vi) = VoxelIndex::from_linear(linear) else {
                            continue;
                        };
                        if let Some(field) = first_field_diff(eblock.voxel(vi), ablock.voxel(vi)) {
                            count += 1;
                            if first.is_none() {
                                first = Some((linear, field));
                            }
                        }
                    }
                    if let Some((voxel, field)) = first {
                        differing.push(BlockDiff {
                            id,
                            voxel,
                            field,
                            differing_voxels: count,
                        });
                    }
                    exp.next();
                    act.next();
                }
            }
        }
    }

    MapComparison {
        hashes: compare_hashes(expected.state_hash(), actual.state_hash()),
        missing,
        unexpected,
        differing,
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, reason = "tests may panic")]
mod tests {
    use super::*;
    use auga_core::Timestamp;
    use auga_core::map::MapParams;

    fn params() -> MapParams {
        MapParams {
            voxel_size: 0.05,
            truncation_voxels: 4.0,
            block_capacity: 16,
            bounds: None,
        }
    }

    /// A synthetic in-memory map with deterministic per-voxel content.
    fn synthetic(ids: &[BlockId]) -> Map {
        let mut map = Map::new(params()).expect("valid params");
        for (i, id) in ids.iter().enumerate() {
            let block = map.allocate(*id, Timestamp::ORIGIN).expect("capacity");
            for linear in 0..VOXELS_PER_BLOCK {
                let vi = VoxelIndex::from_linear(linear).expect("linear < 512");
                block.set_voxel(
                    vi,
                    Voxel {
                        sdf: linear as i16 - 100 * i as i16,
                        weight: linear as u16 + i as u16,
                        m2: (linear as u16) ^ 0x5a5a,
                        rgb: [i as u8; 3],
                        sources: (linear % 3) as u8,
                    },
                );
            }
        }
        map
    }

    #[test]
    fn equal_maps_match() {
        let ids = [BlockId::new(0, 0, 0), BlockId::new(-1, 2, 3)];
        let expected = synthetic(&ids);
        let actual = synthetic(&ids);
        let cmp = compare_maps(&expected, &actual);
        assert!(cmp.is_match());
        assert!(cmp.hashes.is_match());
        assert!(cmp.missing.is_empty() && cmp.unexpected.is_empty() && cmp.differing.is_empty());
        assert!(cmp.to_string().contains("MATCH"));
    }

    #[test]
    fn a_differing_voxel_names_the_block_field_and_voxel() {
        let ids = [BlockId::new(0, 0, 0), BlockId::new(4, -4, 4)];
        let expected = synthetic(&ids);
        let mut actual = synthetic(&ids);
        let vi = VoxelIndex::new(2, 5, 1).expect("in range"); // linear 106
        let block = actual.block_mut(BlockId::new(4, -4, 4)).expect("present");
        let mut v = block.voxel(vi);
        v.weight = v.weight.wrapping_add(1);
        block.set_voxel(vi, v);

        let cmp = compare_maps(&expected, &actual);
        assert!(!cmp.is_match());
        assert!(!cmp.hashes.is_match());
        assert_eq!(
            cmp.differing,
            vec![BlockDiff {
                id: BlockId::new(4, -4, 4),
                voxel: 106,
                field: VoxelField::Weight,
                differing_voxels: 1,
            }]
        );
        assert!(cmp.missing.is_empty() && cmp.unexpected.is_empty());
        let report = cmp.to_string();
        assert!(report.contains("MISMATCH"), "report: {report}");
        assert!(
            report.contains("(4, -4, 4)"),
            "report names the block: {report}"
        );
        assert!(
            report.contains("weight"),
            "report names the field: {report}"
        );
    }

    #[test]
    fn occupancy_differences_are_localised() {
        let expected = synthetic(&[BlockId::new(0, 0, 0), BlockId::new(1, 1, 1)]);
        let actual = synthetic(&[BlockId::new(1, 1, 1), BlockId::new(2, 2, 2)]);
        let cmp = compare_maps(&expected, &actual);
        assert!(!cmp.is_match());
        assert_eq!(cmp.missing, vec![BlockId::new(0, 0, 0)]);
        assert_eq!(cmp.unexpected, vec![BlockId::new(2, 2, 2)]);
        // (1,1,1) content differs: `synthetic` salts by position index.
        assert_eq!(cmp.differing.len(), 1);
        assert_eq!(cmp.differing[0].id, BlockId::new(1, 1, 1));
    }

    /// The comparison must agree with the hash on exclusions: rgb-only and
    /// meta-only differences are neither a hash mismatch nor a map diff.
    #[test]
    fn excluded_fields_do_not_diff() {
        let ids = [BlockId::new(0, 0, 0)];
        let expected = synthetic(&ids);
        let mut actual = synthetic(&ids);
        actual.record_observation(ids[0], Timestamp::from_nanos(42));
        let vi = VoxelIndex::new(0, 0, 0).expect("in range");
        let block = actual.block_mut(ids[0]).expect("present");
        let mut v = block.voxel(vi);
        v.rgb = [200, 100, 50];
        block.set_voxel(vi, v);

        let cmp = compare_maps(&expected, &actual);
        assert!(cmp.is_match(), "rgb/meta are excluded from hashed state");
        assert!(cmp.hashes.is_match());
    }

    #[test]
    fn hash_comparison_display_is_actionable() {
        let a = synthetic(&[BlockId::new(0, 0, 0)]);
        let b = synthetic(&[BlockId::new(9, 9, 9)]);
        let m = compare_hashes(a.state_hash(), a.state_hash());
        assert!(m.is_match());
        assert!(m.to_string().contains(&a.state_hash().to_hex()));
        let mm = compare_hashes(a.state_hash(), b.state_hash());
        assert!(!mm.is_match());
        let text = mm.to_string();
        assert!(text.contains(&a.state_hash().to_hex()) && text.contains(&b.state_hash().to_hex()));
    }

    #[test]
    fn map_comparison_match_requires_hash_agreement() {
        let map = synthetic(&[BlockId::new(0, 0, 0)]);
        let hash = map.state_hash();
        let mismatch = compare_hashes(hash, synthetic(&[BlockId::new(1, 1, 1)]).state_hash());
        let comparison = MapComparison {
            hashes: mismatch,
            missing: Vec::new(),
            unexpected: Vec::new(),
            differing: Vec::new(),
        };

        assert!(!comparison.is_match());
    }
}
