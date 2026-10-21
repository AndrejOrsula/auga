//! The derived-view seam: [`DerivedView`] and the dirty-set currency.

use crate::map::{BlockId, Map};

/// The set of blocks dirtied since a view's last extraction.
///
/// Deterministic by construction: blocks are held sorted and deduplicated,
/// and iteration is always in ascending [`BlockId`] order — never hash
/// order.
///
/// ```
/// use auga_core::{BlockId, DirtySet};
/// let d = DirtySet::from_blocks(vec![
///     BlockId::new(3, 0, 0),
///     BlockId::new(1, 0, 0),
///     BlockId::new(3, 0, 0),
/// ]);
/// assert_eq!(d.len(), 2);
/// assert!(d.contains(BlockId::new(1, 0, 0)));
/// let order: Vec<_> = d.iter().collect();
/// assert_eq!(order, vec![BlockId::new(1, 0, 0), BlockId::new(3, 0, 0)]);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirtySet {
    /// Sorted, deduplicated.
    blocks: Vec<BlockId>,
}

impl DirtySet {
    /// Builds a set from block ids, sorting and deduplicating them.
    #[must_use]
    pub fn from_blocks(mut blocks: Vec<BlockId>) -> Self {
        blocks.sort_unstable();
        blocks.dedup();
        Self { blocks }
    }

    /// The empty set: nothing dirtied since the last extraction.
    #[must_use]
    pub fn empty() -> Self {
        Self { blocks: Vec::new() }
    }

    /// Whether `block` is dirty.
    #[must_use]
    pub fn contains(&self, block: BlockId) -> bool {
        self.blocks.binary_search(&block).is_ok()
    }

    /// The dirty blocks in ascending [`BlockId`] order.
    pub fn iter(&self) -> impl Iterator<Item = BlockId> + '_ {
        self.blocks.iter().copied()
    }

    /// Number of dirty blocks.
    #[must_use]
    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    /// Whether no block is dirty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }
}

/// The derived-view seam.
///
/// Incremental-by-dirty-set extraction processes only dirty blocks' output
/// regions, so DEM, cloud, mesh, and occupancy work scales with change rather
/// than map size. Locating dirty footprints may scan allocated block metadata:
/// [`Map`] has no footprint index, and DEM scans voxel columns only within dirty
/// footprints. Views should document their traversal cost.
///
/// Contract:
///
/// - `update` reads the map and the dirty set; it never mutates the map —
///   the integrator is the map's single owner.
/// - Iteration over dirty blocks follows the sorted order [`DirtySet`]
///   guarantees, keeping extraction deterministic.
/// - Views must be honest about the unknown: the DEM contract has no numeric
///   height for an unobserved
///   cell. The DEM's output types arrived with the DEM view and live in
///   [`dem`](super::dem); cloud, mesh, occupancy and health have no
///   output type yet; each gets one when its view is implemented.
pub trait DerivedView {
    /// The extracted product type.
    type Output;

    /// Incrementally re-extracts the view over the blocks in `dirty`.
    fn update(&mut self, map: &Map, dirty: &DirtySet) -> Self::Output;
}

#[cfg(test)]
mod tests {
    use super::DirtySet;
    use crate::map::BlockId;

    #[test]
    fn is_empty_tracks_whether_dirty_blocks_exist() {
        assert!(DirtySet::empty().is_empty());

        let populated = DirtySet::from_blocks(vec![BlockId::new(1, 2, 3)]);
        assert!(!populated.is_empty());
    }
}
