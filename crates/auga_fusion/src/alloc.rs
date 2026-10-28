//! Deterministic two-phase block allocation.
//!
//! An atomically-allocated block index would make every subsequent
//! traversal order run-dependent, so allocation is split into two phases
//! with **no atomics anywhere on the result path**:
//!
//! 1. **Mark** — collect the [`BlockId`] of every touched block into a
//!    plain buffer. The mark *multiset* is order-independent: duplicates
//!    and arrival order carry no information, so the phase is
//!    parallelizable by construction. It is implemented sequentially here
//!    (see *GPU seam* below).
//! 2. **Compact** — sort the marks by `BlockId`, deduplicate, and assign
//!    slab slots in that sorted order through [`Map::allocate`]. Slot
//!    assignment therefore depends only on the mark *set* and the map's
//!    prior state — never on mark order, thread count or timing.
//!
//! **GPU seam.** A future GPU mark pass writes touched `BlockId`s
//! into a device buffer; after readback the host feeds that slice to
//! [`BlockAllocator::mark_ids`] and runs the *same*
//! [`BlockAllocator::compact`]. Compact itself stays sequential CPU code:
//! it is O(n log n) in the number of *marks per batch* (not voxels), and
//! keeping it on the host is what keeps slot assignment deterministic and
//! atomics-free. Nothing in the compact contract assumes where the marks
//! came from.
//!
//! **Sizing.** For a bounded map, size `MapParams::block_capacity` with
//! [`Aabb::worst_case_block_count`](auga_core::map::Aabb::worst_case_block_count):
//! the pool then covers every block the bounds can accept, compact's
//! capacity pre-check can never fail, and the steady-state hot loop never
//! allocates ([`SlabPool`](auga_core::map::SlabPool) is pre-sized; the mark
//! buffer is pre-sized by the caller and reused).
//!
//! **Bounds.** Out-of-bounds observations are hard-rejected and **counted**
//! ([`BlockAllocator::rejected_out_of_bounds`]): point marks at mark time
//! (via [`Map::locate`]), raw block-id marks (the GPU-seam path, where no
//! bounds check ran at mark time) at compact time via
//! [`Map::block_in_bounds`] — the same acceptance rule `Map::allocate`
//! applies, so nothing is rejected here that the map would accept.

use auga_core::Timestamp;
use auga_core::map::{BlockId, Map, MapError};

/// Failure to reserve storage for block marks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum AllocError {
    /// The requested mark count cannot be represented as bytes.
    #[error("block mark allocation size overflow")]
    CapacityOverflow,
    /// The allocator could not reserve its mark buffer.
    #[error("block mark allocation failed")]
    ReserveFailed,
}

/// The byte size of `count` marks, refused above the `isize::MAX` limit
/// every Rust allocation is held to, so an unrepresentable request is a
/// typed overflow rather than a failed reservation.
fn mark_bytes(count: usize) -> Result<usize, AllocError> {
    count
        .checked_mul(core::mem::size_of::<BlockId>())
        .filter(|&bytes| bytes <= isize::MAX.unsigned_abs())
        .ok_or(AllocError::CapacityOverflow)
}

/// Statistics returned by one [`BlockAllocator::compact`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct CompactStats {
    /// Distinct in-bounds blocks allocated by this call (first touch).
    pub newly_allocated: usize,
    /// Distinct marked blocks that were already allocated (left unchanged).
    pub already_allocated: usize,
    /// Distinct marked blocks rejected by the bounds check (counted, not
    /// allocated) — non-zero only for raw block-id marks, since
    /// [`BlockAllocator::mark_point`] already rejected out-of-bounds points.
    pub rejected_out_of_bounds: usize,
}

/// The two-phase block allocator: a reusable mark buffer plus cumulative
/// rejection counters.
///
/// One allocator instance belongs to the map's single owner and is reused across batches: [`compact`] drains
/// the marks but keeps their capacity, so a buffer pre-sized for the
/// worst-case batch never reallocates in the steady state.
///
/// No atomics, no interior mutability, no hidden state: identical mark
/// multisets (in any order) against identical maps produce identical slot
/// assignments and an identical
/// [`state_hash`](auga_core::map::state_hash).
///
/// [`compact`]: BlockAllocator::compact
///
/// ```
/// use auga_core::Timestamp;
/// use auga_core::map::{Aabb, Map, MapParams};
/// use auga_fusion::alloc::BlockAllocator;
///
/// let bounds = Aabb::new([-1.0, -1.0, 0.0], [1.0, 1.0, 0.5]).unwrap();
/// let capacity = bounds.worst_case_block_count(0.05).unwrap();
/// let mut map = Map::new(MapParams {
///     voxel_size: 0.05,
///     truncation_voxels: 4.0,
///     block_capacity: capacity,
///     bounds: Some(bounds),
/// })
/// .unwrap();
///
/// let mut alloc = BlockAllocator::with_mark_capacity(16).unwrap();
/// assert!(alloc.mark_point(&map, [0.12, -0.34, 0.10]).unwrap());
/// assert!(alloc.mark_point(&map, [0.13, -0.34, 0.10]).unwrap()); // same block: deduped
/// assert!(!alloc.mark_point(&map, [5.0, 0.0, 0.0]).unwrap()); // out of bounds: counted
/// let stats = alloc.compact(&mut map, Timestamp::ORIGIN).unwrap();
/// assert_eq!(stats.newly_allocated, 1);
/// assert_eq!(alloc.rejected_out_of_bounds(), 1);
/// assert_eq!(map.len(), 1);
/// ```
#[derive(Debug, Clone, Default)]
pub struct BlockAllocator {
    marks: Vec<BlockId>,
    rejected_out_of_bounds: u64,
    rejected_unmappable: u64,
    discarded_pool_exhausted: u64,
}

impl BlockAllocator {
    /// An allocator with an empty mark buffer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// An allocator whose mark buffer is pre-sized for `capacity` marks.
    ///
    /// Size this for the worst-case marks per batch (for a bounded map,
    /// [`Aabb::worst_case_block_count`] is always enough once duplicates
    /// are marked at most once per batch; a per-batch touch estimate is
    /// usually far smaller). A large enough buffer never reallocates —
    /// the steady-state no-allocation property tests rely on this.
    ///
    /// # Errors
    ///
    /// [`AllocError::CapacityOverflow`] when `capacity` marks cannot be
    /// represented as an allocation size; [`AllocError::ReserveFailed`]
    /// when the buffer cannot be reserved.
    ///
    /// [`Aabb::worst_case_block_count`]: auga_core::map::Aabb::worst_case_block_count
    pub fn with_mark_capacity(capacity: usize) -> Result<Self, AllocError> {
        let mut alloc = Self::new();
        alloc.try_reserve_marks(capacity)?;
        Ok(alloc)
    }

    /// Phase 1 for a world point: marks the block containing `p`, bounds
    /// checked against `map` ([`Map::locate`]).
    ///
    /// Returns `true` when the point was marked. An out-of-bounds point is
    /// rejected and counted ([`Self::rejected_out_of_bounds`]); a
    /// non-finite or lattice-overflowing point is rejected and counted
    /// separately ([`Self::rejected_unmappable`]). Rejection is total —
    /// nothing is clipped into range.
    pub fn mark_point(&mut self, map: &Map, p: [f32; 3]) -> Result<bool, AllocError> {
        match map.locate(p) {
            Ok((id, _)) => {
                self.try_reserve_marks(1)?;
                self.marks.push(id);
                Ok(true)
            }
            Err(MapError::OutOfBounds { .. }) => {
                self.rejected_out_of_bounds = self.rejected_out_of_bounds.saturating_add(1);
                Ok(false)
            }
            Err(_) => {
                self.rejected_unmappable = self.rejected_unmappable.saturating_add(1);
                Ok(false)
            }
        }
    }

    /// Phase 1 for a known block id: marks `id` with no bounds check.
    ///
    /// Bounds are enforced at compact time (rejected ids are counted).
    /// This — together with [`Self::mark_ids`] — is the GPU-feed seam: a
    /// mark kernel that touches blocks directly produces ids, not points.
    pub fn mark_id(&mut self, id: BlockId) -> Result<(), AllocError> {
        self.try_reserve_marks(1)?;
        self.marks.push(id);
        Ok(())
    }

    /// Phase 1 for a batch of block ids, e.g. the readback of a device
    /// mark buffer (the GPU-feed seam — see the module docs). Order and
    /// duplicates are irrelevant; compact sorts and dedups.
    pub fn mark_ids(&mut self, ids: &[BlockId]) -> Result<(), AllocError> {
        self.try_reserve_marks(ids.len())?;
        self.marks.extend_from_slice(ids);
        Ok(())
    }

    /// Reserves enough room for `additional` marks without changing the
    /// current mark set.
    pub fn try_reserve_marks(&mut self, additional: usize) -> Result<(), AllocError> {
        let _ = mark_bytes(additional)?;
        self.marks
            .try_reserve(additional)
            .map_err(|_| AllocError::ReserveFailed)
    }

    pub(crate) fn clear_marks(&mut self) {
        self.marks.clear();
    }

    pub(crate) fn push_reserved(&mut self, id: BlockId) {
        self.marks.push(id);
    }

    /// The marks collected since the last successful [`Self::compact`],
    /// in arrival order (carries no meaning — compact sorts).
    #[must_use]
    pub fn marks(&self) -> &[BlockId] {
        &self.marks
    }

    /// Current capacity of the mark buffer (constant in the steady state
    /// when pre-sized adequately).
    #[must_use]
    pub fn mark_capacity(&self) -> usize {
        self.marks.capacity()
    }

    /// Total observations rejected because they lie outside the map's
    /// bounds, cumulative over the allocator's lifetime (mark-time point
    /// rejections plus compact-time block-id rejections, including ids in a
    /// batch discarded on pool exhaustion). Each distinct compact-time id
    /// is counted once. Feeds the honesty/health reporting: a
    /// rejection is a counted event, never a silent drop.
    #[must_use]
    pub fn rejected_out_of_bounds(&self) -> u64 {
        self.rejected_out_of_bounds
    }

    /// Total point marks rejected as unmappable (non-finite coordinates or
    /// beyond the `i32` block lattice), cumulative.
    #[must_use]
    pub fn rejected_unmappable(&self) -> u64 {
        self.rejected_unmappable
    }

    /// Distinct in-bounds new blocks discarded from batches rejected because
    /// the map pool was exhausted, cumulative over the allocator's lifetime.
    #[must_use]
    pub fn discarded_pool_exhausted(&self) -> u64 {
        self.discarded_pool_exhausted
    }

    /// Phase 2: sorts the marks by [`BlockId`], deduplicates, and allocates
    /// every in-bounds not-yet-allocated block in sorted order at session
    /// time `t`. Out-of-bounds ids are rejected and counted, including when
    /// pool exhaustion discards the batch. On success the mark buffer is
    /// drained (capacity kept). If the pool is exhausted, the map is
    /// unchanged, the failed batch is discarded, its distinct new blocks are
    /// counted by [`Self::discarded_pool_exhausted`], and its distinct
    /// out-of-bounds ids are counted by [`Self::rejected_out_of_bounds`].
    /// This leaves the allocator ready to accept a smaller subsequent batch.
    ///
    /// Runs entirely in place — no allocation on this path (sort and dedup
    /// of the existing buffer; `Map` inserts into pre-sized storage).
    ///
    /// # Errors
    ///
    /// [`MapError::PoolExhausted`] when the surviving new blocks would
    /// exceed the map's capacity. Checked **before** any map mutation: the
    /// map is untouched, the failed marks are discarded and counted, and no
    /// partial batch exists. A
    /// pool sized with
    /// [`Aabb::worst_case_block_count`](auga_core::map::Aabb::worst_case_block_count)
    /// can never hit this.
    pub fn compact(&mut self, map: &mut Map, t: Timestamp) -> Result<CompactStats, MapError> {
        // Sorted-unique marks: from here on, iteration order is the stable
        // BlockId order the determinism contract requires.
        self.marks.sort_unstable();
        self.marks.dedup();

        // Pre-check pass (read-only): classify each distinct mark.
        let mut stats = CompactStats::default();
        for &id in &self.marks {
            if !map.block_in_bounds(id) {
                stats.rejected_out_of_bounds += 1;
            } else if map.handle(id).is_some() {
                stats.already_allocated += 1;
            } else {
                stats.newly_allocated += 1;
            }
        }
        if map.len().saturating_add(stats.newly_allocated) > map.block_capacity() {
            self.discarded_pool_exhausted = self
                .discarded_pool_exhausted
                .saturating_add(stats.newly_allocated as u64);
            self.rejected_out_of_bounds = self
                .rejected_out_of_bounds
                .saturating_add(stats.rejected_out_of_bounds as u64);
            self.marks.clear();
            return Err(MapError::PoolExhausted {
                capacity: map.block_capacity(),
            });
        }

        // Commit pass: allocate in sorted BlockId order. `Map::allocate` is
        // a no-op for already-allocated ids; the pre-check guarantees the
        // remaining error cases cannot occur, but any error is still
        // propagated rather than unwrapped.
        for &id in &self.marks {
            if map.block_in_bounds(id) {
                map.allocate(id, t)?;
            }
        }

        self.rejected_out_of_bounds = self
            .rejected_out_of_bounds
            .saturating_add(stats.rejected_out_of_bounds as u64);
        self.marks.clear();
        Ok(stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use auga_core::map::MapParams;

    fn unbounded_map(capacity: usize) -> Map {
        Map::new(MapParams {
            voxel_size: 0.05,
            truncation_voxels: 4.0,
            block_capacity: capacity,
            bounds: None,
        })
        .expect("valid params")
    }

    #[test]
    fn compact_sorts_dedups_and_reports() {
        let mut map = unbounded_map(8);
        let mut alloc = BlockAllocator::new();
        alloc
            .mark_ids(&[
                BlockId::new(2, 0, 0),
                BlockId::new(-1, 5, 3),
                BlockId::new(2, 0, 0), // duplicate
                BlockId::new(0, 0, 0),
            ])
            .expect("reserve marks");
        let stats = alloc
            .compact(&mut map, Timestamp::ORIGIN)
            .expect("under capacity");
        assert_eq!(stats.newly_allocated, 3);
        assert_eq!(stats.already_allocated, 0);
        assert_eq!(stats.rejected_out_of_bounds, 0);
        assert_eq!(map.len(), 3);
        assert!(alloc.marks().is_empty(), "compact drains the marks");

        // Slots were assigned in sorted BlockId order on a fresh pool.
        assert_eq!(
            map.handle(BlockId::new(-1, 5, 3)).map(|h| h.index()),
            Some(0)
        );
        assert_eq!(
            map.handle(BlockId::new(0, 0, 0)).map(|h| h.index()),
            Some(1)
        );
        assert_eq!(
            map.handle(BlockId::new(2, 0, 0)).map(|h| h.index()),
            Some(2)
        );

        // Re-marking allocated blocks is a no-op reported as such.
        alloc.mark_id(BlockId::new(2, 0, 0)).expect("reserve mark");
        let stats = alloc
            .compact(&mut map, Timestamp::ORIGIN)
            .expect("no new blocks");
        assert_eq!(stats.newly_allocated, 0);
        assert_eq!(stats.already_allocated, 1);
        assert_eq!(map.len(), 3);
    }

    #[test]
    fn compact_succeeds_at_exact_map_capacity() {
        let mut map = unbounded_map(3);
        let mut alloc = BlockAllocator::new();
        alloc
            .mark_ids(&[
                BlockId::new(0, 0, 0),
                BlockId::new(1, 0, 0),
                BlockId::new(2, 0, 0),
            ])
            .expect("reserve marks");

        let stats = alloc
            .compact(&mut map, Timestamp::ORIGIN)
            .expect("exact capacity");

        assert_eq!(stats.newly_allocated, 3);
        assert_eq!(map.len(), map.block_capacity());
        assert!(alloc.marks().is_empty(), "compact drains the marks");
    }

    #[test]
    fn exhaustion_is_checked_before_any_mutation() {
        let mut map = unbounded_map(2);
        let mut alloc = BlockAllocator::new();
        alloc
            .mark_ids(&[
                BlockId::new(0, 0, 0),
                BlockId::new(1, 0, 0),
                BlockId::new(2, 0, 0),
            ])
            .expect("reserve marks");
        let err = alloc.compact(&mut map, Timestamp::ORIGIN);
        assert_eq!(err, Err(MapError::PoolExhausted { capacity: 2 }));
        assert!(map.is_empty(), "no partial batch");
        assert!(alloc.marks().is_empty(), "failed batch is discarded");
        assert_eq!(alloc.discarded_pool_exhausted(), 3);

        // A subsequent smaller batch can use the same allocator and map.
        alloc.mark_id(BlockId::new(0, 0, 0)).expect("reserve mark");
        let stats = alloc
            .compact(&mut map, Timestamp::ORIGIN)
            .expect("smaller retry succeeds");
        assert_eq!(stats.newly_allocated, 1);
        assert_eq!(map.len(), 1);
        assert!(alloc.marks().is_empty());
    }

    #[test]
    fn pool_exhaustion_counts_out_of_bounds_marks_once() {
        let bounds =
            auga_core::map::Aabb::new([-1.0, -1.0, 0.0], [1.0, 1.0, 0.5]).expect("valid bounds");
        let mut map = Map::new(MapParams {
            voxel_size: 0.05,
            truncation_voxels: 4.0,
            block_capacity: 1,
            bounds: Some(bounds),
        })
        .expect("valid params");
        let mut alloc = BlockAllocator::new();
        alloc
            .mark_ids(&[
                BlockId::new(0, 0, 0),
                BlockId::new(1, 0, 0),
                BlockId::new(99, 0, 0),
            ])
            .expect("reserve marks");

        assert_eq!(
            alloc.compact(&mut map, Timestamp::ORIGIN),
            Err(MapError::PoolExhausted { capacity: 1 })
        );
        assert_eq!(alloc.rejected_out_of_bounds(), 1);
        assert_eq!(alloc.discarded_pool_exhausted(), 2);
    }

    #[test]
    fn unmappable_points_are_counted_separately() {
        let map = unbounded_map(2);
        let mut alloc = BlockAllocator::new();
        assert!(
            !alloc
                .mark_point(&map, [f32::NAN, 0.0, 0.0])
                .expect("mark point")
        );
        assert!(
            !alloc
                .mark_point(&map, [3.0e10, 0.0, 0.0])
                .expect("mark point")
        );
        assert_eq!(alloc.rejected_unmappable(), 2);
        assert_eq!(alloc.rejected_out_of_bounds(), 0);
        assert!(alloc.marks().is_empty());
    }

    #[test]
    fn mark_byte_count_overflow_is_typed() {
        // Real OOM is not fault-injected; only the size checks are pinned.
        let size = core::mem::size_of::<BlockId>();
        let limit = isize::MAX.unsigned_abs() / size;
        assert_eq!(mark_bytes(limit), Ok(limit * size));
        assert_eq!(mark_bytes(limit + 1), Err(AllocError::CapacityOverflow));
        assert_eq!(mark_bytes(usize::MAX), Err(AllocError::CapacityOverflow));
    }

    #[test]
    fn unrepresentable_mark_capacity_is_typed_not_a_panic() {
        assert_eq!(
            BlockAllocator::with_mark_capacity(usize::MAX).err(),
            Some(AllocError::CapacityOverflow)
        );
        let alloc = BlockAllocator::with_mark_capacity(64).expect("reserve marks");
        assert!(alloc.marks().is_empty());
    }
}
