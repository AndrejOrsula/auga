//! CPU-only logical map model: a sparse block-hashed TSDF. It
//! provides block/voxel indexing, voxel layout, the sparse block table, a
//! pre-sized slab pool and mapping bounds. It has no device, I/O or clock;
//! `auga_fusion` mirrors the bytes on-device and owns residency and kernels.
//!
//! [`Map`] is the sparse map type; [`crate::Map`] names the coordinate
//! frame. The map lattice is anchored at the frame's
//! origin. [`Map::locate`] therefore uses World points directly: block
//! `(0, 0, 0)` starts at the World origin, with lattice axes aligned to
//! World. A non-identity offset requires an end-to-end change to configuration hashes,
//! fusion transforms, persisted provenance, export frames and goldens.
//!
//! Traversal APIs sort by [`BlockId`]; hash iteration is never exposed. The caller supplies session time to [`BlockMeta::last_update`];
//! no clock is read.
//!
//! With the default-on `persist` feature, [`persist`] provides
//! [`Map::save`] and [`Map::load`] over `std::io` traits. It uses no paths,
//! async operations or clock. [`MapProvenance`] includes explicit weight attenuation
//! ([`AttenuationFactor`]); a loaded map is a prior, not an assertion.
//! Format 2 requires [`MapSourceProvenance`]—sessions,
//! calibrations and session-time spans—which load checks.

mod block;
mod bounds;
mod hash;
mod index;
#[cfg(feature = "persist")]
pub mod persist;
mod pool;
pub mod state_hash;

pub use block::{
    BlockMeta, BlockState, SDF_FIXED_ONE, Voxel, VoxelBlock, sdf_from_fixed, sdf_to_fixed,
};
pub use bounds::Aabb;
pub use hash::BlockHash;
pub use index::{
    BlockId, VOXELS_PER_BLOCK, VOXELS_PER_SIDE, VoxelIndex, locate_point, voxel_center,
};
#[cfg(feature = "persist")]
pub use persist::{
    AttenuationFactor, MapProvenance, MapSourceProvenance, PersistError, SessionSpan,
};
pub use pool::{BlockHandle, SlabPool, SlabPoolError};
pub use state_hash::MapStateHash;

use crate::time::Timestamp;

/// Errors from map-model operations.
///
/// Map-model errors are separate from [`crate::Error`]. Higher-level
/// callers convert them at their own API seams.
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum MapError {
    /// A constructor parameter failed validation.
    #[error("invalid map parameter: {what}")]
    InvalidParams {
        /// What was wrong.
        what: &'static str,
    },
    /// A point lies outside the configured bounds, or a block's volume does
    /// not intersect them. Points are hard-rejected and blocks are not
    /// clipped; a block that straddles the bounds is accepted.
    #[error("out of bounds: ({0}, {1}, {2})", point[0], point[1], point[2])]
    OutOfBounds {
        /// The rejected world point (a block's minimum corner when a block
        /// id was rejected).
        point: [f32; 3],
    },
    /// A world point could not be mapped to a block: a non-finite
    /// coordinate, or a block coordinate outside the `i32` lattice.
    #[error("unmappable point: ({0}, {1}, {2})", point[0], point[1], point[2])]
    UnmappablePoint {
        /// The offending world point.
        point: [f32; 3],
    },
    /// The slab pool is exhausted: the map already holds `capacity`
    /// blocks. Capacity is fixed at construction — reconfigure, the hot
    /// path never grows it.
    #[error("block pool exhausted: capacity {capacity}")]
    PoolExhausted {
        /// The configured block capacity.
        capacity: usize,
    },
    /// [`Map::new`] could not build the block slab pool: `block_capacity`
    /// exceeds the `u32` handle space, or reserving its storage failed.
    /// Distinct from [`MapError::PoolExhausted`], which is a full pool at
    /// run time; this is a pool that was never built.
    #[error("block storage unavailable: {0}")]
    SlabPool(#[from] SlabPoolError),
    /// [`Map::new`] could not reserve the block hash table for the requested
    /// block capacity. Reported only after the slab pool was built: a
    /// capacity outside the `u32` handle space or a failed pool reservation
    /// is [`MapError::SlabPool`] instead.
    #[error("block hash storage unavailable: capacity {capacity}")]
    HashReservationFailed {
        /// The requested block capacity.
        capacity: usize,
    },
}

/// Validated construction parameters for a [`Map`].
///
/// Values come from configuration, not sensor input. [`Map::new`] validates
/// them once, and the hot path relies on that validation.
///
/// Transform-free by design: no field places the lattice relative
/// to [`World`](crate::World). Map and World share origin and orientation
/// by construction, and no offset is configurable.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MapParams {
    /// Voxel edge length in metres. Must be finite and positive.
    pub voxel_size: f32,
    /// Truncation distance in **voxels**. Must be finite and
    /// positive. The derived metre distance,
    /// `voxel_size * truncation_voxels`, must also be finite and positive;
    /// representable positive subnormals are valid.
    pub truncation_voxels: f32,
    /// Worst-case number of simultaneously allocated blocks. Sizes the
    /// slab pool and the hash table up front; the map never grows past it.
    pub block_capacity: usize,
    /// Optional mapping bounds.
    pub bounds: Option<Aabb>,
}

/// Entry stored per occupied block: its pool slot plus per-block metadata.
#[derive(Debug, Clone, Copy)]
struct BlockEntry {
    handle: BlockHandle,
    meta: BlockMeta,
}

/// The sparse TSDF map: a Nießner-style block hash over a pre-sized slab
/// pool, with optional hard bounds.
///
/// Storage for `block_capacity` blocks is allocated once in [`Map::new`];
/// allocation of a *logical* block ([`Map::allocate`]) only claims a slot —
/// no per-observation heap allocation, and a bounded map holds **zero**
/// blocks until the first write.
///
/// A single integrator owns each `Map`. The type is not internally
/// synchronised.
///
/// ```
/// use auga_core::Timestamp;
/// use auga_core::map::{Map, MapParams, BlockId};
/// let mut map = Map::new(MapParams {
///     voxel_size: 0.05,
///     truncation_voxels: 4.0,
///     block_capacity: 1024,
///     bounds: None,
/// }).unwrap();
/// assert!(map.is_empty());
/// let id = BlockId::new(3, -1, 0);
/// map.allocate(id, Timestamp::ORIGIN).unwrap();
/// assert_eq!(map.len(), 1);
/// assert!(map.block(id).unwrap().is_unobserved());
/// ```
#[derive(Debug, Clone)]
pub struct Map {
    blocks: BlockHash<BlockEntry>,
    pool: SlabPool<VoxelBlock>,
    bounds: Option<Aabb>,
    voxel_size: f32,
    truncation_voxels: f32,
}

impl Map {
    /// A map from validated parameters. Allocates all block storage now;
    /// observation updates do not allocate.
    ///
    /// # Errors
    ///
    /// Checked in this order; the first failure is returned:
    ///
    /// 1. [`MapError::InvalidParams`] when `voxel_size` or
    ///    `truncation_voxels` is not finite and positive, or when their
    ///    derived metre distance is not finite and positive.
    /// 2. [`MapError::SlabPool`] when the block slab pool cannot be built:
    ///    [`SlabPoolError::CapacityExceedsHandleSpace`] when
    ///    `block_capacity` exceeds the `u32` handle space (checked before
    ///    anything is allocated), [`SlabPoolError::AllocationFailed`] when
    ///    its block storage cannot be reserved.
    /// 3. [`MapError::HashReservationFailed`] when the block hash table
    ///    cannot reserve `block_capacity` entries. The table is reserved only
    ///    after the pool was built, so this error never replaces a pool
    ///    error; the built pool is released and no partial map is kept.
    pub fn new(params: MapParams) -> Result<Self, MapError> {
        if !(params.voxel_size.is_finite() && params.voxel_size > 0.0) {
            return Err(MapError::InvalidParams {
                what: "voxel_size must be finite and positive",
            });
        }
        if !(params.truncation_voxels.is_finite() && params.truncation_voxels > 0.0) {
            return Err(MapError::InvalidParams {
                what: "truncation_voxels must be finite and positive",
            });
        }
        let truncation_distance = params.voxel_size * params.truncation_voxels;
        if !(truncation_distance.is_finite() && truncation_distance > 0.0) {
            return Err(MapError::InvalidParams {
                what: "voxel_size * truncation_voxels must be finite and positive",
            });
        }
        let pool = SlabPool::new(params.block_capacity)?;
        let blocks = block_hash_for_capacity(params.block_capacity)?;
        Ok(Self {
            blocks,
            pool,
            bounds: params.bounds,
            voxel_size: params.voxel_size,
            truncation_voxels: params.truncation_voxels,
        })
    }

    /// Voxel edge length in metres.
    #[must_use]
    pub const fn voxel_size(&self) -> f32 {
        self.voxel_size
    }

    /// Truncation distance in metres (`truncation_voxels · voxel_size`).
    #[must_use]
    pub fn truncation_distance(&self) -> f32 {
        self.truncation_voxels * self.voxel_size
    }

    /// The configured bounds, if any.
    #[must_use]
    pub const fn bounds(&self) -> Option<&Aabb> {
        self.bounds.as_ref()
    }

    /// Worst-case number of simultaneously allocated blocks.
    #[must_use]
    pub fn block_capacity(&self) -> usize {
        self.pool.capacity()
    }

    /// Number of currently allocated (occupied) blocks.
    #[must_use]
    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    /// `true` while no block has been allocated.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Maps a world point to its block id and in-block voxel index,
    /// enforcing bounds. The point is used as given: the map frame is World
    /// by construction, so no transform is applied.
    ///
    /// # Errors
    ///
    /// [`MapError::OutOfBounds`] when bounds are configured and the point
    /// lies outside them (hard-reject — never clipped);
    /// [`MapError::UnmappablePoint`] for non-finite coordinates or points
    /// beyond the `i32` block lattice.
    pub fn locate(&self, p: [f32; 3]) -> Result<(BlockId, VoxelIndex), MapError> {
        if !p.iter().all(|coordinate| coordinate.is_finite()) {
            return Err(MapError::UnmappablePoint { point: p });
        }
        if let Some(b) = &self.bounds
            && !b.contains(p)
        {
            return Err(MapError::OutOfBounds { point: p });
        }
        locate_point(p, self.voxel_size).ok_or(MapError::UnmappablePoint { point: p })
    }

    /// The block stored under `id`, if allocated.
    #[must_use]
    pub fn block(&self, id: BlockId) -> Option<&VoxelBlock> {
        self.pool.get(self.blocks.get(id)?.handle)
    }

    /// Mutable access to the block stored under `id`, if allocated.
    #[must_use]
    pub fn block_mut(&mut self, id: BlockId) -> Option<&mut VoxelBlock> {
        let handle = self.blocks.get(id)?.handle;
        self.pool.get_mut(handle)
    }

    /// The metadata of the block under `id`, if allocated.
    #[must_use]
    pub fn meta(&self, id: BlockId) -> Option<&BlockMeta> {
        self.blocks.get(id).map(|e| &e.meta)
    }

    /// The pool slot held by the block under `id`, if allocated.
    ///
    /// Returns the slot used by the `auga_fusion` device mirror
    /// ([`BlockHandle::index`]). Reading it also exposes deterministic slot
    /// assignment: the two-phase allocator must assign the same slots for a
    /// given mark set regardless of mark order.
    #[must_use]
    pub fn handle(&self, id: BlockId) -> Option<BlockHandle> {
        self.blocks.get(id).map(|e| e.handle)
    }

    /// Ensures a block exists under `id`, allocating a pool slot on first
    /// touch, and returns mutable access to it. `t` is the caller's
    /// session time; a newly allocated block records it as `last_update`.
    /// An existing block is returned unchanged (observation accounting is
    /// [`Map::record_observation`]).
    ///
    /// # Errors
    ///
    /// [`MapError::OutOfBounds`] when bounds are configured and the
    /// block's volume does not intersect them (a block straddling the
    /// boundary is allocatable); [`MapError::PoolExhausted`] when the map
    /// already holds `block_capacity` blocks.
    pub fn allocate(&mut self, id: BlockId, t: Timestamp) -> Result<&mut VoxelBlock, MapError> {
        if !self.block_in_bounds(id) {
            return Err(MapError::OutOfBounds {
                point: id.min_corner(self.voxel_size),
            });
        }
        let handle = match self.blocks.get(id) {
            Some(e) => e.handle,
            None => {
                let handle = self.pool.acquire().ok_or(MapError::PoolExhausted {
                    capacity: self.pool.capacity(),
                })?;
                self.blocks.insert(
                    id,
                    BlockEntry {
                        handle,
                        meta: BlockMeta::allocated_at(t),
                    },
                );
                handle
            }
        };
        // Every stored handle is live by construction, so this cannot
        // fail; expressed without unwrap to keep the library path
        // panic-free.
        let capacity = self.pool.capacity();
        self.pool
            .get_mut(handle)
            .ok_or(MapError::PoolExhausted { capacity })
    }

    /// Records one observation into the block under `id` at session time
    /// `t` (sets `last_update`, saturating-increments `obs_count`).
    /// Returns `false` when no such block is allocated.
    pub fn record_observation(&mut self, id: BlockId, t: Timestamp) -> bool {
        match self.blocks.get_mut(id) {
            Some(e) => {
                e.meta.record_observation(t);
                true
            }
            None => false,
        }
    }

    /// Deallocates the block under `id`, returning its slot to the pool
    /// (Nießner-style garbage collection). Returns `false` when no such
    /// block was allocated.
    pub fn remove(&mut self, id: BlockId) -> bool {
        match self.blocks.remove(id) {
            Some(e) => self.pool.release(e.handle),
            None => false,
        }
    }

    /// Iterates all allocated blocks in ascending [`BlockId`] order — the
    /// only traversal the map offers.
    pub fn iter_sorted(&self) -> impl Iterator<Item = (BlockId, &BlockMeta, &VoxelBlock)> {
        self.blocks.iter_sorted().filter_map(|(id, e)| {
            // Every stored handle is live by construction; `filter_map`
            // instead of unwrap keeps the path panic-free.
            self.pool.get(e.handle).map(|b| (id, &e.meta, b))
        })
    }

    /// `true` when the block's volume can hold an in-bounds point (always
    /// `true` for an unbounded map). This is exactly the acceptance rule
    /// [`Map::allocate`] applies — a block straddling the boundary is
    /// allocatable, a fully-outside block is not.
    ///
    /// The two-phase allocator in `auga_fusion` uses this check before it
    /// mutates the map, so it can reject and count out-of-bounds marks and
    /// prove pool capacity without duplicating boundary arithmetic.
    /// [`Aabb::worst_case_block_count`] uses the same acceptance rule.
    #[must_use]
    pub fn block_in_bounds(&self, id: BlockId) -> bool {
        match &self.bounds {
            None => true,
            Some(b) => {
                let min = id.min_corner(self.voxel_size);
                let edge = f64::from(self.voxel_size) * f64::from(VOXELS_PER_SIDE);
                let max = [
                    (f64::from(min[0]) + edge) as f32,
                    (f64::from(min[1]) + edge) as f32,
                    (f64::from(min[2]) + edge) as f32,
                ];
                b.intersects(min, max)
            }
        }
    }
}

fn block_hash_for_capacity(capacity: usize) -> Result<BlockHash<BlockEntry>, MapError> {
    BlockHash::with_capacity(capacity).map_err(|_| MapError::HashReservationFailed { capacity })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map_with_bounds(voxel_size: f32, bounds: Aabb) -> Map {
        Map::new(MapParams {
            voxel_size,
            truncation_voxels: 4.0,
            block_capacity: 8,
            bounds: Some(bounds),
        })
        .expect("valid map parameters")
    }

    #[test]
    fn accessors_return_configured_map_parameters() {
        let bounds = Aabb::new([-1.0, -2.0, -3.0], [4.0, 5.0, 6.0]).expect("valid bounds");
        let map = map_with_bounds(0.125, bounds);

        assert_eq!(map.voxel_size(), 0.125);
        assert_eq!(map.bounds(), Some(&bounds));

        let unbounded = Map::new(MapParams {
            voxel_size: 0.125,
            truncation_voxels: 4.0,
            block_capacity: 1,
            bounds: None,
        })
        .expect("valid unbounded map");
        assert_eq!(unbounded.bounds(), None);
    }

    #[test]
    fn extreme_voxel_size_lookup_and_bounded_allocation_agree() {
        let mut map = Map::new(MapParams {
            voxel_size: f32::MAX,
            truncation_voxels: 1.0,
            block_capacity: 1,
            bounds: Some(Aabb::new([0.0; 3], [1.0; 3]).expect("bounds")),
        })
        .expect("existing parameter pin allows f32::MAX voxels");
        let (id, _) = map.locate([0.5; 3]).expect("finite point maps");
        assert!(map.allocate(id, Timestamp::ORIGIN).is_ok());
    }

    #[test]
    fn locate_rejects_non_finite_points_as_unmappable_before_bounds() {
        let bounds = Aabb::new([-1.0; 3], [1.0; 3]).expect("valid bounds");
        let map = map_with_bounds(0.1, bounds);

        assert!(
            matches!(
                map.locate([f32::NAN, 0.0, 0.0]),
                Err(MapError::UnmappablePoint { point })
                    if point[0].is_nan() && point[1] == 0.0 && point[2] == 0.0
            ),
            "got {:?}",
            map.locate([f32::NAN, 0.0, 0.0])
        );
    }

    #[test]
    fn handle_reports_allocated_and_missing_blocks() {
        let mut map = Map::new(MapParams {
            voxel_size: 0.1,
            truncation_voxels: 4.0,
            block_capacity: 1,
            bounds: None,
        })
        .expect("valid map parameters");
        let id = BlockId::new(2, -1, 3);

        assert_eq!(map.handle(id), None);
        map.allocate(id, Timestamp::ORIGIN).expect("allocate block");
        assert!(map.handle(id).is_some());
        assert_eq!(map.handle(BlockId::new(9, 9, 9)), None);
    }

    #[test]
    fn block_in_bounds_uses_voxel_size_times_block_width() {
        let id = BlockId::new(1, 1, 1);
        let near_min = Aabb::new([2.1; 3], [2.2; 3]).expect("valid bounds");
        let map = map_with_bounds(0.25, near_min);
        assert!(map.block_in_bounds(id));

        let beyond_block = Aabb::new([7.0; 3], [7.5; 3]).expect("valid bounds");
        let map = map_with_bounds(0.25, beyond_block);
        assert!(!map.block_in_bounds(id));
    }

    #[test]
    fn block_in_bounds_uses_each_axis_block_maximum() {
        let id = BlockId::new(1, 1, 1);
        for axis in 0..3 {
            // At voxel size 0.5, this block spans [4, 8] on each axis.
            // A maximum computed as min * edge would be 16, so this box
            // must remain outside.
            let mut min = [0.0; 3];
            let mut max = [9.0; 3];
            min[axis] = 10.0;
            max[axis] = 10.5;
            let bounds = Aabb::new(min, max).expect("valid bounds");
            assert!(!map_with_bounds(0.5, bounds).block_in_bounds(id));

            // A maximum computed as min - edge would be zero, so this
            // box must intersect the actual block.
            min[axis] = 7.0;
            max[axis] = 7.5;
            let bounds = Aabb::new(min, max).expect("valid bounds");
            assert!(map_with_bounds(0.5, bounds).block_in_bounds(id));
        }
    }

    #[test]
    fn allocate_accepts_blocks_straddling_bounds_and_rejects_disjoint_blocks() {
        let bounds = Aabb::new([0.5; 3], [1.0; 3]).expect("valid bounds");
        let mut map = map_with_bounds(0.25, bounds);

        // Block (0, 0, 0) spans [0, 2] on each axis and intersects bounds.
        assert!(
            map.allocate(BlockId::new(0, 0, 0), Timestamp::ORIGIN)
                .is_ok()
        );
        // Block (2, 0, 0) starts at x=4 and is disjoint.
        assert!(matches!(
            map.allocate(BlockId::new(2, 0, 0), Timestamp::ORIGIN),
            Err(MapError::OutOfBounds { .. })
        ));
    }

    /// A pool that cannot be built is its own error, not an invalid
    /// parameter and not a full pool.
    #[test]
    fn slab_pool_failure_is_its_own_map_error() {
        if let Ok(capacity) = usize::try_from(u64::from(u32::MAX) + 1) {
            let result = Map::new(MapParams {
                voxel_size: 0.1,
                truncation_voxels: 4.0,
                block_capacity: capacity,
                bounds: None,
            });
            assert_eq!(
                result.err(),
                Some(MapError::SlabPool(
                    SlabPoolError::CapacityExceedsHandleSpace { capacity }
                ))
            );
        }
        let failed = SlabPoolError::AllocationFailed { capacity: 3 };
        assert_eq!(MapError::from(failed), MapError::SlabPool(failed));
    }

    /// `usize::MAX` entries overflow the table's bucket-count computation,
    /// so the reservation fails with `CapacityOverflow` before any
    /// allocation is attempted — deterministic on every host. (A capacity
    /// `Map::new` passes to the table, at most `u32::MAX`, would make a real
    /// reservation of about 490 GB whose outcome depends on the host's
    /// memory and overcommit policy, and `Map::new` reserves the slab pool
    /// first, so `Map::new` itself is not driven to this error here.)
    #[test]
    fn map_hash_reservation_failure_is_reported() {
        assert!(matches!(
            block_hash_for_capacity(usize::MAX),
            Err(MapError::HashReservationFailed {
                capacity: usize::MAX
            })
        ));
    }
}
