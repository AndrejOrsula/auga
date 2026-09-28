//! The map data model: sparse block-hashed TSDF, CPU types only.
//!
//! Device residency and kernels are handled separately from host-side map state.
//!
//! Naming: the map struct is [`map::Map`](Map) — it is *not* re-exported at
//! the crate root because `auga_core::Map` is already the map coordinate
//! *frame* marker. The two are related (the lattice this module
//! indexes is anchored at that frame's origin) but distinct.
//!
//! Determinism: every traversal API here is sorted by [`BlockId`];
//! no hash-order iteration is exposed. Nothing reads a clock —
//! [`BlockMeta::last_update`] is always caller-supplied session time.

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
pub use persist::{AttenuationFactor, MapProvenance, PersistError};
pub use pool::{BlockHandle, SlabPool};
pub use state_hash::MapStateHash;

use crate::time::Timestamp;

/// Errors from map-model operations.
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum MapError {
    /// A constructor parameter failed validation.
    #[error("invalid map parameter: {what}")]
    InvalidParams {
        /// What was wrong.
        what: &'static str,
    },
    /// A point or block lies outside the configured bounds. Bounds
    /// hard-reject — nothing is clipped into range.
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
}

/// Validated construction parameters for a [`Map`].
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
/// The integrator is the single owner of a `Map`; this type is
/// deliberately not internally synchronised.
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
    /// [`MapError::InvalidParams`] when `voxel_size` or
    /// `truncation_voxels` is not finite and positive, when their derived
    /// metre distance is not finite and positive, or when `block_capacity`
    /// exceeds the handle space (`u32`).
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
        let pool = SlabPool::new(params.block_capacity).ok_or(MapError::InvalidParams {
            what: "block_capacity must fit u32",
        })?;
        Ok(Self {
            blocks: BlockHash::with_capacity(params.block_capacity),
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
    /// enforcing bounds.
    ///
    /// # Errors
    ///
    /// [`MapError::OutOfBounds`] when bounds are configured and the point
    /// lies outside them (hard-reject — never clipped);
    /// [`MapError::UnmappablePoint`] for non-finite coordinates or points
    /// beyond the `i32` block lattice.
    pub fn locate(&self, p: [f32; 3]) -> Result<(BlockId, VoxelIndex), MapError> {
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
    /// [`Aabb::worst_case_block_count`] is
    /// defined against this same rule.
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
