//! Block and voxel index arithmetic.
//!
//! The map is a sparse lattice of 8³-voxel blocks. A world point maps to a
//! *global voxel coordinate* (floored, so negative coordinates round toward
//! −∞, never toward zero), which splits into a [`BlockId`] (Euclidean
//! division by 8) and a [`VoxelIndex`] (Euclidean remainder). The
//! conventions follow nvblox's layer indexing; the arithmetic here is pure
//! integer/float CPU code with no device notion.

/// Voxels along one edge of a block.
pub const VOXELS_PER_SIDE: u32 = 8;

/// Voxels in one block (8³).
pub const VOXELS_PER_BLOCK: usize = 512;

/// Integer 3-D coordinate of a block on the block lattice.
///
/// Block `(bx, by, bz)` spans the half-open world cube
/// `[b·s, (b+1)·s)` per axis, where `s = 8 · voxel_size` is the block edge
/// length. Negative coordinates are first-class: the block containing a
/// point is found by *flooring*, never truncation, so `x = −0.01` with
/// `s = 0.4` lies in block `−1`, not block `0`.
///
/// `Ord` is lexicographic over `(x, y, z)` — the stable traversal order the
/// determinism contract requires; [`BlockHash`] and
/// [`Map`] iterate in exactly this order.
///
/// [`BlockHash`]: super::BlockHash
/// [`Map`]: super::Map
///
/// ```
/// use auga_core::map::BlockId;
/// let a = BlockId::new(0, -1, 2);
/// let b = BlockId::new(0, 0, -5);
/// assert!(a < b, "ordering is lexicographic over (x, y, z)");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockId {
    /// Block coordinate along world x.
    pub x: i32,
    /// Block coordinate along world y.
    pub y: i32,
    /// Block coordinate along world z.
    pub z: i32,
}

impl BlockId {
    /// A block id from lattice coordinates.
    #[must_use]
    pub const fn new(x: i32, y: i32, z: i32) -> Self {
        Self { x, y, z }
    }

    /// The world position of this block's minimum corner (the corner
    /// smallest toward −∞ on every axis), for a validated `voxel_size` in
    /// metres.
    ///
    /// ```
    /// use auga_core::map::BlockId;
    /// let c = BlockId::new(3, -1, 0).min_corner(0.05);
    /// assert_eq!(c, [1.2, -0.4, 0.0]);
    /// ```
    #[must_use]
    pub fn min_corner(self, voxel_size: f32) -> [f32; 3] {
        let s = f64::from(voxel_size) * f64::from(VOXELS_PER_SIDE);
        [
            (f64::from(self.x) * s) as f32,
            (f64::from(self.y) * s) as f32,
            (f64::from(self.z) * s) as f32,
        ]
    }

    /// The global voxel coordinate of the voxel `vi` inside this block:
    /// `block · 8 + in-block index` per axis. Cannot overflow: the result is
    /// computed in `i64`.
    #[must_use]
    pub fn global_voxel(self, vi: VoxelIndex) -> [i64; 3] {
        let side = i64::from(VOXELS_PER_SIDE);
        [
            i64::from(self.x) * side + i64::from(vi.x()),
            i64::from(self.y) * side + i64::from(vi.y()),
            i64::from(self.z) * side + i64::from(vi.z()),
        ]
    }
}

impl core::fmt::Display for BlockId {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "({}, {}, {})", self.x, self.y, self.z)
    }
}

/// Position of a voxel inside its block: three coordinates in `0..8`.
///
/// The type invariant (each coordinate `< 8`) is enforced at construction,
/// so [`VoxelIndex::linear`] is always `< 512` and array access through it
/// never panics.
///
/// Linear layout is **x-fastest**: `linear = x + 8·y + 64·z`.
///
/// ```
/// use auga_core::map::VoxelIndex;
/// let vi = VoxelIndex::new(0, 6, 0).unwrap();
/// assert_eq!(vi.linear(), 48); // 0 + 8·6 + 64·0
/// assert!(VoxelIndex::new(8, 0, 0).is_none(), "coordinates are 0..8");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VoxelIndex {
    x: u8,
    y: u8,
    z: u8,
}

impl VoxelIndex {
    /// An in-block index from coordinates, or `None` if any coordinate
    /// is `>= 8`.
    #[must_use]
    pub const fn new(x: u8, y: u8, z: u8) -> Option<Self> {
        let side = VOXELS_PER_SIDE as u8;
        if x < side && y < side && z < side {
            Some(Self { x, y, z })
        } else {
            None
        }
    }

    /// The index for a linear offset in `0..512` (x-fastest order), or
    /// `None` out of range.
    ///
    /// ```
    /// use auga_core::map::VoxelIndex;
    /// let vi = VoxelIndex::from_linear(432).unwrap();
    /// assert_eq!((vi.x(), vi.y(), vi.z()), (0, 6, 6));
    /// assert!(VoxelIndex::from_linear(512).is_none());
    /// ```
    #[must_use]
    pub const fn from_linear(linear: usize) -> Option<Self> {
        if linear < VOXELS_PER_BLOCK {
            Some(Self {
                x: (linear % 8) as u8,
                y: (linear / 8 % 8) as u8,
                z: (linear / 64) as u8,
            })
        } else {
            None
        }
    }

    /// Coordinate along block-local x (`0..8`).
    #[must_use]
    pub const fn x(self) -> u8 {
        self.x
    }

    /// Coordinate along block-local y (`0..8`).
    #[must_use]
    pub const fn y(self) -> u8 {
        self.y
    }

    /// Coordinate along block-local z (`0..8`).
    #[must_use]
    pub const fn z(self) -> u8 {
        self.z
    }

    /// Linear offset in `0..512`, x-fastest: `x + 8·y + 64·z`.
    #[must_use]
    pub const fn linear(self) -> usize {
        self.x as usize + 8 * self.y as usize + 64 * self.z as usize
    }
}

/// Splits a world point into the block containing it and the voxel index
/// inside that block.
///
/// Per axis: `g = ⌊p / voxel_size⌋` (global voxel coordinate, floored so
/// negative coordinates round toward −∞), then
/// `block = g div_euclid 8`, `voxel = g rem_euclid 8`. The division runs in
/// `f64` so the `f32` inputs are exact operands and the quotient rounding
/// is well clear of the flooring step for any coordinate the map can hold.
///
/// Returns `None` when `voxel_size` is not finite and positive, when any
/// coordinate of `p` is not finite, or when the resulting block coordinate
/// does not fit `i32` — never panics, never clamps (bounds policy is
/// hard-reject, applied by [`Map`](super::Map) on top of this).
///
/// ```
/// use auga_core::map::{locate_point, BlockId};
/// let (b, v) = locate_point([1.23, -0.07, 0.32], 0.05).unwrap();
/// assert_eq!(b, BlockId::new(3, -1, 0));
/// assert_eq!((v.x(), v.y(), v.z()), (0, 6, 6));
/// assert!(locate_point([f32::NAN, 0.0, 0.0], 0.05).is_none());
/// assert!(locate_point([0.0; 3], 0.0).is_none());
/// ```
#[must_use]
pub fn locate_point(p: [f32; 3], voxel_size: f32) -> Option<(BlockId, VoxelIndex)> {
    if !(voxel_size.is_finite() && voxel_size > 0.0) {
        return None;
    }
    let mut block = [0_i32; 3];
    let mut voxel = [0_u8; 3];
    for axis in 0..3 {
        let c = p[axis];
        if !c.is_finite() {
            return None;
        }
        let g_f = (f64::from(c) / f64::from(voxel_size)).floor();
        // f64 with |g_f| <= i64::MAX/8 converts exactly; anything larger is
        // rejected below when the block coordinate leaves i32 anyway, so the
        // early range check only needs to keep the cast lossless.
        if !(-9.0e18..=9.0e18).contains(&g_f) {
            return None;
        }
        let g = g_f as i64;
        let b = g.div_euclid(i64::from(VOXELS_PER_SIDE));
        block[axis] = i32::try_from(b).ok()?;
        // rem_euclid of a positive modulus is always in 0..8.
        voxel[axis] = (g.rem_euclid(i64::from(VOXELS_PER_SIDE))) as u8;
    }
    let vi = VoxelIndex::new(voxel[0], voxel[1], voxel[2])?;
    Some((BlockId::new(block[0], block[1], block[2]), vi))
}

/// The world position of a voxel's centre.
///
/// The voxel's minimum corner is
/// `block.min_corner + voxel_index · voxel_size`; the centre adds half a
/// voxel per axis.
///
/// ```
/// use auga_core::map::{voxel_center, BlockId, VoxelIndex};
/// let c = voxel_center(
///     BlockId::new(3, -1, 0),
///     VoxelIndex::new(0, 6, 6).unwrap(),
///     0.05,
/// );
/// for (got, want) in c.iter().zip([1.225, -0.075, 0.325]) {
///     assert!((got - want).abs() < 1e-6);
/// }
/// ```
#[must_use]
pub fn voxel_center(block: BlockId, vi: VoxelIndex, voxel_size: f32) -> [f32; 3] {
    let v = f64::from(voxel_size);
    let g = block.global_voxel(vi);
    [
        ((g[0] as f64 + 0.5) * v) as f32,
        ((g[1] as f64 + 0.5) * v) as f32,
        ((g[2] as f64 + 0.5) * v) as f32,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    // The hand-checked worked example lives in `tests/map.rs` with the full
    // derivation written out; unit tests here cover the pure helpers.

    #[test]
    fn linear_round_trips_all_512() {
        for l in 0..VOXELS_PER_BLOCK {
            let vi = VoxelIndex::from_linear(l).expect("l < 512 by loop bound");
            assert_eq!(vi.linear(), l);
        }
        assert_eq!(VoxelIndex::from_linear(VOXELS_PER_BLOCK), None);
    }

    #[test]
    fn locate_rejects_unrepresentable_blocks() {
        // A coordinate whose block index leaves i32: block = g/8 with
        // g ≈ 3.0e10 / 1.0 → block ≈ 3.75e9 > i32::MAX (2.1e9).
        assert_eq!(locate_point([3.0e10, 0.0, 0.0], 1.0), None);
        assert_eq!(locate_point([0.0, f32::INFINITY, 0.0], 1.0), None);
        assert_eq!(locate_point([0.0; 3], f32::NAN), None);
        assert_eq!(locate_point([0.0; 3], -0.05), None);
    }

    #[test]
    fn global_voxel_recombines_block_and_index() {
        let (b, v) = locate_point([1.23, -0.07, 0.32], 0.05).expect("finite input");
        // g = (24, -2, 6) derived in tests/map.rs.
        assert_eq!(b.global_voxel(v), [24, -2, 6]);
    }
}
