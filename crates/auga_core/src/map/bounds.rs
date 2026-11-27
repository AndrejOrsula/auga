//! Axis-aligned mapping bounds.
//!
//! `bounds` sets a worst-case capacity for the hash table and slab pool.
//! Points outside the volume are rejected, and blocks are created only when
//! observations allocate them.

use super::MapError;

/// A closed axis-aligned bounding box in world metres.
///
/// Containment includes every face, so points on the boundary are inside.
/// Points outside the box are rejected.
///
/// ```
/// use auga_core::map::Aabb;
/// let b = Aabb::new([-1.0, -1.0, 0.0], [1.0, 1.0, 0.5]).unwrap();
/// assert!(b.contains([1.0, -1.0, 0.5]), "faces and corners are inside");
/// assert!(!b.contains([1.0001, 0.0, 0.0]));
/// assert!(Aabb::new([0.0; 3], [-1.0, 1.0, 1.0]).is_err(), "min <= max per axis");
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    min: [f32; 3],
    max: [f32; 3],
}

impl Aabb {
    /// A box from its minimum and maximum corners.
    ///
    /// # Errors
    ///
    /// [`MapError::InvalidParams`] when any coordinate is non-finite or
    /// `min > max` on any axis (degenerate zero-extent axes are allowed).
    pub fn new(min: [f32; 3], max: [f32; 3]) -> Result<Self, MapError> {
        for axis in 0..3 {
            if !min[axis].is_finite() || !max[axis].is_finite() {
                return Err(MapError::InvalidParams {
                    what: "aabb corners must be finite",
                });
            }
            if min[axis] > max[axis] {
                return Err(MapError::InvalidParams {
                    what: "aabb min must not exceed max on any axis",
                });
            }
        }
        Ok(Self { min, max })
    }

    /// The minimum corner.
    #[must_use]
    pub const fn min(&self) -> [f32; 3] {
        self.min
    }

    /// The maximum corner.
    #[must_use]
    pub const fn max(&self) -> [f32; 3] {
        self.max
    }

    /// `true` iff `p` lies inside the closed box. Non-finite coordinates
    /// are never contained.
    #[must_use]
    pub fn contains(&self, p: [f32; 3]) -> bool {
        // NaN fails both comparisons, so a NaN coordinate is outside.
        (0..3).all(|a| p[a] >= self.min[a] && p[a] <= self.max[a])
    }

    /// `true` iff this box and the closed box `[other_min, other_max]`
    /// share at least one point (touching faces intersect). Infinite corners
    /// represent finite `f64` block corners that overflowed when rounded to
    /// `f32`; they remain useful for intersection against finite map bounds.
    ///
    /// Used by [`Map`](super::Map) to accept any block that could hold an
    /// in-bounds point — a block straddling the boundary is allocatable,
    /// a fully-outside block is not.
    #[must_use]
    pub fn intersects(&self, other_min: [f32; 3], other_max: [f32; 3]) -> bool {
        (0..3).all(|a| {
            !other_min[a].is_nan()
                && !other_max[a].is_nan()
                && other_min[a] <= other_max[a]
                && other_min[a] <= self.max[a]
                && other_max[a] >= self.min[a]
        })
    }

    /// Worst-case number of blocks a map bounded by this box can ever hold
    /// for a given voxel size — the slab-pool capacity that makes
    /// steady-state pool exhaustion impossible.
    ///
    /// The two-phase allocator in `auga_fusion` uses this value for
    /// `MapParams::block_capacity`. This prevents a bounded map from
    /// exhausting its pool or allocating in the hot loop.
    ///
    /// **Formula.** A block `b` (per axis, edge `s = 8 · voxel_size`) spans
    /// the cube `[b·s, b·s + s]` and is allocatable iff that closed cube
    /// intersects this closed box ([`Map::block_in_bounds`](super::Map)):
    /// `b·s ≤ max` and `b·s + s ≥ min`. Hence per axis
    ///
    /// ```text
    /// b ∈ [ ⌈min/s − 1⌉ , ⌊max/s⌋ ]   ⇒   count = ⌊max/s⌋ − ⌈min/s − 1⌉ + 1
    /// ```
    ///
    /// and the total is the product over the three axes. The exact
    /// endpoints are found by binary searches over the `i32` block lattice
    /// ([`BlockId`](super::BlockId)'s coordinates) using the monotonically
    /// rounded `f32` block corners of `Map::block_in_bounds`, so the count is
    /// exactly the number of blocks the map can accept — zero for a box no
    /// lattice block reaches.
    ///
    /// Returns `None` when `voxel_size` is not finite and positive, or when
    /// the count does not fit `usize` (such a pool could not be built
    /// anyway).
    ///
    /// ```
    /// use auga_core::map::Aabb;
    /// // Worked example: 2 m × 2 m × 0.5 m at 5 cm voxels
    /// // (block edge 0.4 m) → 6 × 6 × 3 = 108 blocks.
    /// let b = Aabb::new([-1.0, -1.0, 0.0], [1.0, 1.0, 0.5]).unwrap();
    /// assert_eq!(b.worst_case_block_count(0.05), Some(108));
    /// assert_eq!(b.worst_case_block_count(f32::NAN), None);
    /// ```
    #[must_use]
    pub fn worst_case_block_count(&self, voxel_size: f32) -> Option<usize> {
        if !(voxel_size.is_finite() && voxel_size > 0.0) {
            return None;
        }
        let s = f64::from(voxel_size) * f64::from(super::VOXELS_PER_SIDE);
        let mut total: u128 = 1;
        for axis in 0..3 {
            // Search the monotone rounded-corner boundaries. At large
            // coordinates, one f32 value can cover many block indices. A
            // box beyond the lattice yields an empty range: zero blocks.
            let lo = self.axis_boundary(axis, s, false)?;
            let end = self.axis_boundary(axis, s, true)?;
            let count = u128::try_from(end.checked_sub(lo)?.max(0)).ok()?;
            total = total.checked_mul(count)?;
        }
        usize::try_from(total).ok()
    }

    /// One axis of the acceptance rule of `Map::block_in_bounds`, as the
    /// half-open index range `[lower, upper)` over the `i32` block lattice:
    /// with `upper == false`, the first block whose finite cube reaches the
    /// lower face; with `upper == true`, the first block whose lower corner
    /// lies past the upper face. A block whose upper corner rounds to `+∞`
    /// still counts while its lower corner is in bounds, as
    /// [`Aabb::intersects`] accepts it. `i32::MAX + 1` stands for "no such
    /// block". Both predicates are monotone in the index, including at
    /// non-finite corners. The corner arithmetic must stay identical to
    /// `Map::block_in_bounds` and `BlockId::min_corner`: corners computed in
    /// `f64`, rounded through `f32`, compared as `f32` (see
    /// [`Aabb::intersects`]).
    fn axis_boundary(&self, axis: usize, block_edge: f64, upper: bool) -> Option<i64> {
        // i64 holds the exclusive sentinel; the midpoint cannot overflow.
        let mut lo = i64::from(i32::MIN);
        let mut hi = i64::from(i32::MAX) + 1;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let index = i32::try_from(mid).ok()?;
            let min_c = (f64::from(index) * block_edge) as f32;
            let max_c = (f64::from(min_c) + block_edge) as f32;
            let before = if upper {
                min_c <= self.max[axis] && (max_c <= f32::MAX || max_c == f32::INFINITY)
            } else {
                min_c < f32::MIN || max_c < self.min[axis]
            };
            if before {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        Some(lo)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boundary_exact_points_are_inside() {
        let b = Aabb::new([-1.0, -2.0, 0.0], [1.0, 2.0, 0.5]).expect("valid corners");
        // Exact corners.
        assert!(b.contains([-1.0, -2.0, 0.0]));
        assert!(b.contains([1.0, 2.0, 0.5]));
        // Exact faces.
        assert!(b.contains([0.0, 2.0, 0.25]));
        // Just past a face on each side.
        assert!(!b.contains([-1.0 - f32::EPSILON, 0.0, 0.25]));
        assert!(!b.contains([0.0, 2.0001, 0.25]));
        assert!(!b.contains([0.0, 0.0, -0.0001]));
    }

    #[test]
    fn non_finite_points_are_outside() {
        let b = Aabb::new([-1.0; 3], [1.0; 3]).expect("valid corners");
        assert!(!b.contains([f32::NAN, 0.0, 0.0]));
        assert!(!b.contains([0.0, f32::INFINITY, 0.0]));
    }

    #[test]
    fn degenerate_axis_is_allowed() {
        let plane = Aabb::new([0.0, 0.0, 0.3], [1.0, 1.0, 0.3]).expect("zero-extent z");
        assert!(plane.contains([0.5, 0.5, 0.3]));
        assert!(!plane.contains([0.5, 0.5, 0.3001]));
    }

    #[test]
    fn intersects_includes_touching_faces() {
        let b = Aabb::new([0.0; 3], [1.0; 3]).expect("valid corners");
        assert!(b.intersects([1.0, 0.0, 0.0], [2.0, 1.0, 1.0]), "touching");
        assert!(!b.intersects([1.1, 0.0, 0.0], [2.0, 1.0, 1.0]));
        assert!(b.intersects([-0.5; 3], [0.5; 3]));
        assert!(!b.intersects([f32::NAN; 3], [f32::NAN; 3]));

        let wide = Aabb::new([0.0; 3], [10.0; 3]).expect("valid bounds");
        assert!(!wide.intersects([8.0, 0.0, 0.0], [2.0, 1.0, 1.0]));
    }

    #[test]
    fn worst_case_block_count_covers_aligned_and_offset_bounds() {
        // A block edge of 0.4 m. Aligned unit bounds touch four blocks on
        // each axis; the offset bounds span 3 × 2 × 2 blocks.
        let aligned = Aabb::new([0.0; 3], [1.0; 3]).expect("valid corners");
        assert_eq!(aligned.worst_case_block_count(0.05), Some(64));

        let offset = Aabb::new([0.1, -0.3, 0.25], [1.05, 0.2, 0.7]).expect("valid corners");
        assert_eq!(offset.worst_case_block_count(0.05), Some(12));
    }

    #[test]
    fn worst_case_block_count_includes_blocks_touching_a_degenerate_box() {
        // A point on a block corner intersects all eight neighboring blocks.
        let point = Aabb::new([0.0; 3], [0.0; 3]).expect("valid point box");
        assert_eq!(point.worst_case_block_count(0.05), Some(8));

        // A point inside one block touches no neighboring block.
        let interior = Aabb::new([0.1; 3], [0.1; 3]).expect("valid point box");
        assert_eq!(interior.worst_case_block_count(0.05), Some(1));
    }

    #[test]
    fn worst_case_block_count_handles_f32_rounding_at_large_coordinates() {
        // At large coordinates, f32 block corners round differently from
        // the f64 endpoint estimates. The snap loops must include the
        // blocks accepted by the map's f32 intersection rule.
        let lower_rounding =
            Aabb::new([4_281.6_f32, 0.0, 0.0], [4_295.6_f32, 0.0, 0.0]).expect("valid corners");
        assert_eq!(lower_rounding.worst_case_block_count(0.05), Some(148));

        let upper_rounding =
            Aabb::new([29_091.6_f32, 0.0, 0.0], [29_123.6_f32, 0.0, 0.0]).expect("valid corners");
        assert_eq!(upper_rounding.worst_case_block_count(0.05), Some(328));

        let lower_trim =
            Aabb::new([-0.8_f32, 0.0, 0.0], [24.800_001_f32, 0.0, 0.0]).expect("valid corners");
        assert_eq!(lower_trim.worst_case_block_count(0.05), Some(260));
    }

    #[test]
    fn worst_case_block_count_rejects_invalid_sizes_and_clips_to_the_lattice() {
        let point = Aabb::new([0.0; 3], [0.0; 3]).expect("valid point box");
        assert_eq!(point.worst_case_block_count(0.0), None);
        assert_eq!(point.worst_case_block_count(-0.05), None);
        assert_eq!(point.worst_case_block_count(f32::INFINITY), None);

        // A box past the lattice counts only lattice blocks: x = -1 ..=
        // i32::MAX, and -1, 0 on y and z.
        let enormous = Aabb::new([0.0; 3], [1.0e20, 0.0, 0.0]).expect("finite corners");
        assert_eq!(
            enormous.worst_case_block_count(0.05),
            Some((2_147_483_647 + 2) * 2 * 2)
        );

        // A negative size is refused even where the box lies entirely below
        // zero, so a sign slip cannot size an empty pool.
        let below = Aabb::new(
            [-0.4, -0.4, -1.0],
            [-1.175_494_4e-38, -1.175_494_4e-38, -1.0],
        )
        .expect("valid corners");
        assert_eq!(below.worst_case_block_count(-0.05), None);
        assert_eq!(below.worst_case_block_count(0.05), Some(2 * 2));
    }

    #[test]
    fn worst_case_block_count_stops_at_the_block_lattice() {
        use crate::Timestamp;
        use crate::map::{BlockId, Map, MapParams};

        // Block edge 1 m. Near x = 2^31 m one f32 corner covers many block
        // indices, and the lattice ends at i32::MAX: the indices past it
        // that the same corner would cover are not `BlockId`s.
        let edge = Aabb::new([2_147_483_648.0, 0.5, 0.5], [2_147_483_648.0, 0.5, 0.5])
            .expect("valid point box");
        let capacity = edge.worst_case_block_count(0.125).expect("small pool");
        let mut map = Map::new(MapParams {
            voxel_size: 0.125,
            truncation_voxels: 4.0,
            block_capacity: capacity,
            bounds: Some(edge),
        })
        .expect("public constructor accepts these bounds");
        let accepted: Vec<_> = (i32::MAX - 1_000..=i32::MAX)
            .map(|x| BlockId::new(x, 0, 0))
            .filter(|&id| map.block_in_bounds(id))
            .collect();
        assert_eq!(accepted.last(), Some(&BlockId::new(i32::MAX, 0, 0)));
        assert_eq!(accepted.len(), 64);
        assert_eq!(capacity, accepted.len());
        for &id in &accepted {
            assert!(map.allocate(id, Timestamp::ORIGIN).is_ok());
        }
        assert_eq!(map.len(), capacity);

        // A box wider than the lattice counts every representable block on
        // that axis: blocks -1 ..= i32::MAX on x, -1 and 0 on y and z.
        let wide = Aabb::new([0.0; 3], [1.5e18, 0.0, 0.0]).expect("finite corners");
        assert_eq!(
            wide.worst_case_block_count(0.05),
            Some((2_147_483_647 + 2) * 2 * 2)
        );
    }

    #[test]
    fn worst_case_block_count_is_zero_beyond_the_lattice() {
        // No i32 block reaches these boxes, so the map accepts none of them;
        // the count is an exact zero, not "unrepresentable".
        let far = Aabb::new([2.0e18, 0.01, 0.01], [2.0e18, 0.01, 0.01]).expect("point box");
        assert_eq!(far.worst_case_block_count(0.05), Some(0));
        let top = Aabb::new([f32::MAX; 3], [f32::MAX; 3]).expect("point box");
        assert_eq!(top.worst_case_block_count(0.05), Some(0));
        let bottom = Aabb::new([f32::MIN; 3], [f32::MIN; 3]).expect("point box");
        assert_eq!(bottom.worst_case_block_count(0.05), Some(0));
        let unit = Aabb::new([1.0; 3], [1.0; 3]).expect("point box");
        assert_eq!(unit.worst_case_block_count(f32::from_bits(1)), Some(0));
    }

    #[test]
    fn worst_case_block_count_covers_many_indices_with_one_f32_corner() {
        use crate::Timestamp;
        use crate::map::{BlockId, Map, MapParams};

        let bounds = Aabb::new([33_554_432.0, 0.01, 0.01], [33_554_432.0, 0.01, 0.01])
            .expect("valid point box");
        let capacity = bounds.worst_case_block_count(0.05).expect("small pool");
        let mut map = Map::new(MapParams {
            voxel_size: 0.05,
            truncation_voxels: 4.0,
            block_capacity: capacity,
            bounds: Some(bounds),
        })
        .expect("public constructor accepts these bounds");
        let accepted: Vec<_> = (83_886_060..=83_886_100)
            .map(|x| BlockId::new(x, 0, 0))
            .filter(|&id| map.block_in_bounds(id))
            .collect();
        assert_eq!(accepted.first(), Some(&BlockId::new(83_886_077, 0, 0)));
        assert_eq!(accepted.last(), Some(&BlockId::new(83_886_083, 0, 0)));
        assert_eq!(accepted.len(), 7);
        let results: Vec<_> = accepted
            .iter()
            .map(|&id| map.allocate(id, Timestamp::ORIGIN).map(|_| ()))
            .collect();
        assert_eq!(capacity, accepted.len());
        assert!(results.iter().all(Result::is_ok));
        assert_eq!(map.len(), 7);
    }
}
