//! Axis-aligned mapping bounds.
//!
//! `bounds` sizes the hash table and the slab pool for a stated worst case
//! and hard-rejects observations outside the volume — it never clips a
//! point into range and never pre-materialises blocks.

use super::MapError;

/// A closed axis-aligned bounding box in world metres.
///
/// Containment is **inclusive on every face**: a point exactly on the
/// boundary is inside. Rejection is total — there is no clamping API by
/// design.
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
    /// share at least one point (touching faces intersect).
    ///
    /// Used by [`Map`](super::Map) to accept any block that could hold an
    /// in-bounds point — a block straddling the boundary is allocatable,
    /// a fully-outside block is not.
    #[must_use]
    pub fn intersects(&self, other_min: [f32; 3], other_max: [f32; 3]) -> bool {
        (0..3).all(|a| {
            other_min[a].is_finite()
                && other_max[a].is_finite()
                && other_min[a] <= self.max[a]
                && other_max[a] >= self.min[a]
        })
    }

    /// Worst-case number of blocks a map bounded by this box can ever hold
    /// for a given voxel size — the slab-pool capacity that makes
    /// steady-state pool exhaustion impossible.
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
    /// and the total is the product over the three axes. The interval
    /// endpoints are estimated in `f64` and then snapped to the *exact*
    /// acceptance boundary of `Map::block_in_bounds` (which compares `f32`
    /// block corners), so a pool sized from this count is never smaller
    /// than what the map can accept.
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
            let hi_est = (f64::from(self.max[axis]) / s).floor();
            let lo_est = (f64::from(self.min[axis]) / s - 1.0).ceil();
            // Keep the estimates safely inside i64 so the casts are exact;
            // anything larger cannot be sized (or allocated) anyway.
            if !(-4.0e18..=4.0e18).contains(&lo_est) || !(-4.0e18..=4.0e18).contains(&hi_est) {
                return None;
            }
            let mut lo = lo_est as i64;
            let mut hi = hi_est as i64;
            // Snap to the exact f32 acceptance boundary used by
            // `Map::block_in_bounds`. The f64 estimate is within one block
            // of it; the loops are capped defensively.
            for _ in 0..4 {
                if self.axis_accepts_block(axis, lo - 1, s) {
                    lo -= 1;
                } else {
                    break;
                }
            }
            for _ in 0..4 {
                if lo < hi && !self.axis_accepts_block(axis, lo, s) {
                    lo += 1;
                } else {
                    break;
                }
            }
            for _ in 0..4 {
                if self.axis_accepts_block(axis, hi + 1, s) {
                    hi += 1;
                } else {
                    break;
                }
            }
            for _ in 0..4 {
                if hi > lo && !self.axis_accepts_block(axis, hi, s) {
                    hi -= 1;
                } else {
                    break;
                }
            }
            let count = u128::try_from(hi.checked_sub(lo)?.checked_add(1)?).ok()?;
            total = total.checked_mul(count)?;
        }
        usize::try_from(total).ok()
    }

    /// One axis of the acceptance rule of `Map::block_in_bounds`, with the
    /// same arithmetic: block corners computed in `f64`, rounded through
    /// `f32`, compared as `f32` (see [`Aabb::intersects`]).
    fn axis_accepts_block(&self, axis: usize, b: i64, block_edge: f64) -> bool {
        let min_c = (b as f64 * block_edge) as f32;
        let max_c = (f64::from(min_c) + block_edge) as f32;
        min_c.is_finite() && max_c.is_finite() && min_c <= self.max[axis] && max_c >= self.min[axis]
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
    }
}
