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
