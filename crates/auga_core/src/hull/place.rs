//! A hull placed in the world at one instant: inflated primitives, their
//! world poses, and the axis-aligned bound they span.
//!
//! Produced only by [`Hull::place_at`](super::Hull::place_at) /
//! [`Hull::place_with`](super::Hull::place_with), so a placed hull always
//! carries the σ it was inflated with.

use std::sync::Arc;

use super::{GeometryProvenance, HullError, Primitive};
use crate::id::BodyId;
use crate::map::Aabb;
use crate::pose::Rotation;

/// One inflated primitive, placed in the `World` frame.
#[derive(Debug, Clone, PartialEq)]
pub struct PlacedPart {
    label: Arc<str>,
    primitive: Primitive,
    center: [f64; 3],
    rotation: Rotation,
    inflation: f64,
    reach: f64,
    provenance: GeometryProvenance,
}

impl PlacedPart {
    pub(super) fn new(
        label: Arc<str>,
        primitive: Primitive,
        center: [f64; 3],
        rotation: Rotation,
        inflation: f64,
        reach: f64,
        provenance: GeometryProvenance,
    ) -> Self {
        Self {
            label,
            primitive,
            center,
            rotation,
            inflation,
            reach,
            provenance,
        }
    }

    /// The part's label, as declared.
    #[must_use]
    pub fn label(&self) -> &str {
        &self.label
    }

    /// The **inflated** primitive — the declared shape grown by
    /// [`inflation`](Self::inflation).
    #[must_use]
    pub const fn primitive(&self) -> &Primitive {
        &self.primitive
    }

    /// The primitive origin's position in the world, metres.
    #[must_use]
    pub const fn center(&self) -> [f64; 3] {
        self.center
    }

    /// The part→world rotation.
    #[must_use]
    pub const fn rotation(&self) -> Rotation {
        self.rotation
    }

    /// The dilation applied to this part, metres (see
    /// [`InflationPolicy::inflation_for`](super::InflationPolicy::inflation_for)).
    #[must_use]
    pub const fn inflation(&self) -> f64 {
        self.inflation
    }

    /// The lever arm this part's rotational term used, metres
    /// ([`HullPart::reach`](super::HullPart::reach)).
    #[must_use]
    pub const fn reach(&self) -> f64 {
        self.reach
    }

    /// Where the part's declared numbers came from.
    #[must_use]
    pub const fn provenance(&self) -> GeometryProvenance {
        self.provenance
    }

    /// Whether the world point `p` (metres) lies inside this inflated part.
    #[must_use]
    pub fn contains(&self, p: [f64; 3]) -> bool {
        let delta = [
            p[0] - self.center[0],
            p[1] - self.center[1],
            p[2] - self.center[2],
        ];
        // World → part: the inverse of the part→world rotation.
        let local = self.rotation.inverse().rotate_vector(delta);
        self.primitive.contains_local(local)
    }

    /// The part's world-axis-aligned bound in `f64`, as `(min, max)`.
    ///
    /// Exact: the half-widths come from the primitive's support function
    /// ([`Primitive::extent_along`]), not from a bounding sphere.
    #[must_use]
    pub fn bounds_f64(&self) -> ([f64; 3], [f64; 3]) {
        // Columns of the part→world rotation matrix: R·eⱼ.
        let c0 = self.rotation.rotate_vector([1.0, 0.0, 0.0]);
        let c1 = self.rotation.rotate_vector([0.0, 1.0, 0.0]);
        let c2 = self.rotation.rotate_vector([0.0, 0.0, 1.0]);
        let mut min = [0.0_f64; 3];
        let mut max = [0.0_f64; 3];
        for axis in 0..3 {
            // Row `axis` of R, i.e. the world axis expressed in part-local
            // coordinates.
            let row = [c0[axis], c1[axis], c2[axis]];
            let half = self.primitive.extent_along(row);
            min[axis] = self.center[axis] - half;
            max[axis] = self.center[axis] + half;
        }
        (min, max)
    }
}

/// A hull placed in the `World` frame at one instant, with the pose error of
/// that instant already folded into every part's inflation.
///
/// ```
/// use auga_core::hull::{
///     GeometryProvenance, Hull, HullPart, InflationPolicy, Primitive, SphereShape,
/// };
/// use auga_core::{BodyId, Body, Pose, PoseSample, PositiveFinite, Rotation, World};
///
/// # fn main() -> Result<(), Box<dyn core::error::Error>> {
/// let body = BodyId::new(1);
/// let hull = Hull::new(
///     body,
///     "ball",
///     vec![HullPart::new(
///         "ball",
///         Primitive::Sphere(SphereShape::new(0.10)?),
///         [0.0; 3],
///         Rotation::identity(),
///         GeometryProvenance::Assumed,
///     )?],
///     InflationPolicy::new(0.0, 0.0, 1.0)?,
/// )?;
///
/// // A representative pose answer, constructed directly.
/// let sample = PoseSample {
///     pose: Pose::<Body, World>::from_parts(body, (), [1.0, 2.0, 0.5], Rotation::identity()).expect("finite pose"),
///     sigma_t: PositiveFinite::new(0.01)?,
///     sigma_r: PositiveFinite::new(0.02)?,
///     interpolated: true,
/// };
///
/// let placed = hull.place_with(&sample)?;
/// // inflation = 0 + 0 + 1·(0.01 + 0.02·0.10) = 0.012
/// assert!((placed.parts()[0].inflation() - 0.012).abs() < 1e-15);
/// // …so the placed sphere has radius 0.112 about the body position.
/// assert!(placed.contains([1.0, 2.0, 0.5 + 0.111]));
/// assert!(!placed.contains([1.0, 2.0, 0.5 + 0.113]));
/// # Ok(())
/// # }
/// ```
///
/// # A hull is not terrain
///
/// A placed hull cannot be converted into geometry observations or DEM cells.
///
/// ```
/// use auga_core::hull::{
///     GeometryProvenance, Hull, HullPart, InflationPolicy, Primitive, SphereShape,
/// };
/// use auga_core::{BodyId, Body, DemCell, GeometryObs, Pose, PoseSample, PositiveFinite, Rotation, World};
///
/// # fn main() -> Result<(), Box<dyn core::error::Error>> {
/// let body = BodyId::new(1);
/// let hull = Hull::new(
///     body,
///     "ball",
///     vec![HullPart::new(
///         "ball",
///         Primitive::Sphere(SphereShape::new(0.10)?),
///         [0.0; 3],
///         Rotation::identity(),
///         GeometryProvenance::Assumed,
///     )?],
///     InflationPolicy::new(0.0, 0.0, 1.0)?,
/// )?;
/// let sample = PoseSample {
///     pose: Pose::<Body, World>::from_parts(body, (), [1.0, 2.0, 0.5], Rotation::identity()).expect("finite pose"),
///     sigma_t: PositiveFinite::new(0.01)?,
///     sigma_r: PositiveFinite::new(0.02)?,
///     interpolated: true,
/// };
/// let placed = hull.place_with(&sample)?;
/// assert_eq!(placed.parts().len(), 1);
/// // Both target types resolve in this scope, so neither snippet below can be
/// // failing merely because a name is unknown. Naming them is all that is
/// // needed — and all that is claimed: the snippets below do not construct
/// // one either.
/// let _: Option<GeometryObs> = None;
/// let _: Option<DemCell> = None;
/// # Ok(())
/// # }
/// ```
/// ```compile_fail,E0277
/// use auga_core::hull::{
///     GeometryProvenance, Hull, HullPart, InflationPolicy, Primitive, SphereShape,
/// };
/// use auga_core::{BodyId, Body, GeometryObs, Pose, PoseSample, PositiveFinite, Rotation, World};
///
/// # fn main() -> Result<(), Box<dyn core::error::Error>> {
/// let body = BodyId::new(1);
/// let hull = Hull::new(
///     body,
///     "ball",
///     vec![HullPart::new(
///         "ball",
///         Primitive::Sphere(SphereShape::new(0.10)?),
///         [0.0; 3],
///         Rotation::identity(),
///         GeometryProvenance::Assumed,
///     )?],
///     InflationPolicy::new(0.0, 0.0, 1.0)?,
/// )?;
/// let sample = PoseSample {
///     pose: Pose::<Body, World>::from_parts(body, (), [1.0, 2.0, 0.5], Rotation::identity()).expect("finite pose"),
///     sigma_t: PositiveFinite::new(0.01)?,
///     sigma_r: PositiveFinite::new(0.02)?,
///     interpolated: true,
/// };
/// let placed = hull.place_with(&sample)?;
/// let _evidence: GeometryObs = placed.into();
/// # Ok(())
/// # }
/// ```
///
/// …and neither does turning one into a DEM cell:
///
/// ```compile_fail,E0277
/// use auga_core::hull::{
///     GeometryProvenance, Hull, HullPart, InflationPolicy, Primitive, SphereShape,
/// };
/// use auga_core::{BodyId, Body, DemCell, Pose, PoseSample, PositiveFinite, Rotation, World};
///
/// # fn main() -> Result<(), Box<dyn core::error::Error>> {
/// let body = BodyId::new(1);
/// let hull = Hull::new(
///     body,
///     "ball",
///     vec![HullPart::new(
///         "ball",
///         Primitive::Sphere(SphereShape::new(0.10)?),
///         [0.0; 3],
///         Rotation::identity(),
///         GeometryProvenance::Assumed,
///     )?],
///     InflationPolicy::new(0.0, 0.0, 1.0)?,
/// )?;
/// let sample = PoseSample {
///     pose: Pose::<Body, World>::from_parts(body, (), [1.0, 2.0, 0.5], Rotation::identity()).expect("finite pose"),
///     sigma_t: PositiveFinite::new(0.01)?,
///     sigma_r: PositiveFinite::new(0.02)?,
///     interpolated: true,
/// };
/// let placed = hull.place_with(&sample)?;
/// let _cell: DemCell = placed.into();
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct PlacedHull {
    body: BodyId,
    label: Arc<str>,
    parts: Vec<PlacedPart>,
    sigma_t: f64,
    sigma_r: f64,
}

impl PlacedHull {
    pub(super) fn new(
        body: BodyId,
        label: Arc<str>,
        parts: Vec<PlacedPart>,
        sigma_t: f64,
        sigma_r: f64,
    ) -> Self {
        Self {
            body,
            label,
            parts,
            sigma_t,
            sigma_r,
        }
    }

    /// The tracked body this placement came from.
    #[must_use]
    pub const fn body(&self) -> BodyId {
        self.body
    }

    /// The hull's label.
    #[must_use]
    pub fn label(&self) -> &str {
        &self.label
    }

    /// The placed parts, **in declaration order** — the order
    /// [`Hull::parts`](crate::hull::Hull::parts) has, not one derived from the
    /// labels.
    ///
    /// The example below is deliberately built so that the declared list is
    /// **neither alphabetical nor reverse-alphabetical**, and so that the
    /// largest part is declared **neither first nor last**, because a hull
    /// whose declared list happens to be sorted with its longest-reach part
    /// first — the shipped provisional document is one — returns the
    /// documented answer even under a `parts()` that sorts by label or a
    /// `max_inflation` that answers for `parts()[0]`, so it cannot separate
    /// either wrong rule from the right one. It also pins
    /// [`max_inflation`](Self::max_inflation), whose answer is the largest
    /// part's and **not** `parts()[0]`'s.
    ///
    /// Both properties are asserted at run time inside the example, off the
    /// declared fixture and before anything is placed, so an edit that quietly
    /// restores either coincidence fails there rather than leaving every
    /// assertion below passing while separating nothing.
    ///
    /// What the example does **not** separate: a sort by label from a sort by
    /// size. Both die on it — each differs from the declared order — but it is
    /// not built to say which one happened.
    ///
    /// ```
    /// use auga_core::hull::{
    ///     GeometryProvenance, Hull, HullError, HullPart, InflationPolicy, Primitive,
    ///     SphereShape,
    /// };
    /// use auga_core::{Body, BodyId, Pose, PoseSample, PositiveFinite, Rotation, World};
    ///
    /// # fn main() -> Result<(), Box<dyn core::error::Error>> {
    /// let body = BodyId::new(1);
    /// let ball = |label: &str, radius: f64| -> Result<HullPart, HullError> {
    ///     HullPart::new(
    ///         label,
    ///         Primitive::Sphere(SphereShape::new(radius)?),
    ///         [0.0; 3],
    ///         Rotation::identity(),
    ///         GeometryProvenance::Assumed,
    ///     )
    /// };
    /// // Spheres at zero offset, so each part's reach is its radius. Neither
    /// // alphabetical (`chassis` < `mast` < `wheel`) nor its reverse, and the
    /// // biggest part — the chassis — is declared *second*.
    /// let declared = [("mast", 0.10), ("chassis", 0.30), ("wheel", 0.05)];
    ///
    /// // Non-vacuity, asserted rather than remembered, and read off the
    /// // fixture alone — nothing here calls the code under test, so a defect
    /// // in it can never be what trips these.
    /// let names: Vec<&str> = declared.iter().map(|(label, _)| *label).collect();
    /// let mut order = names.clone();
    /// order.sort_unstable();
    /// assert_ne!(
    ///     order, names,
    ///     "the declared order must not be alphabetical, or a sort by label is invisible"
    /// );
    /// order.reverse();
    /// assert_ne!(order, names, "…nor reverse-alphabetical, for the same reason");
    /// let radii: Vec<f64> = declared.iter().map(|(_, radius)| *radius).collect();
    /// let largest = (0..radii.len())
    ///     .max_by(|i, j| radii[*i].total_cmp(&radii[*j]))
    ///     .expect("non-empty");
    /// assert_eq!(
    ///     largest, 1,
    ///     "the largest part must be declared neither first nor last, or \
    ///      `max_inflation` cannot be told from `parts()[0]`: radii {radii:?}"
    /// );
    ///
    /// let hull = Hull::new(
    ///     body,
    ///     "demo",
    ///     declared
    ///         .iter()
    ///         .map(|(label, radius)| ball(label, *radius))
    ///         .collect::<Result<Vec<_>, _>>()?,
    ///     InflationPolicy::new(0.0, 0.0, 1.0)?,
    /// )?;
    /// let placed = hull.place_with(&PoseSample {
    ///     pose: Pose::<Body, World>::from_parts(body, (), [0.0; 3], Rotation::identity()).expect("finite pose"),
    ///     sigma_t: PositiveFinite::new(0.01)?,
    ///     sigma_r: PositiveFinite::new(0.02)?,
    ///     interpolated: true,
    /// })?;
    ///
    /// let labels: Vec<&str> = placed.parts().iter().map(|p| p.label()).collect();
    /// assert_eq!(labels, names);
    ///
    /// // inflation = 1·(0.01 + 0.02·reach), and reach = radius here.
    /// assert!((placed.parts()[0].inflation() - 0.012).abs() < 1e-15);
    /// assert!((placed.parts()[1].inflation() - 0.016).abs() < 1e-15);
    /// assert!((placed.parts()[2].inflation() - 0.011).abs() < 1e-15);
    /// // The largest is the chassis' — the second part, not the first.
    /// assert!((placed.max_inflation() - 0.016).abs() < 1e-15);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn parts(&self) -> &[PlacedPart] {
        &self.parts
    }

    /// The translational 1-σ the pose seam reported at the placement instant,
    /// metres — the σ the inflation was computed from, kept so a consumer
    /// never has to re-derive (or guess) it.
    #[must_use]
    pub const fn sigma_t(&self) -> f64 {
        self.sigma_t
    }

    /// The rotational 1-σ the pose seam reported at the placement instant,
    /// radians.
    #[must_use]
    pub const fn sigma_r(&self) -> f64 {
        self.sigma_r
    }

    /// The largest dilation applied to any part, metres.
    ///
    /// A fold over every part, **not** `parts()[0].inflation()`: the largest
    /// part need not be the first one declared. The example on
    /// [`parts`](Self::parts) is built so that the two differ.
    #[must_use]
    pub fn max_inflation(&self) -> f64 {
        self.parts
            .iter()
            .map(PlacedPart::inflation)
            .fold(0.0_f64, f64::max)
    }

    /// Whether the world point `p` lies inside the hull — the union of its
    /// inflated parts.
    #[must_use]
    pub fn contains(&self, p: [f64; 3]) -> bool {
        self.parts.iter().any(|part| part.contains(p))
    }

    /// The axis-aligned bound of the whole placed hull, in `f64` metres.
    #[must_use]
    pub fn bounds_f64(&self) -> ([f64; 3], [f64; 3]) {
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        for part in &self.parts {
            let (pmin, pmax) = part.bounds_f64();
            for axis in 0..3 {
                min[axis] = min[axis].min(pmin[axis]);
                max[axis] = max[axis].max(pmax[axis]);
            }
        }
        (min, max)
    }

    /// The axis-aligned bound as an [`Aabb`], rounded **outward** into `f32`.
    ///
    /// [`Aabb`] is `f32`; a plain `as f32` cast rounds to nearest, which for
    /// roughly half of all values would move a face *inward* by up to one
    /// `f32` ulp and shave a sliver off the hull. Under-exclusion cannot be
    /// recovered later, so each face is nudged to the
    /// neighbouring `f32` when the cast landed on the wrong side
    /// (`f32::next_down` for a minimum, `f32::next_up` for a maximum). The
    /// result is at most one ulp larger than the `f64` box and never smaller.
    ///
    /// # Errors
    ///
    /// [`HullError::Bounds`] if the bound is not representable — e.g. a hull
    /// so large or so far from the origin that a face overflows `f32`. It is
    /// refused, never clipped.
    pub fn aabb(&self) -> Result<Aabb, HullError> {
        let (min, max) = self.bounds_f64();
        let mut lo = [0.0_f32; 3];
        let mut hi = [0.0_f32; 3];
        for axis in 0..3 {
            lo[axis] = round_down(min[axis]);
            hi[axis] = round_up(max[axis]);
        }
        Ok(Aabb::new(lo, hi)?)
    }
}

/// `x` narrowed to `f32`, never rounding upward (`≤ x`).
fn round_down(x: f64) -> f32 {
    let v = x as f32;
    if f64::from(v) > x { v.next_down() } else { v }
}

/// `x` narrowed to `f32`, never rounding downward (`≥ x`).
fn round_up(x: f64) -> f32 {
    let v = x as f32;
    if f64::from(v) < x { v.next_up() } else { v }
}

#[cfg(test)]
mod tests {
    use super::{round_down, round_up};

    #[test]
    fn narrowing_rounds_outward() {
        // A value that is not exactly representable in f32 and whose
        // nearest-f32 lies above it: rounding down must step back.
        let x = 0.1_f64;
        assert!(f64::from(round_down(x)) <= x);
        assert!(f64::from(round_up(x)) >= x);
        // Exactly representable values are untouched.
        assert_eq!(round_down(0.5), 0.5_f32);
        assert_eq!(round_up(0.5), 0.5_f32);
        // Sweep a range of scales; the invariant must never break.
        for i in -1000..1000 {
            let v = f64::from(i) * 0.0173_f64;
            assert!(f64::from(round_down(v)) <= v, "round_down({v})");
            assert!(f64::from(round_up(v)) >= v, "round_up({v})");
        }
    }

    #[test]
    fn out_of_range_does_not_silently_clamp() {
        // Beyond f32 range the cast saturates to infinity, which `Aabb::new`
        // rejects — the point is that it must NOT come back finite.
        assert!(round_up(1.0e40).is_infinite());
        assert!(round_down(-1.0e40).is_infinite());
    }

    #[test]
    fn placed_hull_preserves_its_label() {
        let placed = super::PlacedHull::new(
            crate::BodyId::new(1),
            std::sync::Arc::from("SyntheticBody"),
            vec![],
            0.0,
            0.0,
        );
        assert_eq!(placed.label(), "SyntheticBody");
    }
}
