//! Box, cylinder, capsule and sphere hulls support validated construction,
//! outward-rounded inflation, containment and exact support functions.
//!
//! **Local frame convention, stated once.** Every primitive is centred on its
//! own origin, and every primitive with an axis (cylinder, capsule) has that
//! axis along its local **+Z**. Orientation in the body frame is expressed by
//! the part's rotation ([`HullPart::offset_rotation`](super::HullPart)), never
//! by a per-shape axis field — one convention, no second way to say the same
//! thing.

use super::HullError;

/// Euclidean norm of a 3-vector without overflowing while squaring finite
/// components.
fn norm(v: [f64; 3]) -> f64 {
    let squared_norm = v.iter().map(|c| c * c).sum::<f64>();
    if squared_norm.is_normal()
        || squared_norm.is_nan()
        || (squared_norm.is_infinite() && v.iter().any(|c| !c.is_finite()))
        || (squared_norm == 0.0 && v.iter().all(|c| *c == 0.0))
    {
        return squared_norm.sqrt();
    }

    // Preserve ordinary rounding; scale only for underflow or overflow.
    let scale = v.iter().map(|c| c.abs()).fold(0.0, f64::max);
    let scaled_sum = v.iter().map(|c| (c / scale) * (c / scale)).sum::<f64>();
    scale * scaled_sum.sqrt()
}

/// Validates one non-negative, finite dimension.
fn dimension(what: &'static str, value: f64) -> Result<f64, HullError> {
    if !(value.is_finite() && value >= 0.0) {
        return Err(HullError::InvalidDimension {
            what,
            value: value.to_string(),
        });
    }
    Ok(value)
}

/// A box centred on its own origin, given by its half-extents (metres).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoxShape {
    half_extents: [f64; 3],
}

impl BoxShape {
    /// A box from its three half-extents.
    ///
    /// # Errors
    ///
    /// [`HullError::InvalidDimension`] if any half-extent is not finite and
    /// non-negative.
    pub fn new(half_extents: [f64; 3]) -> Result<Self, HullError> {
        let names = ["half_extents.x", "half_extents.y", "half_extents.z"];
        for (what, value) in names.into_iter().zip(half_extents) {
            dimension(what, value)?;
        }
        Ok(Self { half_extents })
    }

    /// The half-extents, metres.
    #[must_use]
    pub const fn half_extents(&self) -> [f64; 3] {
        self.half_extents
    }
}

/// A right circular cylinder centred on its own origin, axis along local +Z.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CylinderShape {
    radius: f64,
    half_height: f64,
}

impl CylinderShape {
    /// A cylinder from its radius and half-height (metres).
    ///
    /// # Errors
    ///
    /// [`HullError::InvalidDimension`] if either is not finite and
    /// non-negative.
    pub fn new(radius: f64, half_height: f64) -> Result<Self, HullError> {
        Ok(Self {
            radius: dimension("radius", radius)?,
            half_height: dimension("half_height", half_height)?,
        })
    }

    /// The radius, metres.
    #[must_use]
    pub const fn radius(&self) -> f64 {
        self.radius
    }

    /// Half the axial length, metres.
    #[must_use]
    pub const fn half_height(&self) -> f64 {
        self.half_height
    }
}

/// A capsule: the set of points within `radius` of the segment
/// `[0, 0, ±half_height]` in its local frame — a cylinder with hemispherical
/// caps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapsuleShape {
    radius: f64,
    half_height: f64,
}

impl CapsuleShape {
    /// A capsule from its radius and the half-length of its **segment**
    /// (metres). Total axial extent is `2·(half_height + radius)`.
    ///
    /// # Errors
    ///
    /// [`HullError::InvalidDimension`] if either is not finite and
    /// non-negative.
    pub fn new(radius: f64, half_height: f64) -> Result<Self, HullError> {
        Ok(Self {
            radius: dimension("radius", radius)?,
            half_height: dimension("half_height", half_height)?,
        })
    }

    /// The radius, metres.
    #[must_use]
    pub const fn radius(&self) -> f64 {
        self.radius
    }

    /// Half the segment length, metres (not the total extent).
    #[must_use]
    pub const fn half_height(&self) -> f64 {
        self.half_height
    }
}

/// A sphere centred on its own origin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SphereShape {
    radius: f64,
}

impl SphereShape {
    /// A sphere from its radius (metres).
    ///
    /// # Errors
    ///
    /// [`HullError::InvalidDimension`] if the radius is not finite and
    /// non-negative.
    pub fn new(radius: f64) -> Result<Self, HullError> {
        Ok(Self {
            radius: dimension("radius", radius)?,
        })
    }

    /// The radius, metres.
    #[must_use]
    pub const fn radius(&self) -> f64 {
        self.radius
    }
}

/// One hull primitive: the composable unit a hull is built from.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Primitive {
    /// An axis-aligned (in its local frame) box.
    Box(BoxShape),
    /// A cylinder with its axis along local +Z.
    Cylinder(CylinderShape),
    /// A capsule with its segment along local +Z.
    Capsule(CapsuleShape),
    /// A sphere.
    Sphere(SphereShape),
}

impl Primitive {
    /// The farthest any point of the primitive lies from its own origin,
    /// metres.
    ///
    /// Exact for all four shapes: `|h|` for a box, `√(r² + h²)` for a
    /// cylinder (a rim point of an end cap), `r + h` for a capsule (a pole of
    /// an end cap), `r` for a sphere.
    #[must_use]
    pub fn circumradius(&self) -> f64 {
        match self {
            Self::Box(b) => {
                let [x, y, z] = b.half_extents();
                norm([x, y, z])
            }
            Self::Cylinder(c) => {
                let (r, h) = (c.radius(), c.half_height());
                norm([r, 0.0, h])
            }
            Self::Capsule(c) => c.radius() + c.half_height(),
            Self::Sphere(s) => s.radius(),
        }
    }

    /// The primitive grown by `m` metres in every direction.
    ///
    /// **Never smaller than the Minkowski sum with a ball of radius `m`**,
    /// which is what dilating a solid by `m` means:
    ///
    /// - **sphere**, **capsule**: exactly the Minkowski sum (`r → r + m`; a
    ///   capsule is a segment dilated by `r`, so dilating again just adds to
    ///   `r` and the segment is unchanged);
    /// - **box**, **cylinder**: a strict superset — the true sum has rounded
    ///   edges and corners, and growing the flat extents keeps them square.
    ///   That is the over-approximating direction the hull contract asks for.
    ///
    /// # Errors
    ///
    /// [`HullError::InvalidDimension`] if `m` is negative or not finite, or
    /// if a grown dimension leaves the finite range.
    pub fn inflated(&self, m: f64) -> Result<Self, HullError> {
        dimension("inflation", m)?;
        match self {
            Self::Box(b) => {
                let [x, y, z] = b.half_extents();
                Ok(Self::Box(BoxShape::new([x + m, y + m, z + m])?))
            }
            Self::Cylinder(c) => Ok(Self::Cylinder(CylinderShape::new(
                c.radius() + m,
                c.half_height() + m,
            )?)),
            Self::Capsule(c) => Ok(Self::Capsule(CapsuleShape::new(
                c.radius() + m,
                c.half_height(),
            )?)),
            Self::Sphere(s) => Ok(Self::Sphere(SphereShape::new(s.radius() + m)?)),
        }
    }

    /// Whether `p` (in the primitive's own frame, metres) lies inside the
    /// closed solid. A non-finite coordinate is never inside.
    #[must_use]
    pub fn contains_local(&self, p: [f64; 3]) -> bool {
        if !p.iter().all(|c| c.is_finite()) {
            return false;
        }
        let [x, y, z] = p;
        match self {
            Self::Box(b) => {
                let [hx, hy, hz] = b.half_extents();
                x.abs() <= hx && y.abs() <= hy && z.abs() <= hz
            }
            Self::Cylinder(c) => norm([x, y, 0.0]) <= c.radius() && z.abs() <= c.half_height(),
            Self::Capsule(c) => {
                // Distance to the segment [0,0,-h] .. [0,0,+h].
                let dz = (z.abs() - c.half_height()).max(0.0);
                norm([x, y, dz]) <= c.radius()
            }
            Self::Sphere(s) => norm([x, y, z]) <= s.radius(),
        }
    }

    /// The primitive's support half-extent along a world axis, given that
    /// axis' row of the part→world rotation matrix.
    ///
    /// `row = [R[a][0], R[a][1], R[a][2]]` is the world axis `a` expressed in
    /// the primitive's local frame (rows of a rotation matrix are orthonormal
    /// too), so this returns `max over p in S of ⟨row, p⟩` — the exact
    /// half-width of the shape's shadow on that axis. The formula is the
    /// support function for **any** `row`, unit or not: every arm scales
    /// linearly with `row`'s length.
    ///
    /// | shape | half-width |
    /// |---|---|
    /// | box | `Σⱼ |rowⱼ|·hⱼ` |
    /// | cylinder | `√(row₀² + row₁²)·r + |row₂|·h` |
    /// | capsule | `|row₂|·h + |row|·r` |
    /// | sphere | `|row|·r` |
    ///
    /// Exact, not bounded: an axis-aligned box of a *rotated* cylinder is
    /// tight, so the outward rounding this module does elsewhere is the only
    /// slack in [`PlacedHull::aabb`](super::PlacedHull::aabb).
    #[must_use]
    pub fn extent_along(&self, row: [f64; 3]) -> f64 {
        let [rx, ry, rz] = row;
        match self {
            Self::Box(b) => {
                let [hx, hy, hz] = b.half_extents();
                rx.abs() * hx + ry.abs() * hy + rz.abs() * hz
            }
            Self::Cylinder(c) => norm([rx, ry, 0.0]) * c.radius() + rz.abs() * c.half_height(),
            Self::Capsule(c) => rz.abs() * c.half_height() + norm([rx, ry, rz]) * c.radius(),
            Self::Sphere(s) => norm([rx, ry, rz]) * s.radius(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{BoxShape, CapsuleShape, CylinderShape, Primitive, SphereShape};

    #[test]
    fn capsule_contains_points_by_full_radial_distance() {
        let capsule = Primitive::Capsule(CapsuleShape::new(1.0, 0.0).unwrap());
        assert!(capsule.contains_local([0.0, 0.8, 0.0]));
        assert!(!capsule.contains_local([0.0, 1.01, 0.0]));
    }

    #[test]
    fn large_finite_geometry_does_not_overflow_squared_distances() {
        let scale = 1.0e200;
        let sphere = Primitive::Sphere(SphereShape::new(scale).unwrap());
        assert!(sphere.contains_local([scale, 0.0, 0.0]));
        assert!(!sphere.contains_local([scale * 2.0, 0.0, 0.0]));

        let cylinder = Primitive::Cylinder(CylinderShape::new(scale, scale).unwrap());
        assert!(cylinder.contains_local([scale, 0.0, scale]));
        assert!(!cylinder.contains_local([scale * 2.0, 0.0, 0.0]));

        let capsule = Primitive::Capsule(CapsuleShape::new(scale, 0.0).unwrap());
        assert!(capsule.contains_local([scale, 0.0, 0.0]));

        let diagonal_box = Primitive::Box(BoxShape::new([scale; 3]).unwrap());
        assert!(diagonal_box.circumradius().is_finite());
        let diagonal_cylinder = Primitive::Cylinder(CylinderShape::new(scale, scale).unwrap());
        assert!(diagonal_cylinder.circumradius().is_finite());
    }

    #[test]
    fn tiny_sphere_does_not_include_diagonal_point_outside_radius() {
        let radius = 1.0e-200;
        let sphere = Primitive::Sphere(SphereShape::new(radius).unwrap());
        assert!(!sphere.contains_local([radius, radius, 0.0]));
        // Non-vacuity at the same scale: half the radius along an axis, and
        // a diagonal point at 0.7 · r · (1, 1, 0) (|p| ≈ 0.99 r), are inside.
        assert!(sphere.contains_local([radius / 2.0, 0.0, 0.0]));
        assert!(sphere.contains_local([0.7 * radius, 0.7 * radius, 0.0]));
    }
}
