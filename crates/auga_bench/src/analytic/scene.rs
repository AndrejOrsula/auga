//! Closed-form scene geometry used as benchmark truth.
//!
//! Scenes provide consistent signed distance, DEM height, normals, and
//! first-hit raycasts. Positive SDF is on the free side; rays use a near-
//! parallel guard. Implementations are deterministic functions of parameters.
use super::AnalyticError;

/// Closed-form SDF, DEM height, surface normal, and first-hit raycast.
///
/// Coordinates are right-handed `World` metres, Z-up. SDF is positive in
/// free space; heightfields have one top surface and upward free-side normals.
/// Raycast returns the smallest positive `t` for `origin + t·dir`, or `None`
/// on a miss or implementation guard. `dir` need not be unit length; for the
/// plane, the near-parallel test compares `|n·dir|` with `PARALLEL_EPS·|n|`.
pub trait AnalyticScene {
    /// Exact signed distance (metres) from `p` to the scene surface.
    fn sdf(&self, p: [f64; 3]) -> f64;

    /// Exact DEM height (metres) of the top surface over `(x, y)`.
    fn dem_height(&self, x: f64, y: f64) -> f64;

    /// The exact top-surface point over `(x, y)` and its unit free-side
    /// normal.
    fn surface_point_and_normal(&self, x: f64, y: f64) -> ([f64; 3], [f64; 3]);

    /// Smallest `t > 0` with `origin + t·dir` on the surface, else `None`.
    /// Near-parallel guards can return `None` for an intersection; see the
    /// implementation-specific guard behavior.
    fn raycast(&self, origin: [f64; 3], dir: [f64; 3]) -> Option<f64>;
}

const fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

const fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn norm(v: [f64; 3]) -> f64 {
    v[0].hypot(v[1]).hypot(v[2])
}

/// Rays closer to grazing than this (relative to slope magnitude) are
/// treated as parallel misses rather than divided into huge unstable `t`.
///
/// The plane guard compares `|n·dir|` against `PARALLEL_EPS · |n|` (the
/// slope magnitude): it is scaled by the surface slope, **not** by `|dir|`.
/// So the grazing cutoff is not invariant to the length of `dir` — a caller
/// passing a longer `dir` effectively relaxes the parallel test.
const PARALLEL_EPS: f64 = 1e-12;

/// Inclined plane heightfield `z = a·x + b·y + c`.
///
/// - DEM: `h(x, y) = a·x + b·y + c`.
/// - SDF: `(p_z - a·p_x - b·p_y - c) / sqrt(1 + a² + b²)`, positive above.
/// - Free-side normal: `(-a, -b, 1) / sqrt(1 + a² + b²)`.
/// - Ray: `t = (k - n·o)/(n·d)` for `|n·d| > PARALLEL_EPS·|n|`;
///   otherwise parallel.
///
/// Nonzero, unequal slopes and offset expose sign, x/y, scale, and x-shift
/// errors. A y-shift is exposed only when `b != 0`; this scene does not require
/// that condition. Use [`SphereOnPlane`] for curvature.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InclinedPlane {
    a: f64,
    b: f64,
    c: f64,
    /// `1 / √(1 + a² + b²)`, precomputed.
    inv_norm: f64,
}

impl InclinedPlane {
    /// A plane `z = a·x + b·y + c`.
    ///
    /// # Errors
    ///
    /// [`AnalyticError::Invalid`] on non-finite input;
    /// [`AnalyticError::Vacuous`] when `a = 0`, `a = b` or `c = 0` — those
    /// choices would make the scene blind to axis swaps, half-voxel shifts
    /// or sign flips, defeating its purpose as truth.
    pub fn new(a: f64, b: f64, c: f64) -> Result<Self, AnalyticError> {
        if !(a.is_finite() && b.is_finite() && c.is_finite()) {
            return Err(AnalyticError::Invalid(auga_core::InvalidValue::NonFinite));
        }
        if a == 0.0 {
            return Err(AnalyticError::Vacuous(
                "a = 0: no x-slope, a half-voxel x-shift would be invisible",
            ));
        }
        if a == b {
            return Err(AnalyticError::Vacuous(
                "a = b: an x/y axis swap would be invisible",
            ));
        }
        if c == 0.0 {
            return Err(AnalyticError::Vacuous(
                "c = 0: the plane passes through the origin; together with \
                 mirrored sampling a sign flip could go unseen",
            ));
        }
        let norm_squared = 1.0 + a * a + b * b;
        let inv_norm = if norm_squared.is_finite() {
            1.0 / norm_squared.sqrt()
        } else {
            let scale = a.abs().max(b.abs()).max(1.0);
            let scaled_norm =
                ((a / scale).powi(2) + (b / scale).powi(2) + (1.0 / scale).powi(2)).sqrt();
            (1.0 / scale) / scaled_norm
        };
        if !inv_norm.is_finite() || inv_norm == 0.0 {
            return Err(AnalyticError::Invalid(auga_core::InvalidValue::NonFinite));
        }
        Ok(Self { a, b, c, inv_norm })
    }

    /// The x-slope `a`.
    #[must_use]
    pub const fn slope_x(&self) -> f64 {
        self.a
    }

    /// The y-slope `b`.
    #[must_use]
    pub const fn slope_y(&self) -> f64 {
        self.b
    }

    /// The height offset `c`.
    #[must_use]
    pub const fn offset(&self) -> f64 {
        self.c
    }
}

impl AnalyticScene for InclinedPlane {
    fn sdf(&self, p: [f64; 3]) -> f64 {
        (p[2] - self.a * p[0] - self.b * p[1] - self.c) * self.inv_norm
    }

    fn dem_height(&self, x: f64, y: f64) -> f64 {
        self.a * x + self.b * y + self.c
    }

    fn surface_point_and_normal(&self, x: f64, y: f64) -> ([f64; 3], [f64; 3]) {
        let n = [
            -self.a * self.inv_norm,
            -self.b * self.inv_norm,
            self.inv_norm,
        ];
        ([x, y, self.dem_height(x, y)], n)
    }

    fn raycast(&self, origin: [f64; 3], dir: [f64; 3]) -> Option<f64> {
        // Preserve the original arithmetic for representable slopes; the
        // normalized fallback handles finite slopes whose norm overflows.
        let n = [-self.a, -self.b, 1.0];
        let denom = dot(n, dir);
        let slope_mag = (1.0 + self.a * self.a + self.b * self.b).sqrt();
        if slope_mag.is_finite() && denom.is_finite() {
            if denom.abs() <= PARALLEL_EPS * slope_mag {
                return None;
            }
            let t = (self.c - dot(n, origin)) / denom;
            return (t > 0.0 && t.is_finite()).then_some(t);
        }

        // Plane n·p = k with unit free-side normal n.
        let n = [
            -self.a * self.inv_norm,
            -self.b * self.inv_norm,
            self.inv_norm,
        ];
        let denom = dot(n, dir);
        if denom.abs() <= PARALLEL_EPS {
            return None;
        }
        let t = (self.c * self.inv_norm - dot(n, origin)) / denom;
        (t > 0.0 && t.is_finite()).then_some(t)
    }
}

/// A sphere resting tangent on a horizontal ground plane `z = z0`,
/// with an off-origin, off-diagonal centre.
///
/// Its centre is `(cx, cy, z0 + r)`. Tangency means the union's SDF is the
/// minimum of the plane and sphere SDFs except at the single contact point.
///
/// # Closed forms
///
/// - SDF: `min(p_z - z0, |p - centre| - r)`.
/// - DEM: `z0` outside the footprint; `z0 + r + sqrt(r² - ρ²)` inside
///   (`ρ` is horizontal distance; use the upper hemisphere).
/// - Normals: `(0, 0, 1)` on the plane; `(p - centre)/r` on the sphere.
/// - Ray hit: nearest positive plane or quadratic sphere root.
///
/// The off-diagonal centre exposes x/y swaps; curvature and compact interior
/// expose errors a plane cannot. Radius exposes metric scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SphereOnPlane {
    ground_z: f64,
    centre: [f64; 3],
    radius: f64,
}

impl SphereOnPlane {
    /// A sphere of radius `radius` tangent on the plane `z = ground_z`,
    /// centred horizontally at `(cx, cy)`.
    ///
    /// # Errors
    ///
    /// [`AnalyticError::Invalid`] on non-finite input or a non-positive
    /// radius, and for finite input the sphere cannot represent: `NonFinite`
    /// when the centre height `ground_z + radius` or `radius²` overflows,
    /// `NonPositive` when `radius²` underflows to zero (a radius below about
    /// `1.6e-162`); [`AnalyticError::Vacuous`] when `cx = cy` (an x/y axis
    /// swap would be invisible) or `ground_z = 0` with a centred sphere.
    pub fn new(ground_z: f64, cx: f64, cy: f64, radius: f64) -> Result<Self, AnalyticError> {
        if !(ground_z.is_finite() && cx.is_finite() && cy.is_finite() && radius.is_finite()) {
            return Err(AnalyticError::Invalid(auga_core::InvalidValue::NonFinite));
        }
        if radius <= 0.0 {
            return Err(AnalyticError::Invalid(auga_core::InvalidValue::NonPositive));
        }
        if cx == cy {
            return Err(AnalyticError::Vacuous(
                "cx = cy: the sphere sits on the x = y diagonal, an x/y \
                 axis swap would be invisible",
            ));
        }
        let centre_z = ground_z + radius;
        if !centre_z.is_finite() {
            return Err(AnalyticError::Invalid(auga_core::InvalidValue::NonFinite));
        }
        let radius_squared = radius * radius;
        if !radius_squared.is_finite() {
            return Err(AnalyticError::Invalid(auga_core::InvalidValue::NonFinite));
        }
        if radius_squared == 0.0 {
            return Err(AnalyticError::Invalid(auga_core::InvalidValue::NonPositive));
        }
        Ok(Self {
            ground_z,
            centre: [cx, cy, centre_z],
            radius,
        })
    }

    /// The ground-plane height `z0`.
    #[must_use]
    pub const fn ground_z(&self) -> f64 {
        self.ground_z
    }

    /// The sphere centre `(cx, cy, z0 + r)`.
    #[must_use]
    pub const fn centre(&self) -> [f64; 3] {
        self.centre
    }

    /// The sphere radius.
    #[must_use]
    pub const fn radius(&self) -> f64 {
        self.radius
    }

    /// Smallest positive `t` hitting the sphere alone, if any.
    fn raycast_sphere(&self, origin: [f64; 3], dir: [f64; 3]) -> Option<f64> {
        let oc = sub(origin, self.centre);
        let dir_length = norm(dir);
        if dir_length == 0.0 || !dir_length.is_finite() || !oc.iter().all(|v| v.is_finite()) {
            return None; // zero direction: no ray
        }
        let unit_dir = [
            dir[0] / dir_length,
            dir[1] / dir_length,
            dir[2] / dir_length,
        ];
        let projection = dot(oc, unit_dir);
        let closest = [
            oc[0] - projection * unit_dir[0],
            oc[1] - projection * unit_dir[1],
            oc[2] - projection * unit_dir[2],
        ];
        let perpendicular = norm(closest);
        if !projection.is_finite() || perpendicular > self.radius {
            return None;
        }
        let half_chord = (self.radius - perpendicular) * (self.radius + perpendicular);
        let half_chord = half_chord.sqrt();
        // Distances are measured along the normalized direction, then mapped
        // back to the caller's parameterization.
        let distance = if -projection - half_chord > 0.0 {
            -projection - half_chord
        } else {
            -projection + half_chord
        };
        let t = distance / dir_length;
        (distance > 0.0 && t > 0.0 && t.is_finite()).then_some(t)
    }

    /// Smallest positive `t` hitting the ground plane alone, if any.
    fn raycast_ground(&self, origin: [f64; 3], dir: [f64; 3]) -> Option<f64> {
        if dir[2].abs() <= PARALLEL_EPS {
            return None;
        }
        let t = (self.ground_z - origin[2]) / dir[2];
        (t > 0.0 && t.is_finite()).then_some(t)
    }
}

impl AnalyticScene for SphereOnPlane {
    fn sdf(&self, p: [f64; 3]) -> f64 {
        let ground = p[2] - self.ground_z;
        let d = sub(p, self.centre);
        let sphere = norm(d) - self.radius;
        ground.min(sphere)
    }

    fn dem_height(&self, x: f64, y: f64) -> f64 {
        let dx = x - self.centre[0];
        let dy = y - self.centre[1];
        let rho2 = dx * dx + dy * dy;
        let r2 = self.radius * self.radius;
        if rho2 < r2 {
            // Upper hemisphere: centre_z + √(r² − ρ²).
            self.centre[2] + (r2 - rho2).sqrt()
        } else {
            self.ground_z
        }
    }

    fn surface_point_and_normal(&self, x: f64, y: f64) -> ([f64; 3], [f64; 3]) {
        let z = self.dem_height(x, y);
        let p = [x, y, z];
        let dx = x - self.centre[0];
        let dy = y - self.centre[1];
        if dx * dx + dy * dy < self.radius * self.radius {
            let n = sub(p, self.centre);
            let inv = 1.0 / self.radius;
            (p, [n[0] * inv, n[1] * inv, n[2] * inv])
        } else {
            (p, [0.0, 0.0, 1.0])
        }
    }

    fn raycast(&self, origin: [f64; 3], dir: [f64; 3]) -> Option<f64> {
        match (
            self.raycast_ground(origin, dir),
            self.raycast_sphere(origin, dir),
        ) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(t), None) | (None, Some(t)) => Some(t),
            (None, None) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{AnalyticScene, InclinedPlane, SphereOnPlane};

    #[test]
    fn plane_normalization_remains_finite_for_large_finite_slopes() {
        let plane = InclinedPlane::new(f64::MAX, -f64::MAX, 1.0).unwrap();
        let (_, normal) = plane.surface_point_and_normal(0.0, 0.0);
        assert!(normal.iter().all(|component| component.is_finite()));
        let length = normal
            .iter()
            .map(|component| component * component)
            .sum::<f64>()
            .sqrt();
        assert!((length - 1.0).abs() < 1e-12);
    }

    #[test]
    fn sphere_rejects_overflowing_geometry() {
        assert!(SphereOnPlane::new(f64::MAX, 0.0, 1.0, f64::MAX).is_err());
        assert!(SphereOnPlane::new(0.0, 0.0, 1.0, f64::MAX).is_err());
        assert!(SphereOnPlane::new(0.0, 0.0, 1.0, f64::from_bits(1)).is_err());
    }

    #[test]
    fn sphere_raycast_handles_tiny_nonzero_ray_direction() {
        let sphere = SphereOnPlane::new(0.0, 1.0, 2.0, 1.0).unwrap();
        let hit = sphere.raycast([-1.0, 2.0, 1.0], [1.0e-200, 0.0, 0.0]);
        assert_eq!(hit, Some(1.0e200));
    }

    #[test]
    fn sphere_raycast_handles_large_finite_coordinate_delta() {
        let sphere = SphereOnPlane::new(0.0, 1.0, 2.0, 1.0).unwrap();
        let hit = sphere.raycast([-1.0e200, 2.0, 1.0], [1.0, 0.0, 0.0]);
        assert_eq!(hit, Some(1.0e200));
        let large_sphere = SphereOnPlane::new(0.0, 1.0, 2.0, 1.2e154).unwrap();
        let sdf = large_sphere.sdf([1.0, 2.0, 3.6e154]);
        assert!(sdf.is_finite());
        assert!((sdf - 1.2e154).abs() / 1.2e154 < 1e-15);
    }
}
