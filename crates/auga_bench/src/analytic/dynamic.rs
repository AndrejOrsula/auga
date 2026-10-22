//! Closed-form dynamic-exclusion trajectories.
//!
//! Pure pose paths and exact occupied-volume queries produce poses and
//! [`ExclusionVolume`]s that only remove input from static fusion. They do not
//! produce [`GeometryObs`](auga_core::GeometryObs) or terrain. Results depend
//! only on parameters and time.
use auga_core::{Aabb, Body, BodyId, ExclusionVolume, Pose, Rotation, Timestamp, World};

use super::AnalyticError;

/// A body circling at constant angular rate in a horizontal plane, with a
/// spherical hull.
///
/// Closed forms, with `θ(t) = phase + ω·t`:
///
/// - position: `centre + R·(cos θ, sin θ, 0)`;
/// - orientation: yaw `θ + π/2` about `+z` (heading along the velocity
///   vector for `ω > 0`);
/// - occupied volume at `t`: the ball of radius `hull_radius` at the
///   position — [`occupies`](Self::occupies) is the exact membership test;
///   [`occupied_aabb_at`](Self::occupied_aabb_at) computes its tight bounds
///   in `f64` before casting coordinates to `f32`, which can round either
///   inward or outward;
/// - swept bounds over `[from, until]`: the analytic bounding box of the arc
///   (extrema of cos/sin located analytically), computed in `f64`, then
///   cast to `f32` (which can round either inward or outward), and dilated by
///   the hull radius plus a caller-stated margin — see
///   [`exclusion_between`](Self::exclusion_between).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CircleTrajectory {
    body: BodyId,
    centre: [f64; 3],
    radius: f64,
    omega: f64,
    phase: f64,
    hull_radius: f64,
}

impl CircleTrajectory {
    /// A circular trajectory.
    ///
    /// `radius` is the path radius (metres, `>= 0`), `omega` the angular
    /// rate (rad/s), `phase` the angle at `t = 0` (rad), `hull_radius` the
    /// entity's bounding-sphere radius (metres, `> 0`).
    ///
    /// # Errors
    ///
    /// [`AnalyticError::Invalid`] on non-finite input, negative `radius`
    /// or non-positive `hull_radius`.
    pub fn new(
        body: BodyId,
        centre: [f64; 3],
        radius: f64,
        omega: f64,
        phase: f64,
        hull_radius: f64,
    ) -> Result<Self, AnalyticError> {
        let finite = centre.iter().all(|v| v.is_finite())
            && radius.is_finite()
            && omega.is_finite()
            && phase.is_finite()
            && hull_radius.is_finite();
        if !finite {
            return Err(AnalyticError::Invalid(auga_core::InvalidValue::NonFinite));
        }
        if radius < 0.0 || hull_radius <= 0.0 {
            return Err(AnalyticError::Invalid(auga_core::InvalidValue::NonPositive));
        }
        Ok(Self {
            body,
            centre,
            radius,
            omega,
            phase,
            hull_radius,
        })
    }

    /// The tracked body this trajectory belongs to.
    #[must_use]
    pub const fn body(&self) -> BodyId {
        self.body
    }

    /// The hull's bounding-sphere radius, metres.
    #[must_use]
    pub const fn hull_radius(&self) -> f64 {
        self.hull_radius
    }

    /// The path angle at `t`.
    fn theta(&self, t: Timestamp) -> f64 {
        self.phase + self.omega * t.as_secs_f64()
    }

    /// The body-origin position at `t` (closed form).
    #[must_use]
    pub fn position_at(&self, t: Timestamp) -> [f64; 3] {
        let theta = self.theta(t);
        [
            // Plain arithmetic, not `mul_add`, for the same reason
            // `auga_io/src/clock/fiducial.rs` gives: an FMA and its soft-float
            // fallback round differently, so a fused multiply-add would put
            // back exactly the host dependence the `libm` calls remove.
            self.centre[0] + self.radius * libm::cos(theta),
            self.centre[1] + self.radius * libm::sin(theta),
            self.centre[2],
        ]
    }

    /// The body pose at `t`: position on the circle, yaw along the path
    /// tangent.
    ///
    /// # Errors
    ///
    /// [`AnalyticError::Core`] if the computed yaw is non-finite;
    /// [`AnalyticError::Pose`] if the computed translation is non-finite
    /// (finite parameters can still overflow during evaluation).
    pub fn pose_at(&self, t: Timestamp) -> Result<Pose<Body, World>, AnalyticError> {
        let yaw = self.theta(t) + core::f64::consts::FRAC_PI_2;
        let rotation = Rotation::from_axis_angle([0.0, 0.0, 1.0], yaw)?;
        Ok(Pose::from_parts(
            self.body,
            (),
            self.position_at(t),
            rotation,
        )?)
    }

    /// Exact occupied-volume membership: is `p` inside the hull at `t`?
    #[must_use]
    pub fn occupies(&self, p: [f64; 3], t: Timestamp) -> bool {
        let c = self.position_at(t);
        let d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
        let distance_squared = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        let radius_squared = self.hull_radius * self.hull_radius;
        let ordinary_distance = distance_squared.is_normal()
            || (distance_squared == 0.0 && d.iter().all(|component| *component == 0.0));
        let ordinary_radius =
            radius_squared.is_normal() || (radius_squared == 0.0 && self.hull_radius == 0.0);
        if distance_squared.is_finite()
            && radius_squared.is_finite()
            && ordinary_distance
            && ordinary_radius
        {
            distance_squared <= radius_squared
        } else {
            d[0].hypot(d[1]).hypot(d[2]) <= self.hull_radius
        }
    }

    /// The axis-aligned bounds of the occupied ball at `t`, tight before
    /// conversion to the `f32` coordinates used by [`Aabb`]. That conversion
    /// can round either inward or outward.
    ///
    /// # Errors
    ///
    /// [`AnalyticError::Map`] if the resulting `f32` bounds are non-finite
    /// and [`Aabb::new`] rejects them.
    pub fn occupied_aabb_at(&self, t: Timestamp) -> Result<Aabb, AnalyticError> {
        let c = self.position_at(t);
        let r = self.hull_radius;
        Ok(Aabb::new(
            [(c[0] - r) as f32, (c[1] - r) as f32, (c[2] - r) as f32],
            [(c[0] + r) as f32, (c[1] + r) as f32, (c[2] + r) as f32],
        )?)
    }

    /// The time-indexed exclusion volume for `[from, until]`: the analytic
    /// bounding box of the swept arc, dilated by the hull radius plus
    /// `margin` (the pose/hull-uncertainty dilation, stated by the
    /// caller — even an exact trajectory must state it, here typically
    /// [`TRUTH_EPSILON`](super::TRUTH_EPSILON)). Bounds are computed in `f64`
    /// then converted to `f32`, which can round either inward or outward.
    ///
    /// # Errors
    ///
    /// [`AnalyticError::Invalid`] when `margin` is negative or non-finite,
    /// or `until < from`.
    pub fn exclusion_between(
        &self,
        from: Timestamp,
        until: Timestamp,
        margin: f64,
    ) -> Result<ExclusionVolume, AnalyticError> {
        if !margin.is_finite() {
            return Err(AnalyticError::Invalid(auga_core::InvalidValue::NonFinite));
        }
        if margin < 0.0 {
            return Err(AnalyticError::Invalid(auga_core::InvalidValue::NonPositive));
        }
        if until < from {
            // Real cause: a reversed interval (until < from), as the
            // `# Errors` doc states. `InvalidValue` has no dedicated
            // reversed-interval variant and adding one to the public
            // `#[non_exhaustive]` enum would ripple across crates, so we
            // reuse `LengthMismatch` as an honest-enough "bounds don't agree"
            // stand-in; the {0, 0} payload is a placeholder, not a length.
            return Err(AnalyticError::Invalid(
                auga_core::InvalidValue::LengthMismatch {
                    expected: 0,
                    found: 0,
                },
            ));
        }
        let (a, b) = {
            let ta = self.theta(from);
            let tb = self.theta(until);
            if ta <= tb { (ta, tb) } else { (tb, ta) }
        };
        let (cos_min, cos_max) = cos_bounds(a, b);
        let (sin_min, sin_max) = cos_bounds(
            a - core::f64::consts::FRAC_PI_2,
            b - core::f64::consts::FRAC_PI_2,
        );
        let dilate = self.hull_radius + margin;
        let min = [
            (self.centre[0] + self.radius * cos_min - dilate) as f32,
            (self.centre[1] + self.radius * sin_min - dilate) as f32,
            (self.centre[2] - dilate) as f32,
        ];
        let max = [
            (self.centre[0] + self.radius * cos_max + dilate) as f32,
            (self.centre[1] + self.radius * sin_max + dilate) as f32,
            (self.centre[2] + dilate) as f32,
        ];
        Ok(ExclusionVolume {
            volume: Aabb::new(min, max)?,
            from,
            until,
        })
    }
}

/// Exact `(min, max)` of `cos θ` over `θ ∈ [a, b]` (`a <= b`): interior
/// extrema exist exactly where a multiple of `2π` (max) or an odd multiple
/// of `π` (min) falls inside the interval; otherwise the endpoints bound.
fn cos_bounds(a: f64, b: f64) -> (f64, f64) {
    let tau = core::f64::consts::TAU;
    let end_min = libm::cos(a).min(libm::cos(b));
    let end_max = libm::cos(a).max(libm::cos(b));
    // Smallest multiple of 2π that is >= a.
    let first_peak = (a / tau).ceil() * tau;
    let max = if first_peak <= b { 1.0 } else { end_max };
    // Smallest odd multiple of π that is >= a.
    let pi = core::f64::consts::PI;
    let first_trough = ((a - pi) / tau).ceil() * tau + pi;
    let min = if first_trough <= b { -1.0 } else { end_min };
    (min, max)
}

#[cfg(test)]
mod tests {
    use super::{CircleTrajectory, cos_bounds};
    use auga_core::{BodyId, Timestamp};

    #[test]
    fn pose_at_refuses_translation_overflow_from_finite_parameters() {
        let trajectory = CircleTrajectory::new(
            BodyId::new(1),
            [f64::MAX, 0.0, 0.0],
            f64::MAX,
            0.0,
            0.0,
            1.0,
        )
        .expect("finite parameters");
        assert!(matches!(
            trajectory.pose_at(Timestamp::ORIGIN),
            Err(super::AnalyticError::Pose(
                auga_core::PoseBuildError::NonFiniteTranslation { axis: 0 }
            ))
        ));
    }

    #[test]
    fn cos_bounds_matches_dense_sampling() {
        let cases = [
            (0.0, 0.5),
            (-0.3, 0.3),
            (1.0, 4.0),
            (3.0, 3.2),
            (-7.0, -6.0),
            (0.0, 10.0),
            (2.0, 2.0),
        ];
        for (a, b) in cases {
            let (min, max) = cos_bounds(a, b);
            let mut smin = f64::INFINITY;
            let mut smax = f64::NEG_INFINITY;
            for i in 0..=10_000 {
                let t = a + (b - a) * f64::from(i) / 10_000.0;
                smin = smin.min(libm::cos(t));
                smax = smax.max(libm::cos(t));
            }
            assert!((min - smin).abs() < 1e-6, "[{a}, {b}] min {min} vs {smin}");
            assert!((max - smax).abs() < 1e-6, "[{a}, {b}] max {max} vs {smax}");
            assert!(min <= smin + 1e-12 && max >= smax - 1e-12, "bounds enclose");
        }
    }

    #[test]
    fn occupies_rejects_finite_points_outside_huge_hull_without_overflow() {
        let trajectory = CircleTrajectory::new(BodyId::new(1), [0.0; 3], 0.0, 0.0, 0.0, 1.0e199)
            .expect("finite trajectory");
        assert!(!trajectory.occupies([1.0e200, 0.0, 0.0], Timestamp::ORIGIN));
    }
}
