//! Typed rigid-body transforms.
//!
//! [`Pose<From, To>`] is the hybrid design: the frame *kind* is static (a
//! zero-sized [`Frame`] marker in the type), the frame *instance* is a
//! runtime [`FrameInstance`] field checked on composition. A bare nalgebra
//! `Isometry3` never crosses this API — translations are `[f64; 3]` metres
//! and rotations are the tagged [`Rotation`] wrapper.

use core::marker::PhantomData;

use nalgebra::{Isometry3, Point3, Quaternion, Translation3, Unit, UnitQuaternion, Vector3};

use crate::error::{Error, Result};
use crate::frame::{Frame, FrameInstance};

/// A 3-D rotation, tagged so that no bare nalgebra type crosses the public
/// API. Internally a unit quaternion over `f64`; angles are
/// radians (SI).
///
/// ```
/// use auga_core::Rotation;
/// let r = Rotation::from_axis_angle([0.0, 0.0, 1.0], core::f64::consts::FRAC_PI_2)?;
/// let [w, x, y, z] = r.quaternion();
/// assert!((w - core::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);
/// assert!((r.angle() - core::f64::consts::FRAC_PI_2).abs() < 1e-12);
/// assert!((r.inverse().angle() - core::f64::consts::FRAC_PI_2).abs() < 1e-12);
/// let _ = (x, y, z);
/// # Ok::<(), auga_core::Error>(())
/// ```
///
/// The derived `PartialEq` compares quaternion *representations*, not
/// rotations: `q` and `−q` encode the same rotation but compare unequal.
/// Compare via [`Rotation::angle`] of the relative rotation when rotation
/// equality (up to tolerance) is meant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rotation(UnitQuaternion<f64>);

impl Rotation {
    /// The identity rotation.
    #[must_use]
    pub fn identity() -> Self {
        Self(UnitQuaternion::identity())
    }

    /// Builds a rotation from quaternion components in `(w, x, y, z)` order,
    /// normalising them. Reconstructing a rotation from
    /// [`quaternion`](Self::quaternion) preserves the represented rotation,
    /// but is not bit-exact: normalisation may change the component values by
    /// a few floating-point bits. Compare rotations geometrically when
    /// equality up to tolerance is intended.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidRotation`] if the components are non-finite, their
    /// norm is (near) zero, or their squared norm overflows `f64` — such
    /// input carries no orientation and normalising it would fabricate one.
    pub fn from_quaternion(w: f64, x: f64, y: f64, z: f64) -> Result<Self> {
        // Explicit guard: `Unit::try_new` rejects NaN (NaN norm fails the
        // comparison) but would accept ±inf (inf norm > eps) and then
        // normalise inf/inf into NaN — a fabricated orientation.
        if !(w.is_finite() && x.is_finite() && y.is_finite() && z.is_finite()) {
            return Err(Error::InvalidRotation(
                "quaternion components are not finite",
            ));
        }
        let q = Quaternion::new(w, x, y, z);
        // `Unit::try_new` divides by the square root of the squared norm;
        // when that overflows to inf (components near `f64::MAX`) it would
        // return the zero quaternion as a "unit" rotation.
        if !q.norm_squared().is_finite() {
            return Err(Error::InvalidRotation(
                "quaternion components' squared norm overflows",
            ));
        }
        Unit::try_new(q, 1e-9)
            .map(Self)
            .ok_or(Error::InvalidRotation(
                "quaternion components have (near) zero or non-finite norm",
            ))
    }

    /// Builds a rotation of `angle` radians about `axis` (metres-scale
    /// direction vector; it is normalised, only its direction matters).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidRotation`] if `axis` is non-finite, (near) zero, or
    /// its squared norm overflows `f64`.
    pub fn from_axis_angle(axis: [f64; 3], angle: f64) -> Result<Self> {
        if !angle.is_finite() {
            return Err(Error::InvalidRotation("angle is not finite"));
        }
        // Explicit guard: see `from_quaternion` — ±inf components would pass
        // `Unit::try_new` and normalise into NaN.
        let [ax, ay, az] = axis;
        if !(ax.is_finite() && ay.is_finite() && az.is_finite()) {
            return Err(Error::InvalidRotation("axis components are not finite"));
        }
        let axis = Vector3::from(axis);
        // See `from_quaternion`: an overflowing squared norm would normalise
        // the axis to zero.
        if !axis.norm_squared().is_finite() {
            return Err(Error::InvalidRotation("axis squared norm overflows"));
        }
        let axis = Unit::try_new(axis, 1e-9)
            .ok_or(Error::InvalidRotation("axis is (near) zero or non-finite"))?;
        Ok(Self(UnitQuaternion::from_axis_angle(&axis, angle)))
    }

    /// Quaternion components in `(w, x, y, z)` order. Unit norm.
    #[must_use]
    pub fn quaternion(&self) -> [f64; 4] {
        let q = self.0.quaternion();
        [q.w, q.i, q.j, q.k]
    }

    /// The rotation angle in radians, in `[0, π]`.
    #[must_use]
    pub fn angle(&self) -> f64 {
        self.0.angle()
    }

    /// The inverse rotation.
    #[must_use]
    pub fn inverse(&self) -> Self {
        Self(self.0.inverse())
    }

    /// Composes two rotations: apply `self` first, then `next` — the same
    /// left-to-right reading as [`Pose::then`], and the same algebra
    /// (`next ∘ self`).
    ///
    /// Composition happens on the stored unit quaternions, so it never
    /// round-trips through the four `f64` components of
    /// [`quaternion`](Self::quaternion) and cannot pick up the
    /// re-normalisation drift that reconstructing a rotation from them would.
    ///
    /// ```
    /// use auga_core::Rotation;
    /// use core::f64::consts::{FRAC_PI_2, PI};
    ///
    /// let quarter = Rotation::from_axis_angle([0.0, 0.0, 1.0], FRAC_PI_2)?;
    /// let half = quarter.then(&quarter);
    /// assert!((half.angle() - PI).abs() < 1e-12);
    ///
    /// // Order matters. Rx(90°) sends +z to −y; Rz(90°) then sends −y to +x.
    /// let about_x = Rotation::from_axis_angle([1.0, 0.0, 0.0], FRAC_PI_2)?;
    /// let xz = about_x.then(&quarter).rotate_vector([0.0, 0.0, 1.0]);
    /// let zx = quarter.then(&about_x).rotate_vector([0.0, 0.0, 1.0]);
    /// assert!((xz[0] - 1.0).abs() < 1e-12 && xz[1].abs() < 1e-12);
    /// assert!(zx[0].abs() < 1e-12 && (zx[1] + 1.0).abs() < 1e-12);
    /// # Ok::<(), auga_core::Error>(())
    /// ```
    #[must_use]
    pub fn then(&self, next: &Self) -> Self {
        Self(next.0 * self.0)
    }

    /// Rotates a vector (metres).
    #[must_use]
    pub fn rotate_vector(&self, v: [f64; 3]) -> [f64; 3] {
        (self.0 * Vector3::from(v)).into()
    }

    pub(crate) fn as_unit_quaternion(&self) -> &UnitQuaternion<f64> {
        &self.0
    }

    /// Wraps an already-unit quaternion (e.g. a SLERP result) without the
    /// finiteness/normalisation dance of [`from_quaternion`](Self::from_quaternion).
    /// Crate-internal: the caller guarantees the input is a genuine unit
    /// quaternion.
    pub(crate) fn from_unit_quaternion(q: UnitQuaternion<f64>) -> Self {
        Self(q)
    }
}

impl Default for Rotation {
    fn default() -> Self {
        Self::identity()
    }
}

/// A rigid transform that maps coordinates expressed in frame `From` into
/// frame `To`, tagged with the runtime [`FrameInstance`] of both endpoints.
///
/// Mixing frame *kinds* is a compile error; mixing frame *instances* (two
/// different bodies, say) is a runtime [`Error::FrameInstanceMismatch`] from
/// [`Pose::then`]. SI units: metres, radians. Right-handed.
///
/// Composition and inversion:
///
/// ```
/// use auga_core::{Body, BodyId, Pose, Rotation, Sensor, SourceId, World};
///
/// let rover = BodyId::new(7);
/// let cam = SourceId::new(2);
///
/// // Sensor→Body (a calibrated mount), Body→World (a tracked pose).
/// let body_from_sensor =
///     Pose::<Sensor, Body>::from_parts(cam, rover, [0.1, 0.0, 0.3], Rotation::identity()).expect("finite pose");
/// let world_from_body =
///     Pose::<Body, World>::from_parts(rover, (), [1.0, 2.0, 0.0], Rotation::identity()).expect("finite pose");
///
/// // Kinds line up (Body meets Body) and instances match (both `rover`):
/// let world_from_sensor = body_from_sensor.then(&world_from_body)?;
/// assert_eq!(world_from_sensor.translation(), [1.1, 2.0, 0.3]);
/// assert_eq!(world_from_sensor.transform_point([0.0, 0.0, 0.0]), [1.1, 2.0, 0.3]);
///
/// // Inversion swaps the endpoints, type and instance alike:
/// let sensor_from_world: Pose<World, Sensor> = world_from_sensor.inverse();
/// # let _ = sensor_from_world;
/// # Ok::<(), auga_core::Error>(())
/// ```
///
/// Pose composition requires matching intermediate frame kinds.
///
/// ```compile_fail,E0308
/// use auga_core::{Body, BodyId, Map, Pose, Sensor, SourceId, World};
///
/// let world_from_body = Pose::<Body, World>::identity(BodyId::new(1), ());
/// let sensor_from_map = Pose::<Map, Sensor>::identity((), SourceId::new(2));
/// // `then` requires the middle kinds to agree: World != Map.
/// let _ = world_from_body.then(&sensor_from_map);
/// ```
///
/// Likewise a pose cannot be used *as* another kind:
///
/// ```compile_fail,E0308
/// use auga_core::{Body, BodyId, Map, Pose, World};
///
/// fn takes_map_pose(_: Pose<Map, World>) {}
/// takes_map_pose(Pose::<Body, World>::identity(BodyId::new(1), ()));
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Pose<From: Frame, To: Frame> {
    iso: Isometry3<f64>,
    from: FrameInstance,
    to: FrameInstance,
    _frames: PhantomData<(From, To)>,
}

/// Why a pose could not be constructed from its components.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum PoseBuildError {
    /// The first non-finite translation component, in x/y/z order.
    #[error("non-finite pose translation on axis {axis}")]
    NonFiniteTranslation {
        /// Zero-based axis: 0 is x, 1 is y, 2 is z.
        axis: u8,
    },
}

impl<A: Frame, B: Frame> Pose<A, B> {
    /// The identity transform between the given frame instances.
    ///
    /// Instances are typed per frame kind — an id for [`Body`](crate::Body)
    /// and [`Sensor`](crate::Sensor), `()` for the singleton
    /// [`World`](crate::World) and [`Map`](crate::Map) — so a construction
    /// with the wrong instance kind does not compile.
    #[must_use]
    pub fn identity(from: A::Instance, to: B::Instance) -> Self {
        // Zero translation is finite by construction.
        Self::from_finite_parts(from, to, [0.0; 3], Rotation::identity())
    }

    /// Builds a pose from a translation (metres) and a [`Rotation`]: a point
    /// `p` in `A` maps to `rotation · p + translation` in `B`.
    ///
    /// # Errors
    ///
    /// [`PoseBuildError::NonFiniteTranslation`] names the first non-finite
    /// translation component (x, then y, then z).
    pub fn from_parts(
        from: A::Instance,
        to: B::Instance,
        translation: [f64; 3],
        rotation: Rotation,
    ) -> core::result::Result<Self, PoseBuildError> {
        for (axis, value) in (0_u8..3).zip(translation) {
            if !value.is_finite() {
                return Err(PoseBuildError::NonFiniteTranslation { axis });
            }
        }
        Ok(Self::from_finite_parts(from, to, translation, rotation))
    }

    /// Internal construction after translation finiteness is established.
    fn from_finite_parts(
        from: A::Instance,
        to: B::Instance,
        translation: [f64; 3],
        rotation: Rotation,
    ) -> Self {
        Self {
            iso: Isometry3::from_parts(
                Translation3::from(translation),
                *rotation.as_unit_quaternion(),
            ),
            from: A::instance(from),
            to: B::instance(to),
            _frames: PhantomData,
        }
    }

    /// The runtime instance of the `From` endpoint.
    #[must_use]
    pub fn from_instance(&self) -> FrameInstance {
        self.from
    }

    /// The runtime instance of the `To` endpoint.
    #[must_use]
    pub fn to_instance(&self) -> FrameInstance {
        self.to
    }

    /// The translation component in metres.
    #[must_use]
    pub fn translation(&self) -> [f64; 3] {
        self.iso.translation.vector.into()
    }

    /// The rotation component.
    #[must_use]
    pub fn rotation(&self) -> Rotation {
        Rotation(self.iso.rotation)
    }

    /// Maps a point expressed in `A` (metres) into `B`.
    #[must_use]
    pub fn transform_point(&self, point: [f64; 3]) -> [f64; 3] {
        self.iso.transform_point(&Point3::from(point)).coords.into()
    }

    /// Rotates a direction vector expressed in `A` into `B` (no
    /// translation).
    #[must_use]
    pub fn transform_vector(&self, vector: [f64; 3]) -> [f64; 3] {
        self.iso.transform_vector(&Vector3::from(vector)).into()
    }

    /// Composes `self` (`A`→`B`) with `next` (`B`→`C`) into `A`→`C`.
    ///
    /// The shared kind `B` is enforced at compile time; the shared *instance*
    /// is checked here.
    ///
    /// # Errors
    ///
    /// [`Error::FrameInstanceMismatch`] when the `B` endpoints refer to
    /// different instances (e.g. two different tracked bodies), or
    /// [`Error::NonFiniteComposition`] when finite translations overflow
    /// during composition.
    pub fn then<C: Frame>(&self, next: &Pose<B, C>) -> Result<Pose<A, C>> {
        if self.to != next.from {
            return Err(Error::FrameInstanceMismatch {
                expected: self.to,
                found: next.from,
            });
        }
        let iso = next.iso * self.iso;
        if !iso
            .translation
            .vector
            .iter()
            .all(|component| component.is_finite())
        {
            return Err(Error::NonFiniteComposition);
        }
        Ok(Pose {
            iso,
            from: self.from,
            to: next.to,
            _frames: PhantomData,
        })
    }

    /// The inverse transform, `B`→`A`; endpoints (type and instance) swap.
    #[must_use]
    pub fn inverse(&self) -> Pose<B, A> {
        Pose {
            iso: self.iso.inverse(),
            from: self.to,
            to: self.from,
            _frames: PhantomData,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quaternion_rejects_each_non_finite_component_as_such() {
        let inf = f64::INFINITY;
        for [w, x, y, z] in [
            [inf, 1.0, 0.0, 0.0],
            [1.0, inf, 0.0, 0.0],
            [1.0, 0.0, inf, 0.0],
            [1.0, 0.0, 0.0, inf],
        ] {
            match Rotation::from_quaternion(w, x, y, z) {
                Err(Error::InvalidRotation(reason)) => {
                    assert_eq!(reason, "quaternion components are not finite");
                }
                result => panic!("expected a non-finite component error, got {result:?}"),
            }
        }
    }

    #[test]
    fn axis_rejects_each_non_finite_component_as_such() {
        let inf = f64::INFINITY;
        for axis in [[inf, 1.0, 0.0], [1.0, inf, 0.0], [1.0, 0.0, inf]] {
            match Rotation::from_axis_angle(axis, 1.0) {
                Err(Error::InvalidRotation(reason)) => {
                    assert_eq!(reason, "axis components are not finite");
                }
                result => panic!("expected a non-finite component error, got {result:?}"),
            }
        }
    }
}
