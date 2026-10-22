//! Dynamic-entity hulls: composable primitives rigidly attached to a tracked
//! body.
//!
//! A [`Hull`] is a *label plus a list of rigidly attached primitives* — box,
//! cylinder, capsule, sphere — declared in configuration
//! ([`crate::config::hull`]) and bound to one [`BodyId`]. It is placed in the
//! world by querying the pose seam at an instant
//! ([`Hull::place_at`] → [`PoseBuffer::at`]); nothing here stores a pose.
//!
//! # What this module is not
//!
//! A hull is **geometry attached to a tracked entity, and nothing else**.
//! Nothing in this module produces a height, a TSDF sample, a
//! [`GeometryObs`](crate::GeometryObs), a [`DemCell`](crate::DemCell) or free
//! space, and a hull sweep infers no deposition. The compile-fail doctests on
//! [`PlacedHull`] are the machine-checked half of that claim.
//!
//! # Over-approximation is the direction
//!
//! The design is asymmetric on purpose: over-exclusion loses coverage, which is
//! reportable; under-exclusion corrupts terrain, which is not. Every
//! approximation in this module therefore rounds *outward*:
//!
//! - inflation grows a primitive along every axis
//!   ([`Primitive::inflated`]) — for a capsule or a sphere that is the exact
//!   Minkowski sum with a ball, for a box or a cylinder a superset of it;
//! - the axis-aligned bound of a rotated primitive is its exact support
//!   function, then rounded *outward* when it is narrowed from `f64` to the
//!   `f32` of [`Aabb`](crate::map::Aabb) ([`PlacedHull::aabb`]);
//! - the pose-error term uses the worst-case sum `σ_t + σ_r·reach`, not the
//!   quadrature combination a covariance would use
//!   ([`InflationPolicy::inflation_for`]).

use std::sync::Arc;

use crate::error::Error;
use crate::frame::{Body, Frame, World};
use crate::id::BodyId;
use crate::map::MapError;
use crate::pose::{Pose, Rotation};
use crate::seam::pose::{PoseBuffer, PoseError, PoseSample};
use crate::time::Timestamp;

mod place;
mod primitive;

pub use place::{PlacedHull, PlacedPart};
pub use primitive::{BoxShape, CapsuleShape, CylinderShape, Primitive, SphereShape};

/// Why a hull could not be built or placed.
///
/// Every variant is a refusal, never a substituted default: a hull with a
/// nonsensical dimension, an empty hull, or a hull whose body has no pose at
/// the queried instant produces an error, not a smaller (or invented) volume.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum HullError {
    /// A dimension is not finite, or is negative. Zero is allowed — a
    /// zero-radius capsule is a segment, and inflation gives it volume — but
    /// a negative extent has no geometric meaning and is never clamped.
    #[error("hull dimension `{what}` must be finite and non-negative, got {value}")]
    InvalidDimension {
        /// Which dimension (`radius`, `half_extents.x`, …).
        what: &'static str,
        /// The offending value, rendered with `Display`.
        value: String,
    },

    /// An inflation parameter is out of contract. `k_sigma` below
    /// [`InflationPolicy::MIN_K_SIGMA`] is rejected rather than accepted:
    /// a hull that folds in less than one standard deviation of the reported
    /// pose error is optimistic, which the hull contract forbids.
    #[error("inflation parameter `{what}` is out of contract: {value}")]
    InvalidInflation {
        /// Which parameter (`margin_m`, `hull_error_m`, `k_sigma`).
        what: &'static str,
        /// The offending value, rendered with `Display`.
        value: String,
    },

    /// Placing a finite body pose and attachment produced a non-finite
    /// transformed center or rotation.
    #[error("hull placement produced non-finite `{what}`")]
    NonFinitePlacement {
        /// Which transformed quantity was non-finite (`center` or `rotation`).
        what: &'static str,
    },

    /// A hull was declared with no parts. An empty hull is not a small hull:
    /// it would silently exclude nothing at all.
    #[error("hull `{label}` has no parts")]
    Empty {
        /// The offending hull's label.
        label: String,
    },

    /// A provenance token outside the documented vocabulary
    /// ([`GeometryProvenance::parse`]). Guessing which one was meant would
    /// erase the reported-versus-measured distinction the label exists for.
    #[error(
        "unknown geometry provenance `{value}` (expected one of: published-spec, assumed, measured, cad)"
    )]
    UnknownProvenance {
        /// The offending token.
        value: String,
    },

    /// The configuration failed its own schema validation. Carries the
    /// rendered [`ConfigError`](crate::config::ConfigError) so this
    /// (ungated) error type does not depend on the `config` feature.
    #[error("invalid hull config: {0}")]
    Config(String),

    /// The pose seam had no answer for the hull's body at the queried
    /// instant. A hull is **never** placed on a stale or extrapolated-beyond-
    /// contract pose; the conservative gap-handling branch belongs
    /// to the dynamics policy, not here.
    #[error(transparent)]
    Pose(#[from] PoseError),

    /// The placed hull's axis-aligned bound could not be represented
    /// ([`Aabb`](crate::map::Aabb) is `f32`; a hull larger than the `f32`
    /// range is refused rather than silently clipped).
    #[error(transparent)]
    Bounds(#[from] MapError),

    /// A core error — in practice a frame-instance mismatch between the hull's
    /// body and the pose it was handed.
    #[error(transparent)]
    Core(#[from] Error),
}

/// Where a hull part's numbers came from — carried at runtime so a consumer
/// can tell a vendor-published figure from a measurement of the actual robot.
///
/// This distinction is load-bearing, not decorative: the provisional SyntheticBody
/// hull ([`crate::config::hull::SYNTHETIC_EXAMPLE_TOML`]) is built entirely
/// from [`PublishedSpec`](Self::PublishedSpec) and
/// [`Assumed`](Self::Assumed) parts, and nothing in `auga` may present such a
/// hull as a measurement of the physical rover.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GeometryProvenance {
    /// Taken from a published vendor specification. **Reported, not
    /// measured** — the specification describes the product, not this unit
    /// (the same reasoning applies to camera specifications).
    PublishedSpec,
    /// Present in no specification and not measured: a deliberately
    /// over-sized placeholder chosen so the hull over-approximates.
    Assumed,
    /// Measured on the physical unit, with the measurement recorded outside
    /// this type.
    Measured,
    /// Derived from a CAD model.
    Cad,
}

impl GeometryProvenance {
    /// The configuration token for this provenance.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PublishedSpec => "published-spec",
            Self::Assumed => "assumed",
            Self::Measured => "measured",
            Self::Cad => "cad",
        }
    }

    /// Whether the figure was measured on the physical object.
    ///
    /// [`Cad`](Self::Cad) is deliberately **not** included: a CAD model is
    /// design intent, not a measurement of the built object. It is its own
    /// category, and neither predicate here silently promotes it.
    #[must_use]
    pub const fn is_measured(self) -> bool {
        matches!(self, Self::Measured)
    }

    /// Whether the figure is provisional — reported by a specification or
    /// simply assumed, and so not established for this object at all.
    #[must_use]
    pub const fn is_provisional(self) -> bool {
        matches!(self, Self::PublishedSpec | Self::Assumed)
    }

    /// Parses a configuration token.
    ///
    /// # Errors
    ///
    /// [`HullError::UnknownProvenance`] for any token outside the
    /// vocabulary — there is no default, because the safe-looking default
    /// (`measured`) is exactly the dishonest one.
    pub fn parse(token: &str) -> Result<Self, HullError> {
        match token {
            "published-spec" => Ok(Self::PublishedSpec),
            "assumed" => Ok(Self::Assumed),
            "measured" => Ok(Self::Measured),
            "cad" => Ok(Self::Cad),
            other => Err(HullError::UnknownProvenance {
                value: other.to_string(),
            }),
        }
    }
}

/// How much a hull is dilated when it is placed.
///
/// The three terms are deliberately separate because they have different
/// provenance: `margin_m` is a deployment choice, `hull_error_m` is a claim
/// about how badly the primitives fit the real object, and `k_sigma`
/// multiplies the σ the pose seam **reports** at the queried instant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InflationPolicy {
    margin_m: f64,
    hull_error_m: f64,
    k_sigma: f64,
}

impl InflationPolicy {
    /// The smallest admissible `k_sigma`.
    ///
    /// One standard deviation is the floor, not a suggestion: `k_sigma = 0`
    /// would drop the reported pose error out of the hull entirely, which is
    /// under-exclusion, which cannot be recovered later. The
    /// documented deployment value is 3.
    pub const MIN_K_SIGMA: f64 = 1.0;

    /// A policy from its three terms, in metres, metres and (dimensionless)
    /// standard deviations.
    ///
    /// # Errors
    ///
    /// [`HullError::InvalidInflation`] if `margin_m` or `hull_error_m` is
    /// not finite and non-negative, or if `k_sigma` is not finite and at
    /// least [`MIN_K_SIGMA`](Self::MIN_K_SIGMA).
    pub fn new(margin_m: f64, hull_error_m: f64, k_sigma: f64) -> Result<Self, HullError> {
        check_non_negative_inflation("margin_m", margin_m)?;
        check_non_negative_inflation("hull_error_m", hull_error_m)?;
        if !(k_sigma.is_finite() && k_sigma >= Self::MIN_K_SIGMA) {
            return Err(HullError::InvalidInflation {
                what: "k_sigma",
                value: k_sigma.to_string(),
            });
        }
        Ok(Self {
            margin_m,
            hull_error_m,
            k_sigma,
        })
    }

    /// The configured fixed margin, metres.
    #[must_use]
    pub const fn margin_m(&self) -> f64 {
        self.margin_m
    }

    /// The declared hull-modelling error, metres.
    #[must_use]
    pub const fn hull_error_m(&self) -> f64 {
        self.hull_error_m
    }

    /// The σ coverage factor.
    #[must_use]
    pub const fn k_sigma(&self) -> f64 {
        self.k_sigma
    }

    /// The dilation applied to a part whose farthest point sits `reach`
    /// metres from the body origin, given the pose σ reported for that
    /// instant:
    ///
    /// ```text
    /// inflation = margin_m + hull_error_m + k_sigma · (σ_t + σ_r · reach)
    /// ```
    ///
    /// # Why `σ_t + σ_r·reach`
    ///
    /// Let the true body pose be `(t, R)` and the reported one `(t̂, R̂)`. A
    /// point `p` fixed in the body frame lands at `t + R·p` in truth and at
    /// `t̂ + R̂·p` as reported, so the placement error of that point is
    ///
    /// ```text
    /// |(t − t̂) + (R − R̂)·p| ≤ |t − t̂| + |(ΔR − I)·p|
    ///                        ≤ |t − t̂| + 2·sin(δθ/2)·|p|
    ///                        ≤ |t − t̂| + δθ·|p|
    /// ```
    ///
    /// with `ΔR = R̂ᵀR` the relative rotation and `δθ` its angle (the
    /// rotation matrix is an isometry, so the `R̂` factor drops out of the
    /// norm). Every point of the part satisfies `|p| ≤ reach`
    /// ([`HullPart::reach`]), so dilating the part by
    /// `|t − t̂| + reach·δθ` makes the placed part contain the true part.
    /// Substituting `k·σ_t` for `|t − t̂|` and `k·σ_r` for `δθ` gives the
    /// formula above.
    ///
    /// **What this is and is not.** `σ_t`/`σ_r` are what
    /// [`PoseSample`] reports at that instant. Their interpolation component
    /// is an upper bound under the buffer's declared motion envelope, but
    /// when the tracker reports a non-zero `mean_marker_error`,
    /// `PoseBuffer::finish` combines measurement σ and that bound **in
    /// quadrature** — so `σ_t` is a 1-σ *estimate* of the total, not a hard
    /// bound. `k_sigma` is therefore a coverage factor over an estimate:
    /// three σ is not a guarantee, and this function never claims one. It is
    /// conservative in three respects that are claimed: the translational and
    /// rotational terms are summed rather than combined in quadrature (unlike
    /// [`sensor_pose_at`](crate::sensor_pose_at), whose lever arm feeds a
    /// covariance), `2·sin(δθ/2)` is relaxed to `δθ`, and `reach` bounds
    /// every point of the part rather than the one being tested.
    #[must_use]
    pub fn inflation_for(&self, reach: f64, sigma_t: f64, sigma_r: f64) -> f64 {
        self.margin_m + self.hull_error_m + self.k_sigma * (sigma_t + sigma_r * reach)
    }
}

fn check_non_negative_inflation(what: &'static str, value: f64) -> Result<(), HullError> {
    if !(value.is_finite() && value >= 0.0) {
        return Err(HullError::InvalidInflation {
            what,
            value: value.to_string(),
        });
    }
    Ok(())
}

/// One primitive rigidly attached to the hull's body: the shape, its rigid
/// offset in the **body** frame, and where its numbers came from.
///
/// "Rigidly attached" is exactly what the offset means — the pair
/// (`offset_translation`, `offset_rotation`) is the part→body transform, and
/// it never changes with time. All the time dependence lives in the body pose
/// the hull is placed with.
#[derive(Debug, Clone, PartialEq)]
pub struct HullPart {
    label: Arc<str>,
    primitive: Primitive,
    offset_translation: [f64; 3],
    offset_rotation: Rotation,
    provenance: GeometryProvenance,
}

impl HullPart {
    /// A part from its shape, its rigid body-frame offset and its provenance.
    ///
    /// # Errors
    ///
    /// [`HullError::InvalidDimension`] if any offset component is not finite.
    pub fn new(
        label: impl Into<Arc<str>>,
        primitive: Primitive,
        offset_translation: [f64; 3],
        offset_rotation: Rotation,
        provenance: GeometryProvenance,
    ) -> Result<Self, HullError> {
        for (what, value) in ["offset.x", "offset.y", "offset.z"]
            .into_iter()
            .zip(offset_translation)
        {
            if !value.is_finite() {
                return Err(HullError::InvalidDimension {
                    what,
                    value: value.to_string(),
                });
            }
        }
        Ok(Self {
            label: label.into(),
            primitive,
            offset_translation,
            offset_rotation,
            provenance,
        })
    }

    /// The part's label.
    #[must_use]
    pub fn label(&self) -> &str {
        &self.label
    }

    /// The part's shape, in its own frame.
    #[must_use]
    pub const fn primitive(&self) -> &Primitive {
        &self.primitive
    }

    /// The part origin's position in the body frame, metres.
    #[must_use]
    pub const fn offset_translation(&self) -> [f64; 3] {
        self.offset_translation
    }

    /// The part→body rotation.
    #[must_use]
    pub const fn offset_rotation(&self) -> Rotation {
        self.offset_rotation
    }

    /// Where this part's numbers came from.
    #[must_use]
    pub const fn provenance(&self) -> GeometryProvenance {
        self.provenance
    }

    /// The farthest any point of this part sits from the **body origin**,
    /// metres: `|offset| + circumradius`.
    ///
    /// This is the lever arm rotational pose error acts through
    /// ([`InflationPolicy::inflation_for`]). It is an upper bound, not the
    /// exact farthest distance — the circumradius is measured from the
    /// part's own origin and added to the offset length regardless of
    /// direction, which can only over-state the arm.
    #[must_use]
    pub fn reach(&self) -> f64 {
        norm(self.offset_translation) + self.primitive.circumradius()
    }
}

/// A dynamic entity's hull: composable primitives rigidly attached to one
/// tracked body.
///
/// ```
/// use auga_core::hull::{
///     GeometryProvenance, Hull, HullPart, InflationPolicy, Primitive, SphereShape,
/// };
/// use auga_core::{BodyId, Rotation};
///
/// # fn main() -> Result<(), auga_core::hull::HullError> {
/// let ball = Primitive::Sphere(SphereShape::new(0.1)?);
/// let part = HullPart::new(
///     "ball",
///     ball,
///     [0.0, 0.0, 0.5],
///     Rotation::identity(),
///     GeometryProvenance::Assumed,
/// )?;
/// let hull = Hull::new(
///     BodyId::new(1),
///     "demo",
///     vec![part],
///     InflationPolicy::new(0.02, 0.05, 3.0)?,
/// )?;
/// assert_eq!(hull.parts().len(), 1);
/// // reach = |offset| + circumradius = 0.5 + 0.1
/// assert!((hull.parts()[0].reach() - 0.6).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Hull {
    body: BodyId,
    label: Arc<str>,
    parts: Vec<HullPart>,
    inflation: InflationPolicy,
}

impl Hull {
    /// A hull from its tracked body, label, parts and inflation policy.
    ///
    /// # Errors
    ///
    /// [`HullError::Empty`] if `parts` is empty.
    pub fn new(
        body: BodyId,
        label: impl Into<Arc<str>>,
        parts: Vec<HullPart>,
        inflation: InflationPolicy,
    ) -> Result<Self, HullError> {
        let label = label.into();
        if parts.is_empty() {
            return Err(HullError::Empty {
                label: label.to_string(),
            });
        }
        Ok(Self {
            body,
            label,
            parts,
            inflation,
        })
    }

    /// The tracked body this hull is rigidly attached to.
    #[must_use]
    pub const fn body(&self) -> BodyId {
        self.body
    }

    /// The hull's label.
    #[must_use]
    pub fn label(&self) -> &str {
        &self.label
    }

    /// The hull's parts, in declaration order.
    #[must_use]
    pub fn parts(&self) -> &[HullPart] {
        &self.parts
    }

    /// The inflation policy.
    #[must_use]
    pub const fn inflation(&self) -> InflationPolicy {
        self.inflation
    }

    /// Whether any part's geometry is provisional — reported by a
    /// specification or assumed rather than established for this object.
    ///
    /// The honest summary a consumer needs before treating hull dimensions
    /// as facts about the physical entity. `true` for the whole provisional
    /// SyntheticBody/shovel document.
    #[must_use]
    pub fn has_provisional_geometry(&self) -> bool {
        self.parts.iter().any(|p| p.provenance.is_provisional())
    }

    /// Places the hull in the world at instant `t`, folding the pose error
    /// the buffer reports at that instant into the inflation.
    ///
    /// The pose is queried, never cached: this is the only
    /// intended way to place a hull, and it is one [`PoseBuffer::at`] call.
    ///
    /// # Errors
    ///
    /// [`HullError::Pose`] when the buffer has no honest answer at `t`
    /// ([`PoseError::Gap`], [`PoseError::Extrapolation`],
    /// [`PoseError::UnknownBody`]) — the hull is not placed on a guess. See
    /// [`place_with`](Self::place_with) for the rest.
    pub fn place_at(&self, poses: &PoseBuffer, t: Timestamp) -> Result<PlacedHull, HullError> {
        let sample = poses.at(self.body, t)?;
        self.place_with(&sample)
    }

    /// Places the hull from an already-answered [`PoseSample`].
    ///
    /// Same arithmetic as [`place_at`](Self::place_at), for callers that
    /// already hold the sample (and for tests that construct a representative
    /// σ directly). The sample must be the pose of *this* hull's body.
    ///
    /// **Cost.** Exactly one allocation per placement — the `Vec` of placed
    /// parts. Labels are reference-counted (`Arc<str>`), so no string is
    /// copied however often a hull is placed.
    ///
    /// # Errors
    ///
    /// [`HullError::Core`] carrying [`Error::FrameInstanceMismatch`] if the
    /// sample is another body's pose; [`HullError::InvalidDimension`] if an
    /// inflated dimension leaves the finite range;
    /// [`HullError::NonFinitePlacement`] if a part's transformed centre or
    /// rotation is not finite (finite inputs whose composition overflows).
    pub fn place_with(&self, sample: &PoseSample) -> Result<PlacedHull, HullError> {
        let expected = <Body as Frame>::instance(self.body);
        let found = sample.pose.from_instance();
        if expected != found {
            return Err(HullError::Core(Error::FrameInstanceMismatch {
                expected,
                found,
            }));
        }
        let sigma_t = sample.sigma_t.get();
        let sigma_r = sample.sigma_r.get();
        let placed = self
            .parts
            .iter()
            .map(|part| self.place_part(part, &sample.pose, sigma_t, sigma_r))
            .collect::<Result<Vec<_>, HullError>>()?;
        Ok(PlacedHull::new(
            self.body,
            Arc::clone(&self.label),
            placed,
            sigma_t,
            sigma_r,
        ))
    }

    fn place_part(
        &self,
        part: &HullPart,
        world_from_body: &Pose<Body, World>,
        sigma_t: f64,
        sigma_r: f64,
    ) -> Result<PlacedPart, HullError> {
        let reach = part.reach();
        let inflation = self.inflation.inflation_for(reach, sigma_t, sigma_r);
        let primitive = part.primitive.inflated(inflation)?;
        // Rigid attachment: the part's body-frame offset carried through the
        // body pose. Part→body then body→world.
        let center = world_from_body.transform_point(part.offset_translation);
        let rotation = part.offset_rotation.then(&world_from_body.rotation());
        if !center.iter().all(|component| component.is_finite()) {
            return Err(HullError::NonFinitePlacement { what: "center" });
        }
        if !rotation
            .quaternion()
            .iter()
            .all(|component| component.is_finite())
        {
            return Err(HullError::NonFinitePlacement { what: "rotation" });
        }
        Ok(PlacedPart::new(
            Arc::clone(&part.label),
            primitive,
            center,
            rotation,
            inflation,
            reach,
            part.provenance,
        ))
    }
}

/// Euclidean norm of a 3-vector, metres.
fn norm(v: [f64; 3]) -> f64 {
    let squared_norm = v.iter().map(|c| c * c).sum::<f64>();
    if squared_norm.is_normal()
        || squared_norm.is_nan()
        || (squared_norm.is_infinite() && v.iter().any(|c| !c.is_finite()))
        || (squared_norm == 0.0 && v.iter().all(|c| *c == 0.0))
    {
        return squared_norm.sqrt();
    }

    // Preserve the ordinary path's exact rounding. Scale only when squaring
    // underflows, produces a subnormal sum, or overflows.
    let scale = v.iter().map(|c| c.abs()).fold(0.0, f64::max);
    let scaled_sum = v.iter().map(|c| (c / scale) * (c / scale)).sum::<f64>();
    scale * scaled_sum.sqrt()
}

#[cfg(test)]
mod tests {
    use super::InflationPolicy;

    #[test]
    fn inflation_policy_exposes_both_configured_fixed_terms() {
        let policy = InflationPolicy::new(0.25, 0.75, 2.0).unwrap();
        assert_eq!(policy.margin_m(), 0.25);
        assert_eq!(policy.hull_error_m(), 0.75);
    }

    #[test]
    fn reach_preserves_tiny_offset_for_large_rotational_sigma() {
        let policy = InflationPolicy::new(0.0, 0.0, 1.0).unwrap();
        let part = super::HullPart::new(
            "tiny-offset",
            super::Primitive::Sphere(super::SphereShape::new(0.0).unwrap()),
            [1.0e-200, 0.0, 0.0],
            crate::Rotation::identity(),
            super::GeometryProvenance::Assumed,
        )
        .unwrap();
        let reach = part.reach();

        assert_eq!(reach, 1.0e-200);
        assert_eq!(policy.inflation_for(reach, 0.0, 1.0e200), 1.0);
    }

    #[test]
    fn reach_preserves_finite_multi_axis_offset_when_squared_norm_overflows() {
        let part = super::HullPart::new(
            "large-offset",
            super::Primitive::Sphere(super::SphereShape::new(0.0).unwrap()),
            [1.0e200, 1.0e200, 0.0],
            crate::Rotation::identity(),
            super::GeometryProvenance::Assumed,
        )
        .unwrap();

        let reach = part.reach();
        let expected = 2.0_f64.sqrt() * 1.0e200;

        assert!(reach.is_finite());
        assert!((reach - expected).abs() / expected < 1.0e-15);
    }
}
