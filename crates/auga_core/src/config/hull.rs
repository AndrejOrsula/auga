//! Hulls are *declared*, never hard-coded: a deployment states its bodies,
//! primitives, offsets, provenance and inflation in TOML, and
//! [`HullSetConfig::build`] turns a validated configuration into
//! [`Hull`] values.
//!
//! **Exactly what that claim covers, and what it does not.** Swapping a
//! provisional primitive for a *measured* one — new dimensions, new offset,
//! `provenance = "measured"` or `"cad"` — is a document edit; that is what
//! `measured_geometry_replaces_the_provisional_shovel_by_config_alone`
//! proves. The enum is `#[non_exhaustive]`, so
//! that addition is additive rather than breaking — but it is code, and this
//! module does not claim otherwise.
//!
//! # Two independent gates, deliberately
//!
//! 1. **Schema validation** ([`ConfigSchema::validate`], run by
//!    [`from_toml_str`](super::from_toml_str)) checks every declared
//!    `min`/`max` and names the exact field path — including the index inside
//!    a list, e.g. `hulls[0].parts[2].geometry.cylinder.radius`.
//! 2. **Construction** ([`HullSetConfig::build`]) re-checks every dimension
//!    through the runtime constructors, which know nothing about the schema.
//!
//! A malformed hull is rejected by both, and by neither is it defaulted. The
//! second gate exists because the first cannot express every invariant a
//! `#[param]` bound can state — the provenance vocabulary, for one.
//!
//! # Why three hand-written `ConfigSchema` impls
//!
//! [`ShapeConfig`], [`HullPartsConfig`] and [`HullListConfig`] implement the
//! trait by hand. Each of
//! the three impls is **pure delegation** — it restates no bound and no
//! description of its own, and forwards to the derived schema and the derived
//! `validate_at` of the leaf types, with the variant name or the list index
//! appended to the field path. Nothing can drift, because nothing is
//! duplicated. The leaves — where every actual `min`/`max` lives — are all
//! derived.

use serde::{Deserialize, Serialize};

use super::{ConfigError, ConfigSchema, ParamSpec, Schema, join_path};
use crate::hull::{
    BoxShape, CapsuleShape, CylinderShape, GeometryProvenance, Hull, HullError, HullPart,
    InflationPolicy, Primitive, SphereShape,
};
use crate::id::BodyId;
use crate::pose::Rotation;

// Bound vocabulary used throughout this module, written as literals so the
// `auga config schema` listing prints the numbers rather than a constant's
// name:
//
// - dimensions and offsets: +/- 100 m. These are conservative input-validation caps; they are not platform limits.
// - Euler angles: +/- 6.283185307179587 rad, one full turn either way.

/// A box primitive: half-extents about the part origin, metres.
#[derive(ConfigSchema, Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct BoxConfig {
    /// Half-extent along the part's local X, metres.
    #[param(
        min = 0.0,
        max = 100.0,
        unit = "m",
        description = "half-extent along the part's local X"
    )]
    pub half_x: f64,
    /// Half-extent along the part's local Y, metres.
    #[param(
        min = 0.0,
        max = 100.0,
        unit = "m",
        description = "half-extent along the part's local Y"
    )]
    pub half_y: f64,
    /// Half-extent along the part's local Z, metres.
    #[param(
        min = 0.0,
        max = 100.0,
        unit = "m",
        description = "half-extent along the part's local Z"
    )]
    pub half_z: f64,
}

/// A cylinder primitive, axis along the part's local +Z.
#[derive(ConfigSchema, Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct CylinderConfig {
    /// Radius, metres.
    #[param(min = 0.0, max = 100.0, unit = "m", description = "cylinder radius")]
    pub radius: f64,
    /// Half the axial length, metres.
    #[param(
        min = 0.0,
        max = 100.0,
        unit = "m",
        description = "half the cylinder's axial length, along local +Z"
    )]
    pub half_height: f64,
}

/// A capsule primitive: the points within `radius` of the local-Z segment of
/// half-length `half_height`.
#[derive(ConfigSchema, Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct CapsuleConfig {
    /// Radius, metres.
    #[param(min = 0.0, max = 100.0, unit = "m", description = "capsule radius")]
    pub radius: f64,
    /// Half the *segment* length, metres — the total axial extent is
    /// `2·(half_height + radius)`.
    #[param(
        min = 0.0,
        max = 100.0,
        unit = "m",
        description = "half the capsule segment's length, along local +Z"
    )]
    pub half_height: f64,
}

/// A sphere primitive.
#[derive(ConfigSchema, Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct SphereConfig {
    /// Radius, metres.
    #[param(min = 0.0, max = 100.0, unit = "m", description = "sphere radius")]
    pub radius: f64,
}

/// Serialised with an internal `shape` tag, so a part's geometry table reads
///
/// ```toml
/// [hulls.parts.geometry]
/// shape = "cylinder"
/// radius = 0.04
/// half_height = 0.03
/// ```
///
/// An unknown `shape` value, or a shape missing one of its dimensions, is a
/// parse error — never a default primitive.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(tag = "shape", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ShapeConfig {
    /// A box.
    Box(BoxConfig),
    /// A cylinder about local +Z.
    Cylinder(CylinderConfig),
    /// A capsule about local +Z.
    Capsule(CapsuleConfig),
    /// A sphere.
    Sphere(SphereConfig),
}

impl ShapeConfig {
    /// The `shape` tag this variant serialises as.
    #[must_use]
    pub const fn tag(&self) -> &'static str {
        match self {
            Self::Box(_) => "box",
            Self::Cylinder(_) => "cylinder",
            Self::Capsule(_) => "capsule",
            Self::Sphere(_) => "sphere",
        }
    }

    /// The runtime primitive this declaration denotes.
    ///
    /// # Errors
    ///
    /// [`HullError::InvalidDimension`] if a dimension is not finite and
    /// non-negative — the same check the schema makes, made again by the
    /// constructor that has to hold the invariant.
    pub fn build(&self) -> Result<Primitive, HullError> {
        match self {
            Self::Box(b) => Ok(Primitive::Box(BoxShape::new([
                b.half_x, b.half_y, b.half_z,
            ])?)),
            Self::Cylinder(c) => Ok(Primitive::Cylinder(CylinderShape::new(
                c.radius,
                c.half_height,
            )?)),
            Self::Capsule(c) => Ok(Primitive::Capsule(CapsuleShape::new(
                c.radius,
                c.half_height,
            )?)),
            Self::Sphere(s) => Ok(Primitive::Sphere(SphereShape::new(s.radius)?)),
        }
    }
}

impl ConfigSchema for ShapeConfig {
    fn schema() -> Schema {
        Schema {
            name: "ShapeConfig",
            params: vec![
                variant("box", "BoxConfig", BoxConfig::schema()),
                variant("cylinder", "CylinderConfig", CylinderConfig::schema()),
                variant("capsule", "CapsuleConfig", CapsuleConfig::schema()),
                variant("sphere", "SphereConfig", SphereConfig::schema()),
            ],
        }
    }

    fn validate_at(&self, path: &str) -> Result<(), ConfigError> {
        let inner = join_path(path, self.tag());
        match self {
            Self::Box(b) => b.validate_at(&inner),
            Self::Cylinder(c) => c.validate_at(&inner),
            Self::Capsule(c) => c.validate_at(&inner),
            Self::Sphere(s) => s.validate_at(&inner),
        }
    }
}

/// One alternative of [`ShapeConfig`] in the schema listing.
fn variant(name: &'static str, ty: &'static str, nested: Schema) -> ParamSpec {
    ParamSpec {
        name,
        ty,
        min: None,
        max: None,
        default: None,
        unit: None,
        description: Some("selected by `shape = \"…\"`"),
        nested: Some(nested),
    }
}

/// The rigid offset of a part in the **body** frame: a translation and a
/// ZYX-Euler orientation.
///
/// Euler angles rather than an axis/angle pair on purpose: every triple of
/// finite angles denotes a rotation, so there is no degenerate input (a
/// zero-length axis) that validation would have to catch and a config author
/// would have to avoid.
#[derive(ConfigSchema, Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct OffsetConfig {
    /// Body-frame X of the part origin, metres.
    #[param(
        min = -100.0,
        max = 100.0,
        default = 0.0,
        unit = "m",
        description = "body-frame X of the part origin"
    )]
    pub x: f64,
    /// Body-frame Y of the part origin, metres.
    #[param(
        min = -100.0,
        max = 100.0,
        default = 0.0,
        unit = "m",
        description = "body-frame Y of the part origin"
    )]
    pub y: f64,
    /// Body-frame Z of the part origin, metres.
    #[param(
        min = -100.0,
        max = 100.0,
        default = 0.0,
        unit = "m",
        description = "body-frame Z of the part origin"
    )]
    pub z: f64,
    /// Rotation about body X, radians (applied first).
    #[param(
        min = -6.283185307179587,
        max = 6.283185307179587,
        default = 0.0,
        unit = "rad",
        description = "part roll about body X (applied first)"
    )]
    pub roll_rad: f64,
    /// Rotation about body Y, radians (applied second).
    #[param(
        min = -6.283185307179587,
        max = 6.283185307179587,
        default = 0.0,
        unit = "rad",
        description = "part pitch about body Y (applied second)"
    )]
    pub pitch_rad: f64,
    /// Rotation about body Z, radians (applied last).
    #[param(
        min = -6.283185307179587,
        max = 6.283185307179587,
        default = 0.0,
        unit = "rad",
        description = "part yaw about body Z (applied last)"
    )]
    pub yaw_rad: f64,
}

impl OffsetConfig {
    /// The declared translation, metres.
    #[must_use]
    pub const fn translation(&self) -> [f64; 3] {
        [self.x, self.y, self.z]
    }

    /// The declared part→body rotation, `Rz(yaw) · Ry(pitch) · Rx(roll)`.
    ///
    /// # Errors
    ///
    /// [`HullError::Core`] if an angle is not finite (the axes are literal
    /// unit vectors, so they cannot be degenerate).
    pub fn rotation(&self) -> Result<Rotation, HullError> {
        let roll = Rotation::from_axis_angle([1.0, 0.0, 0.0], self.roll_rad)?;
        let pitch = Rotation::from_axis_angle([0.0, 1.0, 0.0], self.pitch_rad)?;
        let yaw = Rotation::from_axis_angle([0.0, 0.0, 1.0], self.yaw_rad)?;
        Ok(roll.then(&pitch).then(&yaw))
    }
}

/// How much a hull is dilated when placed, by the placement formula
/// `margin + k·σ_pose + hull_error`.
#[derive(ConfigSchema, Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct InflationConfig {
    /// Fixed deployment margin, metres.
    #[param(
        min = 0.0,
        max = 10.0,
        default = 0.02,
        unit = "m",
        description = "fixed dilation margin"
    )]
    pub margin_m: f64,
    /// Declared modelling error of the primitives against the real object,
    /// metres. Large for a hull built from a published specification, small
    /// only once the object has been measured.
    #[param(
        min = 0.0,
        max = 10.0,
        default = 0.05,
        unit = "m",
        description = "declared error of the primitive fit against the real object"
    )]
    pub hull_error_m: f64,
    /// Coverage factor on the pose σ the pose seam reports at the placement
    /// instant. Below 1 is rejected: dropping the reported pose error out of
    /// the hull is under-exclusion.
    #[param(
        min = 1.0,
        max = 10.0,
        default = 3.0,
        description = "coverage factor applied to the reported pose sigma"
    )]
    pub k_sigma: f64,
}

impl InflationConfig {
    /// The runtime policy.
    ///
    /// # Errors
    ///
    /// [`HullError::InvalidInflation`] if a value is out of contract.
    pub fn build(&self) -> Result<InflationPolicy, HullError> {
        InflationPolicy::new(self.margin_m, self.hull_error_m, self.k_sigma)
    }
}

/// One primitive of a hull, with its provenance.
#[derive(ConfigSchema, Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct HullPartConfig {
    /// Human-readable label, carried through to the placed part.
    #[param(description = "part label, carried into diagnostics")]
    pub label: String,
    /// Where this part's numbers came from: `published-spec` (reported by a
    /// vendor specification — **not** measured on this unit), `assumed` (in
    /// no specification; a deliberately over-sized placeholder), `measured`,
    /// or `cad`. Checked by [`HullSetConfig::build`]; there is no default.
    #[param(description = "published-spec | assumed | measured | cad")]
    pub provenance: String,
    /// The part's rigid offset in the body frame.
    #[param(nested, description = "rigid part→body offset")]
    pub offset: OffsetConfig,
    /// The part's primitive shape.
    #[param(nested, description = "the primitive shape")]
    pub geometry: ShapeConfig,
}

impl HullPartConfig {
    /// The runtime part.
    ///
    /// # Errors
    ///
    /// [`HullError::UnknownProvenance`] for a provenance token outside the
    /// vocabulary; [`HullError::InvalidDimension`] for a dimension or offset
    /// that is not finite and (for dimensions) non-negative.
    pub fn build(&self) -> Result<HullPart, HullError> {
        HullPart::new(
            self.label.clone(),
            self.geometry.build()?,
            self.offset.translation(),
            self.offset.rotation()?,
            GeometryProvenance::parse(&self.provenance)?,
        )
    }
}

/// A hull's parts, in declaration order.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(transparent)]
pub struct HullPartsConfig(pub Vec<HullPartConfig>);

impl ConfigSchema for HullPartsConfig {
    fn schema() -> Schema {
        Schema {
            name: "HullPartsConfig",
            params: vec![list_entry(
                "[i]",
                "HullPartConfig",
                HullPartConfig::schema(),
            )],
        }
    }

    fn validate_at(&self, path: &str) -> Result<(), ConfigError> {
        if self.0.is_empty() {
            return Err(ConfigError::OutOfRange {
                path: path.to_string(),
                value: "0".to_string(),
                constraint: "min 1 part".to_string(),
            });
        }
        for (index, part) in self.0.iter().enumerate() {
            part.validate_at(&format!("{path}[{index}]"))?;
        }
        Ok(())
    }
}

/// The configured hulls, in declaration order.
///
/// Two deliberate non-rules, stated so neither reads as an oversight:
///
/// - an **empty** list is valid — "this deployment tracks no dynamic
///   entities" is a statement, not a mistake (unlike an empty *hull*, which
///   would silently exclude nothing);
/// - two hulls **may** name the same body. This is a list, not a map: both
///   are built and both are placed, which is just a composite written in two
///   pieces.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(transparent)]
pub struct HullListConfig(pub Vec<HullConfig>);

impl ConfigSchema for HullListConfig {
    fn schema() -> Schema {
        Schema {
            name: "HullListConfig",
            params: vec![list_entry("[i]", "HullConfig", HullConfig::schema())],
        }
    }

    fn validate_at(&self, path: &str) -> Result<(), ConfigError> {
        for (index, hull) in self.0.iter().enumerate() {
            hull.validate_at(&format!("{path}[{index}]"))?;
        }
        Ok(())
    }
}

/// The schema entry describing a list's element type.
fn list_entry(name: &'static str, ty: &'static str, nested: Schema) -> ParamSpec {
    ParamSpec {
        name,
        ty,
        min: None,
        max: None,
        default: None,
        unit: None,
        description: Some("one list entry; the path index replaces `i`"),
        nested: Some(nested),
    }
}

/// One dynamic entity's hull: the tracked body it is rigidly attached to, its
/// inflation policy and its primitives.
#[derive(ConfigSchema, Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct HullConfig {
    /// The tracked rigid body this hull is attached to.
    #[param(description = "tracked body id the hull is rigidly attached to")]
    pub body: u32,
    /// Human-readable label for the entity.
    #[param(description = "entity label, carried into diagnostics")]
    pub label: String,
    /// The dilation policy.
    #[param(nested, description = "dilation applied when the hull is placed")]
    pub inflation: InflationConfig,
    /// The primitives making up the hull.
    #[param(nested, description = "the hull's primitives, in declaration order")]
    pub parts: HullPartsConfig,
}

impl HullConfig {
    /// The runtime hull.
    ///
    /// # Errors
    ///
    /// Any [`HullError`] a part or the inflation policy raises;
    /// [`HullError::Empty`] if the parts list is empty.
    pub fn build(&self) -> Result<Hull, HullError> {
        let parts = self
            .parts
            .0
            .iter()
            .map(HullPartConfig::build)
            .collect::<Result<Vec<_>, HullError>>()?;
        Hull::new(
            BodyId::new(self.body),
            self.label.clone(),
            parts,
            self.inflation.build()?,
        )
    }
}

/// The `[hulls]` section: every configured dynamic-entity hull.
///
/// ```
/// use auga_core::config::hull::HullSetConfig;
///
/// # fn main() -> Result<(), Box<dyn core::error::Error>> {
/// let hulls = HullSetConfig::synthetic_example()?.build()?;
/// assert_eq!(hulls.len(), 1);
/// // Nothing in the provisional hull is a measurement of the physical device.
/// assert!(hulls.iter().all(auga_core::hull::Hull::has_provisional_geometry));
/// # Ok(())
/// # }
/// ```
#[derive(ConfigSchema, Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct HullSetConfig {
    /// The configured hulls.
    #[param(nested, description = "configured dynamic-entity hulls")]
    pub hulls: HullListConfig,
}

impl HullSetConfig {
    /// Validates the configuration and builds every hull.
    ///
    /// Schema validation runs first, so a caller that assembled the config in
    /// code (rather than through
    /// [`from_toml_str`](super::from_toml_str), which already validates) gets
    /// the same rejection.
    ///
    /// # Errors
    ///
    /// [`HullError::Config`] carrying the rendered schema error;
    /// otherwise any [`HullError`] from the parts.
    pub fn build(&self) -> Result<Vec<Hull>, HullError> {
        self.validate()
            .map_err(|e| HullError::Config(e.to_string()))?;
        self.hulls.0.iter().map(HullConfig::build).collect()
    }

    /// The generic synthetic hull example parsed from
    /// [`SYNTHETIC_EXAMPLE_TOML`].
    ///
    /// **All values are synthetic examples, not measurements** — see
    /// the constant's own comments.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] if the embedded document ever stops parsing or
    /// validating (a committed test pins both).
    pub fn synthetic_example() -> Result<Self, ConfigError> {
        super::from_toml_str(SYNTHETIC_EXAMPLE_TOML)
    }
}

/// A generic synthetic example hull, as a
/// committed TOML document.
///
/// This is a **starting point, not a deployment file**: a deployment supplies
/// its own document with the same schema. It is committed so the shapes,
/// the provenance labels and config hash are easy to inspect. Replacing
/// these values with measured ones requires editing this document.
///
/// Read the comments inside it before quoting any number from it.
pub const SYNTHETIC_EXAMPLE_TOML: &str = r#"# Synthetic example only; values do not describe a device.
[[hulls]]
body = 7
label = "synthetic_example"

  [hulls.inflation]
  margin_m = 0.01
  hull_error_m = 0.01
  k_sigma = 2.0

  [[hulls.parts]]
  label = "synthetic_box"
  provenance = "assumed"

    [hulls.parts.offset]
    x = 0.0
    y = 0.0
    z = 0.0
    roll_rad = 0.0
    pitch_rad = 0.0
    yaw_rad = 0.0

    [hulls.parts.geometry]
    shape = "box"
    half_x = 0.10
    half_y = 0.10
    half_z = 0.10
"#;
