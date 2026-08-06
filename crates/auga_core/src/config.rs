//! Configuration schema, validation, canonical TOML and the config hash.
//!
//! A config type derives [`ConfigSchema`] (the derive macro re-exported here
//! next to the trait) and annotates every field with `#[param(...)]`. That
//! single annotation yields:
//!
//! - **introspection** — [`ConfigSchema::schema`] returns a [`Schema`] whose
//!   [`Display`](core::fmt::Display) output is the self-documenting listing
//!   printed by `auga config schema`;
//! - **validation** — [`ConfigSchema::validate`] checks every `min`/`max`
//!   bound and names the exact field path (`map.voxel`) on failure;
//! - **canonical serialisation** — [`to_canonical_toml`] emits the one TOML
//!   spelling of a validated config (see [Canonical form](#canonical-form));
//! - **identity** — [`ConfigHash`] is the BLAKE3 hash of that canonical
//!   form: the replay key that seeds every RNG.
//!
//! # Canonical form
//!
//! The canonical serialisation is `toml::to_string` over the config value,
//! after validation. Field order is **declaration order** — the order the
//! struct's fields are written in the source, which `serde` preserves — not
//! sorted order; it keeps the output aligned with the schema listing and
//! never touches a runtime map. Config types must therefore be plain structs
//! (no `HashMap` fields), so no map iteration order can reach the hash, and
//! nothing on this path reads a clock. Same config value ⇒ same bytes ⇒ same
//! [`ConfigHash`], across process restarts and machines.
//!
//! # Example
//!
//! ```
//! use auga_core::config::{ConfigError, ConfigHash, ConfigSchema};
//! use serde::{Deserialize, Serialize};
//!
//! #[derive(ConfigSchema, Serialize, Deserialize, Debug, Clone, PartialEq)]
//! struct SinkConfig {
//!     #[param(min = 1.0, max = 120.0, default = 10.0, unit = "Hz",
//!             description = "publication rate")]
//!     rate: f64,
//! }
//!
//! # fn main() -> Result<(), ConfigError> {
//! let sink: SinkConfig = auga_core::config::from_toml_str("rate = 10.0\n")?;
//! assert_eq!(sink.rate, 10.0);
//!
//! // The hash is stable: same value, same hash — the replay key.
//! assert_eq!(ConfigHash::of(&sink)?, ConfigHash::of(&sink.clone())?);
//!
//! // An out-of-range value is rejected with the field named.
//! let err = auga_core::config::from_toml_str::<SinkConfig>("rate = 500.0\n")
//!     .unwrap_err();
//! assert!(err.to_string().contains("rate"));
//! # Ok(())
//! # }
//! ```

use core::fmt;

/// Derive macro generating a [`ConfigSchema`] implementation.
///
/// Re-exported from `auga_derive` so the trait and its derive share one
/// import path, `serde`-style. See [`auga_derive::ConfigSchema`] for the
/// full `#[param(...)]` attribute grammar.
pub use auga_derive::ConfigSchema;

pub mod demo;

/// A self-describing, self-validating configuration section.
///
/// Implement via `#[derive(ConfigSchema)]` — the derive is the only intended
/// implementor; a hand-written impl forfeits the guarantee that the schema,
/// the validation and the struct never drift apart.
pub trait ConfigSchema {
    /// The introspectable schema of this section: every parameter's type,
    /// bounds, default, unit and description, in declaration order.
    fn schema() -> Schema;

    /// Validates this value with `path` as the field-path prefix.
    ///
    /// `path` is `""` at the root; nested sections receive their composed
    /// prefix (`map`), so a failing leaf names its full path (`map.voxel`).
    ///
    /// # Errors
    ///
    /// [`ConfigError::OutOfRange`] naming the exact field path of the first
    /// parameter that violates a `min`/`max` bound.
    fn validate_at(&self, path: &str) -> Result<(), ConfigError>;

    /// Validates this value as a configuration root.
    ///
    /// # Errors
    ///
    /// [`ConfigError::OutOfRange`] naming the exact field path of the first
    /// parameter that violates a `min`/`max` bound.
    fn validate(&self) -> Result<(), ConfigError> {
        self.validate_at("")
    }
}

/// The introspectable schema of one config section.
///
/// Produced by [`ConfigSchema::schema`]; all strings are `'static` because
/// they come from the derive's literals. The [`Display`](fmt::Display)
/// rendering is the `auga config schema` output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Schema {
    /// The Rust type name of the section (`DemoMapConfig`).
    pub name: &'static str,
    /// The section's parameters, in declaration order.
    pub params: Vec<ParamSpec>,
}

/// The schema entry of a single `#[param(...)]`-annotated field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamSpec {
    /// Field name (`voxel`).
    pub name: &'static str,
    /// Rust type of the field, as written (`f64`).
    pub ty: &'static str,
    /// Inclusive lower bound, as written in the attribute (`0.001`).
    pub min: Option<&'static str>,
    /// Inclusive upper bound, as written in the attribute (`1.0`).
    pub max: Option<&'static str>,
    /// Recommended value, as written in the attribute (`0.01`).
    pub default: Option<&'static str>,
    /// Physical unit of the value (`m`).
    pub unit: Option<&'static str>,
    /// One-line description of the parameter.
    pub description: Option<&'static str>,
    /// The nested section's schema, for a `#[param(nested)]` field.
    pub nested: Option<Schema>,
}

impl Schema {
    /// Writes the human-readable listing with `prefix` as the field-path
    /// prefix (`""` at the root) and one two-space indent per `depth` level.
    fn write_listing(&self, f: &mut fmt::Formatter<'_>, prefix: &str, depth: usize) -> fmt::Result {
        for param in &self.params {
            let path = join_path(prefix, param.name);
            let pad = "  ".repeat(depth);
            if let Some(nested) = &param.nested {
                write!(f, "{pad}[{path}] — {}", nested.name)?;
                if let Some(description) = param.description {
                    write!(f, ": {description}")?;
                }
                writeln!(f)?;
                nested.write_listing(f, &path, depth + 1)?;
                continue;
            }
            write!(f, "{pad}{path}: {}", param.ty)?;
            if let Some(unit) = param.unit {
                write!(f, " [{unit}]")?;
            }
            if let Some(description) = param.description {
                write!(f, " — {description}")?;
            }
            let mut constraints = Vec::new();
            if let Some(min) = param.min {
                constraints.push(format!("min {min}"));
            }
            if let Some(max) = param.max {
                constraints.push(format!("max {max}"));
            }
            if let Some(default) = param.default {
                constraints.push(format!("default {default}"));
            }
            if !constraints.is_empty() {
                write!(f, " ({})", constraints.join(", "))?;
            }
            writeln!(f)?;
        }
        Ok(())
    }
}

impl fmt::Display for Schema {
    /// Renders the self-documenting listing: one line per parameter with its
    /// full path, type, unit, description and constraints.
    ///
    /// ```
    /// use auga_core::config::ConfigSchema;
    /// use auga_core::config::demo::DemoConfig;
    ///
    /// let listing = DemoConfig::schema().to_string();
    /// assert!(listing.contains("map.voxel: f64 [m]"));
    /// assert!(listing.contains("min 0.001"));
    /// ```
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "{}", self.name)?;
        self.write_listing(f, "", 1)
    }
}

/// Joins a field-path prefix and a field name (`"map"` + `"voxel"` →
/// `"map.voxel"`; an empty prefix yields the bare name).
///
/// ```
/// use auga_core::config::join_path;
/// assert_eq!(join_path("", "voxel"), "voxel");
/// assert_eq!(join_path("map", "voxel"), "map.voxel");
/// ```
#[must_use]
pub fn join_path(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_string()
    } else {
        format!("{prefix}.{name}")
    }
}

/// Errors produced by config validation, parsing and serialisation.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ConfigError {
    /// A parameter value violates its declared `min`/`max` bound. `path` is
    /// the exact field path from the config root (`map.voxel`).
    #[error("config value out of range at `{path}`: {value} violates {constraint}")]
    OutOfRange {
        /// Full field path from the config root (`map.voxel`).
        path: String,
        /// The offending value, rendered with `Display`.
        value: String,
        /// The violated bound (`min 0.001` / `max 1.0`).
        constraint: String,
    },

    /// The config value could not be serialised to TOML.
    #[error("config serialisation failed: {0}")]
    Serialise(String),

    /// The TOML input could not be parsed into the config type.
    #[error("config parse failed: {0}")]
    Parse(String),
}

/// Serialises a **validated** config to its canonical TOML form.
///
/// Validation runs first: a config that fails its own bounds has no
/// canonical form and no hash. See the [module docs](self#canonical-form)
/// for what "canonical" means (declaration-order fields, no maps, no
/// wall-clock input).
///
/// # Errors
///
/// [`ConfigError::OutOfRange`] if validation fails;
/// [`ConfigError::Serialise`] if TOML serialisation fails (e.g. a type
/// unrepresentable in TOML).
pub fn to_canonical_toml<T>(config: &T) -> Result<String, ConfigError>
where
    T: ConfigSchema + serde::Serialize,
{
    config.validate()?;
    toml::to_string(config).map_err(|e| ConfigError::Serialise(e.to_string()))
}

/// Parses a config from TOML and validates it.
///
/// The parse is lossless with respect to [`to_canonical_toml`]:
/// `from_toml_str(to_canonical_toml(c)) == c`.
///
/// # Errors
///
/// [`ConfigError::Parse`] if the TOML does not deserialise into `T`;
/// [`ConfigError::OutOfRange`] if a parsed value violates its bounds.
pub fn from_toml_str<T>(input: &str) -> Result<T, ConfigError>
where
    T: ConfigSchema + serde::de::DeserializeOwned,
{
    let config: T = toml::from_str(input).map_err(|e| ConfigError::Parse(e.to_string()))?;
    config.validate()?;
    Ok(config)
}

/// The BLAKE3 hash of a validated config's canonical TOML form.
///
/// The replay key: every RNG in a session is seeded from it, and a
/// recorded session names it. Depends only on the config *values* — never on
/// map ordering, pointers or a clock — so the same config yields the same
/// hash across process restarts and machines.
///
/// ```
/// use auga_core::config::ConfigHash;
/// use auga_core::config::demo::DemoConfig;
///
/// # fn main() -> Result<(), auga_core::config::ConfigError> {
/// let hash = ConfigHash::of(&DemoConfig::example())?;
/// assert_eq!(hash.to_hex().len(), 64);
/// assert_eq!(hash, ConfigHash::of(&DemoConfig::example())?);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ConfigHash([u8; 32]);

impl ConfigHash {
    /// Computes the hash of `config`: BLAKE3 over
    /// [`to_canonical_toml`]`(config)`.
    ///
    /// # Errors
    ///
    /// Propagates [`to_canonical_toml`]'s errors — an invalid config has no
    /// hash.
    pub fn of<T>(config: &T) -> Result<Self, ConfigError>
    where
        T: ConfigSchema + serde::Serialize,
    {
        let canonical = to_canonical_toml(config)?;
        Ok(Self(*blake3::hash(canonical.as_bytes()).as_bytes()))
    }

    /// The raw 32-byte digest.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// A hash from raw digest bytes — e.g. provenance read back from a
    /// persisted map or a recorded session. The mirror of
    /// [`ConfigHash::as_bytes`], following
    /// [`MapStateHash::from_bytes`](crate::map::MapStateHash::from_bytes).
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// The digest as 64 lowercase hex characters.
    #[must_use]
    pub fn to_hex(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for ConfigHash {
    /// Formats the digest as 64 lowercase hex characters.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in &self.0 {
            write!(f, "{byte:02x}")?;
        }
        Ok(())
    }
}
