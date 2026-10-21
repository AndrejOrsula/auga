//! A small demonstration schema for the `[map]` section. It is not the
//! deployment schema. The public types provide a schema for the CLI's
//! `auga config schema` command and a stable input for round-trip and hash checks.
//!
//! Values are plain numbers. Units are specified as schema metadata, such as
//! `unit = "m"`.

use serde::{Deserialize, Serialize};

use super::ConfigSchema;

/// Demo `[map]` section: voxel geometry and fusion weight bounds.
///
/// ```
/// use auga_core::config::ConfigSchema;
/// use auga_core::config::demo::DemoMapConfig;
///
/// let schema = DemoMapConfig::schema();
/// assert_eq!(schema.params.len(), 3);
/// assert_eq!(schema.params[0].name, "voxel");
/// ```
#[derive(ConfigSchema, Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct DemoMapConfig {
    /// Voxel edge length in metres.
    #[param(
        min = 0.001,
        max = 1.0,
        default = 0.01,
        unit = "m",
        description = "voxel edge length"
    )]
    pub voxel: f64,

    /// Truncation band half-width in voxels.
    #[param(
        min = 1,
        max = 16,
        default = 4,
        unit = "voxel",
        description = "truncation band half-width"
    )]
    pub truncation: u32,

    /// Demo saturation weight. Deployment configuration derives this from
    /// the sustained observation rate; this fixture's `32.0`
    /// default is illustrative, not deployment-derived.
    #[param(
        min = 1.0,
        max = 1024.0,
        default = 32.0,
        description = "fusion weight saturation ceiling"
    )]
    pub weight_max: f64,
}

/// Demo configuration root holding one nested `[map]` section.
///
/// ```
/// use auga_core::config::{ConfigSchema, from_toml_str, to_canonical_toml};
/// use auga_core::config::demo::DemoConfig;
///
/// # fn main() -> Result<(), auga_core::config::ConfigError> {
/// let config = DemoConfig::example();
/// let toml = to_canonical_toml(&config)?;
/// let back: DemoConfig = from_toml_str(&toml)?;
/// assert_eq!(back, config);
/// # Ok(())
/// # }
/// ```
#[derive(ConfigSchema, Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct DemoConfig {
    /// The map section.
    #[param(nested, description = "map geometry and fusion weights")]
    pub map: DemoMapConfig,
}

impl DemoConfig {
    /// The documented example values, also used as the declared defaults.
    #[must_use]
    pub fn example() -> Self {
        Self {
            map: DemoMapConfig {
                voxel: 0.01,
                truncation: 4,
                weight_max: 32.0,
            },
        }
    }
}
