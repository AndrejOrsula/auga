//! Public-API tests for the config machinery: schema introspection,
//! validation with exact field paths, lossless TOML round-trip and the
//! cross-restart-stable BLAKE3 config hash.
#![cfg(feature = "config")]
#![allow(clippy::unwrap_used, reason = "tests may panic on a failed contract")]

use auga_core::config::demo::DemoConfig;
use auga_core::config::{
    ConfigError, ConfigHash, ConfigSchema, from_toml_str, join_path, to_canonical_toml,
};

/// The pinned canonical serialisation of [`DemoConfig::example`]. Any drift
/// in field order, formatting or values changes the config hash and must be
/// an intentional change.
const EXAMPLE_CANONICAL_TOML: &str = "\
[map]
voxel = 0.01
truncation = 4
weight_max = 32.0
";

/// The pinned BLAKE3 hex of [`EXAMPLE_CANONICAL_TOML`]: proves the hash is
/// identical across process restarts and machines — drift fails CI.
const EXAMPLE_HASH_HEX: &str = "cdb2641a7cc4791cfd6b8f174423b90d6b1d2f6ebbf5aa09d6f5a5c0e9fa1a49";

#[test]
fn canonical_toml_is_pinned_and_declaration_ordered() {
    let toml = to_canonical_toml(&DemoConfig::example()).unwrap();
    assert_eq!(toml, EXAMPLE_CANONICAL_TOML);
}

#[test]
fn round_trip_is_lossless() {
    let config = DemoConfig::example();
    let toml = to_canonical_toml(&config).unwrap();
    let back: DemoConfig = from_toml_str(&toml).unwrap();
    assert_eq!(back, config);
    // And in the other direction: canonical text survives a parse + reserialise.
    assert_eq!(to_canonical_toml(&back).unwrap(), toml);
}

#[test]
fn round_trip_preserves_non_default_values() {
    let mut config = DemoConfig::example();
    config.map.voxel = 0.0025;
    config.map.truncation = 9;
    config.map.weight_max = 200.5;
    let toml = to_canonical_toml(&config).unwrap();
    let back: DemoConfig = from_toml_str(&toml).unwrap();
    assert_eq!(back, config);
}

#[test]
fn hash_of_fixture_is_pinned() {
    let hash = ConfigHash::of(&DemoConfig::example()).unwrap();
    assert_eq!(hash.to_hex(), EXAMPLE_HASH_HEX);
    assert_eq!(hash.to_string(), EXAMPLE_HASH_HEX);
}

#[test]
fn hashing_twice_is_identical() {
    // Two independent constructions, two independent hash runs: no pointer,
    // ordering or clock input can distinguish them.
    let first = ConfigHash::of(&DemoConfig::example()).unwrap();
    let second = ConfigHash::of(&DemoConfig::example()).unwrap();
    assert_eq!(first, second);
    assert_eq!(first.as_bytes(), second.as_bytes());
}

#[test]
fn single_changed_value_changes_hash() {
    let base = ConfigHash::of(&DemoConfig::example()).unwrap();
    let mut changed = DemoConfig::example();
    changed.map.voxel = 0.02;
    let other = ConfigHash::of(&changed).unwrap();
    assert_ne!(base, other);
}

#[test]
fn out_of_range_value_is_rejected_with_field_path() {
    let mut config = DemoConfig::example();
    config.map.voxel = 9.0; // max is 1.0
    let err = config.validate().unwrap_err();
    match &err {
        ConfigError::OutOfRange {
            path,
            value,
            constraint,
        } => {
            assert_eq!(path, "map.voxel");
            assert_eq!(value, "9");
            assert_eq!(constraint, "max 1.0");
        }
        other => panic!("expected OutOfRange, got {other:?}"),
    }
    // The rendered message names the exact field path too.
    assert!(err.to_string().contains("map.voxel"), "{err}");
}

#[test]
fn below_minimum_is_rejected() {
    let mut config = DemoConfig::example();
    config.map.truncation = 0; // min is 1
    let err = config.validate().unwrap_err();
    assert!(err.to_string().contains("map.truncation"), "{err}");
    assert!(err.to_string().contains("min 1"), "{err}");
}

#[test]
fn above_maximum_is_rejected_with_field_path() {
    let mut config = DemoConfig::example();
    config.map.truncation = 17; // max is 16
    let err = config.validate().unwrap_err();
    match &err {
        ConfigError::OutOfRange {
            path,
            value,
            constraint,
        } => {
            assert_eq!(path, "map.truncation");
            assert_eq!(value, "17");
            assert_eq!(constraint, "max 16");
        }
        other => panic!("expected OutOfRange, got {other:?}"),
    }
}

#[test]
fn nan_never_validates_against_a_bound() {
    let mut config = DemoConfig::example();
    config.map.voxel = f64::NAN;
    let err = config.validate().unwrap_err();
    assert!(err.to_string().contains("map.voxel"), "{err}");
}

#[test]
fn invalid_config_has_no_canonical_form_and_no_hash() {
    let mut config = DemoConfig::example();
    config.map.voxel = 0.0;
    assert!(to_canonical_toml(&config).is_err());
    assert!(ConfigHash::of(&config).is_err());
}

#[test]
fn parsing_an_out_of_range_file_is_rejected_with_field_path() {
    let err =
        from_toml_str::<DemoConfig>("[map]\nvoxel = 500.0\ntruncation = 4\nweight_max = 32.0\n")
            .unwrap_err();
    assert!(err.to_string().contains("map.voxel"), "{err}");
}

#[test]
fn malformed_toml_is_a_parse_error_not_a_panic() {
    let err = from_toml_str::<DemoConfig>("[map\nvoxel = ").unwrap_err();
    assert!(matches!(err, ConfigError::Parse(_)), "{err:?}");
}

#[test]
fn schema_lists_every_parameter_with_metadata() {
    let schema = DemoConfig::schema();
    assert_eq!(schema.name, "DemoConfig");
    assert_eq!(schema.params.len(), 1);
    let map = &schema.params[0];
    assert_eq!(map.name, "map");
    let nested = map.nested.as_ref().unwrap();
    assert_eq!(nested.name, "DemoMapConfig");
    let voxel = &nested.params[0];
    assert_eq!(voxel.name, "voxel");
    assert_eq!(voxel.ty, "f64");
    assert_eq!(voxel.min, Some("0.001"));
    assert_eq!(voxel.max, Some("1.0"));
    assert_eq!(voxel.default, Some("0.01"));
    assert_eq!(voxel.unit, Some("m"));
    assert_eq!(voxel.description, Some("voxel edge length"));
}

#[test]
fn schema_display_names_full_paths_units_and_bounds() {
    let listing = DemoConfig::schema().to_string();
    assert!(listing.contains("map.voxel: f64 [m]"), "{listing}");
    assert!(listing.contains("voxel edge length"), "{listing}");
    assert!(listing.contains("min 0.001"), "{listing}");
    assert!(listing.contains("max 1.0"), "{listing}");
    assert!(listing.contains("default 0.01"), "{listing}");
    assert!(listing.contains("map.truncation"), "{listing}");
    assert!(listing.contains("map.weight_max"), "{listing}");
}

#[test]
fn join_path_composes_prefixes() {
    assert_eq!(join_path("", "voxel"), "voxel");
    assert_eq!(join_path("map", "voxel"), "map.voxel");
    assert_eq!(join_path("a.b", "c"), "a.b.c");
}
