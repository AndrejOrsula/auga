//! `auga_fusion`'s error enums derive `thiserror::Error`
//! without changing a single `Display` byte, variant or `source()` chain.
//!
//! Every expected string below was written by hand from the manual
//! `Display` impls these enums carried before the migration,
//! not captured from the code under test, and this table
//! passed against those manual impls before they were removed. The strings
//! are a public contract in practice: callers print these errors verbatim.
//! `RgbdCalibrationError` reaches them directly from `RgbdCalibration::new`;
//! `rgbd.rs` does not format it into `ProviderError::Failed`.
//!
//! `RegionError` is `pub(super)` and is checked by a unit test in
//! `src/change/regions.rs`. `GpuError` compiles only with the `gpu`
//! feature and is checked by [`gpu_error_display_and_source_are_unchanged`].

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "tests may panic on violated preconditions"
)]

use core::error::Error;

use auga_core::ProviderId;
use auga_core::config::ConfigError;
use auga_core::map::MapError;
use auga_fusion::change::ChangeError;
use auga_fusion::cpu::IntegrateError;
use auga_fusion::dem::DemError;
use auga_fusion::dynamics::DynamicsError;
use auga_fusion::response::ResponseError;
use auga_fusion::rgbd::RgbdCalibrationError;

/// The derived error types satisfy the required compile-time bounds.
fn keeps_derives<E: Error + core::fmt::Debug + Clone + PartialEq + Send + Sync + 'static>() {}
fn keeps_eq<E: Eq>() {}
fn keeps_copy<E: Copy>() {}

#[test]
fn derives_are_unchanged() {
    keeps_derives::<ChangeError>();
    keeps_derives::<IntegrateError>();
    keeps_derives::<DemError>();
    keeps_derives::<DynamicsError>();
    keeps_derives::<ResponseError>();
    keeps_derives::<RgbdCalibrationError>();
    keeps_eq::<ChangeError>();
    keeps_eq::<DemError>();
    keeps_eq::<DynamicsError>();
    keeps_eq::<RgbdCalibrationError>();
    keeps_copy::<RgbdCalibrationError>();
}

/// A wrapped `ConfigError` whose own text is `auga_core`'s
/// `"config parse failed: {0}"`.
fn config_error() -> ConfigError {
    ConfigError::Parse("bad toml".to_owned())
}

/// A wrapped `MapError` whose own text is `auga_core`'s
/// `"block pool exhausted: capacity {capacity}"`.
const MAP_ERROR: MapError = MapError::PoolExhausted { capacity: 4 };

#[test]
fn every_variant_displays_its_pre_migration_text() {
    // (error, exact Display text, whether `source()` is `Some`)
    let table: Vec<(Box<dyn Error>, &str, bool)> = vec![
        (
            Box::new(ChangeError::InvalidParams { what: "band" }),
            "invalid change-detector parameters: band",
            false,
        ),
        (
            Box::new(DemError::InvalidParams { what: "nodata" }),
            "invalid DEM view parameter: nodata",
            false,
        ),
        (
            Box::new(DynamicsError::InvalidParams {
                what: "max_substep",
                value: "-1".to_owned(),
            }),
            "invalid dynamics parameter `max_substep`: -1",
            false,
        ),
        (
            Box::new(ResponseError::InvalidParams { what: "tau" }),
            "invalid response parameter: tau",
            false,
        ),
        (
            Box::new(ResponseError::Config(config_error())),
            "invalid response config: config parse failed: bad toml",
            true,
        ),
        (
            Box::new(RgbdCalibrationError::EmptyReference),
            "calibration reference must not be empty",
            false,
        ),
        (
            Box::new(RgbdCalibrationError::EmptyProvenance),
            "calibration provenance must not be empty",
            false,
        ),
        (
            Box::new(IntegrateError::InvalidParams { what: "w_max" }),
            "invalid integrator parameter: w_max",
            false,
        ),
        (
            Box::new(IntegrateError::UnsupportedEvidence { what: "normals" }),
            "unsupported evidence: normals",
            false,
        ),
        (
            // `MAX_PROVIDER_BIT` is 7: the sources mask is a `u8`.
            Box::new(IntegrateError::ProviderUnrepresentable {
                provider: ProviderId::new(9),
            }),
            "provider id 9 exceeds sources-bitmask bit 7",
            false,
        ),
        (
            Box::new(IntegrateError::MalformedEvidence {
                what: "depth length",
            }),
            "malformed evidence: depth length",
            false,
        ),
        (
            Box::new(IntegrateError::InvalidNormal { index: 3 }),
            "invalid normal at evidence index 3: expected unit length",
            false,
        ),
        (
            Box::new(IntegrateError::Map(MAP_ERROR)),
            "map error: block pool exhausted: capacity 4",
            true,
        ),
        (
            Box::new(IntegrateError::Response(ResponseError::InvalidParams {
                what: "tau",
            })),
            "response parameter error: invalid response parameter: tau",
            true,
        ),
    ];
    for (error, display, has_source) in &table {
        assert_eq!(error.to_string(), *display, "Display of {error:?}");
        assert_eq!(
            error.source().is_some(),
            *has_source,
            "source() presence of {error:?}"
        );
    }
}

#[test]
fn wrapping_variants_expose_the_wrapped_error_as_source() {
    // `ResponseError::Config` → `ConfigError`.
    let response = ResponseError::Config(config_error());
    assert_eq!(
        response
            .source()
            .and_then(|s| s.downcast_ref::<ConfigError>()),
        Some(&config_error())
    );

    // `IntegrateError::Map` → `MapError`, which has no source of its own.
    let integrate = IntegrateError::Map(MAP_ERROR);
    let source = integrate.source().expect("Map wraps a source");
    assert_eq!(source.downcast_ref::<MapError>(), Some(&MAP_ERROR));
    assert!(source.source().is_none());

    // `IntegrateError::Response` → `ResponseError` → `ConfigError`: the
    // whole chain, link by link.
    let nested = IntegrateError::Response(ResponseError::Config(config_error()));
    let first = nested.source().expect("Response wraps a source");
    assert_eq!(
        first.downcast_ref::<ResponseError>(),
        Some(&ResponseError::Config(config_error()))
    );
    let second = first.source().expect("Config wraps a source");
    assert_eq!(second.downcast_ref::<ConfigError>(), Some(&config_error()));
    assert!(second.source().is_none());
}

#[test]
fn from_conversions_are_unchanged() {
    assert_eq!(
        IntegrateError::from(MAP_ERROR),
        IntegrateError::Map(MAP_ERROR)
    );
    let response = ResponseError::InvalidParams { what: "tau" };
    assert_eq!(
        IntegrateError::from(response.clone()),
        IntegrateError::Response(response)
    );
    assert_eq!(
        ResponseError::from(config_error()),
        ResponseError::Config(config_error())
    );
}

/// `GpuError` exists only with the `gpu` feature. Its `Integrate` arm
/// prints the wrapped `IntegrateError` with no prefix, yet `source()` is
/// that `IntegrateError` itself — so `#[error(transparent)]`, which would
/// forward `source()` to the inner error's own (here absent) source, is
/// not the faithful migration.
#[cfg(feature = "gpu")]
#[test]
fn gpu_error_display_and_source_are_unchanged() {
    use auga_fusion::gpu::device::GpuError;

    keeps_derives::<GpuError>();

    let table: Vec<(GpuError, &str, bool)> = vec![
        (
            GpuError::Unavailable {
                reason: "no adapter".to_owned(),
            },
            "gpu unavailable: no adapter",
            false,
        ),
        (
            GpuError::Device {
                what: "readback".to_owned(),
            },
            "gpu device error: readback",
            false,
        ),
        (
            GpuError::Integrate(IntegrateError::InvalidNormal { index: 3 }),
            "invalid normal at evidence index 3: expected unit length",
            true,
        ),
        (
            GpuError::Integrate(IntegrateError::Map(MAP_ERROR)),
            "map error: block pool exhausted: capacity 4",
            true,
        ),
    ];
    for (error, display, has_source) in &table {
        assert_eq!(error.to_string(), *display, "Display of {error:?}");
        assert_eq!(
            error.source().is_some(),
            *has_source,
            "source() presence of {error:?}"
        );
    }

    // The source is the wrapped `IntegrateError`, even one with no source
    // of its own.
    let inner = IntegrateError::InvalidNormal { index: 3 };
    let gpu = GpuError::Integrate(inner.clone());
    let source = gpu.source().expect("Integrate wraps a source");
    assert_eq!(source.downcast_ref::<IntegrateError>(), Some(&inner));
    assert!(source.source().is_none());

    // Both `From` impls survive, the `MapError` one through
    // `IntegrateError::Map`.
    assert_eq!(GpuError::from(inner.clone()), GpuError::Integrate(inner));
    assert_eq!(
        GpuError::from(MAP_ERROR),
        GpuError::Integrate(IntegrateError::Map(MAP_ERROR))
    );
}
