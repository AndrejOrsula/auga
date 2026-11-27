//! Capability-based source descriptors.
//!
//! Device *identity* (vendor, model, serial, deployment name) is recorded in
//! [`DeviceProvenance`] **values**; what the pipeline may *use* a source for
//! is the [`CapabilitySet`]. The core never switches on a vendor or model
//! name — that is why a SyntheticTrackingCamera-X array and any other Motive-compatible rig
//! share one mocap path, while an unrelated scene imager takes the generic
//! image path, without either appearing in a type name.

use crate::Duration;
use crate::id::SourceId;
use crate::support::PositiveFinite;

/// Whether a source exposes a global or rolling shutter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Shutter {
    /// All rows have the same exposure time.
    Global,
    /// Rows are exposed sequentially over the declared readout span.
    Rolling(RollingShutter),
}

/// A rolling-shutter readout declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RollingShutter {
    readout: Duration,
    direction: RowOrder,
}

impl RollingShutter {
    /// Creates a rolling shutter with a strictly positive readout duration.
    ///
    /// # Errors
    ///
    /// Returns [`ShutterError::InvalidReadout`] when `readout` is zero or
    /// negative.
    pub fn new(readout: Duration, direction: RowOrder) -> Result<Self, ShutterError> {
        if readout <= Duration::ZERO {
            return Err(ShutterError::InvalidReadout);
        }
        Ok(Self { readout, direction })
    }

    /// The span from the first row's exposure start to the last row's end.
    #[must_use]
    pub const fn readout(self) -> Duration {
        self.readout
    }

    /// The order in which image rows are read.
    #[must_use]
    pub const fn direction(self) -> RowOrder {
        self.direction
    }
}

/// The direction in which image rows are read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowOrder {
    /// Image row `v = 0` at the top is read first.
    TopFirst,
    /// Image row `v = 0` at the top is read last.
    BottomFirst,
}

/// An invalid shutter declaration or row-time request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ShutterError {
    /// A rolling shutter must have a positive readout duration.
    #[error("rolling shutter readout must be positive")]
    InvalidReadout,
    /// A view cannot be constructed without a declared shutter.
    #[error("source shutter is undeclared")]
    Undeclared,
    /// Row-time calculation requires a nonzero image height.
    #[error("image height must be positive")]
    ZeroHeight,
    /// The requested row is outside the image.
    #[error("row {row} is outside image height {height}")]
    RowOutOfBounds {
        /// The requested image row.
        row: u32,
        /// The image height.
        height: u32,
    },
    /// A row time is outside the timestamp range.
    #[error("row exposure time is outside the timestamp range")]
    OutOfRange,
}

/// A role that a source provides, such as tracking, imagery, or depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Capability {
    /// Multi-camera optical tracking: the source is (part of) a tracking
    /// volume reconstructing rigid bodies/markers.
    OpticalTracking,
    /// Emits rigid-body pose samples.
    Pose,
    /// Emits labelled/unlabelled marker samples. Markers are tracking
    /// observations and diagnostics — never terrain geometry.
    Markers,
    /// Emits monochrome scene imagery usable by geometry providers.
    SceneMono,
    /// Emits RGB scene imagery usable by geometry providers.
    SceneRgb,
    /// Emits metric depth (range in metres with per-pixel validity).
    MetricDepth,
    /// Emits reference video — **diagnostic-only**. Reference imagery (e.g.
    /// a tracking camera's grayscale reference mode) is for operator
    /// inspection and does not contribute to Motive's 3-D reconstruction;
    /// it is **never geometry-bearing** and never satisfies a
    /// geometry-bearing bound ([`Capability::geometry_bearing`] is `false`
    /// for it). A device whose imagery *is* qualified for geometry gets a
    /// separate descriptor with a scene capability instead.
    ReferenceVideo,
    /// Stamps observations with a hardware clock.
    HardwareTimestamps,
    /// Participates in hardware synchronisation with other sources.
    Sync,
}

impl Capability {
    /// Every capability, for iteration in tests and diagnostics.
    pub const ALL: [Self; 9] = [
        Self::OpticalTracking,
        Self::Pose,
        Self::Markers,
        Self::SceneMono,
        Self::SceneRgb,
        Self::MetricDepth,
        Self::ReferenceVideo,
        Self::HardwareTimestamps,
        Self::Sync,
    ];

    /// Whether observations under this capability may carry scene geometry.
    ///
    /// True only for [`SceneMono`](Self::SceneMono),
    /// [`SceneRgb`](Self::SceneRgb) and [`MetricDepth`](Self::MetricDepth).
    /// [`ReferenceVideo`](Self::ReferenceVideo) is deliberately excluded:
    /// diagnostic-only, by decision, not by omission.
    #[must_use]
    pub const fn geometry_bearing(self) -> bool {
        matches!(self, Self::SceneMono | Self::SceneRgb | Self::MetricDepth)
    }

    /// Whether this capability is a tracking role (optical tracking, pose
    /// or markers) served by the mocap ingest path.
    #[must_use]
    pub const fn tracking(self) -> bool {
        matches!(self, Self::OpticalTracking | Self::Pose | Self::Markers)
    }

    const fn bit(self) -> u16 {
        match self {
            Self::OpticalTracking => 1 << 0,
            Self::Pose => 1 << 1,
            Self::Markers => 1 << 2,
            Self::SceneMono => 1 << 3,
            Self::SceneRgb => 1 << 4,
            Self::MetricDepth => 1 << 5,
            Self::ReferenceVideo => 1 << 6,
            Self::HardwareTimestamps => 1 << 7,
            Self::Sync => 1 << 8,
        }
    }
}

/// A set of [`Capability`] values.
///
/// The ingest path reads this set ([`CapabilitySet::ingest_path`]);
/// nothing in the core ever reads [`DeviceProvenance`] to make a routing
/// decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CapabilitySet(u16);

impl CapabilitySet {
    /// The empty set: the source claims no usable role.
    pub const EMPTY: Self = Self(0);

    /// Builds a set from explicit capabilities.
    #[must_use]
    pub fn from_slice(capabilities: &[Capability]) -> Self {
        let mut set = Self::EMPTY;
        for &c in capabilities {
            set.0 |= c.bit();
        }
        set
    }

    /// A copy of the set with `capability` added.
    #[must_use]
    pub const fn with(self, capability: Capability) -> Self {
        Self(self.0 | capability.bit())
    }

    /// Whether the set contains `capability`.
    #[must_use]
    pub const fn contains(self, capability: Capability) -> bool {
        self.0 & capability.bit() != 0
    }

    /// Whether the set claims no capability at all.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// The capabilities in the set, in [`Capability::ALL`] order.
    pub fn iter(self) -> impl Iterator<Item = Capability> {
        Capability::ALL
            .into_iter()
            .filter(move |c| self.contains(*c))
    }

    /// Whether any capability in the set is geometry-bearing.
    ///
    /// [`Capability::ReferenceVideo`] never makes this true — reference
    /// video is diagnostic-only.
    #[must_use]
    pub fn geometry_bearing(self) -> bool {
        self.iter().any(Capability::geometry_bearing)
    }

    /// Whether any capability in the set is a tracking role.
    #[must_use]
    pub fn tracking(self) -> bool {
        self.iter().any(Capability::tracking)
    }

    /// The ingest path implied by this capability set (the routing rule):
    /// routing reads *roles*, never vendor/model names.
    ///
    /// - any tracking role ⇒ [`IngestPath::MocapTracking`];
    /// - any scene-geometry role ⇒ [`IngestPath::SceneImage`];
    /// - only diagnostic/timing roles (e.g. [`Capability::ReferenceVideo`],
    ///   [`Capability::HardwareTimestamps`], [`Capability::Sync`]) ⇒
    ///   [`IngestPath::DiagnosticOnly`].
    ///
    /// # Errors
    ///
    /// [`DescriptorError::AmbiguousRoles`] when tracking and scene-geometry
    /// roles are claimed by one descriptor. One physical device serving both
    /// roles is represented as two independent sources. [`DescriptorError::NoUsableCapability`] for the empty set.
    pub fn ingest_path(self) -> Result<IngestPath, DescriptorError> {
        if self.is_empty() {
            return Err(DescriptorError::NoUsableCapability);
        }
        match (self.tracking(), self.geometry_bearing()) {
            (true, true) => Err(DescriptorError::AmbiguousRoles),
            (true, false) => Ok(IngestPath::MocapTracking),
            (false, true) => Ok(IngestPath::SceneImage),
            (false, false) => Ok(IngestPath::DiagnosticOnly),
        }
    }
}

/// The ingest path a capability set routes to.
///
/// The partition is fixed: every Motive-compatible tracking rig —
/// SyntheticTrackingCamera-X or otherwise — lands on [`MocapTracking`](Self::MocapTracking);
/// every qualified scene imager, whatever its transport, lands on
/// [`SceneImage`](Self::SceneImage); reference video and timing-only
/// sources are [`DiagnosticOnly`](Self::DiagnosticOnly) and can never feed
/// geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IngestPath {
    /// The tracking path: rigid-body poses and markers into the pose
    /// buffer and dynamics masking. It never produces terrain geometry.
    MocapTracking,
    /// The generic image/depth path: decoded observations offered to
    /// geometry providers.
    SceneImage,
    /// Diagnostics and timing only: health, operator inspection, clock
    /// evidence. Never offered to geometry providers.
    DiagnosticOnly,
}

/// A descriptor invariant violation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum DescriptorError {
    /// One descriptor claims both tracking and scene-geometry roles; a
    /// device serving both is configured as two independent sources.
    #[error("descriptor claims both tracking and scene-geometry roles; split it into two sources")]
    AmbiguousRoles,
    /// The capability set is empty — the source has no usable role.
    #[error("descriptor claims no usable capability")]
    NoUsableCapability,
}

/// Device identity is descriptive metadata; routing uses capabilities,
/// not these values.
///
/// Store deployment details such as a camera model, Motive version or rig
/// label here. Unknown values are `None`; they are not inferred.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DeviceProvenance {
    /// Manufacturer name, if known.
    pub vendor: Option<String>,
    /// Device/product model, if known (e.g. a camera model string).
    pub model: Option<String>,
    /// Serial number or equivalent unique hardware identity, if known.
    pub serial: Option<String>,
    /// Firmware/software version of the device or its server, if known.
    pub firmware: Option<String>,
    /// Deployment label from configuration (e.g. a lab rig name).
    pub deployment: Option<String>,
}

/// An opaque path or identifier for a calibration artifact. The application
/// resolves it and owns its contents.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CalibrationRef(String);

impl CalibrationRef {
    /// Wraps a calibration reference string.
    #[must_use]
    pub fn new(reference: impl Into<String>) -> Self {
        Self(reference.into())
    }

    /// The calibration reference string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// What a source is and what it may be used for.
///
/// `capabilities` determines routing ([`SourceDescriptor::ingest_path`]);
/// `provenance` records identity for session and health reports. Rate and
/// calibration come from configuration and qualification, not measurement.
/// Missing values remain unspecified.
#[derive(Debug, Clone, PartialEq)]
pub struct SourceDescriptor {
    /// The session-level identity of the source.
    pub source: SourceId,
    /// Device identity values (values, not types).
    pub provenance: DeviceProvenance,
    /// The usable roles this source offers.
    pub capabilities: CapabilitySet,
    /// Nominal observation rate in Hz, if declared by configuration.
    pub nominal_rate_hz: Option<PositiveFinite<f64>>,
    /// Reference to the calibration artifact this source was qualified
    /// with, if any.
    pub calibration: Option<CalibrationRef>,
    /// Shutter declaration, if known; absence means "not declared", never a
    /// default.
    pub shutter: Option<Shutter>,
}

impl SourceDescriptor {
    /// The ingest path implied by the capability set; see
    /// [`CapabilitySet::ingest_path`].
    ///
    /// # Errors
    ///
    /// Propagates [`DescriptorError`] from the capability set.
    pub fn ingest_path(&self) -> Result<IngestPath, DescriptorError> {
        self.capabilities.ingest_path()
    }
}

#[cfg(test)]
mod tests {
    use super::{CalibrationRef, Capability, CapabilitySet};

    #[test]
    fn capability_set_with_adds_capabilities_idempotently() {
        let set = CapabilitySet::EMPTY
            .with(Capability::Pose)
            .with(Capability::SceneRgb);

        assert!(set.contains(Capability::Pose));
        assert!(set.contains(Capability::SceneRgb));
        assert!(!set.contains(Capability::Markers));
        assert_eq!(set.with(Capability::Pose), set);
    }

    #[test]
    fn calibration_ref_returns_the_original_reference() {
        let calibration = CalibrationRef::new("calibration/session-7.json");

        assert_eq!(calibration.as_str(), "calibration/session-7.json");
    }
}
