//! Define, parse, validate, and serialize settings for bounded live runs,
//! replay, and export. Before recording, a read-only NatNet handshake fills in
//! the negotiated server and model identity.

use std::net::{Ipv4Addr, SocketAddrV4};

use auga_core::config::{ConfigError, ConfigHash, ConfigSchema, from_toml_str, to_canonical_toml};
use auga_io::clock::{ClockTier, OffsetBasis, SourceClockReport, Unestimable};
use auga_io::session::SessionHash;
use auga_io::{NatNetIdentity, TransportError};
use serde::{Deserialize, Serialize};

/// Provenance marker required before replay treats recorded stamps as
/// corrected. It does not change the `AUGASES` event or container formats.
pub const CORRECTED_STAMP_PROVENANCE: &str = "auga-session-stamp-affine-v2";

/// Obsolete timestamp provenance marker; replay refuses sessions carrying it.
pub const LEGACY_CORRECTED_STAMP_PROVENANCE: &str = "auga-session-stamp-corrected-v1";

/// Deployment settings for `auga run`, replay, and export.
#[derive(ConfigSchema, Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct DeploymentConfig {
    /// NatNet source, local endpoint, and delivery settings.
    #[param(nested, description = "NatNet source, interface, delivery")]
    pub source: SourceConfig,
    /// Clock uncertainty limits and model snapshot cadence.
    #[param(nested, description = "clock uncertainty and estimator limits")]
    pub clock: ClockConfig,
    /// Identity of the tracked rigid body.
    #[param(nested, description = "resolved rigid-body identity")]
    pub body: BodyConfig,
    /// Tracked hull geometry and behavior across pose gaps.
    #[param(nested, description = "tracked hull geometry and suppression")]
    pub hull: HullConfig,
    /// Pose interpolation range and motion limits.
    #[param(nested, description = "pose interpolation and motion bounds")]
    pub pose: PoseConfig,
    /// Thresholds for tracking health.
    #[param(nested, description = "tracking health policy")]
    pub health: HealthConfig,
    /// Calibration reference and recorded content digest.
    #[param(nested, description = "calibration provenance")]
    pub calibration: CalibrationConfig,
    /// ROS output frame, window, and rate.
    #[param(nested, description = "ROS frame, window and rate")]
    pub ros: RosConfig,
    /// Runtime and serialized-output limits.
    #[param(nested, description = "bounded runtime resources")]
    pub limits: RuntimeLimits,
    /// Negotiated server and MODELDEF identity. Input fields may be empty;
    /// the handshake replaces them before recording.
    #[param(nested, description = "negotiated protocol provenance")]
    pub identity: IdentityConfig,
}

/// NatNet endpoint and source declaration.
#[derive(ConfigSchema, Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct SourceConfig {
    /// Identifier for this source in the session.
    #[param(min = 1, max = 4294967295, description = "session source id")]
    pub source_id: u32,
    /// Local IPv4 interface.
    #[param(description = "explicit local IPv4 interface")]
    pub interface: String,
    /// NatNet server IPv4 address.
    #[param(description = "NatNet server IPv4 address")]
    pub server: String,
    /// NatNet command port on the server.
    #[param(min = 1, max = 65535, description = "NatNet command port")]
    pub command_port: u16,
    /// NatNet data port on the server.
    #[param(min = 1, max = 65535, description = "NatNet data port")]
    pub data_port: u16,
    /// `multicast` or `unicast`.
    #[param(description = "read-only data delivery mode")]
    pub delivery: String,
    /// Required multicast group; empty only for unicast.
    #[param(description = "validated multicast group")]
    pub multicast_group: String,
    /// Explicit MODELDEF rigid-body name.
    #[param(description = "unique rigid-body name")]
    pub body_name: String,
    /// Deployment provenance label.
    #[param(description = "deployment provenance label")]
    pub deployment: String,
    /// Expected number of source frames per second.
    #[param(min = 0.000001, max = 10000.0, description = "declared source rate")]
    pub nominal_rate_hz: f64,
}

/// Clock declaration and bounded model cadence.
#[derive(ConfigSchema, Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct ClockConfig {
    /// Provenance marker for corrected recorded observation/sample stamps.
    #[param(description = "corrected AUGASES v1 stamp provenance")]
    pub stamp_provenance: String,
    /// Hardware synchronization 1-sigma bound, seconds.
    #[param(
        min = 0.000000001,
        max = 60.0,
        unit = "s",
        description = "sync standard deviation"
    )]
    pub sync_sigma_secs: f64,
    /// One-way arrival-only latency bound, seconds.
    #[param(
        min = 0.000000001,
        max = 60.0,
        unit = "s",
        description = "one-way arrival latency bound"
    )]
    pub latency_bound_secs: f64,
    /// Maximum number of samples in the clock estimator window.
    #[param(min = 1, max = 65536, description = "clock estimator window")]
    pub window: usize,
    /// Number of accepted frames between clock-model snapshots.
    #[param(min = 1, max = 65536, description = "clock-model snapshot cadence")]
    pub epoch_frames: usize,
    /// Observed tier captured by the facade before the session header is
    /// written. Zero means an input-only config, never a recorded session.
    #[param(description = "observed source clock tier")]
    pub observed_tier: u8,
    /// Observed basis, including an explicit fallback reason when no offset
    /// was estimable. Empty means an input-only config.
    #[param(description = "observed clock correction basis")]
    pub observed_basis: String,
    /// Observed stamp uncertainty in seconds. Zero means an input-only config.
    #[param(description = "stamp standard deviation")]
    pub observed_sigma_secs: f64,
}

/// Body identity and hull association.
#[derive(ConfigSchema, Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct BodyConfig {
    /// Body name, repeated for recorded identity readability.
    #[param(description = "selected MODELDEF body name")]
    pub name: String,
    /// Resolved wire id. Zero is allowed only before live resolution.
    #[param(max = 4294967295, description = "resolved nonnegative body id")]
    pub id: u32,
    /// Hull label.
    #[param(description = "hull identity label")]
    pub hull_label: String,
}

/// Dynamic hull declaration.
#[derive(ConfigSchema, Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct HullConfig {
    /// Half extents in body coordinates, metres.
    #[param(description = "positive body-frame half-extents in metres")]
    pub half_extents: [f64; 3],
    /// Fixed margin, metres.
    #[param(min = 0.0, max = 100.0, unit = "m", description = "hull margin")]
    pub margin_m: f64,
    /// Geometry error, metres.
    #[param(
        min = 0.0,
        max = 100.0,
        unit = "m",
        description = "hull geometry error"
    )]
    pub hull_error_m: f64,
    /// Multiplier applied to hull uncertainty when computing coverage.
    #[param(min = 1.0, max = 100.0, description = "hull sigma multiplier")]
    pub k_sigma: f64,
    /// Maximum time between hull-motion sub-steps, in milliseconds.
    #[param(min = 1, max = 60000, unit = "ms", description = "hull sub-step")]
    pub max_substep_ms: u64,
    /// Maximum sub-steps per plan. The maximum is
    /// `auga_fusion::dynamics::HullPolicyParams::MAX_SUBSTEPS`, the bound the
    /// hull policy enforces when it is built.
    #[param(min = 1, max = 1000000, description = "hull sub-step cap")]
    pub max_substeps: u32,
    /// Policy for pose gaps. Currently `drop_coverage`.
    #[param(description = "pose-gap policy")]
    pub gap_policy: String,
    /// Occupied weight in Q0.16.
    #[param(max = 65536, description = "occupied suppression factor")]
    pub occupied_weight_q16: u32,
}

/// Pose interpolation and declared motion envelope.
#[derive(ConfigSchema, Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct PoseConfig {
    /// Maximum interpolation/extrapolation interval, milliseconds.
    #[param(min = 1, max = 60000, unit = "ms", description = "pose buffer reach")]
    pub max_extrapolation_ms: u64,
    /// Translational speed, metres per second.
    #[param(
        min = 0.000001,
        max = 10000.0,
        unit = "m/s",
        description = "maximum speed"
    )]
    pub max_speed_m_s: f64,
    /// Angular speed, radians per second.
    #[param(
        min = 0.000001,
        max = 10000.0,
        unit = "rad/s",
        description = "maximum angular rate"
    )]
    pub max_angular_rate_rad_s: f64,
    /// Translational acceleration, metres per second squared.
    #[param(
        min = 0.000001,
        max = 100000.0,
        unit = "m/s2",
        description = "maximum acceleration"
    )]
    pub max_acceleration_m_s2: f64,
    /// Angular acceleration, radians per second squared.
    #[param(
        min = 0.000001,
        max = 100000.0,
        unit = "rad/s2",
        description = "maximum angular acceleration"
    )]
    pub max_angular_acceleration_rad_s2: f64,
}

/// Health fold thresholds.
#[derive(ConfigSchema, Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct HealthConfig {
    /// Residual spike threshold, metres.
    #[param(
        min = 0.0,
        max = 100.0,
        unit = "m",
        description = "residual spike threshold"
    )]
    pub residual_spike_m: f64,
    /// Consecutive missing pose frames before degradation.
    #[param(min = 1, max = 1000000, description = "tracking gap threshold")]
    pub degraded_gap_frames: u64,
    /// Down-after duration, milliseconds.
    #[param(
        min = 1,
        max = 86400000,
        unit = "ms",
        description = "health down timeout"
    )]
    pub down_after_ms: u64,
    /// Maximum acceptable frame interval, milliseconds.
    #[param(
        min = 1,
        max = 86400000,
        unit = "ms",
        description = "health frame interval"
    )]
    pub max_frame_interval_ms: u64,
}

/// Calibration provenance. The content is recorded in the canonical config;
/// the session header separately carries any decoded `SensorMount` records.
#[derive(ConfigSchema, Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct CalibrationConfig {
    /// Artifact reference/path or explicit `none` marker.
    #[param(description = "calibration artifact reference")]
    pub reference: String,
    /// Canonical calibration content or digest.
    #[param(description = "calibration content or digest")]
    pub content: String,
    /// Lowercase BLAKE3 digest of the calibration section recorded in the
    /// AUGASES header.
    #[param(description = "calibration section BLAKE3 digest")]
    pub hash: String,
}

/// ROS compatibility view declaration.
#[derive(ConfigSchema, Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct RosConfig {
    /// ROS TF frame id.
    #[param(description = "ROS frame id")]
    pub frame_id: String,
    /// X coordinate of the DEM window origin.
    #[param(description = "DEM window minimum x")]
    pub window_x: i64,
    /// Y coordinate of the DEM window origin.
    #[param(description = "DEM window minimum y")]
    pub window_y: i64,
    /// Number of cells across the DEM window.
    #[param(min = 1, max = 4096, description = "DEM window width")]
    pub size_x: usize,
    /// Number of cells down the DEM window.
    #[param(min = 1, max = 4096, description = "DEM window height")]
    pub size_y: usize,
    /// Cell resolution in metres.
    #[param(
        min = 0.000001,
        max = 100.0,
        unit = "m",
        description = "DEM cell spacing"
    )]
    pub resolution_m: f64,
    /// Declared publication rate.
    #[param(
        min = 0.000001,
        max = 10000.0,
        unit = "Hz",
        description = "ROS output rate"
    )]
    pub rate_hz: f64,
}

/// Runtime and serialized-output limits.
#[derive(ConfigSchema, Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct RuntimeLimits {
    /// Maximum frames accepted during one run.
    #[param(min = 1, max = 10000000, description = "run frame bound")]
    pub max_frames: usize,
    /// Timeout for NatNet command and data traffic, in milliseconds.
    #[param(min = 1, max = 60000, unit = "ms", description = "transport timeout")]
    pub timeout_ms: u64,
    /// Maximum datagram buffer.
    #[param(min = 65507, max = 65507, description = "full IPv4 datagram bound")]
    pub max_datagram_bytes: usize,
    /// Maximum number of events recorded in a session.
    #[param(min = 1, max = 10000000, description = "session event bound")]
    pub max_events: usize,
    /// Maximum size of the encoded derived export, in bytes.
    #[param(min = 1, max = 1073741824, description = "export byte bound")]
    pub max_export_bytes: usize,
}

/// Negotiated protocol and MODELDEF identity.
#[derive(ConfigSchema, Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct IdentityConfig {
    /// Server application name.
    #[param(description = "negotiated server application")]
    pub application_name: String,
    /// Server application version.
    #[param(description = "negotiated server version")]
    pub server_version: String,
    /// Protocol version used for frame parsing.
    #[param(description = "negotiated NatNet protocol")]
    pub protocol_version: String,
    /// Negotiated server high-resolution clock frequency.
    #[param(description = "server clock frequency in ticks per second")]
    pub high_res_clock_frequency: u64,
    /// Hex BLAKE3 digest of MODELDEF bytes.
    #[param(description = "MODELDEF BLAKE3 digest")]
    pub modeldef_digest: String,
    /// Server endpoint as `ip:command_port`.
    #[param(description = "resolved command endpoint")]
    pub server_endpoint: String,
}

impl DeploymentConfig {
    /// Small complete configuration useful for loopback fixtures.
    #[must_use]
    pub fn example() -> Self {
        Self {
            source: SourceConfig {
                source_id: 1,
                interface: "127.0.0.1".to_owned(),
                server: "127.0.0.1".to_owned(),
                command_port: 1510,
                data_port: 1511,
                delivery: "unicast".to_owned(),
                multicast_group: String::new(),
                body_name: "fixture-body".to_owned(),
                deployment: "loopback-fixture".to_owned(),
                nominal_rate_hz: 120.0,
            },
            clock: ClockConfig {
                stamp_provenance: CORRECTED_STAMP_PROVENANCE.to_owned(),
                sync_sigma_secs: 0.001,
                latency_bound_secs: 0.010,
                window: 64,
                epoch_frames: 16,
                observed_tier: 0,
                observed_basis: String::new(),
                observed_sigma_secs: 0.0,
            },
            body: BodyConfig {
                name: "fixture-body".to_owned(),
                id: 0,
                hull_label: "fixture-hull".to_owned(),
            },
            hull: HullConfig {
                half_extents: [0.25, 0.15, 0.10],
                margin_m: 0.02,
                hull_error_m: 0.01,
                k_sigma: 3.0,
                max_substep_ms: 10,
                max_substeps: 1024,
                gap_policy: "drop_coverage".to_owned(),
                occupied_weight_q16: 0,
            },
            pose: PoseConfig {
                max_extrapolation_ms: 20,
                max_speed_m_s: 20.0,
                max_angular_rate_rad_s: 20.0,
                max_acceleration_m_s2: 20.0,
                max_angular_acceleration_rad_s2: 20.0,
            },
            health: HealthConfig {
                residual_spike_m: 0.01,
                degraded_gap_frames: 1,
                down_after_ms: 1000,
                max_frame_interval_ms: 100,
            },
            calibration: CalibrationConfig {
                reference: "none".to_owned(),
                content: "none".to_owned(),
                hash: blake3::hash(&[]).to_hex().to_string(),
            },
            ros: RosConfig {
                frame_id: "map".to_owned(),
                window_x: 0,
                window_y: 0,
                size_x: 2,
                size_y: 2,
                resolution_m: 0.1,
                rate_hz: 5.0,
            },
            limits: RuntimeLimits {
                max_frames: 120,
                timeout_ms: 1000,
                max_datagram_bytes: 65_507,
                max_events: 4096,
                max_export_bytes: 1 << 20,
            },
            identity: IdentityConfig {
                application_name: String::new(),
                server_version: String::new(),
                protocol_version: String::new(),
                high_res_clock_frequency: 0,
                modeldef_digest: String::new(),
                server_endpoint: String::new(),
            },
        }
    }

    /// Parses and validates a deployment TOML string.
    pub fn from_toml(input: &str) -> Result<Self, ConfigError> {
        let config: Self = from_toml_str(input)?;
        config
            .validate_operational()
            .map_err(|e| ConfigError::Parse(e.to_string()))?;
        Ok(config)
    }

    /// Canonical TOML after schema and operational validation.
    pub fn canonical_toml(&self) -> Result<String, ConfigError> {
        self.validate_operational()
            .map_err(|e| ConfigError::Parse(e.to_string()))?;
        to_canonical_toml(self)
    }

    /// Config hash over the canonical TOML.
    pub fn config_hash(&self) -> Result<ConfigHash, ConfigError> {
        self.validate_operational()
            .map_err(|error| ConfigError::Parse(error.to_string()))?;
        ConfigHash::of(self)
    }

    /// Validates values that the derive schema cannot express (addresses,
    /// finite arrays, delivery choice and identity coherence).
    pub fn validate_operational(&self) -> Result<(), TransportError> {
        let interface: Ipv4Addr = self
            .source
            .interface
            .parse()
            .map_err(|_| TransportError::InvalidConfig("source.interface must be IPv4"))?;
        let server: Ipv4Addr = self
            .source
            .server
            .parse()
            .map_err(|_| TransportError::InvalidConfig("source.server must be IPv4"))?;
        let delivery = self.source.delivery.as_str();
        let group = if self.source.multicast_group.is_empty() {
            None
        } else {
            Some(self.source.multicast_group.parse().map_err(|_| {
                TransportError::InvalidConfig("source.multicast_group must be IPv4")
            })?)
        };
        if delivery != "multicast" && delivery != "unicast" {
            return Err(TransportError::InvalidConfig(
                "source.delivery must be multicast or unicast",
            ));
        }
        if self.source.command_port == 0 || self.source.data_port == 0 {
            return Err(TransportError::InvalidConfig(
                "source command/data ports must be nonzero",
            ));
        }
        if interface.is_unspecified() || interface.is_multicast() || interface.is_broadcast() {
            return Err(TransportError::InvalidConfig(
                "source.interface must be a specific unicast IPv4 address",
            ));
        }
        if server.is_unspecified() || server.is_multicast() || server.is_broadcast() {
            return Err(TransportError::InvalidConfig(
                "source.server must be a specific unicast IPv4 address",
            ));
        }
        if self.source.command_port == self.source.data_port {
            return Err(TransportError::InvalidConfig(
                "command and data ports must differ",
            ));
        }
        if delivery == "multicast" && group.is_none() {
            return Err(TransportError::InvalidConfig(
                "multicast delivery requires source.multicast_group",
            ));
        }
        if delivery == "unicast" && group.is_some() {
            return Err(TransportError::InvalidConfig(
                "unicast delivery must not declare source.multicast_group",
            ));
        }
        if group.is_some_and(|address: Ipv4Addr| !address.is_multicast()) {
            return Err(TransportError::InvalidConfig(
                "source.multicast_group must be multicast",
            ));
        }
        if self.source.body_name.is_empty() || self.body.name.is_empty() {
            return Err(TransportError::InvalidConfig(
                "body names must not be empty",
            ));
        }
        if self.source.body_name != self.body.name {
            return Err(TransportError::InvalidConfig(
                "source.body_name and body.name must match",
            ));
        }
        if self.body.hull_label.is_empty() || self.ros.frame_id.is_empty() {
            return Err(TransportError::InvalidConfig(
                "hull_label and ros.frame_id must not be empty",
            ));
        }
        #[cfg(feature = "ros")]
        {
            let cells = self.ros.size_x.checked_mul(self.ros.size_y).ok_or(
                TransportError::InvalidConfig("ROS grid cell count overflows"),
            )?;
            if cells > auga_io::ros::grid_map::MAX_GRID_MAP_CELLS {
                return Err(TransportError::InvalidConfig(
                    "ROS grid cell count exceeds encoder limit",
                ));
            }
        }
        if self.hull.gap_policy != "drop_coverage" {
            return Err(TransportError::InvalidConfig(
                "hull.gap_policy must be drop_coverage",
            ));
        }
        if !self.clock.sync_sigma_secs.is_finite()
            || self.clock.sync_sigma_secs <= 0.0
            || !self.clock.latency_bound_secs.is_finite()
            || self.clock.latency_bound_secs <= 0.0
            || self.clock.window == 0
            || self.clock.epoch_frames == 0
        {
            return Err(TransportError::InvalidConfig(
                "clock declarations must be finite, positive and bounded",
            ));
        }
        if !self.clock.observed_sigma_secs.is_finite() || self.clock.observed_sigma_secs < 0.0 {
            return Err(TransportError::InvalidConfig(
                "observed clock uncertainty must be finite and nonnegative",
            ));
        }
        if self.hull.half_extents.iter().any(|v| {
            let extent_f32 = *v as f32;
            !v.is_finite() || *v <= 0.0 || !extent_f32.is_finite() || extent_f32 <= 0.0
        }) || !self.hull.margin_m.is_finite()
            || !self.hull.hull_error_m.is_finite()
            || !self.hull.k_sigma.is_finite()
            || self.hull.k_sigma < 1.0
        {
            return Err(TransportError::InvalidConfig(
                "hull geometry must be finite and positive",
            ));
        }
        if self.calibration.reference.is_empty()
            || self.calibration.content.is_empty()
            || self.calibration.hash.is_empty()
        {
            return Err(TransportError::InvalidConfig(
                "calibration reference/content/hash must be present",
            ));
        }
        if self.calibration.hash.len() != 64
            || !self.calibration.hash.bytes().all(|b| b.is_ascii_hexdigit())
            || self
                .calibration
                .hash
                .bytes()
                .any(|b| b.is_ascii_uppercase())
        {
            return Err(TransportError::InvalidConfig(
                "calibration.hash must be 64 lowercase hex characters",
            ));
        }
        if self.calibration.content == "none"
            && self.calibration.hash != blake3::hash(&[]).to_hex().to_string()
        {
            return Err(TransportError::InvalidConfig(
                "empty calibration content must hash the empty session section",
            ));
        }
        if self.identity.modeldef_digest.is_empty() {
            // Input configs intentionally omit negotiated identity. A
            // recorded config is checked by `validate_recorded_identity`.
        } else if self.identity.modeldef_digest.len() != 64
            || !self
                .identity
                .modeldef_digest
                .bytes()
                .all(|b| b.is_ascii_hexdigit())
            || self
                .identity
                .modeldef_digest
                .bytes()
                .any(|b| b.is_ascii_uppercase())
        {
            return Err(TransportError::InvalidConfig(
                "identity.modeldef_digest must be 64 hex characters",
            ));
        }
        let _ = (interface, server);
        Ok(())
    }

    /// Replaces the negotiated identity in a copy for a recorded run.
    #[must_use]
    pub fn with_identity(mut self, identity: &NatNetIdentity) -> Self {
        self.body.id = identity.body_id;
        self.body.name.clone_from(&identity.body_name);
        self.source.body_name.clone_from(&identity.body_name);
        self.identity = IdentityConfig {
            application_name: identity.application_name.clone(),
            server_version: identity.server_version.clone(),
            protocol_version: identity.protocol_version.clone(),
            high_res_clock_frequency: identity.high_res_clock_frequency,
            modeldef_digest: identity
                .modeldef_digest
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect(),
            server_endpoint: identity.server.to_string(),
        };
        self
    }

    /// Replaces input-only clock fields with the report observed on the
    /// first accepted frame. The report remains facade-owned provenance; the
    /// frozen AUGASES v1 `SessionEvent::Clock` carries only its model.
    #[must_use]
    pub fn with_clock_report(mut self, report: &SourceClockReport) -> Self {
        self.clock.observed_tier = report.tier.number();
        self.clock.observed_basis = clock_basis_label(report);
        self.clock.observed_sigma_secs = report.stamp_std_dev.get();
        self
    }

    /// Validates that a replay config carries negotiated identity and matches
    /// the selected body.
    pub fn validate_recorded_identity(&self) -> Result<(), TransportError> {
        self.validate_operational()?;
        if self.clock.stamp_provenance != CORRECTED_STAMP_PROVENANCE {
            return Err(TransportError::InvalidConfig(
                "recorded config lacks corrected-stamp provenance marker",
            ));
        }
        if !(1..=3).contains(&self.clock.observed_tier)
            || self.clock.observed_basis.is_empty()
            || !self.clock.observed_sigma_secs.is_finite()
            || self.clock.observed_sigma_secs <= 0.0
        {
            return Err(TransportError::InvalidConfig(
                "recorded config lacks clock fallback/uncertainty evidence",
            ));
        }
        validate_clock_basis(self.clock.observed_tier, &self.clock.observed_basis)?;
        if self.identity.application_name.is_empty()
            || self.identity.server_version.is_empty()
            || self.identity.protocol_version.is_empty()
            || self.identity.server_endpoint.is_empty()
            || self.identity.modeldef_digest.len() != 64
        {
            return Err(TransportError::InvalidConfig(
                "recorded config lacks negotiated NatNet identity",
            ));
        }
        let endpoint: SocketAddrV4 = self
            .identity
            .server_endpoint
            .parse()
            .map_err(|_| TransportError::InvalidConfig("identity.server_endpoint"))?;
        if endpoint.ip().is_unspecified()
            || endpoint.ip().is_multicast()
            || endpoint.ip().is_broadcast()
            || endpoint.port() == 0
        {
            return Err(TransportError::InvalidConfig(
                "identity.server_endpoint must be a specific unicast endpoint",
            ));
        }
        let source_server: Ipv4Addr = self
            .source
            .server
            .parse()
            .map_err(|_| TransportError::InvalidConfig("source.server"))?;
        if *endpoint.ip() != source_server || endpoint.port() != self.source.command_port {
            return Err(TransportError::InvalidConfig(
                "identity.server_endpoint does not match source",
            ));
        }
        Ok(())
    }

    pub fn validate_recorded_calibration(
        &self,
        calibration_hash: &SessionHash,
    ) -> Result<(), TransportError> {
        if self.calibration.content != "none" {
            return Err(TransportError::InvalidConfig(
                "calibration content must be the explicit none marker",
            ));
        }
        let expected = blake3::hash(&[]);
        let expected_hex = expected.to_hex().to_string();
        if self.calibration.hash != expected_hex
            || calibration_hash.as_bytes() != expected.as_bytes()
        {
            return Err(TransportError::InvalidConfig(
                "calibration content/hash does not match session header",
            ));
        }
        Ok(())
    }
}

fn clock_basis_label(report: &SourceClockReport) -> String {
    match report.basis {
        OffsetBasis::HardwareSync => "hardware_sync".to_owned(),
        OffsetBasis::MinDelayEnvelope(_) => "min_delay_envelope".to_owned(),
        OffsetBasis::FiducialAlignment(_) => "fiducial_alignment".to_owned(),
        OffsetBasis::Unestimated(reason) => {
            let suffix = match reason {
                Unestimable::NoSourceStamp => "no_source_stamp",
                Unestimable::DegenerateScatter => "degenerate_scatter",
                Unestimable::InsufficientSamples { .. } => "insufficient_samples",
                Unestimable::ZeroSourceSpan => "zero_source_span",
                Unestimable::NonFiniteStamp => "non_finite_stamp",
                Unestimable::MappingOutOfRange => "mapping_out_of_range",
                Unestimable::FiducialNotConverged(_) => "fiducial_not_converged",
                _ => "unknown",
            };
            format!("unestimated:{suffix}")
        }
        _ => "unknown".to_owned(),
    }
}

fn validate_clock_basis(tier: u8, basis: &str) -> Result<(), TransportError> {
    let valid = match basis {
        "hardware_sync" => tier == ClockTier::HardwareSync.number(),
        "min_delay_envelope" => tier == ClockTier::SourceClock.number(),
        "fiducial_alignment" => tier == ClockTier::ArrivalOnly.number(),
        value if value.starts_with("unestimated:") => {
            let reason = value.trim_start_matches("unestimated:");
            match tier {
                tier if tier == ClockTier::SourceClock.number() => matches!(
                    reason,
                    "insufficient_samples"
                        | "zero_source_span"
                        | "non_finite_stamp"
                        | "mapping_out_of_range"
                ),
                tier if tier == ClockTier::ArrivalOnly.number() => matches!(
                    reason,
                    "no_source_stamp" | "degenerate_scatter" | "fiducial_not_converged"
                ),
                _ => false,
            }
        }
        _ => false,
    };
    if valid {
        Ok(())
    } else {
        Err(TransportError::InvalidConfig(
            "recorded clock basis does not match its tier",
        ))
    }
}

#[cfg(test)]
mod clock_basis_tests {
    use super::{DeploymentConfig, clock_basis_label, validate_clock_basis};
    use auga_core::{ClockModel, Duration, PositiveFinite, Probability, SourceId, Timestamp};
    use auga_io::clock::fiducial::FiducialEstimate;
    use auga_io::clock::{ClockTier, EnvelopeFit, OffsetBasis, SourceClockReport, Unestimable};
    use auga_io::{AlignmentFailure, NatNetIdentity, TransportError};
    use std::net::{Ipv4Addr, SocketAddrV4};

    fn report(tier: ClockTier, basis: OffsetBasis) -> SourceClockReport {
        SourceClockReport {
            source: SourceId::new(1),
            tier,
            basis,
            stamp_std_dev: PositiveFinite::new(0.001).expect("positive sigma"),
            model: ClockModel {
                offset: Duration::ZERO,
                drift_ppm: 0.0,
                confidence: Probability::new(0.5).expect("valid probability"),
                updated: Timestamp::ORIGIN,
            },
        }
    }

    fn recorded_config() -> DeploymentConfig {
        let identity = NatNetIdentity {
            application_name: "Motive".to_owned(),
            server_version: "1.0".to_owned(),
            protocol_version: "4.0".to_owned(),
            high_res_clock_frequency: 1_000_000,
            server: SocketAddrV4::new(Ipv4Addr::LOCALHOST, 1510),
            modeldef_digest: [0; 32],
            body_name: "fixture-body".to_owned(),
            body_id: 1,
        };
        DeploymentConfig::example().with_identity(&identity)
    }

    #[test]
    fn operational_config_rejects_invalid_observed_sigma_and_allows_zero() {
        for sigma in [f64::NAN, f64::INFINITY, -0.001] {
            let mut config = DeploymentConfig::example();
            config.clock.observed_sigma_secs = sigma;
            assert!(matches!(
                config.validate_operational(),
                Err(TransportError::InvalidConfig(_))
            ));
        }

        let mut config = DeploymentConfig::example();
        config.clock.observed_sigma_secs = 0.0;
        assert!(config.validate_operational().is_ok());
    }

    #[test]
    fn recorded_identity_rejects_zero_observed_sigma() {
        let mut config = recorded_config();
        config.clock.observed_tier = ClockTier::ArrivalOnly.number();
        config.clock.observed_basis = "unestimated:no_source_stamp".to_owned();
        config.clock.observed_sigma_secs = 0.0;
        assert!(matches!(
            config.validate_recorded_identity(),
            Err(TransportError::InvalidConfig(_))
        ));
    }

    #[test]
    fn hull_half_extents_must_fit_finite_positive_f32() {
        for extent in [f64::from(f32::MAX) * 2.0, 1.0e-50] {
            let mut config = DeploymentConfig::example();
            config.hull.half_extents[0] = extent;
            assert!(matches!(
                config.validate_operational(),
                Err(TransportError::InvalidConfig(_))
            ));
        }

        let mut config = DeploymentConfig::example();
        config.hull.half_extents[0] = f64::from(f32::MAX);
        assert!(config.validate_operational().is_ok());
    }

    #[cfg(feature = "ros")]
    #[test]
    fn ros_grid_dimensions_respect_the_public_encoder_cell_limit() {
        let mut config = DeploymentConfig::example();
        config.ros.size_x = 4096;
        config.ros.size_y = auga_io::ros::grid_map::MAX_GRID_MAP_CELLS / 4096;
        assert!(config.validate_operational().is_ok());

        config.ros.size_y += 1;
        assert!(matches!(
            config.validate_operational(),
            Err(TransportError::InvalidConfig(_))
        ));

        config.ros.size_x = usize::MAX;
        config.ros.size_y = 2;
        assert!(matches!(
            config.validate_operational(),
            Err(TransportError::InvalidConfig(_))
        ));
    }

    #[test]
    fn clock_reports_map_to_recorded_labels_and_validate() {
        let fit = EnvelopeFit {
            min_delay_secs: 0.0,
            drift: 0.0,
            reference_secs: 0.0,
            samples: 2,
            support: [0, 1],
            support_sensitivity_secs: 0.0,
            span_secs: 1.0,
        };
        let fiducial = FiducialEstimate {
            offset_secs: 0.0,
            sigma_secs: 0.001,
            observations: 1,
            reduced_chi_squared: 0.0,
            curvature: 1.0,
        };
        let mappings = [
            (
                ClockTier::HardwareSync,
                OffsetBasis::HardwareSync,
                "hardware_sync",
            ),
            (
                ClockTier::SourceClock,
                OffsetBasis::MinDelayEnvelope(fit),
                "min_delay_envelope",
            ),
            (
                ClockTier::ArrivalOnly,
                OffsetBasis::FiducialAlignment(fiducial),
                "fiducial_alignment",
            ),
            (
                ClockTier::ArrivalOnly,
                OffsetBasis::Unestimated(Unestimable::NoSourceStamp),
                "unestimated:no_source_stamp",
            ),
            (
                ClockTier::ArrivalOnly,
                OffsetBasis::Unestimated(Unestimable::DegenerateScatter),
                "unestimated:degenerate_scatter",
            ),
            (
                ClockTier::SourceClock,
                OffsetBasis::Unestimated(Unestimable::InsufficientSamples { have: 1, need: 2 }),
                "unestimated:insufficient_samples",
            ),
            (
                ClockTier::SourceClock,
                OffsetBasis::Unestimated(Unestimable::ZeroSourceSpan),
                "unestimated:zero_source_span",
            ),
            (
                ClockTier::SourceClock,
                OffsetBasis::Unestimated(Unestimable::NonFiniteStamp),
                "unestimated:non_finite_stamp",
            ),
            (
                ClockTier::SourceClock,
                OffsetBasis::Unestimated(Unestimable::MappingOutOfRange),
                "unestimated:mapping_out_of_range",
            ),
            (
                ClockTier::ArrivalOnly,
                OffsetBasis::Unestimated(Unestimable::FiducialNotConverged(
                    AlignmentFailure::ObjectiveFlat,
                )),
                "unestimated:fiducial_not_converged",
            ),
        ];

        for (tier, basis, expected) in mappings {
            let report = report(tier, basis);
            assert_eq!(clock_basis_label(&report), expected);

            let config = recorded_config().with_clock_report(&report);
            assert_eq!(config.clock.observed_tier, tier.number());
            assert_eq!(config.clock.observed_basis, expected);
            config
                .validate_recorded_identity()
                .expect("clock report produces a valid recorded config");
        }
    }

    #[test]
    fn unestimated_clock_reasons_match_their_provenance_tier() {
        for reason in [
            "insufficient_samples",
            "zero_source_span",
            "non_finite_stamp",
            "mapping_out_of_range",
        ] {
            assert!(validate_clock_basis(2, &format!("unestimated:{reason}")).is_ok());
        }
        for reason in [
            "no_source_stamp",
            "degenerate_scatter",
            "fiducial_not_converged",
        ] {
            assert!(validate_clock_basis(3, &format!("unestimated:{reason}")).is_ok());
        }
    }

    #[test]
    fn unestimated_reasons_from_the_wrong_tier_are_rejected() {
        for (tier, reason) in [
            (2, "no_source_stamp"),
            (2, "degenerate_scatter"),
            (2, "fiducial_not_converged"),
            (3, "insufficient_samples"),
            (3, "zero_source_span"),
            (3, "non_finite_stamp"),
            (3, "mapping_out_of_range"),
            (1, "no_source_stamp"),
        ] {
            assert!(matches!(
                validate_clock_basis(tier, &format!("unestimated:{reason}")),
                Err(TransportError::InvalidConfig(_))
            ));
        }
    }
}

#[cfg(test)]
mod hull_schema_tests {
    use super::{DeploymentConfig, HullConfig};
    use auga_core::config::{ConfigError, ConfigSchema};
    use auga_fusion::dynamics::HullPolicyParams;

    /// The schema bound and the fusion policy bound are one number: a value
    /// the config accepts is never refused when the policy is built.
    #[test]
    fn max_substeps_schema_bound_is_the_hull_policy_bound() {
        let schema = HullConfig::schema();
        let spec = schema
            .params
            .iter()
            .find(|param| param.name == "max_substeps")
            .expect("hull.max_substeps is a schema parameter");
        let max: u32 = spec
            .max
            .expect("hull.max_substeps declares a maximum")
            .parse()
            .expect("the maximum is a u32 literal");
        assert_eq!(max, HullPolicyParams::MAX_SUBSTEPS);

        let mut config = DeploymentConfig::example();
        config.hull.max_substeps = HullPolicyParams::MAX_SUBSTEPS;
        assert!(config.validate().is_ok());
        config.hull.max_substeps = HullPolicyParams::MAX_SUBSTEPS + 1;
        assert!(matches!(
            config.validate(),
            Err(ConfigError::OutOfRange { path, .. }) if path == "hull.max_substeps"
        ));
    }

    #[test]
    fn occupied_weight_accepts_exact_unity_response() {
        let mut config = DeploymentConfig::example();
        config.hull.occupied_weight_q16 = 65_536;
        assert!(config.validate().is_ok());
    }
}

#[cfg(test)]
mod config_hash_tests {
    use super::DeploymentConfig;

    #[test]
    fn config_hash_rejects_operationally_invalid_config() {
        let mut config = DeploymentConfig::example();
        config.source.interface = "not-an-ipv4-address".to_owned();

        assert!(config.canonical_toml().is_err());
        assert!(config.config_hash().is_err());
    }
}
