//! Deterministic replay and facade-owned `AUGAEXP/1` products.
//!
//! Replay consumes only the corrected timestamps and raw observations in an
//! `AUGASES` stream. It never reruns the live clock estimator and never trusts
//! a derived result from the input bytes.

use std::fmt;

use auga_core::config::{ConfigHash, from_toml_str};
use auga_core::hull::{BoxShape, GeometryProvenance, Hull, HullPart, InflationPolicy, Primitive};
use auga_core::{
    Body, BodyId, Capability, CapabilitySet, DeviceProvenance, Duration, PoseBuffer, PoseSource,
    PositiveFinite, SessionEvent, SourceDescriptor, SourceId, Timestamp, World,
};
use auga_fusion::dynamics::{GapPolicy, HullMask, HullPolicyParams, MocapHull};
use auga_io::clock::confidence_from_sigma;
use auga_io::mocap::health::{
    BodyHealth, FrameContinuity, HealthReasons, MarkerCount, MocapHealthMonitor, Residual,
    SourceMocapHealth, TrackingValidity,
};
use auga_io::session::{SessionHash, SessionReplayer, stream_hash};

use crate::config::DeploymentConfig;

#[cfg(feature = "ros")]
use auga_core::UnobservedReason;
#[cfg(feature = "ros")]
use auga_core::{DemCell, DemColumn};
#[cfg(feature = "ros")]
use auga_io::ros::{
    DemWindow, cdr, cloud::point_cloud2, diagnostics, grid_map, header, msg::DiagnosticStatus,
    sink::RosMessage,
};

/// Replay/product failure. Invalid provenance and empty positive-oracle
/// products are refused rather than replaced with fabricated defaults.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ExportError {
    /// Session container failed integrity/format validation.
    #[error("session input refused: {0}")]
    Session(String),
    /// Config parse, canonicalization or hash mismatch.
    #[error("recorded deployment config refused: {0}")]
    Config(String),
    /// Raw event stream does not prove the required replay products.
    #[error("replay evidence refused: {0}")]
    Evidence(&'static str),
    /// Pipeline assembly failed.
    #[error("pipeline assembly failed: {0}")]
    Pipeline(String),
    /// ROS output could not be represented.
    #[cfg(feature = "ros")]
    #[error("ROS compatibility encoding failed: {0}")]
    Ros(String),
    /// A bounded export exceeds the configured byte limit.
    #[error("export exceeds configured byte limit {limit} bytes")]
    ExportLimit {
        /// Configured maximum export bytes.
        limit: usize,
    },
}

/// One deterministic family of materialized records.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProductFamily {
    /// Family tag in `AUGAEXP/1`.
    pub tag: u8,
    /// Canonical materialized records.
    pub records: Vec<u8>,
    /// Domain-separated BLAKE3 digest of `records`.
    pub hash: [u8; 32],
    /// Number of logical records.
    pub count: u64,
}

impl ProductFamily {
    fn new(
        tag: u8,
        domain: &'static [u8],
        records: Vec<u8>,
        count: usize,
    ) -> Result<Self, ExportError> {
        let mut h = blake3::Hasher::new();
        h.update(domain);
        h.update(&[0]);
        h.update(&records);
        Ok(Self {
            tag,
            records,
            hash: *h.finalize().as_bytes(),
            count: u64::try_from(count)
                .map_err(|_| ExportError::Pipeline("record count overflow".to_owned()))?,
        })
    }
}

/// Facade-owned ROS artifacts. The typed messages remain available for tests;
/// the export hashes and writes the existing CDR envelopes.
#[cfg(feature = "ros")]
#[derive(Debug, Clone, PartialEq)]
pub struct RosProducts {
    /// Unobserved grid-map message.
    pub grid_map: RosMessage,
    /// Empty terrain point cloud.
    pub point_cloud: RosMessage,
    /// Nonempty diagnostic array.
    pub diagnostics: RosMessage,
    /// Serialized CDR envelopes in stable family order.
    pub serialized: Vec<Vec<u8>>,
}

/// All recomputed replay products and their deterministic export image.
#[derive(Debug, Clone, PartialEq)]
pub struct ReplayProducts {
    /// Recorded config hash.
    pub config_hash: ConfigHash,
    /// Canonical raw event stream hash.
    pub session_hash: SessionHash,
    /// Materialized pose records.
    pub poses: ProductFamily,
    /// Materialized exclusion/gap records.
    pub exclusions: ProductFamily,
    /// Materialized health report records.
    pub health: ProductFamily,
    /// Facade-owned clock tier/basis/uncertainty evidence carried in the
    /// health family. This avoids extending AUGASES v1 events.
    pub clock: ClockEvidence,
    /// Materialized ROS envelope records.
    pub ros: ProductFamily,
    /// Export package bytes.
    pub export: ExportBundle,
    /// Typed ROS outputs for oracle checks.
    #[cfg(feature = "ros")]
    pub ros_products: RosProducts,
}

/// Clock fallback/uncertainty evidence materialized by the facade.
#[derive(Debug, Clone, PartialEq)]
pub struct ClockEvidence {
    /// Observed tier number.
    pub tier: u8,
    /// Stable basis or `unestimated:<reason>` label.
    pub basis: String,
    /// Observed stamp uncertainty in seconds.
    pub stamp_std_dev_secs: f64,
}

impl ClockEvidence {
    fn from_config(config: &DeploymentConfig) -> Self {
        Self {
            tier: config.clock.observed_tier,
            basis: config.clock.observed_basis.clone(),
            stamp_std_dev_secs: config.clock.observed_sigma_secs,
        }
    }
}

/// Identity fields copied into the deterministic export header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportIdentity {
    /// Recorded source id.
    pub source_id: u32,
    /// Resolved rigid-body id.
    pub body_id: u32,
    /// Resolved rigid-body name.
    pub body_name: String,
    /// Negotiated NatNet protocol version.
    pub protocol_version: String,
    /// Negotiated server application name.
    pub application_name: String,
    /// Negotiated server version.
    pub server_version: String,
    /// Negotiated server high-resolution clock frequency.
    pub high_res_clock_frequency: u64,
    /// MODELDEF digest as canonical lower-case hexadecimal.
    pub modeldef_digest: String,
    /// Validated command endpoint.
    pub server_endpoint: String,
}

impl ExportIdentity {
    fn from_config(config: &DeploymentConfig) -> Self {
        Self {
            source_id: config.source.source_id,
            body_id: config.body.id,
            body_name: config.body.name.clone(),
            protocol_version: config.identity.protocol_version.clone(),
            application_name: config.identity.application_name.clone(),
            server_version: config.identity.server_version.clone(),
            high_res_clock_frequency: config.identity.high_res_clock_frequency,
            modeldef_digest: config.identity.modeldef_digest.clone(),
            server_endpoint: config.identity.server_endpoint.clone(),
        }
    }
}

/// Deterministic `AUGAEXP/1` package. The package contains identity and all
/// four materialized families, never a fabricated terrain surface.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportBundle {
    /// Export magic/version prefix.
    pub magic: [u8; 9],
    /// Config identity.
    pub config_hash: [u8; 32],
    /// Calibration/session identity.
    pub calibration_hash: [u8; 32],
    /// Canonical identity of the source AUGASES session.
    pub session_hash: [u8; 32],
    /// Resolved deployment identity.
    pub identity: ExportIdentity,
    /// Product families in fixed tag order.
    pub families: Vec<ProductFamily>,
    /// Full bounded package bytes.
    pub bytes: Vec<u8>,
}

impl ExportBundle {
    /// Builds the canonical package from four ordered families.
    pub fn new(
        config_hash: ConfigHash,
        calibration_hash: SessionHash,
        session_hash: SessionHash,
        config: &DeploymentConfig,
        mut families: Vec<ProductFamily>,
        max_bytes: usize,
    ) -> Result<Self, ExportError> {
        families.sort_by_key(|f| f.tag);
        if families.len() != 4 || families.windows(2).any(|pair| pair[0].tag == pair[1].tag) {
            return Err(ExportError::Pipeline(
                "export requires four unique families".to_owned(),
            ));
        }
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"AUGAEXP/1");
        bytes.extend_from_slice(&1_u32.to_le_bytes());
        bytes.extend_from_slice(config_hash.as_bytes());
        bytes.extend_from_slice(calibration_hash.as_bytes());
        bytes.extend_from_slice(session_hash.as_bytes());
        let identity = ExportIdentity::from_config(config);
        bytes.extend_from_slice(&identity.source_id.to_le_bytes());
        bytes.extend_from_slice(&identity.body_id.to_le_bytes());
        bytes.extend_from_slice(&identity.high_res_clock_frequency.to_le_bytes());
        for value in [
            &identity.body_name,
            &identity.protocol_version,
            &identity.application_name,
            &identity.server_version,
            &identity.modeldef_digest,
            &identity.server_endpoint,
        ] {
            let len = u32::try_from(value.len())
                .map_err(|_| ExportError::Pipeline("identity field is too long".to_owned()))?;
            bytes.extend_from_slice(&len.to_le_bytes());
            bytes.extend_from_slice(value.as_bytes());
        }
        if bytes.len() > max_bytes {
            return Err(ExportError::ExportLimit { limit: max_bytes });
        }
        let family_count = u32::try_from(families.len())
            .map_err(|_| ExportError::Pipeline("family count overflow".to_owned()))?;
        bytes.extend_from_slice(&family_count.to_le_bytes());
        for family in &families {
            bytes.push(family.tag);
            bytes.extend_from_slice(&family.count.to_le_bytes());
            bytes.extend_from_slice(&family.hash);
            let len = u64::try_from(family.records.len())
                .map_err(|_| ExportError::Pipeline("family byte length overflow".to_owned()))?;
            bytes.extend_from_slice(&len.to_le_bytes());
            bytes.extend_from_slice(&family.records);
            if bytes.len() > max_bytes {
                return Err(ExportError::ExportLimit { limit: max_bytes });
            }
        }
        Ok(Self {
            magic: *b"AUGAEXP/1",
            config_hash: *config_hash.as_bytes(),
            calibration_hash: *calibration_hash.as_bytes(),
            session_hash: *session_hash.as_bytes(),
            identity,
            families,
            bytes,
        })
    }
}

/// Replays a complete `AUGASES` byte image and recomputes all products.
pub fn replay_session(bytes: &[u8]) -> Result<ReplayProducts, ExportError> {
    let replayer = SessionReplayer::open(bytes).map_err(|e| ExportError::Session(e.to_string()))?;
    if !replayer.config_hash_matches_config() {
        return Err(ExportError::Config(
            "recorded config hash does not match recorded TOML".to_owned(),
        ));
    }
    let config = from_toml_str::<DeploymentConfig>(&replayer.header().config_toml)
        .map_err(|e| ExportError::Config(e.to_string()))?;
    config
        .validate_recorded_identity()
        .map_err(|e| ExportError::Config(e.to_string()))?;
    config
        .validate_recorded_calibration(&replayer.calibration_hash())
        .map_err(|e| ExportError::Config(e.to_string()))?;
    let canonical = config
        .canonical_toml()
        .map_err(|e| ExportError::Config(e.to_string()))?;
    if canonical != replayer.header().config_toml {
        return Err(ExportError::Config(
            "recorded config is not canonical TOML".to_owned(),
        ));
    }
    let config_hash = ConfigHash::of(&config).map_err(|e| ExportError::Config(e.to_string()))?;
    if config_hash != replayer.config_hash() {
        return Err(ExportError::Config(
            "recorded config hash mismatch".to_owned(),
        ));
    }

    let session_hash =
        stream_hash(replayer.events()).map_err(|e| ExportError::Session(e.to_string()))?;
    let source = SourceId::new(config.source.source_id);
    let body = BodyId::new(config.body.id);
    let descriptor = SourceDescriptor {
        source,
        provenance: DeviceProvenance {
            vendor: Some(config.identity.application_name.clone()),
            model: Some(config.identity.protocol_version.clone()),
            serial: None,
            firmware: Some(config.identity.server_version.clone()),
            deployment: Some(config.source.deployment.clone()),
        },
        capabilities: CapabilitySet::from_slice(&[
            Capability::OpticalTracking,
            Capability::Pose,
            Capability::Markers,
        ]),
        nominal_rate_hz: Some(
            PositiveFinite::new(config.source.nominal_rate_hz)
                .map_err(|e| ExportError::Pipeline(e.to_string()))?,
        ),
        calibration: Some(auga_core::CalibrationRef::new(
            config.calibration.reference.clone(),
        )),
    };
    let policy = auga_io::HealthPolicy::new(
        config.health.residual_spike_m,
        config.health.degraded_gap_frames,
        Duration::from_millis(config.health.down_after_ms as i64),
        Duration::from_millis(config.health.max_frame_interval_ms as i64),
    )
    .map_err(|e| ExportError::Pipeline(e.to_string()))?;
    let mut health_monitor = MocapHealthMonitor::new(&descriptor, policy)
        .map_err(|e| ExportError::Pipeline(e.to_string()))?;
    let mut poses = PoseBuffer::new()
        .with_max_extrapolation(Duration::from_millis(
            config.pose.max_extrapolation_ms as i64,
        ))
        .with_motion_envelope(
            PositiveFinite::new(config.pose.max_speed_m_s)
                .map_err(|e| ExportError::Pipeline(e.to_string()))?,
            PositiveFinite::new(config.pose.max_angular_rate_rad_s)
                .map_err(|e| ExportError::Pipeline(e.to_string()))?,
            PositiveFinite::new(config.pose.max_acceleration_m_s2)
                .map_err(|e| ExportError::Pipeline(e.to_string()))?,
            PositiveFinite::new(config.pose.max_angular_acceleration_rad_s2)
                .map_err(|e| ExportError::Pipeline(e.to_string()))?,
        );
    let mut pose_values: Vec<(BodyId, Timestamp, auga_core::Pose<Body, World>, f64)> = Vec::new();
    let mut first_stamp: Option<Timestamp> = None;
    let mut last_stamp: Option<Timestamp> = None;
    let mut clock_events = 0_usize;
    let mut first_clock_model: Option<auga_core::ClockModel> = None;
    let mut selected_valid = 0_usize;
    let mut pose_observations = 0_usize;
    for event in replayer.events() {
        match event {
            SessionEvent::Clock {
                source: clock_source,
                model,
            } => {
                if *clock_source != source {
                    return Err(ExportError::Evidence(
                        "clock snapshot source does not match recorded config",
                    ));
                }
                clock_events = clock_events.saturating_add(1);
                if first_clock_model.is_none() {
                    first_clock_model = Some(*model);
                }
            }
            SessionEvent::Observation(obs) => {
                if obs.source != source {
                    return Err(ExportError::Evidence(
                        "observation source does not match recorded config",
                    ));
                }
                if first_stamp.is_none_or(|stamp| obs.stamp < stamp) {
                    first_stamp = Some(obs.stamp);
                }
                if last_stamp.is_none_or(|stamp| obs.stamp > stamp) {
                    last_stamp = Some(obs.stamp);
                }
                health_monitor
                    .observe(obs)
                    .map_err(|e| ExportError::Pipeline(e.to_string()))?;
                if let auga_core::Payload::Poses(samples) = &obs.payload {
                    pose_observations = pose_observations.saturating_add(1);
                    if pose_observations > config.limits.max_frames {
                        return Err(ExportError::Evidence(
                            "replay pose frames exceed configured frame bound",
                        ));
                    }
                    for sample in samples {
                        if sample.stamp != obs.stamp {
                            return Err(ExportError::Evidence(
                                "pose sample stamp differs from containing corrected observation",
                            ));
                        }
                        if sample.body == body {
                            poses.ingest(*sample);
                            selected_valid = selected_valid.saturating_add(1);
                            pose_values.push((
                                sample.body,
                                sample.stamp,
                                sample.pose,
                                sample.mean_marker_error,
                            ));
                        }
                        if pose_values.len() > config.limits.max_events {
                            return Err(ExportError::Evidence(
                                "replay pose records exceed configured event bound",
                            ));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    if clock_events == 0 {
        return Err(ExportError::Evidence(
            "session has no recorded clock snapshot",
        ));
    }
    let clock_model =
        first_clock_model.ok_or(ExportError::Evidence("session has no usable clock model"))?;
    let expected_confidence = confidence_from_sigma(config.clock.observed_sigma_secs);
    if (clock_model.confidence.get() - expected_confidence.get()).abs() > 1.0e-12 {
        return Err(ExportError::Evidence(
            "clock uncertainty evidence disagrees with recorded clock model",
        ));
    }
    if config.clock.observed_basis.starts_with("unestimated:")
        && (clock_model.offset != Duration::ZERO || clock_model.drift_ppm != 0.0)
    {
        return Err(ExportError::Evidence(
            "fallback clock evidence carries an estimated offset",
        ));
    }
    if config.clock.observed_basis == "hardware_sync"
        && (clock_model.offset != Duration::ZERO || clock_model.drift_ppm != 0.0)
    {
        return Err(ExportError::Evidence(
            "hardware-sync evidence carries a non-identity clock correction",
        ));
    }
    if config.clock.observed_basis == "fiducial_alignment" && clock_model.drift_ppm != 0.0 {
        return Err(ExportError::Evidence(
            "fiducial clock evidence carries an unsupported drift correction",
        ));
    }
    if selected_valid == 0 {
        return Err(ExportError::Evidence(
            "session has no valid pose for the resolved body",
        ));
    }
    if pose_values.len() < 2 {
        return Err(ExportError::Evidence(
            "session has fewer than two valid pose records",
        ));
    }
    pose_values.sort_by_key(|(body, stamp, _, _)| (body.get(), stamp.as_nanos()));
    let pose_records = encode_pose_records(&pose_values);
    let poses_family = ProductFamily::new(1, b"AUGAEXP/1/poses", pose_records, pose_values.len())?;

    let hull_part = HullPart::new(
        config.body.hull_label.clone(),
        Primitive::Box(
            BoxShape::new(config.hull.half_extents)
                .map_err(|e| ExportError::Pipeline(e.to_string()))?,
        ),
        [0.0; 3],
        auga_core::Rotation::identity(),
        GeometryProvenance::Assumed,
    )
    .map_err(|e| ExportError::Pipeline(e.to_string()))?;
    let hull = Hull::new(
        body,
        config.body.hull_label.clone(),
        vec![hull_part],
        InflationPolicy::new(
            config.hull.margin_m,
            config.hull.hull_error_m,
            config.hull.k_sigma,
        )
        .map_err(|e| ExportError::Pipeline(e.to_string()))?,
    )
    .map_err(|e| ExportError::Pipeline(e.to_string()))?;
    let hulls = [hull];
    let params = HullPolicyParams::new(
        Duration::from_millis(config.hull.max_substep_ms as i64),
        config.hull.max_substeps,
        GapPolicy::DropCoverage,
        config.hull.occupied_weight_q16,
    )
    .map_err(|e| ExportError::Pipeline(e.to_string()))?;
    let (from, until) = match (first_stamp, last_stamp) {
        (Some(from), Some(until)) if until > from => (from, until),
        _ => {
            return Err(ExportError::Evidence(
                "session has no positive replay time window",
            ));
        }
    };
    let mut policy = MocapHull::new(&hulls, &poses, params);
    let mask = policy.plan(from, until);
    if mask.exclusions().is_empty() {
        return Err(ExportError::Evidence(
            "replay produced no time-indexed exclusion record",
        ));
    }
    let exclusion_records = encode_exclusion_records(&mask);
    let exclusion_count = mask.exclusions().len() + mask.uncovered().len();
    let exclusions_family = ProductFamily::new(
        2,
        b"AUGAEXP/1/exclusions",
        exclusion_records,
        exclusion_count,
    )?;

    let health_report = health_monitor.report();
    let clock = ClockEvidence::from_config(&config);
    let health_records = encode_health_records(&clock, &health_report)?;
    let health_family = ProductFamily::new(3, b"AUGAEXP/1/health", health_records, 1)?;

    finish_replay(
        &config,
        ReplayFinishInput {
            config_hash,
            session_hash,
            calibration_hash: replayer.calibration_hash(),
            clock,
            poses: poses_family,
            exclusions: exclusions_family,
            health: health_family,
        },
        until,
        &health_report,
    )
}

struct ReplayFinishInput {
    config_hash: ConfigHash,
    session_hash: SessionHash,
    calibration_hash: SessionHash,
    clock: ClockEvidence,
    poses: ProductFamily,
    exclusions: ProductFamily,
    health: ProductFamily,
}

#[cfg(feature = "ros")]
fn finish_replay(
    config: &DeploymentConfig,
    input: ReplayFinishInput,
    stamp: Timestamp,
    report: &SourceMocapHealth,
) -> Result<ReplayProducts, ExportError> {
    let (ros_products, ros_records) = build_ros_products(config, stamp, report)?;
    let ros = ProductFamily::new(
        4,
        b"AUGAEXP/1/ros-cdr",
        ros_records,
        ros_products.serialized.len(),
    )?;
    if ros.records.is_empty() {
        return Err(ExportError::Evidence("ROS product serialization is empty"));
    }
    let export = ExportBundle::new(
        input.config_hash,
        input.calibration_hash,
        input.session_hash,
        config,
        vec![
            input.poses.clone(),
            input.exclusions.clone(),
            input.health.clone(),
            ros.clone(),
        ],
        config.limits.max_export_bytes,
    )?;
    Ok(ReplayProducts {
        config_hash: input.config_hash,
        session_hash: input.session_hash,
        poses: input.poses,
        exclusions: input.exclusions,
        health: input.health,
        clock: input.clock,
        ros,
        export,
        ros_products,
    })
}

#[cfg(not(feature = "ros"))]
fn finish_replay(
    config: &DeploymentConfig,
    input: ReplayFinishInput,
    stamp: Timestamp,
    report: &SourceMocapHealth,
) -> Result<ReplayProducts, ExportError> {
    let _ = (
        input.config_hash,
        input.session_hash,
        input.calibration_hash,
        input.clock,
        input.poses,
        input.exclusions,
        input.health,
        config,
        stamp,
        report,
    );
    Err(ExportError::Evidence("ROS feature is required for export"))
}

fn encode_pose_records(
    values: &[(BodyId, Timestamp, auga_core::Pose<Body, World>, f64)],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 76);
    for (body, stamp, pose, residual) in values {
        out.extend_from_slice(&body.get().to_le_bytes());
        out.extend_from_slice(&stamp.as_nanos().to_le_bytes());
        for value in pose.translation() {
            out.extend_from_slice(&canonical_f64_bits(value).to_le_bytes());
        }
        for value in pose.rotation().quaternion() {
            out.extend_from_slice(&canonical_f64_bits(value).to_le_bytes());
        }
        out.extend_from_slice(&canonical_f64_bits(*residual).to_le_bytes());
    }
    out
}

fn encode_exclusion_records(mask: &HullMask) -> Vec<u8> {
    let mut out = Vec::new();
    for exclusion in mask.exclusions() {
        out.push(1);
        out.extend_from_slice(&exclusion.body.get().to_le_bytes());
        out.extend_from_slice(&exclusion.volume.from.as_nanos().to_le_bytes());
        out.extend_from_slice(&exclusion.volume.until.as_nanos().to_le_bytes());
        for value in exclusion.volume.volume.min() {
            out.extend_from_slice(&canonical_f32_bits(value).to_le_bytes());
        }
        for value in exclusion.volume.volume.max() {
            out.extend_from_slice(&canonical_f32_bits(value).to_le_bytes());
        }
        out.extend_from_slice(&canonical_f64_bits(exclusion.bridge_m).to_le_bytes());
        out.extend_from_slice(&canonical_f64_bits(exclusion.max_inflation_m).to_le_bytes());
    }
    for uncovered in mask.uncovered() {
        out.push(2);
        out.extend_from_slice(&uncovered.body.get().to_le_bytes());
        out.extend_from_slice(&uncovered.from.as_nanos().to_le_bytes());
        out.extend_from_slice(&uncovered.until.as_nanos().to_le_bytes());
        out.push(match uncovered.reason {
            auga_fusion::dynamics::UncoveredReason::PoseGap => 1,
            auga_fusion::dynamics::UncoveredReason::PoseExtrapolation => 2,
            auga_fusion::dynamics::UncoveredReason::UnknownBody => 3,
            auga_fusion::dynamics::UncoveredReason::PoseOther => 4,
            auga_fusion::dynamics::UncoveredReason::Bounds => 5,
            _ => 255,
        });
    }
    out
}

fn encode_health_records(
    clock: &ClockEvidence,
    report: &SourceMocapHealth,
) -> Result<Vec<u8>, ExportError> {
    let mut out = Vec::new();
    // Facade-owned clock evidence. `SessionEvent::Clock` stays AUGASES v1;
    // this materialized record preserves the tier, fallback basis and σ.
    out.extend_from_slice(b"CLK1");
    out.push(clock.tier);
    let basis_len = u32::try_from(clock.basis.len())
        .map_err(|_| ExportError::Pipeline("clock basis is too long".to_owned()))?;
    out.extend_from_slice(&basis_len.to_le_bytes());
    out.extend_from_slice(clock.basis.as_bytes());
    out.extend_from_slice(&canonical_f64_bits(clock.stamp_std_dev_secs).to_le_bytes());
    out.extend_from_slice(&report.source.get().to_le_bytes());
    encode_continuity(&mut out, report.continuity);
    encode_marker_count(&mut out, report.markers.total);
    encode_marker_count(&mut out, report.markers.labelled);
    encode_marker_count(&mut out, report.markers.unlabelled);
    put_opt_u64(
        &mut out,
        report
            .markers
            .distinct_labels_latest
            .map(|value| value as u64),
    );
    put_opt_i64(
        &mut out,
        report.markers.latest_stamp.map(Timestamp::as_nanos),
    );
    let body_count = u64::try_from(report.bodies.len())
        .map_err(|_| ExportError::Pipeline("health body count overflow".to_owned()))?;
    out.extend_from_slice(&body_count.to_le_bytes());
    for body in &report.bodies {
        encode_body_health(&mut out, body);
    }
    match report.state {
        None => out.push(0),
        Some(state) => {
            out.push(match state.state {
                auga_core::HealthState::Ok => 1,
                auga_core::HealthState::Degraded => 2,
                auga_core::HealthState::Down => 3,
            });
            out.extend_from_slice(&state.since.as_nanos().to_le_bytes());
        }
    }
    encode_reasons(&mut out, report.reasons);
    Ok(out)
}

fn encode_continuity(out: &mut Vec<u8>, c: FrameContinuity) {
    for value in [
        c.observations,
        c.frames,
        c.dropped,
        c.longest_drop_run,
        c.out_of_order,
        c.repeated,
        c.late_frames,
        c.foreign_payloads,
        c.duplicate_bodies,
    ] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    put_opt_u64(out, c.first_seq);
    put_opt_u64(out, c.last_seq);
    put_opt_i64(out, c.longest_interval.map(|d| d.as_nanos()));
}

fn encode_marker_count(out: &mut Vec<u8>, c: MarkerCount) {
    match c {
        MarkerCount::NeverReported => out.push(0),
        MarkerCount::Reported {
            latest,
            min,
            max,
            frames,
            empty_frames,
        } => {
            out.push(1);
            for value in [latest as u64, min as u64, max as u64, frames, empty_frames] {
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
    }
}

fn encode_body_health(out: &mut Vec<u8>, body: &BodyHealth) {
    out.extend_from_slice(&body.body.get().to_le_bytes());
    match body.validity {
        TrackingValidity::Valid { stamp, seq } => {
            out.push(1);
            out.extend_from_slice(&stamp.as_nanos().to_le_bytes());
            out.extend_from_slice(&seq.to_le_bytes());
        }
        TrackingValidity::Gap { frames, last_valid } => {
            out.push(2);
            out.extend_from_slice(&frames.to_le_bytes());
            out.extend_from_slice(&last_valid.as_nanos().to_le_bytes());
        }
    }
    for value in [
        body.pose_frames,
        body.valid_frames,
        body.gap_frames,
        body.longest_gap_frames,
        body.residual_spikes,
        body.malformed_residuals,
    ] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    encode_residual(out, body.residual);
    encode_residual(out, body.max_residual);
    out.extend_from_slice(&body.first_valid.as_nanos().to_le_bytes());
    out.extend_from_slice(&body.last_valid.as_nanos().to_le_bytes());
}

fn encode_residual(out: &mut Vec<u8>, residual: Residual) {
    match residual {
        Residual::Reported(value) => {
            out.push(1);
            out.extend_from_slice(&canonical_f64_bits(value).to_le_bytes());
        }
        Residual::Malformed(value) => {
            out.push(2);
            out.extend_from_slice(&canonical_f64_bits(value).to_le_bytes());
        }
        Residual::Absent => out.push(3),
    }
}

fn canonical_f64_bits(value: f64) -> u64 {
    if value.is_nan() {
        f64::NAN.to_bits()
    } else if value == 0.0 {
        0
    } else {
        value.to_bits()
    }
}

fn canonical_f32_bits(value: f32) -> u32 {
    if value.is_nan() {
        f32::NAN.to_bits()
    } else if value == 0.0 {
        0
    } else {
        value.to_bits()
    }
}

fn encode_reasons(out: &mut Vec<u8>, reasons: HealthReasons) {
    for value in [
        reasons.no_evidence,
        reasons.frame_drops,
        reasons.late_frame,
        reasons.out_of_order,
        reasons.tracking_gap,
        reasons.residual_spike,
        reasons.malformed_residual,
        reasons.pose_evidence_stale,
        reasons.marker_evidence_stale,
        reasons.foreign_payload,
    ] {
        out.push(u8::from(value));
    }
}

fn put_opt_u64(out: &mut Vec<u8>, value: Option<u64>) {
    match value {
        Some(value) => {
            out.push(1);
            out.extend_from_slice(&value.to_le_bytes());
        }
        None => out.push(0),
    }
}

fn put_opt_i64(out: &mut Vec<u8>, value: Option<i64>) {
    match value {
        Some(value) => {
            out.push(1);
            out.extend_from_slice(&value.to_le_bytes());
        }
        None => out.push(0),
    }
}

#[cfg(feature = "ros")]
fn build_ros_products(
    config: &DeploymentConfig,
    stamp: Timestamp,
    report: &SourceMocapHealth,
) -> Result<(RosProducts, Vec<u8>), ExportError> {
    let window = DemWindow::new(
        DemColumn::new(config.ros.window_x, config.ros.window_y),
        config.ros.size_x,
        config.ros.size_y,
        config.ros.resolution_m,
    )
    .map_err(|e| ExportError::Ros(e.to_string()))?;
    let mut cells = Vec::with_capacity(window.cells());
    for x in 0..config.ros.size_x {
        for y in 0..config.ros.size_y {
            cells.push((
                DemColumn::new(
                    config.ros.window_x + x as i64,
                    config.ros.window_y + y as i64,
                ),
                DemCell::Unobserved {
                    reason: UnobservedReason::NeverObserved,
                },
            ));
        }
    }
    let ros_header =
        header(stamp, &config.ros.frame_id).map_err(|e| ExportError::Ros(e.to_string()))?;
    let grid = grid_map(&window, &cells, ros_header.clone())
        .map_err(|e| ExportError::Ros(e.to_string()))?;
    let cloud = point_cloud2(&window, &cells, ros_header.clone())
        .map_err(|e| ExportError::Ros(e.to_string()))?;
    let census = auga_io::ros::census(&window, &cells);
    let health_status = DiagnosticStatus {
        level: auga_io::ros::msg::DIAGNOSTIC_OK,
        name: "mocap health".to_owned(),
        message: format!(
            "{} body health row(s), {} tracking frame(s)",
            report.bodies.len(),
            report.continuity.frames
        ),
        hardware_id: String::new(),
        values: vec![
            auga_io::ros::msg::KeyValue::new("body_rows", report.bodies.len().to_string()),
            auga_io::ros::msg::KeyValue::new(
                "tracking_frames",
                report.continuity.frames.to_string(),
            ),
        ],
    };
    let diagnostics = diagnostics::diagnostic_array(
        ros_header,
        vec![diagnostics::dem_status("DEM window", census), health_status],
    );
    let grid_message = RosMessage::GridMap(grid);
    let cloud_message = RosMessage::PointCloud2(cloud);
    let diagnostics_message = RosMessage::DiagnosticArray(diagnostics);
    let serialized = vec![
        cdr::encode(&grid_message).map_err(|e| ExportError::Ros(e.to_string()))?,
        cdr::encode(&cloud_message).map_err(|e| ExportError::Ros(e.to_string()))?,
        cdr::encode(&diagnostics_message).map_err(|e| ExportError::Ros(e.to_string()))?,
    ];
    let mut records = Vec::new();
    for (message, bytes) in [
        (&grid_message, &serialized[0]),
        (&cloud_message, &serialized[1]),
        (&diagnostics_message, &serialized[2]),
    ] {
        let name = message.type_name().as_bytes();
        records.extend_from_slice(&(name.len() as u32).to_le_bytes());
        records.extend_from_slice(name);
        records.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        records.extend_from_slice(bytes);
    }
    Ok((
        RosProducts {
            grid_map: grid_message,
            point_cloud: cloud_message,
            diagnostics: diagnostics_message,
            serialized,
        },
        records,
    ))
}

impl fmt::Display for ProductFamily {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "tag={} count={} hash={}",
            self.tag,
            self.count,
            hex(&self.hash)
        )
    }
}

fn hex(bytes: &[u8; 32]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use auga_core::{Body, Observation, Payload, Pose, Probability, Recorder, Rotation};
    use auga_io::session::{SessionHeader, SessionRecorder};

    fn fixture(all_valid: bool) -> Vec<u8> {
        fixture_with(all_valid, crate::config::CORRECTED_STAMP_PROVENANCE, "none")
    }

    fn fixture_with(all_valid: bool, provenance: &str, calibration_content: &str) -> Vec<u8> {
        let mut config = DeploymentConfig::example();
        config.body.id = 7;
        config.identity = crate::config::IdentityConfig {
            application_name: "loopback".to_owned(),
            server_version: "1.0.0.0".to_owned(),
            protocol_version: "4.1.0.0".to_owned(),
            high_res_clock_frequency: 1_000_000,
            modeldef_digest: "00".repeat(32),
            server_endpoint: "127.0.0.1:1510".to_owned(),
        };
        config.clock.observed_tier = 2;
        config.clock.observed_basis = "unestimated:insufficient_samples".to_owned();
        config.clock.observed_sigma_secs = 0.005;
        config.clock.stamp_provenance = provenance.to_owned();
        config.calibration.content = calibration_content.to_owned();
        let canonical = config.canonical_toml().expect("fixture config");
        let hash = ConfigHash::of(&config).expect("fixture hash");
        let header = SessionHeader::new(hash, canonical).with_calibration(Vec::new());
        let mut recorder = SessionRecorder::new(header).expect("recorder");
        let clock = SessionEvent::Clock {
            source: SourceId::new(1),
            model: auga_core::ClockModel {
                offset: Duration::ZERO,
                drift_ppm: 0.0,
                confidence: Probability::new(0.5).expect("confidence"),
                updated: Timestamp::ORIGIN,
            },
        };
        recorder.record(&clock).expect("clock");
        let stamps = [0_i64, 10_000_000, 20_000_000, 50_000_000];
        for (seq, nanos) in stamps.into_iter().enumerate() {
            let include_pose = seq != 2;
            let payload = if include_pose {
                Payload::Poses(vec![auga_core::RigidBodySample {
                    body: BodyId::new(if all_valid { 7 } else { 8 }),
                    stamp: Timestamp::from_nanos(nanos),
                    pose: Pose::<Body, World>::from_parts(
                        BodyId::new(if all_valid { 7 } else { 8 }),
                        (),
                        [seq as f64 * 0.01, 0.0, 0.0],
                        Rotation::identity(),
                    ),
                    mean_marker_error: 0.001,
                }])
            } else {
                Payload::Poses(Vec::new())
            };
            let observation = SessionEvent::Observation(Observation {
                source: SourceId::new(1),
                seq: seq as u64,
                stamp: Timestamp::from_nanos(nanos),
                payload,
            });
            recorder.record(&observation).expect("observation");
            recorder
                .record(&SessionEvent::Observation(Observation {
                    source: SourceId::new(1),
                    seq: seq as u64,
                    stamp: Timestamp::from_nanos(nanos),
                    payload: Payload::Markers(Vec::new()),
                }))
                .expect("markers");
        }
        recorder.finish().expect("session")
    }

    #[test]
    #[cfg(feature = "ros")]
    fn replay_emits_four_nonempty_families_and_honest_ros_absence() {
        let products = replay_session(&fixture(true)).expect("positive fixture");
        assert_eq!(products.export.magic, *b"AUGAEXP/1");
        assert_eq!(products.export.identity.body_name, "fixture-body");
        assert_eq!(products.export.identity.body_id, 7);
        assert_eq!(products.export.identity.protocol_version, "4.1.0.0");
        assert_eq!(
            products.export.session_hash,
            *products.session_hash.as_bytes()
        );
        assert!(
            products
                .export
                .bytes
                .windows(products.session_hash.as_bytes().len())
                .any(|window| window == products.session_hash.as_bytes())
        );
        assert!(products.poses.count >= 2);
        assert!(products.exclusions.count > 0);
        assert_eq!(products.health.count, 1);
        assert_eq!(products.clock.tier, 2);
        assert_eq!(products.clock.basis, "unestimated:insufficient_samples");
        assert_eq!(products.clock.stamp_std_dev_secs, 0.005);
        assert!(products.health.records.starts_with(b"CLK1"));
        assert_eq!(products.ros.count, 3);
        assert!(!products.export.bytes.is_empty());
        assert_eq!(products.ros_products.serialized.len(), 3);
        if let auga_io::ros::sink::RosMessage::GridMap(grid) = &products.ros_products.grid_map {
            assert!(grid.data[0].data.iter().all(|value| value.is_nan()));
        } else {
            panic!("grid product has wrong type");
        }
        if let auga_io::ros::sink::RosMessage::PointCloud2(cloud) =
            &products.ros_products.point_cloud
        {
            assert_eq!(cloud.width, 0);
            assert!(cloud.data.is_empty());
        } else {
            panic!("cloud product has wrong type");
        }
    }

    #[test]
    fn replay_rejects_all_invalid_selected_body() {
        let error = replay_session(&fixture(false)).expect_err("invalid fixture must refuse");
        assert!(error.to_string().contains("no valid pose"), "{error}");
    }

    #[test]
    fn replay_rejects_missing_stamp_provenance_and_calibration_consistency() {
        let missing_marker = replay_session(&fixture_with(true, "", "none"))
            .expect_err("missing corrected-stamp marker must refuse");
        assert!(
            missing_marker.to_string().contains("provenance"),
            "{missing_marker}"
        );

        let bad_calibration = replay_session(&fixture_with(
            true,
            crate::config::CORRECTED_STAMP_PROVENANCE,
            "unverified-calibration",
        ))
        .expect_err("unmatched calibration content must refuse");
        assert!(
            bad_calibration.to_string().contains("calibration"),
            "{bad_calibration}"
        );
    }
}
