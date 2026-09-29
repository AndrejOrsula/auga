//! Live receive-only run assembly. All network/protocol work stays in
//! `auga_io`; this module only records corrected observations and clock
//! snapshots into the existing `AUGASES` container.

use std::fs;
use std::path::Path;
use std::time::Duration as StdDuration;

use auga_core::config::ConfigHash;
use auga_core::{
    CalibrationRef, Capability, CapabilitySet, DeviceProvenance, Duration, Payload, PositiveFinite,
    Recorder, SessionEvent, SourceDescriptor, SourceId,
};
use auga_io::mocap::health::{HealthPolicy, MocapHealthMonitor};
use auga_io::mocap::transport::DecodedNatNetFrame;
use auga_io::{DeliveryMode, NatNetSession, NatNetTransportConfig, SessionHeader, SessionRecorder};

use crate::config::DeploymentConfig;

/// Run-path failure.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum RunError {
    /// Input config could not be read or parsed.
    #[error("run config failed: {0}")]
    Config(String),
    /// NatNet transport/decoder refused the session.
    #[error("run transport failed: {0}")]
    Transport(String),
    /// Session recording failed.
    #[error("run recording failed: {0}")]
    Record(String),
    /// Live health fold refused an observation or declaration.
    #[error("run health fold failed: {0}")]
    Health(String),
    /// Output write failed.
    #[error("run output failed: {0}")]
    Output(String),
    /// A positive valid-pose proof was absent.
    #[error("run captured no valid pose for the resolved body")]
    NoValidPose,
}

/// Summary returned after writing a complete `AUGASES` image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunSummary {
    /// Accepted NatNet frames.
    pub frames: usize,
    /// Valid selected-body pose samples.
    pub valid_poses: usize,
    /// Encoded session bytes.
    pub bytes: usize,
    /// Config hash in the session header.
    pub config_hash: ConfigHash,
}

/// Executes a bounded read-only NatNet run and writes one complete session.
pub fn run_session(
    config_path: &Path,
    output_path: &Path,
    frame_limit: Option<usize>,
) -> Result<RunSummary, RunError> {
    let input = fs::read_to_string(config_path).map_err(|e| RunError::Config(e.to_string()))?;
    let input_config =
        DeploymentConfig::from_toml(&input).map_err(|e| RunError::Config(e.to_string()))?;
    let source = SourceId::new(input_config.source.source_id);
    let interface = input_config
        .source
        .interface
        .parse()
        .map_err(|_| RunError::Config("source.interface must be IPv4".to_owned()))?;
    let server = input_config
        .source
        .server
        .parse()
        .map_err(|_| RunError::Config("source.server must be IPv4".to_owned()))?;
    let group =
        if input_config.source.multicast_group.is_empty() {
            None
        } else {
            Some(
                input_config.source.multicast_group.parse().map_err(|_| {
                    RunError::Config("source.multicast_group must be IPv4".to_owned())
                })?,
            )
        };
    let delivery = match input_config.source.delivery.as_str() {
        "multicast" => DeliveryMode::Multicast,
        "unicast" => DeliveryMode::Unicast,
        _ => {
            return Err(RunError::Config(
                "source.delivery must be multicast or unicast".to_owned(),
            ));
        }
    };
    let transport_config = NatNetTransportConfig {
        interface,
        server,
        command_port: input_config.source.command_port,
        data_port: input_config.source.data_port,
        delivery,
        multicast_group: group,
        timeout: StdDuration::from_millis(input_config.limits.timeout_ms),
        max_datagram_bytes: input_config.limits.max_datagram_bytes,
        clock_epoch_frames: input_config.clock.epoch_frames,
        sync_sigma_secs: input_config.clock.sync_sigma_secs,
        latency_bound_secs: input_config.clock.latency_bound_secs,
        clock_window: input_config.clock.window,
        nominal_rate_hz: input_config.source.nominal_rate_hz,
    };
    let max_events = input_config.limits.max_events;
    let configured_max_frames = input_config.limits.max_frames;
    let max_frames = frame_limit.unwrap_or(configured_max_frames);
    if max_frames == 0 || max_frames > configured_max_frames {
        return Err(RunError::Config(
            "frame limit must be nonzero and no greater than limits.max_frames".to_owned(),
        ));
    }
    let mut session =
        NatNetSession::connect(&transport_config, source, &input_config.source.body_name)
            .map_err(|e| RunError::Transport(e.to_string()))?;
    // Consume one frame before writing the header. This lets the recorded
    // facade config carry the actual fallback/uncertainty report instead of
    // silently dropping `DecodedNatNetFrame::clock_report`.
    let first = session
        .recv()
        .map_err(|e| RunError::Transport(e.to_string()))?;
    let config = input_config
        .with_identity(session.identity())
        .with_clock_report(&first.clock_report);
    config
        .validate_recorded_identity()
        .map_err(|e| RunError::Config(e.to_string()))?;
    let canonical = config
        .canonical_toml()
        .map_err(|e| RunError::Config(e.to_string()))?;
    let config_hash = config
        .config_hash()
        .map_err(|e| RunError::Config(e.to_string()))?;
    let header = SessionHeader::new(config_hash, canonical).with_calibration(Vec::new());
    config
        .validate_recorded_calibration(&header.calibration_hash())
        .map_err(|e| RunError::Config(e.to_string()))?;
    let mut recorder =
        SessionRecorder::with_limits(header, max_events, config.limits.max_export_bytes)
            .map_err(|e| RunError::Record(e.to_string()))?;
    let nominal_rate = PositiveFinite::new(config.source.nominal_rate_hz)
        .map_err(|e| RunError::Config(e.to_string()))?;
    let descriptor = SourceDescriptor {
        source,
        provenance: DeviceProvenance {
            deployment: Some(config.source.deployment.clone()),
            ..DeviceProvenance::default()
        },
        capabilities: CapabilitySet::from_slice(&[
            Capability::OpticalTracking,
            Capability::Pose,
            Capability::Markers,
        ]),
        nominal_rate_hz: Some(nominal_rate),
        calibration: Some(CalibrationRef::new(config.calibration.reference.clone())),
    };
    let policy = HealthPolicy::new(
        config.health.residual_spike_m,
        config.health.degraded_gap_frames,
        Duration::from_millis(config.health.down_after_ms as i64),
        Duration::from_millis(config.health.max_frame_interval_ms as i64),
    )
    .map_err(|e| RunError::Health(e.to_string()))?;
    let mut health = MocapHealthMonitor::new(&descriptor, policy)
        .map_err(|e| RunError::Health(e.to_string()))?;
    let mut frames = 1_usize;
    let mut valid_poses = 0_usize;
    valid_poses = valid_poses.saturating_add(record_frame(
        first,
        &mut recorder,
        &mut health,
        session.body_id(),
    )?);
    while frames < max_frames {
        let decoded = session
            .recv()
            .map_err(|e| RunError::Transport(e.to_string()))?;
        valid_poses = valid_poses.saturating_add(record_frame(
            decoded,
            &mut recorder,
            &mut health,
            session.body_id(),
        )?);
        frames = frames.saturating_add(1);
    }
    if valid_poses == 0 {
        return Err(RunError::NoValidPose);
    }
    let bytes = recorder
        .finish()
        .map_err(|e| RunError::Record(e.to_string()))?;
    fs::write(output_path, &bytes).map_err(|e| RunError::Output(e.to_string()))?;
    Ok(RunSummary {
        frames,
        valid_poses,
        bytes: bytes.len(),
        config_hash,
    })
}

fn record_frame(
    decoded: DecodedNatNetFrame,
    recorder: &mut SessionRecorder,
    health: &mut MocapHealthMonitor,
    selected_body: u32,
) -> Result<usize, RunError> {
    health
        .observe(&decoded.observation)
        .map_err(|e| RunError::Health(e.to_string()))?;
    health
        .observe(&decoded.markers)
        .map_err(|e| RunError::Health(e.to_string()))?;
    if let Some(clock) = decoded.clock_event {
        recorder
            .record(&clock)
            .map_err(|e| RunError::Record(e.to_string()))?;
    }
    let valid_poses = match &decoded.observation.payload {
        Payload::Poses(samples) => samples
            .iter()
            .filter(|sample| sample.body.get() == selected_body)
            .count(),
        _ => 0,
    };
    recorder
        .record(&SessionEvent::Observation(decoded.observation))
        .map_err(|e| RunError::Record(e.to_string()))?;
    recorder
        .record(&SessionEvent::Observation(decoded.markers))
        .map_err(|e| RunError::Record(e.to_string()))?;
    Ok(valid_poses)
}
