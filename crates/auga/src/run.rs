//! Live receive-only run assembly. All network/protocol work stays in
//! `auga_io`; this module only records corrected observations and clock
//! snapshots into the existing `AUGASES` container.

use std::fs::{self, OpenOptions};
use std::io::Write;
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
}

/// Why a live run stopped receiving frames.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RunStop {
    /// The requested frame limit was reached.
    FrameLimit,
    /// A receive, health-fold, or recorder error ended the run after its
    /// header was established. The most recent frame may be only partially
    /// recorded when a recorder refusal followed earlier accepted events.
    Early(String),
}

/// Progress information emitted while a live run is receiving frames.
#[derive(Debug, Clone, PartialEq)]
pub struct RunProgress {
    /// Resolved body name (present on the initial connected notification).
    pub body_name: String,
    /// Resolved NatNet body identifier.
    pub body_id: u32,
    /// Frames whose selected-body pose observation was accepted by the recorder.
    pub frames: usize,
    /// Valid selected-body poses so far.
    pub valid_poses: usize,
    /// Events accepted by the session recorder so far.
    pub events: usize,
    /// Recorded frames without a selected-body pose, including before first sight.
    pub lost_frames: usize,
    /// Latest recorded `World` position (metres, Z-up); absent if untracked or
    /// in the connection report.
    pub latest_position: Option<[f64; 3]>,
    /// The effective frame limit of this run (`--max-frames` or
    /// `limits.max_frames`).
    pub max_frames: usize,
}

/// Summary returned after writing a complete `AUGASES` image.
#[derive(Debug, Clone, PartialEq)]
pub struct RunSummary {
    /// Frames whose pose observation the recorder accepted; earlier refusals
    /// are excluded even if received.
    pub frames: usize,
    /// Valid selected-body pose samples.
    pub valid_poses: usize,
    /// Recorded frames without a pose for the resolved body.
    pub lost_frames: usize,
    /// Events accepted by the session recorder.
    pub events: usize,
    /// The resolved body's `World` position (metres, Z-up) in the last
    /// recorded frame; `None` when it was not tracked in that frame.
    pub latest_position: Option<[f64; 3]>,
    /// Encoded session bytes.
    pub bytes: usize,
    /// Config hash in the session header.
    pub config_hash: ConfigHash,
    /// How receiving stopped.
    pub stop: RunStop,
}

/// Executes a bounded read-only NatNet run and writes one complete session.
///
/// An output path that already exists is refused before connecting. Once a
/// first frame establishes the session header, a receive, health, or recorder
/// failure stops the loop and writes all events accepted so far. The last
/// frame may be partially recorded if a recorder refusal follows an earlier
/// accepted event from that frame. A zero-valid-pose take is still written;
/// callers must treat it as a failed run.
pub fn run_session(
    config_path: &Path,
    output_path: &Path,
    frame_limit: Option<usize>,
) -> Result<RunSummary, RunError> {
    run_session_with_progress(config_path, output_path, frame_limit, |_| {})
}

/// Executes [`run_session`] and reports connection and periodic count updates
/// through `progress`. The first call is always the connection report: the
/// resolved body name and NatNet id, with all counts zero. Later calls are
/// periodic count updates, about once per second of nominal stream time
/// (counted in received frames). The callback runs on the receive thread and
/// should stay quick.
pub fn run_session_with_progress<F>(
    config_path: &Path,
    output_path: &Path,
    frame_limit: Option<usize>,
    mut progress: F,
) -> Result<RunSummary, RunError>
where
    F: FnMut(&RunProgress),
{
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
    // `symlink_metadata` does not follow links, so a dangling symlink counts
    // as existing here, matching the `create_new` write at the end.
    match fs::symlink_metadata(output_path) {
        Ok(_) => {
            return Err(RunError::Output(format!(
                "output path already exists: {}",
                output_path.display()
            )));
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => {
            return Err(RunError::Output(format!(
                "cannot check output path {}: {error}",
                output_path.display()
            )));
        }
    }
    let mut session =
        NatNetSession::connect(&transport_config, source, &input_config.source.body_name)
            .map_err(|e| RunError::Transport(e.to_string()))?;
    let body_id = session.body_id();
    let body_name = input_config.source.body_name.clone();
    progress(&RunProgress {
        body_name: body_name.clone(),
        body_id,
        frames: 0,
        valid_poses: 0,
        events: 0,
        lost_frames: 0,
        latest_position: None,
        max_frames,
    });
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
    // `received` bounds the loop and paces progress; `counts` reports only
    // what the recorder accepted.
    let mut received = 1_usize;
    let mut counts = RunCounts::default();
    let mut stop = None;
    if let Err(error) = record_frame(first, &mut recorder, &mut health, body_id, &mut counts) {
        stop = Some(error.to_string());
    }
    let mut next_progress_seconds = 1.0_f64;
    let nominal_rate_hz = config.source.nominal_rate_hz;
    if (received as f64) / nominal_rate_hz >= next_progress_seconds {
        progress(&counts.progress(&body_name, body_id, max_frames));
        next_progress_seconds += 1.0;
    }
    while received < max_frames && stop.is_none() {
        let decoded = match session.recv() {
            Ok(decoded) => decoded,
            Err(error) => {
                stop = Some(RunError::Transport(error.to_string()).to_string());
                break;
            }
        };
        received = received.saturating_add(1);
        if let Err(error) = record_frame(decoded, &mut recorder, &mut health, body_id, &mut counts)
        {
            stop = Some(error.to_string());
        }
        if (received as f64) / nominal_rate_hz >= next_progress_seconds {
            progress(&counts.progress(&body_name, body_id, max_frames));
            next_progress_seconds += 1.0;
        }
    }
    let bytes = recorder
        .finish()
        .map_err(|e| RunError::Record(e.to_string()))?;
    let mut output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output_path)
        .map_err(|error| {
            RunError::Output(format!(
                "cannot create output path {} without replacing an existing file: {error}",
                output_path.display()
            ))
        })?;
    output.write_all(&bytes).map_err(|error| {
        RunError::Output(format!(
            "cannot write session to {}: {error}",
            output_path.display()
        ))
    })?;
    Ok(RunSummary {
        frames: counts.frames,
        valid_poses: counts.valid_poses,
        lost_frames: counts.lost_frames,
        events: counts.events,
        latest_position: counts.latest_position,
        bytes: bytes.len(),
        config_hash,
        stop: stop.map_or(RunStop::FrameLimit, RunStop::Early),
    })
}

/// Counts of what the recorder accepted, so every reported number matches the
/// written session even when a refusal leaves a frame partially recorded.
#[derive(Debug, Default)]
struct RunCounts {
    frames: usize,
    valid_poses: usize,
    events: usize,
    lost_frames: usize,
    latest_position: Option<[f64; 3]>,
}

impl RunCounts {
    fn progress(&self, body_name: &str, body_id: u32, max_frames: usize) -> RunProgress {
        RunProgress {
            body_name: body_name.to_owned(),
            body_id,
            frames: self.frames,
            valid_poses: self.valid_poses,
            events: self.events,
            lost_frames: self.lost_frames,
            latest_position: self.latest_position,
            max_frames,
        }
    }
}

/// Records one decoded frame, advancing `counts` only for events the recorder
/// accepted. A frame counts as recorded once its pose observation is accepted.
fn record_frame(
    decoded: DecodedNatNetFrame,
    recorder: &mut SessionRecorder,
    health: &mut MocapHealthMonitor,
    selected_body: u32,
    counts: &mut RunCounts,
) -> Result<(), RunError> {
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
        counts.events = counts.events.saturating_add(1);
    }
    let (frame_poses, frame_position) = match &decoded.observation.payload {
        Payload::Poses(samples) => {
            let selected = || {
                samples
                    .iter()
                    .filter(|sample| sample.body.get() == selected_body)
            };
            (
                selected().count(),
                selected().next().map(|sample| sample.pose.translation()),
            )
        }
        _ => (0, None),
    };
    recorder
        .record(&SessionEvent::Observation(decoded.observation))
        .map_err(|e| RunError::Record(e.to_string()))?;
    counts.events = counts.events.saturating_add(1);
    counts.frames = counts.frames.saturating_add(1);
    counts.valid_poses = counts.valid_poses.saturating_add(frame_poses);
    if frame_poses == 0 {
        counts.lost_frames = counts.lost_frames.saturating_add(1);
    }
    counts.latest_position = frame_position;
    recorder
        .record(&SessionEvent::Observation(decoded.markers))
        .map_err(|e| RunError::Record(e.to_string()))?;
    counts.events = counts.events.saturating_add(1);
    Ok(())
}
