//! Live receive-only run assembly. All network/protocol work stays in
//! `auga_io`; this module only records corrected observations and clock
//! snapshots into the existing `AUGASES` container.

use std::fs::{self, OpenOptions};
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;
use std::time::Duration as StdDuration;

use auga_core::config::ConfigHash;
use auga_core::{
    CalibrationRef, Capability, CapabilitySet, DeviceProvenance, Duration, Payload, PositiveFinite,
    Recorder, SessionEvent, SourceDescriptor, SourceId, Timestamp,
};
use auga_io::mocap::health::{HealthPolicy, MocapHealthMonitor, SourceMocapHealth};
use auga_io::mocap::transport::DecodedNatNetFrame;
use auga_io::{
    DeliveryMode, NatNetSession, NatNetTransportConfig, SessionFinishError, SessionHeader,
    SessionRecorder,
};

use crate::config::DeploymentConfig;

/// Maximum size of the deployment TOML accepted by `auga run`.
const MAX_CONFIG_BYTES: u64 = 1024 * 1024;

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
    /// Source health at query time; absent on connection or unrepresentable time.
    pub health: Option<SourceMocapHealth>,
    /// Query timestamp, present exactly when `health` is present.
    pub health_queried_at: Option<Timestamp>,
}

/// Summary returned after writing a complete `AUGASES` image, including the
/// source-health report evaluated when receiving stopped.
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
    /// NatNet server-info datagrams skipped while receiving frames.
    pub skipped_server_info: u64,
    /// NatNet message-string datagrams skipped while receiving frames.
    pub skipped_message_strings: u64,
    /// NatNet datagrams skipped because they came from another peer.
    pub skipped_wrong_peers: u64,
    /// Bodies dropped for negative streaming IDs, summed across received frames
    /// even if health or recording later refuses the frame.
    pub dropped_body_ids: usize,
    /// Bodies omitted for non-finite translations, summed across all received
    /// frames, including later refusals.
    pub dropped_non_finite_translations: usize,
    /// Differences in the latest skipped server-info datagram, or `None` if
    /// skipped datagrams matched the negotiated one.
    pub last_server_info_change: Option<String>,
    /// The resolved body's `World` position (metres, Z-up) in the last
    /// recorded frame; `None` when it was not tracked in that frame.
    pub latest_position: Option<[f64; 3]>,
    /// Query-time source health evaluated when receiving stopped. Absent when
    /// the session timeline cannot be represented.
    pub health: Option<SourceMocapHealth>,
    /// Query timestamp, present exactly when `health` is present.
    pub health_queried_at: Option<Timestamp>,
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
///
/// The session streams into the new output file and is synced to storage
/// before this returns `Ok`.
pub fn run_session(
    config_path: &Path,
    output_path: &Path,
    frame_limit: Option<usize>,
) -> Result<RunSummary, RunError> {
    run_session_with_progress(config_path, output_path, frame_limit, |_| {})
}

/// Executes [`run_session`] and reports connection and periodic count and
/// health updates through `progress`. The first call is always the connection
/// report: the resolved body name and NatNet id, with all counts zero and no
/// health monitor yet. Later calls are periodic count updates, about once per
/// second of nominal stream time (counted in received frames), with health
/// queried at session time. The callback runs on the receive thread and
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
    let config_file = fs::File::open(config_path).map_err(|e| RunError::Config(e.to_string()))?;
    let input = read_bounded_config(config_file)?;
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
        health: None,
        health_queried_at: None,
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
    let calibration_hash = header
        .calibration_hash()
        .map_err(|e| RunError::Record(e.to_string()))?;
    config
        .validate_recorded_calibration(&calibration_hash)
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
        shutter: None,
    };
    let down_after_ms = duration_millis("health.down_after_ms", config.health.down_after_ms)?;
    let max_frame_interval_ms = duration_millis(
        "health.max_frame_interval_ms",
        config.health.max_frame_interval_ms,
    )?;
    let policy = HealthPolicy::new(
        config.health.residual_spike_m,
        config.health.degraded_gap_frames,
        Duration::from_millis(down_after_ms),
        Duration::from_millis(max_frame_interval_ms),
    )
    .map_err(|e| RunError::Health(e.to_string()))?;
    let mut health = MocapHealthMonitor::new(&descriptor, policy)
        .map_err(|e| RunError::Health(e.to_string()))?;
    // `received` bounds the loop and paces progress; `counts` reports only
    // what the recorder accepted.
    let mut received = 1_usize;
    let mut dropped_body_ids = first.dropped_body_ids;
    let mut dropped_non_finite_translations = first.dropped_non_finite_translations;
    let mut counts = RunCounts::default();
    let mut stop = None;
    if let Err(error) = record_frame(first, &mut recorder, &mut health, body_id, &mut counts) {
        stop = Some(error.to_string());
    }
    let mut next_progress_seconds = 1.0_f64;
    let nominal_rate_hz = config.source.nominal_rate_hz;
    if progress_due(received, nominal_rate_hz, next_progress_seconds) {
        progress(&counts.progress(
            &body_name,
            body_id,
            max_frames,
            query_health(&session, &health),
        ));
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
        dropped_body_ids = dropped_body_ids.saturating_add(decoded.dropped_body_ids);
        dropped_non_finite_translations =
            dropped_non_finite_translations.saturating_add(decoded.dropped_non_finite_translations);
        if let Err(error) = record_frame(decoded, &mut recorder, &mut health, body_id, &mut counts)
        {
            stop = Some(error.to_string());
        }
        if progress_due(received, nominal_rate_hz, next_progress_seconds) {
            progress(&counts.progress(
                &body_name,
                body_id,
                max_frames,
                query_health(&session, &health),
            ));
            next_progress_seconds += 1.0;
        }
    }
    // Evaluate once after receiving stops and before creating the session file.
    let (final_health, health_queried_at) = query_health(&session, &health);
    let output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output_path)
        .map_err(|error| {
            RunError::Output(format!(
                "cannot create output path {} without replacing an existing file: {error}",
                output_path.display()
            ))
        })?;
    let created = open_file_id(&output);
    let bytes = write_session(recorder, &output, output_path, created, fs::File::sync_all)?;
    Ok(RunSummary {
        frames: counts.frames,
        valid_poses: counts.valid_poses,
        lost_frames: counts.lost_frames,
        events: counts.events,
        skipped_server_info: session.skipped_server_info(),
        skipped_message_strings: session.skipped_message_strings(),
        skipped_wrong_peers: session.skipped_wrong_peers(),
        dropped_body_ids,
        dropped_non_finite_translations,
        last_server_info_change: session.last_server_info_change().map(str::to_owned),
        latest_position: counts.latest_position,
        health: final_health,
        health_queried_at,
        bytes,
        config_hash,
        stop: stop.map_or(RunStop::FrameLimit, RunStop::Early),
    })
}

/// Reads deployment TOML while enforcing the facade's config byte limit.
///
/// Reads at most one byte beyond the limit, so oversized input is rejected
/// without materializing the complete file. Returns the same config error as
/// [`run_session`].
pub fn read_bounded_config(mut input: impl Read) -> Result<String, RunError> {
    let mut contents = String::new();
    input
        .by_ref()
        .take(MAX_CONFIG_BYTES + 1)
        .read_to_string(&mut contents)
        .map_err(|e| RunError::Config(e.to_string()))?;
    let byte_len = u64::try_from(contents.len())
        .map_err(|_| RunError::Config("config length exceeds u64".to_owned()))?;
    if byte_len > MAX_CONFIG_BYTES {
        return Err(RunError::Config(format!(
            "config exceeds the {MAX_CONFIG_BYTES}-byte limit"
        )));
    }
    Ok(contents)
}

/// Returns the bytes written, which
/// equal the length of [`SessionRecorder::finish`]'s image.
///
/// A failed write, flush or sync leaves whatever is at `path` in place:
/// removing it by path could remove a file another process put there since,
/// and no platform-neutral identity check closes that window. The
/// [`RunError::Output`] names the path and says what it holds after the
/// failure ([`leftover_clause`], given `created`, the id of the file this run
/// created). A format failure is a [`RunError::Record`]; the file exists by
/// then, so that error names it too.
fn write_session<W: Write>(
    recorder: SessionRecorder,
    output: W,
    path: &Path,
    created: Option<FileId>,
    sync: impl FnOnce(W) -> io::Result<()>,
) -> Result<usize, RunError> {
    let mut writer = CountingWriter {
        inner: BufWriter::new(output),
        bytes: 0,
    };
    match recorder.finish_to(&mut writer) {
        Ok(()) => {}
        Err(SessionFinishError::Format(error)) => {
            return Err(RunError::Record(format!(
                "cannot finish session for {}: {error}; {}",
                path.display(),
                leftover_clause(path, created)
            )));
        }
        Err(SessionFinishError::Io(error)) => return Err(write_failed(path, created, &error)),
        // A variant added later: the destination may hold a partial image.
        Err(error) => return Err(write_failed(path, created, &error)),
    }
    let bytes = writer.bytes;
    let output = writer
        .inner
        .into_inner()
        .map_err(|error| write_failed(path, created, error.error()))?;
    sync(output).map_err(|error| {
        RunError::Output(format!(
            "cannot sync session to storage at {}: {error}; {}",
            path.display(),
            leftover_clause(path, created)
        ))
    })?;
    Ok(bytes)
}

/// The [`RunError::Output`] for a session write that failed after `path` was
/// created.
fn write_failed(path: &Path, created: Option<FileId>, error: &dyn std::fmt::Display) -> RunError {
    RunError::Output(format!(
        "cannot write session to {}: {error}; {}",
        path.display(),
        leftover_clause(path, created)
    ))
}

/// Device and inode numbers: on Unix, what tells whether a path still names
/// the file this run created. `auga_cli` keeps its own copy of this check for
/// its file writers.
type FileId = (u64, u64);

/// The id of `metadata`'s file.
#[cfg(unix)]
fn file_id(metadata: &fs::Metadata) -> FileId {
    use std::os::unix::fs::MetadataExt;
    (metadata.dev(), metadata.ino())
}

/// The id of the open `file`: `None` off Unix, which has no such id here, or
/// when its metadata cannot be read.
fn open_file_id(file: &fs::File) -> Option<FileId> {
    #[cfg(unix)]
    {
        file.metadata().ok().map(|metadata| file_id(&metadata))
    }
    #[cfg(not(unix))]
    {
        let _ = file;
        None
    }
}

/// `created` is
/// the id of the file this run created, read from the handle it still holds
/// open, so no other file can have taken that id since. Only the file this
/// run wrote is called partial and to be removed before retrying (a retry
/// refuses an existing output); the error never asks to remove anything else.
fn leftover_clause(path: &Path, created: Option<FileId>) -> String {
    #[cfg(not(unix))]
    let _ = created;
    let shown = path.display();
    match fs::symlink_metadata(path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => format!(
            "nothing remains at {shown}: the partial output was removed or moved by something else"
        ),
        #[cfg(unix)]
        Ok(now) if created == Some(file_id(&now)) => {
            format!("a partial file remains at {shown} and must be removed before retrying")
        }
        #[cfg(unix)]
        Ok(_) if created.is_some() => format!(
            "{shown} now holds a file this run did not write, which this run left untouched"
        ),
        // Off Unix, or the id or the path's metadata could not be read.
        _ => format!(
            "the output at {shown} may be partial and this run left it in place; check it is \
             the file this run wrote before removing it"
        ),
    }
}

/// Counts the bytes `inner` accepted, so the summary reports the session size
/// without holding the image.
struct CountingWriter<W> {
    inner: W,
    bytes: usize,
}

impl<W: Write> Write for CountingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let written = self.inner.write(buf)?;
        self.bytes = self.bytes.saturating_add(written);
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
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
    fn progress(
        &self,
        body_name: &str,
        body_id: u32,
        max_frames: usize,
        health: (Option<SourceMocapHealth>, Option<Timestamp>),
    ) -> RunProgress {
        RunProgress {
            body_name: body_name.to_owned(),
            body_id,
            frames: self.frames,
            valid_poses: self.valid_poses,
            events: self.events,
            lost_frames: self.lost_frames,
            latest_position: self.latest_position,
            max_frames,
            health: health.0,
            health_queried_at: health.1,
        }
    }
}

fn query_health(
    session: &NatNetSession,
    monitor: &MocapHealthMonitor,
) -> (Option<SourceMocapHealth>, Option<Timestamp>) {
    match session.session_time() {
        Ok(now) => (Some(health_at(monitor, now)), Some(now)),
        Err(_) => (None, None),
    }
}

fn health_at(monitor: &MocapHealthMonitor, now: auga_core::Timestamp) -> SourceMocapHealth {
    monitor.report_at(now)
}

fn duration_millis(key: &str, millis: u64) -> Result<i64, RunError> {
    i64::try_from(millis)
        .map_err(|_| RunError::Config(format!("{key} exceeds the supported duration")))
}

fn progress_due(received: usize, nominal_rate_hz: f64, next_seconds: f64) -> bool {
    // The validated limits.max_frames bound is 10,000,000, so this conversion
    // is exact for every reachable run. Keep the fallback total without a cast.
    u32::try_from(received).map_or(true, |frames| {
        f64::from(frames) / nominal_rate_hz >= next_seconds
    })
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

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::fs::{self, OpenOptions};
    use std::io::{self, Write};
    use std::path::{Path, PathBuf};

    use auga_core::config::ConfigHash;
    use auga_core::{
        Capability, CapabilitySet, ClockModel, DeviceProvenance, Duration, HealthState,
        Observation, Payload, Probability, Recorder, SessionEvent, SourceDescriptor, SourceId,
        Timestamp,
    };
    use auga_io::mocap::health::{HealthPolicy, MocapHealthMonitor};
    use auga_io::{SessionHeader, SessionRecorder};

    use super::{
        MAX_CONFIG_BYTES, RunCounts, RunError, duration_millis, health_at, open_file_id,
        progress_due, read_bounded_config, write_session,
    };

    /// A recorder holding `events` clock snapshots. Every call with the same
    /// count builds the same recorder, so two calls finish to the same bytes.
    fn recorder(events: usize) -> SessionRecorder {
        let header = SessionHeader::new(ConfigHash::from_bytes([7; 32]), String::new());
        let mut recorder = SessionRecorder::new(header).expect("recorder");
        for millis in 0..events {
            recorder
                .record(&SessionEvent::Clock {
                    source: SourceId::new(1),
                    model: ClockModel {
                        offset: Duration::ZERO,
                        drift_ppm: 0.0,
                        confidence: Probability::new(0.5).expect("probability"),
                        updated: Timestamp::from_nanos(millis as i64 * 1_000_000),
                    },
                })
                .expect("clock event");
        }
        recorder
    }

    #[test]
    fn health_durations_reject_values_outside_timestamp_range() {
        assert_eq!(
            duration_millis("health.down_after_ms", i64::MAX as u64).expect("representable"),
            i64::MAX
        );
        let error = duration_millis("health.down_after_ms", u64::MAX)
            .expect_err("u64 duration must not wrap into a negative policy");
        assert!(
            matches!(error, RunError::Config(message) if message.contains("health.down_after_ms"))
        );
        let error = duration_millis("health.max_frame_interval_ms", u64::MAX)
            .expect_err("frame interval must not wrap into a negative policy");
        assert!(
            matches!(error, RunError::Config(message) if message.contains("health.max_frame_interval_ms"))
        );
        assert!(!progress_due(1, 100.0, 1.0));
        assert!(progress_due(100, 100.0, 1.0));
    }

    #[test]
    fn frame_progress_health_matches_query_time_and_silence_reaches_down() {
        let source = SourceId::new(1);
        let descriptor = SourceDescriptor {
            source,
            provenance: DeviceProvenance::default(),
            capabilities: CapabilitySet::from_slice(&[Capability::Markers]),
            nominal_rate_hz: None,
            calibration: None,
            shutter: None,
        };
        let policy = HealthPolicy::new(
            0.1,
            1,
            Duration::from_millis(1000),
            Duration::from_millis(100),
        )
        .expect("policy");
        let mut monitor = MocapHealthMonitor::new(&descriptor, policy).expect("monitor");
        monitor
            .observe(&Observation {
                source,
                seq: 1,
                stamp: Timestamp::ORIGIN,
                payload: Payload::Markers(Vec::new()),
            })
            .expect("frame observation");
        let now = Timestamp::from_nanos(1_000_000_000);
        let health = health_at(&monitor, now);
        assert_eq!(health, monitor.report_at(now));
        let queried_at = Some(now);
        let progress =
            RunCounts::default().progress("body", 1, 10, (Some(health.clone()), queried_at));
        assert_eq!(progress.health, Some(monitor.report_at(now)));
        assert_eq!(progress.health_queried_at, queried_at);
        assert_eq!(
            health.state.map(|state| state.state),
            Some(HealthState::Down)
        );
    }

    /// Passes the first `budget` bytes to `inner`, then fails every write.
    struct FailAfter<W> {
        inner: W,
        budget: usize,
    }

    impl<W: Write> Write for FailAfter<W> {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if self.budget == 0 {
                return Err(io::Error::other("disk full (test)"));
            }
            let n = self.inner.write(&buf[..buf.len().min(self.budget)])?;
            self.budget -= n;
            Ok(n)
        }

        fn flush(&mut self) -> io::Result<()> {
            self.inner.flush()
        }
    }

    fn scratch(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("auga-run-{}-{name}", std::process::id()))
    }

    fn create_new(path: &Path) -> fs::File {
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .expect("create scratch output")
    }

    /// Off Unix the run
    /// cannot tell, so it says the output may be partial.
    fn partial_clause(path: &Path) -> String {
        if cfg!(unix) {
            format!(
                "a partial file remains at {} and must be removed before retrying",
                path.display()
            )
        } else {
            format!(
                "the output at {} may be partial and this run left it in place; check it is the \
                 file this run wrote before removing it",
                path.display()
            )
        }
    }

    #[test]
    fn a_failed_write_leaves_the_partial_file_and_names_it() {
        let path = scratch("partial");
        let file = create_new(&path);
        let synced = Cell::new(false);
        let error = write_session(
            recorder(4),
            FailAfter {
                inner: &file,
                budget: 3,
            },
            &path,
            open_file_id(&file),
            |_| {
                synced.set(true);
                Ok(())
            },
        )
        .expect_err("the write fails");
        drop(file);
        let RunError::Output(message) = error else {
            panic!("expected an output error, got {error:?}");
        };
        assert!(
            message.starts_with(&format!("cannot write session to {}: ", path.display())),
            "{message}"
        );
        assert!(message.contains("disk full (test)"), "{message}");
        assert!(message.contains(&partial_clause(&path)), "{message}");
        assert!(!synced.get(), "a failed write is never synced");
        // The three bytes that reached the file: the start of the `AUGASES\0`
        // magic.
        assert_eq!(fs::read(&path).expect("the partial file remains"), b"AUG");
        fs::remove_file(&path).expect("remove test output");
    }

    /// Unlinks the output pathname after writing a prefix — then puts
    /// `replacement` there, if any — and fails the next write while the
    /// original file handle remains open.
    #[cfg(unix)]
    struct DisturbPathThenFail {
        output: fs::File,
        path: PathBuf,
        replacement: Option<&'static [u8]>,
        disturbed: bool,
    }

    #[cfg(unix)]
    impl DisturbPathThenFail {
        fn new(path: &Path, replacement: Option<&'static [u8]>) -> Self {
            Self {
                output: create_new(path),
                path: path.to_path_buf(),
                replacement,
                disturbed: false,
            }
        }
    }

    #[cfg(unix)]
    impl Write for DisturbPathThenFail {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if self.disturbed {
                Err(io::Error::other("disk full (test)"))
            } else {
                self.disturbed = true;
                let n = self.output.write(&buf[..buf.len().min(3)])?;
                fs::remove_file(&self.path)?;
                if let Some(replacement) = self.replacement {
                    fs::write(&self.path, replacement)?;
                }
                Ok(n)
            }
        }

        fn flush(&mut self) -> io::Result<()> {
            self.output.flush()
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_failed_write_never_touches_a_replacement_at_the_output_path() {
        let path = scratch("replacement");
        let output = DisturbPathThenFail::new(&path, Some(b"replacement"));
        let created = open_file_id(&output.output);
        let error = write_session(recorder(4), output, &path, created, |_| Ok(()))
            .expect_err("the write fails");
        let message = error.to_string();
        assert!(message.contains("disk full (test)"), "{message}");
        assert!(
            message.ends_with(&format!(
                "; {} now holds a file this run did not write, which this run left untouched",
                path.display()
            )),
            "{message}"
        );
        assert!(!message.contains("remove"), "{message}");
        assert_eq!(
            fs::read(&path).expect("replacement remains"),
            b"replacement"
        );
        fs::remove_file(path).expect("remove test replacement");
    }

    #[cfg(unix)]
    #[test]
    fn a_failed_write_after_its_file_was_unlinked_says_nothing_remains() {
        let path = scratch("unlinked");
        let output = DisturbPathThenFail::new(&path, None);
        let created = open_file_id(&output.output);
        let error = write_session(recorder(4), output, &path, created, |_| Ok(()))
            .expect_err("the write fails");
        let message = error.to_string();
        assert!(message.contains("disk full (test)"), "{message}");
        assert!(
            message.ends_with(&format!(
                "; nothing remains at {}: the partial output was removed or moved by something \
                 else",
                path.display()
            )),
            "{message}"
        );
        assert!(!message.contains("must be removed"), "{message}");
        assert_eq!(
            fs::symlink_metadata(&path)
                .expect_err("nothing at the path")
                .kind(),
            io::ErrorKind::NotFound
        );
    }

    /// A failed sync is an output error handled as a failed write — the
    /// file stays and the error names it.
    #[test]
    fn a_failed_sync_is_an_output_error_that_leaves_the_file() {
        let path = scratch("sync");
        let file = create_new(&path);
        let error = write_session(recorder(4), &file, &path, open_file_id(&file), |_| {
            Err(io::Error::other("sync failed (test)"))
        })
        .expect_err("the sync fails");
        drop(file);
        let RunError::Output(message) = error else {
            panic!("expected an output error, got {error:?}");
        };
        assert!(
            message.starts_with(&format!(
                "cannot sync session to storage at {}: sync failed (test); ",
                path.display()
            )),
            "{message}"
        );
        assert!(message.contains(&partial_clause(&path)), "{message}");
        assert_eq!(
            fs::read(&path).expect("the file remains"),
            recorder(4).finish().expect("finish")
        );
        fs::remove_file(&path).expect("remove test output");
    }

    /// Records every write call the session makes.
    #[derive(Default)]
    struct RecordingWriter {
        bytes: Vec<u8>,
        calls: usize,
        largest: usize,
    }

    impl Write for RecordingWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.calls += 1;
            self.largest = self.largest.max(buf.len());
            self.bytes.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn a_complete_write_streams_the_finish_bytes_and_syncs_after_the_last_byte() {
        let expected = recorder(1_000).finish().expect("finish");
        // Larger than two `BufWriter` default buffers (8 KiB), so streaming
        // is observable as several writes.
        assert!(expected.len() > 16 * 1024, "{}", expected.len());
        let mut sink = RecordingWriter::default();
        let synced_at = Cell::new(None);
        let bytes = write_session(
            recorder(1_000),
            &mut sink,
            Path::new("unused"),
            None,
            |sink: &mut RecordingWriter| {
                assert!(synced_at.get().is_none(), "synced twice");
                synced_at.set(Some(sink.bytes.len()));
                Ok(())
            },
        )
        .expect("the write succeeds");
        assert_eq!(bytes, expected.len());
        assert_eq!(sink.bytes, expected);
        assert_eq!(synced_at.get(), Some(expected.len()));
        assert!(
            sink.calls > 1 && sink.largest < expected.len(),
            "{} writes, largest {} of {} bytes",
            sink.calls,
            sink.largest,
            expected.len()
        );
    }

    #[test]
    fn config_reader_accepts_the_limit_and_rejects_one_byte_over() {
        let exact_limit = vec![b'x'; MAX_CONFIG_BYTES as usize];
        assert_eq!(
            read_bounded_config(std::io::Cursor::new(exact_limit.clone()))
                .expect("config exactly at limit")
                .len(),
            MAX_CONFIG_BYTES as usize
        );

        let oversized = [exact_limit.as_slice(), b"x"].concat();
        let error = read_bounded_config(std::io::Cursor::new(oversized))
            .expect_err("config over limit rejected");
        assert!(error.to_string().contains("1048576-byte limit"));
    }

    #[test]
    fn config_reader_consumes_only_one_byte_over_the_limit() {
        let bytes = vec![b'x'; MAX_CONFIG_BYTES as usize + 128];
        let mut input = std::io::Cursor::new(bytes);
        read_bounded_config(&mut input).expect_err("oversized config rejected");
        assert_eq!(
            input.position(),
            MAX_CONFIG_BYTES + 1,
            "reader must stop after the first byte proving the input is oversized"
        );
    }
}
