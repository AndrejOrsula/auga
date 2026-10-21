//! Live receive-only run assembly. All network/protocol work stays in
//! `auga_io`; this module only records corrected observations and clock
//! snapshots into the existing `AUGASES` container.

use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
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
    /// NatNet server-info datagrams skipped while receiving frames.
    pub skipped_server_info: u64,
    /// NatNet message-string datagrams skipped while receiving frames.
    pub skipped_message_strings: u64,
    /// NatNet datagrams skipped because they came from another peer.
    pub skipped_wrong_peers: u64,
    /// Differences in the latest skipped server-info datagram, or `None` if
    /// skipped datagrams matched the negotiated one.
    pub last_server_info_change: Option<String>,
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
    let created = created_file_id(&output);
    write_session(output, output_path, &bytes, |path| {
        remove_if_created(path, created)
    })?;
    Ok(RunSummary {
        frames: counts.frames,
        valid_poses: counts.valid_poses,
        lost_frames: counts.lost_frames,
        events: counts.events,
        skipped_server_info: session.skipped_server_info(),
        skipped_message_strings: session.skipped_message_strings(),
        skipped_wrong_peers: session.skipped_wrong_peers(),
        last_server_info_change: session.last_server_info_change().map(str::to_owned),
        latest_position: counts.latest_position,
        bytes: bytes.len(),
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
    if contents.len() as u64 > MAX_CONFIG_BYTES {
        return Err(RunError::Config(format!(
            "config exceeds the {MAX_CONFIG_BYTES}-byte limit"
        )));
    }
    Ok(contents)
}

/// Writes `bytes` to `output`, the file this run has just created at `path`.
/// A failed write leaves a partial file that is not a valid session and would
/// make a retry under the same name refuse before connecting, so it is removed
/// with `remove` while `output` is still open — an open file's inode cannot be
/// freed and reused by a replacement, so an identity check inside `remove`
/// stays meaningful — and closed afterwards. The error names the write
/// failure and, if the removal fails too, that failure. Only call this for a
/// file the caller created.
fn write_session<W: Write>(
    mut output: W,
    path: &Path,
    bytes: &[u8],
    remove: impl FnOnce(&Path) -> std::io::Result<()>,
) -> Result<(), RunError> {
    let Err(error) = output.write_all(bytes) else {
        return Ok(());
    };
    let removed = remove(path);
    drop(output);
    let message = match removed {
        Ok(()) => format!(
            "cannot write session to {}: {error}; the partial file was removed",
            path.display()
        ),
        Err(remove_error) => format!(
            "cannot write session to {}: {error}; removing the partial file also failed: {remove_error}",
            path.display()
        ),
    };
    Err(RunError::Output(message))
}

/// Identity of a file this run created (device and inode on Unix), taken from
/// its open handle; `None` when the platform or the handle cannot say.
type CreatedFileId = Option<(u64, u64)>;

#[cfg(unix)]
fn created_file_id(file: &fs::File) -> CreatedFileId {
    use std::os::unix::fs::MetadataExt;
    file.metadata().ok().map(|m| (m.dev(), m.ino()))
}

#[cfg(not(unix))]
fn created_file_id(_file: &fs::File) -> CreatedFileId {
    None
}

/// Removes `path` only while it still names the file this run created: a
/// path replaced since (another process in a shared directory) is left in
/// place and reported. Without a known identity nothing is removed. Call it
/// while the created file is still open, so its inode cannot have been freed
/// and reused by a replacement. A replacement between this check and the
/// removal itself cannot be excluded without platform-specific
/// unlink-at-handle support.
fn remove_if_created(path: &Path, created: CreatedFileId) -> std::io::Result<()> {
    let Some(created) = created else {
        return Err(std::io::Error::other(
            "the created file's identity is unknown, so it was left in place",
        ));
    };
    if file_id_at(path)? != Some(created) {
        return Err(std::io::Error::other(
            "the path no longer names the file this run created, so it was left in place",
        ));
    }
    fs::remove_file(path)
}

#[cfg(unix)]
fn file_id_at(path: &Path) -> std::io::Result<CreatedFileId> {
    use std::os::unix::fs::MetadataExt;
    fs::symlink_metadata(path).map(|m| Some((m.dev(), m.ino())))
}

#[cfg(not(unix))]
fn file_id_at(_path: &Path) -> std::io::Result<CreatedFileId> {
    Ok(None)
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

#[cfg(test)]
mod tests {
    use std::io::{self, Write};
    use std::path::{Path, PathBuf};

    use super::{
        MAX_CONFIG_BYTES, RunError, created_file_id, read_bounded_config, remove_if_created,
        write_session,
    };

    /// Accepts `budget` bytes, then fails every write.
    struct FailingWriter {
        budget: usize,
    }

    impl Write for FailingWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if self.budget == 0 {
                return Err(io::Error::other("disk full (test)"));
            }
            let n = buf.len().min(self.budget);
            self.budget -= n;
            Ok(n)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn scratch(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("auga-run-{}-{name}", std::process::id()))
    }

    #[test]
    fn a_failed_write_removes_the_partial_file() {
        let path = scratch("partial");
        std::fs::write(&path, b"par").expect("scratch file");
        let error = write_session(
            FailingWriter { budget: 3 },
            &path,
            b"partial session",
            |p| std::fs::remove_file(p),
        )
        .expect_err("the write fails");
        let RunError::Output(message) = error else {
            panic!("expected an output error, got {error:?}");
        };
        assert!(message.contains("disk full (test)"), "{message}");
        assert!(
            message.contains("the partial file was removed"),
            "{message}"
        );
        assert!(!path.exists(), "the partial file is gone");
    }

    /// Replaces the output pathname after writing a prefix, then fails the
    /// next write while the original file handle remains open.
    #[cfg(unix)]
    struct ReplacePathThenFail {
        output: std::fs::File,
        path: PathBuf,
        replaced: bool,
    }

    #[cfg(unix)]
    impl Write for ReplacePathThenFail {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if self.replaced {
                Err(io::Error::other("disk full (test)"))
            } else {
                self.replaced = true;
                let n = self.output.write(&buf[..buf.len().min(3)])?;
                std::fs::remove_file(&self.path)?;
                std::fs::write(&self.path, b"replacement")?;
                Ok(n)
            }
        }

        fn flush(&mut self) -> io::Result<()> {
            self.output.flush()
        }
    }

    #[cfg(unix)]
    #[test]
    fn failed_write_keeps_a_replacement_output_path() {
        let path = scratch("replacement");
        let output = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .expect("create output");
        let id = created_file_id(&output);
        let error = write_session(
            ReplacePathThenFail {
                output,
                path: path.clone(),
                replaced: false,
            },
            &path,
            b"partial session",
            |path| remove_if_created(path, id),
        )
        .expect_err("the write fails");

        let message = error.to_string();
        assert!(message.contains("disk full (test)"), "{message}");
        assert!(message.contains("no longer names"), "{message}");
        assert_eq!(
            std::fs::read(&path).expect("replacement remains"),
            b"replacement"
        );
        std::fs::remove_file(path).expect("remove test replacement");
    }

    #[test]
    fn a_failed_removal_is_reported_with_the_write_error() {
        let path = Path::new("/nonexistent/auga-run-test.augases");
        let error = write_session(FailingWriter { budget: 0 }, path, b"x", |_| {
            Err(io::Error::other("read-only (test)"))
        })
        .expect_err("the write fails");
        let message = error.to_string();
        assert!(message.contains("disk full (test)"), "{message}");
        assert!(
            message.contains("removing the partial file also failed: read-only (test)"),
            "{message}"
        );
        assert!(
            message.contains("/nonexistent/auga-run-test.augases"),
            "{message}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn removal_only_takes_the_file_this_run_created() {
        let path = scratch("identity");
        let created = std::fs::File::create(&path).expect("scratch file");
        let id = created_file_id(&created);
        assert!(id.is_some());
        // Another process replaces the path; the open handle keeps the
        // original inode alive, so the replacement's identity differs.
        std::fs::remove_file(&path).expect("unlink original");
        std::fs::write(&path, b"someone else's file").expect("replacement");
        let error = remove_if_created(&path, id).expect_err("replacement kept");
        assert!(error.to_string().contains("no longer names"), "{error}");
        assert_eq!(
            std::fs::read(&path).expect("still there"),
            b"someone else's file"
        );
        drop(created);

        let own = std::fs::File::create(&path).expect("own file");
        let id = created_file_id(&own);
        drop(own);
        remove_if_created(&path, id).expect("own file removed");
        assert!(!path.exists());
        assert!(remove_if_created(&path, None).is_err(), "unknown identity");
    }

    /// Fails every write and records when it is dropped.
    struct DropFlag<'a>(&'a std::cell::Cell<bool>);

    impl Write for DropFlag<'_> {
        fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
            Err(io::Error::other("disk full (test)"))
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl Drop for DropFlag<'_> {
        fn drop(&mut self) {
            self.0.set(true);
        }
    }

    #[test]
    fn the_partial_file_is_removed_while_its_handle_is_still_open() {
        let dropped = std::cell::Cell::new(false);
        let removed_while_open = std::cell::Cell::new(false);
        let _ = write_session(DropFlag(&dropped), Path::new("unused"), b"x", |_| {
            removed_while_open.set(!dropped.get());
            Ok(())
        });
        assert!(
            removed_while_open.get(),
            "remove ran after the handle closed"
        );
        assert!(dropped.get(), "the handle is closed afterwards");
    }

    #[test]
    fn a_complete_write_keeps_the_file_and_never_removes() {
        let mut sink = Vec::new();
        write_session(&mut sink, Path::new("unused"), b"session", |_| {
            panic!("nothing to remove")
        })
        .expect("the write succeeds");
        assert_eq!(sink, b"session");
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
