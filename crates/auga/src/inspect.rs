//! [`inspect_session`] opens a session image and reports what is in it: the
//! container identity, the recorded deployment config, event counts, the
//! selected body's per-frame track with its tracking gaps, derived motion
//! statistics, the source health report folded exactly as replay folds it,
//! and the replay verdict. It prints nothing; `auga inspect` renders it.
//!
//! **Inspection is not validation.** Everything after a successful container
//! open is reported, including a config that does not parse and a session
//! that replay refuses. The validation status is [`SessionInspection::replay`]:
//! only [`ReplayVerdict::Accepted`] means the operational replay path accepts
//! the session.
//!
//! **Mocap is not terrain**. A tracked body's path says where the body
//! was, never where the ground is. The inspection counts terrain-capable
//! payloads (images and depth) and, when there are none, states that no
//! terrain was measured, so every map cell stays `Unobserved`.

use auga_core::{ClockModel, Payload, SessionEvent, SourceId, Timestamp};
use auga_io::mocap::health::SourceMocapHealth;
use auga_io::session::{SessionReplayer, stream_hash};

use crate::config::DeploymentConfig;
use crate::pipeline::{replay_health_monitor, replay_session};

/// Most per-frame samples kept in [`BodyTrack::frames`]. Counts and gaps
/// cover every frame; only the stored series stops here, and
/// [`BodyTrack::series_truncated`] says so. 1 000 000 frames is 2.7 h at
/// 100 Hz.
pub const MAX_SERIES_FRAMES: usize = 1_000_000;

/// Most tracking gaps kept in [`BodyTrack::gaps`]. The gap count and the
/// longest gap cover every gap; [`BodyTrack::gaps_truncated`] says when the
/// list stops.
pub const MAX_LISTED_GAPS: usize = 10_000;

/// Why a session could not be inspected at all.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum InspectError {
    /// The bytes are not a readable `AUGASES` container (bad magic, version,
    /// checksum, framing or invalid stored pose components).
    #[error("session input refused: {0}")]
    Open(String),
}

/// Everything [`inspect_session`] found in one session image.
#[derive(Debug, Clone)]
pub struct SessionInspection {
    /// `AUGASES` container format version.
    pub format_version: u32,
    /// Config hash stored in the header, lower-case hexadecimal.
    pub config_hash: String,
    /// Whether the config hash matches the recorded TOML.
    pub config_hash_matches: bool,
    /// Calibration hash of the recorded mounts, lower-case hexadecimal.
    pub calibration_hash: String,
    /// Canonical event-stream hash or failure reason.
    pub stream_hash: Result<String, String>,
    /// Recorded deployment config or parse failure.
    pub config: Result<DeploymentConfig, String>,
    /// Events by kind.
    pub events: EventCounts,
    /// The last clock-model snapshot in stream order for the recorded
    /// source (for any source when the config does not parse); `None` when
    /// the session records none. The header's clock fields describe the
    /// first frame's report only, so a take whose estimator converged
    /// later shows it here, not there.
    pub latest_clock: Option<ClockModel>,
    /// The configured body's track; `None` when the config does not parse
    /// (there is no body to select).
    pub track: Option<BodyTrack>,
    /// Source health folded with the recorded policy, as replay folds it;
    /// `None` when the config does not parse, `Err` when the fold refused an
    /// observation.
    pub health: Option<Result<SourceMocapHealth, String>>,
    /// Whether replay accepts the session.
    pub replay: ReplayVerdict,
}

impl SessionInspection {
    /// Payloads that could carry terrain evidence (images and depth). Zero
    /// means the session measured no terrain: every map cell is `Unobserved`.
    #[must_use]
    pub const fn terrain_payloads(&self) -> u64 {
        self.events.images.saturating_add(self.events.depth)
    }
}

/// Recorded events by kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EventCounts {
    /// Every event in the stream.
    pub total: u64,
    /// Clock-model snapshots.
    pub clock: u64,
    /// Rigid-body pose observations (one per recorded NatNet frame).
    pub pose_observations: u64,
    /// Marker observations.
    pub marker_observations: u64,
    /// Image observations.
    pub images: u64,
    /// Depth observations.
    pub depth: u64,
    /// Illumination observations.
    pub illumination: u64,
    /// Observations from a source other than the recorded one; `None` when
    /// the recorded config could not identify the expected source.
    pub foreign_source: Option<u64>,
    /// Event or payload kinds this inspection does not know.
    pub other: u64,
}

/// One recorded pose frame of the selected body.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameSample {
    /// NatNet frame sequence number.
    pub seq: u64,
    /// Elapsed seconds from the first recorded pose frame, computed from
    /// recorded observation stamps.
    pub t_secs: f64,
    /// `World` position (metres, right-handed, Z-up) when the body was
    /// tracked in this frame; `None` when it was not.
    pub position: Option<[f64; 3]>,
    /// Mean marker residual (metres), when tracked.
    pub residual_m: Option<f64>,
}

/// A run of consecutive pose frames without the selected body, after it was
/// first seen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackGap {
    /// Index into the frame sequence of the first untracked frame.
    pub first_frame: u64,
    /// Untracked frames in the run.
    pub frames: u64,
    /// Last tracked time before the run.
    pub last_tracked_secs: f64,
    /// Time of the first tracked frame after the run; `None` when the take
    /// ended inside the gap.
    pub recovered_secs: Option<f64>,
}

impl TrackGap {
    /// Seconds without a pose, from the last tracked frame to recovery;
    /// `None` when the body never recovered.
    #[must_use]
    pub fn duration_secs(&self) -> Option<f64> {
        self.recovered_secs.map(|end| end - self.last_tracked_secs)
    }
}

/// The selected body's recorded track.
#[derive(Debug, Clone, PartialEq)]
pub struct BodyTrack {
    /// Configured body name.
    pub body_name: String,
    /// Resolved NatNet body id.
    pub body_id: u32,
    /// First pose-frame instant, origin of all track `*_secs`; absent if no pose
    /// frame was recorded.
    pub origin: Option<Timestamp>,
    /// Per-frame samples, at most [`MAX_SERIES_FRAMES`].
    pub frames: Vec<FrameSample>,
    /// Whether [`frames`](Self::frames) stopped at [`MAX_SERIES_FRAMES`].
    pub series_truncated: bool,
    /// Pose frames recorded from the configured source.
    pub pose_frames: u64,
    /// Frames in which the body was tracked.
    pub tracked_frames: u64,
    /// Frames before first sight: unknown, not lost (the health fold counts
    /// them as untracked).
    pub unseen_leading_frames: u64,
    /// Untracked frames after the body was first seen.
    pub gap_frames: u64,
    /// Gap runs, at most [`MAX_LISTED_GAPS`].
    pub gaps: Vec<TrackGap>,
    /// Every gap run, listed or not.
    pub gap_count: u64,
    /// Whether [`gaps`](Self::gaps) stopped at [`MAX_LISTED_GAPS`].
    pub gaps_truncated: bool,
    /// When [`gaps`](Self::gaps) is truncated, the time up to which the
    /// listed gaps are every gap: the last tracked frame before the first
    /// unlisted gap. `None` when every gap is listed.
    pub gaps_listed_until_secs: Option<f64>,
    /// Time of the first tracked frame; `None` when the body was never seen.
    pub first_seen_secs: Option<f64>,
    /// Defensive count of frames whose body sample has a non-finite position.
    /// Such frames count as untracked in the fold. The loader refuses these
    /// samples, so this stays zero for [`inspect_session`] results.
    pub nonfinite_frames: u64,
    /// Longest gap, in frames.
    pub longest_gap_frames: u64,
    /// Longest recovered gap, seconds.
    pub longest_gap_secs: Option<f64>,
    /// Motion and timing statistics.
    pub stats: TrackStats,
}

/// Derived timing and motion statistics of a [`BodyTrack`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TrackStats {
    /// Seconds from the first to the last recorded pose frame.
    pub span_secs: Option<f64>,
    /// Pose frames per second over the span.
    pub measured_rate_hz: Option<f64>,
    /// Shortest interval between consecutive pose frames, seconds.
    pub interval_min_secs: Option<f64>,
    /// Median of up to [`MAX_SERIES_FRAMES`] consecutive-pose intervals, seconds.
    pub interval_median_secs: Option<f64>,
    /// Longest interval between consecutive pose frames, seconds.
    pub interval_max_secs: Option<f64>,
    /// Tracked share since first sight; absent before first sight (no evidence).
    pub valid_fraction: Option<f64>,
    /// Distance between consecutive tracked frames, metres. Gaps add nothing:
    /// their path was not measured.
    pub path_length_m: f64,
    /// Fastest speed between two adjacent tracked frames, m/s.
    pub peak_speed_m_s: Option<f64>,
    /// Smallest tracked `World` coordinate on each axis.
    pub bounds_min: Option<[f64; 3]>,
    /// Largest tracked `World` coordinate on each axis.
    pub bounds_max: Option<[f64; 3]>,
}

/// Whether replay accepts the session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReplayVerdict {
    /// `replay_session` accepted the session.
    Accepted(ReplayDigest),
    /// `replay_session` refused it, with its message.
    Refused(String),
}

/// Family counts and hashes of an accepted replay — the numbers `auga replay`
/// prints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplayDigest {
    /// Pose records.
    pub poses: u64,
    /// Exclusion and uncovered records.
    pub exclusions: u64,
    /// Health records.
    pub health_records: u64,
    /// ROS envelope records.
    pub ros_records: u64,
    /// Export image size, bytes.
    pub export_bytes: usize,
    /// Canonical stream hash.
    pub session_hash: String,
    /// Pose family hash.
    pub pose_hash: String,
    /// Exclusion family hash.
    pub exclusion_hash: String,
    /// Health family hash.
    pub health_hash: String,
    /// ROS family hash.
    pub ros_hash: String,
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Inspects one `AUGASES` image. Fails only when the container cannot be
/// opened; every later problem is reported inside the result.
pub fn inspect_session(bytes: &[u8]) -> Result<SessionInspection, InspectError> {
    let replayer = SessionReplayer::open(bytes).map_err(|e| InspectError::Open(e.to_string()))?;
    let header = replayer.header();
    let config = DeploymentConfig::from_toml(&header.config_toml).map_err(|e| e.to_string());
    let events = count_events(replayer.events(), config.as_ref().ok());
    let latest_clock = latest_clock(replayer.events(), config.as_ref().ok());
    let track = config
        .as_ref()
        .ok()
        .map(|config| fold_track(replayer.events(), config));
    let health = config
        .as_ref()
        .ok()
        .map(|config| fold_health(replayer.events(), config));
    let replay = match replay_session(bytes) {
        Ok(products) => ReplayVerdict::Accepted(ReplayDigest {
            poses: products.poses.count,
            exclusions: products.exclusions.count,
            health_records: products.health.count,
            ros_records: products.ros.count,
            export_bytes: products.export.bytes.len(),
            session_hash: hex(products.session_hash.as_bytes()),
            pose_hash: hex(&products.poses.hash),
            exclusion_hash: hex(&products.exclusions.hash),
            health_hash: hex(&products.health.hash),
            ros_hash: hex(&products.ros.hash),
        }),
        Err(error) => ReplayVerdict::Refused(error.to_string()),
    };
    Ok(SessionInspection {
        format_version: replayer.format_version(),
        config_hash: replayer.config_hash().to_hex(),
        config_hash_matches: replayer.config_hash_matches_config(),
        calibration_hash: replayer.calibration_hash().to_hex(),
        stream_hash: stream_hash(replayer.events())
            .map(|hash| hash.to_hex())
            .map_err(|e| e.to_string()),
        config,
        events,
        latest_clock,
        track,
        health,
        replay,
    })
}

/// The last [`SessionEvent::Clock`] model for the configured source, or for
/// any source when there is no config to name one.
fn latest_clock(events: &[SessionEvent], config: Option<&DeploymentConfig>) -> Option<ClockModel> {
    let wanted = config.map(|config| SourceId::new(config.source.source_id));
    events.iter().rev().find_map(|event| match event {
        SessionEvent::Clock { source, model } if wanted.is_none_or(|w| w == *source) => {
            Some(*model)
        }
        _ => None,
    })
}

fn count_events(events: &[SessionEvent], config: Option<&DeploymentConfig>) -> EventCounts {
    let source = config.map(|config| SourceId::new(config.source.source_id));
    let mut counts = EventCounts {
        foreign_source: source.map(|_| 0),
        ..EventCounts::default()
    };
    for event in events {
        counts.total = counts.total.saturating_add(1);
        let observation = match event {
            SessionEvent::Clock { .. } => {
                counts.clock = counts.clock.saturating_add(1);
                continue;
            }
            SessionEvent::Observation(observation) => observation,
            _ => {
                counts.other = counts.other.saturating_add(1);
                continue;
            }
        };
        if let Some(source) = source
            && observation.source != source
        {
            counts.foreign_source = counts.foreign_source.map(|count| count.saturating_add(1));
        }
        let slot = match &observation.payload {
            Payload::Poses(_) => &mut counts.pose_observations,
            Payload::Markers(_) => &mut counts.marker_observations,
            Payload::Image(_) => &mut counts.images,
            Payload::Depth(_) => &mut counts.depth,
            Payload::Illumination(_) => &mut counts.illumination,
            _ => &mut counts.other,
        };
        *slot = slot.saturating_add(1);
    }
    counts
}

fn fold_health(
    events: &[SessionEvent],
    config: &DeploymentConfig,
) -> Result<SourceMocapHealth, String> {
    let source = SourceId::new(config.source.source_id);
    let mut monitor = replay_health_monitor(config).map_err(|e| e.to_string())?;
    for event in events {
        if let SessionEvent::Observation(observation) = event
            && observation.source == source
        {
            monitor.observe(observation).map_err(|e| e.to_string())?;
        }
    }
    Ok(monitor.report())
}

/// Running state of [`fold_track`].
struct TrackFold {
    series_cap: usize,
    gap_cap: usize,
    origin_nanos: Option<i64>,
    previous_secs: Option<f64>,
    previous_position: Option<[f64; 3]>,
    last_tracked_secs: Option<f64>,
    open_gap: Option<TrackGap>,
    intervals: Vec<f64>,
}

fn fold_track(events: &[SessionEvent], config: &DeploymentConfig) -> BodyTrack {
    fold_track_capped(events, config, MAX_SERIES_FRAMES, MAX_LISTED_GAPS)
}

fn fold_track_capped(
    events: &[SessionEvent],
    config: &DeploymentConfig,
    series_cap: usize,
    gap_cap: usize,
) -> BodyTrack {
    let source = SourceId::new(config.source.source_id);
    let body = config.body.id;
    let mut track = BodyTrack {
        body_name: config.body.name.clone(),
        body_id: body,
        origin: None,
        frames: Vec::new(),
        series_truncated: false,
        pose_frames: 0,
        tracked_frames: 0,
        unseen_leading_frames: 0,
        gap_frames: 0,
        gaps: Vec::new(),
        gap_count: 0,
        gaps_truncated: false,
        gaps_listed_until_secs: None,
        first_seen_secs: None,
        nonfinite_frames: 0,
        longest_gap_frames: 0,
        longest_gap_secs: None,
        stats: TrackStats::default(),
    };
    let mut fold = TrackFold {
        series_cap,
        gap_cap,
        origin_nanos: None,
        previous_secs: None,
        previous_position: None,
        last_tracked_secs: None,
        open_gap: None,
        intervals: Vec::new(),
    };
    for event in events {
        let SessionEvent::Observation(observation) = event else {
            continue;
        };
        if observation.source != source {
            continue;
        }
        let Payload::Poses(samples) = &observation.payload else {
            continue;
        };
        let stamp = observation.stamp.as_nanos();
        let origin = *fold.origin_nanos.get_or_insert(stamp);
        let t_secs = (i128::from(stamp) - i128::from(origin)) as f64 * 1.0e-9;
        let present = samples
            .iter()
            .rev()
            .find(|sample| sample.body.get() == body)
            .map(|sample| (sample.pose.translation(), sample.mean_marker_error));
        let sample = present.filter(|(position, _)| position.iter().all(|value| value.is_finite()));
        if present.is_some() && sample.is_none() {
            track.nonfinite_frames = track.nonfinite_frames.saturating_add(1);
        }
        let frame_index = track.pose_frames;
        track.pose_frames = track.pose_frames.saturating_add(1);
        if let Some(previous) = fold.previous_secs {
            let interval = t_secs - previous;
            let stats = &mut track.stats;
            stats.interval_min_secs = Some(
                stats
                    .interval_min_secs
                    .map_or(interval, |v| v.min(interval)),
            );
            stats.interval_max_secs = Some(
                stats
                    .interval_max_secs
                    .map_or(interval, |v| v.max(interval)),
            );
            if fold.intervals.len() < fold.series_cap {
                fold.intervals.push(interval);
            }
        }
        match sample {
            Some((position, residual)) => {
                record_tracked(&mut track, &mut fold, t_secs, position);
                push_frame(
                    &mut track,
                    &fold,
                    observation.seq,
                    t_secs,
                    Some(position),
                    Some(residual),
                );
            }
            None => {
                record_untracked(&mut track, &mut fold, frame_index);
                push_frame(&mut track, &fold, observation.seq, t_secs, None, None);
            }
        }
        fold.previous_secs = Some(t_secs);
    }
    if let Some(gap) = fold.open_gap.take() {
        close_gap(&mut track, &fold, gap);
    }
    finish_stats(&mut track, &mut fold);
    track.origin = fold.origin_nanos.map(Timestamp::from_nanos);
    track
}

fn push_frame(
    track: &mut BodyTrack,
    fold: &TrackFold,
    seq: u64,
    t_secs: f64,
    position: Option<[f64; 3]>,
    residual_m: Option<f64>,
) {
    if track.frames.len() < fold.series_cap {
        track.frames.push(FrameSample {
            seq,
            t_secs,
            position,
            residual_m,
        });
    } else {
        track.series_truncated = true;
    }
}

fn record_tracked(track: &mut BodyTrack, fold: &mut TrackFold, t_secs: f64, position: [f64; 3]) {
    track.tracked_frames = track.tracked_frames.saturating_add(1);
    track.first_seen_secs.get_or_insert(t_secs);
    if let Some(mut gap) = fold.open_gap.take() {
        gap.recovered_secs = Some(t_secs);
        close_gap(track, fold, gap);
        // The path inside a gap was not measured: no distance, no speed.
        fold.previous_position = None;
    }
    let stats = &mut track.stats;
    if let (Some(previous), Some(previous_secs)) = (fold.previous_position, fold.last_tracked_secs)
    {
        let step = distance(previous, position);
        stats.path_length_m += step;
        let dt = t_secs - previous_secs;
        if dt > 0.0 {
            let speed = step / dt;
            stats.peak_speed_m_s = Some(stats.peak_speed_m_s.map_or(speed, |v| v.max(speed)));
        }
    }
    let [x, y, z] = position;
    stats.bounds_min = Some(match stats.bounds_min {
        Some([min_x, min_y, min_z]) => [min_x.min(x), min_y.min(y), min_z.min(z)],
        None => position,
    });
    stats.bounds_max = Some(match stats.bounds_max {
        Some([max_x, max_y, max_z]) => [max_x.max(x), max_y.max(y), max_z.max(z)],
        None => position,
    });
    fold.previous_position = Some(position);
    fold.last_tracked_secs = Some(t_secs);
}

fn record_untracked(track: &mut BodyTrack, fold: &mut TrackFold, frame_index: u64) {
    let Some(last_tracked_secs) = fold.last_tracked_secs else {
        track.unseen_leading_frames = track.unseen_leading_frames.saturating_add(1);
        return;
    };
    track.gap_frames = track.gap_frames.saturating_add(1);
    match &mut fold.open_gap {
        Some(gap) => gap.frames = gap.frames.saturating_add(1),
        None => {
            fold.open_gap = Some(TrackGap {
                first_frame: frame_index,
                frames: 1,
                last_tracked_secs,
                recovered_secs: None,
            });
        }
    }
}

fn close_gap(track: &mut BodyTrack, fold: &TrackFold, gap: TrackGap) {
    track.gap_count = track.gap_count.saturating_add(1);
    track.longest_gap_frames = track.longest_gap_frames.max(gap.frames);
    if let Some(duration) = gap.duration_secs() {
        track.longest_gap_secs = Some(track.longest_gap_secs.map_or(duration, |v| v.max(duration)));
    }
    if track.gaps.len() < fold.gap_cap {
        track.gaps.push(gap);
    } else if !track.gaps_truncated {
        track.gaps_truncated = true;
        track.gaps_listed_until_secs = Some(gap.last_tracked_secs);
    }
}

fn finish_stats(track: &mut BodyTrack, fold: &mut TrackFold) {
    let span = fold.previous_secs;
    let stats = &mut track.stats;
    stats.span_secs = span;
    if let Some(span) = span
        && span > 0.0
        && track.pose_frames > 1
    {
        stats.measured_rate_hz = Some((track.pose_frames - 1) as f64 / span);
    }
    let seen = track
        .pose_frames
        .saturating_sub(track.unseen_leading_frames);
    if seen > 0 {
        stats.valid_fraction = Some(track.tracked_frames as f64 / seen as f64);
    }
    if !fold.intervals.is_empty() {
        fold.intervals.sort_by(f64::total_cmp);
        stats.interval_median_secs = median(&fold.intervals);
    }
}

/// The median of an ascending slice: the middle value, or the mean of the two
/// middle values for an even length; `None` when empty.
fn median(sorted: &[f64]) -> Option<f64> {
    let middle = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted.get(middle).copied()
    } else {
        let low = sorted.get(middle.checked_sub(1)?)?;
        let high = sorted.get(middle)?;
        Some(low / 2.0 + high / 2.0)
    }
}

fn distance([ax, ay, az]: [f64; 3], [bx, by, bz]: [f64; 3]) -> f64 {
    // `hypot` scales internally, so a finite displacement whose squares
    // overflow still has a finite length.
    (bx - ax).hypot(by - ay).hypot(bz - az)
}

#[cfg(test)]
mod tests {
    use super::*;
    use auga_core::config::ConfigHash;
    use auga_core::{
        Body, BodyId, Duration, Observation, Payload, Pose, Probability, Recorder, RigidBodySample,
        Rotation, World,
    };
    use auga_io::session::{SessionHeader, SessionRecorder};

    fn config() -> DeploymentConfig {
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
        config.clock.stamp_provenance = crate::config::CORRECTED_STAMP_PROVENANCE.to_owned();
        config
    }

    /// One pose observation (and an empty marker observation) per entry,
    /// 10 ms apart; `Some(x)` tracks body 7 at `(x, 0, 0)`.
    fn session(frames: &[Option<f64>], body: u32) -> Vec<u8> {
        let config = config();
        let canonical = config.canonical_toml().expect("config");
        let hash = ConfigHash::of(&config).expect("hash");
        let header = SessionHeader::new(hash, canonical).with_calibration(Vec::new());
        let mut recorder = SessionRecorder::new(header).expect("recorder");
        recorder
            .record(&SessionEvent::Clock {
                source: SourceId::new(1),
                model: auga_core::ClockModel {
                    offset: Duration::ZERO,
                    drift_ppm: 0.0,
                    confidence: Probability::new(0.5).expect("confidence"),
                    updated: Timestamp::ORIGIN,
                },
            })
            .expect("clock");
        for (seq, x) in frames.iter().enumerate() {
            let stamp = Timestamp::from_nanos(seq as i64 * 10_000_000);
            let samples = x
                .map(|x| {
                    vec![RigidBodySample {
                        body: BodyId::new(body),
                        stamp,
                        pose: Pose::<Body, World>::from_parts(
                            BodyId::new(body),
                            (),
                            [x, 0.0, 0.0],
                            Rotation::identity(),
                        )
                        .expect("finite pose"),
                        mean_marker_error: 0.001,
                    }]
                })
                .unwrap_or_default();
            for payload in [Payload::Poses(samples), Payload::Markers(Vec::new())] {
                recorder
                    .record(&SessionEvent::Observation(Observation {
                        source: SourceId::new(1),
                        seq: seq as u64,
                        stamp,
                        payload,
                    }))
                    .expect("observation");
            }
        }
        recorder.finish().expect("session")
    }

    fn session_with_config_toml(config_toml: String) -> Vec<u8> {
        let hash = ConfigHash::of(&config()).expect("hash");
        let header = SessionHeader::new(hash, config_toml).with_calibration(Vec::new());
        let mut recorder = SessionRecorder::new(header).expect("recorder");
        for source in [2, 3] {
            recorder
                .record(&SessionEvent::Observation(Observation {
                    source: SourceId::new(source),
                    seq: 0,
                    stamp: Timestamp::ORIGIN,
                    payload: Payload::Markers(Vec::new()),
                }))
                .expect("observation");
        }
        recorder.finish().expect("session")
    }

    const WALK: [Option<f64>; 7] = [None, Some(0.01), Some(0.02), None, None, Some(0.05), None];

    #[test]
    fn gaps_leading_run_and_statistics_follow_the_frames() {
        let inspection = inspect_session(&session(&WALK, 7)).expect("inspect");
        let track = inspection.track.as_ref().expect("track");
        assert_eq!(track.body_id, 7);
        assert_eq!(track.pose_frames, 7);
        assert_eq!(track.tracked_frames, 3);
        assert_eq!(track.unseen_leading_frames, 1);
        assert_eq!(track.gap_frames, 3);
        assert_eq!(track.gap_count, 2);
        assert_eq!(track.longest_gap_frames, 2);
        let [first, last] = track.gaps.as_slice() else {
            panic!("expected two gaps, got {:?}", track.gaps);
        };
        assert_eq!(first.first_frame, 3);
        assert_eq!(first.frames, 2);
        assert!((first.last_tracked_secs - 0.02).abs() < 1e-12);
        assert!((first.duration_secs().expect("recovered") - 0.03).abs() < 1e-12);
        assert_eq!(last.frames, 1);
        assert_eq!(last.recovered_secs, None, "the take ended inside the gap");
        assert!((track.longest_gap_secs.expect("longest") - 0.03).abs() < 1e-12);
        let stats = track.stats;
        assert_eq!(stats.valid_fraction, Some(0.5));
        // Only the adjacent tracked pair (frames 1, 2) contributes distance;
        // the jump across the gap was not measured.
        assert!((stats.path_length_m - 0.01).abs() < 1e-12);
        assert!((stats.peak_speed_m_s.expect("speed") - 1.0).abs() < 1e-9);
        assert!((stats.measured_rate_hz.expect("rate") - 100.0).abs() < 1e-9);
        assert!((stats.interval_median_secs.expect("median") - 0.01).abs() < 1e-12);
        assert_eq!(stats.bounds_min.map(|[x, _, _]| x), Some(0.01));
        assert_eq!(stats.bounds_max.map(|[x, _, _]| x), Some(0.05));
        assert_eq!(track.frames.len(), 7);
        assert!(!track.series_truncated && !track.gaps_truncated);
        assert_eq!(track.frames.first().map(|f| f.position), Some(None));
        assert_eq!(track.origin, Some(Timestamp::ORIGIN));
    }

    #[test]
    fn last_duplicate_body_sample_in_a_frame_wins() {
        let config = config();
        let stamp = Timestamp::from_nanos(10_000_000);
        let sample = |x| RigidBodySample {
            body: BodyId::new(7),
            stamp,
            pose: Pose::<Body, World>::from_parts(
                BodyId::new(7),
                (),
                [x, 0.0, 0.0],
                Rotation::identity(),
            )
            .expect("finite pose"),
            mean_marker_error: 0.001,
        };
        let events = [SessionEvent::Observation(Observation {
            source: SourceId::new(1),
            seq: 1,
            stamp,
            payload: Payload::Poses(vec![sample(1.0), sample(2.0)]),
        })];

        let track = fold_track(&events, &config);

        assert_eq!(track.frames[0].position, Some([2.0, 0.0, 0.0]));
        assert_eq!(track.stats.bounds_min, Some([2.0, 0.0, 0.0]));
    }

    #[test]
    fn counts_health_and_verdict_agree_with_replay() {
        let inspection = inspect_session(&session(&WALK, 7)).expect("inspect");
        assert!(inspection.config_hash_matches);
        assert_eq!(inspection.events.total, 15);
        assert_eq!(inspection.events.clock, 1);
        assert_eq!(inspection.events.pose_observations, 7);
        assert_eq!(inspection.events.marker_observations, 7);
        assert_eq!(inspection.events.foreign_source, Some(0));
        assert_eq!(inspection.terrain_payloads(), 0);
        let health = inspection
            .health
            .as_ref()
            .expect("config parsed")
            .as_ref()
            .expect("health fold");
        let row = health.body(BodyId::new(7)).expect("body row");
        let track = inspection.track.as_ref().expect("track");
        assert_eq!(row.valid_frames, track.tracked_frames);
        assert_eq!(row.gap_frames, track.gap_frames);
        assert_eq!(row.longest_gap_frames, track.longest_gap_frames);
        #[cfg(feature = "ros")]
        match &inspection.replay {
            ReplayVerdict::Accepted(digest) => {
                assert_eq!(digest.poses, 3);
                assert_eq!(Ok(digest.session_hash.clone()), inspection.stream_hash);
            }
            ReplayVerdict::Refused(reason) => panic!("replay refused: {reason}"),
        }
        #[cfg(not(feature = "ros"))]
        match &inspection.replay {
            ReplayVerdict::Refused(reason) => {
                assert!(
                    reason.contains("ROS feature is required for export"),
                    "{reason}"
                );
            }
            ReplayVerdict::Accepted(digest) => {
                panic!("replay accepted without ROS support: {digest:?}");
            }
        }
    }

    #[test]
    fn foreign_source_count_is_unknown_when_recorded_config_is_invalid() {
        let inspection =
            inspect_session(&session_with_config_toml("invalid = [".to_owned())).expect("inspect");
        assert!(inspection.config.is_err());
        assert_eq!(inspection.events.total, 2);
        assert_eq!(inspection.events.marker_observations, 2);
        assert_eq!(inspection.events.foreign_source, None);
    }

    #[test]
    fn counts_foreign_source_observations_when_config_identifies_source() {
        let events = [
            SessionEvent::Observation(Observation {
                source: SourceId::new(1),
                seq: 0,
                stamp: Timestamp::ORIGIN,
                payload: Payload::Markers(Vec::new()),
            }),
            SessionEvent::Observation(Observation {
                source: SourceId::new(2),
                seq: 0,
                stamp: Timestamp::ORIGIN,
                payload: Payload::Markers(Vec::new()),
            }),
            SessionEvent::Observation(Observation {
                source: SourceId::new(3),
                seq: 0,
                stamp: Timestamp::ORIGIN,
                payload: Payload::Markers(Vec::new()),
            }),
        ];
        let counts = count_events(&events, Some(&config()));
        assert_eq!(counts.foreign_source, Some(2));
    }

    #[test]
    fn the_latest_clock_model_is_the_last_one_for_the_recorded_source() {
        let model = |offset_nanos: i64| ClockModel {
            offset: auga_core::Duration::from_nanos(offset_nanos),
            drift_ppm: 0.0,
            confidence: auga_core::Probability::new(0.5).expect("probability"),
            updated: Timestamp::ORIGIN,
        };
        let recorded = SourceId::new(config().source.source_id);
        let other = SourceId::new(config().source.source_id.wrapping_add(1));
        let events = vec![
            SessionEvent::Clock {
                source: recorded,
                model: model(1),
            },
            SessionEvent::Clock {
                source: recorded,
                model: model(2),
            },
            SessionEvent::Clock {
                source: other,
                model: model(3),
            },
        ];
        assert_eq!(latest_clock(&events, Some(&config())), Some(model(2)));
        assert_eq!(latest_clock(&events, None), Some(model(3)));
        assert_eq!(latest_clock(&[], Some(&config())), None);
    }

    #[test]
    fn a_refused_replay_is_reported_not_raised() {
        // Body 8 is not the configured body 7: no valid pose for it.
        let inspection = inspect_session(&session(&[Some(0.0), Some(0.1)], 8)).expect("inspect");
        let track = inspection.track.as_ref().expect("track");
        assert_eq!(track.tracked_frames, 0);
        assert_eq!(track.unseen_leading_frames, 2);
        assert_eq!(track.stats.valid_fraction, None, "no evidence is not 0 %");
        match &inspection.replay {
            ReplayVerdict::Refused(reason) => {
                assert!(reason.contains("no valid pose"), "{reason}");
            }
            ReplayVerdict::Accepted(_) => panic!("replay accepted a body-less session"),
        }
    }

    #[test]
    fn an_unreadable_container_is_an_error() {
        let mut bytes = session(&WALK, 7);
        let last = bytes.len() - 1;
        bytes[last] ^= 1;
        assert!(matches!(
            inspect_session(&bytes),
            Err(InspectError::Open(_))
        ));
        assert!(matches!(
            inspect_session(b"not a session"),
            Err(InspectError::Open(_))
        ));
    }

    #[test]
    fn caps_truncate_lists_and_say_so() {
        let bytes = session(&WALK, 7);
        let replayer = SessionReplayer::open(&bytes).expect("open");
        let track = fold_track_capped(replayer.events(), &config(), 2, 1);
        assert_eq!(track.frames.len(), 2);
        assert!(track.series_truncated);
        assert_eq!(track.gaps.len(), 1);
        assert!(track.gaps_truncated);
        // Counts still cover every frame and gap.
        assert_eq!(track.pose_frames, 7);
        assert_eq!(track.gap_count, 2);
        assert_eq!(track.longest_gap_frames, 2);
        // The one listed gap describes the track exactly up to the last
        // tracked frame before the first unlisted gap (frame 5, 0.05 s).
        let until = track.gaps_listed_until_secs.expect("listed until");
        assert!((until - 0.05).abs() < 1e-12);
        assert!((track.first_seen_secs.expect("seen") - 0.01).abs() < 1e-12);
    }

    #[test]
    fn a_non_finite_stored_position_refuses_inspection_on_load() {
        let clean = session(&[Some(0.0), Some(123.456), Some(0.02)], 7);
        let needle: Vec<_> = [123.456_f64, 0.0, 0.0]
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .collect();
        let hits: Vec<_> = clean
            .windows(needle.len())
            .enumerate()
            .filter(|(_, window)| *window == needle)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(hits.len(), 1, "unique encoded pose translation");
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut bytes = clean.clone();
            bytes[hits[0]..hits[0] + 8].copy_from_slice(&value.to_le_bytes());
            let end = bytes.len() - 32;
            let checksum = *blake3::hash(&bytes[..end]).as_bytes();
            bytes[end..].copy_from_slice(&checksum);
            let error =
                inspect_session(&bytes).expect_err("non-finite stored pose refuses at load");
            assert!(
                matches!(error, InspectError::Open(ref message) if message.contains("non-finite pose translation on axis 0")),
                "{error}"
            );
        }
        let clean = inspect_session(&session(&WALK, 7)).expect("inspect");
        assert_eq!(clean.track.expect("track").nonfinite_frames, 0);
    }

    #[test]
    fn median_and_distance_edge_cases() {
        assert_eq!(median(&[]), None);
        assert_eq!(median(&[2.0]), Some(2.0));
        assert_eq!(median(&[1.0, 3.0]), Some(2.0));
        assert_eq!(median(&[1.0, 2.0, 9.0]), Some(2.0));
        assert_eq!(median(&[f64::MAX, f64::MAX]), Some(f64::MAX));
        // Squaring 1e200 overflows; the length does not.
        assert_eq!(distance([0.0; 3], [1e200, 0.0, 0.0]), 1e200);
        assert_eq!(distance([0.0; 3], [3.0, 4.0, 12.0]), 13.0);
    }
}
