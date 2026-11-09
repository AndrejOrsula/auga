//! Command-line interface for `auga`.
//!
//! The binary never panics on its own paths: every failure is a message on
//! stderr and a nonzero exit code.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod calibrate;
mod capture;
mod dem_live;
mod inspect_report;
mod live;
mod pivot_artifact;
mod publish_replay;
mod unicode;

use std::fs::{self, OpenOptions};
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use auga::config::DeploymentConfig;
use auga::{
    RunProgress, RunStop, RunSummary, inspect_session, replay_session, run_session_with_progress,
};
use auga_core::BodyId;
use auga_core::HealthState;
use auga_core::config::ConfigSchema;
use auga_core::config::demo::DemoConfig;
use auga_io::mocap::health::SourceMocapHealth;
use clap::{Parser, Subcommand};

/// Upper bound of `dem-live --queue`: the subscriber's own
/// [`auga_io::ext_depth::MAX_QUEUE`], so the CLI range cannot drift from the
/// limit `ExtDepthSubscriber::declare` enforces. The assertion is checked at
/// compile time and makes the widening below lossless; `--queue` is a `u16`.
const DEM_LIVE_MAX_QUEUE: i64 = {
    assert!(auga_io::ext_depth::MAX_QUEUE <= u16::MAX as usize);
    auga_io::ext_depth::MAX_QUEUE as i64
};

/// Top-level argument parser.
#[derive(Parser, Debug)]
#[command(
    name = "auga",
    version,
    about = "Terrain mapping for lunar-analogue facilities"
)]
struct Cli {
    /// The command to run.
    #[command(subcommand)]
    command: Command,
}

/// Top-level subcommands.
#[derive(Subcommand, Debug)]
enum Command {
    /// Configuration tooling.
    Config {
        /// The config operation to run.
        #[command(subcommand)]
        command: ConfigCommand,
    },
    /// Calibration tooling.
    Calibrate {
        /// The calibration operation to run.
        #[command(subcommand)]
        command: CalibrateCommand,
    },
    Capture {
        /// The capture operation to run.
        #[command(subcommand)]
        command: CaptureCommand,
    },
    /// Record a bounded receive-only NatNet session.
    ///
    /// Once the first frame establishes a session, an early receive, health,
    /// or recorder failure still writes the accepted events to the output.
    /// An existing output path is refused before connecting.
    Run {
        /// Deployment TOML.
        #[arg(long)]
        config: PathBuf,
        /// Output AUGASES session path.
        #[arg(long)]
        output: PathBuf,
        /// Optional bound overriding limits.max_frames.
        #[arg(long)]
        max_frames: Option<usize>,
        /// Print `connected …` / `progress …` lines instead of the live panel
        /// even when stderr is a terminal. Without a terminal the lines are
        /// always used. The panel needs at least 80 columns and a terminal
        /// that draws East Asian Ambiguous characters (box drawing, `·`, `●`)
        /// one cell wide, the default outside CJK width settings; use
        /// `--plain` otherwise.
        #[arg(long)]
        plain: bool,
    },
    /// Inspect a recorded AUGASES session: identity, track, tracking gaps,
    /// health and the replay verdict.
    ///
    /// Prints a text report on stdout; `--html` also writes one
    /// self-contained HTML report (no network access) with a top view of the
    /// body path, a tracking timeline and the tables. Inspection is
    /// structural: it exits 0 whenever the container opens, also when replay
    /// refuses the session — the report's replay line is the validation
    /// status. An existing `--html` path is refused.
    Inspect {
        /// Input AUGASES session path.
        #[arg(long)]
        session: PathBuf,
        /// Optional path the HTML report is written to (must not exist).
        #[arg(long)]
        html: Option<PathBuf>,
    },
    /// Replay an AUGASES session and write deterministic AUGAEXP/1 bytes.
    Replay {
        /// Input AUGASES session path.
        #[arg(long)]
        session: PathBuf,
        /// Output export path (must not already exist).
        #[arg(long)]
        output: PathBuf,
    },
    /// Publish a validated recorded-session timeline on the stock ROS topics.
    ///
    /// Requires `ZENOH_CONFIG` to name a Zenoh JSON, JSON5 or YAML
    /// configuration file (`.json`, `.json5`, `.yaml` or `.yml`). Uses ROS
    /// domain 0 and publishes `/auga/dem`, `/auga/cloud` and `/auga/health`.
    PublishReplay {
        /// Input AUGASES session path.
        session: PathBuf,
        /// Root-namespace ROS graph node name (1–255 ASCII letters/digits/_;
        /// first character must be a letter or _).
        #[arg(long, default_value = "auga_replay")]
        node_name: Box<str>,
        /// Publish without ROS graph liveliness tokens.
        #[arg(long)]
        no_graph: bool,
    },
    /// Export replayed products as deterministic AUGAEXP/1 bytes.
    Export {
        /// Input AUGASES session path.
        #[arg(long)]
        session: PathBuf,
        /// Output export path (must not already exist).
        #[arg(long)]
        output: PathBuf,
    },
    /// Subscribes to depth --key and --change-key on the same session.
    /// Integrates valid depth into a TSDF whose voxel is --resolution and
    /// publishes measured DEM cells on --topic after both queues settle for
    /// --settle-ms, or the newest accepted input stamp advances --period-ms.
    /// No clock is read. Cloud stamps and --stale-after-ms use depth stamps.
    /// Change hints retain measured heights as Stale until a strictly later
    /// depth pixel re-observes their column. Disable hints with --no-change.
    /// Without --connect/--listen, the session uses ZENOH_CONFIG.
    /// Maturity: demonstrator; variances omit range, pose and calibration
    /// uncertainty.
    DemLive {
        /// Root-namespace ROS graph node name (1–255 ASCII letters/digits/_;
        /// first character must be a letter or _).
        #[arg(long, default_value = "auga_dem_live")]
        node_name: Box<str>,
        /// Publish without ROS graph liveliness tokens.
        #[arg(long)]
        no_graph: bool,
        /// DEM cell and TSDF voxel edge, metres.
        #[arg(long, default_value_t = 0.025)]
        resolution: f32,
        /// TSDF truncation band, voxels.
        #[arg(long, default_value_t = 4.0)]
        truncation_voxels: f32,
        /// TSDF block-pool capacity.
        #[arg(long, default_value_t = 65_536)]
        block_capacity: usize,
        /// Integrator weight cap.
        #[arg(long, default_value_t = 100)]
        w_max: u16,
        /// Contradiction decay λ, within [0, 1]: on a voxel sign flip
        /// the stored weight is multiplied by λ before averaging. 1 is
        /// neutral; lower values let newer evidence of a changed surface
        /// replace the older one sooner.
        #[arg(long, default_value_t = 1.0)]
        contradiction_lambda: f32,
        /// Clear a change-marked column's earlier evidence when a later depth
        /// frame observes it, so the new surface replaces the old one.
        #[arg(long)]
        change_reset: bool,
        /// Input-stamp interval after which a cloud is due even while inputs
        /// keep arriving, milliseconds.
        #[arg(long, default_value_t = 1000, value_parser = clap::value_parser!(u64).range(1..))]
        period_ms: u64,
        /// Receive silence after which a batch counts as complete and a
        /// cloud is published, milliseconds.
        #[arg(long, default_value_t = 250, value_parser = clap::value_parser!(u64).range(1..))]
        settle_ms: u64,
        /// Age, measured from the newest frame stamp, after which a
        /// measured cell is reported Stale; never when omitted.
        #[arg(long)]
        stale_after_ms: Option<u64>,
        /// Point-cloud topic.
        #[arg(long, default_value = "/auga/cloud")]
        topic: String,
        /// TF frame id of the cloud.
        #[arg(long, default_value = "map")]
        frame_id: String,
        /// ROS domain id.
        #[arg(long, default_value_t = 0)]
        domain: u32,
        /// Zenoh key expression of the depth frames.
        #[arg(long, default_value = auga_io::ext_depth::KEY_EXPR)]
        key: String,
        /// Change-report key expression; reports mark measured cells Stale
        /// until a strictly later depth pixel re-observes their column.
        #[arg(long, default_value = auga_io::ext_change::KEY_EXPR)]
        change_key: String,
        /// Disable external change reports.
        #[arg(long)]
        no_change: bool,
        /// Zenoh mode with explicit endpoints: `peer` or `client`.
        #[arg(long, default_value = "peer")]
        mode: String,
        /// Zenoh endpoint to connect to (repeatable), e.g. tcp/127.0.0.1:7447.
        #[arg(long)]
        connect: Vec<String>,
        /// Zenoh endpoint to listen on (repeatable).
        #[arg(long)]
        listen: Vec<String>,
        /// Capacity of each depth/change receive queue; oldest dropped when
        /// full. Each queued sample is at most `auga_io::ext_depth::MAX_FRAME_BYTES`
        /// (about 64 MiB); a `ZENOH_CONFIG` session keeps its own
        /// `max_message_size` only where that is tighter. At most
        /// `auga_io::ext_depth::MAX_QUEUE` (4096).
        #[arg(long, default_value_t = 64, value_parser = clap::value_parser!(u16).range(1..=DEM_LIVE_MAX_QUEUE))]
        queue: u16,
        /// Stop after this many accepted frames.
        #[arg(long)]
        max_frames: Option<u64>,
        /// Stop after this many clouds offered to the publisher (an empty
        /// or dropped cloud does not count).
        #[arg(long)]
        max_clouds: Option<u64>,
        /// Stop after this many seconds without an accepted frame or change report,
        /// counted in `--settle-ms` receive timeouts (no clock is read).
        /// Refused inputs do not reset the count, but they arrive instead
        /// of a timeout, so a gapless flood of refused traffic delays the
        /// exit; stop such a run with a signal.
        #[arg(long)]
        idle_exit_s: Option<u64>,
    },
}

/// `auga capture …` subcommands.
#[derive(Subcommand, Debug)]
enum CaptureCommand {
    /// Capture uncertainty-bearing ground-truth contact points.
    ///
    /// Reads a recorded `AUGASES` session, a pivot artifact written by
    /// `auga calibrate wand-pivot --output`, and a capture config; detects
    /// dwells of the calibrated wand tip; and writes contact points, each
    /// carrying its composed σ_gt, plus coverage against the configured
    /// stratified plan. The capture config selects a material and a validated
    /// characterisation file; the material's positive finite penetration σ
    /// and maturity are taken from that file. Characterisation paths are
    /// resolved relative to the capture config's directory. These points are
    /// evaluation-only and never feed the map.
    GroundTruth {
        /// Path to the recorded `AUGASES` capture session.
        #[arg(long)]
        session: PathBuf,
        /// Path to the pivot artifact (from `calibrate wand-pivot --output`).
        #[arg(long)]
        pivot: PathBuf,
        /// Path to the capture config (TOML: `[dwell]`, `[material]`, `[plan]`).
        #[arg(long)]
        config: PathBuf,
        /// Path for new ground-truth TOML output (must not already exist).
        #[arg(long)]
        output: PathBuf,
    },
}

/// `auga calibrate …` subcommands.
#[derive(Subcommand, Debug)]
enum CalibrateCommand {
    /// Solve the wand tip offset from a recorded pivot session.
    ///
    /// Reads the pose samples of the chosen body from a recorded `AUGASES`
    /// session, solves the pivot least-squares problem, and accepts the fit
    /// only when its RMS residual is at or below 0.5 mm. A fit above the
    /// threshold, or a degenerate pivot (single-axis rotation, too few
    /// samples), exits nonzero with the reason on stderr — there is no flag
    /// that overrides the acceptance gate.
    WandPivot {
        /// Path to the recorded `AUGASES` session file.
        #[arg(long)]
        session: PathBuf,
        /// Identifier of the wand rigid body inside the session.
        #[arg(long)]
        body: u32,
        /// Optional path for a new pivot artifact — only on acceptance; an
        /// existing path, rejected fit or refused fit writes nothing.
        #[arg(long)]
        output: Option<PathBuf>,
    },
}

/// `auga config …` subcommands.
#[derive(Subcommand, Debug)]
enum ConfigCommand {
    /// Print the self-documenting configuration schema.
    ///
    /// Lists every parameter with its full field path, type, unit,
    /// description, bounds and default for both the demo and deployment
    /// configurations.
    Schema,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(&cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {}", sanitize_error(&message));
            ExitCode::FAILURE
        }
    }
}

/// Dispatches a parsed invocation; every failure comes back as the message
/// for stderr.
fn run(cli: &Cli) -> Result<(), String> {
    match &cli.command {
        Command::Config {
            command: ConfigCommand::Schema,
        } => {
            // `write!` instead of `print!`: a closed stdout (broken pipe)
            // must be an error exit, not a panic.
            let mut stdout = std::io::stdout().lock();
            write!(
                stdout,
                "{}\n{}",
                DemoConfig::schema(),
                DeploymentConfig::schema()
            )
            .map_err(|e| e.to_string())
        }
        Command::Calibrate {
            command:
                CalibrateCommand::WandPivot {
                    session,
                    body,
                    output,
                },
        } => {
            let mut stdout = std::io::stdout().lock();
            calibrate::run_wand_pivot(session, BodyId::new(*body), output.as_deref(), &mut stdout)
        }
        Command::Capture {
            command:
                CaptureCommand::GroundTruth {
                    session,
                    pivot,
                    config,
                    output,
                },
        } => {
            let mut stdout = std::io::stdout().lock();
            capture::run_capture(session, pivot, config, output, &mut stdout)
        }
        Command::Run {
            config,
            output,
            max_frames,
            plain,
        } => {
            let mut reporter = RunReporter::new(config, output, *plain);
            let summary = run_session_with_progress(config, output, *max_frames, |progress| {
                reporter.progress(progress);
            })
            .map_err(|e| e.to_string())?;
            reporter.finish(&summary);
            let stop_name = match &summary.stop {
                RunStop::FrameLimit => "frame_limit",
                RunStop::Early(_) => "early",
            };
            if summary.skipped_server_info > 0
                || summary.skipped_message_strings > 0
                || summary.skipped_wrong_peers > 0
            {
                eprintln!(
                    "skipped NatNet datagrams: server_info={} message_string={} wrong_peer={}",
                    summary.skipped_server_info,
                    summary.skipped_message_strings,
                    summary.skipped_wrong_peers
                );
            }
            if summary.dropped_body_ids > 0 {
                eprintln!(
                    "dropped NatNet rigid bodies: negative_streaming_id={}",
                    summary.dropped_body_ids
                );
            }
            if summary.dropped_non_finite_translations > 0 {
                eprintln!(
                    "dropped NatNet rigid bodies: non_finite_translation={}",
                    summary.dropped_non_finite_translations
                );
            }
            if let Some(change) = &summary.last_server_info_change {
                eprintln!(
                    "NatNet server info changed mid-session in fields that do not affect \
                     decoding or timing (not recorded in the session file): {}",
                    live::sanitize(change)
                );
            }
            let mut stdout = std::io::stdout().lock();
            writeln!(stdout, "{}", summary_line(&summary, stop_name)).map_err(|e| e.to_string())?;
            match summary.stop {
                RunStop::FrameLimit if summary.valid_poses > 0 => Ok(()),
                RunStop::FrameLimit => Err(format!(
                    "run captured no valid pose for the resolved body; session written to {}",
                    output.display()
                )),
                RunStop::Early(cause) => Err(format!(
                    "run stopped early: {cause}; session written to {}",
                    output.display()
                )),
            }
        }
        Command::Inspect { session, html } => run_inspect(session, html.as_deref()),
        Command::Replay { session, output } | Command::Export { session, output } => {
            let bytes = fs::read(session).map_err(|e| e.to_string())?;
            let products = replay_session(&bytes).map_err(|e| e.to_string())?;
            write_new_output(output, "replay export", |file| {
                file.write_all(&products.export.bytes)
            })?;
            let mut stdout = std::io::stdout().lock();
            writeln!(
                stdout,
                "exported poses={} exclusions={} health_records={} ros_records={} bytes={} session_hash={} pose_hash={} exclusion_hash={} health_hash={} ros_hash={}",
                products.poses.count,
                products.exclusions.count,
                products.health.count,
                products.ros.count,
                products.export.bytes.len(),
                products
                    .session_hash
                    .as_bytes()
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>(),
                products.poses.hash.iter().map(|b| format!("{b:02x}")).collect::<String>(),
                products.exclusions.hash.iter().map(|b| format!("{b:02x}")).collect::<String>(),
                products.health.hash.iter().map(|b| format!("{b:02x}")).collect::<String>(),
                products.ros.hash.iter().map(|b| format!("{b:02x}")).collect::<String>(),
            )
            .map_err(|e| e.to_string())
        }
        Command::PublishReplay {
            session,
            node_name,
            no_graph,
        } => publish_replay::run(session, node_name, *no_graph),
        Command::DemLive {
            node_name,
            no_graph,
            resolution,
            truncation_voxels,
            block_capacity,
            w_max,
            contradiction_lambda,
            change_reset,
            period_ms,
            settle_ms,
            stale_after_ms,
            topic,
            frame_id,
            domain,
            key,
            change_key,
            no_change,
            mode,
            connect,
            listen,
            queue,
            max_frames,
            max_clouds,
            idle_exit_s,
        } => dem_live::run(&dem_live::Options {
            node_name: node_name.clone(),
            no_graph: *no_graph,
            resolution_m: *resolution,
            truncation_voxels: *truncation_voxels,
            block_capacity: *block_capacity,
            w_max: *w_max,
            contradiction_lambda: *contradiction_lambda,
            change_reset: *change_reset,
            period: std::time::Duration::from_millis(*period_ms),
            stale_after: stale_after_ms.map(std::time::Duration::from_millis),
            topic: topic.clone(),
            frame_id: frame_id.clone(),
            domain: *domain,
            key: key.clone(),
            change_key: change_key.clone(),
            no_change: *no_change,
            mode: mode.clone(),
            connect: connect.clone(),
            listen: listen.clone(),
            queue: usize::from(*queue),
            settle: std::time::Duration::from_millis(*settle_ms),
            max_frames: *max_frames,
            max_clouds: *max_clouds,
            idle_exit: idle_exit_s.map(std::time::Duration::from_secs),
        }),
    }
}

/// Prints `auga run` progress on stderr: the live panel when stderr is a
/// terminal (and `--plain` is not given), otherwise the `connected …` and
/// `progress …` lines. Every write is best effort: a closed stderr must not
/// abort a take that is still recording.
struct RunReporter {
    panel: Option<live::LivePanel>,
    connected: bool,
    last: Option<RunProgress>,
}

impl RunReporter {
    fn new(config: &Path, output: &Path, plain: bool) -> Self {
        let panel = if panel_wanted(plain, std::io::stderr().is_terminal()) {
            // The run parses the same file again and reports any error; a
            // config the panel cannot read simply means plain lines.
            fs::File::open(config)
                .ok()
                .and_then(read_panel_config)
                .and_then(|text| DeploymentConfig::from_toml(&text).ok())
                .map(|deployment| {
                    let colour = std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty());
                    let mut stderr = std::io::stderr().lock();
                    let _ = writeln!(
                        stderr,
                        "auga run: connecting to {} on interface {} ({} data port {})…",
                        live::sanitize(&deployment.source.server),
                        live::sanitize(&deployment.source.interface),
                        live::sanitize(&deployment.source.delivery),
                        deployment.source.data_port
                    );
                    live::LivePanel::new(
                        output.display().to_string(),
                        deployment.source.nominal_rate_hz,
                        live::Arena::from_config(&deployment),
                        colour,
                    )
                })
        } else {
            None
        };
        Self {
            panel,
            connected: false,
            last: None,
        }
    }

    fn progress(&mut self, progress: &RunProgress) {
        let mut stderr = std::io::stderr().lock();
        // The library's first callback is the connection report; every later
        // one is a periodic count update.
        if !self.connected {
            self.connected = true;
            let _ = writeln!(
                stderr,
                "{}",
                connection_line(&progress.body_name, progress.body_id)
            );
            if self.panel.is_none() {
                return;
            }
        }
        match &mut self.panel {
            Some(panel) => {
                let _ = stderr.write_all(panel.update(progress).as_bytes());
            }
            None => {
                let _ = writeln!(stderr, "{}", progress_line(progress));
            }
        }
        let _ = stderr.flush();
        self.last = Some(progress.clone());
    }

    fn finish(&mut self, summary: &RunSummary) {
        let (Some(panel), Some(last)) = (&mut self.panel, &self.last) else {
            return;
        };
        let outcome = match &summary.stop {
            RunStop::FrameLimit if summary.valid_poses > 0 => "✔ finished, session written",
            RunStop::FrameLimit => "✖ no valid pose, session written",
            RunStop::Early(_) => "✖ stopped early, session written",
        };
        let final_progress = final_progress(last, summary);
        let mut stderr = std::io::stderr().lock();
        let _ = stderr.write_all(panel.finish(&final_progress, outcome).as_bytes());
        let _ = stderr.flush();
    }
}

/// Reads no more than the same bounded config size accepted by the facade.
fn read_panel_config(input: impl std::io::Read) -> Option<String> {
    auga::run::read_bounded_config(input).ok()
}

/// The panel's last state: the run's final counts and tracking state, which
/// can be newer than the last periodic progress report.
fn final_progress(last: &RunProgress, summary: &RunSummary) -> RunProgress {
    RunProgress {
        frames: summary.frames,
        valid_poses: summary.valid_poses,
        events: summary.events,
        lost_frames: summary.lost_frames,
        latest_position: summary.latest_position,
        health: summary.health.clone(),
        health_queried_at: summary.health_queried_at,
        ..last.clone()
    }
}

/// Whether `auga run` draws the live panel: only on a terminal, and never
/// with `--plain`.
fn panel_wanted(plain: bool, stderr_is_terminal: bool) -> bool {
    !plain && stderr_is_terminal
}

/// `auga inspect`: the text report on stdout and, with `html`, the HTML
/// report at a path that must not exist yet.
fn run_inspect(session: &Path, html: Option<&Path>) -> Result<(), String> {
    if let Some(path) = html {
        refuse_existing(path)?;
    }
    let bytes = fs::read(session).map_err(|e| format!("cannot read {}: {e}", session.display()))?;
    let inspection = inspect_session(&bytes).map_err(|e| e.to_string())?;
    let name = session.display().to_string();
    let mut text = inspect_report::render_text(&inspection, &name);
    if let Some(path) = html {
        let report = inspect_report::render_html(&inspection, &name);
        write_new_output(path, "HTML report", |file| {
            file.write_all(report.as_bytes())
        })?;
        text.push_str(&format!(
            "\nHTML report written to {}\n",
            inspect_report::field(&path.display().to_string())
        ));
    }
    let mut stdout = std::io::stdout().lock();
    stdout
        .write_all(inspect_report::terminal_safe(&text).as_bytes())
        .map_err(|e| e.to_string())
}

/// Refuses a path that already exists (a dangling symlink counts).
fn refuse_existing(path: &Path) -> Result<(), String> {
    match fs::symlink_metadata(path) {
        Ok(_) => Err(format!("output path already exists: {}", path.display())),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(format!(
            "cannot check output path {}: {error}",
            path.display()
        )),
    }
}

/// Creates the `description` output at `path` with [`write_new_file`],
/// rendering its failure for stderr.
fn write_new_output(
    path: &Path,
    description: &str,
    write: impl FnOnce(&mut dyn Write) -> io::Result<()>,
) -> Result<(), String> {
    write_new_file(path, write).map_err(|error| match error {
        NewFileError::Create(e) => format!(
            "cannot create {description} {} without replacing an existing path: {e}",
            path.display()
        ),
        partial @ NewFileError::Partial { .. } => {
            format!("cannot write {description} {}: {partial}", path.display())
        }
    })
}

/// Why [`write_new_file`] failed.
#[derive(Debug)]
pub(crate) enum NewFileError {
    /// The path could not be created; this call left nothing there.
    Create(io::Error),
    /// The created file could not be written, flushed or synced.
    Partial {
        /// The underlying failure.
        error: io::Error,
        /// The output path, as displayed.
        path: String,
        /// What the path holds after the failure.
        left: Leftover,
    },
}

/// What a failed [`write_new_file`] left at its path, checked after the
/// failure. This mirrors the check in `auga::run`, which keeps its own copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    not(unix),
    allow(
        dead_code,
        reason = "off Unix the created file cannot be told from another file"
    )
)]
pub(crate) enum Leftover {
    /// The path still names the file this call created and holds open: the
    /// partial file, which a retry under the same name would refuse.
    PartialFile,
    /// Nothing is at the path: something else removed or moved the file.
    Nothing,
    /// The path names a different file, which this call never wrote.
    OtherFile,
    /// Unknown whether the path names the created file: off Unix, or the
    /// file's or the path's metadata could not be read.
    Unknown,
}

/// Device and inode numbers: on Unix, what tells whether a path still names
/// the file this call created.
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

impl Leftover {
    /// What `path` holds now. `created` is the id of the file this call
    /// created, read from the handle it still holds open, so no other file
    /// can have taken that id since.
    fn at(path: &Path, created: Option<FileId>) -> Self {
        #[cfg(not(unix))]
        let _ = created;
        match fs::symlink_metadata(path) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => Self::Nothing,
            #[cfg(unix)]
            Ok(now) if created == Some(file_id(&now)) => Self::PartialFile,
            #[cfg(unix)]
            Ok(_) if created.is_some() => Self::OtherFile,
            _ => Self::Unknown,
        }
    }
}

impl std::fmt::Display for NewFileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Create(error) => write!(f, "{error}"),
            Self::Partial { error, path, left } => match left {
                Leftover::PartialFile => write!(
                    f,
                    "{error}; a partial file remains at {path} and must be removed before \
                     retrying"
                ),
                Leftover::Nothing => write!(
                    f,
                    "{error}; nothing remains at {path}: the partial output was removed or \
                     moved by something else"
                ),
                Leftover::OtherFile => write!(
                    f,
                    "{error}; {path} now holds a file this run did not write, which this run \
                     left untouched"
                ),
                Leftover::Unknown => write!(
                    f,
                    "{error}; the output at {path} may be partial and this run left it in \
                     place; check it is the file this run wrote before removing it"
                ),
            },
        }
    }
}

/// Creates `path` without following or replacing an existing path, fills it
/// with `write`, then flushes it and syncs it to storage (`sync_all`) before
/// reporting success. Every CLI file writer goes through here.
pub(crate) fn write_new_file(
    path: &Path,
    write: impl FnOnce(&mut dyn Write) -> io::Result<()>,
) -> Result<(), NewFileError> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(NewFileError::Create)?;
    let created = open_file_id(&file);
    fill_and_sync(&mut file, path, created, write, fs::File::sync_all)
}

/// [`write_new_file`] after the create: `write`, flush, then `sync`. Any
/// failure is [`NewFileError::Partial`], leaves `output` and `path` as they
/// are and says what `path` holds ([`Leftover::at`], given `created`, the id
/// of the file created there).
fn fill_and_sync<W: Write>(
    output: &mut W,
    path: &Path,
    created: Option<FileId>,
    write: impl FnOnce(&mut dyn Write) -> io::Result<()>,
    sync: impl FnOnce(&W) -> io::Result<()>,
) -> Result<(), NewFileError> {
    write(output)
        .and_then(|()| output.flush())
        .and_then(|()| sync(output))
        .map_err(|error| NewFileError::Partial {
            error,
            path: path.display().to_string(),
            left: Leftover::at(path, created),
        })
}

/// Makes terminal control and format characters visible in returned errors.
/// Line feeds stay, so multi-line messages such as a TOML parse snippet keep
/// their layout, and each continuation line is indented, so text carried in
/// the message cannot start a line of its own.
fn sanitize_error(message: &str) -> String {
    let mut safe = String::new();
    for c in message.chars() {
        if c == '\n' {
            safe.push_str("\n  ");
        } else if c.is_control() {
            safe.push_str(&format!("\\u{{{:04X}}}", u32::from(c)));
        } else {
            safe.push_str(&live::sanitize(&c.to_string()));
        }
    }
    safe
}

/// The connection report. An ordinary body name prints byte for byte; on
/// either terminal a name cannot carry escapes or break the line.
fn connection_line(body_name: &str, body_id: u32) -> String {
    format!(
        "connected body={} natnet_id={body_id}",
        live::sanitize(body_name)
    )
}

fn health_label(health: Option<&SourceMocapHealth>) -> &'static str {
    health_label_state(health.and_then(|health| health.state.map(|state| state.state)))
}

fn health_label_state(state: Option<HealthState>) -> &'static str {
    match state {
        Some(HealthState::Ok) => "healthy",
        Some(HealthState::Degraded) => "degraded",
        Some(HealthState::Down) => "down",
        None => "unknown",
    }
}

fn progress_line(progress: &RunProgress) -> String {
    format!(
        "progress frames={} valid_poses={} events={} health={}",
        progress.frames,
        progress.valid_poses,
        progress.events,
        health_label(progress.health.as_ref())
    )
}

fn summary_line(summary: &RunSummary, stop_name: &str) -> String {
    format!(
        "recorded frames={} valid_poses={} bytes={} config_hash={} stop={} health={}",
        summary.frames,
        summary.valid_poses,
        summary.bytes,
        summary.config_hash.to_hex(),
        stop_name,
        health_label(summary.health.as_ref())
    )
}

#[cfg(test)]
mod tests {
    use super::{
        NewFileError, RunProgress, RunStop, RunSummary, connection_line, fill_and_sync,
        final_progress, health_label_state, open_file_id, panel_wanted, progress_line,
        read_panel_config, sanitize_error, summary_line, write_new_output,
    };
    use auga::config::DeploymentConfig;
    use auga_core::{
        Capability, CapabilitySet, ConfigHash, DeviceProvenance, Duration, HealthState,
        SourceDescriptor, SourceHealth, SourceId, Timestamp,
    };
    use auga_io::mocap::health::{HealthPolicy, MocapHealthMonitor};
    use std::cell::Cell;
    use std::io;
    use std::io::Cursor;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn temp_path() -> PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        std::env::temp_dir().join(format!(
            "auga-cli-write-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ))
    }

    #[test]
    fn dem_live_queue_range_is_the_subscriber_limit() {
        use clap::Parser;
        let max = auga_io::ext_depth::MAX_QUEUE;
        let at_max = max.to_string();
        let over = (max + 1).to_string();
        assert!(super::Cli::try_parse_from(["auga", "dem-live", "--queue", &at_max]).is_ok());
        let refused = super::Cli::try_parse_from(["auga", "dem-live", "--queue", &over])
            .expect_err("a queue above MAX_QUEUE is refused");
        assert_eq!(refused.kind(), clap::error::ErrorKind::ValueValidation);
        assert!(super::Cli::try_parse_from(["auga", "dem-live", "--queue", "0"]).is_err());
    }

    #[test]
    fn terminal_panel_config_reader_stops_at_one_byte_over_limit() {
        let mut input = Cursor::new(vec![b'x'; 2 * 1024 * 1024]);
        assert!(read_panel_config(&mut input).is_none());
        assert_eq!(input.position(), 1024 * 1024 + 1);
    }

    #[test]
    fn progress_and_summary_lines_append_explicit_health_labels() {
        let descriptor = SourceDescriptor {
            source: SourceId::new(1),
            provenance: DeviceProvenance::default(),
            capabilities: CapabilitySet::from_slice(&[
                Capability::OpticalTracking,
                Capability::Pose,
                Capability::Markers,
            ]),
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
        let monitor = MocapHealthMonitor::new(&descriptor, policy).expect("monitor");
        let mut report = monitor.report_at(Timestamp::ORIGIN);
        let progress = RunProgress {
            body_name: "body".to_owned(),
            body_id: 1,
            frames: 2,
            valid_poses: 1,
            events: 6,
            lost_frames: 1,
            latest_position: None,
            max_frames: 10,
            health: None,
            health_queried_at: None,
        };
        let mut summary = RunSummary {
            frames: 2,
            valid_poses: 1,
            lost_frames: 1,
            events: 6,
            skipped_server_info: 0,
            skipped_message_strings: 0,
            skipped_wrong_peers: 0,
            dropped_body_ids: 0,
            dropped_non_finite_translations: 0,
            last_server_info_change: None,
            latest_position: None,
            health: None,
            health_queried_at: None,
            bytes: 12,
            config_hash: ConfigHash::of(&DeploymentConfig::example()).expect("config hash"),
            stop: RunStop::FrameLimit,
        };
        for (state, label) in [
            (HealthState::Ok, "healthy"),
            (HealthState::Degraded, "degraded"),
            (HealthState::Down, "down"),
        ] {
            report.state = Some(SourceHealth {
                state,
                since: Timestamp::ORIGIN,
            });
            let mut live_progress = progress.clone();
            live_progress.health = Some(report.clone());
            summary.health = Some(report.clone());
            assert!(progress_line(&live_progress).ends_with(&format!("health={label}")));
            assert!(summary_line(&summary, "frame_limit").ends_with(&format!("health={label}")));
            assert_eq!(health_label_state(Some(state)), label);
        }
        assert!(progress_line(&progress).ends_with("health=unknown"));
        summary.health = None;
        assert!(summary_line(&summary, "frame_limit").ends_with("health=unknown"));
        assert_eq!(health_label_state(None), "unknown");
    }

    #[test]
    fn connection_line_keeps_ordinary_names_and_neutralises_controls() {
        assert_eq!(
            connection_line("loop-body", 7),
            "connected body=loop-body natnet_id=7"
        );
        assert_eq!(
            connection_line("Ræven-2", 3),
            "connected body=Ræven-2 natnet_id=3"
        );
        let line = connection_line("leo\nprogress frames=9\u{1b}[2J\u{202e}", 7);
        assert_eq!(
            line,
            "connected body=leo?progress frames=9?[2J\\u{202E} natnet_id=7"
        );
        assert_eq!(line.lines().count(), 1);
    }

    /// A combining mark cannot attach to the `=` before the name; one
    /// inside the name is escaped too.
    #[test]
    fn connection_line_escapes_combining_marks() {
        assert_eq!(
            connection_line("\u{0338}leo", 7),
            "connected body=\\u{0338}leo natnet_id=7"
        );
        assert_eq!(
            connection_line("le\u{0338}o", 7),
            "connected body=le\\u{0338}o natnet_id=7"
        );
    }

    /// Off Unix the writer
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
    fn failed_new_output_write_leaves_its_file_and_names_it() {
        let path = temp_path();
        let result = write_new_output(&path, "test output", |file| {
            file.write_all(b"partial")?;
            Err(io::Error::other("injected write failure"))
        });
        let error = result.expect_err("injected writer fails");
        assert!(
            error.starts_with(&format!(
                "cannot write test output {}: injected write failure; ",
                path.display()
            )),
            "{error}"
        );
        assert!(error.contains(&partial_clause(&path)), "{error}");
        assert_eq!(
            std::fs::read(&path).expect("the partial file remains"),
            b"partial"
        );
        std::fs::remove_file(&path).expect("remove test output");
    }

    #[test]
    fn failed_new_output_write_never_removes_a_replacement() {
        let path = temp_path();
        let closure_path = path.clone();
        let result = write_new_output(&path, "test output", move |_| {
            std::fs::remove_file(&closure_path)?;
            std::fs::write(&closure_path, b"replacement")?;
            Err(io::Error::other("injected write failure"))
        });
        let error = result.expect_err("injected writer fails");
        assert!(error.contains("injected write failure"), "{error}");
        assert!(!error.contains("must be removed"), "{error}");
        #[cfg(unix)]
        assert!(
            error.ends_with(&format!(
                "; {} now holds a file this run did not write, which this run left untouched",
                path.display()
            )),
            "{error}"
        );
        assert_eq!(
            std::fs::read(&path).expect("the replacement remains"),
            b"replacement"
        );
        std::fs::remove_file(&path).expect("remove test replacement");
    }

    #[cfg(unix)]
    #[test]
    fn failed_new_output_write_after_an_unlink_says_nothing_remains() {
        let path = temp_path();
        let closure_path = path.clone();
        let result = write_new_output(&path, "test output", move |file| {
            file.write_all(b"partial")?;
            std::fs::remove_file(&closure_path)?;
            Err(io::Error::other("injected write failure"))
        });
        let error = result.expect_err("injected writer fails");
        assert!(error.contains("injected write failure"), "{error}");
        assert!(
            error.ends_with(&format!(
                "; nothing remains at {}: the partial output was removed or moved by something \
                 else",
                path.display()
            )),
            "{error}"
        );
        assert!(!error.contains("must be removed"), "{error}");
        assert_eq!(
            std::fs::symlink_metadata(&path)
                .expect_err("nothing at the path")
                .kind(),
            io::ErrorKind::NotFound
        );
    }

    /// A path that cannot be created claims no partial file: nothing was
    /// written there.
    #[test]
    fn an_existing_output_is_refused_without_a_partial_file_claim() {
        let path = temp_path();
        std::fs::write(&path, b"keep me").expect("existing output");
        let error = write_new_output(&path, "test output", |_| {
            panic!("an existing output is never opened for writing")
        })
        .expect_err("existing output refused");
        assert!(
            error.starts_with(&format!(
                "cannot create test output {} without replacing an existing path: ",
                path.display()
            )),
            "{error}"
        );
        assert!(!error.contains("partial"), "{error}");
        assert_eq!(std::fs::read(&path).expect("kept"), b"keep me");
        std::fs::remove_file(&path).expect("remove test output");
    }

    /// The output is flushed and synced after the last byte, before
    /// success is reported.
    #[test]
    fn new_output_syncs_after_the_last_byte_before_success() {
        let mut sink = Vec::new();
        let synced_at = Cell::new(None);
        fill_and_sync(
            &mut sink,
            Path::new("unused"),
            None,
            |file| file.write_all(b"report"),
            |sink: &Vec<u8>| {
                assert!(synced_at.get().is_none(), "synced twice");
                synced_at.set(Some(sink.len()));
                Ok(())
            },
        )
        .expect("written and synced");
        assert_eq!(sink, b"report");
        assert_eq!(synced_at.get(), Some(6), "one sync, after all 6 bytes");
    }

    #[test]
    fn a_failed_sync_is_reported_as_a_partial_output() {
        let path = temp_path();
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .expect("create test output");
        let created = open_file_id(&file);
        let error = fill_and_sync(
            &mut file,
            &path,
            created,
            |file| file.write_all(b"report"),
            |_| Err(io::Error::other("injected sync failure")),
        )
        .expect_err("the sync fails");
        drop(file);
        assert!(matches!(error, NewFileError::Partial { .. }), "{error:?}");
        assert_eq!(
            error.to_string(),
            format!("injected sync failure; {}", partial_clause(&path))
        );
        assert_eq!(
            std::fs::read(&path).expect("the file remains"),
            b"report",
            "nothing is undone"
        );
        std::fs::remove_file(&path).expect("remove test output");
    }

    #[test]
    fn stderr_error_controls_and_format_characters_are_visible() {
        assert_eq!(sanitize_error("bad\x1b\u{200b}"), "bad\\u{001B}\\u{200B}");
        assert_eq!(
            sanitize_error("parse error\n  |\n1 | a =\r\nerror: forged"),
            "parse error\n    |\n  1 | a =\\u{000D}\n  error: forged"
        );
    }

    #[test]
    fn plain_forces_lines_even_on_a_terminal() {
        assert!(panel_wanted(false, true));
        assert!(!panel_wanted(true, true), "--plain on a terminal");
        assert!(!panel_wanted(false, false), "stderr not a terminal");
        assert!(!panel_wanted(true, false));
    }

    #[test]
    fn the_final_panel_takes_the_last_frame_from_the_summary() {
        // The last periodic report saw the body lost; the take then ran on
        // and ended tracked.
        let last = RunProgress {
            body_name: "body_1".to_owned(),
            body_id: 1,
            frames: 200,
            valid_poses: 150,
            events: 600,
            lost_frames: 50,
            latest_position: None,
            max_frames: 250,
            health: None,
            health_queried_at: None,
        };
        let summary = RunSummary {
            frames: 250,
            valid_poses: 200,
            lost_frames: 50,
            events: 750,
            skipped_server_info: 0,
            skipped_message_strings: 0,
            skipped_wrong_peers: 0,
            dropped_body_ids: 0,
            dropped_non_finite_translations: 0,
            last_server_info_change: None,
            latest_position: Some([1.0, 2.0, 0.3]),
            health: None,
            health_queried_at: None,
            bytes: 1,
            config_hash: ConfigHash::of(&DeploymentConfig::example()).expect("example hash"),
            stop: RunStop::FrameLimit,
        };
        let done = final_progress(&last, &summary);
        assert_eq!(done.latest_position, Some([1.0, 2.0, 0.3]));
        assert_eq!(
            (done.frames, done.valid_poses, done.events, done.lost_frames),
            (250, 200, 750, 50)
        );
        assert_eq!((done.body_id, done.max_frames), (1, 250));
    }
}
