//! Command-line interface for `auga`.
//!
//! The binary never panics on its own paths: every failure is a message on
//! stderr and a nonzero exit code.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod calibrate;
mod capture;
mod inspect_report;
mod live;
mod pivot_artifact;
mod publish_replay;

use std::fs::{self, OpenOptions};
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use auga::config::DeploymentConfig;
use auga::{
    RunProgress, RunStop, RunSummary, inspect_session, replay_session, run_session_with_progress,
};
use auga_core::BodyId;
use auga_core::config::ConfigSchema;
use auga_core::config::demo::DemoConfig;
use clap::{Parser, Subcommand};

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
    /// stratified plan. These points are evaluation-only and never feed
    /// the map.
    GroundTruth {
        /// Path to the recorded `AUGASES` capture session.
        #[arg(long)]
        session: PathBuf,
        /// Path to the pivot artifact (from `calibrate wand-pivot --output`).
        #[arg(long)]
        pivot: PathBuf,
        /// Path to the capture config (TOML: `[dwell]`, `[sigma]`, `[plan]`).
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
            if let Some(change) = &summary.last_server_info_change {
                eprintln!(
                    "NatNet server info changed mid-session in fields that do not affect \
                     decoding or timing (not recorded in the session file): {}",
                    live::sanitize(change)
                );
            }
            let mut stdout = std::io::stdout().lock();
            writeln!(
                stdout,
                "recorded frames={} valid_poses={} bytes={} config_hash={} stop={}",
                summary.frames,
                summary.valid_poses,
                summary.bytes,
                summary.config_hash.to_hex(),
                stop_name
            )
            .map_err(|e| e.to_string())?;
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
        Command::PublishReplay { session } => publish_replay::run(session),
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
                let _ = writeln!(
                    stderr,
                    "progress frames={} valid_poses={} events={}",
                    progress.frames, progress.valid_poses, progress.events
                );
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

/// Creates an output file without following or replacing an existing path.
fn write_new_output(
    path: &Path,
    description: &str,
    write: impl FnOnce(&mut dyn Write) -> std::io::Result<()>,
) -> Result<(), String> {
    let mut file = create_new_output(path, description)?;
    if let Err(error) = write(&mut file) {
        drop(file);
        let original = format!("cannot write {}: {error}", path.display());
        return match fs::remove_file(path) {
            Ok(()) => Err(original),
            Err(cleanup) => Err(format!(
                "{original}; cleanup failed for {}: {cleanup}",
                path.display()
            )),
        };
    }
    Ok(())
}

/// Creates an output file without following or replacing an existing path.
fn create_new_output(path: &Path, description: &str) -> Result<fs::File, String> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| {
            format!(
                "cannot create {description} {} without replacing an existing path: {e}",
                path.display()
            )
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

#[cfg(test)]
mod tests {
    use super::{
        RunProgress, RunStop, RunSummary, connection_line, final_progress, panel_wanted,
        read_panel_config, sanitize_error, write_new_output,
    };
    use auga::config::DeploymentConfig;
    use auga_core::ConfigHash;
    use std::io;
    use std::io::Cursor;
    use std::path::PathBuf;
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
    fn terminal_panel_config_reader_stops_at_one_byte_over_limit() {
        let mut input = Cursor::new(vec![b'x'; 2 * 1024 * 1024]);
        assert!(read_panel_config(&mut input).is_none());
        assert_eq!(input.position(), 1024 * 1024 + 1);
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

    #[test]
    fn failed_new_output_write_removes_its_file_and_keeps_write_error() {
        let path = temp_path();
        let result = write_new_output(&path, "test output", |_| {
            Err(io::Error::other("injected write failure"))
        });
        let error = result.expect_err("injected writer fails");
        assert!(error.contains("injected write failure"), "{error}");
        assert!(!path.exists(), "failed new output remains");
    }

    #[test]
    fn failed_cleanup_is_reported_with_original_write_error() {
        let path = temp_path();
        let closure_path = path.clone();
        let result = write_new_output(&path, "test output", move |_| {
            std::fs::remove_file(closure_path)?;
            Err(io::Error::other("injected write failure"))
        });
        let error = result.expect_err("injected writer fails");
        assert!(error.contains("injected write failure"), "{error}");
        assert!(error.contains("cleanup failed"), "{error}");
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
        };
        let summary = RunSummary {
            frames: 250,
            valid_poses: 200,
            lost_frames: 50,
            events: 750,
            skipped_server_info: 0,
            skipped_message_strings: 0,
            skipped_wrong_peers: 0,
            last_server_info_change: None,
            latest_position: Some([1.0, 2.0, 0.3]),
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
