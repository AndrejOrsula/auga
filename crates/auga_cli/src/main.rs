//! Command-line interface for `auga`.
//!
//! The binary never panics on its own paths: every failure is a message on
//! stderr and a nonzero exit code.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod calibrate;
mod capture;
mod pivot_artifact;

use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;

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
        /// Path the ground-truth TOML output is written to.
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
        /// Optional path the pivot artifact is written to — only on
        /// acceptance; a rejected or refused fit writes nothing.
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
    /// description, bounds and default.
    Schema,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(&cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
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
            write!(stdout, "{}", DemoConfig::schema()).map_err(|e| e.to_string())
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
    }
}
