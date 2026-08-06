//! Command-line interface for `auga`.
//!
//! The binary never panics on its own paths: every failure is a message on
//! stderr and a nonzero exit code.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::io::Write;
use std::process::ExitCode;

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
    }
}
