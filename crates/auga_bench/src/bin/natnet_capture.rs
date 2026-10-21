//! Capabilities: `capture` (raw bounded capture → container + SHA-256),
//! `sanitize` (committable subset + manifest), `verify` (prove subset
//! resolves against the full capture by hash). Refuses to run without an
//! explicit `--iface` bind address and explicit `--mode` + `--endpoint`;
//! the only datagram it can ever transmit is the unicast NAT_CONNECT
//! hello. It contains no `SetProperty` code path and decodes
//! nothing beyond the 4-byte id+size framing peek (telemetry only).

#![forbid(unsafe_code)]

use std::io::Write as _;
use std::path::Path;
use std::process::ExitCode;

use auga_bench::capture::cli::{self, Command, OutputGuard};
use auga_bench::capture::container::encode_container;
use auga_bench::capture::net::run_capture;
use auga_bench::capture::sanitize::{Manifest, sanitize, verify};
use auga_bench::capture::sha256::{hex, sha256};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = match cli::parse(&args) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    match run(cmd) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("natnet_capture: {msg}");
            ExitCode::FAILURE
        }
    }
}

/// Write `bytes` to `path` and its hex SHA-256 to `<path>.sha256` in
/// `sha256sum -c`-compatible form, both through `write`.
fn write_with_sha(
    mut write: impl FnMut(&Path, &[u8]) -> Result<(), String>,
    path: &Path,
    bytes: &[u8],
) -> Result<String, String> {
    write(path, bytes)?;
    let digest = hex(&sha256(bytes));
    let sidecar = sidecar_path(path);
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string());
    write(&sidecar, format!("{digest}  {file_name}\n").as_bytes())?;
    Ok(digest)
}

/// `capture` replaces an existing output: its container and sidecar cannot
/// alias each other, and it has no input to protect.
fn replace(path: &Path, bytes: &[u8]) -> Result<(), String> {
    std::fs::write(path, bytes).map_err(|e| format!("write {}: {e}", path.display()))
}

fn sidecar_path(path: &Path) -> std::path::PathBuf {
    let mut os = path.as_os_str().to_owned();
    os.push(".sha256");
    std::path::PathBuf::from(os)
}

fn run(cmd: Command) -> Result<(), String> {
    let mut out = std::io::stdout().lock();
    let mut say = |line: String| {
        // Best-effort stdout; a broken pipe must not panic the tool.
        let _ = writeln!(out, "{line}");
    };
    match cmd {
        Command::Capture { config, out: path } => {
            say(format!(
                "capture: iface {} mode {:?} bounds {:?} (read-only; at most one hello datagram)",
                config.iface, config.mode, config.bounds
            ));
            let capture = run_capture(&config).map_err(|e| e.to_string())?;
            let image = encode_container(&capture.records).map_err(|e| e.to_string())?;
            let digest = write_with_sha(replace, &path, &image)?;
            say(format!("stopped by: {}", capture.stop));
            say(format!(
                "packets: {}  payload bytes: {}",
                capture.records.len(),
                capture.records.iter().map(|r| r.bytes.len()).sum::<usize>()
            ));
            for (id, n) in &capture.telemetry.per_message_id {
                say(format!(
                    "  message id {id}: {n} datagrams (framing peek only)"
                ));
            }
            say(format!(
                "  runts: {}  declared-size mismatches (recorded, not enforced): {}",
                capture.telemetry.runts, capture.telemetry.declared_size_mismatches
            ));
            say(format!(
                "container: {} ({} bytes)",
                path.display(),
                image.len()
            ));
            say(format!(
                "sha256: {digest}  (sidecar {})",
                sidecar_path(&path).display()
            ));
            Ok(())
        }
        Command::Sanitize {
            full,
            subset,
            manifest,
            rule,
        } => {
            let full_bytes =
                std::fs::read(&full).map_err(|e| format!("read {}: {e}", full.display()))?;
            let s = sanitize(&full_bytes, &rule).map_err(|e| e.to_string())?;
            // Prove before writing: the subset must resolve or nothing is
            // emitted.
            verify(&full_bytes, &s.subset_container, &s.manifest).map_err(|e| e.to_string())?;
            // Four outputs that path checks alone cannot always tell apart
            // (case-insensitive names, hard links): none may replace the
            // input or another output.
            let mut guard = OutputGuard::protecting(&[&full]);
            let digest = write_with_sha(|p, b| guard.write(p, b), &subset, &s.subset_container)?;
            let manifest_digest = write_with_sha(
                |p, b| guard.write(p, b),
                &manifest,
                s.manifest.render().as_bytes(),
            )?;
            say(format!("rule: {}", rule.describe()));
            say(format!(
                "subset: {} ({} packets of {}), sha256 {digest}",
                subset.display(),
                s.manifest.entries.len(),
                s.manifest.full_packet_count
            ));
            say(format!(
                "manifest: {} sha256 {manifest_digest}",
                manifest.display()
            ));
            say("verified: subset resolves against the full capture by hash".to_owned());
            Ok(())
        }
        Command::Verify {
            full,
            subset,
            manifest,
        } => {
            let full_bytes =
                std::fs::read(&full).map_err(|e| format!("read {}: {e}", full.display()))?;
            let subset_bytes =
                std::fs::read(&subset).map_err(|e| format!("read {}: {e}", subset.display()))?;
            let manifest_text = std::fs::read_to_string(&manifest)
                .map_err(|e| format!("read {}: {e}", manifest.display()))?;
            let m = Manifest::parse(&manifest_text).map_err(|e| e.to_string())?;
            verify(&full_bytes, &subset_bytes, &m).map_err(|e| e.to_string())?;
            say(format!(
                "OK: {} packets of {} resolve against full capture {}",
                m.entries.len(),
                m.full_packet_count,
                m.full_sha256
            ));
            Ok(())
        }
    }
}
