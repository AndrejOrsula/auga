//! Capabilities: `capture` (raw bounded capture → container + SHA-256),
//! `sanitize` (committable subset + manifest), `verify` (prove subset
//! resolves against the full capture by hash). Refuses to run without an
//! explicit `--iface` bind address and explicit `--mode` + `--endpoint`;
//! the only datagram it can ever transmit is the unicast NAT_CONNECT
//! hello. It contains no `SetProperty` code path and decodes
//! nothing beyond the 4-byte id+size framing peek (telemetry only).

#![forbid(unsafe_code)]

use std::io::{Read as _, Write as _};
use std::path::Path;
use std::process::ExitCode;

use auga_bench::capture::cli::{self, Command, OutputGuard};
use auga_bench::capture::container::{MAX_CONTAINER_BYTES, encode_container};
use auga_bench::capture::net::run_capture;
use auga_bench::capture::sanitize::MAX_MANIFEST_BYTES;
use auga_bench::capture::sanitize::{Manifest, sanitize, verify};
use auga_bench::capture::sha256::{hex, sha256};

/// Read one input file without trusting its size or allowing it to grow past
/// the format-specific cap. Metadata rejects oversized files early; `take`
/// catches a file that grows after the metadata check.
fn read_bounded(path: &Path, limit: u64) -> Result<Vec<u8>, String> {
    let metadata =
        std::fs::metadata(path).map_err(|e| format!("read {} metadata: {e}", path.display()))?;
    if metadata.len() > limit {
        return Err(format!(
            "read {}: size {} exceeds limit {limit} bytes",
            path.display(),
            metadata.len()
        ));
    }
    let file = std::fs::File::open(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut limited = file.take(limit.saturating_add(1));
    let mut bytes = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        let n = limited
            .read(&mut chunk)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        bytes.try_reserve(n).map_err(|_| {
            format!(
                "read {}: allocation failed (limit {limit} bytes)",
                path.display()
            )
        })?;
        bytes.extend_from_slice(&chunk[..n]);
    }
    if bytes.len() as u64 > limit {
        return Err(format!(
            "read {}: size exceeds limit {limit} bytes",
            path.display()
        ));
    }
    Ok(bytes)
}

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

/// Write `bytes` to `path` and its hex SHA-256 to `<path>.sha256` in the
/// form GNU `sha256sum` writes and `sha256sum -c` reads back
/// ([`sidecar_line`]), both through `write`.
fn write_with_sha(
    mut write: impl FnMut(&Path, &[u8]) -> Result<(), String>,
    path: &Path,
    bytes: &[u8],
) -> Result<String, String> {
    write(path, bytes)?;
    let digest = hex(&sha256(bytes));
    let sidecar = sidecar_path(path);
    write(&sidecar, sidecar_line(&digest, path).as_bytes())?;
    Ok(digest)
}

/// The one-line `sha256sum` record for `digest` and `path`'s file name, as
/// GNU coreutils `sha256sum` (checked against 9.4) writes it.
///
/// A name with no backslash, line feed or carriage return is written as
/// `<digest>  <name>`. A name holding any of the three is written in GNU's
/// escaped form: the line starts with `\`, and the name's backslashes, line
/// feeds and carriage returns are written as `\\`, `\n` and `\r`, backslashes
/// first so no escape is escaped again. A raw line feed would split the
/// record in two, and `sha256sum -c` drops a raw carriage return that ends a
/// line. `path` comes from a UTF-8 command-line argument, so the lossy
/// conversion leaves the name unchanged.
fn sidecar_line(digest: &str, path: &Path) -> String {
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string());
    if file_name.contains(['\\', '\n', '\r']) {
        let escaped = file_name
            .replace('\\', "\\\\")
            .replace('\n', "\\n")
            .replace('\r', "\\r");
        format!("\\{digest}  {escaped}\n")
    } else {
        format!("{digest}  {file_name}\n")
    }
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
            let digest = write_with_sha(OutputGuard::write, &path, &image)?;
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
            let full_bytes = read_bounded(&full, MAX_CONTAINER_BYTES)?;
            let s = sanitize(&full_bytes, &rule).map_err(|e| e.to_string())?;
            // Prove before writing: the subset must resolve or nothing is
            // emitted.
            verify(&full_bytes, &s.subset_container, &s.manifest).map_err(|e| e.to_string())?;
            // Four outputs that path checks alone cannot always tell apart
            // (case-insensitive names, hard links): none may replace the
            // input or another output.
            let digest = write_with_sha(OutputGuard::write, &subset, &s.subset_container)?;
            let manifest_digest = write_with_sha(
                OutputGuard::write,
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
            let full_bytes = read_bounded(&full, MAX_CONTAINER_BYTES)?;
            let subset_bytes = read_bounded(&subset, MAX_CONTAINER_BYTES)?;
            let manifest_bytes = read_bounded(&manifest, MAX_MANIFEST_BYTES)?;
            let manifest_text = String::from_utf8(manifest_bytes)
                .map_err(|e| format!("read {}: invalid UTF-8: {e}", manifest.display()))?;
            let m = Manifest::parse(&manifest_text).map_err(|e| {
                format!(
                    "read {} (limit {MAX_MANIFEST_BYTES} bytes): {e}",
                    manifest.display()
                )
            })?;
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

#[cfg(test)]
mod tests {
    use super::*;

    const DIGEST: &str = "0123456789abcdef";

    #[test]
    fn bounded_input_read_rejects_oversized_file_with_path_and_limit() {
        let path = std::env::temp_dir().join(format!(
            "auga-bounded-read-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&path, b"12345").expect("write fixture");
        let error = read_bounded(&path, 4).expect_err("oversized file is rejected");
        std::fs::remove_file(&path).expect("remove fixture");

        assert!(error.contains(&path.display().to_string()), "{error}");
        assert!(error.contains("limit 4 bytes"), "{error}");
    }

    #[test]
    fn bounded_input_read_preserves_bytes_at_the_limit() {
        let path = std::env::temp_dir().join(format!(
            "auga-bounded-read-at-limit-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let expected = b"1234";
        std::fs::write(&path, expected).expect("write fixture");
        let actual = read_bounded(&path, expected.len() as u64).expect("read at limit");
        std::fs::remove_file(&path).expect("remove fixture");

        assert_eq!(actual, expected);
    }

    #[test]
    fn a_plain_sidecar_name_is_written_unchanged() {
        assert_eq!(
            sidecar_line(DIGEST, Path::new("dir/take.aucap")),
            "0123456789abcdef  take.aucap\n"
        );
    }

    #[test]
    fn a_sidecar_name_with_a_newline_uses_the_escaped_form() {
        // Spelled out as GNU coreutils writes it: a leading backslash, then
        // `\n` for the newline.
        assert_eq!(
            sidecar_line(DIGEST, Path::new("dir/take\nraw.aucap")),
            "\\0123456789abcdef  take\\nraw.aucap\n"
        );
    }

    /// Off Unix a backslash separates path components, so no file name holds one.
    #[cfg(unix)]
    #[test]
    fn a_sidecar_name_with_a_backslash_uses_the_escaped_form() {
        // Spelled out as GNU coreutils writes it: a leading backslash, then
        // `\\` for a backslash and `\n` for a newline.
        assert_eq!(
            sidecar_line(DIGEST, Path::new("take\\raw.aucap")),
            "\\0123456789abcdef  take\\\\raw.aucap\n"
        );
        assert_eq!(
            sidecar_line(DIGEST, Path::new("a\\n\nb")),
            "\\0123456789abcdef  a\\\\n\\nb\n"
        );
    }

    #[test]
    fn a_sidecar_name_with_a_carriage_return_uses_the_escaped_form() {
        // Spelled out as GNU coreutils 9.4 writes it: a leading backslash,
        // then the two characters `\r` for the carriage return, then the
        // line feed that ends the record.
        assert_eq!(
            sidecar_line(DIGEST, Path::new("dir/end\r")),
            "\\0123456789abcdef  end\\r\n"
        );
        assert_eq!(
            sidecar_line(DIGEST, Path::new("dir/mid\rcr")),
            "\\0123456789abcdef  mid\\rcr\n"
        );
    }

    /// Off Unix a backslash separates path components, so no file name holds one.
    #[cfg(unix)]
    #[test]
    fn a_sidecar_name_with_every_escaped_character_matches_gnu() {
        // The name `a\n` LF `b` CR `\r` (backslash-n and backslash-r are two
        // characters each). GNU coreutils 9.4 wrote this record for it:
        // `\<digest>  a\\n\nb\r\\r`, escaping backslashes before the rest.
        assert_eq!(
            sidecar_line(DIGEST, Path::new("a\\n\nb\r\\r")),
            "\\0123456789abcdef  a\\\\n\\nb\\r\\\\r\n"
        );
    }
}
