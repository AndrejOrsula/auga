//! Argument parsing and output writing for the `natnet_capture` binary —
//! kept in the library so the refusal behaviour is unit-testable.

use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io::Write as _;
use std::net::{Ipv4Addr, SocketAddrV4};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use super::net::{Bounds, CaptureConfig, Mode};
use super::sanitize::SubsetRule;

/// A parsed `natnet_capture` invocation.
#[derive(Debug, PartialEq, Eq)]
pub enum Command {
    /// `capture`: run a bounded read-only capture and write the container.
    Capture {
        /// The fully explicit capture configuration.
        config: CaptureConfig,
        /// Output container path (`<out>` and `<out>.sha256` are written).
        out: PathBuf,
    },
    /// `sanitize`: extract the committed subset + manifest from a full
    /// capture container.
    Sanitize {
        /// Path of the full capture container.
        full: PathBuf,
        /// Output path for the subset container (`.sha256` sibling too).
        subset: PathBuf,
        /// Output path for the manifest text.
        manifest: PathBuf,
        /// Selection rule.
        rule: SubsetRule,
    },
    /// `verify`: prove a subset + manifest resolve against a full capture.
    Verify {
        /// Path of the full capture container.
        full: PathBuf,
        /// Path of the subset container.
        subset: PathBuf,
        /// Path of the manifest text.
        manifest: PathBuf,
    },
}

/// Parse failure: the message is the complete refusal text for stderr.
#[derive(Debug, PartialEq, Eq)]
pub struct CliError(pub String);

impl core::fmt::Display for CliError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for CliError {}

/// Usage text printed on any refusal.
pub const USAGE: &str = "\
natnet_capture — bounded READ-ONLY NatNet raw capture (auga)

USAGE:
  natnet_capture capture --iface <ipv4> --mode multicast --endpoint <group:port> --duration-s <n> --max-packets <n> --max-bytes <n> --out <file>
  natnet_capture capture --iface <ipv4> --mode unicast --endpoint <server-ip:cmd-port> --data-port <port> --duration-s <n> --max-packets <n> --max-bytes <n> --out <file>
  natnet_capture sanitize --full <file> --subset <file> --manifest <file> --first-frames <n>
  natnet_capture verify --full <file> --subset <file> --manifest <file>

Every argument is required; there are no defaults. The tool refuses to
infer the interface, mode or endpoint. The only
datagram it can ever transmit is the unicast NAT_CONNECT hello.";

fn refuse(msg: impl Into<String>) -> CliError {
    CliError(format!("{}\n\n{USAGE}", msg.into()))
}

/// Pull the value of `--name` out of `args`; error if absent or valueless.
fn take<'a>(args: &'a [String], name: &str) -> Result<&'a str, CliError> {
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == name {
            return it
                .next()
                .map(String::as_str)
                .ok_or_else(|| refuse(format!("{name} requires a value")));
        }
    }
    Err(refuse(format!(
        "missing required argument {name} (explicit, never inferred)"
    )))
}

fn parse_ipv4(s: &str, what: &str) -> Result<Ipv4Addr, CliError> {
    s.parse()
        .map_err(|_| refuse(format!("{what}: {s:?} is not an IPv4 address")))
}

fn parse_sockaddr(s: &str, what: &str) -> Result<SocketAddrV4, CliError> {
    s.parse()
        .map_err(|_| refuse(format!("{what}: {s:?} is not <ipv4>:<port>")))
}

fn parse_num<T: core::str::FromStr>(s: &str, what: &str) -> Result<T, CliError> {
    s.parse()
        .map_err(|_| refuse(format!("{what}: {s:?} is not a number")))
}

/// Strict token walk: the argument list must be exactly `--flag value`
/// pairs of known flags.
fn known_flags(args: &[String], allowed: &[&str]) -> Result<(), CliError> {
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if !allowed.contains(&a.as_str()) {
            return Err(refuse(format!(
                "unexpected token {a:?} (arguments are --flag value pairs; unknown or \
                 stray tokens are refused, not ignored)"
            )));
        }
        if args[..i]
            .chunks_exact(2)
            .any(|pair| pair.first() == Some(a))
        {
            return Err(refuse(format!("duplicate argument {a}")));
        }
        if i + 1 >= args.len() {
            return Err(refuse(format!("{a} requires a value")));
        }
        i += 2;
    }
    Ok(())
}

fn sidecar_path(path: &Path) -> PathBuf {
    let mut path = OsString::from(path.as_os_str());
    path.push(".sha256");
    PathBuf::from(path)
}

/// The file a path names, as far as it can be told before anything is
/// written: two spellings of one file must compare equal.
///
/// The path is made absolute against the current directory and its `.`
/// components are dropped. A path that exists is then canonicalized, which
/// resolves `..` and symbolic links. An output that does not exist yet is its
/// canonicalized parent joined with its file name. An output symlink that
/// cannot be canonicalized is refused instead of being treated as a new file.
/// When neither path resolves, the lexical form stands: its parent is missing,
/// so nothing can be written there and no existing file can be overwritten
/// through it.
fn path_identity(path: &Path, output_flag: Option<&str>) -> Result<PathBuf, CliError> {
    let absolute = std::path::absolute(path).map_err(|e| {
        refuse(format!(
            "cannot resolve {} against the current directory: {e}",
            path.display()
        ))
    })?;
    let lexical: PathBuf = absolute
        .components()
        .filter(|c| !matches!(c, Component::CurDir))
        .collect();
    match std::fs::canonicalize(&lexical) {
        Ok(real) => return Ok(real),
        Err(error) => {
            if let Some(flag) = output_flag
                && std::fs::symlink_metadata(&lexical)
                    .is_ok_and(|metadata| metadata.file_type().is_symlink())
            {
                return Err(refuse(format!(
                    "{flag} output path is an unresolved symlink: {} ({error})",
                    path.display()
                )));
            }
        }
    }
    if let (Some(parent), Some(name)) = (lexical.parent(), lexical.file_name())
        && let Ok(real_parent) = std::fs::canonicalize(parent)
    {
        return Ok(real_parent.join(name));
    }
    Ok(lexical)
}

/// The `(device, inode)` pair of an existing file, so two hard links to one
/// file collide although their canonical paths differ. `None` when the path
/// does not exist yet, or on a platform without that identity.
#[cfg(unix)]
fn file_identity(path: &Path) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata(path)
        .ok()
        .map(|metadata| (metadata.dev(), metadata.ino()))
}

/// No file identity off Unix: canonical paths are the only comparison, so
/// [`refuse_unverifiable_output`] refuses every existing output instead.
#[cfg(not(unix))]
fn file_identity(_path: &Path) -> Option<(u64, u64)> {
    None
}

/// On Unix [`file_identity`] catches a hard link to the input, so an existing
/// output that is a distinct file passes, and the binary replaces it as it
/// did before this check.
#[cfg(unix)]
#[expect(
    clippy::unnecessary_wraps,
    reason = "the non-Unix variant refuses; both share one signature"
)]
fn refuse_unverifiable_output(
    _identity: &Path,
    _path: &Path,
    _output_flag: Option<&str>,
) -> Result<(), CliError> {
    Ok(())
}

/// Off Unix stable Rust exposes no file index, so a hard link to the input
/// cannot be told from a distinct file. Every existing output is refused
/// rather than risk overwriting the input through an alias. A `:` in an
/// output's file name is refused too: on Windows `full:name` is a stream of
/// the file `full`, so writing it would change the input.
#[cfg(not(unix))]
fn refuse_unverifiable_output(
    identity: &Path,
    path: &Path,
    output_flag: Option<&str>,
) -> Result<(), CliError> {
    match output_flag {
        Some(flag)
            if path
                .file_name()
                .is_some_and(|name| name.to_string_lossy().contains(':')) =>
        {
            Err(refuse(format!(
                "{flag} output file name contains ':', which names a stream of \
                 another file on this platform: {}",
                path.display()
            )))
        }
        Some(flag) if std::fs::symlink_metadata(identity).is_ok() => Err(refuse(format!(
            "{flag} output path already exists: {} (this platform cannot tell a hard link \
             to an input from a distinct file)",
            path.display()
        ))),
        _ => Ok(()),
    }
}

/// Refuse sanitize paths that would overwrite an input or another output.
/// The binary parses the full invocation before opening any files.
///
/// Paths are compared by [`path_identity`], not by spelling: `same`,
/// `./same` and `dir/../same` name one file and collide. Existing files are
/// also compared by [`file_identity`], so a hard link to the input collides.
/// Where that identity is unavailable, [`refuse_unverifiable_output`] refuses
/// existing outputs. This is the early refusal; names a file system folds
/// together (case, Windows trailing dots or short names) can still differ
/// here, and [`OutputGuard`] refuses them when the second one is written.
fn validate_sanitize_paths(full: &Path, subset: &Path, manifest: &Path) -> Result<(), CliError> {
    let subset_sidecar = sidecar_path(subset);
    let manifest_sidecar = sidecar_path(manifest);
    let named = [
        ("full", full, None),
        ("subset", subset, Some("--subset")),
        ("subset sidecar", subset_sidecar.as_path(), Some("--subset")),
        ("manifest", manifest, Some("--manifest")),
        (
            "manifest sidecar",
            manifest_sidecar.as_path(),
            Some("--manifest"),
        ),
    ];
    let mut seen: Vec<SeenPath<'_>> = Vec::with_capacity(named.len());
    for (name, path, output_flag) in named {
        let identity = path_identity(path, output_flag)?;
        let file = file_identity(&identity);
        if let Some(earlier) = seen
            .iter()
            .find(|other| other.identity == identity || (file.is_some() && other.file == file))
        {
            return Err(refuse(format!(
                "output path collision: {} ({}) and {name} ({}) both use {}",
                earlier.name,
                earlier.path.display(),
                path.display(),
                identity.display()
            )));
        }
        refuse_unverifiable_output(&identity, path, output_flag)?;
        seen.push(SeenPath {
            name,
            path,
            identity,
            file,
        });
    }
    Ok(())
}

/// Writes `natnet_capture sanitize` outputs so one invocation never replaces
/// its input or a file it already wrote, whichever name the file system
/// resolves to it:
/// a second spelling that differs only in case, a Windows trailing dot or
/// short name, a symlink or a hard link.
///
/// Every output is created exclusively. A path that already names a file is
/// opened without creating, and on Unix that file is replaced only if its
/// `(device, inode)`, read from the opened handle, is neither a protected
/// input nor a file this guard wrote: a distinct output left by an earlier
/// run is replaced, as the tool always did. Off Unix stable Rust exposes no
/// such identity, so an existing file is refused.
#[derive(Debug, Default)]
pub struct OutputGuard {
    /// `(device, inode)` of the inputs and of every file written so far.
    #[cfg_attr(
        not(unix),
        expect(dead_code, reason = "off Unix there is no identity to compare")
    )]
    protected: Vec<(u64, u64)>,
}

impl OutputGuard {
    /// A guard that also refuses to replace `inputs`. An input that cannot
    /// be read is not recorded; the caller's own read of it fails instead.
    pub fn protecting(inputs: &[&Path]) -> Self {
        Self {
            protected: inputs
                .iter()
                .filter_map(|path| file_identity(path))
                .collect(),
        }
    }

    /// Write `bytes` to `path` under the rules above.
    ///
    /// # Errors
    ///
    /// The refusal or I/O failure as text naming `path`. A refusal leaves the
    /// existing file untouched; outputs written earlier in the run remain.
    pub fn write(&mut self, path: &Path, bytes: &[u8]) -> Result<(), String> {
        let fail = |e: std::io::Error| format!("write {}: {e}", path.display());
        let mut file = match OpenOptions::new().write(true).create_new(true).open(path) {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => self.open_existing(path)?,
            Err(e) => return Err(fail(e)),
        };
        self.remember(&file, path)?;
        file.write_all(bytes).map_err(fail)
    }

    /// Record a file this run writes, so a later alias of it is refused.
    #[cfg(unix)]
    fn remember(&mut self, file: &File, path: &Path) -> Result<(), String> {
        let identity = handle_identity(file)
            .ok_or_else(|| format!("write {}: cannot read its file identity", path.display()))?;
        self.protected.push(identity);
        Ok(())
    }

    /// Nothing to record off Unix: every later existing file is refused.
    #[cfg(not(unix))]
    #[expect(
        clippy::unnecessary_wraps,
        clippy::unused_self,
        reason = "the Unix variant records and can fail; both share one signature"
    )]
    fn remember(&mut self, _file: &File, _path: &Path) -> Result<(), String> {
        Ok(())
    }

    /// Open an existing `path` for replacement, truncated, if it is neither
    /// an input nor an earlier output of this run.
    #[cfg(unix)]
    fn open_existing(&self, path: &Path) -> Result<File, String> {
        let file = OpenOptions::new()
            .write(true)
            .open(path)
            .map_err(|e| format!("write {}: {e}", path.display()))?;
        match handle_identity(&file) {
            Some(identity) if !self.protected.contains(&identity) => {
                file.set_len(0)
                    .map_err(|e| format!("truncate {}: {e}", path.display()))?;
                Ok(file)
            }
            _ => Err(format!(
                "refusing to write {}: it is the input or a file this run already wrote",
                path.display()
            )),
        }
    }

    /// Off Unix an existing file cannot be told from an alias of the input
    /// or of an earlier output, so it is refused.
    #[cfg(not(unix))]
    #[expect(
        clippy::unused_self,
        reason = "the Unix variant reads the protected set; both share one signature"
    )]
    fn open_existing(&self, path: &Path) -> Result<File, String> {
        Err(format!(
            "refusing to write {}: it already exists, and this platform cannot tell \
             it from an alias of the input or of an earlier output",
            path.display()
        ))
    }
}

/// The `(device, inode)` of an open file.
#[cfg(unix)]
fn handle_identity(file: &File) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    file.metadata()
        .ok()
        .map(|metadata| (metadata.dev(), metadata.ino()))
}

/// One sanitize path already checked by [`validate_sanitize_paths`].
struct SeenPath<'a> {
    /// The role the path plays (`full`, `subset sidecar`, …).
    name: &'a str,
    /// The path as given.
    path: &'a Path,
    /// Its [`path_identity`].
    identity: PathBuf,
    /// Its [`file_identity`], when it exists.
    file: Option<(u64, u64)>,
}

fn parse_capture(args: &[String]) -> Result<Command, CliError> {
    known_flags(
        args,
        &[
            "--iface",
            "--mode",
            "--endpoint",
            "--data-port",
            "--duration-s",
            "--max-packets",
            "--max-bytes",
            "--out",
        ],
    )?;
    let iface = parse_ipv4(take(args, "--iface")?, "--iface")?;
    let mode_s = take(args, "--mode")?;
    let endpoint = take(args, "--endpoint")?;
    let mode = match mode_s {
        "multicast" => {
            if args.iter().any(|arg| arg == "--data-port") {
                return Err(refuse("--data-port is only valid with --mode unicast"));
            }
            let ep = parse_sockaddr(endpoint, "--endpoint")?;
            Mode::Multicast {
                group: *ep.ip(),
                port: ep.port(),
            }
        }
        "unicast" => {
            let server = parse_sockaddr(endpoint, "--endpoint")?;
            let data_port = parse_num::<u16>(take(args, "--data-port")?, "--data-port")?;
            Mode::Unicast { server, data_port }
        }
        other => {
            return Err(refuse(format!(
                "--mode must be exactly 'multicast' or 'unicast', got {other:?} \
                 (the delivery mode is measured configuration, never guessed)"
            )));
        }
    };
    let duration_s = parse_num::<u64>(take(args, "--duration-s")?, "--duration-s")?;
    let max_packets = parse_num::<usize>(take(args, "--max-packets")?, "--max-packets")?;
    let max_bytes = parse_num::<usize>(take(args, "--max-bytes")?, "--max-bytes")?;
    let out = PathBuf::from(take(args, "--out")?);
    Ok(Command::Capture {
        config: CaptureConfig {
            iface,
            mode,
            bounds: Bounds {
                duration: Duration::from_secs(duration_s),
                max_packets,
                max_bytes,
            },
        },
        out,
    })
}

fn parse_sanitize(args: &[String]) -> Result<Command, CliError> {
    known_flags(
        args,
        &["--full", "--subset", "--manifest", "--first-frames"],
    )?;
    let full = PathBuf::from(take(args, "--full")?);
    let subset = PathBuf::from(take(args, "--subset")?);
    let manifest = PathBuf::from(take(args, "--manifest")?);
    validate_sanitize_paths(&full, &subset, &manifest)?;
    Ok(Command::Sanitize {
        full,
        subset,
        manifest,
        rule: SubsetRule {
            first_frames: parse_num(take(args, "--first-frames")?, "--first-frames")?,
            keep_command_replies: true,
        },
    })
}

fn parse_verify(args: &[String]) -> Result<Command, CliError> {
    known_flags(args, &["--full", "--subset", "--manifest"])?;
    Ok(Command::Verify {
        full: PathBuf::from(take(args, "--full")?),
        subset: PathBuf::from(take(args, "--subset")?),
        manifest: PathBuf::from(take(args, "--manifest")?),
    })
}

/// Parse the argument vector (without the program name).
pub fn parse(args: &[String]) -> Result<Command, CliError> {
    let (sub, rest) = args
        .split_first()
        .ok_or_else(|| refuse("missing subcommand"))?;
    match sub.as_str() {
        "capture" => parse_capture(rest),
        "sanitize" => parse_sanitize(rest),
        "verify" => parse_verify(rest),
        other => Err(refuse(format!("unknown subcommand {other:?}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn argv(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_owned).collect()
    }

    #[test]
    fn refuses_without_iface_mode_or_endpoint() {
        for cmd in [
            "capture --mode multicast --endpoint 239.255.42.99:1511 --duration-s 1 --max-packets 1 --max-bytes 1 --out x",
            "capture --iface 192.0.2.10 --endpoint 239.255.42.99:1511 --duration-s 1 --max-packets 1 --max-bytes 1 --out x",
            "capture --iface 192.0.2.10 --mode multicast --duration-s 1 --max-packets 1 --max-bytes 1 --out x",
        ] {
            let e = parse(&argv(cmd)).expect_err("must refuse");
            assert!(e.0.contains("missing required argument"), "{e}");
        }
    }

    #[test]
    fn refuses_default_mode_guessing_and_bad_values() {
        let e = parse(&argv(
            "capture --iface 192.0.2.10 --mode auto --endpoint 239.255.42.99:1511 \
             --duration-s 1 --max-packets 1 --max-bytes 1 --out x",
        ))
        .expect_err("must refuse");
        assert!(e.0.contains("never guessed"), "{e}");

        assert!(parse(&argv("capture --iface example0 --mode multicast --endpoint 239.255.42.99:1511 --duration-s 1 --max-packets 1 --max-bytes 1 --out x")).is_err());
        assert!(parse(&argv("")).is_err());
        assert!(parse(&argv("snoop")).is_err());
    }

    #[test]
    fn unicast_requires_data_port() {
        let e = parse(&argv(
            "capture --iface 192.0.2.10 --mode unicast --endpoint 192.0.2.20:1510 \
             --duration-s 1 --max-packets 1 --max-bytes 1 --out x",
        ))
        .expect_err("must refuse");
        assert!(e.0.contains("--data-port"), "{e}");
    }

    #[test]
    fn parses_a_full_multicast_invocation() {
        let cmd = parse(&argv(
            "capture --iface 192.0.2.10 --mode multicast --endpoint 239.255.42.99:1511 \
             --duration-s 90 --max-packets 20000 --max-bytes 33554432 --out full.aucap",
        ))
        .expect("parse");
        let Command::Capture { config, out } = cmd else {
            panic!("wrong command");
        };
        assert_eq!(out, PathBuf::from("full.aucap"));
        assert_eq!(config.iface, Ipv4Addr::new(192, 0, 2, 10));
        assert_eq!(
            config.mode,
            Mode::Multicast {
                group: Ipv4Addr::new(239, 255, 42, 99),
                port: 1511
            }
        );
        assert_eq!(config.bounds.duration, Duration::from_secs(90));
        assert_eq!(config.bounds.max_packets, 20_000);
        assert_eq!(config.bounds.max_bytes, 33_554_432);
    }

    #[test]
    fn multicast_refuses_unicast_data_port() {
        let e = parse(&argv(
            "capture --iface 192.0.2.10 --mode multicast --endpoint 239.255.42.99:1511 \
             --data-port 1512 --duration-s 1 --max-packets 1 --max-bytes 1 --out x",
        ))
        .expect_err("multicast must not silently ignore the unicast data port");
        assert!(e.0.contains("--data-port"), "{e}");
    }

    #[test]
    fn sanitize_and_verify_parse() {
        let parsed = parse(&argv(
            "sanitize --full f.aucap --subset s.aucap --manifest m.txt --first-frames 25",
        ))
        .expect("parse sanitize");
        assert!(matches!(
            parsed,
            Command::Sanitize {
                rule: SubsetRule {
                    first_frames: 25,
                    keep_command_replies: true,
                },
                ..
            }
        ));
        assert!(matches!(
            parse(&argv(
                "verify --full f.aucap --subset s.aucap --manifest m.txt"
            )),
            Ok(Command::Verify { .. })
        ));
        // Unknown flags are refused, not ignored.
        assert!(
            parse(&argv(
                "verify --full f --subset s --manifest m --and-also-write-properties yes"
            ))
            .is_err()
        );
    }

    #[test]
    fn stray_positionals_and_single_dash_tokens_are_refused() {
        let e = parse(&argv("verify --full f --subset s --manifest m junk"))
            .expect_err("stray positional must be refused");
        assert!(e.0.contains("unexpected token"), "{e}");

        let e = parse(&argv(
            "capture -iface 127.0.0.1 --mode multicast --endpoint 239.255.42.199:1511 \
             --duration-s 1 --max-packets 1 --max-bytes 1 --out x",
        ))
        .expect_err("single-dash typo must be refused");
        assert!(e.0.contains("unexpected token"), "{e}");

        let e = parse(&argv(
            "sanitize extra --full f --subset s --manifest m --first-frames 1",
        ))
        .expect_err("leading positional must be refused");
        assert!(e.0.contains("unexpected token"), "{e}");

        // A trailing flag with no value is a refusal, not a silent drop.
        let e = parse(&argv("verify --full f --subset s --manifest"))
            .expect_err("valueless flag must be refused");
        assert!(e.0.contains("requires a value"), "{e}");
    }

    #[test]
    fn duplicate_flags_are_refused() {
        let e = parse(&argv(
            "verify --full f --subset s --manifest m --full other",
        ))
        .expect_err("duplicate flags must be refused");
        assert!(e.0.contains("duplicate argument --full"), "{e}");
    }

    #[test]
    fn sanitize_refuses_colliding_input_output_paths() {
        for cmd in [
            "sanitize --full same --subset same --manifest m --first-frames 1",
            "sanitize --full f --subset same --manifest same --first-frames 1",
            "sanitize --full same --subset s --manifest same --first-frames 1",
            "sanitize --full f --subset same --manifest same.sha256 --first-frames 1",
            "sanitize --full same.sha256 --subset same --manifest m --first-frames 1",
        ] {
            let e = parse(&argv(cmd)).expect_err("colliding paths must be refused");
            assert!(e.0.contains("output path collision"), "{e}");
        }
    }

    #[test]
    fn sanitize_compares_paths_by_identity_not_spelling() {
        for cmd in [
            "sanitize --full same --subset ./same --manifest m --first-frames 1",
            "sanitize --full ./same --subset s --manifest same --first-frames 1",
            "sanitize --full f --subset ./same --manifest same.sha256 --first-frames 1",
        ] {
            let e = parse(&argv(cmd)).expect_err("aliased paths must be refused");
            assert!(e.0.contains("output path collision"), "{cmd}: {e}");
        }
    }

    #[test]
    fn sanitize_refuses_a_parent_directory_alias() {
        let root = std::env::temp_dir().join(format!(
            "auga-bench-cli-alias-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let dir = root.join("dir");
        std::fs::create_dir_all(&dir).expect("create scratch dir");
        std::fs::write(root.join("same"), b"full capture").expect("write scratch file");
        let alias = |tail: &str| format!("{}/../{tail}", dir.display());
        let plain = |tail: &str| root.join(tail).display().to_string();
        let cases = [
            // An existing input and its `..` alias.
            [alias("same"), plain("same"), plain("m")],
            // A not-yet-written output and its `..` alias.
            [plain("f"), alias("out"), plain("out")],
            // A sidecar reached through the alias.
            [plain("f"), alias("same2"), plain("same2.sha256")],
        ];
        let outcomes: Vec<_> = cases
            .iter()
            .map(|[full, subset, manifest]| {
                parse(&[
                    "sanitize".to_owned(),
                    "--full".to_owned(),
                    full.clone(),
                    "--subset".to_owned(),
                    subset.clone(),
                    "--manifest".to_owned(),
                    manifest.clone(),
                    "--first-frames".to_owned(),
                    "1".to_owned(),
                ])
            })
            .collect();
        std::fs::remove_dir_all(&root).expect("remove scratch dir");
        assert!(!root.exists(), "scratch dir removed");
        for (case, outcome) in cases.iter().zip(outcomes) {
            let e = outcome.expect_err("a `..` alias must be refused");
            assert!(e.0.contains("output path collision"), "{case:?}: {e}");
        }
        // Distinct files still parse.
        assert!(matches!(
            parse(&argv(
                "sanitize --full f.aucap --subset s.aucap --manifest m.txt --first-frames 1"
            )),
            Ok(Command::Sanitize { .. })
        ));
    }

    #[test]
    fn sanitize_refuses_a_hard_link_to_the_input() {
        let root = std::env::temp_dir().join(format!(
            "auga-bench-cli-hard-link-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir(&root).expect("create scratch dir");
        let full = root.join("full");
        std::fs::write(&full, b"recording").expect("write input");
        let linked = root.join("linked-subset");
        std::fs::hard_link(&full, &linked).expect("create hard link");
        let result = parse(&[
            "sanitize".to_owned(),
            "--full".to_owned(),
            full.display().to_string(),
            "--subset".to_owned(),
            linked.display().to_string(),
            "--manifest".to_owned(),
            root.join("manifest").display().to_string(),
            "--first-frames".to_owned(),
            "1".to_owned(),
        ]);
        std::fs::remove_dir_all(&root).expect("remove scratch dir");
        assert!(!root.exists(), "scratch dir removed");

        let e = result.expect_err("a hard link to the input must be refused");
        if cfg!(unix) {
            assert!(e.0.contains("output path collision"), "{e}");
            assert!(e.0.contains("full") && e.0.contains("subset"), "{e}");
        } else {
            assert!(e.0.contains("--subset output path already exists"), "{e}");
        }
    }

    #[test]
    fn an_existing_distinct_output_passes_validation_only_where_aliases_are_detectable() {
        let root = std::env::temp_dir().join(format!(
            "auga-bench-cli-existing-output-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir(&root).expect("create scratch dir");
        let manifest = root.join("manifest");
        std::fs::write(&manifest, b"prior manifest").expect("write existing output");
        let result = parse(&[
            "sanitize".to_owned(),
            "--full".to_owned(),
            root.join("full").display().to_string(),
            "--subset".to_owned(),
            root.join("subset").display().to_string(),
            "--manifest".to_owned(),
            manifest.display().to_string(),
            "--first-frames".to_owned(),
            "1".to_owned(),
        ]);
        std::fs::remove_dir_all(&root).expect("remove scratch dir");
        assert!(!root.exists(), "scratch dir removed");

        if cfg!(unix) {
            assert!(matches!(result, Ok(Command::Sanitize { .. })), "{result:?}");
        } else {
            let e = result.expect_err("an existing output is unverifiable off Unix");
            assert!(e.0.contains("--manifest output path already exists"), "{e}");
        }
    }

    /// A fresh scratch directory for one guard test.
    fn guard_scratch(name: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "auga-bench-cli-guard-{name}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir(&root).expect("create scratch dir");
        root
    }

    fn remove_scratch(root: &Path) {
        std::fs::remove_dir_all(root).expect("remove scratch dir");
        assert!(!root.exists(), "scratch dir removed");
    }

    #[test]
    fn the_output_guard_never_rewrites_a_file_it_wrote() {
        let root = guard_scratch("rewrite");
        let out = root.join("out");
        let mut guard = OutputGuard::default();
        let first = guard.write(&out, b"subset");
        let second = guard.write(&out, b"manifest");
        let kept = std::fs::read(&out).expect("read output");
        remove_scratch(&root);

        assert_eq!(first, Ok(()));
        let e = second.expect_err("a second write to one file must be refused");
        assert!(e.contains("refusing to write"), "{e}");
        assert_eq!(kept, b"subset");
    }

    #[test]
    fn the_output_guard_refuses_a_hard_link_to_a_protected_input() {
        let root = guard_scratch("hard-link");
        let full = root.join("full");
        std::fs::write(&full, b"recording").expect("write input");
        let linked = root.join("linked");
        std::fs::hard_link(&full, &linked).expect("create hard link");
        let result = OutputGuard::protecting(&[&full]).write(&linked, b"subset");
        let kept = std::fs::read(&full).expect("read input");
        remove_scratch(&root);

        let e = result.expect_err("a hard link to the input must be refused");
        assert!(e.contains("refusing to write"), "{e}");
        assert_eq!(kept, b"recording");
    }

    #[test]
    fn the_output_guard_replaces_a_distinct_prior_output_only_where_identity_is_known() {
        let root = guard_scratch("prior");
        let out = root.join("out");
        std::fs::write(&out, b"a longer prior output").expect("write prior output");
        let result = OutputGuard::protecting(&[&root.join("full")]).write(&out, b"new");
        let kept = std::fs::read(&out).expect("read output");
        remove_scratch(&root);

        if cfg!(unix) {
            assert_eq!(result, Ok(()));
            assert_eq!(kept, b"new", "the prior output is truncated, not overlaid");
        } else {
            let e = result.expect_err("an existing file is unverifiable off Unix");
            assert!(e.contains("already exists"), "{e}");
            assert_eq!(kept, b"a longer prior output");
        }
    }

    #[cfg(unix)]
    #[test]
    fn the_output_guard_refuses_a_symlink_to_a_protected_input() {
        use std::os::unix::fs::symlink;

        let root = guard_scratch("symlink");
        let full = root.join("full");
        std::fs::write(&full, b"recording").expect("write input");
        let link = root.join("link");
        symlink(&full, &link).expect("create symlink");
        let result = OutputGuard::protecting(&[&full]).write(&link, b"subset");
        let kept = std::fs::read(&full).expect("read input");
        remove_scratch(&root);

        let e = result.expect_err("a symlink to the input must be refused");
        assert!(e.contains("refusing to write"), "{e}");
        assert_eq!(kept, b"recording");
    }

    #[cfg(not(unix))]
    #[test]
    fn sanitize_refuses_a_stream_name_off_unix() {
        let e = parse(&argv(
            "sanitize --full f.aucap --subset f.aucap:s --manifest m.txt --first-frames 1",
        ))
        .expect_err("a stream of the input must be refused");
        assert!(
            e.0.contains("--subset output file name contains ':'"),
            "{e}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn sanitize_refuses_dangling_symlink_output() {
        use std::os::unix::fs::symlink;

        let root = std::env::temp_dir().join(format!(
            "auga-bench-cli-dangling-symlink-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir(&root).expect("create scratch dir");
        let dangling = root.join("dangling-subset");
        symlink(root.join("missing-target"), &dangling).expect("create dangling symlink");
        let result = parse(&[
            "sanitize".to_owned(),
            "--full".to_owned(),
            root.join("full").display().to_string(),
            "--subset".to_owned(),
            dangling.display().to_string(),
            "--manifest".to_owned(),
            root.join("manifest").display().to_string(),
            "--first-frames".to_owned(),
            "1".to_owned(),
        ]);
        std::fs::remove_dir_all(&root).expect("remove scratch dir");
        assert!(!root.exists(), "scratch dir removed");

        let e = result.expect_err("dangling symlink output must be refused");
        assert!(e.0.contains("--subset"), "{e}");
        assert!(e.0.contains("unresolved symlink"), "{e}");
    }
}
