//! Argument parsing for the `natnet_capture` binary — kept in the library
//! so the refusal behaviour is unit-testable.

use std::net::{Ipv4Addr, SocketAddrV4};
use std::path::PathBuf;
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
        if i + 1 >= args.len() {
            return Err(refuse(format!("{a} requires a value")));
        }
        i += 2;
    }
    Ok(())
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
    Ok(Command::Sanitize {
        full: PathBuf::from(take(args, "--full")?),
        subset: PathBuf::from(take(args, "--subset")?),
        manifest: PathBuf::from(take(args, "--manifest")?),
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
    }

    #[test]
    fn sanitize_and_verify_parse() {
        assert!(matches!(
            parse(&argv(
                "sanitize --full f.aucap --subset s.aucap --manifest m.txt --first-frames 25"
            )),
            Ok(Command::Sanitize { .. })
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
}
