//! **Not Motive and not evidence**: the server names itself
//! `LoopbackMotive (synthetic)`, and everything it streams is planned here.
//!
//! It binds a command and a data socket on `127.0.0.2`, writes a matching
//! deployment TOML to `--config-out`, answers `auga run`'s SERVERINFO and
//! MODELDEF requests, then streams NatNet 4.1 frames of one rigid body
//! walking a figure-eight across a 12 × 8 m window, with a 2 s full
//! occlusion at 12 s and a 0.15 s flicker at 21 s. Frames are paced by
//! sleeping one frame period; frame times come from the frame index, so the
//! example reads no clock.
//!
//! ```sh
//! cargo run -p auga_cli --example loopback_motive -- --config-out /tmp/demo.toml &
//! cargo run -p auga_cli -- run --config /tmp/demo.toml --output /tmp/demo.augases
//! ```
//!
//! `scripts/try-auga.sh` runs the whole try-out.

#![forbid(unsafe_code)]

use std::f64::consts::TAU;
use std::fs::OpenOptions;
use std::io::Write;
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, UdpSocket};
use std::path::PathBuf;
use std::process::ExitCode;
use std::thread;
use std::time::Duration;

use auga::config::DeploymentConfig;
use clap::Parser;
use natnet::{
    ConnectionInfo, DataSet, ModelDef, PlannedBody, RigidBodyDef, ServerInfo, SyntheticServer,
    Version,
};

/// Loopback server address; the run binds `127.0.0.1`.
const SERVER: Ipv4Addr = Ipv4Addr::new(127, 0, 0, 2);
/// NatNet id of the synthetic body.
const BODY_ID: i32 = 1;
/// Camera clock of the synthetic server, ticks per second (Motive's 10 MHz).
const CLOCK_HZ: u64 = 10_000_000;
const MAX_HULL_SUBSTEPS: u32 = 1_000_000;

/// A synthetic Motive on loopback.
#[derive(Parser, Debug)]
struct Args {
    /// Where to write the deployment TOML for `auga run` (must not exist).
    #[arg(long)]
    config_out: PathBuf,
    /// Seconds to stream.
    #[arg(long, default_value_t = 30)]
    seconds: u32,
    /// Frame rate, Hz.
    #[arg(long, default_value_t = 100)]
    rate: u32,
    /// Rigid-body name served in MODELDEF.
    #[arg(long, default_value = "demo-body")]
    body_name: String,
    /// Seconds to wait for `auga run` to connect.
    #[arg(long, default_value_t = 120)]
    wait: u64,
}

fn main() -> ExitCode {
    match run(&Args::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("loopback_motive: {message}");
            ExitCode::FAILURE
        }
    }
}

fn port(socket: &UdpSocket) -> Result<u16, String> {
    match socket.local_addr().map_err(|e| e.to_string())? {
        SocketAddr::V4(addr) => Ok(addr.port()),
        SocketAddr::V6(addr) => Err(format!("unexpected IPv6 address {addr}")),
    }
}

fn checked_max_substeps(seconds: u32) -> Result<u32, String> {
    let max_substeps = seconds.saturating_mul(100).saturating_add(1024);
    if max_substeps > MAX_HULL_SUBSTEPS {
        Err(format!(
            "--seconds produces hull.max_substeps {max_substeps}, above the configuration maximum {MAX_HULL_SUBSTEPS}"
        ))
    } else {
        Ok(max_substeps)
    }
}

/// The deployment the try-out records with: unicast loopback, sized for the
/// planned take.
fn deployment(args: &Args, command_port: u16, data_port: u16) -> DeploymentConfig {
    let frames = args.seconds as usize * args.rate as usize;
    let mut config = DeploymentConfig::example();
    "127.0.0.1".clone_into(&mut config.source.interface);
    SERVER.to_string().clone_into(&mut config.source.server);
    config.source.command_port = command_port;
    config.source.data_port = data_port;
    args.body_name.clone_into(&mut config.source.body_name);
    args.body_name.clone_into(&mut config.body.name);
    "loopback-demo (synthetic)".clone_into(&mut config.source.deployment);
    config.source.nominal_rate_hz = f64::from(args.rate);
    "synthetic demo box 0.6 x 0.4 x 0.3 m".clone_into(&mut config.body.hull_label);
    config.hull.half_extents = [0.30, 0.20, 0.15];
    // The exclusion plan spans the whole take in `max_substep_ms` steps.
    config.hull.max_substeps = args.seconds.saturating_mul(100).saturating_add(1024);
    config.pose.max_extrapolation_ms = 60;
    config.ros.window_x = -60;
    config.ros.window_y = -40;
    config.ros.size_x = 120;
    config.ros.size_y = 80;
    config.limits.max_frames = frames.max(1);
    config.limits.timeout_ms = 3000;
    config.limits.max_events = frames.saturating_mul(3).max(4096);
    config.limits.max_export_bytes = 256 << 20;
    config
}

/// The planned `World` pose (Z-up) at `t`: a 20 s figure-eight, carried at
/// hand height with a slight bob, heading along the path.
fn world_pose(t: f64) -> ([f64; 3], f64) {
    let w = TAU / 20.0;
    let x = 4.0 * (w * t).sin();
    let y = 2.5 * (2.0 * w * t).sin();
    let z = 0.35 + 0.02 * (TAU * t / 1.3).sin();
    let heading = (5.0 * w * (2.0 * w * t).cos()).atan2(4.0 * w * (w * t).cos());
    ([x, y, z], heading)
}

/// Whether the body is occluded at `t`.
fn occluded(t: f64) -> bool {
    (12.0..14.0).contains(&t) || (21.0..21.15).contains(&t)
}

/// The planned body in Motive's native Y-up frame. `World` = (x, −z, y) of
/// Motive, so Motive = (x, z, −y); a heading about `World` +Z is the same
/// angle about Motive +Y.
fn planned(t: f64) -> PlannedBody {
    if occluded(t) {
        return PlannedBody::dropout(BODY_ID);
    }
    let ([x, y, z], heading) = world_pose(t);
    let half = heading / 2.0;
    let mut body = PlannedBody::tracked(
        BODY_ID,
        [x as f32, z as f32, -y as f32],
        [0.0, half.sin() as f32, 0.0, half.cos() as f32],
    );
    body.mean_marker_error = 0.0004;
    body
}

fn write_new_config(path: &std::path::Path, contents: &[u8]) -> Result<(), String> {
    write_new_config_with(path, contents, |file, contents| file.write_all(contents))
}

fn write_new_config_with(
    path: &std::path::Path,
    contents: &[u8],
    write: impl FnOnce(&mut std::fs::File, &[u8]) -> std::io::Result<()>,
) -> Result<(), String> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    let result = write(&mut file, contents);
    drop(file);
    if let Err(write_error) = result {
        return Err(format!(
            "cannot write {}: {write_error}; a partial file may remain at {} and must be removed before retrying",
            path.display(),
            path.display()
        ));
    }
    Ok(())
}

fn run(args: &Args) -> Result<(), String> {
    if args.rate == 0 || args.seconds == 0 {
        return Err("--rate and --seconds must be positive".to_owned());
    }
    checked_max_substeps(args.seconds)?;
    // Frame numbers are NatNet `i32`s; the tail adds two seconds.
    let frames = args
        .seconds
        .checked_mul(args.rate)
        .filter(|frames| {
            frames
                .checked_add(args.rate.saturating_mul(2))
                .is_some_and(|total| i32::try_from(total).is_ok())
        })
        .ok_or_else(|| "--seconds × --rate is too large for NatNet frame numbers".to_owned())?;
    let command = UdpSocket::bind(SocketAddrV4::new(SERVER, 0)).map_err(|e| e.to_string())?;
    let data = UdpSocket::bind(SocketAddrV4::new(SERVER, 0)).map_err(|e| e.to_string())?;
    let (command_port, data_port) = (port(&command)?, port(&data)?);
    let config = deployment(args, command_port, data_port);
    let toml = config.canonical_toml().map_err(|e| e.to_string())?;
    write_new_config(&args.config_out, toml.as_bytes())?;
    println!(
        "loopback_motive: synthetic Motive on {SERVER}:{command_port}; config {}",
        args.config_out.display()
    );

    let info = ServerInfo {
        application_name: "LoopbackMotive (synthetic)".to_owned(),
        server_version: Version::new(3, 1, 2, 1),
        protocol_version: Version::V4_1,
        high_res_clock_frequency: CLOCK_HZ,
        connection: ConnectionInfo {
            data_port,
            multicast: false,
            multicast_group: [0, 0, 0, 0],
        },
    };
    let modeldef = ModelDef {
        datasets: vec![DataSet::RigidBody(RigidBodyDef {
            name: args.body_name.clone(),
            id: BODY_ID,
            parent_id: -1,
            offset: [0.0; 3],
            tail: vec![0, 0, 0, 0],
        })],
    };
    let info_datagram = info.to_datagram().map_err(|e| e.to_string())?;
    let modeldef_datagram = modeldef
        .to_datagram(Version::V4_1)
        .map_err(|e| e.to_string())?;
    command
        .set_read_timeout(Some(Duration::from_secs(args.wait.max(1))))
        .map_err(|e| e.to_string())?;
    let mut request = vec![0_u8; 65_507];
    for reply in [&info_datagram, &modeldef_datagram] {
        let (_, peer) = command
            .recv_from(&mut request)
            .map_err(|e| format!("no connect request from auga run: {e}"))?;
        command.send_to(reply, peer).map_err(|e| e.to_string())?;
    }
    println!(
        "loopback_motive: client connected; streaming {} s at {} Hz",
        args.seconds, args.rate
    );

    // Give the run a moment to arm its data socket after MODELDEF.
    thread::sleep(Duration::from_millis(60));
    let server = SyntheticServer::new(Version::V4_1, CLOCK_HZ);
    let period = Duration::from_secs_f64(1.0 / f64::from(args.rate));
    let client = SocketAddrV4::new(Ipv4Addr::LOCALHOST, data_port);
    // Two seconds beyond the planned take cover a datagram the run missed;
    // the run stops at `limits.max_frames`, so a send after it has gone may
    // fail and is ignored.
    let tail = 2 * args.rate;
    for frame in 0..frames + tail {
        let t = f64::from(frame) / f64::from(args.rate);
        let frame_number = i32::try_from(frame).map_err(|e| e.to_string())?;
        let wire = server
            .datagram(frame_number, t, &[planned(t)])
            .map_err(|e| e.to_string())?;
        let sent = data.send_to(&wire, client);
        if frame < frames {
            sent.map_err(|e| e.to_string())?;
        }
        thread::sleep(period);
    }
    println!("loopback_motive: sent {frames} frames (+{tail} tail)");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{checked_max_substeps, write_new_config_with};
    use std::io;
    use std::path::{Path, PathBuf};

    /// Removes a test's temp file when dropped, so a failed assertion never
    /// leaves it behind for a later run that reuses the PID.
    struct RemoveFileOnDrop(PathBuf);

    impl RemoveFileOnDrop {
        /// Removes any leftover file at `path`, then guards it.
        fn new(path: &Path) -> Self {
            if let Err(error) = remove_if_present(path) {
                panic!("cannot remove leftover {}: {error}", path.display());
            }
            Self(path.to_path_buf())
        }
    }

    impl Drop for RemoveFileOnDrop {
        fn drop(&mut self) {
            // A second panic while unwinding would abort the test process.
            if let Err(error) = remove_if_present(&self.0)
                && !std::thread::panicking()
            {
                panic!("cannot remove {}: {error}", self.0.display());
            }
        }
    }

    fn remove_if_present(path: &Path) -> io::Result<()> {
        match std::fs::remove_file(path) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
            _ => Ok(()),
        }
    }

    #[test]
    fn rejects_duration_that_exceeds_deployment_schema_max_substeps() {
        assert_eq!(
            checked_max_substeps(9_990).unwrap_err(),
            "--seconds produces hull.max_substeps 1000024, above the configuration maximum 1000000"
        );
    }

    #[test]
    fn reports_partial_config_after_write_failure() {
        let path =
            std::env::temp_dir().join(format!("auga-loopback-config-{}.toml", std::process::id()));
        let _cleanup = RemoveFileOnDrop::new(&path);

        let result = write_new_config_with(&path, b"complete config", |file, contents| {
            use std::io::Write;
            file.write_all(&contents[..4])?;
            Err(io::Error::other("simulated write failure"))
        });

        assert_eq!(
            result.unwrap_err(),
            format!(
                "cannot write {}: simulated write failure; a partial file may remain at {} and must be removed before retrying",
                path.display(),
                path.display()
            )
        );
        assert_eq!(std::fs::read(&path).unwrap(), b"comp");
    }

    #[test]
    fn pre_existing_config_is_left_untouched() {
        let path = std::env::temp_dir().join(format!(
            "auga-loopback-config-existing-{}.toml",
            std::process::id()
        ));
        let _cleanup = RemoveFileOnDrop::new(&path);
        std::fs::write(&path, b"existing config").unwrap();

        let result = write_new_config_with(&path, b"replacement config", |file, contents| {
            use std::io::Write;
            file.write_all(contents)
        });

        assert!(result.unwrap_err().contains(&path.display().to_string()));
        assert_eq!(std::fs::read(&path).unwrap(), b"existing config");
    }
}
