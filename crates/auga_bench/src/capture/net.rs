//! The bounded, read-only UDP capture engine.
//!
//! # Read-only guarantee
//!
//! Multicast mode transmits
//! **nothing** (group membership is a kernel IGMP concern, not an
//! application send).
//!
//! Every field of [`CaptureConfig`] is required. The local interface
//! address is bound explicitly on every socket; the multicast join names
//! that interface; nothing is inferred from the default route. The
//! CLI ([`crate::capture::cli`]) refuses to construct a config from
//! defaults.
//!
//! # Timing scope
//!
//! [`run_capture`] reads `std::time::Instant` to bound the capture by
//! wall duration and to stamp per-packet receive times. This is the
//! documented wall-clock exemption: `auga_bench` is evidence tooling,
//! not library code on the integration path; the clock reads live in this
//! module (and nowhere else in `capture`), and the timestamps leave the
//! tool only as *data* inside the container.

use std::io;
use std::net::{Ipv4Addr, SocketAddrV4, UdpSocket};
use std::time::{Duration, Instant};

use super::container::PacketRecord;
use super::frame;

pub fn connect_hello() -> Vec<u8> {
    let payload = b"Ping\0";
    let mut d = Vec::with_capacity(4 + payload.len());
    d.extend_from_slice(&frame::MSG_CONNECT.to_le_bytes());
    d.extend_from_slice(&(payload.len() as u16).to_le_bytes());
    d.extend_from_slice(payload);
    d
}

/// Largest possible UDP payload; receive buffer size.
pub(crate) const MAX_DATAGRAM: usize = 65_535;
/// Poll granularity for bound checks while waiting for datagrams.
const POLL_TIMEOUT: Duration = Duration::from_millis(25);

/// How the capture tool receives protocol data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Mode {
    /// Join `group` on the configured interface and receive on `port`.
    /// The socket binds `(group, port)` — not the wildcard — so only the
    /// group traffic is delivered.
    Multicast {
        /// Multicast group address (e.g. `239.255.42.99`).
        group: Ipv4Addr,
        /// Data port (e.g. 1511).
        port: u16,
    },
    /// Bind `(iface, data_port)`, send the NAT_CONNECT hello to the
    /// server's command endpoint from that socket, then receive on it.
    /// The hello is the engine's only transmission.
    Unicast {
        /// The server's command endpoint (e.g. `198.51.100.20:1510`).
        server: SocketAddrV4,
        /// Local data port to bind and announce-by-source.
        data_port: u16,
    },
}

/// Hard capture bounds. All three are required; the capture stops at the
/// first one hit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bounds {
    /// Wall-clock duration limit (monotonic, measured from first poll).
    pub duration: Duration,
    /// Maximum number of datagrams to record.
    pub max_packets: usize,
    /// Maximum sum of complete UDP payload bytes to record. A datagram that
    /// would exceed the remaining capacity is omitted before it is copied or
    /// appended.
    pub max_bytes: usize,
}

/// A fully explicit capture configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaptureConfig {
    /// Local interface address to bind (e.g. `192.0.2.10`). Never a
    /// wildcard: `0.0.0.0` is rejected.
    pub iface: Ipv4Addr,
    /// Receive mode and endpoint.
    pub mode: Mode,
    /// Hard bounds.
    pub bounds: Bounds,
}

/// Why the capture stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The duration bound elapsed.
    Duration,
    /// The packet-count bound was reached.
    PacketCount,
    /// The byte bound was reached by an exact-fit packet, or the next packet
    /// would exceed the remaining capacity and is omitted.
    ByteBudget,
}

impl core::fmt::Display for StopReason {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Duration => write!(f, "duration bound"),
            Self::PacketCount => write!(f, "packet-count bound"),
            Self::ByteBudget => write!(f, "byte bound"),
        }
    }
}

/// Capture failures.
#[derive(Debug)]
pub enum CaptureError {
    /// The configuration is not explicit enough to run.
    Config(String),
    /// A socket operation failed.
    Io {
        /// What was being attempted.
        context: &'static str,
        /// The underlying error.
        source: io::Error,
    },
    /// A datagram arrived from a non-IPv4 source.
    NonIpv4Source {
        /// The address the datagram actually came from.
        from: std::net::SocketAddr,
    },
}

impl core::fmt::Display for CaptureError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Config(msg) => write!(f, "refusing to capture: {msg}"),
            Self::Io { context, source } => write!(f, "{context}: {source}"),
            Self::NonIpv4Source { from } => write!(
                f,
                "datagram from non-IPv4 source {from}; refusing to record a fabricated \
                 IPv4 provenance"
            ),
        }
    }
}

impl std::error::Error for CaptureError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Config(_) | Self::NonIpv4Source { .. } => None,
            Self::Io { source, .. } => Some(source),
        }
    }
}

fn io_ctx(context: &'static str) -> impl FnOnce(io::Error) -> CaptureError {
    move |source| CaptureError::Io { context, source }
}

/// Decide whether a received packet fits the capture bounds, using the
/// elapsed time sampled immediately after `recv_from`.
fn accept_packet(
    elapsed: Duration,
    bounds: Bounds,
    packet_count: usize,
    total_bytes: usize,
    packet_bytes: usize,
) -> Result<(usize, usize), StopReason> {
    if elapsed >= bounds.duration {
        return Err(StopReason::Duration);
    }
    if packet_count >= bounds.max_packets {
        return Err(StopReason::PacketCount);
    }
    let prospective_total = match total_bytes.checked_add(packet_bytes) {
        Some(total) if total <= bounds.max_bytes => total,
        Some(_) | None => return Err(StopReason::ByteBudget),
    };
    Ok((packet_count + 1, prospective_total))
}

/// Per-message-id telemetry over a record set, via the framing peek only.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Telemetry {
    /// `(message_id, count)` pairs, ascending by id.
    pub per_message_id: Vec<(u16, usize)>,
    /// Datagrams shorter than the 4-byte framing header.
    pub runts: usize,
    /// Datagrams whose declared size disagrees with the payload length
    /// (recorded, never enforced — recipe: size is not a contract).
    pub declared_size_mismatches: usize,
}

impl Telemetry {
    /// Compute telemetry for `records`.
    pub fn over(records: &[PacketRecord]) -> Self {
        let mut t = Self::default();
        for r in records {
            match frame::peek(&r.bytes) {
                None => t.runts += 1,
                Some(f) => {
                    match t
                        .per_message_id
                        .binary_search_by_key(&f.message_id, |e| e.0)
                    {
                        Ok(i) => t.per_message_id[i].1 += 1,
                        Err(i) => t.per_message_id.insert(i, (f.message_id, 1)),
                    }
                    if frame::declared_size_consistent(&r.bytes) == Some(false) {
                        t.declared_size_mismatches += 1;
                    }
                }
            }
        }
        t
    }
}

/// The result of a bounded capture.
#[derive(Debug)]
pub struct Capture {
    /// Records in receive order, timestamps monotonic since capture start.
    pub records: Vec<PacketRecord>,
    /// Which bound stopped the capture.
    pub stop: StopReason,
    /// Framing-peek telemetry (the whole decode surface).
    pub telemetry: Telemetry,
}

fn validate(cfg: &CaptureConfig) -> Result<(), CaptureError> {
    if cfg.iface.is_unspecified() {
        return Err(CaptureError::Config(
            "interface 0.0.0.0 is not an explicit bind; name an interface address".to_owned(),
        ));
    }
    match &cfg.mode {
        Mode::Multicast { group, .. } => {
            if !group.is_multicast() {
                return Err(CaptureError::Config(format!(
                    "{group} is not a multicast group address"
                )));
            }
        }
        Mode::Unicast { server, .. } => {
            if server.ip().is_unspecified() {
                return Err(CaptureError::Config(
                    "unicast server endpoint must be explicit".to_owned(),
                ));
            }
        }
    }
    if cfg.bounds.duration.is_zero() || cfg.bounds.max_packets == 0 || cfg.bounds.max_bytes == 0 {
        return Err(CaptureError::Config(
            "all three bounds (duration, packet count, bytes) must be non-zero".to_owned(),
        ));
    }
    Ok(())
}

fn open_socket(cfg: &CaptureConfig) -> Result<UdpSocket, CaptureError> {
    match &cfg.mode {
        Mode::Multicast { group, port } => {
            // Bind (group, port), not the wildcard, so only
            // the group's traffic is delivered; join on the named iface.
            let sock = UdpSocket::bind(SocketAddrV4::new(*group, *port))
                .map_err(io_ctx("bind multicast (group, port)"))?;
            sock.join_multicast_v4(group, &cfg.iface)
                .map_err(io_ctx("IP_ADD_MEMBERSHIP on the named interface"))?;
            Ok(sock)
        }
        Mode::Unicast { server, data_port } => {
            let sock = UdpSocket::bind(SocketAddrV4::new(cfg.iface, *data_port))
                .map_err(io_ctx("bind unicast (iface, data_port)"))?;
            // The one and only transmission: the NAT_CONNECT hello.
            let hello = connect_hello();
            let sent = sock
                .send_to(&hello, *server)
                .map_err(io_ctx("send NAT_CONNECT hello"))?;
            if sent != hello.len() {
                return Err(CaptureError::Io {
                    context: "send NAT_CONNECT hello",
                    source: io::Error::new(io::ErrorKind::WriteZero, "short datagram send"),
                });
            }
            Ok(sock)
        }
    }
}

/// Run a bounded, read-only capture.
///
/// Every received datagram is stored **raw** with its receive time
/// (monotonic ns since capture start) and source address. Malformed,
/// runt or size-lying datagrams are stored like any other; the framing
/// peek feeds telemetry only. The stored payload-byte total never exceeds
/// `cfg.bounds.max_bytes`: a datagram that does not fit in the remaining
/// capacity is omitted and stops the capture with [`StopReason::ByteBudget`].
pub fn run_capture(cfg: &CaptureConfig) -> Result<Capture, CaptureError> {
    validate(cfg)?;
    let sock = open_socket(cfg)?;
    sock.set_read_timeout(Some(POLL_TIMEOUT))
        .map_err(io_ctx("set read timeout"))?;

    // Timing scope: the only clock reads in `capture`.
    let start = Instant::now();
    let mut records = Vec::new();
    let mut total_bytes = 0usize;
    let mut buf = vec![0u8; MAX_DATAGRAM];
    let stop = loop {
        if start.elapsed() >= cfg.bounds.duration {
            break StopReason::Duration;
        }
        match sock.recv_from(&mut buf) {
            Ok((len, src)) => {
                // `recv_from` may finish after its poll timeout and after the
                // overall capture deadline. Such a packet is outside the
                // requested capture interval and must not enter the record.
                let elapsed = start.elapsed();
                // Check the prospective total before copying the received
                // payload out of the reusable buffer or appending a record.
                // A checked sum keeps the bound hard even at usize limits.
                let (prospective_count, prospective_total) =
                    match accept_packet(elapsed, cfg.bounds, records.len(), total_bytes, len) {
                        Ok(totals) => totals,
                        Err(reason) => break reason,
                    };
                let recv_mono_ns = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
                let source = match src {
                    std::net::SocketAddr::V4(v4) => v4,
                    // Cannot occur on an IPv4-bound socket — but never
                    // fabricate a provenance default (0.0.0.0:0) on an
                    // evidence record: abort loudly instead.
                    std::net::SocketAddr::V6(_) => {
                        return Err(CaptureError::NonIpv4Source { from: src });
                    }
                };
                let bytes = buf.get(..len).unwrap_or(&buf).to_vec();
                total_bytes = prospective_total;
                records.push(PacketRecord {
                    recv_mono_ns,
                    source,
                    bytes,
                });
                if prospective_count >= cfg.bounds.max_packets {
                    break StopReason::PacketCount;
                }
                if total_bytes >= cfg.bounds.max_bytes {
                    break StopReason::ByteBudget;
                }
            }
            Err(e)
                if e.kind() == io::ErrorKind::WouldBlock || e.kind() == io::ErrorKind::TimedOut =>
            {
                // Poll tick; loop re-checks the duration bound.
            }
            Err(e) => return Err(io_ctx("recv_from")(e)),
        }
    };
    let telemetry = Telemetry::over(&records);
    Ok(Capture {
        records,
        stop,
        telemetry,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hello_matches_the_recipe_wire_bytes() {
        assert_eq!(
            connect_hello(),
            [0x00, 0x00, 0x05, 0x00, 0x50, 0x69, 0x6e, 0x67, 0x00]
        );
    }

    fn bounds() -> Bounds {
        Bounds {
            duration: Duration::from_millis(100),
            max_packets: 10,
            max_bytes: 1 << 20,
        }
    }

    #[test]
    fn refuses_wildcard_iface() {
        let cfg = CaptureConfig {
            iface: Ipv4Addr::UNSPECIFIED,
            mode: Mode::Multicast {
                group: Ipv4Addr::new(239, 255, 42, 99),
                port: 1511,
            },
            bounds: bounds(),
        };
        assert!(matches!(run_capture(&cfg), Err(CaptureError::Config(_))));
    }

    #[test]
    fn refuses_non_multicast_group_and_zero_bounds() {
        let cfg = CaptureConfig {
            iface: Ipv4Addr::LOCALHOST,
            mode: Mode::Multicast {
                group: Ipv4Addr::new(10, 0, 0, 1),
                port: 1511,
            },
            bounds: bounds(),
        };
        assert!(matches!(run_capture(&cfg), Err(CaptureError::Config(_))));

        let cfg = CaptureConfig {
            iface: Ipv4Addr::LOCALHOST,
            mode: Mode::Unicast {
                server: SocketAddrV4::new(Ipv4Addr::LOCALHOST, 1510),
                data_port: 0,
            },
            bounds: Bounds {
                duration: Duration::ZERO,
                ..bounds()
            },
        };
        assert!(matches!(run_capture(&cfg), Err(CaptureError::Config(_))));
    }

    #[test]
    fn telemetry_counts_by_framing_only() {
        use crate::capture::synthetic;
        let records = synthetic::multicast_fixture_records();
        let t = Telemetry::over(&records);
        assert_eq!(t.runts, 1);
        assert_eq!(t.declared_size_mismatches, 1);
        // 12 honest frames + 1 size liar all peek as id 7.
        assert_eq!(t.per_message_id, vec![(7, 13)]);
    }

    #[test]
    fn packet_received_after_deadline_is_not_recorded() {
        let server = UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0))
            .expect("bind command endpoint");
        let server_addr = match server.local_addr().expect("server addr") {
            std::net::SocketAddr::V4(addr) => addr,
            std::net::SocketAddr::V6(_) => unreachable!("IPv4 bind returned IPv6"),
        };
        let sender = std::thread::spawn(move || {
            let mut hello = [0u8; 16];
            let (_, client) = server.recv_from(&mut hello).expect("receive hello");
            std::thread::sleep(Duration::from_millis(20));
            server.send_to(b"late", client).expect("send late packet");
        });

        let cfg = CaptureConfig {
            iface: Ipv4Addr::LOCALHOST,
            mode: Mode::Unicast {
                server: server_addr,
                data_port: 0,
            },
            bounds: Bounds {
                duration: Duration::from_millis(5),
                max_packets: 1,
                max_bytes: 100,
            },
        };
        let capture = run_capture(&cfg).expect("capture");
        sender.join().expect("sender thread");
        assert!(capture.records.is_empty());
        assert_eq!(capture.stop, StopReason::Duration);
    }

    #[test]
    fn packet_at_deadline_is_rejected() {
        let limits = bounds();
        assert_eq!(
            accept_packet(limits.duration, limits, 0, 0, 4),
            Err(StopReason::Duration)
        );
    }

    #[test]
    fn byte_budget_accepts_exact_fit_and_rejects_one_byte_over() {
        let limits = Bounds {
            max_bytes: 5,
            ..bounds()
        };
        assert_eq!(accept_packet(Duration::ZERO, limits, 0, 0, 5), Ok((1, 5)));
        assert_eq!(
            accept_packet(Duration::ZERO, limits, 0, 0, 6),
            Err(StopReason::ByteBudget)
        );
    }
}
