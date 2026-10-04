//! Bounded, receive-only NatNet transport. It owns protocol sockets, uses
//! `CONNECT` and read-only `MODELDEF` requests, and exposes no camera controls.

use std::collections::BTreeSet;
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4};
use std::time::{Duration as StdDuration, Instant};

use auga_core::{Observation, SessionEvent, SourceId, Timestamp};
use natnet::command::request_modeldef;
use natnet::net::{CommandClient, DataClient, MIN_DATA_BUFFER};
use natnet::{FrameOfData, ModelDef, ServerInfo};

use crate::clock::{
    ClockDeclaration, ClockEstimator, ClockTier, SourceClockReport, StampEvidence,
    natnet_delay_sample, natnet_stamp_evidence,
};

use super::NatNetDecoder;

/// Data-channel delivery mode selected by deployment configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeliveryMode {
    /// Receive from the server's advertised multicast group.
    Multicast,
    /// Receive unicast datagrams on the selected interface.
    Unicast,
}

/// Explicit transport limits and endpoint selection.
#[derive(Debug, Clone, PartialEq)]
pub struct NatNetTransportConfig {
    /// Local IPv4 interface used for command and data sockets.
    pub interface: Ipv4Addr,
    /// NatNet server IPv4 address.
    pub server: Ipv4Addr,
    /// Command-channel port.
    pub command_port: u16,
    /// Data-channel port expected in SERVERINFO.
    pub data_port: u16,
    /// Requested data delivery mode.
    pub delivery: DeliveryMode,
    /// Required multicast group for multicast delivery.
    pub multicast_group: Option<Ipv4Addr>,
    /// Command and data receive timeout.
    pub timeout: StdDuration,
    /// Maximum accepted data datagram length.
    pub max_datagram_bytes: usize,
    /// Clock-model snapshot interval in accepted frames.
    pub clock_epoch_frames: usize,
    /// Declared synchronization uncertainty in seconds.
    pub sync_sigma_secs: f64,
    /// Declared one-way latency bound in seconds.
    pub latency_bound_secs: f64,
    /// Bounded estimator window.
    pub clock_window: usize,
    /// Declared source rate retained as deployment provenance and health
    /// context. It never synthesizes receive timestamps.
    pub nominal_rate_hz: f64,
}

impl NatNetTransportConfig {
    /// Validates endpoint, delivery and resource declarations before socket
    /// creation.
    pub fn validate(&self) -> Result<(), TransportError> {
        if self.interface.is_unspecified()
            || self.interface.is_multicast()
            || self.interface.is_broadcast()
        {
            return Err(TransportError::InvalidConfig(
                "interface must be a specific unicast IPv4 address",
            ));
        }
        if self.server.is_unspecified() || self.server.is_multicast() || self.server.is_broadcast()
        {
            return Err(TransportError::InvalidConfig(
                "server must be a specific unicast IPv4 address",
            ));
        }
        if self.command_port == 0 || self.data_port == 0 {
            return Err(TransportError::InvalidConfig(
                "command and data ports must be nonzero",
            ));
        }
        if self.command_port == self.data_port {
            return Err(TransportError::InvalidConfig(
                "command and data ports must differ",
            ));
        }
        if self.timeout.is_zero() {
            return Err(TransportError::InvalidConfig(
                "transport timeout must be nonzero",
            ));
        }
        if !(MIN_DATA_BUFFER..=65_507).contains(&self.max_datagram_bytes) {
            return Err(TransportError::InvalidConfig(
                "max_datagram_bytes must cover one full IPv4 UDP datagram",
            ));
        }
        if self.clock_epoch_frames == 0 || self.clock_window == 0 {
            return Err(TransportError::InvalidConfig(
                "clock epoch and window must be nonzero",
            ));
        }
        if !self.sync_sigma_secs.is_finite() || self.sync_sigma_secs <= 0.0 {
            return Err(TransportError::InvalidConfig(
                "sync_sigma_secs must be finite and positive",
            ));
        }
        if !self.latency_bound_secs.is_finite() || self.latency_bound_secs <= 0.0 {
            return Err(TransportError::InvalidConfig(
                "latency_bound_secs must be finite and positive",
            ));
        }
        if !self.nominal_rate_hz.is_finite() || self.nominal_rate_hz <= 0.0 {
            return Err(TransportError::InvalidConfig(
                "nominal_rate_hz must be finite and positive",
            ));
        }
        if self
            .multicast_group
            .is_some_and(|group| !group.is_multicast())
        {
            return Err(TransportError::InvalidConfig(
                "multicast_group must be an IPv4 multicast address",
            ));
        }
        if matches!(self.delivery, DeliveryMode::Multicast) && self.multicast_group.is_none() {
            return Err(TransportError::InvalidConfig(
                "multicast delivery requires multicast_group",
            ));
        }
        if matches!(self.delivery, DeliveryMode::Unicast) && self.multicast_group.is_some() {
            return Err(TransportError::InvalidConfig(
                "unicast delivery must not declare multicast_group",
            ));
        }
        Ok(())
    }
}

/// Resolved server and model-definition identity recorded with a session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NatNetIdentity {
    /// Server application name.
    pub application_name: String,
    /// Server application version.
    pub server_version: String,
    /// Negotiated NatNet protocol version.
    pub protocol_version: String,
    /// Advertised high-resolution clock frequency.
    pub high_res_clock_frequency: u64,
    /// Configured command peer. Data reception uses the negotiated data port separately.
    pub server: SocketAddrV4,
    /// BLAKE3 digest of the MODELDEF response bytes returned by the command exchange.
    pub modeldef_digest: [u8; 32],
    /// Selected body name.
    pub body_name: String,
    /// Selected nonnegative body streaming id.
    pub body_id: u32,
}

/// One accepted datagram and all products extracted from its shared parsed
/// frame. The frame remains available for diagnostics and tests; no consumer
/// needs to parse its bytes again.
#[derive(Debug)]
pub struct DecodedNatNetFrame {
    /// The one strict parse of the accepted datagram.
    pub frame: FrameOfData,
    /// Clock-corrected pose observation.
    pub observation: Observation,
    /// Clock-corrected marker observation.
    pub markers: Observation,
    /// Clock snapshot at a deterministic model epoch boundary, if due.
    pub clock_event: Option<SessionEvent>,
    /// Current source-clock report, including fallback/uncertainty state.
    pub clock_report: SourceClockReport,
    /// Peer address supplied by `DataClient::recv`.
    pub peer: SocketAddr,
}

/// Transport and decode refusal. Every variant is a bounded failure; no
/// malformed or untrusted datagram is substituted with a default frame.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum TransportError {
    /// Invalid deployment declaration.
    #[error("invalid NatNet transport configuration: {0}")]
    InvalidConfig(&'static str),
    /// Socket operation failed.
    #[error("NatNet transport I/O failed: {0}")]
    Io(#[from] std::io::Error),
    /// NatNet handshake failed.
    #[error("NatNet handshake failed: {0}")]
    Handshake(String),
    /// NatNet command construction/exchange returned malformed data.
    #[error("NatNet MODELDEF failed: {0}")]
    ModelDef(String),
    /// A datagram could not be decoded by the negotiated protocol.
    #[error("NatNet frame decode failed: {0}")]
    Decode(String),
    /// A datagram came from a peer other than the configured server endpoint.
    #[error("unexpected NatNet data peer {found}; expected {expected}")]
    WrongPeer {
        /// Peer address returned by the data socket.
        found: SocketAddr,
        /// Configured server data endpoint.
        expected: SocketAddrV4,
    },
    /// The server's advertised delivery settings contradict deployment.
    #[error("NatNet SERVERINFO delivery mismatch: {0}")]
    DeliveryMismatch(String),
    /// MODELDEF identity is not safe to resolve.
    #[error("invalid NatNet MODELDEF identity: {0}")]
    Identity(String),
    /// The selected model body name is absent or ambiguous.
    #[error("NatNet body identity `{name}` resolved {matches} times; exactly one is required")]
    BodyAmbiguity {
        /// Requested model body name.
        name: String,
        /// Number of matching MODELDEF entries.
        matches: usize,
    },
    /// A clock declaration cannot be represented by the estimator.
    #[error("invalid clock declaration: {0}")]
    Clock(String),
}

/// A connected, receive-only NatNet session.
#[derive(Debug)]
pub struct NatNetSession {
    data: DataClient,
    decoder: NatNetDecoder,
    estimator: ClockEstimator,
    source: SourceId,
    identity: NatNetIdentity,
    expected_peer: SocketAddrV4,
    session_origin: Instant,
    receive_buffer: Vec<u8>,
    timeout: StdDuration,
    max_datagram_bytes: usize,
    clock_epoch_frames: usize,
    received_frames: usize,
    previous_clock_state: Option<(ClockTier, bool)>,
}

impl NatNetSession {
    /// Performs read-only CONNECT/MODELDEF negotiation and binds the bounded
    /// data receiver.
    pub fn connect(
        config: &NatNetTransportConfig,
        source: SourceId,
        body_name: &str,
    ) -> Result<Self, TransportError> {
        config.validate()?;
        if body_name.is_empty() {
            return Err(TransportError::InvalidConfig("body_name must not be empty"));
        }
        let command_peer = SocketAddrV4::new(config.server, config.command_port);
        let mut command = CommandClient::bind(config.interface, command_peer)?;
        let info = command
            .connect_handshake(config.timeout)
            .map_err(|e| TransportError::Handshake(e.to_string()))?;
        validate_server_info(config, &info)?;

        let request = request_modeldef().map_err(|e| TransportError::ModelDef(e.to_string()))?;
        let modeldef_bytes = command.exchange(&request, config.timeout)?;
        let modeldef = ModelDef::parse(&modeldef_bytes, info.protocol_version)
            .map_err(|e| TransportError::ModelDef(e.to_string()))?;
        let body_id = resolve_identity(&modeldef, body_name)?;
        let declaration = ClockDeclaration::new(config.sync_sigma_secs, config.latency_bound_secs)
            .map_err(|e| TransportError::Clock(e.to_string()))?;
        // Keep the declaration object explicit even when the source has no
        // usable camera stamp; the estimator then records arrival-only
        // uncertainty rather than fabricating an offset.
        let evidence = StampEvidence {
            hardware_sync: false,
            source_clock_period_secs: (info.high_res_clock_frequency > 0)
                .then(|| 1.0 / info.high_res_clock_frequency as f64),
        };
        let estimator = ClockEstimator::new(source, evidence, declaration)
            .with_window(config.clock_window)
            .map_err(|e| TransportError::Clock(e.to_string()))?;
        let data = match config.delivery {
            DeliveryMode::Multicast => DataClient::bind_multicast(
                config.interface,
                info.multicast_group(),
                info.connection.data_port,
            )?,
            DeliveryMode::Unicast => {
                DataClient::bind_unicast(config.interface, info.connection.data_port)?
            }
        };
        data.set_read_timeout(Some(config.timeout))?;
        // The monotonic session origin is established only after negotiation
        // and data binding. Every default receive stamp is elapsed time from
        // this point, never a nominal-rate sequence.
        let session_origin = Instant::now();

        let expected_peer = SocketAddrV4::new(config.server, info.connection.data_port);
        Ok(Self {
            data,
            decoder: NatNetDecoder::new(source, info.protocol_version),
            estimator,
            source,
            identity: NatNetIdentity {
                application_name: info.application_name,
                server_version: info.server_version.to_string(),
                protocol_version: info.protocol_version.to_string(),
                high_res_clock_frequency: info.high_res_clock_frequency,
                server: command_peer,
                modeldef_digest: *blake3::hash(&modeldef_bytes).as_bytes(),
                body_name: body_name.to_owned(),
                body_id,
            },
            expected_peer,
            session_origin,
            receive_buffer: vec![0_u8; config.max_datagram_bytes],
            timeout: config.timeout,
            max_datagram_bytes: config.max_datagram_bytes,
            clock_epoch_frames: config.clock_epoch_frames,
            received_frames: 0,
            previous_clock_state: None,
        })
    }

    /// Negotiated identity, suitable for embedding in recorded config.
    #[must_use]
    pub const fn identity(&self) -> &NatNetIdentity {
        &self.identity
    }

    /// The configured source id.
    #[must_use]
    pub const fn source(&self) -> SourceId {
        self.source
    }

    /// The resolved nonnegative streaming body id.
    #[must_use]
    pub const fn body_id(&self) -> u32 {
        self.identity.body_id
    }

    /// Receives and decodes one accepted datagram. The returned frame is the
    /// sole parse shared by clock correction and pose/marker extraction.
    pub fn recv(&mut self) -> Result<DecodedNatNetFrame, TransportError> {
        self.recv_with(None)
    }

    /// Receives one frame using an explicit session-local delivery stamp.
    ///
    /// This is the injection seam for a platform clock owned by an outer
    /// adapter. The default [`Self::recv`] path measures monotonic elapsed
    /// time from the negotiated session origin.
    pub fn recv_at(
        &mut self,
        local_receive: Timestamp,
    ) -> Result<DecodedNatNetFrame, TransportError> {
        self.recv_with(Some(local_receive))
    }

    fn recv_with(
        &mut self,
        explicit_receive: Option<Timestamp>,
    ) -> Result<DecodedNatNetFrame, TransportError> {
        self.recv_with_callback(explicit_receive, |_| {})
    }

    /// Receives one datagram and invokes `after_read` immediately after the
    /// successful socket read, before peer validation or parsing. The seam is
    /// intentionally private to this transport module so tests can prove the
    /// ordering without adding a production callback contract.
    fn recv_with_callback<F>(
        &mut self,
        explicit_receive: Option<Timestamp>,
        mut after_read: F,
    ) -> Result<DecodedNatNetFrame, TransportError>
    where
        F: FnMut(Timestamp),
    {
        let received = self.data.recv(&mut self.receive_buffer);
        let elapsed = self.session_origin.elapsed();
        let (len, peer) = received?;
        let measured = timestamp_from_elapsed(elapsed)?;
        let local_receive = explicit_receive.unwrap_or(measured);
        after_read(local_receive);
        if !data_peer_matches(peer, self.expected_peer) {
            return Err(TransportError::WrongPeer {
                found: peer,
                expected: self.expected_peer,
            });
        }
        if len > self.max_datagram_bytes {
            return Err(TransportError::Decode(
                "datagram exceeds configured bound".to_owned(),
            ));
        }
        let frame = self
            .decoder
            .parse_frame(&self.receive_buffer[..len])
            .map_err(|e| TransportError::Decode(e.to_string()))?;
        if !frame.timing.timestamp.is_finite() {
            return Err(TransportError::Decode(
                "NatNet software timestamp is non-finite".to_owned(),
            ));
        }
        if frame.frame_number < 0 {
            return Err(TransportError::Decode(
                "NatNet frame number is negative".to_owned(),
            ));
        }
        validate_frame_identity(&frame)?;
        self.estimator.set_evidence(natnet_stamp_evidence(
            &frame,
            self.identity.high_res_clock_frequency,
        ));
        self.estimator.observe_natnet(
            &frame,
            local_receive,
            self.identity.high_res_clock_frequency,
        );
        let report = self.estimator.report();
        let corrected = if report.is_estimated() {
            let delivered = if report.is_estimated() && report.tier == ClockTier::SourceClock {
                natnet_delay_sample(
                    &frame,
                    local_receive,
                    self.identity.high_res_clock_frequency,
                )
                .map_or(local_receive.as_secs_f64(), |sample| {
                    sample.source_stamp_secs
                })
            } else {
                local_receive.as_secs_f64()
            };
            report
                .try_session_stamp(delivered)
                .map_err(|e| TransportError::Clock(e.to_string()))?
        } else {
            // Every unestimated identity fallback already has a valid integer
            // session stamp, including a source-clock fit refused for an
            // unrepresentable mapping. Keep it on the integer timeline instead
            // of rounding through f64; the checked source-clock boundary
            // remains strict for genuine source inputs.
            local_receive
        };
        let observation = self
            .decoder
            .decode_parsed_frame(&frame, corrected)
            .map_err(|e| TransportError::Decode(e.to_string()))?;
        let markers = self
            .decoder
            .decode_markers_parsed_frame(&frame, corrected)
            .map_err(|e| TransportError::Decode(e.to_string()))?;
        self.received_frames = self.received_frames.saturating_add(1);
        let clock_state = (report.tier, report.is_estimated());
        let changed = self
            .previous_clock_state
            .is_none_or(|previous| previous != clock_state);
        let epoch = self.received_frames == 1
            || self.received_frames.is_multiple_of(self.clock_epoch_frames)
            || changed;
        self.previous_clock_state = Some(clock_state);
        Ok(DecodedNatNetFrame {
            frame,
            observation,
            markers,
            clock_event: epoch.then(|| report.session_event()),
            clock_report: report,
            peer,
        })
    }

    /// Configured receive timeout, exposed for process diagnostics.
    #[must_use]
    pub const fn timeout(&self) -> StdDuration {
        self.timeout
    }
}

fn timestamp_from_elapsed(elapsed: StdDuration) -> Result<Timestamp, TransportError> {
    let secs = i64::try_from(elapsed.as_secs())
        .map_err(|_| TransportError::Clock("elapsed seconds overflow i64".to_owned()))?;
    let whole = secs
        .checked_mul(1_000_000_000)
        .ok_or_else(|| TransportError::Clock("elapsed nanoseconds overflow".to_owned()))?;
    let nanos = i64::from(elapsed.subsec_nanos());
    let total = whole
        .checked_add(nanos)
        .ok_or_else(|| TransportError::Clock("elapsed nanoseconds overflow".to_owned()))?;
    Ok(Timestamp::from_nanos(total))
}

fn validate_server_info(
    config: &NatNetTransportConfig,
    info: &ServerInfo,
) -> Result<(), TransportError> {
    if info.connection.data_port != config.data_port {
        return Err(TransportError::DeliveryMismatch(format!(
            "SERVERINFO data port {} differs from configured {}",
            info.connection.data_port, config.data_port
        )));
    }
    match config.delivery {
        DeliveryMode::Multicast => {
            if !info.connection.multicast {
                return Err(TransportError::DeliveryMismatch(
                    "deployment requires multicast but server advertises unicast".to_owned(),
                ));
            }
            if config.multicast_group != Some(info.multicast_group()) {
                return Err(TransportError::DeliveryMismatch(format!(
                    "configured multicast group {:?} differs from SERVERINFO {}",
                    config.multicast_group,
                    info.multicast_group()
                )));
            }
        }
        DeliveryMode::Unicast if info.connection.multicast => {
            return Err(TransportError::DeliveryMismatch(
                "deployment requires unicast but server advertises multicast".to_owned(),
            ));
        }
        DeliveryMode::Unicast => {}
    }
    Ok(())
}

fn resolve_identity(modeldef: &ModelDef, body_name: &str) -> Result<u32, TransportError> {
    let mut ids = BTreeSet::new();
    let mut matches = Vec::new();
    for (name, id) in modeldef.rigid_bodies() {
        if id < 0 {
            return Err(TransportError::Identity(format!(
                "rigid body `{name}` has negative streaming id {id}"
            )));
        }
        if !ids.insert(id) {
            return Err(TransportError::Identity(format!(
                "duplicate streaming id {id}"
            )));
        }
        if name == body_name {
            matches.push(id);
        }
    }
    if matches.len() != 1 {
        return Err(TransportError::BodyAmbiguity {
            name: body_name.to_owned(),
            matches: matches.len(),
        });
    }
    u32::try_from(matches[0])
        .map_err(|_| TransportError::Identity("body id overflows u32".to_owned()))
}

fn validate_frame_identity(frame: &FrameOfData) -> Result<(), TransportError> {
    if frame.frame_number < 0 {
        return Err(TransportError::Decode(
            "NatNet frame number is negative".to_owned(),
        ));
    }
    let mut ids = BTreeSet::new();
    for body in &frame.rigid_bodies {
        if body.id < 0 {
            return Err(TransportError::Identity(format!(
                "frame rigid body has negative streaming id {}",
                body.id
            )));
        }
        if !ids.insert(body.id) {
            return Err(TransportError::Identity(format!(
                "frame contains duplicate streaming id {}",
                body.id
            )));
        }
    }
    Ok(())
}

fn data_peer_matches(found: SocketAddr, expected: SocketAddrV4) -> bool {
    found == SocketAddr::V4(expected)
}

#[cfg(test)]
mod tests {
    use std::net::UdpSocket;

    use super::*;
    use natnet::{DataSet, ModelDef, RigidBodyDef, SyntheticServer, Version};

    fn model(ids: &[(i32, &str)]) -> ModelDef {
        ModelDef {
            datasets: ids
                .iter()
                .map(|(id, name)| {
                    DataSet::RigidBody(RigidBodyDef {
                        name: (*name).to_owned(),
                        id: *id,
                        parent_id: -1,
                        offset: [0.0; 3],
                        tail: vec![0, 0, 0, 0],
                    })
                })
                .collect(),
        }
    }

    #[test]
    fn identity_resolution_rejects_negative_and_duplicate_wire_ids() {
        let negative = resolve_identity(&model(&[(-1, "body")]), "body")
            .expect_err("negative wire id must refuse");
        assert!(negative.to_string().contains("negative"));
        let duplicate = resolve_identity(&model(&[(7, "a"), (7, "b")]), "a")
            .expect_err("duplicate wire id must refuse");
        assert!(duplicate.to_string().contains("duplicate"));
    }

    #[test]
    fn identity_resolution_requires_exactly_one_name_match() {
        let absent =
            resolve_identity(&model(&[(7, "a")]), "missing").expect_err("absent body must refuse");
        assert!(absent.to_string().contains("resolved 0 times"));
        let ambiguous = resolve_identity(&model(&[(7, "a"), (8, "a")]), "a")
            .expect_err("ambiguous body must refuse");
        assert!(ambiguous.to_string().contains("resolved 2 times"));
    }

    fn valid_config() -> NatNetTransportConfig {
        NatNetTransportConfig {
            interface: Ipv4Addr::new(127, 0, 0, 1),
            server: Ipv4Addr::new(127, 0, 0, 2),
            command_port: 1510,
            data_port: 1511,
            delivery: DeliveryMode::Unicast,
            multicast_group: None,
            timeout: StdDuration::from_millis(100),
            max_datagram_bytes: MIN_DATA_BUFFER,
            clock_epoch_frames: 1,
            sync_sigma_secs: 0.001,
            latency_bound_secs: 0.010,
            clock_window: 8,
            nominal_rate_hz: 120.0,
        }
    }

    fn test_session() -> (NatNetSession, UdpSocket, SocketAddr, UdpSocket) {
        test_session_with_frequency(0)
    }

    fn test_session_with_frequency(
        high_res_clock_frequency: u64,
    ) -> (NatNetSession, UdpSocket, SocketAddr, UdpSocket) {
        test_session_with_frequency_and_epoch(high_res_clock_frequency, 1)
    }

    fn test_session_with_frequency_and_epoch(
        high_res_clock_frequency: u64,
        clock_epoch_frames: usize,
    ) -> (NatNetSession, UdpSocket, SocketAddr, UdpSocket) {
        let receiver =
            UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)).expect("receiver bind");
        let receiver_probe = receiver.try_clone().expect("receiver probe");
        let receiver_addr = receiver.local_addr().expect("receiver address");
        let sender =
            UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)).expect("sender bind");
        let peer = sender.local_addr().expect("sender address");
        let peer_v4 = match peer {
            SocketAddr::V4(address) => address,
            SocketAddr::V6(_) => panic!("localhost test socket must be IPv4"),
        };
        let source = SourceId::new(1);
        let declaration = ClockDeclaration::new(1e-6, 50e-3).expect("declaration");
        let estimator = ClockEstimator::new(
            source,
            StampEvidence {
                hardware_sync: false,
                source_clock_period_secs: (high_res_clock_frequency > 0)
                    .then(|| 1.0 / high_res_clock_frequency as f64),
            },
            declaration,
        );
        let session = NatNetSession {
            data: DataClient::from_socket(receiver),
            decoder: NatNetDecoder::new(source, Version::V4_1),
            estimator,
            source,
            identity: NatNetIdentity {
                application_name: "test".to_owned(),
                server_version: "1.0.0.0".to_owned(),
                protocol_version: "4.1.0.0".to_owned(),
                high_res_clock_frequency,
                server: peer_v4,
                modeldef_digest: [0; 32],
                body_name: "body".to_owned(),
                body_id: 7,
            },
            expected_peer: peer_v4,
            session_origin: Instant::now(),
            receive_buffer: vec![0; MIN_DATA_BUFFER],
            timeout: StdDuration::from_millis(100),
            max_datagram_bytes: MIN_DATA_BUFFER,
            clock_epoch_frames,
            received_frames: 0,
            previous_clock_state: None,
        };
        (session, sender, receiver_addr, receiver_probe)
    }

    #[test]
    fn endpoint_validation_rejects_unspecified_multicast_and_port_aliases() {
        let mut config = valid_config();
        config.interface = Ipv4Addr::UNSPECIFIED;
        assert!(config.validate().is_err());
        config = valid_config();
        config.server = Ipv4Addr::new(224, 0, 0, 1);
        assert!(config.validate().is_err());
        config = valid_config();
        config.command_port = config.data_port;
        assert!(config.validate().is_err());
    }

    #[test]
    fn frame_controls_reject_wrong_peer_negative_and_duplicate_ids() {
        let expected = SocketAddrV4::new(Ipv4Addr::new(127, 0, 0, 2), 1511);
        assert!(data_peer_matches(SocketAddr::V4(expected), expected));
        assert!(!data_peer_matches(
            SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(127, 0, 0, 3), 1511)),
            expected
        ));

        let source = SyntheticServer::new(Version::V4_1, 1_000_000);
        let bytes = source
            .datagram(
                1,
                0.01,
                &[natnet::PlannedBody::tracked(
                    7,
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                )],
            )
            .expect("synthetic frame");
        let decoder = NatNetDecoder::new(SourceId::new(1), Version::V4_1);
        let mut frame = decoder.parse_frame(&bytes).expect("valid frame");
        validate_frame_identity(&frame).expect("valid identity");
        frame.frame_number = -1;
        assert!(
            validate_frame_identity(&frame)
                .expect_err("negative frame id")
                .to_string()
                .contains("frame number")
        );
        frame.frame_number = 1;
        let duplicate = frame.rigid_bodies[0];
        frame.rigid_bodies.push(duplicate);
        assert!(
            validate_frame_identity(&frame)
                .expect_err("duplicate body id")
                .to_string()
                .contains("duplicate")
        );
        frame.rigid_bodies.truncate(1);
        frame.rigid_bodies[0].id = -1;
        assert!(
            validate_frame_identity(&frame)
                .expect_err("negative body id")
                .to_string()
                .contains("negative")
        );
    }

    #[test]
    fn malformed_frame_is_refused_without_a_default() {
        let decoder = NatNetDecoder::new(SourceId::new(1), Version::V4_1);
        let error = decoder
            .parse_frame(&[0x07, 0x00, 0x00])
            .expect_err("truncated datagram");
        assert!(error.to_string().contains("decode") || error.to_string().contains("truncated"));
    }

    #[test]
    fn measured_receive_stamp_is_monotonic_and_not_nominal_sequence() {
        let (mut session, sender, receiver_addr, _probe) = test_session();
        let source = SyntheticServer::new(Version::V4_1, 0);
        let first_wire = source
            .datagram(
                1,
                0.01,
                &[natnet::PlannedBody::tracked(
                    7,
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                )],
            )
            .expect("first frame");
        sender
            .send_to(&first_wire, receiver_addr)
            .expect("first send");
        let mut first_read = None;
        let first = session
            .recv_with_callback(None, |stamp| first_read = Some(stamp))
            .expect("first receive");
        let second_wire = source
            .datagram(
                2,
                0.02,
                &[natnet::PlannedBody::tracked(
                    7,
                    [0.01, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                )],
            )
            .expect("second frame");
        sender
            .send_to(&second_wire, receiver_addr)
            .expect("second send");
        let mut second_read = None;
        let second = session
            .recv_with_callback(None, |stamp| second_read = Some(stamp))
            .expect("second receive");
        let first_stamp = first_read.expect("first callback");
        let second_stamp = second_read.expect("second callback");
        assert!(first_stamp > Timestamp::ORIGIN);
        assert!(second_stamp > first_stamp);
        assert_eq!(first.observation.stamp, first_stamp);
        assert_eq!(second.observation.stamp, second_stamp);
        assert_eq!(first.clock_report.tier, ClockTier::ArrivalOnly);
    }

    #[test]
    fn read_callback_sees_a_consumed_datagram() {
        let (mut session, sender, receiver_addr, probe) = test_session();
        let source = SyntheticServer::new(Version::V4_1, 0);
        let wire = source
            .datagram(
                1,
                0.01,
                &[natnet::PlannedBody::tracked(
                    7,
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                )],
            )
            .expect("synthetic frame");
        sender.send_to(&wire, receiver_addr).expect("send");
        let mut consumed = false;
        session
            .recv_with_callback(None, |_| {
                probe.set_nonblocking(true).expect("nonblocking probe");
                let mut byte = [0_u8; 1];
                consumed = matches!(
                    probe.peek(&mut byte),
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock
                );
            })
            .expect("receive");
        assert!(consumed, "callback must run after the UDP read");
    }

    #[test]
    fn injected_receive_stamp_is_used_exactly() {
        let (mut session, sender, receiver_addr, _probe) = test_session();
        let source = SyntheticServer::new(Version::V4_1, 0);
        let wire = source
            .datagram(
                1,
                0.01,
                &[natnet::PlannedBody::tracked(
                    7,
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                )],
            )
            .expect("synthetic frame");
        sender.send_to(&wire, receiver_addr).expect("send");
        let injected = Timestamp::from_nanos(123_456_789);
        let decoded = session.recv_at(injected).expect("injected receive");
        assert_eq!(decoded.observation.stamp, injected);
    }

    #[test]
    fn arrival_only_recv_at_retains_exact_integer_timestamps() {
        let (mut session, sender, receiver_addr, _probe) = test_session();
        let source = SyntheticServer::new(Version::V4_1, 0);
        let body = [natnet::PlannedBody::tracked(
            7,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        )];
        let expected = [
            123_456_789_i64,
            9_007_199_254_740_993,
            -9_007_199_254_740_993,
            i64::MIN,
            i64::MAX,
        ];
        let mut failures = Vec::new();
        for (index, nanos) in expected.into_iter().enumerate() {
            let wire = source
                .datagram(index as i32 + 1, 0.01, &body)
                .expect("synthetic frame");
            sender.send_to(&wire, receiver_addr).expect("send");
            match session.recv_at(Timestamp::from_nanos(nanos)) {
                Ok(decoded) if decoded.observation.stamp == Timestamp::from_nanos(nanos) => {}
                Ok(decoded) => failures.push(format!(
                    "input {nanos} became {}",
                    decoded.observation.stamp.as_nanos()
                )),
                Err(error) => failures.push(format!("input {nanos} refused: {error}")),
            }
        }
        assert!(
            failures.is_empty(),
            "arrival-only integer failures: {failures:?}"
        );
    }

    #[test]
    fn unestimated_source_clock_recv_at_retains_exact_integer_timestamps() {
        let (mut session, sender, receiver_addr, _probe) = test_session_with_frequency(1_000);
        let source = SyntheticServer::new(Version::V4_1, 1_000);
        let body = [natnet::PlannedBody::tracked(
            7,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        )];
        let expected = [
            123_456_789_i64,
            9_007_199_254_740_993,
            -9_007_199_254_740_993,
            i64::MIN,
            i64::MAX,
        ];
        for (index, nanos) in expected.into_iter().enumerate() {
            let wire = source
                .datagram(index as i32 + 1, index as f64, &body)
                .expect("synthetic frame");
            sender.send_to(&wire, receiver_addr).expect("send");
            let expected = Timestamp::from_nanos(nanos);
            let decoded = session.recv_at(expected).expect("receive");
            assert!(!decoded.clock_report.is_estimated());
            assert_eq!(decoded.observation.stamp, expected);
            let auga_core::Payload::Poses(samples) = &decoded.observation.payload else {
                panic!("synthetic frame must carry poses");
            };
            assert_eq!(samples[0].stamp, expected);
        }
    }

    #[test]
    fn fitted_mapping_rejection_retains_all_integer_arrivals() {
        // Seven large, ordered source epochs make the fitted intercept about
        // -9_999_999_999 s, outside the signed nanosecond session domain. The
        // final source epoch repeats the first, so each target below reaches
        // the fitted refusal rather than merely an insufficient window.
        let frequency = 1_000_u64;
        let source_secs = [
            10_000_000_000.0,
            10_000_000_001.0,
            10_000_000_002.0,
            10_000_000_003.0,
            10_000_000_004.0,
            10_000_000_005.0,
            10_000_000_006.0,
            10_000_000_000.0,
        ];
        let seed_local_nanos = [
            1_000_000_000_i64,
            2_000_000_000,
            3_000_000_000,
            4_000_000_000,
            5_000_000_000,
            6_000_000_000,
            7_000_000_000,
        ];
        let targets = [
            123_456_789_i64,
            9_007_199_254_740_993,
            -9_007_199_254_740_993,
            i64::MIN,
            i64::MAX,
        ];
        let body = [natnet::PlannedBody::tracked(
            7,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        )];
        let last_index = source_secs.len() - 1;

        for target in targets {
            let (mut session, sender, receiver_addr, _probe) =
                test_session_with_frequency_and_epoch(frequency, 32);
            let source = SyntheticServer::new(Version::V4_1, frequency);
            for (index, source_secs) in source_secs.into_iter().enumerate() {
                let local_nanos = if index == seed_local_nanos.len() {
                    target
                } else {
                    seed_local_nanos[index]
                };
                let wire = source
                    .datagram(index as i32 + 1, source_secs, &body)
                    .expect("synthetic frame");
                sender.send_to(&wire, receiver_addr).expect("send");
                let expected = Timestamp::from_nanos(local_nanos);
                let decoded = session.recv_at(expected).expect("receive");
                if index != last_index {
                    continue;
                }
                assert_eq!(decoded.clock_report.tier, ClockTier::SourceClock);
                assert_eq!(
                    decoded.clock_report.unestimable(),
                    Some(crate::clock::Unestimable::MappingOutOfRange),
                    "target {target} must reach a fitted refusal"
                );
                assert_eq!(decoded.clock_report.estimated_offset(), None);
                assert_eq!(decoded.clock_report.model.offset, auga_core::Duration::ZERO);
                assert_eq!(decoded.clock_report.model.drift_ppm, 0.0);
                assert_eq!(decoded.observation.stamp, expected);
                assert_eq!(decoded.markers.stamp, expected);
                let auga_core::Payload::Poses(samples) = &decoded.observation.payload else {
                    panic!("synthetic frame must carry poses");
                };
                assert_eq!(samples.len(), 1);
                assert_eq!(samples[0].stamp, expected);
            }
        }
    }

    #[test]
    fn software_epoch_does_not_change_camera_clock_mapping() {
        let frequency = 1_000_u64;
        let source_a = SyntheticServer::new(Version::V4_1, frequency).with_clock_offset_secs(10.0);
        let source_b =
            SyntheticServer::new(Version::V4_1, frequency).with_clock_offset_secs(1_010.0);
        let (mut first, sender_a, receiver_a, _probe_a) = test_session_with_frequency(frequency);
        let (mut second, sender_b, receiver_b, _probe_b) = test_session_with_frequency(frequency);
        let body = [natnet::PlannedBody::tracked(
            7,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        )];
        let mut outputs_a = Vec::new();
        let mut outputs_b = Vec::new();
        for (index, source_time) in (0..8).map(|i| (i, i as f64)) {
            let wire_a = source_a
                .datagram(index + 1, source_time, &body)
                .expect("source A frame");
            let wire_b = source_b
                .datagram(index + 1, source_time, &body)
                .expect("source B frame");
            sender_a.send_to(&wire_a, receiver_a).expect("send A");
            sender_b.send_to(&wire_b, receiver_b).expect("send B");
            let local = Timestamp::from_nanos(20_000_000_000 + index as i64 * 1_001_000_000);
            outputs_a.push(first.recv_at(local).expect("receive A").observation.stamp);
            outputs_b.push(second.recv_at(local).expect("receive B").observation.stamp);
        }
        assert_eq!(outputs_a, outputs_b);
        assert!(outputs_a.iter().any(|stamp| *stamp > Timestamp::ORIGIN));
    }

    #[test]
    fn clock_snapshots_capture_state_changes_off_cadence() {
        let frequency = 1_000_000_u64;
        let (mut session, sender, receiver_addr, _probe) =
            test_session_with_frequency_and_epoch(frequency, 32);
        let source = SyntheticServer::new(Version::V4_1, frequency);
        let body = [natnet::PlannedBody::tracked(
            7,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        )];
        let mut events = Vec::new();
        let mut reports = Vec::new();
        for index in 0..8_i32 {
            let wire = source
                .datagram(index + 1, index as f64, &body)
                .expect("synthetic frame");
            sender.send_to(&wire, receiver_addr).expect("send");
            let decoded = session
                .recv_at(Timestamp::from_nanos(
                    20_000_000_000 + i64::from(index) * 1_001_000_000,
                ))
                .expect("receive");
            events.push(decoded.clock_event.is_some());
            reports.push((
                decoded.clock_report.tier,
                decoded.clock_report.is_estimated(),
            ));
        }

        // The model cadence is 32 frames, but the initial report and the
        // first fitted report must still be emitted at frames 1 and 8.
        assert_eq!(
            events,
            vec![true, false, false, false, false, false, false, true]
        );
        assert!(
            reports[..7]
                .iter()
                .all(|(tier, estimated)| *tier == ClockTier::SourceClock && !estimated)
        );
        assert_eq!(
            reports[7],
            (ClockTier::SourceClock, true),
            "the fitted transition must force an off-cadence snapshot"
        );
    }

    #[test]
    fn clock_snapshots_capture_fallback_and_recovery_off_cadence() {
        let frequency = 1_u64;
        let (mut session, sender, receiver_addr, _probe) =
            test_session_with_frequency_and_epoch(frequency, 32);
        session.estimator = session.estimator.clone().with_window(8).expect("window");
        let source = SyntheticServer::new(Version::V4_1, frequency);
        let body = [natnet::PlannedBody::tracked(
            7,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        )];
        let valid_source = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let valid_local = [
            20_000_000_000_i64,
            21_000_000_000,
            22_000_000_000,
            23_000_000_000,
            24_000_000_000,
            25_000_000_000,
            26_000_000_000,
            27_125_000_000,
        ];
        let bad_source = [1.0];
        let bad_local = [i64::MIN + 1];
        let recovery_source = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let recovery_local = [
            40_000_000_000_i64,
            41_000_000_000,
            42_000_000_000,
            43_000_000_000,
            44_000_000_000,
            45_000_000_000,
            46_000_000_000,
            47_125_000_000,
        ];
        let expected_event8_stamp =
            Timestamp::from_nanos((valid_source[7] as i64 + 20_i64) * 1_000_000_000);
        let expected_event17_stamp =
            Timestamp::from_nanos((recovery_source[7] as i64 + 40_i64) * 1_000_000_000);
        let mut states = Vec::new();
        let mut event_frames = Vec::new();
        let mut event_updates = Vec::new();
        let mut event_models = Vec::new();
        let mut event_stamps = Vec::new();
        let mut receive = |session: &mut NatNetSession,
                           index: usize,
                           source_secs: f64,
                           local_nanos: i64,
                           expected_stamp: Timestamp| {
            let wire = source
                .datagram(index as i32 + 1, source_secs, &body)
                .expect("synthetic frame");
            sender.send_to(&wire, receiver_addr).expect("send");
            let local_receive = Timestamp::from_nanos(local_nanos);
            let decoded = session.recv_at(local_receive).expect("receive");
            assert_eq!(
                decoded.observation.stamp, expected_stamp,
                "frame {index}: source={source_secs} local={local_nanos}"
            );
            assert_eq!(
                decoded.markers.stamp, expected_stamp,
                "frame {index}: marker source={source_secs} local={local_nanos}"
            );
            let auga_core::Payload::Poses(samples) = &decoded.observation.payload else {
                panic!("synthetic frame must carry poses");
            };
            assert_eq!(samples.len(), 1);
            assert_eq!(
                samples[0].stamp, expected_stamp,
                "frame {index}: sample source={source_secs} local={local_nanos}"
            );
            if let Some(SessionEvent::Clock { source, model }) = &decoded.clock_event {
                assert_eq!(*source, SourceId::new(1));
                event_frames.push(index + 1);
                event_updates.push((index + 1, model.updated));
                event_models.push((index + 1, *model));
                event_stamps.push((
                    index + 1,
                    decoded.observation.stamp,
                    samples[0].stamp,
                    decoded.markers.stamp,
                ));
            }
            states.push((
                index + 1,
                decoded.clock_report.tier,
                decoded.clock_report.unestimable(),
                decoded.clock_report.estimated_offset(),
                decoded.clock_report.model.offset,
                decoded.clock_report.model.drift_ppm,
                decoded.clock_report.stamp_std_dev,
                decoded.clock_report.model.confidence,
                decoded.clock_report.model.updated,
            ));
            decoded
        };

        for (index, (&source_secs, &local_nanos)) in
            valid_source.iter().zip(&valid_local).enumerate()
        {
            let expected_stamp = if index == valid_source.len() - 1 {
                expected_event8_stamp
            } else {
                Timestamp::from_nanos(local_nanos)
            };
            receive(
                &mut session,
                index,
                source_secs,
                local_nanos,
                expected_stamp,
            );
        }
        for (offset, (&source_secs, &local_nanos)) in bad_source.iter().zip(&bad_local).enumerate()
        {
            receive(
                &mut session,
                valid_source.len() + offset,
                source_secs,
                local_nanos,
                Timestamp::from_nanos(local_nanos),
            );
        }
        for (offset, (&source_secs, &local_nanos)) in
            recovery_source.iter().zip(&recovery_local).enumerate()
        {
            receive(
                &mut session,
                valid_source.len() + bad_source.len() + offset,
                source_secs,
                local_nanos,
                if offset == recovery_source.len() - 1 {
                    expected_event17_stamp
                } else {
                    Timestamp::from_nanos(local_nanos)
                },
            );
        }

        let arrival_sigma = 0.05 / 3.0_f64.sqrt();
        let fitted_sigma = (1.0 / 12.0 + 0.05_f64.powi(2) / 3.0).sqrt();
        let expected_confidence = |sigma: f64| 0.005 / (0.005 + sigma);
        let arrival_confidence = expected_confidence(arrival_sigma);
        let fitted_confidence = expected_confidence(fitted_sigma);

        // These are independent expectations from the deterministic input,
        // not values copied from the report or event under test.
        assert_eq!(event_frames, vec![1, 8, 9, 17]);
        assert_eq!(
            event_updates,
            vec![
                (1, Timestamp::from_nanos(valid_local[0])),
                (8, Timestamp::from_nanos(valid_local[7])),
                (9, Timestamp::from_nanos(bad_local[0])),
                (17, Timestamp::from_nanos(recovery_local[7])),
            ]
        );
        assert_eq!(
            event_stamps,
            vec![
                (
                    1,
                    Timestamp::from_nanos(valid_local[0]),
                    Timestamp::from_nanos(valid_local[0]),
                    Timestamp::from_nanos(valid_local[0]),
                ),
                (
                    8,
                    expected_event8_stamp,
                    expected_event8_stamp,
                    expected_event8_stamp,
                ),
                (
                    9,
                    Timestamp::from_nanos(bad_local[0]),
                    Timestamp::from_nanos(bad_local[0]),
                    Timestamp::from_nanos(bad_local[0]),
                ),
                (
                    17,
                    expected_event17_stamp,
                    expected_event17_stamp,
                    expected_event17_stamp,
                ),
            ]
        );

        let expected_events: [(usize, auga_core::Duration, f64, f64, f64, Timestamp); 4] = [
            (
                1,
                auga_core::Duration::ZERO,
                0.0,
                arrival_sigma,
                arrival_confidence,
                Timestamp::from_nanos(valid_local[0]),
            ),
            (
                8,
                auga_core::Duration::from_secs(20),
                0.0,
                fitted_sigma,
                fitted_confidence,
                Timestamp::from_nanos(valid_local[7]),
            ),
            (
                9,
                auga_core::Duration::ZERO,
                0.0,
                arrival_sigma,
                arrival_confidence,
                Timestamp::from_nanos(bad_local[0]),
            ),
            (
                17,
                auga_core::Duration::from_secs(40),
                0.0,
                fitted_sigma,
                fitted_confidence,
                Timestamp::from_nanos(recovery_local[7]),
            ),
        ];
        assert_eq!(event_models.len(), expected_events.len());
        for ((actual_frame, actual), expected) in event_models.iter().zip(expected_events) {
            assert_eq!(*actual_frame, expected.0);
            assert_eq!(actual.offset, expected.1);
            assert_eq!(actual.drift_ppm.to_bits(), expected.2.to_bits());
            assert!((actual.confidence.get() - expected.4).abs() < 1e-15);
            assert_eq!(actual.updated, expected.5);
            let state = states
                .iter()
                .find(|state| state.0 == expected.0)
                .expect("event has matching report state");
            assert_eq!(state.1, ClockTier::SourceClock);
            assert_eq!(
                state.3,
                match expected.0 {
                    1 | 9 => None,
                    8 | 17 => Some(expected.1),
                    _ => unreachable!(),
                }
            );
            assert!((state.6.get() - expected.3).abs() < 1e-15);
            assert!((state.7.get() - expected.4).abs() < 1e-15);
            assert_eq!(state.8, expected.5);
        }

        for state in &states {
            assert_eq!(state.1, ClockTier::SourceClock);
            match state.0 {
                1..=7 => {
                    assert_eq!(
                        state.2,
                        Some(crate::clock::Unestimable::InsufficientSamples {
                            have: state.0,
                            need: 8,
                        })
                    );
                    assert_eq!(state.3, None);
                    assert_eq!(state.4, auga_core::Duration::ZERO);
                    assert_eq!(state.5, 0.0);
                    assert!((state.6.get() - arrival_sigma).abs() < 1e-15);
                    assert!((state.7.get() - arrival_confidence).abs() < 1e-15);
                }
                8 => {
                    assert_eq!(state.2, None);
                    assert_eq!(state.3, Some(auga_core::Duration::from_secs(20)));
                    assert_eq!(state.4, auga_core::Duration::from_secs(20));
                    assert_eq!(state.5, 0.0);
                    assert!((state.6.get() - fitted_sigma).abs() < 1e-15);
                    assert!((state.7.get() - fitted_confidence).abs() < 1e-15);
                }
                9..=16 => {
                    assert_eq!(state.2, Some(crate::clock::Unestimable::MappingOutOfRange));
                    assert_eq!(state.3, None);
                    assert_eq!(state.4, auga_core::Duration::ZERO);
                    assert_eq!(state.5, 0.0);
                    assert!((state.6.get() - arrival_sigma).abs() < 1e-15);
                    assert!((state.7.get() - arrival_confidence).abs() < 1e-15);
                }
                17 => {
                    assert_eq!(state.2, None);
                    assert_eq!(state.3, Some(auga_core::Duration::from_secs(40)));
                    assert_eq!(state.4, auga_core::Duration::from_secs(40));
                    assert_eq!(state.5, 0.0);
                    assert!((state.6.get() - fitted_sigma).abs() < 1e-15);
                    assert!((state.7.get() - fitted_confidence).abs() < 1e-15);
                }
                _ => unreachable!("unexpected deterministic frame {}", state.0),
            }
        }
    }

    #[test]
    fn post_read_callback_runs_before_malformed_parse_refusal() {
        let (mut session, sender, receiver_addr, _probe) = test_session();
        sender
            .send_to(&[0x07, 0x00, 0x00], receiver_addr)
            .expect("malformed send");
        let mut callback_stamp = None;
        let error = session
            .recv_with_callback(None, |stamp| callback_stamp = Some(stamp))
            .expect_err("malformed frame must refuse");
        assert!(callback_stamp.is_some(), "read callback must precede parse");
        assert!(error.to_string().contains("decode") || error.to_string().contains("truncated"));
    }
}
