//! Bounded, receive-only NatNet transport. It owns protocol sockets, uses
//! `CONNECT` and read-only `MODELDEF` requests, and exposes no camera controls.

use std::collections::BTreeSet;
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4};
use std::time::Duration as StdDuration;

use auga_core::{Observation, SessionEvent, SourceId, Timestamp};
use natnet::command::request_modeldef;
use natnet::net::{CommandClient, DataClient, MIN_DATA_BUFFER};
use natnet::{FrameOfData, ModelDef, ServerInfo};

use crate::clock::{ClockDeclaration, ClockEstimator, ClockTier, SourceClockReport, StampEvidence};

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
    /// Declared source rate used by the deterministic receive-clock seam when
    /// the caller does not supply an external session timestamp.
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
    /// Server endpoint used for command and data traffic.
    pub server: SocketAddrV4,
    /// BLAKE3 digest of the parsed MODELDEF datagram.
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
    receive_clock: ReceiveClock,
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
            receive_clock: ReceiveClock::new(config.nominal_rate_hz),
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
    /// adapter. The default [`Self::recv`] path uses the bounded deterministic
    /// receive clock below, so core/fusion never reads a wall clock and tests
    /// can supply exact delivery times without sleeping.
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
        let (len, peer) = self.data.recv(&mut self.receive_buffer)?;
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
        let local_receive = explicit_receive.unwrap_or_else(|| self.receive_clock.next());
        self.estimator.observe_natnet(
            &frame,
            local_receive,
            self.identity.high_res_clock_frequency,
        );
        let report = self.estimator.report();
        let delivered = if report.estimated_offset().is_some() {
            frame.timing.timestamp
        } else {
            local_receive.as_secs_f64()
        };
        let corrected = report.session_stamp(delivered);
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

#[derive(Debug)]
enum ReceiveClock {
    /// Deterministic receive timeline used when no platform clock is injected.
    Sequence { period_nanos: i64, next_nanos: i64 },
}

impl ReceiveClock {
    fn new(nominal_rate_hz: f64) -> Self {
        let period_nanos = (1.0e9 / nominal_rate_hz)
            .round()
            .clamp(1.0, i64::MAX as f64) as i64;
        Self::Sequence {
            period_nanos,
            next_nanos: 0,
        }
    }

    fn next(&mut self) -> Timestamp {
        match self {
            Self::Sequence {
                period_nanos,
                next_nanos,
            } => {
                let stamp = Timestamp::from_nanos(*next_nanos);
                *next_nanos = next_nanos.saturating_add(*period_nanos);
                stamp
            }
        }
    }
}

#[cfg(test)]
mod tests {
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
}
