//! Bounded, receive-only NatNet transport. It owns protocol sockets, uses
//! `CONNECT` and read-only `MODELDEF` requests, and exposes no camera controls.

use std::collections::BTreeSet;
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4};
use std::time::{Duration as StdDuration, Instant};

use auga_core::{Observation, SessionEvent, SourceId, Timestamp};
use natnet::command::request_modeldef;
#[cfg(test)]
use natnet::net::MIN_DATA_BUFFER;
use natnet::net::{CommandClient, DataClient, MAX_IPV4_UDP_PAYLOAD};
use natnet::{
    FrameOfData, MessageHeader, ModelDef, NAT_FRAMEOFDATA, NAT_MESSAGESTRING, NAT_SERVERINFO,
    ParsePolicy, ServerInfo,
};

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
        if !(1..=MAX_IPV4_UDP_PAYLOAD).contains(&self.max_datagram_bytes) {
            return Err(TransportError::InvalidConfig(
                "max_datagram_bytes must be between 1 and the maximum IPv4 UDP payload",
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
/// frame. Corrected observation stamps are receive-equivalent (see
/// [`NatNetSession::session_time`]): near the acquisition instant plus an
/// unknown minimum transport latency, capped at the receive stamp. The frame
/// remains available for diagnostics and
/// tests; no consumer needs to parse its bytes again.
#[derive(Debug)]
pub struct DecodedNatNetFrame {
    /// The one strict parse of the accepted datagram.
    pub frame: FrameOfData,
    /// Clock-corrected pose observation.
    pub observation: Observation,
    /// Negative rigid-body streaming IDs dropped from the pose observation.
    pub dropped_body_ids: usize,
    /// Tracked rigid bodies omitted for non-finite translations.
    pub dropped_non_finite_translations: usize,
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
    /// No accepted frame arrived within the configured receive deadline.
    #[error(
        "NatNet receive timeout after {timeout_ms} ms; skipped {skipped} datagrams without a usable frame"
    )]
    Timeout {
        /// Configured timeout, rounded down to whole milliseconds.
        timeout_ms: u128,
        /// Datagrams skipped in this receive call before timing out:
        /// mid-session SERVERINFO, message strings and datagrams from an
        /// unexpected peer or over the configured size bound.
        skipped: u64,
    },
    /// The server's advertised delivery settings contradict deployment.
    #[error("NatNet SERVERINFO delivery mismatch: {0}")]
    DeliveryMismatch(String),
    /// A mid-session SERVERINFO changed the negotiated protocol version or
    /// clock frequency, which fix the frame layout and timestamp conversion.
    #[error("NatNet SERVERINFO changed during the session: {0}")]
    ServerInfoChanged(String),
    /// The session was invalidated by a mid-session SERVERINFO change and
    /// must be rebuilt with a fresh CONNECT/MODELDEF negotiation.
    #[error("NatNet session is invalidated; reconnect required: {0}")]
    SessionInvalidated(String),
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
    server_info: ServerInfo,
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
    skipped_server_info: u64,
    skipped_message_strings: u64,
    skipped_wrong_peers: u64,
    skipped_oversized_datagrams: u64,
    last_server_info_change: Option<String>,
    invalidation_reason: Option<String>,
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
            server_info: info.clone(),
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
            receive_buffer: vec![0_u8; config.max_datagram_bytes + 1],
            timeout: config.timeout,
            max_datagram_bytes: config.max_datagram_bytes,
            clock_epoch_frames: config.clock_epoch_frames,
            received_frames: 0,
            skipped_server_info: 0,
            skipped_message_strings: 0,
            skipped_wrong_peers: 0,
            skipped_oversized_datagrams: 0,
            last_server_info_change: None,
            invalidation_reason: None,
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

    /// Number of mid-session SERVERINFO datagrams skipped: those whose
    /// protocol version and clock frequency match the negotiated ones.
    #[must_use]
    pub const fn skipped_server_info(&self) -> u64 {
        self.skipped_server_info
    }

    /// The latest skipped mid-session SERVERINFO that differed from the
    /// negotiated one in fields that do not affect decoding or timing
    /// (application name, server version, data port, multicast settings),
    /// as `field: negotiated -> received` text. `None` when every skipped
    /// SERVERINFO was identical.
    #[must_use]
    pub fn last_server_info_change(&self) -> Option<&str> {
        self.last_server_info_change.as_deref()
    }

    /// Number of mid-session MESSAGESTRING datagrams skipped.
    #[must_use]
    pub const fn skipped_message_strings(&self) -> u64 {
        self.skipped_message_strings
    }

    /// Number of datagrams skipped because they came from another peer.
    #[must_use]
    pub const fn skipped_wrong_peers(&self) -> u64 {
        self.skipped_wrong_peers
    }

    /// Number of datagrams refused because their length exceeded the configured bound.
    #[must_use]
    pub const fn skipped_oversized_datagrams(&self) -> u64 {
        self.skipped_oversized_datagrams
    }

    /// Receives and decodes one accepted datagram. The returned frame is the
    /// sole parse shared by clock correction and pose/marker extraction.
    pub fn recv(&mut self) -> Result<DecodedNatNetFrame, TransportError> {
        self.recv_with(None)
    }

    /// Returns monotonic elapsed time since this session's origin. The default
    /// [`Self::recv`] path uses the same elapsed-time timeline for receive
    /// stamps, and each corrected observation stamp is capped at its receive
    /// stamp. Corrected stamps are receive-equivalent: one-way data cannot
    /// separate the clock offset from the minimum transport latency
    /// ([`crate::clock::EnvelopeFit::min_delay_secs`]), so a corrected stamp
    /// lies near the acquisition instant plus that unknown minimum latency,
    /// and a health age measured from it at session time carries that
    /// uncertainty. Stamps supplied to [`Self::recv_at`] come
    /// from the caller and need not be comparable to this value.
    ///
    /// # Errors
    ///
    /// Returns [`TransportError::Clock`] if elapsed nanoseconds exceed the
    /// representable `Timestamp` range.
    pub fn session_time(&self) -> Result<Timestamp, TransportError> {
        timestamp_from_elapsed(self.session_origin.elapsed())
    }

    /// Receives one frame using an explicit session-local delivery stamp.
    /// Clock-corrected observation stamps are receive-equivalent, as
    /// [`Self::session_time`] describes, and capped at `local_receive`.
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
        if let Some(reason) = &self.invalidation_reason {
            return Err(TransportError::SessionInvalidated(reason.clone()));
        }
        let call_started = Instant::now();
        let mut skipped = 0_u64;
        let (frame, local_receive, peer) = loop {
            if skipped > 0 {
                // A zero read timeout is rejected by the socket layer, so an
                // exhausted budget is reported here rather than as an I/O error.
                let remaining = self.timeout.saturating_sub(call_started.elapsed());
                if remaining.is_zero() {
                    return Err(receive_timeout_error(self.timeout, skipped));
                }
                self.data.set_read_timeout(Some(remaining))?;
            }
            let received = self.data.recv(&mut self.receive_buffer);
            let elapsed = self.session_origin.elapsed();
            let (len, peer) = match received {
                Ok(received) => received,
                Err(error)
                    if error.kind() == std::io::ErrorKind::TimedOut
                        || error.kind() == std::io::ErrorKind::WouldBlock =>
                {
                    if skipped > 0 {
                        self.data.set_read_timeout(Some(self.timeout))?;
                    }
                    return Err(receive_timeout_error(self.timeout, skipped));
                }
                Err(error) if error.kind() == std::io::ErrorKind::InvalidData => {
                    if skipped > 0 {
                        self.data.set_read_timeout(Some(self.timeout))?;
                    }
                    self.skipped_oversized_datagrams =
                        self.skipped_oversized_datagrams.saturating_add(1);
                    skipped = skipped.saturating_add(1);
                    continue;
                }
                Err(error) => {
                    if skipped > 0 {
                        self.data.set_read_timeout(Some(self.timeout))?;
                    }
                    return Err(TransportError::Io(error));
                }
            };
            if skipped > 0 {
                self.data.set_read_timeout(Some(self.timeout))?;
            }
            let measured = timestamp_from_elapsed(elapsed)?;
            let local_receive = explicit_receive.unwrap_or(measured);
            after_read(local_receive);
            if !data_peer_matches(peer, self.expected_peer) {
                self.skipped_wrong_peers = self.skipped_wrong_peers.saturating_add(1);
                skipped = skipped.saturating_add(1);
                continue;
            }
            if len > self.max_datagram_bytes {
                // The buffer holds one byte past the bound, so a full read is
                // a datagram over it: refused and counted like the receiver's
                // `InvalidData` truncation report above, never parsed.
                self.skipped_oversized_datagrams =
                    self.skipped_oversized_datagrams.saturating_add(1);
                skipped = skipped.saturating_add(1);
                continue;
            }
            let datagram = &self.receive_buffer[..len];
            let header = MessageHeader::parse(datagram)
                .map_err(|error| TransportError::Decode(error.to_string()))?;
            match header.message_id {
                NAT_FRAMEOFDATA => {
                    let frame = self
                        .decoder
                        .parse_frame(datagram)
                        .map_err(|error| TransportError::Decode(error.to_string()))?;
                    break (frame, local_receive, peer);
                }
                NAT_SERVERINFO => {
                    let info = ServerInfo::parse_with_policy(datagram, ParsePolicy::Strict)
                        .map_err(|error| {
                            TransportError::Decode(format!("mid-session SERVERINFO: {error}"))
                        })?;
                    // The negotiated protocol version fixes the frame layout
                    // and the clock frequency fixes timestamp conversion; a
                    // change to either invalidates the session. The remaining
                    // fields are provenance and are reported, not enforced.
                    if info.protocol_version != self.server_info.protocol_version
                        || info.high_res_clock_frequency
                            != self.server_info.high_res_clock_frequency
                    {
                        let reason = server_info_difference(&self.server_info, &info);
                        self.invalidation_reason = Some(reason.clone());
                        return Err(TransportError::ServerInfoChanged(reason));
                    }
                    if info != self.server_info {
                        self.last_server_info_change =
                            Some(server_info_difference(&self.server_info, &info));
                    }
                    self.skipped_server_info = self.skipped_server_info.saturating_add(1);
                    skipped = skipped.saturating_add(1);
                }
                NAT_MESSAGESTRING => {
                    self.skipped_message_strings = self.skipped_message_strings.saturating_add(1);
                    skipped = skipped.saturating_add(1);
                }
                message_id => {
                    return Err(TransportError::Decode(format!(
                        "unexpected NatNet message id {message_id} on the data channel"
                    )));
                }
            }
        };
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
        let corrected = cap_to_receive_stamp(corrected, local_receive);
        let decoded_poses = self
            .decoder
            .decode_parsed_frame_with_stats(&frame, corrected)
            .map_err(|e| TransportError::Decode(e.to_string()))?;
        let observation = decoded_poses.observation;
        let dropped_body_ids = decoded_poses.dropped_body_ids;
        let dropped_non_finite_translations = decoded_poses.dropped_non_finite_translations;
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
            dropped_body_ids,
            dropped_non_finite_translations,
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

fn cap_to_receive_stamp(mapped: Timestamp, receive: Timestamp) -> Timestamp {
    mapped.min(receive)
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

/// Resolves the configured body's streaming ID from MODELDEF.
///
/// A MODELDEF entry with a negative streaming ID that does not carry the
/// configured name is skipped: it is neither a duplicate of another ID
/// nor a match, and the frame decoder drops that body if it streams. The
/// configured body itself must have a non-negative ID, and no two entries may
/// share one non-negative ID.
///
/// # Errors
///
/// [`TransportError::Identity`] when an entry carrying the configured name
/// has a negative streaming ID, or when two entries share a non-negative
/// streaming ID; [`TransportError::BodyAmbiguity`] when the configured name
/// does not resolve exactly once.
fn resolve_identity(modeldef: &ModelDef, body_name: &str) -> Result<u32, TransportError> {
    let mut ids = BTreeSet::new();
    let mut matches = Vec::new();
    for (name, id) in modeldef.rigid_bodies() {
        if id < 0 {
            if name == body_name {
                return Err(TransportError::Identity(format!(
                    "configured rigid body `{name}` has negative streaming id {id}"
                )));
            }
            continue;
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
    match matches.as_slice() {
        [id] => u32::try_from(*id)
            .map_err(|_| TransportError::Identity("body id overflows u32".to_owned())),
        _ => Err(TransportError::BodyAmbiguity {
            name: body_name.to_owned(),
            matches: matches.len(),
        }),
    }
}

/// Refuses a frame whose number is negative or in which two rigid bodies share
/// one non-negative streaming ID.
///
/// A negative streaming ID does not refuse the frame: the decoder drops
/// that body, counts it in [`DecodedNatNetFrame::dropped_body_ids`] and keeps
/// the frame's other bodies. Two bodies sharing one negative ID are both
/// dropped there, so they cannot merge and need no refusal here.
fn validate_frame_identity(frame: &FrameOfData) -> Result<(), TransportError> {
    if frame.frame_number < 0 {
        return Err(TransportError::Decode(
            "NatNet frame number is negative".to_owned(),
        ));
    }
    let mut ids = BTreeSet::new();
    for body in &frame.rigid_bodies {
        if body.id < 0 {
            continue;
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

/// Names each SERVERINFO field that differs, with the negotiated and the
/// received value (`field: negotiated -> received`).
fn server_info_difference(expected: &ServerInfo, found: &ServerInfo) -> String {
    let mut fields = Vec::new();
    if expected.application_name != found.application_name {
        fields.push(format!(
            "application name: {:?} -> {:?}",
            expected.application_name, found.application_name
        ));
    }
    if expected.server_version != found.server_version {
        fields.push(format!(
            "server version: {} -> {}",
            expected.server_version, found.server_version
        ));
    }
    if expected.protocol_version != found.protocol_version {
        fields.push(format!(
            "protocol version: {} -> {}",
            expected.protocol_version, found.protocol_version
        ));
    }
    if expected.high_res_clock_frequency != found.high_res_clock_frequency {
        fields.push(format!(
            "clock frequency: {} -> {}",
            expected.high_res_clock_frequency, found.high_res_clock_frequency
        ));
    }
    if expected.connection.data_port != found.connection.data_port {
        fields.push(format!(
            "data port: {} -> {}",
            expected.connection.data_port, found.connection.data_port
        ));
    }
    if expected.connection.multicast != found.connection.multicast {
        fields.push(format!(
            "multicast flag: {} -> {}",
            expected.connection.multicast, found.connection.multicast
        ));
    }
    if expected.connection.multicast_group != found.connection.multicast_group {
        fields.push(format!(
            "multicast group: {} -> {}",
            Ipv4Addr::from(expected.connection.multicast_group),
            Ipv4Addr::from(found.connection.multicast_group)
        ));
    }
    format!("differing fields: {}", fields.join("; "))
}

/// Builds the typed timeout reported after the configured receive deadline.
fn receive_timeout_error(timeout: StdDuration, skipped: u64) -> TransportError {
    TransportError::Timeout {
        timeout_ms: timeout.as_millis(),
        skipped,
    }
}

#[cfg(test)]
mod tests {
    use std::net::UdpSocket;

    use super::*;
    use natnet::{DataSet, ModelDef, RigidBodyDef, SyntheticServer, Version};

    #[test]
    fn mapped_observation_stamp_is_capped_at_receive_stamp() {
        let receive = Timestamp::from_nanos(i64::MAX - 1);
        let rounded_mapping = Timestamp::from_nanos(i64::MAX);
        assert_eq!(cap_to_receive_stamp(rounded_mapping, receive), receive);

        let earlier = Timestamp::from_nanos(i64::MAX - 2);
        assert_eq!(cap_to_receive_stamp(earlier, receive), earlier);
    }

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
    fn identity_resolution_skips_foreign_negative_ids_and_refuses_a_negative_configured_body() {
        // A foreign negative entry is neither a duplicate nor a match.
        assert_eq!(
            resolve_identity(&model(&[(-1, "wand"), (7, "body")]), "body")
                .expect("a foreign negative entry is skipped"),
            7
        );
        // Two foreign entries sharing one negative ID, and one whose
        // magnitude equals the configured ID, are still not duplicates.
        assert_eq!(
            resolve_identity(
                &model(&[(7, "body"), (-7, "wand"), (-2, "x"), (-2, "y")]),
                "body"
            )
            .expect("foreign negative entries are skipped"),
            7
        );

        // The configured body's own negative ID refuses, naming the body,
        // whether or not a non-negative entry also carries its name.
        for listed in [
            &[(-3, "body"), (7, "other")][..],
            &[(7, "body"), (-3, "body")][..],
        ] {
            let refused = resolve_identity(&model(listed), "body")
                .expect_err("a negative configured body must refuse");
            assert!(
                matches!(refused, TransportError::Identity(_)),
                "{refused:?}"
            );
            let message = refused.to_string();
            assert!(message.contains("`body`"), "{message}");
            assert!(message.contains("negative streaming id -3"), "{message}");
        }

        // A shared non-negative ID still refuses beside a foreign negative.
        let duplicate = resolve_identity(&model(&[(-1, "wand"), (7, "a"), (7, "body")]), "body")
            .expect_err("a duplicate non-negative id must refuse");
        assert!(
            matches!(duplicate, TransportError::Identity(_)),
            "{duplicate:?}"
        );
        assert!(
            duplicate.to_string().contains("duplicate streaming id 7"),
            "{duplicate}"
        );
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
            server_info: test_server_info(high_res_clock_frequency),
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
            skipped_server_info: 0,
            skipped_message_strings: 0,
            skipped_wrong_peers: 0,
            skipped_oversized_datagrams: 0,
            last_server_info_change: None,
            invalidation_reason: None,
            previous_clock_state: None,
        };
        (session, sender, receiver_addr, receiver_probe)
    }

    fn test_server_info(high_res_clock_frequency: u64) -> ServerInfo {
        ServerInfo {
            application_name: "test".to_owned(),
            server_version: Version::new(1, 0, 0, 0),
            protocol_version: Version::V4_1,
            high_res_clock_frequency,
            connection: natnet::serverinfo::ConnectionInfo {
                data_port: 1511,
                multicast: false,
                multicast_group: [0; 4],
            },
        }
    }

    fn test_frame() -> Vec<u8> {
        SyntheticServer::new(Version::V4_1, 0)
            .datagram(
                1,
                0.01,
                &[natnet::PlannedBody::tracked(
                    7,
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                )],
            )
            .expect("synthetic frame")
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
    fn configured_datagram_bound_may_be_smaller_than_the_ipv4_payload_limit() {
        let mut config = valid_config();
        config.max_datagram_bytes = 1;
        assert!(config.validate().is_ok());
        config.max_datagram_bytes = 0;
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
        validate_frame_identity(&frame).expect("a negative body id does not refuse the frame");
        // Two bodies sharing one negative ID are both dropped by the decoder,
        // so they cannot merge and are not a duplicate to refuse.
        frame.rigid_bodies.push(frame.rigid_bodies[0]);
        validate_frame_identity(&frame).expect("a shared negative body id does not refuse");
        // A non-negative duplicate beside them still refuses.
        let mut valid = frame.rigid_bodies[0];
        valid.id = 7;
        frame.rigid_bodies.extend([valid, valid]);
        assert!(
            validate_frame_identity(&frame)
                .expect_err("duplicate non-negative body id")
                .to_string()
                .contains("duplicate")
        );
    }

    #[test]
    fn a_negative_body_id_is_dropped_and_counted_while_the_frame_is_received() {
        let (mut session, sender, receiver_addr, _probe) = test_session();
        let bytes = SyntheticServer::new(Version::V4_1, 0)
            .datagram(
                1,
                0.01,
                &[
                    natnet::PlannedBody::tracked(-3, [9.0, 9.0, 9.0], [0.0, 0.0, 0.0, 1.0]),
                    natnet::PlannedBody::tracked(7, [1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 1.0]),
                ],
            )
            .expect("synthetic frame");
        sender.send_to(&bytes, receiver_addr).expect("send frame");
        let decoded = session
            .recv()
            .expect("a negative body id must not refuse the frame");
        assert_eq!(decoded.dropped_body_ids, 1);
        let auga_core::Payload::Poses(poses) = &decoded.observation.payload else {
            panic!("expected a poses payload");
        };
        assert_eq!(poses.len(), 1, "only the valid body survives");
        assert_eq!(poses[0].body, auga_core::BodyId::new(7));
        // Motive (1, 2, 3) is World (1, -3, 2) under (x, y, z) -> (x, -z, y).
        assert_eq!(poses[0].pose.translation(), [1.0, -3.0, 2.0]);
        assert_eq!(session.received_frames, 1);
    }

    #[test]
    fn non_finite_translation_is_a_counted_gap_and_receive_continues() {
        let (mut session, sender, receiver_addr, _probe) = test_session();
        let server = SyntheticServer::new(Version::V4_1, 0);
        for (number, position, drops) in [(1, [f32::NAN, 0.0, 0.0], 1), (2, [1.0, 2.0, 3.0], 0)] {
            let bytes = server
                .datagram(
                    number,
                    f64::from(number) * 0.01,
                    &[
                        natnet::PlannedBody::tracked(7, position, [0.0, 0.0, 0.0, 1.0]),
                        natnet::PlannedBody::tracked(9, [4.0, 5.0, 6.0], [0.0, 0.0, 0.0, 1.0]),
                    ],
                )
                .expect("wire frame");
            sender.send_to(&bytes, receiver_addr).expect("send frame");
            let decoded = session.recv().expect("session continues");
            assert_eq!(decoded.dropped_non_finite_translations, drops);
            let auga_core::Payload::Poses(poses) = decoded.observation.payload else {
                panic!("poses payload");
            };
            assert_eq!(
                poses.iter().any(|sample| sample.body.get() == 7),
                drops == 0
            );
            assert!(poses.iter().any(|sample| sample.body.get() == 9));
        }
        assert_eq!(session.received_frames, 2);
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
    fn identical_serverinfo_is_skipped_before_frame_and_callback_runs_twice() {
        let (mut session, sender, receiver_addr, _probe) = test_session();
        let info = test_server_info(0)
            .to_datagram()
            .expect("SERVERINFO datagram");
        sender
            .send_to(&info, receiver_addr)
            .expect("send SERVERINFO");
        sender
            .send_to(&test_frame(), receiver_addr)
            .expect("send frame");
        let mut reads = 0;
        let decoded = session
            .recv_with_callback(None, |_| reads += 1)
            .expect("frame after identical SERVERINFO");
        assert_eq!(decoded.frame.frame_number, 1);
        assert_eq!(session.skipped_server_info(), 1);
        assert_eq!(reads, 2);
        assert_eq!(session.received_frames, 1);
    }

    #[test]
    fn message_string_is_skipped_before_frame() {
        let (mut session, sender, receiver_addr, _probe) = test_session();
        sender
            .send_to(&[NAT_MESSAGESTRING as u8, 0, 0, 0, b'x'], receiver_addr)
            .expect("send MESSAGESTRING");
        sender
            .send_to(&test_frame(), receiver_addr)
            .expect("send frame");
        let decoded = session.recv().expect("frame after MESSAGESTRING");
        assert_eq!(decoded.frame.frame_number, 1);
        assert_eq!(session.skipped_message_strings(), 1);
        assert_eq!(session.received_frames, 1);
    }

    #[test]
    fn changed_serverinfo_is_refused_with_field_name() {
        let (mut session, sender, receiver_addr, _probe) = test_session();
        let mut changed = test_server_info(0);
        changed.high_res_clock_frequency = 42;
        sender
            .send_to(
                &changed.to_datagram().expect("SERVERINFO datagram"),
                receiver_addr,
            )
            .expect("send changed SERVERINFO");
        let error = session.recv().expect_err("changed SERVERINFO must refuse");
        assert!(matches!(error, TransportError::ServerInfoChanged(_)));
        assert!(
            error.to_string().contains("clock frequency: 0 -> 42"),
            "{error}"
        );
        sender
            .send_to(&test_frame(), receiver_addr)
            .expect("send frame after session invalidation");
        let retry = session
            .recv()
            .expect_err("invalidated session must reject later receives");
        assert!(
            matches!(retry, TransportError::SessionInvalidated(_)),
            "{retry:?}"
        );
    }

    #[test]
    fn provenance_only_serverinfo_change_is_skipped_and_reported() {
        let (mut session, sender, receiver_addr, _probe) = test_session();
        let mut announced = test_server_info(0);
        "Motive".clone_into(&mut announced.application_name);
        announced.server_version = Version::new(3, 1, 0, 0);
        announced.connection.data_port = 1600;
        sender
            .send_to(
                &announced.to_datagram().expect("SERVERINFO datagram"),
                receiver_addr,
            )
            .expect("send announced SERVERINFO");
        sender
            .send_to(&test_frame(), receiver_addr)
            .expect("send frame");
        let decoded = session.recv().expect("frame after provenance change");
        assert_eq!(decoded.frame.frame_number, 1);
        assert_eq!(session.skipped_server_info(), 1);
        assert_eq!(
            session.last_server_info_change(),
            Some(
                "differing fields: application name: \"test\" -> \"Motive\"; \
                 server version: 1.0.0.0 -> 3.1.0.0; data port: 1511 -> 1600"
            )
        );
    }

    #[test]
    fn protocol_version_change_is_refused_with_values() {
        let (mut session, sender, receiver_addr, _probe) = test_session();
        let mut changed = test_server_info(0);
        changed.protocol_version = Version::new(3, 0, 0, 0);
        sender
            .send_to(
                &changed.to_datagram().expect("SERVERINFO datagram"),
                receiver_addr,
            )
            .expect("send changed SERVERINFO");
        let error = session.recv().expect_err("protocol change must refuse");
        assert!(matches!(error, TransportError::ServerInfoChanged(_)));
        assert!(
            error
                .to_string()
                .contains("protocol version: 4.1.0.0 -> 3.0.0.0"),
            "{error}"
        );
        assert_eq!(session.last_server_info_change(), None);
    }

    #[test]
    fn modeldef_and_unknown_ids_are_refused_with_message_id() {
        for message_id in [natnet::NAT_MODELDEF, 42] {
            let (mut session, sender, receiver_addr, _probe) = test_session();
            let bytes = [message_id as u8, 0, 0, 0];
            sender
                .send_to(&bytes, receiver_addr)
                .expect("send unknown id");
            let error = session.recv().expect_err("non-frame id must refuse");
            assert!(
                error
                    .to_string()
                    .contains(&format!("message id {message_id}"))
            );
        }
    }

    #[test]
    fn non_frame_only_stream_times_out_with_skip_count() {
        let (mut session, sender, receiver_addr, _probe) = test_session();
        sender
            .send_to(&[NAT_MESSAGESTRING as u8, 0, 0, 0], receiver_addr)
            .expect("send MESSAGESTRING");
        let started = Instant::now();
        let error = session
            .recv()
            .expect_err("silence after skip must time out");
        assert!(
            error
                .to_string()
                .contains("NatNet receive timeout after 100 ms")
        );
        assert!(
            error
                .to_string()
                .contains("skipped 1 datagrams without a usable frame")
        );
        assert!(matches!(
            error,
            TransportError::Timeout {
                timeout_ms: 100,
                skipped: 1
            }
        ));
        assert!(started.elapsed() >= StdDuration::from_millis(80));
        assert!(started.elapsed() < StdDuration::from_secs(1));
    }

    #[test]
    fn wrong_peer_is_skipped_before_a_valid_frame() {
        let (mut session, sender, receiver_addr, _probe) = test_session();
        let impostor =
            UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)).expect("impostor bind");
        impostor
            .send_to(&test_frame(), receiver_addr)
            .expect("send wrong-peer frame");
        sender
            .send_to(&test_frame(), receiver_addr)
            .expect("send valid frame");
        let decoded = session.recv().expect("valid frame after wrong peer");
        assert_eq!(decoded.frame.frame_number, 1);
        assert_eq!(session.skipped_wrong_peers(), 1);
    }

    #[test]
    fn read_timeout_is_restored_after_a_late_skip() {
        let (mut session, sender, receiver_addr, probe) = test_session();
        // `NatNetSession::connect` arms the socket with the configured
        // timeout; the test fixture builds the session directly.
        probe
            .set_read_timeout(Some(session.timeout))
            .expect("arm read timeout");
        let configured = probe.read_timeout().expect("read timeout");
        assert_eq!(configured, Some(StdDuration::from_millis(100)));
        let late = std::thread::spawn(move || {
            std::thread::sleep(StdDuration::from_millis(40));
            sender
                .send_to(&[NAT_MESSAGESTRING as u8, 0, 0, 0], receiver_addr)
                .expect("send MESSAGESTRING");
            sender
                .send_to(&test_frame(), receiver_addr)
                .expect("send frame");
        });
        let decoded = session.recv().expect("frame after late skip");
        late.join().expect("sender thread");
        assert_eq!(decoded.frame.frame_number, 1);
        assert_eq!(session.skipped_message_strings(), 1);
        // The frame read ran with the ~60 ms left of the call's budget; the
        // next call must start from the full configured timeout again.
        assert_eq!(probe.read_timeout().expect("read timeout"), configured);
    }

    #[test]
    fn malformed_mid_session_serverinfo_is_a_decode_error() {
        let (mut session, sender, receiver_addr, _probe) = test_session();
        sender
            .send_to(&[NAT_SERVERINFO as u8, 0, 0, 0], receiver_addr)
            .expect("send truncated SERVERINFO");
        let error = session
            .recv()
            .expect_err("malformed SERVERINFO must refuse");
        assert!(matches!(error, TransportError::Decode(_)), "{error:?}");
        assert!(
            error.to_string().contains("mid-session SERVERINFO"),
            "{error}"
        );
        assert_eq!(session.skipped_server_info(), 0);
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
        let first_query = session.session_time().expect("first session time");
        assert!(first_query >= first_stamp);
        let second_query = session.session_time().expect("second session time");
        assert!(second_query >= second_stamp);
        assert!(second_query >= first_query);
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
    fn estimated_pose_and_marker_stamps_are_capped_at_receive_stamp() {
        let frequency = 1_u64;
        let (mut session, sender, receiver_addr, _probe) =
            test_session_with_frequency_and_epoch(frequency, 32);
        session.estimator = session.estimator.clone().with_window(8).expect("window");
        let source = SyntheticServer::new(Version::V4_1, frequency);
        let body = [natnet::PlannedBody::tracked(
            7,
            [1.0, 2.0, 3.0],
            [0.0, 0.0, 0.0, 1.0],
        )];
        let mut decoded = None;
        for index in 0..8_i32 {
            let source_time = if index == 7 { 8.0 } else { f64::from(index) };
            let wire = source
                .datagram(index + 1, source_time, &body)
                .expect("synthetic frame");
            sender.send_to(&wire, receiver_addr).expect("send frame");
            // Near the timestamp ceiling, f64 clock mapping rounds the final
            // corrected stamp past its receive instant.
            let local_receive = Timestamp::from_nanos(if index == 7 {
                i64::MAX - 1_000_000
            } else {
                i64::MAX - 8_000_000_000 + i64::from(index) * 1_000_000_000
            });
            let frame = session.recv_at(local_receive).expect("receive frame");
            if index == 7 {
                decoded = Some((frame, local_receive));
            }
        }
        let (decoded, receive) = decoded.expect("eighth frame");
        assert!(decoded.clock_report.is_estimated());
        let source_secs = decoded.frame.timing.camera_mid_exposure as f64 / frequency as f64;
        let uncapped = decoded
            .clock_report
            .try_session_stamp(source_secs)
            .expect("mapped source stamp");
        assert!(uncapped > receive, "{uncapped:?} must exceed {receive:?}");
        assert_eq!(decoded.observation.stamp, receive);
        assert_eq!(decoded.markers.stamp, receive);
        let auga_core::Payload::Poses(samples) = decoded.observation.payload else {
            panic!("synthetic frame must carry poses");
        };
        assert_eq!(samples.len(), 1);
        assert_eq!(samples[0].stamp, receive);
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

    #[test]
    fn oversized_datagram_is_counted_and_skipped_before_next_frame() {
        let (mut session, sender, receiver_addr, _probe) = test_session();
        let valid_frame = test_frame();
        session.max_datagram_bytes = valid_frame.len();
        session.receive_buffer = vec![0; session.max_datagram_bytes + 1];
        let oversized = vec![0; session.max_datagram_bytes + 1];
        sender
            .send_to(&oversized, receiver_addr)
            .expect("oversized send");
        sender
            .send_to(&valid_frame, receiver_addr)
            .expect("valid frame send");

        let decoded = session.recv().expect("valid frame follows oversized input");
        assert_eq!(decoded.frame.frame_number, 1);
        assert_eq!(session.skipped_oversized_datagrams(), 1);
    }

    #[test]
    fn oversized_datagram_filling_a_full_size_buffer_is_counted_and_skipped() {
        let (mut session, sender, receiver_addr, _probe) = test_session();
        // At `MIN_DATA_BUFFER` the receiver returns a full read as `Ok`
        // rather than `InvalidData`, so the bound check refuses it.
        session.max_datagram_bytes = MIN_DATA_BUFFER - 1;
        session.receive_buffer = vec![0; MIN_DATA_BUFFER];
        let oversized = vec![0; MIN_DATA_BUFFER];
        sender
            .send_to(&oversized, receiver_addr)
            .expect("oversized send");
        sender
            .send_to(&test_frame(), receiver_addr)
            .expect("valid frame send");

        let decoded = session.recv().expect("valid frame follows oversized input");
        assert_eq!(decoded.frame.frame_number, 1);
        assert_eq!(session.skipped_oversized_datagrams(), 1);
    }

    fn tracked_body(id: i32) -> natnet::PlannedBody {
        natnet::PlannedBody::tracked(id, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
    }

    /// Each invalid declaration, alone on an otherwise valid config, is
    /// refused with its own message: one bad operand of a compound check must
    /// suffice, and a check that passes must not shadow a later one.
    #[test]
    fn each_invalid_field_alone_is_refused_with_its_own_message() {
        fn refused_with(config: &NatNetTransportConfig, expected: &str) -> bool {
            matches!(
                config.validate(),
                Err(TransportError::InvalidConfig(message)) if message == expected
            )
        }
        valid_config().validate().expect("the fixture is valid");

        for interface in [Ipv4Addr::new(224, 0, 0, 1), Ipv4Addr::BROADCAST] {
            let config = NatNetTransportConfig {
                interface,
                ..valid_config()
            };
            assert!(
                refused_with(&config, "interface must be a specific unicast IPv4 address"),
                "{interface}"
            );
        }
        for (command_port, data_port) in [(0, 1511), (1510, 0)] {
            let config = NatNetTransportConfig {
                command_port,
                data_port,
                ..valid_config()
            };
            assert!(
                refused_with(&config, "command and data ports must be nonzero"),
                "{command_port}/{data_port}"
            );
        }
        for (clock_epoch_frames, clock_window) in [(0, 8), (1, 0)] {
            let config = NatNetTransportConfig {
                clock_epoch_frames,
                clock_window,
                ..valid_config()
            };
            assert!(
                refused_with(&config, "clock epoch and window must be nonzero"),
                "{clock_epoch_frames}/{clock_window}"
            );
        }
        for bad in [f64::NAN, f64::INFINITY, 0.0, -1.0] {
            let sync = NatNetTransportConfig {
                sync_sigma_secs: bad,
                ..valid_config()
            };
            assert!(
                refused_with(&sync, "sync_sigma_secs must be finite and positive"),
                "{bad}"
            );
            let latency = NatNetTransportConfig {
                latency_bound_secs: bad,
                ..valid_config()
            };
            assert!(
                refused_with(&latency, "latency_bound_secs must be finite and positive"),
                "{bad}"
            );
            let rate = NatNetTransportConfig {
                nominal_rate_hz: bad,
                ..valid_config()
            };
            assert!(
                refused_with(&rate, "nominal_rate_hz must be finite and positive"),
                "{bad}"
            );
        }

        let unicast_group = NatNetTransportConfig {
            delivery: DeliveryMode::Multicast,
            multicast_group: Some(Ipv4Addr::new(10, 0, 0, 1)),
            ..valid_config()
        };
        assert!(refused_with(
            &unicast_group,
            "multicast_group must be an IPv4 multicast address"
        ));
        let multicast = NatNetTransportConfig {
            delivery: DeliveryMode::Multicast,
            multicast_group: Some(Ipv4Addr::new(239, 255, 42, 99)),
            ..valid_config()
        };
        multicast
            .validate()
            .expect("a multicast deployment with a multicast group is valid");
    }

    /// SERVERINFO must agree with the deployment on data port, delivery mode
    /// and multicast group; each disagreement names itself.
    #[test]
    fn server_info_must_match_the_configured_port_delivery_and_group() {
        fn mismatch(result: Result<(), TransportError>, expected: &str) -> bool {
            matches!(result, Err(TransportError::DeliveryMismatch(message)) if message == expected)
        }
        let unicast = valid_config();
        let multicast = NatNetTransportConfig {
            delivery: DeliveryMode::Multicast,
            multicast_group: Some(Ipv4Addr::new(239, 255, 42, 99)),
            ..valid_config()
        };
        let unicast_info = test_server_info(0);
        let mut multicast_info = test_server_info(0);
        multicast_info.connection.multicast = true;
        multicast_info.connection.multicast_group = [239, 255, 42, 99];

        validate_server_info(&unicast, &unicast_info).expect("matching unicast SERVERINFO");
        validate_server_info(&multicast, &multicast_info).expect("matching multicast SERVERINFO");

        let mut moved_port = test_server_info(0);
        moved_port.connection.data_port = 1600;
        assert!(mismatch(
            validate_server_info(&unicast, &moved_port),
            "SERVERINFO data port 1600 differs from configured 1511"
        ));
        assert!(mismatch(
            validate_server_info(&unicast, &multicast_info),
            "deployment requires unicast but server advertises multicast"
        ));
        assert!(mismatch(
            validate_server_info(&multicast, &unicast_info),
            "deployment requires multicast but server advertises unicast"
        ));
        let mut other_group = multicast_info.clone();
        other_group.connection.multicast_group = [239, 255, 42, 100];
        assert!(mismatch(
            validate_server_info(&multicast, &other_group),
            "configured multicast group Some(239.255.42.99) differs from SERVERINFO 239.255.42.100"
        ));
    }

    /// Zero is a valid streaming id and a valid frame number; only negative
    /// values are refused or dropped, and two bodies at id 0 are duplicates.
    #[test]
    fn streaming_id_zero_and_frame_number_zero_are_valid_identities() {
        assert_eq!(
            resolve_identity(&model(&[(0, "body")]), "body").expect("id 0 resolves"),
            0
        );

        let decoder = NatNetDecoder::new(SourceId::new(1), Version::V4_1);
        let bytes = SyntheticServer::new(Version::V4_1, 0)
            .datagram(0, 0.01, &[tracked_body(0)])
            .expect("synthetic frame");
        let mut frame = decoder.parse_frame(&bytes).expect("frame 0 parses");
        assert_eq!(frame.frame_number, 0);
        assert_eq!(frame.rigid_bodies[0].id, 0);
        validate_frame_identity(&frame).expect("frame 0 with body id 0 is valid");
        let body = frame.rigid_bodies[0];
        frame.rigid_bodies.push(body);
        let duplicate = validate_frame_identity(&frame).expect_err("two bodies at id 0");
        assert!(
            matches!(
                &duplicate,
                TransportError::Identity(message)
                    if message == "frame contains duplicate streaming id 0"
            ),
            "{duplicate:?}"
        );
    }

    #[test]
    fn frame_number_zero_is_received_through_the_session() {
        let (mut session, sender, receiver_addr, _probe) = test_session();
        let wire = SyntheticServer::new(Version::V4_1, 0)
            .datagram(0, 0.01, &[tracked_body(7)])
            .expect("synthetic frame");
        sender.send_to(&wire, receiver_addr).expect("send frame");
        let decoded = session.recv().expect("frame number 0 is not negative");
        assert_eq!(decoded.frame.frame_number, 0);
        assert_eq!(decoded.observation.seq, 0);
        assert_eq!(session.received_frames, 1);
    }

    #[test]
    fn body_id_reports_the_resolved_streaming_id() {
        let (session, _sender, _receiver_addr, _probe) = test_session();
        // The fixture resolves `body` to streaming id 7.
        assert_eq!(session.body_id(), 7);
    }

    /// Every skipped datagram increments its own counter: two of each kind
    /// queued ahead of one valid frame leave each counter at 2.
    #[test]
    fn skip_counters_count_every_skipped_datagram() {
        let (mut session, sender, receiver_addr, _probe) = test_session();
        // Everything is queued before the call; a generous budget keeps a
        // loaded host from turning the seven queued reads into a timeout.
        session.timeout = StdDuration::from_secs(10);
        let valid_frame = test_frame();
        session.max_datagram_bytes = valid_frame.len();
        session.receive_buffer = vec![0; session.max_datagram_bytes + 1];
        let oversized = vec![0; session.max_datagram_bytes + 1];
        let impostor =
            UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)).expect("impostor bind");
        for _ in 0..2 {
            sender
                .send_to(&[NAT_MESSAGESTRING as u8, 0, 0, 0, b'x'], receiver_addr)
                .expect("send MESSAGESTRING");
            impostor
                .send_to(&valid_frame, receiver_addr)
                .expect("send wrong-peer frame");
            sender
                .send_to(&oversized, receiver_addr)
                .expect("send oversized datagram");
        }
        sender
            .send_to(&valid_frame, receiver_addr)
            .expect("send valid frame");

        let decoded = session.recv().expect("valid frame after six skips");
        assert_eq!(decoded.frame.frame_number, 1);
        assert_eq!(session.skipped_message_strings(), 2);
        assert_eq!(session.skipped_wrong_peers(), 2);
        assert_eq!(session.skipped_oversized_datagrams(), 2);
        assert_eq!(session.skipped_server_info(), 0);
    }

    /// The call's budget covers every read after a skip. A 1 ns budget is
    /// spent by the first read itself, so the call reports a timeout with
    /// one skip and leaves the queued frame for the next call.
    #[test]
    fn a_budget_spent_after_a_skip_times_out_before_the_next_read() {
        let (mut session, sender, receiver_addr, probe) = test_session();
        probe
            .set_read_timeout(Some(StdDuration::from_millis(100)))
            .expect("arm read timeout");
        sender
            .send_to(&[NAT_MESSAGESTRING as u8, 0, 0, 0], receiver_addr)
            .expect("send MESSAGESTRING");
        sender
            .send_to(&test_frame(), receiver_addr)
            .expect("send frame");

        session.timeout = StdDuration::from_nanos(1);
        let error = session
            .recv()
            .expect_err("the budget is spent after one skip");
        assert!(
            matches!(
                error,
                TransportError::Timeout {
                    timeout_ms: 0,
                    skipped: 1
                }
            ),
            "{error:?}"
        );
        assert_eq!(session.skipped_message_strings(), 1);

        session.timeout = StdDuration::from_millis(100);
        let decoded = session.recv().expect("the queued frame was left unread");
        assert_eq!(decoded.frame.frame_number, 1);
    }

    /// A configured timeout of 100.001 ms reads back above any narrowed
    /// remainder: Linux stores socket timeouts in scheduler ticks, rounding
    /// up, so 100.001 ms reads back as a whole tick above 100 ms while a
    /// remainder of at most 100.000 ms reads back as at most 100 ms. On a
    /// platform that stores microseconds the two values differ directly.
    const UNEVEN_TIMEOUT: StdDuration = StdDuration::from_micros(100_001);

    #[test]
    fn read_timeout_is_restored_when_the_narrowed_read_times_out() {
        let (mut session, sender, receiver_addr, probe) = test_session();
        session.timeout = UNEVEN_TIMEOUT;
        probe
            .set_read_timeout(Some(UNEVEN_TIMEOUT))
            .expect("arm read timeout");
        let armed = probe.read_timeout().expect("read timeout");
        sender
            .send_to(&[NAT_MESSAGESTRING as u8, 0, 0, 0], receiver_addr)
            .expect("send MESSAGESTRING");

        let error = session.recv().expect_err("silence after the skip");
        assert!(
            matches!(
                error,
                TransportError::Timeout {
                    timeout_ms: 100,
                    skipped: 1
                }
            ),
            "{error:?}"
        );
        assert_eq!(probe.read_timeout().expect("read timeout"), armed);
    }

    #[test]
    fn read_timeout_is_restored_when_the_narrowed_read_fails() {
        let (mut session, sender, receiver_addr, probe) = test_session();
        session.timeout = UNEVEN_TIMEOUT;
        probe
            .set_read_timeout(Some(UNEVEN_TIMEOUT))
            .expect("arm read timeout");
        let armed = probe.read_timeout().expect("read timeout");
        // A loopback port with no listener: bound, then released.
        let closed = UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0))
            .expect("bind")
            .local_addr()
            .expect("closed address");
        sender
            .send_to(&[NAT_MESSAGESTRING as u8, 0, 0, 0], receiver_addr)
            .expect("send MESSAGESTRING");

        let mut provoked = false;
        let error = session
            .recv_with_callback(None, |_| {
                if !provoked {
                    provoked = true;
                    // Connected to a closed loopback port, the shared socket
                    // receives the ICMP port-unreachable reply as a pending
                    // `ConnectionRefused` for its next receive.
                    probe.connect(closed).expect("connect probe");
                    probe.send(&[0]).expect("send to closed port");
                }
            })
            .expect_err("the refused receive is an I/O error");
        assert!(
            matches!(
                &error,
                TransportError::Io(io) if io.kind() == std::io::ErrorKind::ConnectionRefused
            ),
            "{error:?}"
        );
        assert_eq!(session.skipped_message_strings(), 1);
        assert_eq!(probe.read_timeout().expect("read timeout"), armed);
    }

    /// Without a clock-state change, snapshots follow the configured epoch:
    /// the first frame, then every second frame.
    #[test]
    fn clock_snapshots_follow_the_epoch_cadence_without_state_changes() {
        let (mut session, sender, receiver_addr, _probe) =
            test_session_with_frequency_and_epoch(0, 2);
        let source = SyntheticServer::new(Version::V4_1, 0);
        let body = [tracked_body(7)];
        let mut events = Vec::new();
        let mut states = Vec::new();
        for index in 0..4_i32 {
            let wire = source
                .datagram(index + 1, f64::from(index) * 0.01, &body)
                .expect("synthetic frame");
            sender.send_to(&wire, receiver_addr).expect("send");
            let decoded = session
                .recv_at(Timestamp::from_nanos(
                    1_000_000_000 + i64::from(index) * 10_000_000,
                ))
                .expect("receive");
            events.push(decoded.clock_event.is_some());
            states.push((
                decoded.clock_report.tier,
                decoded.clock_report.is_estimated(),
            ));
        }
        // No source clock (frequency 0): arrival-only and never estimated,
        // so no frame changes the clock state.
        assert!(
            states
                .iter()
                .all(|state| *state == (ClockTier::ArrivalOnly, false)),
            "{states:?}"
        );
        assert_eq!(events, vec![true, true, false, true]);
    }
}
