//! Zenoh transport for standard ROS 2 messages. Keys combine domain, topic,
//! mangled type and the measured `RIHS01_` type hash; a stale hash prevents
//! delivery before payload decoding.
//!
//! Each publisher queues at most two samples, with one additional put possibly
//! in flight. A full queue returns `WouldBlock` without consuming a sequence
//! number. Put errors arrive asynchronously; later calls fail and queued
//! samples are abandoned. Successful handoff does not confirm subscriber
//! delivery. A concurrent handoff can still return `Ok(())` and consume its
//! sequence before the worker reports the error. Finish and Drop join the worker;
//! configured Zenoh waits run there,
//! though its pipeline mutex has no time bound. Zenoh 1.10 defaults are 1 ms
//! for `wait_before_drop` and 50 ms for fragment waits.
//!
//! Liveliness tokens provide ROS graph discovery, not QoS enforcement or a
//! publication cache. Node/session teardown withdraws tokens. The measured
//! graph QoS applies to `rmw_zenoh_cpp` 0.2.0 and 0.2.11; other versions need
//! RELIABLE / VOLATILE / KEEP_LAST 10. Other versions need their token format
//! measured again.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use zenoh::Wait;
use zenoh::qos::CongestionControl;

use super::cdr;
use super::sink::{PublishError, RosMessage, RosPublisher};

/// Length of the current `rmw_zenoh_cpp` attachment format.
///
/// Use this constant for fixed-size buffers receiving [`rmw_attachment`];
/// its return type changed from 77 to 33 bytes with the current format.
pub const ATTACHMENT_LEN: usize = 8 + 8 + 1 + 16;

/// Explicit RELIABLE / VOLATILE / KEEP_LAST 10, default remaining policies.
///
/// Measured with both stock `rmw_zenoh_cpp` 0.2.0 and 0.2.11.
/// This graph advertisement does not change the data transport settings.
pub const GRAPH_QOS: &str = "1:2:1,10:,:,:,,";

/// Maximum accepted node-name length in ASCII bytes (local API bound).
pub const MAX_NODE_NAME_LEN: usize = 255;

/// Validates a root-namespace ROS node name: `[A-Za-z_][A-Za-z0-9_]*`.
///
/// # Errors
///
/// [`TransportError::InvalidNodeName`] for an empty, non-ASCII, malformed,
/// or longer than [`MAX_NODE_NAME_LEN`] name. Namespace/enclave paths are
/// not node names and are refused.
pub fn validate_node_name(name: &str) -> Result<(), TransportError> {
    let valid_first = name
        .bytes()
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == b'_');
    if name.len() > MAX_NODE_NAME_LEN
        || !valid_first
        || !name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
    {
        return Err(TransportError::InvalidNodeName);
    }
    Ok(())
}

/// `zid` must be the session id as zenoh prints it (1–32 hexadecimal digits).
/// # Errors
///
/// [`TransportError::InvalidNodeName`] or [`TransportError::InvalidGraphId`].
pub fn node_liveliness_key(
    domain_id: u32,
    zid: &str,
    node_id: u64,
    node_name: &str,
) -> Result<String, TransportError> {
    validate_node_name(node_name)?;
    validate_graph_zid(zid)?;
    Ok(format!(
        "@ros2_lv/{domain_id}/{zid}/{node_id}/{node_id}/NN/%/%/{node_name}"
    ))
}

/// Uses the topic's domain and type support and [`GRAPH_QOS`]. As with
/// [`RosTopic::key_expr`], custom type support is the caller's responsibility.
/// # Errors
///
/// [`TransportError::InvalidNodeName`], [`TransportError::InvalidGraphId`],
/// or [`TransportError::GraphKeyTooLarge`] if key allocation fails.
pub fn publisher_liveliness_key(
    zid: &str,
    node_id: u64,
    entity_id: u64,
    node_name: &str,
    topic: &RosTopic,
) -> Result<String, TransportError> {
    validate_node_name(node_name)?;
    validate_graph_zid(zid)?;
    if entity_id == 0 {
        return Err(TransportError::InvalidGraphId);
    }
    let mut key = format!(
        "@ros2_lv/{}/{zid}/{node_id}/{entity_id}/MP/%/%/{node_name}/%",
        topic.domain_id
    );
    let extra = topic
        .topic
        .len()
        .checked_add(topic.support.mangled_name.len())
        .and_then(|len| len.checked_add(topic.support.type_hash.len()))
        .and_then(|len| len.checked_add(GRAPH_QOS.len() + 3))
        .ok_or(TransportError::GraphKeyTooLarge)?;
    key.try_reserve_exact(extra)
        .map_err(|_| TransportError::GraphKeyTooLarge)?;
    for (index, segment) in topic.topic.split('/').enumerate() {
        if index != 0 {
            key.push('%');
        }
        key.push_str(segment);
    }
    for segment in [
        topic.support.mangled_name,
        topic.support.type_hash,
        GRAPH_QOS,
    ] {
        key.push('/');
        key.push_str(segment);
    }
    Ok(key)
}

fn validate_graph_zid(zid: &str) -> Result<(), TransportError> {
    if zid.is_empty() || zid.len() > 32 || !zid.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err(TransportError::InvalidGraphId);
    }
    Ok(())
}

fn next_graph_id(counter: &AtomicU64) -> Result<u64, TransportError> {
    counter
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
        .map_err(|_| TransportError::GraphIdsExhausted)
}

/// Two queued samples bound hand-off memory; one additional put may be in flight.
const HANDOFF_DEPTH: usize = 2;

#[derive(Debug)]
struct Sample {
    payload: Vec<u8>,
    attachment: [u8; ATTACHMENT_LEN],
}

#[derive(Debug, Default)]
struct HandoffState {
    accepted: AtomicU64,
    first_error: Mutex<Option<String>>,
    failed: AtomicBool,
}

impl HandoffState {
    fn first_error(&self) -> Option<String> {
        self.first_error
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

fn run_handoff(
    rx: Receiver<Sample>,
    shared: &HandoffState,
    mut put: impl FnMut(Sample) -> Result<(), String>,
) {
    while let Ok(sample) = rx.recv() {
        if let Err(error) = put(sample) {
            let mut first_error = shared
                .first_error
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if first_error.is_none() {
                *first_error = Some(error);
            }
            drop(first_error);
            shared.failed.store(true, Ordering::Release);
            break;
        }
        let _ = shared
            .accepted
            .fetch_update(Ordering::Release, Ordering::Relaxed, |count| {
                Some(count.saturating_add(1))
            });
    }
}

/// The type-support identity `rmw_zenoh_cpp` puts in a key expression.
///
/// All **three** fields are **measured**, not derived: see the
/// [module docs](self).
///
/// **Unvalidated, and this is the widest hole in the key.** This is a plain
/// `pub struct` with three `pub` fields and no constructor, so a caller may
/// build one containing anything. [`RosTopic::new`] guards the **topic**
/// segment only; `mangled_name` and `type_hash` reach
/// [`RosTopic::key_expr`]'s output unchecked, so
/// `RosTypeSupport { mangled_name: "**", .. }` yields a key expression whose
/// third segment is a zenoh **wildcard**. What zenoh does with such a
/// declaration is **not measured here**. The three constants in this module
/// ([`GRID_MAP`], [`POINT_CLOUD2`], [`DIAGNOSTIC_ARRAY`]) are the supported
/// path; a value built by hand has no verdict from anything in this crate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RosTypeSupport {
    /// The ROS 2 type name, e.g. `grid_map_msgs/msg/GridMap`.
    pub type_name: &'static str,
    /// The DDS-mangled name used in the key, e.g.
    /// `grid_map_msgs::msg::dds_::GridMap_`.
    pub mangled_name: &'static str,
    /// The full `RIHS01_…` type-description hash segment.
    pub type_hash: &'static str,
}

/// `grid_map_msgs/msg/GridMap`.
///
/// Captured from ROS 2 Jazzy with `rmw_zenoh_cpp` 0.2.0.
/// `RMW_IMPLEMENTATION=rmw_zenoh_cpp` (Jazzy, `rmw_zenoh_cpp` 0.2.0).
pub const GRID_MAP: RosTypeSupport = RosTypeSupport {
    type_name: "grid_map_msgs/msg/GridMap",
    mangled_name: "grid_map_msgs::msg::dds_::GridMap_",
    type_hash: "RIHS01_343b0e72887541beda6b035cc053f2d6fffaad9d6dcb2773c15a808dfca31fde",
};

/// `sensor_msgs/msg/PointCloud2`.
///
/// Captured from
/// `ros2 topic pub /kx_pc sensor_msgs/msg/PointCloud2 "{}"`, same session.
pub const POINT_CLOUD2: RosTypeSupport = RosTypeSupport {
    type_name: "sensor_msgs/msg/PointCloud2",
    mangled_name: "sensor_msgs::msg::dds_::PointCloud2_",
    type_hash: "RIHS01_9198cabf7da3796ae6fe19c4cb3bdd3525492988c70522628af5daa124bae2b5",
};

/// `diagnostic_msgs/msg/DiagnosticArray`.
pub const DIAGNOSTIC_ARRAY: RosTypeSupport = RosTypeSupport {
    type_name: "diagnostic_msgs/msg/DiagnosticArray",
    mangled_name: "diagnostic_msgs::msg::dds_::DiagnosticArray_",
    type_hash: "RIHS01_5a8a36efb05fb25070fa0fb3810290c0e6cd4862b54a8fb975a1ee8dc55a333e",
};

/// The type support for a message variant.
#[must_use]
pub const fn type_support_for(message: &RosMessage) -> RosTypeSupport {
    match message {
        RosMessage::GridMap(_) => GRID_MAP,
        RosMessage::PointCloud2(_) => POINT_CLOUD2,
        RosMessage::DiagnosticArray(_) => DIAGNOSTIC_ARRAY,
    }
}

/// A refusal from the transport.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum TransportError {
    /// Node names must match `[A-Za-z_][A-Za-z0-9_]*`, and at most 255 bytes.
    #[error("invalid ROS node name: expected [A-Za-z_][A-Za-z0-9_]*, 1–255 ASCII bytes")]
    InvalidNodeName,
    /// A graph zid is malformed or publisher entity id zero was requested.
    #[error("invalid graph id: expected a zenoh hexadecimal zid and nonzero publisher entity id")]
    InvalidGraphId,
    /// A graph id counter cannot advance without reusing an id.
    #[error("ROS graph ids exhausted")]
    GraphIdsExhausted,
    /// A publisher token's key length or allocation cannot be represented.
    #[error("ROS graph key too large to allocate")]
    GraphKeyTooLarge,
    /// The topic name is not usable in a key expression.
    #[error("invalid ROS topic {topic:?}: {what}")]
    InvalidTopic {
        /// The offending name.
        topic: String,
        /// Why it was refused.
        what: &'static str,
    },
    /// The zenoh session could not be opened or configured.
    #[error("zenoh session: {0}")]
    Session(String),
    /// A publisher or graph token could not be declared.
    #[error("declare publisher on {key}: {source_text}")]
    Declare {
        /// The key expression that was refused.
        key: String,
        /// The transport's error message.
        source_text: String,
    },
}

/// A ROS 2 topic, its domain and its type — everything the key needs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RosTopic {
    domain_id: u32,
    /// Stored **without** a leading `/`, which is how it appears in the key.
    topic: String,
    support: RosTypeSupport,
}

impl RosTopic {
    /// A topic on `domain_id` carrying `support`'s type.
    ///
    /// # Errors
    ///
    /// [`TransportError::InvalidTopic`] when the name is empty, when it holds
    /// a character that would make the key a zenoh **wildcard** (`*`, `?`,
    /// `#`, `$`) and so publish onto keys the caller did not name, when it
    /// holds whitespace or a control character, or when it has an empty
    /// segment (`a//b`, or a trailing `/`).
    ///
    /// **What it does not check, and what that costs.** This is a *key
    /// expression* guard, not a ROS 2 topic-name guard: `/1dem`, `/dem-1`
    /// and `/dem` in non-ASCII are accepted here and yield keys no `rclpy`
    /// or `rclcpp` subscriber can subscribe to, because ROS 2's own name
    /// rules refuse them at the subscriber. The cost is **silence** — the
    /// same class as a stale [`RosTypeSupport::type_hash`] — not a refusal
    /// and not a crash. Two of the four key segments come from
    /// [`RosTypeSupport`] and are not guarded at all; see that type.
    ///
    /// ```
    /// use auga_io::ros::transport::{DIAGNOSTIC_ARRAY, RosTopic};
    ///
    /// let t = RosTopic::new(0, "/health", DIAGNOSTIC_ARRAY).unwrap();
    /// assert_eq!(
    ///     t.key_expr(),
    ///     "0/health/diagnostic_msgs::msg::dds_::DiagnosticArray_/\
    ///      RIHS01_5a8a36efb05fb25070fa0fb3810290c0e6cd4862b54a8fb975a1ee8dc55a333e"
    /// );
    /// assert!(RosTopic::new(0, "/he*lth", DIAGNOSTIC_ARRAY).is_err());
    /// assert!(RosTopic::new(0, "/", DIAGNOSTIC_ARRAY).is_err());
    /// ```
    pub fn new(
        domain_id: u32,
        topic: &str,
        support: RosTypeSupport,
    ) -> Result<Self, TransportError> {
        let trimmed = topic.strip_prefix('/').unwrap_or(topic);
        let refuse = |what: &'static str| TransportError::InvalidTopic {
            topic: topic.to_owned(),
            what,
        };
        if trimmed.is_empty() {
            return Err(refuse("empty"));
        }
        if trimmed
            .chars()
            .any(|c| matches!(c, '*' | '?' | '#' | '$' | '@'))
        {
            return Err(refuse(
                "contains a zenoh wildcard or verbatim marker (* ? # $ @)",
            ));
        }
        if trimmed.chars().any(|c| c.is_whitespace() || c.is_control()) {
            return Err(refuse("contains whitespace or a control character"));
        }
        if trimmed.split('/').any(str::is_empty) {
            return Err(refuse("has an empty path segment"));
        }
        Ok(Self {
            domain_id,
            topic: trimmed.to_owned(),
            support,
        })
    }

    /// The ROS domain id.
    #[must_use]
    pub const fn domain_id(&self) -> u32 {
        self.domain_id
    }

    /// The topic name as it appears in the key — no leading `/`.
    #[must_use]
    pub fn topic(&self) -> &str {
        &self.topic
    }

    /// The type support.
    #[must_use]
    pub const fn type_support(&self) -> RosTypeSupport {
        self.support
    }

    /// The zenoh key expression `rmw_zenoh_cpp` subscribes to.
    #[must_use]
    pub fn key_expr(&self) -> String {
        format!(
            "{}/{}/{}/{}",
            self.domain_id, self.topic, self.support.mangled_name, self.support.type_hash
        )
    }
}

/// Where a sample's `source_timestamp` comes from.
///
/// The attachment field is Unix-epoch nanoseconds, which is **not** a session
/// [`Timestamp`](auga_core::Timestamp): it is transport bookkeeping consumed
/// by `rmw_zenoh_cpp`, and nothing in a published *message* is derived from
/// it. [`Fixed`](Self::Fixed) pins the identifier for reproducible tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SourceTimestamp {
    /// Read [`SystemTime::now`] at publish time. The only wall-clock read in
    /// this crate's ROS module.
    HostClock,
    /// A fixed value, in nanoseconds since the Unix epoch.
    Fixed(i64),
}

/// Builds the current 33-byte `rmw_zenoh_cpp` attachment.
///
/// The layout is defined by the pinned Jazzy `rmw_zenoh_cpp` 0.2.11
/// attachment helper: two little-endian `i64` values, then byte `16` and the
/// 16-byte GID. See the [module docs](self) for compatibility and provenance.
///
/// ```
/// use auga_io::ros::transport::{ATTACHMENT_LEN, rmw_attachment};
///
/// let a = rmw_attachment(251, 1_788_267_099_550_491_513, &[0xAB; 16]);
/// assert_eq!(a.len(), ATTACHMENT_LEN);
/// assert_eq!(i64::from_le_bytes(a[0..8].try_into().unwrap()), 251);
/// assert_eq!(
///     i64::from_le_bytes(a[8..16].try_into().unwrap()),
///     1_788_267_099_550_491_513
/// );
/// assert_eq!(a[16], 0x10);
/// assert_eq!(&a[17..33], &[0xAB; 16]);
/// ```
#[must_use]
pub fn rmw_attachment(
    sequence_number: i64,
    source_timestamp_nanos: i64,
    source_gid: &[u8; 16],
) -> [u8; ATTACHMENT_LEN] {
    let mut out = [0_u8; ATTACHMENT_LEN];
    let bytes = sequence_number
        .to_le_bytes()
        .into_iter()
        .chain(source_timestamp_nanos.to_le_bytes())
        .chain(core::iter::once(16))
        .chain(source_gid.iter().copied());
    for (slot, byte) in out.iter_mut().zip(bytes) {
        *slot = byte;
    }
    out
}

/// One open zenoh session, shared by every publisher declared from it.
///
/// The session is opened from a caller-supplied [`zenoh::Config`]. **No
/// router address appears anywhere in this crate**: pass one in the config,
/// which is where a deployment's endpoints belong.
#[derive(Debug, Clone)]
pub struct RosSession {
    session: zenoh::Session,
    domain_id: u32,
    declaration_counter: Arc<AtomicU64>,
    node_counter: Arc<AtomicU64>,
}

impl RosSession {
    /// Opens a session on `domain_id` with `config`.
    ///
    /// Opening waits on the network, outside [`RosPublisher::try_publish`].
    ///
    /// # Errors
    ///
    /// [`TransportError::Session`] if zenoh refuses the configuration or the
    /// session cannot be established.
    pub fn open(config: zenoh::Config, domain_id: u32) -> Result<Self, TransportError> {
        let session = zenoh::open(config)
            .wait()
            .map_err(|e| TransportError::Session(e.to_string()))?;
        Ok(Self {
            session,
            domain_id,
            declaration_counter: Arc::new(AtomicU64::new(0)),
            node_counter: Arc::new(AtomicU64::new(0)),
        })
    }

    /// Opens a session configured from the environment.
    ///
    /// Reads the JSON, JSON5 or YAML file named by `ZENOH_CONFIG`; see
    /// [`zenoh::Config::from_env`]. Use this when endpoints belong in deployment
    /// configuration rather than code.
    ///
    /// # Errors
    ///
    /// [`TransportError::Session`] as [`open`](Self::open), and also when the
    /// environment names a configuration zenoh cannot parse.
    pub fn open_from_env(domain_id: u32) -> Result<Self, TransportError> {
        let config =
            zenoh::Config::from_env().map_err(|e| TransportError::Session(e.to_string()))?;
        Self::open(config, domain_id)
    }

    /// The ROS domain id every [`RosTopic`] built by
    /// [`declare`](Self::declare) is placed on.
    #[must_use]
    pub const fn domain_id(&self) -> u32 {
        self.domain_id
    }

    /// The session's zenoh id, zero-padded to 16 bytes.
    ///
    /// Publishers derive their own attachment GID from this identity and a
    /// declaration counter shared by clones of this session. The derivation
    /// hashes `b"auga ros publisher gid\0"`, these 16 bytes, and the counter's
    /// little-endian bytes with blake3, taking the first 16 digest bytes.
    #[must_use]
    pub fn source_gid(&self) -> [u8; 16] {
        let mut gid = [0_u8; 16];
        for (slot, byte) in gid.iter_mut().zip(self.session.zid().to_le_bytes()) {
            *slot = byte;
        }
        gid
    }

    /// The underlying session, for callers that need zenoh directly.
    #[must_use]
    pub const fn zenoh(&self) -> &zenoh::Session {
        &self.session
    }

    /// Announces a root-namespace, root-enclave ROS node until handle drop.
    ///
    /// Node ids start at zero and are shared by session clones, separately
    /// from the publisher GID counter. Publishers have per-node entity ids
    /// starting at one; declaring nodes never consumes a GID declaration.
    /// # Errors
    ///
    /// Invalid names, exhausted graph ids, or [`TransportError::Declare`]
    /// if zenoh refuses the node token.
    pub fn declare_node(&self, name: &str) -> Result<RosNode, TransportError> {
        validate_node_name(name)?;
        let id = next_graph_id(&self.node_counter)?;
        let key = node_liveliness_key(self.domain_id, &self.session.zid().to_string(), id, name)?;
        let token = self
            .session
            .liveliness()
            .declare_token(key.as_str())
            .wait()
            .map_err(|error| TransportError::Declare {
                key,
                source_text: error.to_string(),
            })?;
        Ok(RosNode {
            session: self.clone(),
            id,
            name: name.to_owned(),
            entity_counter: AtomicU64::new(1),
            _token: token,
        })
    }

    /// Declares a publisher for `topic`.
    ///
    /// # Errors
    ///
    /// [`TransportError::Declare`] when zenoh refuses the key expression or
    /// the declaration, or when the publisher thread cannot be spawned.
    pub fn declare(&self, topic: &RosTopic) -> Result<ZenohRosPublisher, TransportError> {
        let key = topic.key_expr();
        let publisher = self
            .session
            .declare_publisher(key.clone())
            .congestion_control(CongestionControl::Drop)
            .wait()
            .map_err(|e| TransportError::Declare {
                key: key.clone(),
                source_text: e.to_string(),
            })?;
        let n = self.declaration_counter.fetch_add(1, Ordering::Relaxed);
        let mut hash = blake3::Hasher::new();
        hash.update(b"auga ros publisher gid\0");
        hash.update(&self.source_gid());
        hash.update(&n.to_le_bytes());
        let mut source_gid = [0_u8; 16];
        for (slot, byte) in source_gid.iter_mut().zip(hash.finalize().as_bytes()) {
            *slot = *byte;
        }
        ZenohRosPublisher::spawn_handoff(key, topic.type_support(), source_gid, move |sample| {
            publisher
                .put(sample.payload)
                .attachment(sample.attachment.to_vec())
                .wait()
                .map_err(|error| error.to_string())
        })
    }

    /// Declares a publisher on `topic_name` for the type `message` is.
    ///
    /// # Errors
    ///
    /// As [`RosTopic::new`] and [`declare`](Self::declare).
    pub fn declare_for(
        &self,
        topic_name: &str,
        message: &RosMessage,
    ) -> Result<ZenohRosPublisher, TransportError> {
        let topic = RosTopic::new(self.domain_id, topic_name, type_support_for(message))?;
        self.declare(&topic)
    }

    /// Closes the session.
    ///
    /// # Errors
    ///
    /// [`TransportError::Session`] if zenoh reports a failure while closing.
    pub fn close(self) -> Result<(), TransportError> {
        self.session
            .close()
            .wait()
            .map_err(|e| TransportError::Session(e.to_string()))
    }
}

/// An announced ROS node in the root namespace and enclave.
///
/// Owns its node token; dropping the handle withdraws it. Its publishers
/// independently own their publisher tokens and must be finished or dropped
/// to withdraw those tokens. Closing the session withdraws both kinds.
#[derive(Debug)]
pub struct RosNode {
    session: RosSession,
    id: u64,
    name: String,
    entity_counter: AtomicU64,
    _token: zenoh::liveliness::LivelinessToken,
}

impl RosNode {
    /// # Errors
    ///
    /// [`TransportError::Declare`] on a domain mismatch or a failed
    /// declaration, or a graph key/id error. Failure drops any partial token.
    pub fn declare(&self, topic: &RosTopic) -> Result<ZenohRosPublisher, TransportError> {
        if topic.domain_id != self.session.domain_id {
            return Err(TransportError::Declare {
                key: topic.key_expr(),
                source_text: "topic and node ROS domains differ".to_owned(),
            });
        }
        let entity_id = next_graph_id(&self.entity_counter)?;
        let key = publisher_liveliness_key(
            &self.session.session.zid().to_string(),
            self.id,
            entity_id,
            &self.name,
            topic,
        )?;
        let token = self
            .session
            .session
            .liveliness()
            .declare_token(key.as_str())
            .wait()
            .map_err(|error| TransportError::Declare {
                key,
                source_text: error.to_string(),
            })?;
        let mut publisher = self.session.declare(topic)?;
        publisher.graph_token = Some(token);
        Ok(publisher)
    }
}

/// A [`RosPublisher`] over one zenoh key.
///
/// One publisher carries one topic and therefore one message type; a
/// [`RosMessage`] of another variant is refused rather than published under
/// the wrong type hash.
#[derive(Debug)]
pub struct ZenohRosPublisher {
    graph_token: Option<zenoh::liveliness::LivelinessToken>,
    sender: Option<SyncSender<Sample>>,
    worker: Option<JoinHandle<()>>,
    shared: Arc<HandoffState>,
    handed_off: u64,
    key: String,
    support: RosTypeSupport,
    source_gid: [u8; 16],
    source_timestamp: SourceTimestamp,
    sequence_number: i64,
}

impl ZenohRosPublisher {
    fn spawn_handoff(
        key: String,
        support: RosTypeSupport,
        source_gid: [u8; 16],
        put: impl FnMut(Sample) -> Result<(), String> + Send + 'static,
    ) -> Result<Self, TransportError> {
        let (sender, rx) = mpsc::sync_channel(HANDOFF_DEPTH);
        let shared = Arc::new(HandoffState::default());
        let worker_shared = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("auga-ros-pub".to_owned())
            .spawn(move || run_handoff(rx, &worker_shared, put))
            .map_err(|error| TransportError::Declare {
                key: key.clone(),
                source_text: error.to_string(),
            })?;
        Ok(Self {
            graph_token: None,
            sender: Some(sender),
            worker: Some(worker),
            shared,
            handed_off: 0,
            key,
            support,
            source_gid,
            source_timestamp: SourceTimestamp::HostClock,
            sequence_number: 0,
        })
    }

    /// The key expression samples are published on.
    #[must_use]
    pub fn key_expr(&self) -> &str {
        &self.key
    }

    /// The declared type support.
    #[must_use]
    pub const fn type_support(&self) -> RosTypeSupport {
        self.support
    }

    /// Puts accepted by zenoh without error since declaration.
    ///
    /// Counted by the publisher thread; may lag successful hand-offs.
    ///
    /// This counts **accepted** puts, not deliveries: see the module docs on
    /// what `CongestionControl::Drop` does and does not report.
    #[must_use]
    pub fn published(&self) -> u64 {
        self.shared.accepted.load(Ordering::Acquire)
    }

    /// Whether this publisher can report a congestion drop — **`false`**,
    /// always, and that is the point of the method.
    ///
    /// Queue-full hand-off refusals return [`PublishError::WouldBlock`] and
    /// increment [`SinkStats::dropped`](crate::ros::sink::SinkStats::dropped).
    /// Zenoh's own [`CongestionControl::Drop`] discards inside the transport
    /// still carry no signal, so this method remains false. A caller building
    /// [`sink_status`](crate::ros::diagnostics::sink_status) can expose that
    /// caveat on the health topic as `congestion_drops_uncounted`.
    ///
    /// It is deliberately an inherent method and **not** a
    /// [`RosPublisher`] method: lifting it to the seam is what would let a
    /// *generic* caller — [`sink_status`](crate::ros::diagnostics::sink_status)
    /// itself — publish the caveat without knowing its publisher's type, and
    /// that is a seam change and a separate increment. Until then the caveat
    /// is available only to a caller that knows what it is holding.
    #[must_use]
    pub const fn reports_congestion_drops(&self) -> bool {
        false
    }

    /// The `source_gid` this publisher stamps into every attachment.
    #[must_use]
    pub const fn source_gid(&self) -> [u8; 16] {
        self.source_gid
    }

    /// Replaces the `source_timestamp` policy. Default
    /// [`SourceTimestamp::HostClock`].
    pub const fn set_source_timestamp(&mut self, policy: SourceTimestamp) {
        self.source_timestamp = policy;
    }

    /// The next attachment this publisher would emit, without publishing.
    ///
    /// Exposed because the attachment is the part a peer aborts on, so a callers can print the exact bytes that go on the wire.
    ///
    /// # Errors
    ///
    /// [`PublishError::Failed`] when [`SourceTimestamp::HostClock`] is in
    /// force and the host clock is before the Unix epoch.
    pub fn next_attachment(&self) -> Result<[u8; ATTACHMENT_LEN], PublishError> {
        Ok(rmw_attachment(
            self.sequence_number,
            self.source_timestamp_nanos()?,
            &self.source_gid,
        ))
    }

    fn source_timestamp_nanos(&self) -> Result<i64, PublishError> {
        match self.source_timestamp {
            SourceTimestamp::Fixed(v) => Ok(v),
            SourceTimestamp::HostClock => {
                let since = SystemTime::now().duration_since(UNIX_EPOCH).map_err(|e| {
                    PublishError::Failed(format!("host clock precedes the Unix epoch: {e}"))
                })?;
                i64::try_from(since.as_nanos()).map_err(|_| {
                    PublishError::Failed(
                        "host clock does not fit an i64 nanosecond attachment field".to_owned(),
                    )
                })
            }
        }
    }

    /// Publishes an **already-encoded** CDR payload on this publisher's key,
    /// with the next attachment.
    ///
    /// This is what [`try_publish`](RosPublisher::try_publish) calls once it has bytes. It is public for two reasons: a caller holding a payload from elsewhere should not have to re-encode it, and a malformed-body **control** has to put bytes on the wire that [`cdr::encode`] would never produce.
    ///
    /// **`payload` is not validated.** A body `rmw_zenoh_cpp` cannot
    /// deserialise aborts the subscribing process (see the module docs), so a
    /// caller using this entry point owns that risk.
    ///
    /// # Errors
    ///
    /// [`PublishError::WouldBlock`] when the hand-off queue is full; the
    /// sequence number is not consumed. [`PublishError::Failed`] on a clock
    /// failure or a prior zenoh put error. Put errors are reported one call
    /// late, after the thread records them; later calls keep failing.
    pub fn publish_encoded(&mut self, payload: Vec<u8>) -> Result<(), PublishError> {
        self.handoff(payload, false)
    }

    /// Hands already-encoded CDR to the publisher thread, waiting for queue space.
    ///
    /// For offline replay, outside the integrator path. Payload is unvalidated,
    /// as in [`publish_encoded`](Self::publish_encoded). Success means hand-off,
    /// not an accepted put or subscriber delivery.
    ///
    /// # Errors
    ///
    /// [`PublishError::Failed`] for a clock failure, a prior put error, or a
    /// stopped publisher thread. Put errors remain sticky.
    pub fn publish_encoded_blocking(&mut self, payload: Vec<u8>) -> Result<(), PublishError> {
        self.handoff(payload, true)
    }

    fn thread_error(&self) -> PublishError {
        self.shared.first_error().map_or_else(
            || PublishError::Failed("publisher thread ended".to_owned()),
            |error| {
                PublishError::Failed(format!("zenoh put on {} failed earlier: {error}", self.key))
            },
        )
    }

    fn handoff(&mut self, payload: Vec<u8>, blocking: bool) -> Result<(), PublishError> {
        if self.shared.failed.load(Ordering::Acquire) {
            return Err(self.thread_error());
        }
        let sample = Sample {
            payload,
            attachment: self.next_attachment()?,
        };
        let Some(sender) = &self.sender else {
            return Err(self.thread_error());
        };
        if blocking {
            sender.send(sample).map_err(|_| self.thread_error())?;
        } else {
            match sender.try_send(sample) {
                Ok(()) => {}
                Err(TrySendError::Full(_)) => return Err(PublishError::WouldBlock),
                Err(TrySendError::Disconnected(_)) => return Err(self.thread_error()),
            }
        }
        self.sequence_number = self.sequence_number.wrapping_add(1);
        self.handed_off = self.handed_off.saturating_add(1);
        Ok(())
    }

    /// Waits until all hand-offs have completed, the thread stops, or a sleep
    /// budget of `timeout` is spent.
    ///
    /// Returns true only if every handed-off sample was accepted by zenoh.
    /// Returns false once the budget is spent or if the thread stops with
    /// unaccepted samples. The budget counts requested sleeps of at most 1 ms
    /// and reads no clock, so the real wait can exceed `timeout` by scheduler
    /// overshoot and the time spent checking.
    #[must_use]
    pub fn drain(&self, timeout: Duration) -> bool {
        let mut remaining = timeout;
        loop {
            if self.published() == self.handed_off {
                return true;
            }
            if self.worker.as_ref().is_none_or(JoinHandle::is_finished) {
                return self.published() == self.handed_off;
            }
            if remaining.is_zero() {
                return false;
            }
            let pause = remaining.min(Duration::from_millis(1));
            thread::sleep(pause);
            remaining = remaining.saturating_sub(pause);
        }
    }

    /// Closes the hand-off queue, joins its thread, and returns accepted puts.
    ///
    /// # Errors
    ///
    /// [`PublishError::Failed`] with the first put error, or
    /// `"publisher thread panicked"` if the thread panicked.
    pub fn finish(mut self) -> Result<u64, PublishError> {
        self.sender.take();
        if let Some(worker) = self.worker.take() {
            worker
                .join()
                .map_err(|_| PublishError::Failed("publisher thread panicked".to_owned()))?;
        }
        if let Some(error) = self.shared.first_error() {
            return Err(PublishError::Failed(error));
        }
        Ok(self.published())
    }
}

/// Closes the queue before joining the publisher thread, ignoring join errors.
///
/// At most `HANDOFF_DEPTH + 1` puts remain. Each has zenoh's drop-wait bounds,
/// except for the existing unbounded pipeline mutex; see the module docs.
impl Drop for ZenohRosPublisher {
    fn drop(&mut self) {
        self.sender.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        self.graph_token.take();
    }
}

impl RosPublisher for ZenohRosPublisher {
    fn try_publish(&mut self, message: &RosMessage) -> Result<(), PublishError> {
        let support = type_support_for(message);
        if support.type_hash != self.support.type_hash {
            return Err(PublishError::Failed(format!(
                "publisher on {} carries {}, refusing a {}",
                self.key, self.support.type_name, support.type_name
            )));
        }
        let payload = cdr::encode(message)
            .map_err(|e| PublishError::Encode(format!("CDR encode for {}: {e}", self.key)))?;
        self.publish_encoded(payload)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ros::msg::{
        DiagnosticArray, Float32MultiArray, GridMap, GridMapInfo, Header, MultiArrayLayout, Point,
        PointCloud2, Pose, Quaternion, Time,
    };

    #[test]
    fn graph_keys_match_measured_stock_shapes_with_explicit_qos() {
        let zid = "ecedb70627d54765149038c9e1a2cda9";
        assert_eq!(GRAPH_QOS, "1:2:1,10:,:,:,,");
        assert_eq!(
            node_liveliness_key(0, zid, 0, "_ros2cli_1").unwrap(),
            "@ros2_lv/0/ecedb70627d54765149038c9e1a2cda9/0/0/NN/%/%/_ros2cli_1"
        );
        let topic = RosTopic::new(0, "/probe/cloud", POINT_CLOUD2).unwrap();
        assert_eq!(
            publisher_liveliness_key(zid, 0, 4, "_ros2cli_1", &topic).unwrap(),
            "@ros2_lv/0/ecedb70627d54765149038c9e1a2cda9/0/4/MP/%/%/_ros2cli_1/%probe%cloud/sensor_msgs::msg::dds_::PointCloud2_/RIHS01_9198cabf7da3796ae6fe19c4cb3bdd3525492988c70522628af5daa124bae2b5/1:2:1,10:,:,:,,"
        );
        let nested = RosTopic::new(7, "/auga/cloud", POINT_CLOUD2).unwrap();
        let key = publisher_liveliness_key(zid, 9, 1, "auga", &nested).unwrap();
        assert!(key.starts_with(
            "@ros2_lv/7/ecedb70627d54765149038c9e1a2cda9/9/1/MP/%/%/auga/%auga%cloud/"
        ));
        let percent = RosTopic::new(0, "/auga%/cloud", POINT_CLOUD2).unwrap();
        assert!(
            publisher_liveliness_key(zid, 0, 1, "auga", &percent)
                .unwrap()
                .contains("/%auga%%cloud/")
        );
    }

    #[test]
    fn graph_node_names_and_ids_are_refused_without_panics() {
        for name in [
            "", "1auga", "/auga", "a/b", "a-b", "a%", "a*", "a b", "a\n", "äuga",
        ] {
            assert_eq!(
                validate_node_name(name),
                Err(TransportError::InvalidNodeName)
            );
            assert_eq!(
                node_liveliness_key(0, "abc", 0, name),
                Err(TransportError::InvalidNodeName)
            );
        }
        assert!(validate_node_name(&"a".repeat(MAX_NODE_NAME_LEN)).is_ok());
        assert_eq!(
            validate_node_name(&"a".repeat(MAX_NODE_NAME_LEN + 1)),
            Err(TransportError::InvalidNodeName)
        );
        for name in ["auga", "_", "_auga_123", "Auga0"] {
            assert!(validate_node_name(name).is_ok());
        }
        let topic = RosTopic::new(0, "/auga/cloud", POINT_CLOUD2).unwrap();
        assert_eq!(
            publisher_liveliness_key("abc", 0, 0, "auga", &topic),
            Err(TransportError::InvalidGraphId)
        );
        for zid in ["", "a/b", "gg", "123456789012345678901234567890123"] {
            assert_eq!(
                node_liveliness_key(0, zid, 0, "auga"),
                Err(TransportError::InvalidGraphId)
            );
        }
        let counter = AtomicU64::new(u64::MAX - 1);
        assert_eq!(next_graph_id(&counter), Ok(u64::MAX - 1));
        assert_eq!(
            next_graph_id(&counter),
            Err(TransportError::GraphIdsExhausted)
        );
        assert_eq!(
            next_graph_id(&counter),
            Err(TransportError::GraphIdsExhausted)
        );
    }

    fn test_publisher(
        put: impl FnMut(Sample) -> Result<(), String> + Send + 'static,
    ) -> ZenohRosPublisher {
        let mut publisher = ZenohRosPublisher::spawn_handoff(
            "test/health".to_owned(),
            DIAGNOSTIC_ARRAY,
            [42; 16],
            put,
        )
        .unwrap();
        publisher.set_source_timestamp(SourceTimestamp::Fixed(123));
        publisher
    }

    fn stalled_publisher() -> (ZenohRosPublisher, mpsc::Sender<()>) {
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let mut first = Some((entered_tx, release_rx));
        let mut publisher = test_publisher(move |_| {
            if let Some((entered, release)) = first.take() {
                entered.send(()).unwrap();
                // A failed assertion must not strand Drop's join indefinitely.
                release
                    .recv_timeout(Duration::from_secs(5))
                    .map_err(|error| error.to_string())?;
            }
            Ok(())
        });
        publisher.publish_encoded(vec![0]).unwrap();
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        (publisher, release_tx)
    }

    #[test]
    fn publisher_gids_derive_from_session_and_declaration_including_session_clones() {
        let mut config = zenoh::Config::default();
        for (path, value) in [
            ("listen/endpoints", "[]"),
            ("connect/endpoints", "[]"),
            ("scouting/multicast/enabled", "false"),
            ("scouting/gossip/enabled", "false"),
        ] {
            config.insert_json5(path, value).unwrap();
        }
        let session = RosSession::open(config, 0).unwrap();
        let topic = RosTopic::new(0, "/health", DIAGNOSTIC_ARRAY).unwrap();
        let first = session.declare(&topic).unwrap();
        let second = session.clone().declare(&topic).unwrap();
        assert_ne!(first.source_gid(), second.source_gid());
        for (n, mut publisher) in [(0_u64, first), (1_u64, second)] {
            let input = [
                b"auga ros publisher gid\0".as_slice(),
                &session.source_gid(),
                &n.to_le_bytes(),
            ]
            .concat();
            let hash = blake3::hash(&input);
            assert_eq!(publisher.source_gid().as_slice(), &hash.as_bytes()[..16]);
            assert_eq!(
                &publisher.next_attachment().unwrap()[17..],
                &publisher.source_gid()
            );
            publisher.publish_encoded_blocking(vec![0]).unwrap();
            assert_eq!(publisher.finish().unwrap(), 1);
        }
        session.close().unwrap();
    }

    #[test]
    fn full_handoff_refuses_without_consuming_sequence_and_recovers_after_drain() {
        let (mut publisher, release) = stalled_publisher();
        for _ in 0..HANDOFF_DEPTH {
            publisher.publish_encoded(vec![1]).unwrap();
        }
        let next = publisher.next_attachment().unwrap();
        assert_eq!(publisher.sequence_number, 3);
        assert_eq!(publisher.published(), 0);
        assert_eq!(
            publisher.publish_encoded(vec![2]),
            Err(PublishError::WouldBlock)
        );
        assert_eq!(publisher.next_attachment().unwrap(), next);
        assert!(!publisher.drain(Duration::ZERO));
        release.send(()).unwrap();
        assert!(publisher.drain(Duration::from_secs(5)));
        publisher.publish_encoded(vec![3]).unwrap();
        assert_eq!(publisher.finish().unwrap(), 4);
    }

    #[test]
    fn put_error_is_reported_by_next_call_and_stays_failed() {
        let mut publisher = test_publisher(|_| Err("injected put error".to_owned()));
        publisher.publish_encoded(vec![]).unwrap();
        assert!(!publisher.drain(Duration::from_secs(5)));
        for _ in 0..3 {
            assert_eq!(
                publisher.publish_encoded(vec![]),
                Err(PublishError::Failed(
                    "zenoh put on test/health failed earlier: injected put error".to_owned()
                ))
            );
        }
        assert!(matches!(
            publisher.publish_encoded_blocking(vec![]),
            Err(PublishError::Failed(error)) if error.contains("injected put error")
        ));
        assert_eq!(publisher.sequence_number, 1);
        assert_eq!(publisher.published(), 0);
        assert_eq!(
            publisher.finish(),
            Err(PublishError::Failed("injected put error".to_owned()))
        );
    }

    #[test]
    fn finish_counts_successful_handoffs_and_preserves_sample_order() {
        let mut expected = 0_i64;
        let mut publisher = test_publisher(move |sample| {
            assert_eq!(sample.payload, vec![u8::try_from(expected).unwrap()]);
            assert_eq!(sample.attachment, rmw_attachment(expected, 123, &[42; 16]));
            expected += 1;
            Ok(())
        });
        for n in 0..9 {
            publisher.publish_encoded_blocking(vec![n]).unwrap();
        }
        assert_eq!(publisher.finish().unwrap(), 9);
    }

    #[test]
    fn sink_counts_this_publishers_full_handoff_as_dropped() {
        use crate::ros::sink::{EmitOutcome, RosSink};
        use auga_core::{ProductKind, Rate, Timestamp};

        let (mut publisher, release) = stalled_publisher();
        for _ in 0..HANDOFF_DEPTH {
            publisher.publish_encoded(vec![]).unwrap();
        }
        let mut sink = RosSink::new(
            "health",
            ProductKind::Health,
            Rate::from_hz(2.0).unwrap(),
            publisher,
        );
        let message = RosMessage::DiagnosticArray(DiagnosticArray {
            header: Header {
                stamp: Time { sec: 0, nanosec: 0 },
                frame_id: "map".to_owned(),
            },
            status: vec![],
        });
        assert_eq!(
            sink.offer(&message, Timestamp::ORIGIN),
            EmitOutcome::Dropped
        );
        assert_eq!(sink.stats().dropped, 1);
        assert_eq!(sink.stats().transport_failures, 0);
        assert!(sink.stats().accounts_for_every_offer());
        assert_eq!(sink.publisher().sequence_number, 3);
        release.send(()).unwrap();
        assert!(sink.publisher().drain(Duration::from_secs(5)));
    }

    #[test]
    fn type_and_cdr_checks_precede_sticky_put_error() {
        let mut publisher = test_publisher(|_| Err("put failed".to_owned()));
        publisher.publish_encoded(vec![]).unwrap();
        assert!(!publisher.drain(Duration::from_secs(5)));
        let invalid = RosMessage::DiagnosticArray(DiagnosticArray {
            header: Header {
                stamp: Time { sec: 0, nanosec: 0 },
                frame_id: "bad\0frame".to_owned(),
            },
            status: vec![],
        });
        publisher.support = POINT_CLOUD2;
        assert!(matches!(
            publisher.try_publish(&invalid),
            Err(PublishError::Failed(error)) if error.contains("refusing a diagnostic_msgs")
        ));
        publisher.support = DIAGNOSTIC_ARRAY;
        assert!(matches!(
            publisher.try_publish(&invalid),
            Err(PublishError::Encode(error)) if error.starts_with("CDR encode for test/health:")
        ));
        assert_eq!(publisher.sequence_number, 1);
    }

    #[test]
    fn finish_reports_thread_panic() {
        let mut publisher = test_publisher(|_| panic!("injected worker panic"));
        publisher.publish_encoded(vec![]).unwrap();
        assert!(!publisher.drain(Duration::from_secs(5)));
        assert_eq!(
            publisher.publish_encoded(vec![]),
            Err(PublishError::Failed("publisher thread ended".to_owned()))
        );
        assert_eq!(
            publisher.finish(),
            Err(PublishError::Failed("publisher thread panicked".to_owned()))
        );
    }

    #[test]
    fn drop_closes_queue_and_joins_after_queued_puts() {
        let accepted = Arc::new(AtomicU64::new(0));
        let worker_accepted = Arc::clone(&accepted);
        let mut publisher = test_publisher(move |_| {
            worker_accepted.fetch_add(1, Ordering::Relaxed);
            Ok(())
        });
        for _ in 0..7 {
            publisher.publish_encoded_blocking(vec![]).unwrap();
        }
        drop(publisher);
        assert_eq!(accepted.load(Ordering::Relaxed), 7);
    }

    /// `Drop` joins the publisher thread before it returns. The stalled
    /// worker is inside its first put, holding `release`'s receiver until
    /// that put's own 5 s bound expires (nothing is sent on `release` before
    /// `drop` returns). A worker that has been joined has dropped that
    /// receiver, so the release can no longer be delivered.
    #[test]
    fn drop_joins_a_put_still_in_flight() {
        let (publisher, release) = stalled_publisher();
        drop(publisher);
        assert!(
            release.send(()).is_err(),
            "drop returned while the publisher thread was still inside a put"
        );
    }

    /// The caveat is constant: zenoh's congestion-drop discards carry no
    /// signal, so this publisher never claims to report them.
    #[test]
    fn the_zenoh_publisher_never_claims_to_report_congestion_drops() {
        let publisher = test_publisher(|_| Ok(()));
        assert!(!publisher.reports_congestion_drops());
        assert_eq!(publisher.key_expr(), "test/health");
    }

    /// A session that reaches no network: no listener, no connection, no
    /// scouting. `id` pins its zenoh id when given.
    fn offline_config(id: Option<&str>) -> zenoh::Config {
        let mut config = zenoh::Config::default();
        for (path, value) in [
            ("listen/endpoints", "[]"),
            ("connect/endpoints", "[]"),
            ("scouting/multicast/enabled", "false"),
            ("scouting/gossip/enabled", "false"),
        ] {
            config.insert_json5(path, value).unwrap();
        }
        if let Some(id) = id {
            config.insert_json5("id", &format!("\"{id}\"")).unwrap();
        }
        config
    }

    /// The domain is carried by the topic and by the session, and a
    /// publisher declared through the session publishes on the full key
    /// (domain `7`, topic without its slash, the measured
    /// `DiagnosticArray` type segments).
    #[test]
    fn topic_session_and_publisher_report_their_domain_and_key() {
        assert_eq!(
            RosTopic::new(7, "/health", DIAGNOSTIC_ARRAY)
                .unwrap()
                .domain_id(),
            7
        );
        let session = RosSession::open(offline_config(None), 7).unwrap();
        assert_eq!(session.domain_id(), 7);
        let message = RosMessage::DiagnosticArray(DiagnosticArray {
            header: Header {
                stamp: Time { sec: 0, nanosec: 0 },
                frame_id: "map".to_owned(),
            },
            status: vec![],
        });
        let publisher = session.declare_for("/health", &message).unwrap();
        assert_eq!(
            publisher.key_expr(),
            "7/health/diagnostic_msgs::msg::dds_::DiagnosticArray_/\
             RIHS01_5a8a36efb05fb25070fa0fb3810290c0e6cd4862b54a8fb975a1ee8dc55a333e"
        );
        drop(publisher);
        session.close().unwrap();
    }

    /// The session GID is the zenoh id's little-endian bytes, zero-padded.
    /// The id is pinned in the configuration as hex `1f2e3d4c5b6a7988`, the
    /// integer `0x1f2e_3d4c_5b6a_7988`, whose little-endian bytes are written
    /// out by hand below.
    #[test]
    fn session_gid_is_the_configured_zenoh_id_in_little_endian() {
        let session = RosSession::open(offline_config(Some("1f2e3d4c5b6a7988")), 0).unwrap();
        assert_eq!(
            session.source_gid(),
            [
                0x88, 0x79, 0x6a, 0x5b, 0x4c, 0x3d, 0x2e, 0x1f, 0, 0, 0, 0, 0, 0, 0, 0
            ]
        );
        session.close().unwrap();
    }

    /// `close` closes the shared session, which every clone observes.
    #[test]
    fn close_closes_the_session_for_every_clone() {
        let session = RosSession::open(offline_config(None), 0).unwrap();
        let clone = session.clone();
        assert!(!clone.zenoh().is_closed());
        session.close().unwrap();
        assert!(clone.zenoh().is_closed());
    }

    /// The independent current-format fixture follows the pinned
    /// `rmw_zenoh_cpp` 0.2.11 attachment helper: two little-endian `i64`
    /// values, then the length-prefixed 16-byte source GID. The expected
    /// bytes are literal, not produced by `rmw_attachment`.
    #[test]
    fn attachment_matches_the_pinned_rmw_zenoh_cpp_0_2_11_contract() {
        const EXPECTED: [u8; 33] = [
            0xfe, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, // sequence_number = -2
            0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, // source_timestamp = -3
            0x10, // source_gid length
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, // GID start
            0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, // GID end
        ];
        let gid = core::array::from_fn(|i| i as u8);
        assert_eq!(rmw_attachment(-2, -3, &gid).as_slice(), EXPECTED.as_slice());
    }

    /// The three keys captured off live `rmw_zenoh_cpp` publishers on
    /// a live ROS 2 system (`ros2 topic pub /kx_{da,pc,gm} <type> "{}"` under
    /// `RMW_IMPLEMENTATION=rmw_zenoh_cpp`, read by a raw zenoh subscriber on
    /// `**`). These are the *observed* strings; the assertions below are that
    /// [`RosTopic::key_expr`] emits the same thing for the same topic.
    ///
    /// **What the comparison pins, and what it cannot.** Both sides of it are
    /// transcriptions of the *same* capture, typed into this file
    /// twice — once here and once into the three constants above. So it pins
    /// that the two transcriptions agree and that
    /// [`RosTopic::key_expr`] assembles the four segments in the right order
    /// (its control below shows the key moves with type and domain, so it is
    /// not comparing a string with itself). It does **not** pin either
    /// transcription against the installed message packages: if an upstream
    /// `RIHS01_` hash changed, **no test in this crate would fail**: measured
    /// over the **non-comment lines** of `crates/auga_io/src/ros/` and
    /// `crates/auga_io/tests/ros_*.rs`, no file there opens a path or embeds
    /// a file (the four spellings `include_str!`, `File::open`,
    /// `read_to_string` and `std::fs` — zero hits, against
    /// `crates/auga_io/tests/replay.rs`, whose two `std::fs::read` **code**
    /// lines the same search does return). **The line restriction is
    /// load-bearing, which is why it is in the sentence**: naming the four
    /// spellings here puts them in the searched files, so a search that reads
    /// comments returns this comment and the zero becomes unreachable — a
    /// mention of an instrument is an instance of it. The key would simply
    /// stop matching, and a subscriber
    /// whose own hash had moved would receive nothing on the old key. The
    /// instrument for that half is a live round trip, and it is three runs
    /// rather than one, because the example publishes one `--kind` per run
    /// and this array has three keys:
    /// `cargo run --example ros_publish --features ros -- --kind gridmap`,
    /// and the same with `--kind cloud` and `--kind health` — not this test.
    const OBSERVED: [(&str, &str); 3] = [
        (
            "kx_da",
            "0/kx_da/diagnostic_msgs::msg::dds_::DiagnosticArray_/RIHS01_5a8a36efb05fb25070fa0fb3810290c0e6cd4862b54a8fb975a1ee8dc55a333e",
        ),
        (
            "kx_pc",
            "0/kx_pc/sensor_msgs::msg::dds_::PointCloud2_/RIHS01_9198cabf7da3796ae6fe19c4cb3bdd3525492988c70522628af5daa124bae2b5",
        ),
        (
            "kx_gm",
            "0/kx_gm/grid_map_msgs::msg::dds_::GridMap_/RIHS01_343b0e72887541beda6b035cc053f2d6fffaad9d6dcb2773c15a808dfca31fde",
        ),
    ];

    #[test]
    fn the_emitted_key_equals_the_observed_key_for_all_three_types() {
        let supports = [DIAGNOSTIC_ARRAY, POINT_CLOUD2, GRID_MAP];
        for (i, (topic, observed)) in OBSERVED.iter().enumerate() {
            let t = RosTopic::new(0, &format!("/{topic}"), supports[i]).unwrap();
            assert_eq!(&t.key_expr(), observed, "type {}", supports[i].type_name);
        }
    }

    /// The control on the test above: it is not comparing a string with
    /// itself. A different type on the same topic yields a different key, and
    /// a different domain yields a different key.
    #[test]
    fn the_key_moves_with_the_type_and_with_the_domain() {
        let a = RosTopic::new(0, "/kx_da", DIAGNOSTIC_ARRAY)
            .unwrap()
            .key_expr();
        let b = RosTopic::new(0, "/kx_da", POINT_CLOUD2).unwrap().key_expr();
        let c = RosTopic::new(7, "/kx_da", DIAGNOSTIC_ARRAY)
            .unwrap()
            .key_expr();
        assert_ne!(a, b);
        assert_ne!(a, c);
        assert!(c.starts_with("7/kx_da/"));
    }

    #[test]
    fn a_leading_slash_is_stripped_and_only_one() {
        let t = RosTopic::new(0, "/a/b", DIAGNOSTIC_ARRAY).unwrap();
        assert_eq!(t.topic(), "a/b");
        assert!(t.key_expr().starts_with("0/a/b/"));
        let t = RosTopic::new(0, "a/b", DIAGNOSTIC_ARRAY).unwrap();
        assert_eq!(t.topic(), "a/b");
        // A second leading slash leaves an empty segment, which is refused.
        assert!(RosTopic::new(0, "//a", DIAGNOSTIC_ARRAY).is_err());
    }

    /// Each refusal branch this constructor has, with accepted controls
    /// beside them. **A case not listed here has no verdict from this test.**
    #[test]
    fn topic_refusals_measured_case_by_case() {
        let cases: [(&str, bool); 14] = [
            ("/health", true),
            ("health", true),
            ("/auga/dem", true),
            ("/dem_1", true),
            ("", false),
            ("/", false),
            ("//a", false),
            ("/a/", false),
            ("/a*b", false),
            ("/a?b", false),
            ("/a#b", false),
            ("/a@b", false),
            ("/a b", false),
            ("/a\nb", false),
        ];
        for (name, ok) in cases {
            assert_eq!(
                RosTopic::new(0, name, DIAGNOSTIC_ARRAY).is_ok(),
                ok,
                "topic {name:?}"
            );
        }
    }

    /// The sequence is the only changed input, and only its own eight bytes
    /// move in the current fixed-format attachment.
    #[test]
    fn a_different_sequence_number_moves_the_attachment_bytes() {
        let gid = [0_u8; 16];
        let a = rmw_attachment(1, 2, &gid);
        let b = rmw_attachment(2, 2, &gid);
        assert_ne!(a, b);
        let differ: Vec<usize> = (0..ATTACHMENT_LEN).filter(|i| a[*i] != b[*i]).collect();
        assert_eq!(differ, vec![0], "only the low sequence byte moved");
    }

    /// The frozen seam reaches the network only if this bound
    /// holds: [`DemRosSink`](crate::ros::sink::DemRosSink) implements
    /// `auga_core::Sink` for `P: RosPublisher + Send`. If
    /// `ZenohRosPublisher` were not `Send`, everything in this module would
    /// be unreachable through the seam it exists to serve, and no runtime
    /// test would say so.
    #[test]
    fn the_publisher_fits_the_frozen_sink_seam() {
        const fn accepts<P: RosPublisher + Send>() {}
        accepts::<ZenohRosPublisher>();
    }

    #[test]
    fn type_support_for_selects_all_three_variants() {
        let header = Header {
            stamp: Time { sec: 0, nanosec: 0 },
            frame_id: String::new(),
        };
        let messages = [
            (
                RosMessage::GridMap(GridMap {
                    header: header.clone(),
                    info: GridMapInfo {
                        resolution: 1.0,
                        length_x: 0.0,
                        length_y: 0.0,
                        pose: Pose {
                            position: Point {
                                x: 0.0,
                                y: 0.0,
                                z: 0.0,
                            },
                            orientation: Quaternion::identity(),
                        },
                    },
                    layers: Vec::new(),
                    basic_layers: Vec::new(),
                    data: vec![Float32MultiArray {
                        layout: MultiArrayLayout {
                            dim: Vec::new(),
                            data_offset: 0,
                        },
                        data: Vec::new(),
                    }],
                    outer_start_index: 0,
                    inner_start_index: 0,
                }),
                GRID_MAP,
            ),
            (
                RosMessage::PointCloud2(PointCloud2 {
                    header: header.clone(),
                    height: 0,
                    width: 0,
                    fields: Vec::new(),
                    is_bigendian: false,
                    point_step: 0,
                    row_step: 0,
                    data: Vec::new(),
                    is_dense: true,
                }),
                POINT_CLOUD2,
            ),
            (
                RosMessage::DiagnosticArray(DiagnosticArray {
                    header,
                    status: Vec::new(),
                }),
                DIAGNOSTIC_ARRAY,
            ),
        ];
        for (message, expected) in messages {
            assert_eq!(type_support_for(&message), expected);
            assert_eq!(type_support_for(&message).type_name, message.type_name());
        }
    }

    #[test]
    fn the_three_type_names_agree() {
        assert_eq!(GRID_MAP.type_name, "grid_map_msgs/msg/GridMap");
        assert_eq!(POINT_CLOUD2.type_name, "sensor_msgs/msg/PointCloud2");
        assert_eq!(
            DIAGNOSTIC_ARRAY.type_name,
            "diagnostic_msgs/msg/DiagnosticArray"
        );
        for s in [GRID_MAP, POINT_CLOUD2, DIAGNOSTIC_ARRAY] {
            assert!(s.type_hash.starts_with("RIHS01_"));
            assert_eq!(s.type_hash.len(), "RIHS01_".len() + 64);
            assert!(s.mangled_name.contains("::msg::dds_::"));
            assert!(s.mangled_name.ends_with('_'));
        }
    }
}
