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

use std::time::{SystemTime, UNIX_EPOCH};

use zenoh::Wait;
use zenoh::qos::CongestionControl;

use super::cdr;
use super::sink::{PublishError, RosMessage, RosPublisher};

/// Length of the `rmw_zenoh_cpp` attachment this module emits.
pub const ATTACHMENT_LEN: usize = 77;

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
    /// The publisher could not be declared.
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

/// Builds the 77-byte `rmw_zenoh_cpp` attachment.
///
/// See the [module docs](self) for the layout and its provenance.
///
/// ```
/// use auga_io::ros::transport::{ATTACHMENT_LEN, rmw_attachment};
///
/// let a = rmw_attachment(251, 1_788_267_099_550_491_513, &[0xAB; 16]);
/// assert_eq!(a.len(), ATTACHMENT_LEN);
/// assert_eq!(a[0], 0x0f);
/// assert_eq!(&a[1..16], b"sequence_number");
/// assert_eq!(i64::from_le_bytes(a[16..24].try_into().unwrap()), 251);
/// assert_eq!(a[24], 0x10);
/// assert_eq!(&a[25..41], b"source_timestamp");
/// assert_eq!(a[49], 0x0a);
/// assert_eq!(&a[50..60], b"source_gid");
/// assert_eq!(a[60], 0x10);
/// assert_eq!(&a[61..77], &[0xAB; 16]);
/// ```
#[must_use]
pub fn rmw_attachment(
    sequence_number: i64,
    source_timestamp_nanos: i64,
    source_gid: &[u8; 16],
) -> [u8; ATTACHMENT_LEN] {
    let mut out = [0_u8; ATTACHMENT_LEN];
    let mut at = 0_usize;
    let mut put = |bytes: &[u8]| {
        for b in bytes {
            if let Some(slot) = out.get_mut(at) {
                *slot = *b;
                at += 1;
            }
        }
    };
    put(&[15]);
    put(b"sequence_number");
    put(&sequence_number.to_le_bytes());
    put(&[16]);
    put(b"source_timestamp");
    put(&source_timestamp_nanos.to_le_bytes());
    put(&[10]);
    put(b"source_gid");
    put(&[16]);
    put(source_gid);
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
}

impl RosSession {
    /// Opens a session on `domain_id` with `config`.
    ///
    /// Opening is the one operation here that waits on the network; it is not
    /// on [`RosPublisher::try_publish`]'s path.
    ///
    /// # Errors
    ///
    /// [`TransportError::Session`] if zenoh refuses the configuration or the
    /// session cannot be established.
    pub fn open(config: zenoh::Config, domain_id: u32) -> Result<Self, TransportError> {
        let session = zenoh::open(config)
            .wait()
            .map_err(|e| TransportError::Session(e.to_string()))?;
        Ok(Self { session, domain_id })
    }

    /// Opens a session configured from the environment.
    ///
    /// zenoh reads `ZENOH_CONFIG` (a path to a JSON5 configuration file) and
    /// the `ZENOH_*` override variables; see [`zenoh::Config::from_env`]. Use
    /// this when the endpoints are deployment configuration rather than code.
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

    /// The session's zenoh id, zero-padded to the 16 bytes the attachment's
    /// `source_gid` field wants.
    ///
    /// A zenoh id is 1–16 bytes and unique per session, so using it as the
    /// gid gives a per-session identity that is measured rather than
    /// invented, and does not read a clock or an RNG here.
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

    /// Declares a publisher for `topic`.
    ///
    /// # Errors
    ///
    /// [`TransportError::Declare`] when zenoh refuses the key expression or
    /// the declaration.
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
        Ok(ZenohRosPublisher {
            publisher,
            key,
            support: topic.type_support(),
            source_gid: self.source_gid(),
            source_timestamp: SourceTimestamp::HostClock,
            sequence_number: 0,
            published: 0,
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

/// A [`RosPublisher`] over one zenoh key.
///
/// One publisher carries one topic and therefore one message type; a
/// [`RosMessage`] of another variant is refused rather than published under
/// the wrong type hash.
#[derive(Debug)]
pub struct ZenohRosPublisher {
    publisher: zenoh::pubsub::Publisher<'static>,
    key: String,
    support: RosTypeSupport,
    source_gid: [u8; 16],
    source_timestamp: SourceTimestamp,
    sequence_number: i64,
    published: u64,
}

impl ZenohRosPublisher {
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

    /// Samples handed to zenoh without error since declaration.
    ///
    /// This counts **accepted** puts, not deliveries: see the module docs on
    /// what `CongestionControl::Drop` does and does not report.
    #[must_use]
    pub const fn published(&self) -> u64 {
        self.published
    }

    /// Whether this publisher can report a congestion drop — **`false`**,
    /// always, and that is the point of the method.
    ///
    /// A [`SinkStats::dropped`](crate::ros::sink::SinkStats::dropped) of `0`
    /// means *"no refusal was reported"*, which is only *"nothing was lost"*
    /// on a publisher that reports refusals. This one does not: zenoh 1.10
    /// exposes no `try_put`, so [`CongestionControl::Drop`] is the only total
    /// form and it returns no signal when the transmission queue discards a
    /// sample. A caller assembling
    /// [`sink_status`](crate::ros::diagnostics::sink_status) for a health
    /// topic can read this and say so **on the wire** — `examples/ros_publish.rs`
    /// does exactly that, and it is why that example's `auga_ros_sink` status
    /// carries a `congestion_drops_uncounted` key.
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
    /// [`PublishError::Failed`] on a clock failure or a zenoh `put` error;
    /// see the module docs' table.
    pub fn publish_encoded(&mut self, payload: Vec<u8>) -> Result<(), PublishError> {
        let attachment = self.next_attachment()?;
        self.publisher
            .put(payload)
            .attachment(attachment.to_vec())
            .wait()
            .map_err(|e| PublishError::Failed(format!("zenoh put on {}: {e}", self.key)))?;
        self.sequence_number = self.sequence_number.wrapping_add(1);
        self.published = self.published.saturating_add(1);
        Ok(())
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
            .map_err(|e| PublishError::Failed(format!("CDR encode for {}: {e}", self.key)))?;
        self.publish_encoded(payload)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ros::msg::{DiagnosticArray, Header, Time};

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
    /// beside them. **A case not listed here has no verdict from this
    /// test** — `$`, `@` and a control character take the same two branches
    /// as the cases below but are not measured here.
    #[test]
    fn topic_refusals_measured_case_by_case() {
        let cases: [(&str, bool); 12] = [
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
            ("/a b", false),
        ];
        for (name, ok) in cases {
            assert_eq!(
                RosTopic::new(0, name, DIAGNOSTIC_ARRAY).is_ok(),
                ok,
                "topic {name:?}"
            );
        }
    }

    #[test]
    fn the_attachment_is_seventy_seven_bytes_and_decomposes_as_captured() {
        let gid: [u8; 16] = [
            0x76, 0xfa, 0x59, 0x2d, 0x0e, 0xd1, 0x3c, 0xa8, 0x36, 0xa7, 0x43, 0x94, 0x96, 0xe2,
            0x97, 0x8b,
        ];
        let a = rmw_attachment(251, 1_788_267_099_550_491_513, &gid);
        assert_eq!(a.len(), 77);
        // 77 = (1+15+8) + (1+16+8) + (1+10) + (1+16) = 24 + 25 + 11 + 17
        assert_eq!(24 + 25 + 11 + 17, ATTACHMENT_LEN);
        assert_eq!(a[0], 0x0f);
        assert_eq!(&a[1..16], b"sequence_number");
        assert_eq!(i64::from_le_bytes(a[16..24].try_into().unwrap()), 251);
        assert_eq!(a[24], 0x10);
        assert_eq!(&a[25..41], b"source_timestamp");
        assert_eq!(
            i64::from_le_bytes(a[41..49].try_into().unwrap()),
            1_788_267_099_550_491_513
        );
        assert_eq!(a[49], 0x0a);
        assert_eq!(&a[50..60], b"source_gid");
        assert_eq!(a[60], 0x10);
        assert_eq!(&a[61..77], &gid);
    }

    #[test]
    fn the_emitted_attachment_equals_a_captured_rmw_zenoh_cpp_attachment() {
        const CAPTURED: &str = concat!(
            "0f73657175656e63655f6e756d626572fb00000000000000",
            "10736f757263655f74696d657374616d7079a339d07333d118",
            "0a736f757263655f6769641076fa592d0ed13ca836a7439496e2978b"
        );
        let want: Vec<u8> = (0..CAPTURED.len() / 2)
            .map(|i| u8::from_str_radix(&CAPTURED[i * 2..i * 2 + 2], 16).unwrap())
            .collect();
        assert_eq!(want.len(), 77);
        let gid: [u8; 16] = want[61..77].try_into().unwrap();
        let got = rmw_attachment(
            i64::from_le_bytes(want[16..24].try_into().unwrap()),
            i64::from_le_bytes(want[41..49].try_into().unwrap()),
            &gid,
        );
        assert_eq!(got.as_slice(), want.as_slice());
    }

    /// The control on the test above, and the reason it is not vacuous:
    /// change one input and the 77 bytes move.
    #[test]
    fn a_different_sequence_number_moves_the_attachment_bytes() {
        let gid = [0_u8; 16];
        let a = rmw_attachment(1, 2, &gid);
        let b = rmw_attachment(2, 2, &gid);
        assert_ne!(a, b);
        let differ: Vec<usize> = (0..77).filter(|i| a[*i] != b[*i]).collect();
        assert_eq!(differ, vec![16], "only the sequence value moved");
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
    fn type_support_for_selects_by_variant() {
        let m = RosMessage::DiagnosticArray(DiagnosticArray {
            header: Header {
                stamp: Time { sec: 0, nanosec: 0 },
                frame_id: String::new(),
            },
            status: Vec::new(),
        });
        assert_eq!(type_support_for(&m), DIAGNOSTIC_ARRAY);
        assert_eq!(type_support_for(&m).type_name, m.type_name());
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
