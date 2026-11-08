//! Change hints from an external service, `auga.ext.change/1`.
//!
//! One report per put on `auga/ext/change/<provider>/<source>`. All fields
//! are little-endian: magic at 0, version u32 at 8, source u32 at 12,
//! sequence u64 at 16, stamp i64 at 24, box count u32 at 32, provenance
//! length u32 at 36; UTF-8 provenance starts at 40, then boxes of four f64
//! values `[x_min, x_max, z_min, z_max]` in Motive metres. Boxes are vertical
//! prisms, never geometry. Zero boxes is valid. Length must match exactly.
//!
//! With `ros`, the change callback refuses oversized payloads before queue
//! retention. Its owned payload queue is bounded by `max(capacity, 1) ×
//! MAX_REPORT_BYTES` bytes, plus bounded keys and queue metadata. Drop-oldest
//! overflow matches depth. The unchanged depth ring retains at most
//! `max(capacity, 1) × ext_depth::MAX_FRAME_BYTES` payload bytes when the
//! shared session receive cap is applied. These are retained queue bounds;
//! transport reassembly and transient copies are additional.

/// Wire magic.
pub const MAGIC: [u8; 8] = *b"AUGACHG1";
/// Supported version.
pub const VERSION: u32 = 1;
/// Fixed header length, bytes.
pub const HEADER_LEN: usize = 40;
/// Maximum boxes in a report.
pub const MAX_BOXES: usize = 65536;
/// Maximum UTF-8 provenance length, bytes.
pub const MAX_PROVENANCE: usize = 4096;
/// Maximum decoded payload length, bytes.
pub const MAX_REPORT_BYTES: usize = HEADER_LEN + MAX_PROVENANCE + MAX_BOXES * 32;
/// Default subscription key expression.
pub const KEY_EXPR: &str = "auga/ext/change/**";

/// A decoded change report. Public fields are revalidated by [`encode`].
#[derive(Debug, Clone, PartialEq)]
pub struct ExtChangeReport {
    /// Producer camera identifier.
    pub source: u32,
    /// Producer sequence number.
    pub seq: u64,
    /// Change time on the depth timeline, nanoseconds.
    pub stamp_ns: i64,
    /// Opaque producer provenance, never parsed.
    pub provenance: String,
    /// Motive horizontal boxes `[x_min, x_max, z_min, z_max]`.
    pub boxes: Vec<[f64; 4]>,
}

/// A refused wire report.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ExtChangeError {
    /// Incomplete fixed header.
    #[error("payload of {0} bytes is shorter than the {HEADER_LEN}-byte header")]
    Truncated(usize),
    /// Wrong magic.
    #[error("payload does not start with AUGACHG1")]
    BadMagic,
    /// Unsupported version.
    #[error("unsupported auga.ext.change version {0}")]
    Version(u32),
    /// Excessive box count.
    #[error("box count {0} exceeds {MAX_BOXES}")]
    BoxCount(usize),
    /// Excessive provenance length.
    #[error("provenance length {0} exceeds {MAX_PROVENANCE}")]
    ProvenanceTooLong(usize),
    /// Invalid provenance encoding.
    #[error("provenance is not UTF-8")]
    ProvenanceUtf8,
    /// Unexpected payload length.
    #[error("payload is {actual} bytes; expected {expected}")]
    LengthMismatch {
        /// Required bytes.
        expected: usize,
        /// Received bytes.
        actual: usize,
    },
    /// A box coordinate is not finite.
    #[error("box {0} contains a non-finite coordinate")]
    NonFiniteBox(usize),
    /// A box minimum exceeds its maximum.
    #[error("box {0} has min > max")]
    InvertedBox(usize),
    /// Fallible buffer reservation failed.
    #[error("cannot reserve {0} bytes for a change report")]
    Allocation(usize),
}

impl ExtChangeError {
    /// Stable counter label.
    pub const fn reason(&self) -> &'static str {
        match self {
            Self::Truncated(_) => "truncated",
            Self::BadMagic => "bad_magic",
            Self::Version(_) => "version",
            Self::BoxCount(_) => "box_count",
            Self::ProvenanceTooLong(_) => "provenance_too_long",
            Self::ProvenanceUtf8 => "provenance_utf8",
            Self::LengthMismatch { .. } => "length_mismatch",
            Self::NonFiniteBox(_) => "non_finite_box",
            Self::InvertedBox(_) => "inverted_box",
            Self::Allocation(_) => "allocation",
        }
    }
}

fn bytes<const N: usize>(payload: &[u8], offset: usize) -> Result<[u8; N], ExtChangeError> {
    offset
        .checked_add(N)
        .and_then(|end| payload.get(offset..end))
        .and_then(|b| b.try_into().ok())
        .ok_or(ExtChangeError::Truncated(payload.len()))
}

fn lengths(boxes: usize, provenance: usize) -> Result<usize, ExtChangeError> {
    if boxes > MAX_BOXES {
        return Err(ExtChangeError::BoxCount(boxes));
    }
    if provenance > MAX_PROVENANCE {
        return Err(ExtChangeError::ProvenanceTooLong(provenance));
    }
    // Both counts are now bounded; this fits every supported usize.
    Ok(HEADER_LEN + provenance + boxes * 32)
}

fn check_box(i: usize, [xmin, xmax, zmin, zmax]: [f64; 4]) -> Result<(), ExtChangeError> {
    if ![xmin, xmax, zmin, zmax].iter().all(|v| v.is_finite()) {
        return Err(ExtChangeError::NonFiniteBox(i));
    }
    if xmin > xmax || zmin > zmax {
        return Err(ExtChangeError::InvertedBox(i));
    }
    Ok(())
}

/// Validates a payload before reserving bounded report buffers.
pub fn decode(payload: &[u8]) -> Result<ExtChangeReport, ExtChangeError> {
    if payload.len() < HEADER_LEN {
        return Err(ExtChangeError::Truncated(payload.len()));
    }
    if bytes::<8>(payload, 0)? != MAGIC {
        return Err(ExtChangeError::BadMagic);
    }
    let version = u32::from_le_bytes(bytes(payload, 8)?);
    if version != VERSION {
        return Err(ExtChangeError::Version(version));
    }
    let m = u32::from_le_bytes(bytes(payload, 32)?) as usize;
    let n = u32::from_le_bytes(bytes(payload, 36)?) as usize;
    let expected = lengths(m, n)?;
    if payload.len() != expected {
        return Err(ExtChangeError::LengthMismatch {
            expected,
            actual: payload.len(),
        });
    }
    let text = core::str::from_utf8(
        payload
            .get(HEADER_LEN..HEADER_LEN + n)
            .ok_or(ExtChangeError::Truncated(payload.len()))?,
    )
    .map_err(|_| ExtChangeError::ProvenanceUtf8)?;
    let read_box = |i| -> Result<[f64; 4], ExtChangeError> {
        let mut b = [0.0; 4];
        for (j, v) in b.iter_mut().enumerate() {
            *v = f64::from_le_bytes(bytes(payload, HEADER_LEN + n + i * 32 + j * 8)?);
        }
        check_box(i, b)?;
        Ok(b)
    };
    for i in 0..m {
        read_box(i)?;
    }
    let mut provenance = String::new();
    provenance
        .try_reserve_exact(n)
        .map_err(|_| ExtChangeError::Allocation(n))?;
    provenance.push_str(text);
    let mut boxes = Vec::new();
    boxes
        .try_reserve_exact(m)
        .map_err(|_| ExtChangeError::Allocation(m * 32))?;
    for i in 0..m {
        boxes.push(read_box(i)?);
    }
    Ok(ExtChangeReport {
        source: u32::from_le_bytes(bytes(payload, 12)?),
        seq: u64::from_le_bytes(bytes(payload, 16)?),
        stamp_ns: i64::from_le_bytes(bytes(payload, 24)?),
        provenance,
        boxes,
    })
}

/// Encodes a report with the same validation as [`decode`].
pub fn encode(report: &ExtChangeReport) -> Result<Vec<u8>, ExtChangeError> {
    let total = lengths(report.boxes.len(), report.provenance.len())?;
    for (i, &b) in report.boxes.iter().enumerate() {
        check_box(i, b)?;
    }
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| ExtChangeError::Allocation(total))?;
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&report.source.to_le_bytes());
    out.extend_from_slice(&report.seq.to_le_bytes());
    out.extend_from_slice(&report.stamp_ns.to_le_bytes());
    out.extend_from_slice(&(report.boxes.len() as u32).to_le_bytes());
    out.extend_from_slice(&(report.provenance.len() as u32).to_le_bytes());
    out.extend_from_slice(report.provenance.as_bytes());
    for b in &report.boxes {
        for v in b {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    Ok(out)
}

#[cfg(feature = "ros")]
pub use transport::ExtChangeSubscriber;

#[cfg(feature = "ros")]
mod transport {
    use std::collections::VecDeque;
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::Duration;

    use zenoh::{Wait as _, pubsub::Subscriber, sample::Sample};

    use super::MAX_REPORT_BYTES;
    use crate::ext_depth::{MAX_KEY_LEN, MAX_QUEUE, SubscribeError};

    type Payload = (String, Vec<u8>);

    #[derive(Debug, Default)]
    struct Pending {
        payloads: VecDeque<Payload>,
        refused: u64,
    }

    #[derive(Debug)]
    struct Queue {
        pending: Mutex<Pending>,
        ready: Condvar,
        capacity: usize,
    }

    fn poisoned() -> SubscribeError {
        SubscribeError::Closed("change queue lock poisoned".to_owned())
    }

    impl Queue {
        fn new(capacity: usize) -> Result<Self, SubscribeError> {
            if capacity > MAX_QUEUE {
                return Err(SubscribeError::Config(format!(
                    "queue of {capacity} exceeds {MAX_QUEUE}"
                )));
            }
            let capacity = capacity.max(1);
            let mut payloads = VecDeque::new();
            payloads
                .try_reserve_exact(capacity)
                .map_err(|_| SubscribeError::Allocation {
                    len: capacity * std::mem::size_of::<Payload>(),
                })?;
            Ok(Self {
                pending: Mutex::new(Pending {
                    payloads,
                    refused: 0,
                }),
                ready: Condvar::new(),
                capacity,
            })
        }

        fn push(&self, sample: &Sample) -> Result<(), SubscribeError> {
            let mut pending = self.pending.lock().map_err(|_| poisoned())?;
            let len = sample.payload().len();
            let key_str = sample.key_expr().as_str();
            // Refuse before retaining the sample or allocating its payload.
            // Own the bytes: zenoh slices may share a larger backing buffer.
            if len > MAX_REPORT_BYTES || key_str.len() > MAX_KEY_LEN {
                pending.refused = pending.refused.saturating_add(1);
            } else {
                let mut key = String::new();
                let mut payload = Vec::new();
                if key.try_reserve_exact(key_str.len()).is_err()
                    || payload.try_reserve_exact(len).is_err()
                {
                    pending.refused = pending.refused.saturating_add(1);
                } else {
                    key.push_str(key_str);
                    for slice in sample.payload().slices() {
                        payload.extend_from_slice(slice);
                    }
                    if pending.payloads.len() == self.capacity {
                        pending.payloads.pop_front();
                    }
                    pending.payloads.push_back((key, payload));
                }
            }
            self.ready.notify_one();
            Ok(())
        }

        fn with_pending<R>(
            &self,
            handle: impl FnOnce(&mut dyn Iterator<Item = Payload>, u64) -> R,
        ) -> Result<R, SubscribeError> {
            let mut pending = self.pending.lock().map_err(|_| poisoned())?;
            let refused = std::mem::take(&mut pending.refused);
            Ok(handle(&mut pending.payloads.drain(..), refused))
        }
    }

    /// Callback-owned, bounded payload queue sharing the depth/ROS session.
    ///
    /// Payloads above [`MAX_REPORT_BYTES`] are refused before retention. The
    /// queue owns at most `max(capacity, 1) × MAX_REPORT_BYTES` payload bytes,
    /// plus at most `max(capacity, 1) × MAX_KEY_LEN` key bytes and fixed queue
    /// metadata. Overflow drops the **oldest**, matching the depth ring.
    /// Refusals (oversize, overlong key or failed copy allocation) accumulate
    /// in a saturating counter, not an event queue; drain with `with_pending`.
    ///
    /// This bounds retained queue bytes, not transport reassembly or transient
    /// copying. With the shared depth session cap, the unchanged depth ring
    /// retains at most `max(capacity, 1) × MAX_FRAME_BYTES` payload bytes.
    /// No sample is retained here, avoiding shared backing-buffer retention.
    #[derive(Debug)]
    pub struct ExtChangeSubscriber {
        _subscriber: Subscriber<()>,
        queue: Arc<Queue>,
    }

    impl ExtChangeSubscriber {
        /// Declares a drop-oldest queue (1..=MAX_QUEUE) on the existing session.
        /// A zero requested capacity is normalized to one, as for depth.
        pub fn declare(
            session: &zenoh::Session,
            key: &str,
            capacity: usize,
        ) -> Result<Self, SubscribeError> {
            if key.len() > MAX_KEY_LEN {
                return Err(SubscribeError::Config(format!(
                    "key of {} bytes exceeds {MAX_KEY_LEN}",
                    key.len()
                )));
            }
            let queue = Arc::new(Queue::new(capacity)?);
            let receiver = Arc::clone(&queue);
            let subscriber = session
                .declare_subscriber(key.to_owned())
                .callback(move |sample| {
                    // A poisoned queue remains poisoned; consumer operations
                    // return an error rather than recovering or panicking.
                    let _ = receiver.push(&sample);
                })
                .wait()
                .map_err(|e| SubscribeError::Declare {
                    key: key.to_owned(),
                    source_text: e.to_string(),
                })?;
            Ok(Self {
                _subscriber: subscriber,
                queue,
            })
        }

        /// Moves one accepted payload, or `None` after the timeout or a refusal.
        /// Refusals remain counted until `with_pending` consumes the counter.
        /// A poisoned lock returns [`SubscribeError::Closed`].
        pub fn recv_timeout(&self, timeout: Duration) -> Result<Option<Payload>, SubscribeError> {
            let pending = self.queue.pending.lock().map_err(|_| poisoned())?;
            let (mut pending, _) = self
                .queue
                .ready
                .wait_timeout_while(pending, timeout, |p| {
                    p.payloads.is_empty() && p.refused == 0
                })
                .map_err(|_| poisoned())?;
            Ok(pending.payloads.pop_front())
        }

        /// Drains the current queue and transport-refusal count under one lock.
        ///
        /// The handler may publish after consuming the iterator. The lock is
        /// held until it returns: every report already delivered to this queue
        /// is handled before that publication; callbacks blocked during it and
        /// reports delivered afterwards join the next publication. Overflowed
        /// reports are lost under the stated drop-oldest policy. Do not re-enter
        /// this subscriber from the handler. A poisoned lock is an error.
        pub fn with_pending<R>(
            &self,
            handle: impl FnOnce(&mut dyn Iterator<Item = Payload>, u64) -> R,
        ) -> Result<R, SubscribeError> {
            self.queue.with_pending(handle)
        }
    }

    #[cfg(test)]
    #[allow(clippy::unwrap_used, reason = "queue regression fixtures")]
    mod tests {
        use super::*;
        use zenoh::sample::SampleBuilder;

        fn sample(bytes: Vec<u8>) -> Sample {
            SampleBuilder::put(
                zenoh::key_expr::KeyExpr::try_from("auga/ext/change/test/1").unwrap(),
                bytes,
            )
            .into()
        }

        #[test]
        fn oversize_flood_is_counted_without_retention_or_eviction() {
            let queue = Queue::new(2).unwrap();
            queue.push(&sample(vec![1])).unwrap();
            let oversized = sample(vec![0; MAX_REPORT_BYTES + 1]);
            for _ in 0..20 {
                queue.push(&oversized).unwrap();
            }
            let pending = queue.pending.lock().unwrap();
            assert_eq!(pending.refused, 20);
            assert_eq!(pending.payloads.len(), 1);
            assert_eq!(pending.payloads.front().unwrap().1, vec![1]);
            assert_eq!(
                pending.payloads.iter().map(|(_, p)| p.len()).sum::<usize>(),
                1
            );
            drop(pending);
            queue
                .with_pending(|payloads, refused| {
                    assert_eq!(refused, 20);
                    assert_eq!(payloads.count(), 1);
                })
                .unwrap();
            queue
                .with_pending(|payloads, refused| {
                    assert_eq!(refused, 0);
                    assert_eq!(payloads.count(), 0);
                })
                .unwrap();
        }

        #[test]
        fn exact_cap_is_accepted_and_overflow_drops_oldest() {
            let queue = Queue::new(2).unwrap();
            queue.push(&sample(vec![0])).unwrap();
            queue.push(&sample(vec![1; MAX_REPORT_BYTES])).unwrap();
            queue.push(&sample(vec![2; MAX_REPORT_BYTES])).unwrap();
            let pending = queue.pending.lock().unwrap();
            assert_eq!(pending.payloads.len(), 2);
            assert_eq!(pending.refused, 0);
            assert_eq!(
                pending.payloads.iter().map(|(_, p)| p.len()).sum::<usize>(),
                2 * MAX_REPORT_BYTES
            );
            assert_eq!(pending.payloads.front().unwrap().1[0], 1);
            assert_eq!(pending.payloads.back().unwrap().1[0], 2);
        }

        #[test]
        fn publication_holds_delivery_boundary_until_next_batch() {
            let queue = Arc::new(Queue::new(2).unwrap());
            queue.push(&sample(vec![1])).unwrap();
            let receiver = Arc::clone(&queue);
            let worker = queue
                .with_pending(|payloads, refused| {
                    assert_eq!(refused, 0);
                    assert_eq!(payloads.map(|(_, p)| p).collect::<Vec<_>>(), vec![vec![1]]);
                    // A callback begins after the drain, at the old poll/publish
                    // race boundary. It cannot deliver until publication returns.
                    let (started, ready) = std::sync::mpsc::channel();
                    let worker = std::thread::spawn(move || {
                        started.send(()).unwrap();
                        receiver.push(&sample(vec![2])).unwrap();
                    });
                    ready.recv().unwrap();
                    assert!(matches!(
                        queue.pending.try_lock(),
                        Err(std::sync::TryLockError::WouldBlock)
                    ));
                    // The publication here sees the complete prior batch.
                    worker
                })
                .unwrap();
            worker.join().unwrap();
            queue
                .with_pending(|payloads, refused| {
                    assert_eq!(refused, 0);
                    assert_eq!(payloads.map(|(_, p)| p).collect::<Vec<_>>(), vec![vec![2]]);
                })
                .unwrap();
        }

        #[test]
        fn poison_is_an_error_on_delivery_and_drain() {
            let queue = Queue::new(1).unwrap();
            let _ = std::panic::catch_unwind(|| {
                let _guard = queue.pending.lock().unwrap();
                panic!("poison fixture");
            });
            assert!(matches!(
                queue.push(&sample(vec![1])),
                Err(SubscribeError::Closed(_))
            ));
            assert!(matches!(
                queue.with_pending(|_, _| ()),
                Err(SubscribeError::Closed(_))
            ));
        }

        #[test]
        fn capacity_limits_match_depth() {
            assert_eq!(Queue::new(0).unwrap().capacity, 1);
            assert!(matches!(
                Queue::new(MAX_QUEUE + 1),
                Err(SubscribeError::Config(_))
            ));
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test fixtures assert the wire contract")]
mod tests {
    use super::*;

    fn report() -> ExtChangeReport {
        ExtChangeReport {
            source: 42,
            seq: 9,
            stamp_ns: -7,
            provenance: "service v1 φ".into(),
            boxes: vec![[-1.0, 2.0, -3.0, 4.0]],
        }
    }

    #[test]
    fn round_trip_and_wire_offsets() {
        let r = report();
        let b = encode(&r).unwrap();
        assert_eq!(b.len(), HEADER_LEN + r.provenance.len() + 32);
        assert_eq!(&b[..8], b"AUGACHG1");
        assert_eq!(&b[8..12], &1_u32.to_le_bytes());
        assert_eq!(&b[12..16], &42_u32.to_le_bytes());
        assert_eq!(&b[16..24], &9_u64.to_le_bytes());
        assert_eq!(&b[24..32], &(-7_i64).to_le_bytes());
        assert_eq!(&b[32..36], &1_u32.to_le_bytes());
        assert_eq!(decode(&b).unwrap(), r);
        let empty = ExtChangeReport {
            boxes: vec![],
            provenance: String::new(),
            ..r
        };
        assert_eq!(encode(&empty).unwrap().len(), HEADER_LEN);
        assert_eq!(decode(&encode(&empty).unwrap()).unwrap(), empty);
    }
    #[test]
    fn refuses_short_header() {
        for n in 0..HEADER_LEN {
            assert_eq!(decode(&vec![0; n]), Err(ExtChangeError::Truncated(n)));
        }
    }
    #[test]
    fn refuses_magic() {
        let mut b = encode(&report()).unwrap();
        b[0] = 0;
        assert_eq!(decode(&b), Err(ExtChangeError::BadMagic));
    }
    #[test]
    fn refuses_version() {
        let mut b = encode(&report()).unwrap();
        b[8..12].copy_from_slice(&2_u32.to_le_bytes());
        assert_eq!(decode(&b), Err(ExtChangeError::Version(2)));
    }
    #[test]
    fn refuses_box_count_before_length_or_allocation() {
        let mut b = encode(&report()).unwrap();
        b[32..36].copy_from_slice(&65537_u32.to_le_bytes());
        assert_eq!(decode(&b), Err(ExtChangeError::BoxCount(65537)));
        let mut r = report();
        r.boxes.resize(MAX_BOXES + 1, [0.0; 4]);
        assert_eq!(encode(&r), Err(ExtChangeError::BoxCount(MAX_BOXES + 1)));
    }
    #[test]
    fn refuses_provenance_length() {
        let mut b = encode(&report()).unwrap();
        b[36..40].copy_from_slice(&4097_u32.to_le_bytes());
        assert_eq!(decode(&b), Err(ExtChangeError::ProvenanceTooLong(4097)));
        let mut r = report();
        r.provenance = "x".repeat(MAX_PROVENANCE + 1);
        assert_eq!(
            encode(&r),
            Err(ExtChangeError::ProvenanceTooLong(MAX_PROVENANCE + 1))
        );
    }
    #[test]
    fn refuses_provenance_utf8() {
        let mut b = encode(&report()).unwrap();
        b[40] = 255;
        assert_eq!(decode(&b), Err(ExtChangeError::ProvenanceUtf8));
    }
    #[test]
    fn refuses_length_mismatch() {
        let b = encode(&report()).unwrap();
        for mut bad in [b[..b.len() - 1].to_vec(), b.clone()] {
            if bad.len() == b.len() {
                bad.push(0);
            }
            assert_eq!(
                decode(&bad),
                Err(ExtChangeError::LengthMismatch {
                    expected: b.len(),
                    actual: bad.len()
                })
            );
        }
    }
    #[test]
    fn refuses_non_finite_box() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for axis in 0..4 {
                let mut r = report();
                r.boxes[0][axis] = value;
                assert_eq!(encode(&r), Err(ExtChangeError::NonFiniteBox(0)));
                let mut b = encode(&report()).unwrap();
                let start = HEADER_LEN + report().provenance.len() + axis * 8;
                b[start..start + 8].copy_from_slice(&value.to_le_bytes());
                assert_eq!(decode(&b), Err(ExtChangeError::NonFiniteBox(0)));
            }
        }
    }
    #[test]
    fn refuses_inverted_box() {
        for bad in [[2.0, 1.0, 0.0, 0.0], [0.0, 0.0, 2.0, 1.0]] {
            let mut r = report();
            r.boxes = vec![bad];
            assert_eq!(encode(&r), Err(ExtChangeError::InvertedBox(0)));
            let mut b = encode(&report()).unwrap();
            for (i, value) in bad.iter().enumerate() {
                let start = HEADER_LEN + report().provenance.len() + i * 8;
                b[start..start + 8].copy_from_slice(&value.to_le_bytes());
            }
            assert_eq!(decode(&b), Err(ExtChangeError::InvertedBox(0)));
        }
    }
    #[test]
    fn maximum_report_round_trip() {
        let mut r = report();
        r.provenance = "p".repeat(MAX_PROVENANCE);
        r.boxes.resize(MAX_BOXES, [0.0; 4]);
        let bytes = encode(&r).unwrap();
        assert_eq!(bytes.len(), MAX_REPORT_BYTES);
        assert_eq!(decode(&bytes).unwrap(), r);
    }
}
