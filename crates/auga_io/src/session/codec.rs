//! The byte layer of the `AUGASES\0` session container: the canonical
//! encoding of one [`SessionEvent`], of one calibration record, and the
//! primitive readers/writers both sides share.
//!
//! Every function here is a **pure function of its arguments**: no clock, no
//! RNG, no `HashMap`, no `usize` in the byte image, no platform-dependent
//! layout. See the [module documentation](super) for the architecture-
//! independence argument this file implements.

use auga_core::{
    Body, BodyId, BoundedText, Buf, CalibrationHash, ClockModel, Covariance6, DepthBuf, Duration,
    ImageBuf, MarkerSample, MountProvenance, Observation, Payload, PixelFormat, Pose, Probability,
    RigidBodySample, Rotation, Sensor, SensorMount, SessionEvent, SourceId, Timestamp,
    ValidityMask, World,
};

use super::SessionFormatError;

/// Record-kind tag of a [`SessionEvent::Clock`] record.
pub(super) const KIND_CLOCK: u8 = 0;
/// Record-kind tag of a [`SessionEvent::Observation`] record.
pub(super) const KIND_OBSERVATION: u8 = 1;

/// Fixed per-record prefix: `kind · stamp · source · seq · payload_len`.
pub(super) const RECORD_PREFIX_LEN: usize = 1 + 8 + 4 + 8 + 4;
/// Minimum event record: fixed prefix plus one payload tag.
pub(super) const MIN_RECORD_LEN: usize = RECORD_PREFIX_LEN + 1;

/// One encoded calibration ([`SensorMount`]) record, in bytes.
pub(super) const CALIBRATION_V2_PREFIX_LEN: usize = 4 + 4 + 3 * 8 + 4 * 8 + 36 * 8 + 32;
pub(super) const CALIBRATION_RECORD_MAX_LEN: usize = CALIBRATION_V2_PREFIX_LEN + 1 + 4 + 2 * 256;

/// One encoded pose sample ([`RigidBodySample`]), in bytes: see
/// [`encode_pose_sample`].
pub(super) const POSE_SAMPLE_LEN: usize = 4 + 8 + 3 * 8 + 4 * 8 + 8;

/// One encoded [`MarkerSample`], in bytes: position `3 × f64`, label flag
/// `u8`, label `u32`.
pub(super) const MARKER_SAMPLE_LEN: usize = 3 * 8 + 1 + 4;

/// One encoded depth sample, in bytes: an `f32` bit pattern.
pub(super) const DEPTH_SAMPLE_LEN: usize = 4;

/// Cumulative budget for heap-backed values decoded from a session image.
///
/// A refusal reports [`SessionFormatError::BudgetExceeded`] with `actual` =
/// the cumulative bytes requested so far, the refused request included, and
/// `limit` = the budget this was created with, both in bytes.
pub(crate) struct DecodeBudget {
    remaining: usize,
    limit: usize,
}

impl DecodeBudget {
    pub(crate) fn new(limit: usize) -> Self {
        Self {
            remaining: limit,
            limit,
        }
    }

    pub(crate) fn consume(
        &mut self,
        bytes: usize,
        what: &'static str,
    ) -> Result<(), SessionFormatError> {
        let Some(remaining) = self.remaining.checked_sub(bytes) else {
            return Err(SessionFormatError::BudgetExceeded {
                what,
                actual: self
                    .limit
                    .saturating_sub(self.remaining)
                    .saturating_add(bytes),
                limit: self.limit,
            });
        };
        self.remaining = remaining;
        Ok(())
    }
}

// Payload discriminants of `Payload`. Explicit and never reordered: the
// numbers are part of the on-disk format, not of the enum's declaration
// order.
const PAYLOAD_IMAGE: u8 = 1;
const PAYLOAD_DEPTH: u8 = 2;
const PAYLOAD_POSES: u8 = 3;
const PAYLOAD_MARKERS: u8 = 4;
const PAYLOAD_ILLUMINATION: u8 = 5;

// Pixel-format discriminants of `PixelFormat`, likewise pinned by the format.
const PIXEL_MONO8: u8 = 1;
const PIXEL_RGB8: u8 = 2;

/// Sign bit of an `f64`, used to nudge a component's *magnitude* while
/// leaving its sign alone (see [`canonical_quaternion`]).
const F64_SIGN: u64 = 0x8000_0000_0000_0000;

/// First bit pattern that is no longer a finite `f64` (`+∞`). A nudge that
/// would reach it is not a candidate.
const F64_INFINITY_BITS: u64 = 0x7ff0_0000_0000_0000;

// Primitive writers — every multi-byte field little-endian, no `usize`

pub(super) fn put_u8(out: &mut Vec<u8>, v: u8) {
    out.push(v);
}

pub(super) fn put_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

pub(super) fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

pub(super) fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

pub(super) fn put_i64(out: &mut Vec<u8>, v: i64) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Writes an `f64` as its **IEEE-754 binary64 bit pattern**, little-endian.
/// No decimal formatting, no rounding, no platform float layout assumed
/// beyond binary64 itself (guaranteed by the Rust language definition).
pub(super) fn put_f64(out: &mut Vec<u8>, v: f64) {
    out.extend_from_slice(&v.to_bits().to_le_bytes());
}

/// Writes an `f32` as its IEEE-754 binary32 bit pattern, little-endian.
pub(super) fn put_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_bits().to_le_bytes());
}

/// A `usize` count written as the format's `u32`, refusing rather than
/// truncating. Nothing in the byte image is ever a `usize`.
fn put_count(out: &mut Vec<u8>, what: &'static str, n: usize) -> Result<(), SessionFormatError> {
    let n = u32::try_from(n).map_err(|_| SessionFormatError::CountOverflow { what })?;
    put_u32(out, n);
    Ok(())
}

// Primitive readers — a cursor that never indexes without a length check

/// A bounds-checked forward cursor over a container image. Every read is
/// length-checked and reports the part of the stream that was cut short.
pub(super) struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    pub(super) fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    pub(super) fn position(&self) -> usize {
        self.pos
    }

    pub(super) fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }

    pub(super) fn take(
        &mut self,
        what: &'static str,
        n: usize,
    ) -> Result<&'a [u8], SessionFormatError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(SessionFormatError::Truncated { what })?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or(SessionFormatError::Truncated { what })?;
        self.pos = end;
        Ok(slice)
    }

    pub(super) fn u8(&mut self, what: &'static str) -> Result<u8, SessionFormatError> {
        Ok(self.take(what, 1)?[0])
    }

    pub(super) fn u16(&mut self, what: &'static str) -> Result<u16, SessionFormatError> {
        let b: [u8; 2] = self
            .take(what, 2)?
            .try_into()
            .map_err(|_| SessionFormatError::Truncated { what })?;
        Ok(u16::from_le_bytes(b))
    }

    pub(super) fn u32(&mut self, what: &'static str) -> Result<u32, SessionFormatError> {
        let b: [u8; 4] = self
            .take(what, 4)?
            .try_into()
            .map_err(|_| SessionFormatError::Truncated { what })?;
        Ok(u32::from_le_bytes(b))
    }

    pub(super) fn u64(&mut self, what: &'static str) -> Result<u64, SessionFormatError> {
        let b: [u8; 8] = self
            .take(what, 8)?
            .try_into()
            .map_err(|_| SessionFormatError::Truncated { what })?;
        Ok(u64::from_le_bytes(b))
    }

    pub(super) fn i64(&mut self, what: &'static str) -> Result<i64, SessionFormatError> {
        Ok(self.u64(what)? as i64)
    }

    pub(super) fn f64(&mut self, what: &'static str) -> Result<f64, SessionFormatError> {
        Ok(f64::from_bits(self.u64(what)?))
    }

    pub(super) fn f32(&mut self, what: &'static str) -> Result<f32, SessionFormatError> {
        let b: [u8; 4] = self
            .take(what, 4)?
            .try_into()
            .map_err(|_| SessionFormatError::Truncated { what })?;
        Ok(f32::from_bits(u32::from_le_bytes(b)))
    }

    fn f64_array<const N: usize>(
        &mut self,
        what: &'static str,
    ) -> Result<[f64; N], SessionFormatError> {
        let mut out = [0.0_f64; N];
        for slot in &mut out {
            *slot = self.f64(what)?;
        }
        Ok(out)
    }

    /// A `u32` count read back as a `usize` index bound. On a 16-bit target a
    /// count above `usize::MAX` is refused rather than wrapped.
    fn count(&mut self, what: &'static str) -> Result<usize, SessionFormatError> {
        let n = self.u32(what)?;
        usize::try_from(n).map_err(|_| SessionFormatError::CountOverflow { what })
    }
}

// Rotations: the canonical representative

/// One pass of the core's normalising constructor: the exact componentwise
/// map a *reader* applies when it turns four stored `f64`s back into a
/// [`Rotation`]. `None` only for components that carry no orientation.
fn normalising_pass(q: [f64; 4]) -> Option<[f64; 4]> {
    Rotation::from_quaternion(q[0], q[1], q[2], q[3])
        .ok()
        .map(|rotation| rotation.quaternion())
}

/// Whether `q` is **canonical**: storing it and reading it back through
/// [`Rotation::from_quaternion`] yields `q` again, bit for bit.
fn is_canonical(q: [f64; 4]) -> bool {
    normalising_pass(q) == Some(q)
}

/// `q` with component `index`'s **magnitude** moved `steps` representable
/// values (its sign untouched); `None` if that leaves the finite range.
fn nudge(q: [f64; 4], index: usize, steps: i64) -> Option<[f64; 4]> {
    let bits = q[index].to_bits();
    let magnitude = i64::try_from(bits & !F64_SIGN).ok()?;
    let moved = u64::try_from(magnitude.checked_add(steps)?).ok()?;
    if moved >= F64_INFINITY_BITS {
        return None;
    }
    let mut out = q;
    out[index] = f64::from_bits((bits & F64_SIGN) | moved);
    Some(out)
}

/// All four magnitudes moved together — the closest thing to a rescale that
/// is expressible in exact bit steps.
fn nudge_all(q: [f64; 4], steps: i64) -> Option<[f64; 4]> {
    let mut out = q;
    for index in 0..4 {
        out = nudge(out, index, steps)?;
    }
    Some(out)
}

/// The candidate representatives at distance `steps`, in the fixed order the
/// search consults them. Ten per distance: the two joint nudges first, then
/// each component down and up.
fn candidates(q: [f64; 4], steps: i64) -> [Option<[f64; 4]>; 10] {
    [
        nudge_all(q, -steps),
        nudge_all(q, steps),
        nudge(q, 0, -steps),
        nudge(q, 0, steps),
        nudge(q, 1, -steps),
        nudge(q, 1, steps),
        nudge(q, 2, -steps),
        nudge(q, 2, steps),
        nudge(q, 3, -steps),
        nudge(q, 3, steps),
    ]
}

/// The canonical `(w, x, y, z)` quaternion bits recorded for `rotation`: a
/// representative the reader reconstructs **exactly**, for *every* rotation.
///
/// # The constraint
///
/// `auga_core` exposes only the *normalising*
/// [`Rotation::from_quaternion`], so a reader necessarily applies
/// `q ↦ q / ‖q‖` to whatever this writer stored. The container's byte image
/// is therefore stable under replay-and-re-record — the property the pinned
/// stream hash rests on — **iff** the stored components satisfy
/// `normalise(c) == c`. Call such a `c` *canonical*.
///
/// # Why iterating `q ← normalise(q)` is wrong, and cannot be repaired
///
/// The obvious writer normalises repeatedly until it stops moving. It does
/// not stop. Measured with Floyd cycle detection over 200 000
/// rotations per population: the orbit of `normalise` reaches its terminal
/// cycle only after a tail of up to **83 486** passes; **0.10 – 0.19 %** of
/// rotations need more than 14; 4 of 200 000 `from_axis_angle` rotations had
/// not arrived after 100 000; and **0.55 – 0.87 %** never reach a fixed point
/// at all, ending in a 2- or 3-cycle. Raising a pass bound cannot repair
/// that: bounded, it refuses
/// ordinary rotations; unbounded, it is a
/// live-path loop with a five-figure worst case that also *moves* the
/// recorded value by tens of thousands of ulps.
///
/// # What this does instead
///
/// It **searches** for a canonical representative near the rotation, in a
/// deterministic order, and never refuses:
///
/// 1. if the rotation's own components are canonical, they are recorded
///    verbatim (**70.8 %** of rotations, and *every* rotation that this
///    codec itself decoded — so a replayed session is a fixed point of the
///    whole pipeline, not merely of the codec);
/// 2. otherwise one normalising pass is tried (a further **26.5 %**);
/// 3. otherwise the search widens by one representable step at a time over
///    the ten [`candidates`] per distance (**2.67 %** settle at one step,
///    **0.004 %** at two).
///
/// **Termination.** Each widening consults candidates strictly further from
/// the rotation, and every ray leaves the finite `f64` range after finitely
/// many steps, at which point the loop stops: there is no bound to fall off
/// and no input on which this diverges.
///
/// **Fidelity.** The representative differs from the rotation the caller
/// supplied by at most a few units in the last place of one component — a
/// relative perturbation below `2⁻⁵⁰`, far under any σ this system quotes —
/// and it is recorded *as* the session's value, so what a replay reads back
/// is exactly what the container says. Nothing is silently renormalised on
/// the read side.
pub(super) fn canonical_quaternion(rotation: &Rotation) -> [f64; 4] {
    let q = rotation.quaternion();
    if is_canonical(q) {
        return q;
    }
    let Some(once) = normalising_pass(q) else {
        // Unreachable through a live `Rotation` (it is a unit quaternion by
        // construction); recorded verbatim rather than invented.
        return q;
    };
    if is_canonical(once) {
        return once;
    }
    let mut steps: i64 = 1;
    loop {
        let mut any_in_range = false;
        for candidate in candidates(once, steps).into_iter().flatten() {
            any_in_range = true;
            if is_canonical(candidate) {
                return candidate;
            }
        }
        if !any_in_range {
            return once;
        }
        steps = steps.saturating_add(1);
    }
}

fn read_rotation(cur: &mut Cursor<'_>, what: &'static str) -> Result<Rotation, SessionFormatError> {
    let [w, x, y, z] = cur.f64_array::<4>(what)?;
    Rotation::from_quaternion(w, x, y, z).map_err(|_| SessionFormatError::DegenerateRotation)
}

// Calibration records

/// Appends the canonical encoding of one [`SensorMount`]
/// (at most [`CALIBRATION_RECORD_MAX_LEN`] bytes).
pub(super) fn encode_mount(
    out: &mut Vec<u8>,
    mount: &SensorMount,
) -> Result<(), SessionFormatError> {
    put_u32(out, mount.sensor.get());
    put_u32(out, mount.body.get());
    for v in mount.body_from_sensor.translation() {
        put_f64(out, v);
    }
    for v in canonical_quaternion(&mount.body_from_sensor.rotation()) {
        put_f64(out, v);
    }
    for v in mount.covariance.as_row_major() {
        put_f64(out, *v);
    }
    out.extend_from_slice(&mount.calibration.0);
    match &mount.provenance {
        MountProvenance::Calibrated { tool, tool_version } => {
            out.push(1);
            put_u16(out, tool.byte_len());
            out.extend_from_slice(tool.as_str().as_bytes());
            put_u16(out, tool_version.byte_len());
            out.extend_from_slice(tool_version.as_str().as_bytes());
        }
        MountProvenance::StaticTransform {
            parent_frame,
            child_frame,
        } => {
            out.push(2);
            put_u16(out, parent_frame.byte_len());
            out.extend_from_slice(parent_frame.as_str().as_bytes());
            put_u16(out, child_frame.byte_len());
            out.extend_from_slice(child_frame.as_str().as_bytes());
        }
        _ => return Err(SessionFormatError::InvalidMountProvenance),
    }
    Ok(())
}

/// Reads one calibration record back.
pub(super) fn decode_mount(
    cur: &mut Cursor<'_>,
    budget: &mut DecodeBudget,
) -> Result<SensorMount, SessionFormatError> {
    const WHAT: &str = "calibration record";
    let sensor = SourceId::new(cur.u32(WHAT)?);
    let body = BodyId::new(cur.u32(WHAT)?);
    let translation = cur.f64_array::<3>(WHAT)?;
    let rotation = read_rotation(cur, WHAT)?;
    let mut rows = [0.0_f64; 36];
    for slot in &mut rows {
        *slot = cur.f64(WHAT)?;
    }
    let covariance =
        Covariance6::from_row_major(rows).map_err(|_| SessionFormatError::InvalidCovariance)?;
    let calibration = CalibrationHash(
        cur.take(WHAT, 32)?
            .try_into()
            .map_err(|_| SessionFormatError::Truncated { what: WHAT })?,
    );
    let tag = cur.u8(WHAT)?;
    let first = read_bounded_text(cur, WHAT, budget)?;
    let second = read_bounded_text(cur, WHAT, budget)?;
    let provenance = match tag {
        1 => MountProvenance::Calibrated {
            tool: first,
            tool_version: second,
        },
        2 => MountProvenance::StaticTransform {
            parent_frame: first,
            child_frame: second,
        },
        _ => return Err(SessionFormatError::InvalidMountProvenance),
    };
    SensorMount::new(
        sensor,
        body,
        Pose::<Sensor, Body>::from_parts(sensor, body, translation, rotation)?,
        covariance,
        calibration,
        provenance,
    )
    .map_err(|_| SessionFormatError::InvalidMountProvenance)
}

fn read_bounded_text(
    cur: &mut Cursor<'_>,
    what: &'static str,
    budget: &mut DecodeBudget,
) -> Result<BoundedText, SessionFormatError> {
    let len = usize::from(cur.u16(what)?);
    if len == 0 || len > 256 {
        return Err(SessionFormatError::InvalidMountProvenance);
    }
    budget.consume(len, "calibration records")?;
    let bytes = cur.take(what, len)?;
    let text =
        core::str::from_utf8(bytes).map_err(|_| SessionFormatError::InvalidMountProvenance)?;
    BoundedText::new(text).map_err(|error| match error {
        auga_core::BoundedTextError::AllocationFailed => SessionFormatError::AllocationFailed {
            what: "mount provenance text",
        },
        _ => SessionFormatError::InvalidMountProvenance,
    })
}

// Event records

/// The ordering key of an encoded record: `(stamp, source_id, seq, kind)`.
///
/// The first three components are the replay order fixes. `kind` is
/// consulted **only** when all three tie, so it refines the stated rule
/// without ever contradicting it; a clock-model update (`kind` 0) then
/// precedes an observation (`kind` 1) at the same instant, which is the order
/// the model must be in place for the observation to be interpreted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct RecordKey {
    pub(super) stamp_ns: i64,
    pub(super) source: u32,
    pub(super) seq: u64,
    pub(super) kind: u8,
}

impl RecordKey {
    /// Reads the key out of an encoded record's fixed prefix.
    pub(super) fn of(record: &[u8]) -> Result<Self, SessionFormatError> {
        let mut cur = Cursor::new(record);
        let kind = cur.u8("record prefix")?;
        let stamp_ns = cur.i64("record prefix")?;
        let source = cur.u32("record prefix")?;
        let seq = cur.u64("record prefix")?;
        Ok(Self {
            stamp_ns,
            source,
            seq,
            kind,
        })
    }
}

/// The canonical byte encoding of one [`SessionEvent`].
///
/// Layout — `kind · stamp_ns · source · seq · payload_len · payload`, with the
/// [`RECORD_PREFIX_LEN`]-byte prefix carrying the ordering key so a reader can
/// verify canonical order without decoding payloads:
///
/// | Offset | Bytes | Content |
/// |---|---|---|
/// | 0 | 1 | record kind: `0` clock, `1` observation |
/// | 1 | 8 | ordering stamp, `i64` nanoseconds |
/// | 9 | 4 | ordering `SourceId`, `u32` |
/// | 13 | 8 | ordering sequence number, `u64` |
/// | 21 | 4 | payload length, `u32` |
/// | 25 | *len* | the payload |
///
/// A clock event has no sequence number of its own; it records `0`, which
/// places the mapping ahead of the observations it explains.
pub(super) fn encode_event(event: &SessionEvent) -> Result<Vec<u8>, SessionFormatError> {
    #[cfg(test)]
    EVENT_ENCODE_CALLS.with(|calls| calls.set(calls.get().wrapping_add(1)));
    let mut out = Vec::new();
    let mut payload = Vec::new();
    encode_event_into(&mut out, &mut payload, event)?;
    Ok(out)
}

#[cfg(test)]
std::thread_local! {
    static EVENT_ENCODE_CALLS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn reset_event_encode_calls() {
    EVENT_ENCODE_CALLS.with(|calls| calls.set(0));
}

#[cfg(test)]
pub(super) fn event_encode_calls() -> usize {
    EVENT_ENCODE_CALLS.with(core::cell::Cell::get)
}

/// Encoded length of one event record, calculated without allocating buffers.
/// The checked field counts and arithmetic mirror [`encode_event_into`].
pub(super) fn encoded_len(event: &SessionEvent) -> Result<usize, SessionFormatError> {
    let payload_len = match event {
        SessionEvent::Clock { .. } => 24,
        SessionEvent::Observation(obs) => encoded_payload_len(&obs.payload)?,
        other => {
            let _ = other;
            return Err(SessionFormatError::UnsupportedEvent);
        }
    };
    u32::try_from(payload_len).map_err(|_| SessionFormatError::CountOverflow {
        what: "event payload",
    })?;
    RECORD_PREFIX_LEN
        .checked_add(payload_len)
        .ok_or(SessionFormatError::CountOverflow {
            what: "event record",
        })
}

/// [`encode_event`] into caller-owned buffers, so a reader re-encoding every
/// record for the canonical check reuses two allocations instead of making
/// two per record. Clears both buffers first; `payload` is scratch.
pub(super) fn encode_event_into(
    out: &mut Vec<u8>,
    payload: &mut Vec<u8>,
    event: &SessionEvent,
) -> Result<(), SessionFormatError> {
    out.clear();
    payload.clear();
    let payload_capacity = match event {
        SessionEvent::Clock { .. } => 24,
        SessionEvent::Observation(obs) => encoded_payload_len(&obs.payload)?,
        other => {
            let _ = other;
            return Err(SessionFormatError::UnsupportedEvent);
        }
    };
    payload.try_reserve_exact(payload_capacity).map_err(|_| {
        SessionFormatError::AllocationFailed {
            what: "event payload encoding",
        }
    })?;
    let (kind, stamp, source, seq) = match event {
        SessionEvent::Clock { source, model } => {
            encode_clock_model(payload, model);
            (KIND_CLOCK, model.updated, *source, 0_u64)
        }
        SessionEvent::Observation(obs) => {
            encode_payload(payload, &obs.payload)?;
            (KIND_OBSERVATION, obs.stamp, obs.source, obs.seq)
        }
        // `SessionEvent` is `#[non_exhaustive]`; an unknown variant is refused
        // rather than dropped.
        other => {
            let _ = other;
            return Err(SessionFormatError::UnsupportedEvent);
        }
    };

    let record_len =
        RECORD_PREFIX_LEN
            .checked_add(payload.len())
            .ok_or(SessionFormatError::CountOverflow {
                what: "event record",
            })?;
    out.try_reserve(record_len)
        .map_err(|_| SessionFormatError::AllocationFailed {
            what: "event encoding",
        })?;
    put_u8(out, kind);
    put_i64(out, stamp.as_nanos());
    put_u32(out, source.get());
    put_u64(out, seq);
    put_count(out, "event payload", payload.len())?;
    out.extend_from_slice(payload);
    Ok(())
}

fn encoded_payload_len(payload: &Payload) -> Result<usize, SessionFormatError> {
    let (base, count, width): (usize, usize, usize) = match payload {
        Payload::Image(image) => (1 + 4 + 4 + 1 + 4, image.data().len(), 1),
        Payload::Depth(depth) => {
            let validity = depth.validity().len().div_ceil(8);
            let n = depth
                .depth()
                .len()
                .checked_mul(DEPTH_SAMPLE_LEN)
                .and_then(|n| n.checked_add(validity))
                .ok_or(SessionFormatError::CountOverflow {
                    what: "depth payload",
                })?;
            (1 + 4 + 4 + 4 + 4, n, 1)
        }
        Payload::Poses(samples) => (1 + 4, samples.len(), POSE_SAMPLE_LEN),
        Payload::Markers(markers) => (1 + 4, markers.len(), MARKER_SAMPLE_LEN),
        Payload::Illumination(_) => return Ok(1),
        other => {
            let _ = other;
            return Err(SessionFormatError::UnsupportedPayload);
        }
    };
    let count_what = match payload {
        Payload::Image(_) => "image data",
        Payload::Depth(_) => "depth samples",
        Payload::Poses(_) => "pose samples",
        Payload::Markers(_) => "marker samples",
        Payload::Illumination(_) => return Ok(1),
        other => {
            let _ = other;
            return Err(SessionFormatError::UnsupportedPayload);
        }
    };
    u32::try_from(count).map_err(|_| SessionFormatError::CountOverflow { what: count_what })?;
    base.checked_add(
        count
            .checked_mul(width)
            .ok_or(SessionFormatError::CountOverflow {
                what: "event payload",
            })?,
    )
    .ok_or(SessionFormatError::CountOverflow {
        what: "event payload",
    })
}

/// Decodes one record produced by [`encode_event`].
pub(super) fn decode_event(
    record: &[u8],
    decoded_budget: &mut DecodeBudget,
) -> Result<SessionEvent, SessionFormatError> {
    let mut cur = Cursor::new(record);
    let kind = cur.u8("record prefix")?;
    let stamp = Timestamp::from_nanos(cur.i64("record prefix")?);
    let source = SourceId::new(cur.u32("record prefix")?);
    let seq = cur.u64("record prefix")?;
    let len = cur.count("record prefix")?;
    let payload_bytes = cur.take("event payload", len)?;
    if cur.remaining() != 0 {
        return Err(SessionFormatError::TrailingBytes {
            what: "event record",
        });
    }
    let mut payload = Cursor::new(payload_bytes);

    let event = match kind {
        KIND_CLOCK => {
            let model = decode_clock_model(&mut payload, stamp)?;
            SessionEvent::Clock { source, model }
        }
        KIND_OBSERVATION => SessionEvent::Observation(Observation {
            source,
            seq,
            stamp,
            payload: decode_payload(&mut payload, decoded_budget)?,
        }),
        found => return Err(SessionFormatError::UnknownRecordKind { found }),
    };
    if payload.remaining() != 0 {
        return Err(SessionFormatError::TrailingBytes {
            what: "event payload",
        });
    }
    Ok(event)
}

/// Clock payload: `offset_ns · drift_ppm · confidence` (24 bytes). The
/// `updated` instant is the record's ordering stamp and is not repeated.
fn encode_clock_model(out: &mut Vec<u8>, model: &ClockModel) {
    put_i64(out, model.offset.as_nanos());
    put_f64(out, model.drift_ppm);
    // The container preserves the number bit for bit and interprets nothing.

    put_f64(out, model.confidence.get());
}

fn decode_clock_model(
    cur: &mut Cursor<'_>,
    updated: Timestamp,
) -> Result<ClockModel, SessionFormatError> {
    const WHAT: &str = "clock model";
    let offset = Duration::from_nanos(cur.i64(WHAT)?);
    let drift_ppm = cur.f64(WHAT)?;
    let confidence =
        Probability::new(cur.f64(WHAT)?).map_err(|_| SessionFormatError::InvalidProbability)?;
    Ok(ClockModel {
        offset,
        drift_ppm,
        confidence,
        updated,
    })
}

// Observation payloads

fn encode_payload(out: &mut Vec<u8>, payload: &Payload) -> Result<(), SessionFormatError> {
    match payload {
        Payload::Image(image) => {
            put_u8(out, PAYLOAD_IMAGE);
            put_u32(out, image.width());
            put_u32(out, image.height());
            put_u8(out, pixel_format_tag(image.format())?);
            put_count(out, "image data", image.data().len())?;
            out.extend_from_slice(image.data());
        }
        Payload::Depth(depth) => {
            put_u8(out, PAYLOAD_DEPTH);
            put_u32(out, depth.width());
            put_u32(out, depth.height());
            put_count(out, "depth samples", depth.depth().len())?;
            for d in depth.depth() {
                put_f32(out, *d);
            }
            encode_validity(out, depth.validity())?;
        }
        Payload::Poses(samples) => {
            put_u8(out, PAYLOAD_POSES);
            put_count(out, "pose samples", samples.len())?;
            for sample in samples {
                encode_pose_sample(out, sample);
            }
        }
        Payload::Markers(markers) => {
            put_u8(out, PAYLOAD_MARKERS);
            put_count(out, "marker samples", markers.len())?;
            for marker in markers {
                for v in marker.position {
                    put_f64(out, v);
                }
                match marker.label {
                    Some(label) => {
                        put_u8(out, 1);
                        put_u32(out, label);
                    }
                    None => {
                        put_u8(out, 0);
                        put_u32(out, 0);
                    }
                }
            }
        }
        Payload::Illumination(_) => {
            // `IlluminationSample` is a documented stub with no fields; the
            // tag alone is the whole honest content.
            put_u8(out, PAYLOAD_ILLUMINATION);
        }
        // `Payload` is `#[non_exhaustive]`: a new kind is
        // refused loudly rather than recorded as something else.
        other => {
            let _ = other;
            return Err(SessionFormatError::UnsupportedPayload);
        }
    }
    Ok(())
}

fn decode_payload(
    cur: &mut Cursor<'_>,
    decoded_budget: &mut DecodeBudget,
) -> Result<Payload, SessionFormatError> {
    const WHAT: &str = "observation payload";
    match cur.u8(WHAT)? {
        PAYLOAD_IMAGE => {
            let width = cur.u32("image header")?;
            let height = cur.u32("image header")?;
            let format = pixel_format_of(cur.u8("image header")?)?;
            let len = cur.count("image data")?;
            let source = cur.take("image data", len)?;
            decoded_budget.consume(len, "image data")?;
            let mut data = Vec::new();
            data.try_reserve_exact(len)
                .map_err(|_| SessionFormatError::AllocationFailed { what: "image data" })?;
            data.extend_from_slice(source);
            let image = ImageBuf::new(width, height, format, Buf::from_vec(data))
                .map_err(|_| SessionFormatError::InvalidBuffer { what: "image" })?;
            Ok(Payload::Image(image))
        }
        PAYLOAD_DEPTH => {
            let width = cur.u32("depth header")?;
            let height = cur.u32("depth header")?;
            let n = cur.count("depth samples")?;
            ensure_minimum_items(cur, n, DEPTH_SAMPLE_LEN, "depth samples")?;
            let mut depth = Vec::new();
            reserve_items(&mut depth, n, "depth samples", decoded_budget)?;
            for _ in 0..n {
                depth.push(cur.f32("depth samples")?);
            }
            let validity = decode_validity(cur, decoded_budget)?;
            let buf = DepthBuf::new(width, height, Buf::from_vec(depth), validity)
                .map_err(|_| SessionFormatError::InvalidBuffer { what: "depth" })?;
            Ok(Payload::Depth(buf))
        }
        PAYLOAD_POSES => {
            let n = cur.count("pose samples")?;
            ensure_minimum_items(cur, n, POSE_SAMPLE_LEN, "pose samples")?;
            let mut samples = Vec::new();
            reserve_items(&mut samples, n, "pose samples", decoded_budget)?;
            for _ in 0..n {
                samples.push(decode_pose_sample(cur)?);
            }
            Ok(Payload::Poses(samples))
        }
        PAYLOAD_MARKERS => {
            let n = cur.count("marker samples")?;
            ensure_minimum_items(cur, n, MARKER_SAMPLE_LEN, "marker samples")?;
            let mut markers = Vec::new();
            reserve_items(&mut markers, n, "marker samples", decoded_budget)?;
            for _ in 0..n {
                let position = cur.f64_array::<3>("marker samples")?;
                let present = cur.u8("marker samples")?;
                let raw = cur.u32("marker samples")?;
                let label = match present {
                    0 => None,
                    1 => Some(raw),
                    found => {
                        return Err(SessionFormatError::UnknownFlag {
                            what: "marker label",
                            found,
                        });
                    }
                };
                markers.push(MarkerSample { position, label });
            }
            Ok(Payload::Markers(markers))
        }
        PAYLOAD_ILLUMINATION => Ok(Payload::Illumination(auga_core::IlluminationSample::new())),
        found => Err(SessionFormatError::UnknownPayloadKind { found }),
    }
}

/// One pose sample: `body · stamp · translation · rotation ·
/// mean_marker_error` ([`POSE_SAMPLE_LEN`] = 76 bytes). Infallible, as
/// [`encode_mount`].
fn encode_pose_sample(out: &mut Vec<u8>, sample: &RigidBodySample) {
    put_u32(out, sample.body.get());
    put_i64(out, sample.stamp.as_nanos());
    for v in sample.pose.translation() {
        put_f64(out, v);
    }
    for v in canonical_quaternion(&sample.pose.rotation()) {
        put_f64(out, v);
    }
    put_f64(out, sample.mean_marker_error);
}

fn decode_pose_sample(cur: &mut Cursor<'_>) -> Result<RigidBodySample, SessionFormatError> {
    const WHAT: &str = "pose sample";
    let body = BodyId::new(cur.u32(WHAT)?);
    let stamp = Timestamp::from_nanos(cur.i64(WHAT)?);
    let translation = cur.f64_array::<3>(WHAT)?;
    let rotation = read_rotation(cur, WHAT)?;
    let mean_marker_error = cur.f64(WHAT)?;
    Ok(RigidBodySample {
        body,
        stamp,
        pose: Pose::<Body, World>::from_parts(body, (), translation, rotation)?,
        mean_marker_error,
    })
}

/// Validity mask: `sample_count · ceil(count / 8)` bytes, bit `i % 8` of byte
/// `i / 8`, least-significant bit first. Written from the mask's own
/// per-sample answers, so no assumption is made about its internal word size.
fn encode_validity(out: &mut Vec<u8>, mask: &ValidityMask) -> Result<(), SessionFormatError> {
    put_count(out, "validity mask", mask.len())?;
    let mut byte = 0_u8;
    let mut filled = 0_u32;
    for i in 0..mask.len() {
        if mask.get(i) == Some(true) {
            byte |= 1 << filled;
        }
        filled += 1;
        if filled == 8 {
            put_u8(out, byte);
            byte = 0;
            filled = 0;
        }
    }
    if filled != 0 {
        put_u8(out, byte);
    }
    Ok(())
}

fn decode_validity(
    cur: &mut Cursor<'_>,
    decoded_budget: &mut DecodeBudget,
) -> Result<ValidityMask, SessionFormatError> {
    const WHAT: &str = "validity mask";
    let n = cur.count(WHAT)?;
    let bytes = cur.take(WHAT, n.div_ceil(8))?;
    let decoded_bytes = n
        .div_ceil(64)
        .checked_mul(core::mem::size_of::<u64>())
        .ok_or(SessionFormatError::CountOverflow { what: WHAT })?;
    decoded_budget.consume(decoded_bytes, WHAT)?;
    ValidityMask::try_from_fn(n, |i| {
        bytes
            .get(i / 8)
            .copied()
            .is_some_and(|byte| byte & (1 << (i % 8)) != 0)
    })
    .map_err(|_| SessionFormatError::AllocationFailed { what: WHAT })
}

fn ensure_minimum_items(
    cur: &Cursor<'_>,
    count: usize,
    min_encoded_bytes: usize,
    what: &'static str,
) -> Result<(), SessionFormatError> {
    let minimum = count
        .checked_mul(min_encoded_bytes)
        .ok_or(SessionFormatError::CountOverflow { what })?;
    if minimum > cur.remaining() {
        return Err(SessionFormatError::Truncated { what });
    }
    Ok(())
}

fn reserve_items<T>(
    out: &mut Vec<T>,
    count: usize,
    what: &'static str,
    decoded_budget: &mut DecodeBudget,
) -> Result<(), SessionFormatError> {
    let bytes = count
        .checked_mul(core::mem::size_of::<T>())
        .ok_or(SessionFormatError::CountOverflow { what })?;
    decoded_budget.consume(bytes, what)?;
    out.try_reserve_exact(count)
        .map_err(|_| SessionFormatError::AllocationFailed { what })
}

fn pixel_format_tag(format: PixelFormat) -> Result<u8, SessionFormatError> {
    match format {
        PixelFormat::Mono8 => Ok(PIXEL_MONO8),
        PixelFormat::Rgb8 => Ok(PIXEL_RGB8),
        // `PixelFormat` is `#[non_exhaustive]`; a format added later needs a
        // format-version bump, not a guessed tag.
        other => {
            let _ = other;
            Err(SessionFormatError::UnsupportedPayload)
        }
    }
}

fn pixel_format_of(tag: u8) -> Result<PixelFormat, SessionFormatError> {
    match tag {
        PIXEL_MONO8 => Ok(PixelFormat::Mono8),
        PIXEL_RGB8 => Ok(PixelFormat::Rgb8),
        found => Err(SessionFormatError::UnknownPixelFormat { found }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use auga_core::{IlluminationSample, Observation, SourceId, Timestamp};

    fn observation(payload: Payload) -> SessionEvent {
        SessionEvent::Observation(Observation {
            source: SourceId::new(3),
            seq: 4,
            stamp: Timestamp::from_nanos(5),
            payload,
        })
    }

    #[test]
    fn encoded_len_matches_encoded_fixture_for_every_event_variant() {
        let image = auga_core::ImageBuf::new(
            1,
            1,
            auga_core::PixelFormat::Rgb8,
            auga_core::Buf::from_vec(vec![1, 2, 3]),
        )
        .expect("valid image fixture");
        let depth = auga_core::DepthBuf::new(
            1,
            1,
            auga_core::Buf::from_vec(vec![1.5_f32]),
            auga_core::ValidityMask::from_bools(&[true]),
        )
        .expect("valid depth fixture");
        let events = [
            SessionEvent::Clock {
                source: SourceId::new(2),
                model: auga_core::ClockModel {
                    offset: auga_core::Duration::from_nanos(1),
                    drift_ppm: 0.0,
                    confidence: auga_core::Probability::new(0.5).expect("valid probability"),
                    updated: Timestamp::from_nanos(6),
                },
            },
            observation(Payload::Image(image)),
            observation(Payload::Depth(depth)),
            observation(Payload::Poses(Vec::new())),
            observation(Payload::Markers(vec![auga_core::MarkerSample {
                position: [1.0, 2.0, 3.0],
                label: Some(7),
            }])),
            observation(Payload::Illumination(IlluminationSample::new())),
        ];

        for event in &events {
            let bytes = encode_event(event).expect("fixture encodes");
            assert_eq!(encoded_len(event).expect("fixture length"), bytes.len());
        }
    }

    /// A deterministic pseudo-random stream. A fixed multiplier and seed, so
    /// every value this test visits is reproducible by construction and no
    /// RNG crate reaches the workspace.
    struct Lcg(u64);

    impl Lcg {
        fn next_bits(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0
        }

        /// A value in `[-1, 1)`, built from the top 53 bits.
        fn symmetric(&mut self) -> f64 {
            let unit = (self.next_bits() >> 11) as f64 / (1_u64 << 53) as f64;
            unit * 2.0 - 1.0
        }
    }

    /// [`canonical_quaternion`] returns a **canonical** representative — one
    /// the reader reconstructs bit for bit — for every rotation, and it never
    /// refuses.
    ///
    /// Repeated normalization with a fixed pass bound can fail to converge.
    /// `q ← normalise(q)` with a bound of 8 and returned `UnstableRotation`
    /// past it, which rejected ~0.5–1.2 % of ordinary rotations; the
    /// committed fixture happened to contain only rotations that converge, so
    /// the fixture alone never exposed it. The sweeps below are wide enough that a
    /// mechanism which fails on a fraction of a percent cannot hide.
    #[test]
    fn canonical_quaternion_is_canonical_for_every_rotation() {
        let mut rng = Lcg(0x2026_0807_0001);
        let mut checked = 0_u32;
        let mut moved = 0_u32;

        let check = |rotation: &Rotation, checked: &mut u32, moved: &mut u32| {
            let canonical = canonical_quaternion(rotation);
            let [w, x, y, z] = canonical;
            assert_eq!(
                Rotation::from_quaternion(w, x, y, z)
                    .expect("a canonical representative is a valid rotation")
                    .quaternion(),
                canonical,
                "not canonical for {:?}",
                rotation.quaternion()
            );
            // Recording is idempotent: a rotation this codec decoded is
            // recorded verbatim, so replay is a fixed point of the pipeline.
            let decoded = Rotation::from_quaternion(w, x, y, z).expect("valid");
            assert_eq!(canonical_quaternion(&decoded), canonical);
            if rotation.quaternion() != canonical {
                *moved += 1;
            }
            *checked += 1;
        };

        // 1. Integer lattice: every one
        //    of these is a rotation with an exactly stated value.
        for w in -3..=3_i32 {
            for x in -3..=3_i32 {
                for y in -3..=3_i32 {
                    for z in -3..=3_i32 {
                        let Ok(rotation) = Rotation::from_quaternion(
                            f64::from(w),
                            f64::from(x),
                            f64::from(y),
                            f64::from(z),
                        ) else {
                            continue; // the all-zero point carries no orientation
                        };
                        check(&rotation, &mut checked, &mut moved);
                    }
                }
            }
        }

        // 2. `from_axis_angle` — the natural constructor, and the population
        //    the canonicalization routine must handle.
        for _ in 0..20_000 {
            let axis = [rng.symmetric(), rng.symmetric(), rng.symmetric()];
            let angle = rng.symmetric() * core::f64::consts::PI;
            let Ok(rotation) = Rotation::from_axis_angle(axis, angle) else {
                continue;
            };
            check(&rotation, &mut checked, &mut moved);
        }

        // 3. Raw components, and f32-wire-shaped components — the shape the
        //    NatNet path delivers.
        for _ in 0..20_000 {
            let raw = [
                rng.symmetric(),
                rng.symmetric(),
                rng.symmetric(),
                rng.symmetric(),
            ];
            if let Ok(rotation) = Rotation::from_quaternion(raw[0], raw[1], raw[2], raw[3]) {
                check(&rotation, &mut checked, &mut moved);
            }
            let wire = [
                f64::from(raw[0] as f32),
                f64::from(raw[1] as f32),
                f64::from(raw[2] as f32),
                f64::from(raw[3] as f32),
            ];
            if let Ok(rotation) = Rotation::from_quaternion(wire[0], wire[1], wire[2], wire[3]) {
                check(&rotation, &mut checked, &mut moved);
            }
        }

        assert!(checked > 60_000, "only {checked} rotations checked");
        assert!(
            moved > 0,
            "the sweep must contain rotations whose own components are not \
             canonical, or this test proves nothing"
        );
    }

    /// The representative is *near* the rotation it stands for: the search
    /// may move a component, but only by units in the last place, so the
    /// recorded orientation is the caller's to well within any σ this system
    /// quotes. Stated as a bound and checked, not assumed.
    #[test]
    fn the_canonical_representative_is_within_a_few_ulps() {
        let mut rng = Lcg(0x2026_0807_0002);
        let mut worst_ulps = 0_u64;
        for _ in 0..20_000 {
            let axis = [rng.symmetric(), rng.symmetric(), rng.symmetric()];
            let angle = rng.symmetric() * core::f64::consts::PI;
            let Ok(rotation) = Rotation::from_axis_angle(axis, angle) else {
                continue;
            };
            let before = rotation.quaternion();
            let after = canonical_quaternion(&rotation);
            for (b, a) in before.iter().zip(after.iter()) {
                assert_eq!(
                    b.is_sign_negative(),
                    a.is_sign_negative(),
                    "the search never flips a sign"
                );
                let gap = (b.to_bits() & !F64_SIGN).abs_diff(a.to_bits() & !F64_SIGN);
                worst_ulps = worst_ulps.max(gap);
            }
        }
        assert!(
            worst_ulps <= 8,
            "the canonical representative moved {worst_ulps} ulps; the search \
             is supposed to find one within a couple"
        );
    }

    #[test]
    fn degenerate_rotation_is_refused_not_fabricated() {
        // A rotation cannot be *built* degenerate through the core's
        // constructor, so the refusal is exercised on the read path: a stored
        // all-zero quaternion has no orientation and must not be invented.
        let mut bytes = Vec::new();
        for _ in 0..4 {
            put_f64(&mut bytes, 0.0);
        }
        let mut cur = Cursor::new(&bytes);
        assert_eq!(
            read_rotation(&mut cur, "test"),
            Err(SessionFormatError::DegenerateRotation)
        );
    }

    /// The packed validity mask survives every length around a byte boundary,
    /// including the empty mask and a partial tail byte.
    #[test]
    fn validity_mask_round_trips_at_every_boundary() {
        for len in 0..=17_usize {
            let flags: Vec<bool> = (0..len).map(|i| i % 3 != 0).collect();
            let mask = ValidityMask::from_bools(&flags);
            let mut bytes = Vec::new();
            encode_validity(&mut bytes, &mask).expect("encodes");
            assert_eq!(
                bytes.len(),
                4 + len.div_ceil(8),
                "len {len}: count plus packed bits, nothing more"
            );
            let mut cur = Cursor::new(&bytes);
            let mut budget = DecodeBudget::new(usize::MAX);
            let back = decode_validity(&mut cur, &mut budget).expect("decodes");
            assert_eq!(back, mask, "len {len}");
            assert_eq!(cur.remaining(), 0, "len {len}: no slack");
        }
    }

    #[test]
    fn unknown_tags_are_refused() {
        assert_eq!(
            pixel_format_of(0),
            Err(SessionFormatError::UnknownPixelFormat { found: 0 })
        );
        let mut bytes = Vec::new();
        put_u8(&mut bytes, 200);
        let mut cur = Cursor::new(&bytes);
        let mut budget = DecodeBudget::new(usize::MAX);
        assert!(matches!(
            decode_payload(&mut cur, &mut budget),
            Err(SessionFormatError::UnknownPayloadKind { found: 200 })
        ));

        // An unknown record kind, with a well-formed prefix around it.
        let mut record = Vec::new();
        put_u8(&mut record, 42);
        put_i64(&mut record, 0);
        put_u32(&mut record, 0);
        put_u64(&mut record, 0);
        put_u32(&mut record, 0);
        assert!(matches!(
            decode_event(&record, &mut budget),
            Err(SessionFormatError::UnknownRecordKind { found: 42 })
        ));
    }

    /// The ordering key is read out of the record's own prefix, so the sort
    /// never consults a side channel.
    #[test]
    fn record_key_is_read_from_the_encoded_prefix() {
        let event = SessionEvent::Observation(Observation {
            source: SourceId::new(9),
            seq: 77,
            stamp: Timestamp::from_nanos(-1_234),
            payload: Payload::Illumination(IlluminationSample::new()),
        });
        let record = encode_event(&event).expect("encodes");
        assert_eq!(
            RecordKey::of(&record).expect("prefix"),
            RecordKey {
                stamp_ns: -1_234,
                source: 9,
                seq: 77,
                kind: KIND_OBSERVATION,
            },
            "negative stamps survive the i64 round trip"
        );
        assert_eq!(record.len(), RECORD_PREFIX_LEN + 1);
    }

    /// The per-element encoded lengths that the reader's count checks and
    /// the decode-budget derivation rely on are the lengths the encoder
    /// actually writes. Expected values are counted field by field, by hand.
    #[test]
    fn element_length_constants_match_the_encoder() {
        // body u32 + stamp i64 + translation 3 × f64 + rotation 4 × f64 +
        // mean marker error f64 = 4 + 8 + 24 + 32 + 8.
        assert_eq!(POSE_SAMPLE_LEN, 76);
        // position 3 × f64 + label flag u8 + label u32 = 24 + 1 + 4.
        assert_eq!(MARKER_SAMPLE_LEN, 29);
        // sensor u32 + body u32 + translation 3 × f64 + rotation 4 × f64 +
        // covariance 36 × f64 = 4 + 4 + 24 + 32 + 288.
        assert_eq!(CALIBRATION_V2_PREFIX_LEN, 384);
        // record prefix (1 + 8 + 4 + 8 + 4) + payload tag 1.
        assert_eq!(MIN_RECORD_LEN, 26);

        let sample = RigidBodySample {
            body: BodyId::new(3),
            stamp: Timestamp::from_nanos(5),
            pose: Pose::<Body, World>::from_parts(
                BodyId::new(3),
                (),
                [0.5, -0.25, 2.0],
                Rotation::from_axis_angle([0.0, 0.0, 1.0], 0.5).expect("finite axis"),
            )
            .expect("finite pose"),
            mean_marker_error: 0.001,
        };
        let mut out = Vec::new();
        encode_pose_sample(&mut out, &sample);
        assert_eq!(out.len(), POSE_SAMPLE_LEN);

        let mut out = Vec::new();
        let markers = Payload::Markers(vec![MarkerSample {
            position: [1.0, 2.0, 3.0],
            label: Some(4),
        }]);
        encode_payload(&mut out, &markers).expect("encodes");
        // payload tag + marker count u32 + one marker.
        assert_eq!(out.len(), 1 + 4 + MARKER_SAMPLE_LEN);

        let depth = DepthBuf::new(
            1,
            1,
            Buf::from_vec(vec![1.5_f32]),
            ValidityMask::from_bools(&[true]),
        )
        .expect("consistent 1 × 1 depth");
        let mut out = Vec::new();
        encode_payload(&mut out, &Payload::Depth(depth)).expect("encodes");
        // tag 1 + width 4 + height 4 + sample count 4 + one sample + mask
        // count 4 + one packed mask byte = 22.
        assert_eq!(out.len(), 1 + 4 + 4 + 4 + DEPTH_SAMPLE_LEN + 4 + 1);
        assert_eq!(out.len(), 22);

        let mount = SensorMount::new(
            SourceId::new(1),
            BodyId::new(2),
            Pose::<Sensor, Body>::from_parts(
                SourceId::new(1),
                BodyId::new(2),
                [0.0; 3],
                Rotation::identity(),
            )
            .expect("finite pose"),
            Covariance6::from_row_major([0.0; 36]).expect("valid covariance"),
            CalibrationHash([1; 32]),
            MountProvenance::Calibrated {
                tool: BoundedText::new("test").expect("valid fixture text"),
                tool_version: BoundedText::new("0").expect("valid fixture text"),
            },
        )
        .expect("valid mount");
        let mut out = Vec::new();
        encode_mount(&mut out, &mount).expect("current provenance encodes");
        assert_eq!(out.len(), CALIBRATION_V2_PREFIX_LEN + 1 + 2 + 4 + 2 + 1);
    }

    /// Rotations whose own components **and** one normalising pass are both
    /// non-canonical, so [`canonical_quaternion`] has to search; one for each
    /// of the ten positions in the documented one-step candidate order (index
    /// 0 is the joint nudge towards zero, 1 the joint nudge away from zero,
    /// then component 0 down and up, component 1 down and up, and so on).
    ///
    /// Found by a seeded scan (the [`Lcg`] above, seed `0x2026_1021_0001`,
    /// four raw components in `[-1, 1)` per draw) and stored as bit patterns,
    /// so each input is reproduced exactly. The expected representative is
    /// not stored: the test below derives it independently.
    const SEARCHED_ROTATIONS: [(usize, [u64; 4]); 10] = [
        (
            0,
            [
                0x3fd6_254d_898e_8ba8,
                0x3fcd_59f3_ae3b_e550,
                0x3fdb_dacd_5bae_dc18,
                0x3fea_9e2b_18c7_a4a0,
            ],
        ),
        (
            1,
            [
                0xbfec_93d2_2593_686e,
                0xbfd4_5bd1_545e_8e18,
                0xbfef_29db_cbbf_0f94,
                0x3fe1_36bc_8b04_6644,
            ],
        ),
        (
            2,
            [
                0xbfee_c784_3dd5_24ea,
                0x3fe7_26c3_0b38_6510,
                0x3fec_6b98_7910_51fe,
                0x3fce_a9fa_47fa_d1e8,
            ],
        ),
        (
            3,
            [
                0x3fdf_82e4_678a_5d20,
                0xbfcb_37e7_6566_9bc8,
                0xbfd7_8e40_461f_5dbc,
                0x3fcd_f0e7_6327_ea88,
            ],
        ),
        (
            4,
            [
                0xbfc8_00e0_1614_9908,
                0xbfdf_5033_d07f_4e74,
                0x3fdf_6fbd_0a9a_5b7c,
                0xbfe1_9889_6282_f64e,
            ],
        ),
        (
            5,
            [
                0x3fdb_2dd1_d180_4f48,
                0xbfe5_25da_0d97_794a,
                0x3fb4_e7fe_8ccf_ae70,
                0xbfe9_fb3e_57f0_9df2,
            ],
        ),
        (
            6,
            [
                0xbfd7_43a9_0d91_2e28,
                0xbfd6_2551_da2c_042c,
                0xbfe2_a978_abb9_6642,
                0xbfea_904c_e32b_11d8,
            ],
        ),
        (
            7,
            [
                0xbfd8_1899_c467_4cf8,
                0xbfe8_ae6d_987b_2460,
                0x3fe5_dcb9_0757_6b72,
                0x3fe7_9814_48d3_39f2,
            ],
        ),
        (
            8,
            [
                0xbfe4_868e_3188_4752,
                0x3fca_9d22_12bb_bbd0,
                0x3fe5_b114_5932_84e6,
                0xbfe9_ad51_0a33_85fa,
            ],
        ),
        (
            9,
            [
                0xbfef_ab74_9b86_0b46,
                0xbfe3_8e93_1ae7_95e2,
                0x3fee_b8ab_7f75_2f4c,
                0x3fef_6af4_836a_b4d4,
            ],
        ),
    ];

    /// Canonical by definition: a reader's `from_quaternion` hands the same
    /// four components back.
    fn reads_back_unchanged(q: [f64; 4]) -> bool {
        Rotation::from_quaternion(q[0], q[1], q[2], q[3]).is_ok_and(|r| r.quaternion() == q)
    }

    /// `x` with its magnitude one representable value smaller (towards
    /// zero), sign kept; `None` for a zero, which has no smaller magnitude.
    fn one_ulp_towards_zero(x: f64) -> Option<f64> {
        if x == 0.0 {
            None
        } else if x.is_sign_positive() {
            Some(x.next_down())
        } else {
            Some(x.next_up())
        }
    }

    /// `x` with its magnitude one representable value larger, sign kept;
    /// `None` if that leaves the finite range.
    fn one_ulp_away_from_zero(x: f64) -> Option<f64> {
        let moved = if x.is_sign_positive() {
            x.next_up()
        } else {
            x.next_down()
        };
        moved.is_finite().then_some(moved)
    }

    /// The documented one-step candidate order, built with `next_up` /
    /// `next_down` rather than the codec's bit arithmetic.
    fn documented_one_step_order(q: [f64; 4]) -> [Option<[f64; 4]>; 10] {
        let joint = |step: fn(f64) -> Option<f64>| -> Option<[f64; 4]> {
            Some([step(q[0])?, step(q[1])?, step(q[2])?, step(q[3])?])
        };
        let single = |index: usize, step: fn(f64) -> Option<f64>| -> Option<[f64; 4]> {
            let mut out = q;
            out[index] = step(q[index])?;
            Some(out)
        };
        [
            joint(one_ulp_towards_zero),
            joint(one_ulp_away_from_zero),
            single(0, one_ulp_towards_zero),
            single(0, one_ulp_away_from_zero),
            single(1, one_ulp_towards_zero),
            single(1, one_ulp_away_from_zero),
            single(2, one_ulp_towards_zero),
            single(2, one_ulp_away_from_zero),
            single(3, one_ulp_towards_zero),
            single(3, one_ulp_away_from_zero),
        ]
    }

    /// When neither the rotation's own components nor one normalising pass
    /// is canonical, the recorded representative is the **first** canonical
    /// candidate one step out, in the documented order — at every position
    /// of that order. The recorded bytes, and so every pinned stream hash,
    /// depend on which candidate wins, so the order is a contract and not an
    /// implementation detail.
    #[test]
    fn the_search_records_the_first_canonical_candidate_in_documented_order() {
        for (slot, bits) in SEARCHED_ROTATIONS {
            let [w, x, y, z] = bits.map(f64::from_bits);
            let rotation = Rotation::from_quaternion(w, x, y, z).expect("finite, non-zero norm");
            let own = rotation.quaternion();
            assert!(
                !reads_back_unchanged(own),
                "slot {slot}: own components must need more"
            );
            let once = Rotation::from_quaternion(own[0], own[1], own[2], own[3])
                .expect("unit quaternion")
                .quaternion();
            assert!(
                !reads_back_unchanged(once),
                "slot {slot}: one pass must not suffice"
            );

            let (first, expected) = documented_one_step_order(once)
                .into_iter()
                .enumerate()
                .find_map(|(i, c)| c.filter(|c| reads_back_unchanged(*c)).map(|c| (i, c)))
                .expect("a canonical candidate one step out");
            assert_eq!(first, slot, "fixture: the first canonical candidate moved");
            assert_eq!(
                canonical_quaternion(&rotation),
                expected,
                "slot {slot}: not the first canonical candidate in documented order"
            );
        }
    }

    /// A trailing byte inside an event record is corruption, not slack.
    #[test]
    fn trailing_bytes_in_a_record_are_refused() {
        let event = SessionEvent::Clock {
            source: SourceId::new(1),
            model: ClockModel {
                offset: Duration::from_nanos(-5),
                drift_ppm: 0.25,
                confidence: Probability::new(0.5).expect("in range"),
                updated: Timestamp::from_nanos(7),
            },
        };
        let mut record = encode_event(&event).expect("encodes");
        let mut budget = DecodeBudget::new(usize::MAX);
        assert!(decode_event(&record, &mut budget).is_ok());
        record.push(0);
        assert!(matches!(
            decode_event(&record, &mut budget),
            Err(SessionFormatError::TrailingBytes {
                what: "event record"
            })
        ));
    }
}
