//! Synthetic mocap **pose scheduling**: a closed-form trajectory
//! sampled into timed frames, with a scheduled tracking dropout and an
//! injected software-clock offset carried for the emitter.
//!
//! The trajectory itself is exact ([`CircleTrajectory`] — curved position,
//! constant-rate yaw), so a consumer that interpolates
//! the decoded samples has closed-form ground truth to check against. The
//! schedule is a pure function of its parameters: same inputs, same frames,
//! same [`digest`](SyntheticPoseSession::digest) — the determinism pin.
//!
//! This owns no wire format and no clock: it produces `World`-frame poses per
//! frame. The `World`→Motive conversion and the actual NatNet bytes are
//! `auga_io`'s synthetic source; the dropout here becomes a tracking-invalid
//! frame there, and the `clock_offset` is applied to the software timestamp.

use auga_core::{Body, BodyId, Duration, Pose, Timestamp, World};

use super::{AnalyticError, CircleTrajectory};

/// One scheduled frame: its number, its **true** session instant (before any
/// injected clock offset) and each tracked body's `World` pose — or `None`
/// for a scheduled dropout (a present-but-untracked frame).
#[derive(Debug, Clone)]
pub struct ScheduledFrame {
    /// Monotonic frame number.
    pub frame_number: i32,
    /// The true session instant of the frame (no clock offset applied).
    pub true_time: Timestamp,
    /// Per-body `World` pose, or `None` for a dropout.
    pub bodies: Vec<(BodyId, Option<Pose<Body, World>>)>,
}

/// A deterministic synthetic pose session: `n` frames of a closed-form
/// trajectory at fixed spacing, with a contiguous dropout window and an
/// injected clock offset.
#[derive(Debug, Clone)]
pub struct SyntheticPoseSession {
    body: BodyId,
    frames: Vec<ScheduledFrame>,
    clock_offset: Duration,
}

impl SyntheticPoseSession {
    /// Schedules `n` frames of `trajectory`, the first at `t0` and each `dt`
    /// after the last. Frames whose index lies in `dropout` emit the body as
    /// a tracking dropout; `clock_offset` is the software-clock offset the
    /// emitter injects.
    ///
    /// # Errors
    ///
    /// [`AnalyticError`] if the trajectory pose is ill-formed at any frame
    /// (it never is for a finite circle) or the timeline overflows.
    pub fn from_circle(
        trajectory: &CircleTrajectory,
        t0: Timestamp,
        dt: Duration,
        n: usize,
        dropout: core::ops::Range<usize>,
        clock_offset: Duration,
    ) -> Result<Self, AnalyticError> {
        let body = trajectory.body();
        let mut frames = Vec::with_capacity(n);
        for i in 0..n {
            let true_time = t0
                .checked_add(scale(dt, i))
                .ok_or(AnalyticError::Invalid(auga_core::InvalidValue::NonFinite))?;
            let pose = if dropout.contains(&i) {
                None
            } else {
                Some(trajectory.pose_at(true_time)?)
            };
            frames.push(ScheduledFrame {
                frame_number: i32::try_from(i).unwrap_or(i32::MAX),
                true_time,
                bodies: vec![(body, pose)],
            });
        }
        Ok(Self {
            body,
            frames,
            clock_offset,
        })
    }

    /// The scheduled frames.
    #[must_use]
    pub fn frames(&self) -> &[ScheduledFrame] {
        &self.frames
    }

    /// The tracked body.
    #[must_use]
    pub fn body(&self) -> BodyId {
        self.body
    }

    /// The injected software-clock offset the emitter applies.
    #[must_use]
    pub fn clock_offset(&self) -> Duration {
        self.clock_offset
    }

    /// A 64-bit FNV-1a digest over the whole schedule — the determinism pin.
    /// Covers every frame number, instant, body id, tracked/dropout flag and
    /// (for tracked frames) the pose translation and orientation. A change to
    /// any scheduled value changes the digest.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h = Fnv::new();
        h.write_i64(self.clock_offset.as_nanos());
        for f in &self.frames {
            h.write_i32(f.frame_number);
            h.write_i64(f.true_time.as_nanos());
            for (body, pose) in &f.bodies {
                h.write_u32(body.get());
                match pose {
                    None => h.write_u8(0),
                    Some(p) => {
                        h.write_u8(1);
                        for c in p.translation() {
                            h.write_f64(c);
                        }
                        for c in p.rotation().quaternion() {
                            h.write_f64(c);
                        }
                    }
                }
            }
        }
        h.finish()
    }
}

/// `dt · i` as a [`Duration`], saturating (the caller keeps `i` small).
fn scale(dt: Duration, i: usize) -> Duration {
    Duration::from_nanos(
        dt.as_nanos()
            .saturating_mul(i64::try_from(i).unwrap_or(i64::MAX)),
    )
}

/// A tiny FNV-1a 64-bit hasher — dependency-free, deterministic, and enough
/// to pin a synthetic stream (the harness already avoids `rand`; here it also
/// avoids pulling a hashing crate into the pin).
struct Fnv(u64);

impl Fnv {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    fn new() -> Self {
        Self(Self::OFFSET)
    }

    fn write_u8(&mut self, b: u8) {
        self.0 ^= u64::from(b);
        self.0 = self.0.wrapping_mul(Self::PRIME);
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u8(b);
        }
    }

    fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_i32(&mut self, v: i32) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_i64(&mut self, v: i64) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_f64(&mut self, v: f64) {
        // Canonicalise −0.0 to +0.0 so bit-identical values hash identically.
        let v = if v == 0.0 { 0.0 } else { v };
        self.write_bytes(&v.to_bits().to_le_bytes());
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn traj() -> CircleTrajectory {
        CircleTrajectory::new(BodyId::new(3), [0.0, 0.0, 0.5], 1.0, 2.0, 0.0, 0.2)
            .expect("valid circle")
    }

    #[test]
    fn schedule_marks_the_dropout_window() {
        let s = SyntheticPoseSession::from_circle(
            &traj(),
            Timestamp::ORIGIN,
            Duration::from_millis(100),
            6,
            2..4,
            Duration::from_millis(5),
        )
        .expect("schedules");
        assert_eq!(s.frames().len(), 6);
        // Frames 2 and 3 are dropouts; the rest are tracked.
        for (i, f) in s.frames().iter().enumerate() {
            let tracked = f.bodies[0].1.is_some();
            assert_eq!(tracked, !(2..4).contains(&i), "frame {i} tracked={tracked}");
        }
    }

    #[test]
    fn schedule_is_deterministic() {
        let a = SyntheticPoseSession::from_circle(
            &traj(),
            Timestamp::ORIGIN,
            Duration::from_millis(100),
            8,
            3..5,
            Duration::from_millis(5),
        )
        .expect("schedules");
        let b = SyntheticPoseSession::from_circle(
            &traj(),
            Timestamp::ORIGIN,
            Duration::from_millis(100),
            8,
            3..5,
            Duration::from_millis(5),
        )
        .expect("schedules");
        assert_eq!(a.digest(), b.digest(), "same inputs → same digest");
    }
}
