//! Decodes NatNet rigid-body frames and converts Motive's Y-up coordinates
//! to right-handed Z-up `World`: `(x, y, z)` becomes `(x, -z, y)`. Invalid
//! bodies are omitted. Direct decode uses NatNet software time; live ingest
//! uses corrected camera mid-exposure time. Marker terrain evidence requires
//! calibrated contact and a measured free-side normal.

pub mod contact;
pub mod health;
pub mod transport;

use auga_core::{
    Body, BodyId, MarkerSample, Observation, Payload, Pose, RigidBodySample, Rotation, SourceError,
    SourceId, Timestamp, World,
};
use natnet::{FrameOfData, ParsePolicy, RigidBody, Version};

/// Maps a point from Motive's Y-up frame into the `World` Z-up frame:
/// `(x, y, z) → (x, -z, y)` (a +90° rotation about X). Returns `f64`, the
/// core's metric scalar.
#[must_use]
pub fn world_point_from_motive(p: [f32; 3]) -> [f64; 3] {
    [f64::from(p[0]), f64::from(-p[2]), f64::from(p[1])]
}

/// The change-of-frame rotation as a `(w, x, y, z)` quaternion: +90° about X,
/// `(cos 45°, sin 45°, 0, 0)`.
const fn change_of_frame_quat() -> [f64; 4] {
    // 1/sqrt(2) = cos(pi/4) = sin(pi/4).
    const H: f64 = core::f64::consts::FRAC_1_SQRT_2;
    [H, H, 0.0, 0.0]
}

/// Hamilton product `a ⊗ b`, both quaternions in `(w, x, y, z)` order.
fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    let [aw, ax, ay, az] = a;
    let [bw, bx, by, bz] = b;
    [
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ]
}

/// Converts a Motive-frame orientation (NatNet `[x, y, z, w]`) into the
/// body's rotation expressed in the `World` frame.
///
/// The world change-of-frame rotation is applied on the left:
/// `q_world = q_change ⊗ q_motive`.
///
/// # Errors
///
/// [`auga_core::Error::InvalidRotation`] if the quaternion is non-finite or
/// (near) zero — an orientation that carries no rotation is rejected, never
/// fabricated.
pub fn world_rotation_from_motive(q_xyzw: [f32; 4]) -> Result<Rotation, auga_core::Error> {
    let [x, y, z, w] = q_xyzw;
    let q_motive = [f64::from(w), f64::from(x), f64::from(y), f64::from(z)];
    let [qw, qx, qy, qz] = quat_mul(change_of_frame_quat(), q_motive);
    Rotation::from_quaternion(qw, qx, qy, qz)
}

/// Builds the `World`-frame pose of a rigid body from its Motive-frame
/// NatNet sample.
///
/// # Errors
///
/// [`SourceError::Decode`] for a non-finite translation or a degenerate
/// orientation.
pub fn world_pose_from_rigid_body(
    rb: &RigidBody,
    body: BodyId,
) -> Result<Pose<Body, World>, SourceError> {
    let translation = world_point_from_motive(rb.position);
    let rotation = world_rotation_from_motive(rb.orientation)
        .map_err(|error| SourceError::Decode(error.to_string()))?;
    Pose::from_parts(body, (), translation, rotation)
        .map_err(|error| SourceError::Decode(error.to_string()))
}

/// The adapter's wire-id → [`BodyId`] mapping. The core's ids need not equal
/// wire ids (id.rs); the adapter owns this. Negative NatNet streaming IDs do
/// not identify usable bodies and return `None`.
#[must_use]
pub fn body_id_for(streaming_id: i32) -> Option<BodyId> {
    u32::try_from(streaming_id).ok().map(BodyId::new)
}

/// A decoded pose observation and per-reason body drops in its frame.
#[derive(Debug, Clone)]
pub struct DecodedNatNetPoses {
    /// The decoded frame's pose observation. Dropped bodies are absent.
    pub observation: Observation,
    /// Negative rigid-body IDs omitted from this frame.
    pub dropped_body_ids: usize,
    /// Tracked bodies omitted because their translation was non-finite.
    pub dropped_non_finite_translations: usize,
}

/// A sans-io NatNet → [`Observation`] decoder for one tracking source.
#[derive(Debug, Clone, Copy)]
pub struct NatNetDecoder {
    source: SourceId,
    protocol: Version,
}

impl NatNetDecoder {
    /// Creates a decoder for `source`, decoding frames at `protocol`.
    #[must_use]
    pub const fn new(source: SourceId, protocol: Version) -> Self {
        Self { source, protocol }
    }

    /// Provisional stamp used by the direct decoder helpers: the NatNet
    /// software timestamp (seconds), without clock correction. The live
    /// transport instead supplies the corrected session stamp derived from
    /// camera mid-exposure ticks to `decode_parsed_frame`.
    fn stamp(frame: &FrameOfData) -> Result<Timestamp, SourceError> {
        let nanos = frame.timing.timestamp * 1.0e9;
        // `i64::MAX as f64` rounds up to 2^63, so that upper endpoint is
        // exclusive while `i64::MIN` remains representable.
        let upper_exclusive = -(i64::MIN as f64);
        if !nanos.is_finite() || nanos < i64::MIN as f64 || nanos >= upper_exclusive {
            return Err(SourceError::Decode(
                "frame timestamp is not representable in nanoseconds".to_owned(),
            ));
        }
        #[allow(clippy::cast_possible_truncation)]
        Ok(Timestamp::from_nanos(nanos as i64))
    }

    fn validate_frame_number(frame: &FrameOfData) -> Result<(), SourceError> {
        if frame.frame_number < 0 {
            return Err(SourceError::Decode(
                "frame number must be non-negative".to_owned(),
            ));
        }
        Ok(())
    }

    /// Decodes one FrameOfData datagram with the negotiated layout and strict
    /// validation.
    /// Parses one datagram exactly once for callers that need to share the
    /// immutable frame between clock, pose and health products.
    pub fn parse_frame(&self, datagram: &[u8]) -> Result<FrameOfData, SourceError> {
        FrameOfData::parse_with_policy(datagram, self.protocol, ParsePolicy::Strict)
            .map_err(|e| SourceError::Decode(e.to_string()))
    }

    /// Decodes a previously parsed frame using the caller's corrected stamp.
    /// The frame is not parsed again.
    pub fn decode_parsed_frame(
        &self,
        frame: &FrameOfData,
        stamp: Timestamp,
    ) -> Result<Observation, SourceError> {
        self.decode_parsed_frame_with_stats(frame, stamp)
            .map(|decoded| decoded.observation)
    }

    /// Decodes a parsed frame and reports bodies omitted for negative IDs
    /// or non-finite translations.
    ///
    /// Both refusals are local to the body: counted and omitted exactly as
    /// an untracked body, while other bodies remain available in the frame.
    pub fn decode_parsed_frame_with_stats(
        &self,
        frame: &FrameOfData,
        stamp: Timestamp,
    ) -> Result<DecodedNatNetPoses, SourceError> {
        Self::validate_frame_number(frame)?;
        // At most one sample per rigid body of the already-parsed frame,
        // reserved fallibly up front, so `push` below
        // never reallocates.
        let mut poses = Vec::new();
        poses
            .try_reserve_exact(frame.rigid_bodies.len())
            .map_err(|_| allocation_failed("pose samples", frame.rigid_bodies.len()))?;
        let mut dropped_body_ids = 0;
        let mut dropped_non_finite_translations = 0;
        for rb in &frame.rigid_bodies {
            let Some(body) = body_id_for(rb.id) else {
                dropped_body_ids += 1;
                continue;
            };
            if !rb.tracking_valid() {
                continue;
            }
            let translation = world_point_from_motive(rb.position);
            if translation.iter().any(|value| !value.is_finite()) {
                dropped_non_finite_translations += 1;
                continue;
            }
            if !rb.mean_marker_error.is_finite() || rb.mean_marker_error < 0.0 {
                return Err(SourceError::Decode(
                    "tracked rigid-body residual is not finite and non-negative".to_owned(),
                ));
            }
            let pose = world_pose_from_rigid_body(rb, body)?;
            poses.push(RigidBodySample {
                body,
                stamp,
                pose,
                mean_marker_error: f64::from(rb.mean_marker_error),
            });
        }
        Ok(DecodedNatNetPoses {
            observation: Observation {
                source: self.source,
                seq: frame.frame_number as u64,
                stamp,
                payload: Payload::Poses(poses),
            },
            dropped_body_ids,
            dropped_non_finite_translations,
        })
    }

    /// Decodes marker data from a previously parsed frame using the caller's
    /// corrected stamp. The frame is not parsed again.
    pub fn decode_markers_parsed_frame(
        &self,
        frame: &FrameOfData,
        stamp: Timestamp,
    ) -> Result<Observation, SourceError> {
        Self::validate_frame_number(frame)?;
        // One sample per marker of the already-parsed frame, reserved
        // fallibly up front.
        let total = frame
            .marker_sets
            .iter()
            .try_fold(0_usize, |sum, ms| sum.checked_add(ms.markers.len()))
            .ok_or_else(|| allocation_failed("marker samples", usize::MAX))?;
        let mut markers = Vec::new();
        markers
            .try_reserve_exact(total)
            .map_err(|_| allocation_failed("marker samples", total))?;
        for ms in &frame.marker_sets {
            for &p in &ms.markers {
                markers.push(MarkerSample {
                    position: world_point_from_motive(p),
                    label: None,
                });
            }
        }
        Ok(Observation {
            source: self.source,
            seq: frame.frame_number as u64,
            stamp,
            payload: Payload::Markers(markers),
        })
    }

    /// Decodes a FrameOfData datagram into a **tracking** [`Observation`]
    /// (a [`Payload::Poses`]). Tracking-invalid rigid bodies are omitted
    /// (a gap, not a stale repeat), as are tracked bodies whose translations
    /// are non-finite.
    /// This direct helper uses the frame's provisional software timestamp;
    /// the live transport uses corrected camera mid-exposure time.
    ///
    /// # Errors
    ///
    /// [`SourceError::Decode`] if the datagram is not a decodable FrameOfData
    /// at this protocol version, its timestamp is non-finite or cannot be
    /// represented in nanoseconds, its frame number is negative, or a tracked
    /// body with a non-negative streaming ID and finite translation has a
    /// non-finite or negative reported residual, or a degenerate orientation.
    /// A body whose streaming ID is negative is dropped before any of
    /// those per-body checks, so its data never fails the frame; the drop is
    /// counted by [`decode_frame_with_stats`](Self::decode_frame_with_stats).
    pub fn decode_frame(&self, datagram: &[u8]) -> Result<Observation, SourceError> {
        let frame = self.parse_frame(datagram)?;
        let stamp = Self::stamp(&frame)?;
        self.decode_parsed_frame(&frame, stamp)
    }

    /// Decodes one datagram and reports negative streaming IDs and non-finite
    /// translations omitted from its pose observation.
    ///
    /// # Errors
    ///
    /// As [`decode_frame`](Self::decode_frame). A negative-ID body never
    /// fails decoding: it is counted in
    /// [`DecodedNatNetPoses::dropped_body_ids`] instead.
    /// Non-finite translations are counted in
    /// [`DecodedNatNetPoses::dropped_non_finite_translations`].
    pub fn decode_frame_with_stats(
        &self,
        datagram: &[u8],
    ) -> Result<DecodedNatNetPoses, SourceError> {
        let frame = self.parse_frame(datagram)?;
        let stamp = Self::stamp(&frame)?;
        self.decode_parsed_frame_with_stats(&frame, stamp)
    }

    /// Decodes a FrameOfData datagram into a **markers** [`Observation`]
    /// (a [`Payload::Markers`]): every marker-set point, re-expressed in the
    /// `World` frame. Markers are tracking diagnostics, never geometry.
    /// This direct helper uses the frame's provisional software timestamp;
    /// the live transport uses corrected camera mid-exposure time.
    ///
    /// # Errors
    ///
    /// [`SourceError::Decode`] if the datagram is not a decodable FrameOfData
    /// at this protocol version, its timestamp is non-finite or cannot be
    /// represented in nanoseconds, or its frame number is negative.
    pub fn decode_markers(&self, datagram: &[u8]) -> Result<Observation, SourceError> {
        let frame = self.parse_frame(datagram)?;
        let stamp = Self::stamp(&frame)?;
        self.decode_markers_parsed_frame(&frame, stamp)
    }
}

/// A decode-time allocation failure reported as a decode error naming the
/// storage that could not be reserved.
fn allocation_failed(what: &str, count: usize) -> SourceError {
    SourceError::Decode(format!("cannot reserve storage for {count} {what}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed_frame(rigid_bodies: Vec<RigidBody>) -> FrameOfData {
        FrameOfData {
            frame_number: 1,
            marker_sets: Vec::new(),
            other_markers: Vec::new(),
            rigid_bodies,
            skeletons: natnet::RawSection {
                count: 0,
                payload: Vec::new(),
            },
            assets: natnet::RawSection {
                count: 0,
                payload: Vec::new(),
            },
            labeled_markers: Vec::new(),
            force_plates: natnet::RawSection {
                count: 0,
                payload: Vec::new(),
            },
            devices: natnet::RawSection {
                count: 0,
                payload: Vec::new(),
            },
            timing: natnet::FrameTiming {
                timecode: 0,
                timecode_subframe: 0,
                timestamp: 0.0,
                camera_mid_exposure: 0,
                camera_data_received: 0,
                transmit: 0,
                precision_timestamp_secs: 0,
                precision_timestamp_fractional_secs: 0,
            },
            params: 0,
        }
    }

    fn tracked(id: i32) -> RigidBody {
        RigidBody {
            id,
            position: [1.0, 2.0, 3.0],
            orientation: [0.0, 0.0, 0.0, 1.0],
            mean_marker_error: 0.001,
            params: 1,
        }
    }

    #[test]
    fn negative_streaming_ids_are_counted_and_dropped_without_merging() {
        let decoder = NatNetDecoder::new(SourceId::new(1), Version::new(4, 1, 0, 0));
        assert_eq!(body_id_for(-1), None);
        assert_eq!(body_id_for(-2), None);
        assert_eq!(body_id_for(0), Some(BodyId::new(0)));
        assert_eq!(body_id_for(12), Some(BodyId::new(12)));

        let mixed = decoder
            .decode_parsed_frame_with_stats(
                &parsed_frame(vec![tracked(-1), tracked(7), tracked(-2), tracked(9)]),
                Timestamp::from_nanos(0),
            )
            .expect("valid bodies survive negative IDs");
        assert_eq!(mixed.dropped_body_ids, 2);
        let Payload::Poses(poses) = mixed.observation.payload else {
            panic!("expected poses")
        };
        assert_eq!(
            poses.iter().map(|pose| pose.body).collect::<Vec<_>>(),
            [BodyId::new(7), BodyId::new(9)]
        );

        let all_negative = decoder
            .decode_parsed_frame_with_stats(
                &parsed_frame(vec![
                    tracked(-1),
                    tracked(-2),
                    tracked(-3),
                    RigidBody {
                        params: 0,
                        ..tracked(-4)
                    },
                ]),
                Timestamp::from_nanos(0),
            )
            .expect("negative IDs are a per-body omission");
        assert_eq!(all_negative.dropped_body_ids, 4);
        let Payload::Poses(poses) = all_negative.observation.payload else {
            panic!("expected poses")
        };
        assert!(poses.is_empty());
    }

    #[test]
    fn non_finite_reported_residual_is_rejected_without_fabricating_one() {
        let frame = FrameOfData {
            frame_number: 1,
            marker_sets: Vec::new(),
            other_markers: Vec::new(),
            rigid_bodies: vec![RigidBody {
                id: 7,
                position: [1.0, 2.0, 3.0],
                orientation: [0.0, 0.0, 0.0, 1.0],
                mean_marker_error: f32::INFINITY,
                params: 1,
            }],
            skeletons: natnet::RawSection {
                count: 0,
                payload: Vec::new(),
            },
            assets: natnet::RawSection {
                count: 0,
                payload: Vec::new(),
            },
            labeled_markers: Vec::new(),
            force_plates: natnet::RawSection {
                count: 0,
                payload: Vec::new(),
            },
            devices: natnet::RawSection {
                count: 0,
                payload: Vec::new(),
            },
            timing: natnet::FrameTiming {
                timecode: 0,
                timecode_subframe: 0,
                timestamp: 0.0,
                camera_mid_exposure: 0,
                camera_data_received: 0,
                transmit: 0,
                precision_timestamp_secs: 0,
                precision_timestamp_fractional_secs: 0,
            },
            params: 0,
        };
        let decoder = NatNetDecoder::new(SourceId::new(1), Version::new(4, 1, 0, 0));
        let result = decoder.decode_parsed_frame(&frame, Timestamp::from_nanos(0));
        assert!(matches!(result, Err(SourceError::Decode(_))));
    }

    /// Hand-worked right-handedness proof: convert the three Motive
    /// basis vectors and verify the converted triple is still a
    /// right-handed orthonormal frame — cross product and determinant carry
    /// hand-computed expected values.
    #[test]
    fn conversion_preserves_right_handedness() {
        // Motive basis vectors (right-handed: ex × ey = ez).
        let ex = world_point_from_motive([1.0, 0.0, 0.0]);
        let ey = world_point_from_motive([0.0, 1.0, 0.0]);
        let ez = world_point_from_motive([0.0, 0.0, 1.0]);

        // Hand-computed images of the basis under (x, y, z) -> (x, -z, y):
        //   ex' = (1, 0, 0)
        //   ey' = (0, 0, 1)
        //   ez' = (0, -1, 0)
        assert_eq!(ex, [1.0, 0.0, 0.0]);
        assert_eq!(ey, [0.0, 0.0, 1.0]);
        assert_eq!(ez, [0.0, -1.0, 0.0]);

        // Right-handed: ex' × ey' must equal ez'. Hand-computed:
        //   (1,0,0) × (0,0,1) = (0*1 - 0*0, 0*0 - 1*1, 1*0 - 0*0) = (0,-1,0).
        let cross = [
            ex[1] * ey[2] - ex[2] * ey[1],
            ex[2] * ey[0] - ex[0] * ey[2],
            ex[0] * ey[1] - ex[1] * ey[0],
        ];
        assert_eq!(cross, ez, "cross product must reproduce the third axis");

        // Determinant of [ex' | ey' | ez'] (columns) = +1 (proper rotation):
        //   det = 1*(0*0 - (-1)*1) - 0 + 0 = +1.
        let det = ex[0] * (ey[1] * ez[2] - ey[2] * ez[1]) - ex[1] * (ey[0] * ez[2] - ey[2] * ez[0])
            + ex[2] * (ey[0] * ez[1] - ey[1] * ez[0]);
        assert_eq!(
            det, 1.0,
            "determinant +1 ⇒ orientation (handedness) preserved"
        );
    }

    #[test]
    fn up_axis_maps_y_to_z() {
        // A point one metre up in Motive (+Y) is one metre up in World (+Z).
        assert_eq!(world_point_from_motive([0.0, 1.0, 0.0]), [0.0, 0.0, 1.0]);
    }

    #[test]
    fn identity_orientation_round_trips_through_change_of_frame() {
        // Motive identity orientation -> the pure change-of-frame rotation
        // (+90° about X, angle = pi/2).
        let r = world_rotation_from_motive([0.0, 0.0, 0.0, 1.0]).expect("finite");
        assert!((r.angle() - core::f64::consts::FRAC_PI_2).abs() < 1e-9);
        // It must send Motive +Y to World +Z, exactly like the point map.
        let v = r.rotate_vector([0.0, 1.0, 0.0]);
        assert!(v[0].abs() < 1e-9 && v[1].abs() < 1e-9 && (v[2] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn degenerate_orientation_is_err_not_panic() {
        let err = world_rotation_from_motive([0.0, 0.0, 0.0, 0.0]).unwrap_err();
        assert!(matches!(err, auga_core::Error::InvalidRotation(_)));
    }

    /// `quat_mul` is the general Hamilton product. The change of frame zeroes
    /// the left factor's `y` and `z`, so only a direct product of two
    /// quaternions with every component non-zero reaches all sixteen terms.
    /// Expected values: the textbook product
    /// `(1 + 2i + 3j + 4k)(5 + 6i + 7j + 8k) = -60 + 12i + 30j + 24k`, worked
    /// term by term below, and the unit rules `ij = k`, `jk = i`, `ki = j`,
    /// `ji = -k`.
    #[test]
    fn quat_mul_is_the_hamilton_product_for_general_operands() {
        // w = 1*5 - 2*6 - 3*7 - 4*8 = 5 - 12 - 21 - 32 = -60
        // x = 1*6 + 2*5 + 3*8 - 4*7 = 6 + 10 + 24 - 28 = 12
        // y = 1*7 - 2*8 + 3*5 + 4*6 = 7 - 16 + 15 + 24 = 30
        // z = 1*8 + 2*7 - 3*6 + 4*5 = 8 + 14 - 18 + 20 = 24
        assert_eq!(
            quat_mul([1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]),
            [-60.0, 12.0, 30.0, 24.0]
        );
        let i = [0.0, 1.0, 0.0, 0.0];
        let j = [0.0, 0.0, 1.0, 0.0];
        let k = [0.0, 0.0, 0.0, 1.0];
        assert_eq!(quat_mul(i, j), k);
        assert_eq!(quat_mul(j, k), i);
        assert_eq!(quat_mul(k, i), j);
        assert_eq!(quat_mul(j, i), [0.0, 0.0, 0.0, -1.0]);
    }

    /// A non-identity Motive orientation composes with the change of frame:
    /// a body axis `v` rotates to `world_point_from_motive(R_motive · v)`,
    /// where `R_motive · v` is worked by hand for each rotation. The 180°
    /// case has `w = 0`, the one input where a division by the Motive `w`
    /// would not be finite.
    #[test]
    fn non_identity_orientations_compose_with_the_change_of_frame() {
        let h = core::f32::consts::FRAC_1_SQRT_2;
        // (NatNet [x, y, z, w], [R e_x, R e_y, R e_z] in the Motive frame).
        let cases: [([f32; 4], [[f32; 3]; 3]); 3] = [
            // +90° about Motive +Y: x -> -z, y -> y, z -> x.
            (
                [0.0, h, 0.0, h],
                [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
            ),
            // 180° about Motive +X: x -> x, y -> -y, z -> -z.
            (
                [1.0, 0.0, 0.0, 0.0],
                [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
            ),
            // +90° about Motive +Z: x -> y, y -> -x, z -> z.
            (
                [0.0, 0.0, h, h],
                [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            ),
        ];
        let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for (q_xyzw, images) in cases {
            let rotation = world_rotation_from_motive(q_xyzw).expect("unit orientation");
            for (axis, image) in axes.into_iter().zip(images) {
                let actual = rotation.rotate_vector(axis);
                let expected = world_point_from_motive(image);
                for (a, e) in actual.into_iter().zip(expected) {
                    assert!(
                        (a - e).abs() < 1e-6,
                        "{q_xyzw:?} rotates {axis:?} to {actual:?}, expected {expected:?}"
                    );
                }
            }
        }
    }

    /// The provisional stamp's nanosecond range is `[-2^63, 2^63)`: `-2^63`
    /// itself is `i64::MIN` and is kept, one `f64` step below it is refused,
    /// and `2^63` (where `i64::MAX as f64` rounds to) is refused.
    #[test]
    fn the_provisional_stamp_keeps_i64_min_and_refuses_two_to_the_63() {
        let two_63 = 2.0_f64.powi(63);
        let mut frame = parsed_frame(Vec::new());

        let lowest = -two_63 / 1.0e9;
        // The fixture provably sits on the boundary: it multiplies back to
        // exactly -2^63 ns.
        assert_eq!(lowest * 1.0e9, -two_63);
        frame.timing.timestamp = lowest;
        assert_eq!(
            NatNetDecoder::stamp(&frame).expect("-2^63 ns is i64::MIN"),
            Timestamp::from_nanos(i64::MIN)
        );

        // For a negative f64, the next bit pattern up is one step further
        // from zero.
        let below = f64::from_bits(lowest.to_bits() + 1);
        assert!(below * 1.0e9 < -two_63);
        frame.timing.timestamp = below;
        assert!(matches!(
            NatNetDecoder::stamp(&frame),
            Err(SourceError::Decode(_))
        ));

        let highest = two_63 / 1.0e9;
        assert_eq!(highest * 1.0e9, two_63);
        frame.timing.timestamp = highest;
        assert!(matches!(
            NatNetDecoder::stamp(&frame),
            Err(SourceError::Decode(_))
        ));
    }
}
