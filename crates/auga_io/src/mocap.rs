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
/// Propagates [`world_rotation_from_motive`]'s error for a degenerate
/// orientation.
pub fn world_pose_from_rigid_body(
    rb: &RigidBody,
    body: BodyId,
) -> Result<Pose<Body, World>, auga_core::Error> {
    let translation = world_point_from_motive(rb.position);
    let rotation = world_rotation_from_motive(rb.orientation)?;
    Ok(Pose::from_parts(body, (), translation, rotation))
}

/// The adapter's wire-id → [`BodyId`] mapping. The core's ids need not equal
/// wire ids (id.rs); the adapter owns this. Negative NatNet streaming IDs do
/// not identify usable bodies and return `None`.
#[must_use]
pub fn body_id_for(streaming_id: i32) -> Option<BodyId> {
    u32::try_from(streaming_id).ok().map(BodyId::new)
}

/// A decoded pose observation and the number of negative streaming IDs
/// dropped while decoding its frame.
#[derive(Debug, Clone)]
pub struct DecodedNatNetPoses {
    /// The decoded frame's pose observation. Invalid negative IDs are absent.
    pub observation: Observation,
    /// Negative rigid-body IDs omitted from this frame.
    pub dropped_body_ids: usize,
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

    /// Decodes a parsed frame and reports bodies omitted for negative IDs.
    ///
    /// Unlike malformed tracked-body data, a negative streaming ID is local
    /// to that body: it is counted and dropped while the other bodies remain
    /// available in the returned observation.
    pub fn decode_parsed_frame_with_stats(
        &self,
        frame: &FrameOfData,
        stamp: Timestamp,
    ) -> Result<DecodedNatNetPoses, SourceError> {
        Self::validate_frame_number(frame)?;
        let mut poses = Vec::new();
        let mut dropped_body_ids = 0;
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
                return Err(SourceError::Decode(
                    "tracked rigid-body position is not finite".to_owned(),
                ));
            }
            if !rb.mean_marker_error.is_finite() || rb.mean_marker_error < 0.0 {
                return Err(SourceError::Decode(
                    "tracked rigid-body residual is not finite and non-negative".to_owned(),
                ));
            }
            let pose = world_pose_from_rigid_body(rb, body)
                .map_err(|e| SourceError::Decode(e.to_string()))?;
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
        let mut markers = Vec::new();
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
    /// (a gap, not a stale repeat).
    /// This direct helper uses the frame's provisional software timestamp;
    /// the live transport uses corrected camera mid-exposure time.
    ///
    /// # Errors
    ///
    /// [`SourceError::Decode`] if the datagram is not a decodable FrameOfData
    /// at this protocol version, its timestamp is non-finite or cannot be
    /// represented in nanoseconds, its frame number is negative, or a tracked
    /// body with a non-negative streaming ID has a non-finite position, a
    /// non-finite or negative reported residual, or a degenerate orientation.
    /// A body whose streaming ID is negative is dropped before any of
    /// those per-body checks, so its data never fails the frame; the drop is
    /// counted by [`decode_frame_with_stats`](Self::decode_frame_with_stats).
    pub fn decode_frame(&self, datagram: &[u8]) -> Result<Observation, SourceError> {
        let frame = self.parse_frame(datagram)?;
        let stamp = Self::stamp(&frame)?;
        self.decode_parsed_frame(&frame, stamp)
    }

    /// Decodes one datagram and reports negative streaming IDs omitted from
    /// its pose observation.
    ///
    /// # Errors
    ///
    /// As [`decode_frame`](Self::decode_frame). A negative-ID body never
    /// fails decoding: it is counted in
    /// [`DecodedNatNetPoses::dropped_body_ids`] instead.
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
}
