//! A **synthetic NatNet pose source**: caller-supplied `World`-frame
//! pose records → NatNet wire bytes at the requested protocol version → the
//! strict negotiated decoder →
//! [`RigidBodySample`](auga_core::RigidBodySample)s, for exercising the pose
//! pipeline end to end with exact ground truth.
//!
//! This is the **inverse companion** to [`mocap`](crate::mocap): where the
//! decoder converts Motive Y-up → `World` Z-up, this converts `World` →
//! Motive so a caller can drive [`natnet::SyntheticServer`] with poses
//! expressed in the frame the rest of `auga` uses. Emitting through the
//! generator and decoding back is a genuine round-trip (`decode(emit(p)) ≈
//! p`, to `f32` wire precision), so it flexes the *same* decode path the live
//! NatNet source uses — no shortcut around the wire.
//!
//! Sans-io and deterministic: the source owns no socket and no clock; it
//! turns caller-supplied frames into bytes and back, using the protocol
//! version and clock parameters supplied at construction.
//!
//! **No cached pose.** The source holds no "current pose"; it
//! only converts and decodes. Poses live in a [`PoseBuffer`](auga_core::PoseBuffer),
//! answered by `at(t)`.

//! The bytes are real NatNet wire
//! bytes produced by `natnet`'s own checked serializer, and they come
//! back through the strict negotiated decoder — no shortcut around the wire, and the
//! external crate stays external.

use auga_core::{Body, BodyId, Observation, Pose, Rotation, SourceError, SourceId, World};
use natnet::{MarkerSet, PlannedBody, SyntheticServer, Version};

use crate::mocap::NatNetDecoder;

/// Converts a `World` Z-up point into Motive's Y-up native frame:
/// `(X, Y, Z) → (X, Z, -Y)` — the inverse of
/// [`world_point_from_motive`](crate::mocap::world_point_from_motive).
#[must_use]
pub fn motive_point_from_world(p: [f64; 3]) -> [f32; 3] {
    #[allow(clippy::cast_possible_truncation)]
    [p[0] as f32, p[2] as f32, -p[1] as f32]
}

/// The inverse change-of-frame quaternion `(w, x, y, z)`: −90° about X,
/// `(cos 45°, −sin 45°, 0, 0)` — the inverse of the decoder's `q_change`.
const fn inverse_change_of_frame_quat() -> [f64; 4] {
    const H: f64 = core::f64::consts::FRAC_1_SQRT_2;
    [H, -H, 0.0, 0.0]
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

/// Converts a `World`-frame [`Rotation`] into a Motive-native NatNet
/// orientation quaternion `[x, y, z, w]`: `q_motive = q_change⁻¹ ⊗ q_world`,
/// the inverse of [`world_rotation_from_motive`](crate::mocap::world_rotation_from_motive).
#[must_use]
pub fn motive_orientation_from_world(rotation: &Rotation) -> [f32; 4] {
    let q_world = rotation.quaternion(); // [w, x, y, z]
    let [w, x, y, z] = quat_mul(inverse_change_of_frame_quat(), q_world);
    #[allow(clippy::cast_possible_truncation)]
    [x as f32, y as f32, z as f32, w as f32]
}

/// The [`BodyId`] → NatNet streaming-id mapping, the inverse of
/// [`body_id_for`](crate::mocap::body_id_for) for non-negative IDs; negative
/// streaming IDs do not identify a [`BodyId`].
///
/// NatNet streaming ids are signed `i32`; body ids above `i32::MAX` cannot be
/// represented and return [`natnet::Error::LengthOverflow`].
pub fn wire_id_for(body: BodyId) -> natnet::Result<i32> {
    i32::try_from(body.get()).map_err(|_| natnet::Error::LengthOverflow {
        field: "streaming id",
        length: body.get() as usize,
        max: i32::MAX as usize,
    })
}

/// One body's planned state in a synthetic frame, **with** the residual the
/// tracker reports for it.
///
/// `mean_marker_error` is `f32` because that is the wire type: the value
/// round-trips into
/// [`RigidBodySample::mean_marker_error`](auga_core::RigidBodySample) exactly
/// (`f32` → `f64` is lossless), so a test can assert on the planned number
/// rather than on a tolerance.
///
/// No `PartialEq`: [`Pose`] deliberately has none, because comparing two
/// rotations component-wise is not a meaningful equality.
#[derive(Debug, Clone, Copy)]
pub struct PlannedTracking {
    /// The body.
    pub body: BodyId,
    /// World pose for the body, or `None` for a scheduled dropout or present-but-untracked body.
    pub pose: Option<Pose<Body, World>>,
    /// The mean marker error the tracker reports this frame, metres.
    pub mean_marker_error: f32,
}

impl PlannedTracking {
    /// A tracked body reporting `mean_marker_error` metres of residual.
    #[must_use]
    pub const fn tracked(body: BodyId, pose: Pose<Body, World>, mean_marker_error: f32) -> Self {
        Self {
            body,
            pose: Some(pose),
            mean_marker_error,
        }
    }

    /// A scheduled dropout: present in the frame, untracked. Motive reports
    /// no residual for an untracked body, so the planned value is `0.0` and
    /// the decoder omits the body entirely — the health monitor sees a gap,
    /// not a zero residual.
    #[must_use]
    pub const fn dropout(body: BodyId) -> Self {
        Self {
            body,
            pose: None,
            mean_marker_error: 0.0,
        }
    }
}

/// A planned named marker set: reconstructed centroids in the `World` frame.
///
/// Positions are converted `World` → Motive on the way out,
/// exactly like poses, so decoding them back reproduces the `World`
/// coordinates to `f32` wire precision.
#[derive(Debug, Clone, Copy)]
pub struct PlannedMarkerSet<'a> {
    /// The NatNet marker-set name (e.g. `SYNTHETIC wand`, or the catch-all
    /// `all`). A name, never a body id: resolving one to the other needs the
    /// model definition, which a frame does not carry.
    pub name: &'a str,
    /// The centroids, in the `World` frame, metres.
    pub markers: &'a [[f64; 3]],
}

#[derive(Debug, Clone, Copy)]
pub struct SyntheticNatNetSource {
    server: SyntheticServer,
    decoder: NatNetDecoder,
}

impl SyntheticNatNetSource {
    const MAX_DATAGRAM_PAYLOAD: usize = 65_535;

    /// A source emitting `version` bytes with a `high_res_clock_frequency`
    /// camera clock and an injected software-clock `offset_secs`.
    #[must_use]
    pub fn new(
        source: SourceId,
        version: Version,
        high_res_clock_frequency: u64,
        offset_secs: f64,
    ) -> Self {
        Self {
            server: SyntheticServer::new(version, high_res_clock_frequency)
                .with_clock_offset_secs(offset_secs),
            decoder: NatNetDecoder::new(source, version),
        }
    }

    #[must_use]
    pub fn clock_offset_secs(&self) -> f64 {
        self.server.clock_offset_secs
    }

    /// Serializes one scheduled frame to a real NatNet **datagram**.
    ///
    /// `bodies` pairs each [`BodyId`] with its `World` pose at
    /// `true_time_secs`, or `None` for a scheduled dropout (a
    /// present-but-untracked body). The pose is converted `World` → Motive so
    /// that decoding it back reproduces the `World` pose.
    #[must_use = "handle the checked NatNet encoding result"]
    pub fn datagram(
        &self,
        frame_number: i32,
        true_time_secs: f64,
        bodies: &[(BodyId, Option<Pose<Body, World>>)],
    ) -> natnet::Result<Vec<u8>> {
        Self::preflight_payload_size(self.server.version, bodies.len(), &[])?;
        let planned: Vec<PlannedBody> = bodies
            .iter()
            .map(|(body, pose)| {
                let wire_id = wire_id_for(*body)?;
                Ok(match pose {
                    Some(p) => PlannedBody::tracked(
                        wire_id,
                        motive_point_from_world(p.translation()),
                        motive_orientation_from_world(&p.rotation()),
                    ),
                    None => PlannedBody::dropout(wire_id),
                })
            })
            .collect::<natnet::Result<_>>()?;
        self.server.datagram(frame_number, true_time_secs, &planned)
    }

    /// Serializes one scheduled frame carrying **residuals and markers** to a
    /// real NatNet datagram.
    ///
    /// The superset of [`datagram`](Self::datagram): each body carries the
    /// `mean_marker_error` the tracker reports, and named marker sets carry
    /// reconstructed centroids. `bodies` and `marker_sets` are emitted in the
    /// order given; the bytes are a pure function of the arguments.
    #[must_use = "handle the checked NatNet encoding result"]
    pub fn planned_datagram(
        &self,
        frame_number: i32,
        true_time_secs: f64,
        bodies: &[PlannedTracking],
        marker_sets: &[PlannedMarkerSet<'_>],
    ) -> natnet::Result<Vec<u8>> {
        Self::preflight_payload_size(self.server.version, bodies.len(), marker_sets)?;
        let planned: Vec<PlannedBody> = bodies
            .iter()
            .map(|b| {
                let wire_id = wire_id_for(b.body)?;
                let mut body = match &b.pose {
                    Some(p) => PlannedBody::tracked(
                        wire_id,
                        motive_point_from_world(p.translation()),
                        motive_orientation_from_world(&p.rotation()),
                    ),
                    None => PlannedBody::dropout(wire_id),
                };
                // `PlannedBody::tracked` hard-codes `mean_marker_error: 0.0`;
                // the field is public, so the plan sets it directly and the
                // published `natnet` API is unchanged.
                body.mean_marker_error = b.mean_marker_error;
                Ok(body)
            })
            .collect::<natnet::Result<_>>()?;
        let mut frame = self.server.frame(frame_number, true_time_secs, &planned);
        frame.marker_sets = marker_sets
            .iter()
            .map(|ms| MarkerSet {
                name: ms.name.to_owned(),
                markers: ms
                    .markers
                    .iter()
                    .copied()
                    .map(motive_point_from_world)
                    .collect(),
            })
            .collect();
        frame.to_datagram(self.server.version)
    }

    /// Rejects datagrams over NatNet's `u16` payload limit before materializing
    /// caller-sized intermediate vectors or cloning marker-set names.
    fn preflight_payload_size(
        version: Version,
        body_count: usize,
        marker_sets: &[PlannedMarkerSet<'_>],
    ) -> natnet::Result<()> {
        version.validate()?;

        let sized = version.major == 4 && version.minor == 1;
        let section_count = if sized { 8 } else { 7 };
        let mut length = 4_usize + section_count * if sized { 8 } else { 4 };
        length += if sized { 54 } else { 46 };
        length = length.saturating_add(body_count.saturating_mul(38));

        for marker_set in marker_sets {
            if let Some(offset) = marker_set
                .name
                .as_bytes()
                .iter()
                .position(|byte| *byte == 0)
            {
                return Err(natnet::Error::InteriorNul {
                    field: "marker set name",
                    offset,
                });
            }
            let set_length = marker_set
                .name
                .len()
                .saturating_add(1)
                .saturating_add(4)
                .saturating_add(marker_set.markers.len().saturating_mul(12));
            length = length.saturating_add(set_length);
        }

        if length > Self::MAX_DATAGRAM_PAYLOAD {
            return Err(natnet::Error::LengthOverflow {
                field: "message payload size",
                length,
                max: Self::MAX_DATAGRAM_PAYLOAD,
            });
        }
        Ok(())
    }

    /// Decodes an emitted datagram back into a tracking [`Observation`]
    /// (`Payload::Poses`) via the strict negotiated decoder — dropouts omitted.
    ///
    /// # Errors
    ///
    /// [`SourceError::Decode`] if the datagram is not a decodable FrameOfData
    /// or an orientation is degenerate.
    pub fn decode(&self, datagram: &[u8]) -> Result<Observation, SourceError> {
        self.decoder.decode_frame(datagram)
    }

    /// Decodes an emitted datagram into a **markers** [`Observation`]
    /// (`Payload::Markers`) via the same strict negotiated decoder.
    ///
    /// # Errors
    ///
    /// As [`decode`](Self::decode).
    pub fn decode_markers(&self, datagram: &[u8]) -> Result<Observation, SourceError> {
        self.decoder.decode_markers(datagram)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use auga_core::Payload;

    fn round_trip_rotation(r: Rotation) -> Rotation {
        // World -> Motive wire -> World, via the real conversions.
        let wire = motive_orientation_from_world(&r);
        crate::mocap::world_rotation_from_motive(wire).expect("finite")
    }

    #[test]
    fn point_conversion_is_the_inverse_of_the_decoder() {
        let world = [1.0, 2.0, 3.0];
        let motive = motive_point_from_world(world);
        let back = crate::mocap::world_point_from_motive(motive);
        for k in 0..3 {
            assert!((back[k] - world[k]).abs() < 1e-6, "axis {k}: {back:?}");
        }
    }

    #[test]
    fn orientation_conversion_round_trips_through_the_wire() {
        let r = Rotation::from_axis_angle([0.2, -0.5, 0.8], 0.9).expect("valid axis");
        let back = round_trip_rotation(r);
        // Compare via rotated basis vectors (robust near zero).
        for v in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
            let a = r.rotate_vector(v);
            let b = back.rotate_vector(v);
            let d = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
            assert!(d < 1e-6, "orientation round-trip drift {d:e}");
        }
    }

    #[test]
    fn full_pose_round_trips_and_dropout_is_omitted() {
        let source = SourceId::new(1);
        let src = SyntheticNatNetSource::new(source, Version::V4_1, 1_000_000, 0.0);
        let rover = BodyId::new(3);
        let tool = BodyId::new(4);
        let pose =
            Pose::<Body, World>::from_parts(rover, (), [0.5, -1.0, 2.0], Rotation::identity())
                .expect("finite pose");
        let dg = src
            .datagram(1, 0.25, &[(rover, Some(pose)), (tool, None)])
            .expect("checked synthetic datagram");
        let obs = src.decode(&dg).expect("decodes");
        match obs.payload {
            Payload::Poses(poses) => {
                // Only the tracked body survives; the dropout is a gap.
                assert_eq!(poses.len(), 1);
                let s = poses[0];
                assert_eq!(s.body, rover);
                let t = s.pose.translation();
                assert!((t[0] - 0.5).abs() < 1e-6);
                assert!((t[1] + 1.0).abs() < 1e-6);
                assert!((t[2] - 2.0).abs() < 1e-6);
            }
            other => panic!("expected poses, got {other:?}"),
        }
    }

    #[test]
    fn a_planned_residual_survives_the_wire() {
        let src = SyntheticNatNetSource::new(SourceId::new(1), Version::V4_1, 1_000_000, 0.0);
        let rover = BodyId::new(3);
        let pose = Pose::<Body, World>::identity(rover, ());
        // `f32` on the wire, so the decoded `f64` is exactly `f64::from(x)`.
        let planned = 0.047_f32;
        let dg = src
            .planned_datagram(
                1,
                0.0,
                &[PlannedTracking::tracked(rover, pose, planned)],
                &[],
            )
            .expect("checked synthetic datagram");
        let obs = src.decode(&dg).expect("decodes");
        match obs.payload {
            Payload::Poses(poses) => {
                assert_eq!(poses.len(), 1);
                assert_eq!(poses[0].mean_marker_error, f64::from(planned));
                assert_ne!(
                    poses[0].mean_marker_error, 0.0,
                    "the synthetic source should emit a nonzero value"
                );
            }
            other => panic!("expected poses, got {other:?}"),
        }
    }

    #[test]
    fn a_planned_tracking_frame_reports_a_zero_residual() {
        let src = SyntheticNatNetSource::new(SourceId::new(1), Version::V4_1, 1_000_000, 0.0);
        let rover = BodyId::new(3);
        let pose = Pose::<Body, World>::identity(rover, ());
        let dg = src
            .datagram(1, 0.0, &[(rover, Some(pose))])
            .expect("checked synthetic datagram");
        match src.decode(&dg).expect("decodes").payload {
            Payload::Poses(poses) => assert_eq!(poses[0].mean_marker_error, 0.0),
            other => panic!("expected poses, got {other:?}"),
        }
    }

    /// Planned markers reach a `Payload::Markers` observation, in `World`
    /// coordinates, through the frozen decoder.
    #[test]
    fn planned_markers_reach_the_markers_payload_in_world_coordinates() {
        let src = SyntheticNatNetSource::new(SourceId::new(1), Version::V4_1, 1_000_000, 0.0);
        // Exactly representable in `f32`, so the round trip is exact.
        let wand = [[0.5, -1.0, 2.0], [0.25, 0.125, -0.5], [0.0, 0.0, 1.5]];
        let extra = [[1.0, 1.0, 1.0]];
        let dg = src
            .planned_datagram(
                7,
                0.0,
                &[],
                &[
                    PlannedMarkerSet {
                        name: "SYNTHETIC wand",
                        markers: &wand,
                    },
                    PlannedMarkerSet {
                        name: "all",
                        markers: &extra,
                    },
                ],
            )
            .expect("checked synthetic datagram");
        match src.decode_markers(&dg).expect("decodes").payload {
            Payload::Markers(markers) => {
                assert_eq!(markers.len(), 4);
                for (m, expected) in markers.iter().zip(wand.iter().chain(extra.iter())) {
                    assert_eq!(m.position, *expected);
                    assert_eq!(m.label, None);
                }
            }
            other => panic!("expected markers, got {other:?}"),
        }
    }

    /// A dropout produces a gap even when the plan contains residuals and markers.
    #[test]
    fn a_dropout_is_still_a_gap_in_a_widened_plan() {
        let src = SyntheticNatNetSource::new(SourceId::new(1), Version::V4_1, 1_000_000, 0.0);
        let rover = BodyId::new(3);
        let tool = BodyId::new(4);
        let pose = Pose::<Body, World>::identity(rover, ());
        let dg = src
            .planned_datagram(
                1,
                0.0,
                &[
                    PlannedTracking::tracked(rover, pose, 0.002),
                    PlannedTracking::dropout(tool),
                ],
                &[PlannedMarkerSet {
                    name: "all",
                    markers: &[[0.0, 0.0, 0.0]],
                }],
            )
            .expect("checked synthetic datagram");
        match src.decode(&dg).expect("decodes").payload {
            Payload::Poses(poses) => {
                assert_eq!(poses.len(), 1);
                assert_eq!(poses[0].body, rover);
            }
            other => panic!("expected poses, got {other:?}"),
        }
    }

    #[test]
    fn the_widened_plan_is_deterministic() {
        let src = SyntheticNatNetSource::new(SourceId::new(1), Version::V4_1, 1_000_000, 0.005);
        let rover = BodyId::new(3);
        let pose = Pose::<Body, World>::from_parts(
            rover,
            (),
            [0.25, 0.5, -0.75],
            Rotation::from_axis_angle([0.0, 0.0, 1.0], 0.5).expect("valid axis"),
        )
        .expect("finite pose");
        let markers = [[1.0, 2.0, 3.0]];
        let plan = [PlannedTracking::tracked(rover, pose, 0.003)];
        let sets = [PlannedMarkerSet {
            name: "all",
            markers: &markers,
        }];
        assert_eq!(
            src.planned_datagram(5, 0.5, &plan, &sets)
                .expect("checked synthetic datagram"),
            src.planned_datagram(5, 0.5, &plan, &sets)
                .expect("checked synthetic datagram")
        );
    }

    #[test]
    fn oversized_planned_marker_payload_uses_the_encoder_error() {
        let src = SyntheticNatNetSource::new(SourceId::new(1), Version::V4_1, 1_000_000, 0.0);
        let name = "x".repeat(65_400);
        let markers = [[0.0_f64; 3]];
        let result = src.planned_datagram(
            1,
            0.0,
            &[],
            &[PlannedMarkerSet {
                name: &name,
                markers: &markers,
            }],
        );
        assert!(
            matches!(
                result,
                Err(natnet::Error::LengthOverflow {
                    field: "message payload size",
                    length: 65_539,
                    max: 65_535,
                })
            ),
            "unexpected result: {result:?}"
        );
    }

    #[test]
    fn oversized_body_payload_uses_the_encoder_error() {
        let src = SyntheticNatNetSource::new(SourceId::new(1), Version::V4_1, 1_000_000, 0.0);
        let bodies: Vec<_> = (0..2_000)
            .map(|id| PlannedTracking::dropout(BodyId::new(id)))
            .collect();
        let result = src.planned_datagram(1, 0.0, &bodies, &[]);
        assert!(
            matches!(
                result,
                Err(natnet::Error::LengthOverflow {
                    field: "message payload size",
                    length: 76_122,
                    max: 65_535,
                })
            ),
            "unexpected result: {result:?}"
        );

        let bodies: Vec<_> = (0..2_000).map(|id| (BodyId::new(id), None)).collect();
        let result = src.datagram(1, 0.0, &bodies);
        assert!(
            matches!(
                result,
                Err(natnet::Error::LengthOverflow {
                    field: "message payload size",
                    length: 76_122,
                    max: 65_535,
                })
            ),
            "unexpected result: {result:?}"
        );
    }

    #[test]
    fn payload_preflight_rejects_unrepresentable_body_count_without_allocation() {
        let result = SyntheticNatNetSource::preflight_payload_size(Version::V4_1, usize::MAX, &[]);
        assert!(matches!(
            result,
            Err(natnet::Error::LengthOverflow {
                field: "message payload size",
                length: usize::MAX,
                max: 65_535,
            })
        ));
    }

    #[test]
    fn body_ids_outside_natnet_streaming_id_range_are_rejected() {
        assert!(matches!(
            wire_id_for(BodyId::new(i32::MAX as u32)),
            Ok(i32::MAX)
        ));
        assert!(matches!(
            wire_id_for(BodyId::new(i32::MAX as u32 + 1)),
            Err(natnet::Error::LengthOverflow {
                field: "streaming id",
                length: 2_147_483_648,
                max: 2_147_483_647,
            })
        ));

        let src = SyntheticNatNetSource::new(SourceId::new(1), Version::V4_1, 1_000_000, 0.0);
        let body = BodyId::new(i32::MAX as u32 + 1);
        let pose = Pose::<Body, World>::identity(body, ());
        assert!(matches!(
            src.datagram(1, 0.0, &[(body, Some(pose))]),
            Err(natnet::Error::LengthOverflow {
                field: "streaming id",
                ..
            })
        ));
        assert!(matches!(
            src.planned_datagram(1, 0.0, &[PlannedTracking::dropout(body)], &[]),
            Err(natnet::Error::LengthOverflow {
                field: "streaming id",
                ..
            })
        ));
    }

    #[test]
    fn injected_offset_is_visible_on_the_decoded_stamp() {
        let src = SyntheticNatNetSource::new(SourceId::new(1), Version::V4_1, 1_000_000, 0.030);
        assert!((src.clock_offset_secs() - 0.030).abs() < 1e-12);
        let rover = BodyId::new(3);
        let pose = Pose::<Body, World>::identity(rover, ());
        let dg = src
            .datagram(1, 1.0, &[(rover, Some(pose))])
            .expect("checked synthetic datagram");
        let obs = src.decode(&dg).expect("decodes");
        // The decoder places the software timestamp (true + offset) on the
        // session timeline: 1.030 s.
        assert_eq!(obs.stamp.as_nanos(), 1_030_000_000);
    }

    #[test]
    fn quat_mul_is_the_hamilton_product() {
        // (1 + 2i + 3j + 4k)(5 + 6i + 7j + 8k), expanded by hand with
        // i² = j² = k² = ijk = -1.
        assert_eq!(
            quat_mul([1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]),
            [-60.0, 12.0, 30.0, 24.0]
        );
        let one = [1.0, 0.0, 0.0, 0.0];
        let i = [0.0, 1.0, 0.0, 0.0];
        let j = [0.0, 0.0, 1.0, 0.0];
        let k = [0.0, 0.0, 0.0, 1.0];
        let neg = |q: [f64; 4]| q.map(|c: f64| -c);
        assert_eq!(quat_mul(i, i), neg(one));
        assert_eq!(quat_mul(i, j), k);
        assert_eq!(quat_mul(j, i), neg(k));
        assert_eq!(quat_mul(j, k), i);
        assert_eq!(quat_mul(k, j), neg(i));
        assert_eq!(quat_mul(k, i), j);
        assert_eq!(quat_mul(i, k), neg(j));
    }

    /// One marker set whose name is `name_len` bytes, with one marker.
    fn planned_with_name(version: Version, name_len: usize) -> natnet::Result<Vec<u8>> {
        let src = SyntheticNatNetSource::new(SourceId::new(1), version, 1_000_000, 0.0);
        let name = "x".repeat(name_len);
        let markers = [[0.0_f64; 3]];
        src.planned_datagram(
            1,
            0.0,
            &[],
            &[PlannedMarkerSet {
                name: &name,
                markers: &markers,
            }],
        )
    }

    #[test]
    fn payload_limit_is_inclusive_for_both_section_layouts() {
        // A marker set costs name + NUL + u32 count + 12 bytes per marker.
        // NatNet 4.0 frame without it: frame number 4 + seven u32 counts 28
        // + 46-byte trailer = 78, so a 65_440-byte name fills 65_535 exactly.
        // NatNet 4.1 adds a u32 byte size per section (eight sections, 64
        // bytes) and an 8-byte longer trailer: 4 + 64 + 54 = 122, so the
        // limit falls at a 65_396-byte name.
        for (version, name_len) in [(Version::new(4, 0, 0, 0), 65_440), (Version::V4_1, 65_396)] {
            let datagram = planned_with_name(version, name_len)
                .unwrap_or_else(|e| panic!("{version:?} at the limit: {e:?}"));
            // 4-byte message header (id, payload size) + the payload.
            assert_eq!(datagram.len(), 4 + 65_535, "{version:?}");
            assert_eq!(
                u16::from_le_bytes([datagram[2], datagram[3]]),
                u16::MAX,
                "{version:?}"
            );
        }
        let result = planned_with_name(Version::V4_1, 65_397);
        assert!(
            matches!(
                result,
                Err(natnet::Error::LengthOverflow {
                    field: "message payload size",
                    length: 65_536,
                    max: 65_535,
                })
            ),
            "unexpected result: {result:?}"
        );
    }
}
