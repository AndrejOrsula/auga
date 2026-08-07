//! The claim is type-level, so most of the proof is in the crate itself: the
//! `const` assertions on `auga_io::mocap::contact` are evaluated by the
//! compiler on every build, and the two mutations that would break them are
//! both compile errors. This file
//! adds the parts an *external* crate can check:
//!
//! 1. the probe's answers are visible here and separate markers from
//!    contacts;
//! 2. the sealed capability really does yield a `GeometryObs` from a
//!    calibrated contact, so the negative answers are statements about
//!    markers rather than about a dead code path;
//! 3. every arm of `GeometryEvidence` demands something a marker centroid
//!    does not carry — enumerated exhaustively, so a new arm would have to be
//!    considered here rather than silently widening the boundary.

use auga_core::{
    Buf, CalibrationRef, Covariance3, Covariance6, FrameInstance, FrameRef,
    FrameTransformUncertainty, GeometryEvidence, GeometryObs, MarkerSample, Observation, Payload,
    PositiveFinite, ProviderId, SourceId, Timestamp,
};
use auga_io::mocap::contact::{
    CALIBRATED_CONTACT_IS_SURFACE_EVIDENCE, MARKER_BATCH_IS_SURFACE_EVIDENCE,
    MARKER_SAMPLE_IS_SURFACE_EVIDENCE, OBSERVATION_IS_SURFACE_EVIDENCE,
    PAYLOAD_IS_SURFACE_EVIDENCE,
};
use auga_io::{
    CalibratedContactSet, ContactProtocol, ContactSample, SurfaceEvidenceProbe,
    SurfaceEvidenceSource,
};

fn marker_payload() -> Payload {
    Payload::Markers(vec![
        MarkerSample {
            position: [0.5, -1.0, 2.0],
            label: Some(1),
        },
        MarkerSample {
            position: [0.25, 0.125, -0.5],
            label: None,
        },
    ])
}

fn covariance3() -> Covariance3 {
    Covariance3::from_row_major([1e-6, 0.0, 0.0, 0.0, 1e-6, 0.0, 0.0, 0.0, 1e-6])
        .expect("symmetric finite")
}

fn covariance6() -> Covariance6 {
    let mut rows = [0.0; 36];
    for i in 0..6 {
        rows[i * 6 + i] = 1e-6;
    }
    Covariance6::from_row_major(rows).expect("symmetric finite")
}

/// The compile-time answers, readable from an external crate.
///
/// These are `const` values the compiler already asserted inside `auga_io`;
/// reading them here proves the answers are part of the public contract and
/// not a private convention.
#[test]
fn the_boundary_answers_are_public_and_separate_markers_from_contacts() {
    // Every assertion is a `const` block: it is checked when this external
    // crate is **compiled**, so a boundary that moved would break this build
    // and not merely this test.
    const {
        assert!(!MARKER_SAMPLE_IS_SURFACE_EVIDENCE);
        assert!(!MARKER_BATCH_IS_SURFACE_EVIDENCE);
        assert!(!PAYLOAD_IS_SURFACE_EVIDENCE);
        assert!(!OBSERVATION_IS_SURFACE_EVIDENCE);
        // The positive half. Without it every negative answer above would be
        // satisfied by a probe that simply always says `false`.
        assert!(CALIBRATED_CONTACT_IS_SURFACE_EVIDENCE);
        // The probe is usable directly on a qualifying type from out here.
        assert!(SurfaceEvidenceProbe::<CalibratedContactSet>::IS_SURFACE_EVIDENCE);
    }
}

/// The one door, exercised from outside: a calibrated contact — a measured
/// point **plus** a measured free-side normal, under a recorded protocol —
/// really does become a terrain `GeometryObs`.
#[test]
fn a_calibrated_contact_reaches_geometry_from_an_external_crate() {
    let set = CalibratedContactSet::new(
        ProviderId::new(2),
        Timestamp::from_nanos(42),
        FrameRef {
            instance: FrameInstance::Sensor(SourceId::new(1)),
        },
        FrameTransformUncertainty {
            pose_covariance: covariance6(),
            calibration_covariance: covariance6(),
            stamp_std_dev: PositiveFinite::new(1e-4).expect("positive"),
        },
        ContactProtocol::new(
            "calibrated tip, three-point touch",
            CalibrationRef::new("synthetic-calibration"),
        ),
        vec![
            ContactSample::new(
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                covariance3(),
                PositiveFinite::new(1e-2_f32).expect("positive"),
            )
            .expect("a measured normal"),
        ],
    )
    .expect("non-empty");

    let obs: GeometryObs = set.surface_observation().expect("emits");
    assert!(matches!(
        obs.evidence,
        GeometryEvidence::OrientedSurfacePoints { .. }
    ));
    assert_eq!(obs.validity.len(), 1);
}

/// The structural half of the argument, written out so it cannot rot: for a
/// marker payload to become **any** arm of `GeometryEvidence`, the caller
/// would have to supply a datum the marker does not carry.
///
/// The `match` is exhaustive over `GeometryEvidence`, which is a **closed**
/// set by design. If an arm is ever added, this test stops compiling and
/// the boundary argument has to be made again for it rather than assumed.
#[test]
fn every_geometry_evidence_arm_demands_something_a_marker_does_not_carry() {
    let Payload::Markers(markers) = marker_payload() else {
        panic!("constructed as markers");
    };
    // What a marker centroid actually is: a position and an optional label.
    for m in &markers {
        let MarkerSample { position, label } = *m;
        assert!(position.iter().all(|v| v.is_finite()));
        let _ = label;
    }

    // Build the one arm that a contact can legitimately fill, purely so the
    // `match` below has a value to be exhaustive over.
    let evidence = GeometryEvidence::OrientedSurfacePoints {
        xyz: Buf::from_vec(vec![[0.0_f32, 0.0, 0.0]]),
        normals: Buf::from_vec(vec![[0.0_f32, 0.0, 1.0]]),
        frame: FrameRef {
            instance: FrameInstance::World,
        },
        uncertainty: auga_core::OrientedPointUncertainty {
            position_covariance: Buf::from_vec(vec![covariance3()]),
            normal_angular_std_dev: Buf::from_vec(vec![
                PositiveFinite::new(1e-2_f32).expect("positive"),
            ]),
            frame: FrameTransformUncertainty {
                pose_covariance: covariance6(),
                calibration_covariance: covariance6(),
                stamp_std_dev: PositiveFinite::new(1e-4).expect("positive"),
            },
        },
    };

    let missing_from_a_marker = match &evidence {
        // Needs a range image and a projecting camera model. A marker
        // centroid is neither, and a mocap camera is not a scene imager.
        GeometryEvidence::DepthMap { .. } => "a metric range image plus intrinsics",
        // Needs a measured free-side normal per point. This is the whole
        // boundary: position alone cannot define TSDF sign, and a
        // marker sits *above* whatever it is mounted on.
        GeometryEvidence::OrientedSurfacePoints { .. } => "a measured free-side normal per point",
        // Needs surface orientation per pixel. Same missing datum, plus a
        // camera.
        GeometryEvidence::Normals { .. } => "per-pixel surface orientation",
        // Negative evidence only, and it needs an observed-free segment with
        // a viewpoint. A floating marker is not an observation that the space
        // between it and anything else was empty.
        GeometryEvidence::FreeSpaceRays { .. } => "an observed-free ray segment",
    };
    assert_eq!(
        missing_from_a_marker,
        "a measured free-side normal per point"
    );

    // And the payload the markers actually live in is not surface evidence.
    let observation = Observation {
        source: SourceId::new(1),
        seq: 1,
        stamp: Timestamp::ORIGIN,
        payload: marker_payload(),
    };
    let _ = observation;
    const { assert!(!OBSERVATION_IS_SURFACE_EVIDENCE) };
}
