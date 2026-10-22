//! Public-API tests for typed frames and poses.

use auga_core::{
    Body, BodyId, Error, Map, Pose, PoseBuildError, Rotation, Sensor, SourceId, World,
};

#[test]
fn translation_rejects_non_finite_components_and_reports_first_axis() {
    for axis in 0_u8..3 {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut translation = [1.0, 2.0, 3.0];
            translation[usize::from(axis)] = value;
            let error = Pose::<Body, World>::from_parts(
                BodyId::new(7),
                (),
                translation,
                Rotation::identity(),
            )
            .expect_err("non-finite translation must be refused");
            assert_eq!(error, PoseBuildError::NonFiniteTranslation { axis });
            assert!(error.to_string().contains(&format!("axis {axis}")));
        }
    }
    for (translation, axis) in [
        ([f64::NAN, f64::INFINITY, f64::NEG_INFINITY], 0),
        ([0.0, f64::NEG_INFINITY, f64::NAN], 1),
    ] {
        assert_eq!(
            Pose::<Body, World>::from_parts(BodyId::new(7), (), translation, Rotation::identity())
                .unwrap_err(),
            PoseBuildError::NonFiniteTranslation { axis }
        );
    }
}

#[test]
fn finite_translation_preserves_components_and_identity_stays_infallible() {
    let body = BodyId::new(7);
    for translation in [
        [1.0, -2.0, 3.0],
        [f64::MAX, -f64::MAX, f64::MIN_POSITIVE],
        [-0.0, f64::from_bits(1), 0.0],
    ] {
        let pose = Pose::<Body, World>::from_parts(body, (), translation, Rotation::identity())
            .expect("finite pose");
        assert_eq!(
            pose.translation().map(f64::to_bits),
            translation.map(f64::to_bits)
        );
    }
    let identity: Pose<Body, World> = Pose::identity(body, ());
    assert_eq!(identity.translation(), [0.0; 3]);
    assert_eq!(identity.rotation().quaternion(), [1.0, 0.0, 0.0, 0.0]);
    assert_eq!(
        identity.from_instance(),
        auga_core::FrameInstance::Body(body)
    );
    assert_eq!(identity.to_instance(), auga_core::FrameInstance::World);
    assert_eq!(identity.transform_point([1.0, -2.0, 3.0]), [1.0, -2.0, 3.0]);
}

const EPS: f64 = 1e-12;

fn assert_close(actual: [f64; 3], expected: [f64; 3]) {
    for (a, e) in actual.iter().zip(expected.iter()) {
        assert!((a - e).abs() < EPS, "expected {expected:?}, got {actual:?}");
    }
}

#[test]
fn composition_with_matching_instances_succeeds() {
    let rover = BodyId::new(7);
    let cam = SourceId::new(2);

    let body_from_sensor =
        Pose::<Sensor, Body>::from_parts(cam, rover, [0.1, 0.0, 0.3], Rotation::identity())
            .expect("finite pose");
    let world_from_body =
        Pose::<Body, World>::from_parts(rover, (), [1.0, 2.0, 0.0], Rotation::identity())
            .expect("finite pose");

    let world_from_sensor = body_from_sensor
        .then(&world_from_body)
        .expect("matching Body instances must compose");
    assert_close(world_from_sensor.translation(), [1.1, 2.0, 0.3]);
    assert_eq!(
        world_from_sensor.from_instance(),
        auga_core::FrameInstance::Sensor(cam)
    );
    assert_eq!(
        world_from_sensor.to_instance(),
        auga_core::FrameInstance::World
    );
}

#[test]
fn composition_applies_noncommuting_rotations_and_translations_in_order() {
    let rover = BodyId::new(7);
    let cam = SourceId::new(2);
    let quarter_turn = core::f64::consts::FRAC_PI_2;

    // Sensor→Body rotates +X to +Y, then offsets by +X.
    let body_from_sensor = Pose::<Sensor, Body>::from_parts(
        cam,
        rover,
        [1.0, 0.0, 0.0],
        Rotation::from_axis_angle([0.0, 0.0, 1.0], quarter_turn).expect("unit Z axis is valid"),
    )
    .expect("finite pose");
    // Body→World rotates around a different axis, then offsets by +Y.
    let world_from_body = Pose::<Body, World>::from_parts(
        rover,
        (),
        [0.0, 2.0, 0.0],
        Rotation::from_axis_angle([1.0, 0.0, 0.0], quarter_turn).expect("unit X axis is valid"),
    )
    .expect("finite pose");

    let world_from_sensor = body_from_sensor
        .then(&world_from_body)
        .expect("matching Body instances must compose");

    // Independently evaluate p=[1,0,0]: Rz sends it to +Y; the first offset
    // gives [1,1,0]; Rx sends that to [1,0,1]; the second offset gives [1,2,1].
    assert_close(
        world_from_sensor.transform_point([1.0, 0.0, 0.0]),
        [1.0, 2.0, 1.0],
    );
}

#[test]
fn composition_with_mismatched_instances_is_an_error() {
    let cam = SourceId::new(2);
    let body_from_sensor = Pose::<Sensor, Body>::identity(cam, BodyId::new(7));
    let world_from_other_body = Pose::<Body, World>::identity(BodyId::new(8), ());

    let err = body_from_sensor
        .then(&world_from_other_body)
        .expect_err("different BodyIds must not compose");
    match err {
        Error::FrameInstanceMismatch { expected, found } => {
            assert_eq!(expected, auga_core::FrameInstance::Body(BodyId::new(7)));
            assert_eq!(found, auga_core::FrameInstance::Body(BodyId::new(8)));
        }
        other => panic!("wrong error variant: {other:?}"),
    }
}

#[test]
fn rotation_actually_rotates() {
    let rover = BodyId::new(1);
    // 90° about +Z, then translate +1 m along X.
    let rot = Rotation::from_axis_angle([0.0, 0.0, 1.0], core::f64::consts::FRAC_PI_2)
        .expect("unit Z axis is valid");
    let world_from_body =
        Pose::<Body, World>::from_parts(rover, (), [1.0, 0.0, 0.0], rot).expect("finite pose");

    // Body-frame +X maps to world +Y, offset by the translation.
    assert_close(
        world_from_body.transform_point([1.0, 0.0, 0.0]),
        [1.0, 1.0, 0.0],
    );
    // Vectors ignore the translation.
    assert_close(
        world_from_body.transform_vector([1.0, 0.0, 0.0]),
        [0.0, 1.0, 0.0],
    );
}

#[test]
fn inverse_swaps_endpoints_and_inverts_numerically() {
    let rover = BodyId::new(3);
    let rot = Rotation::from_axis_angle([0.0, 1.0, 0.0], 0.7).expect("unit Y axis is valid");
    let world_from_body =
        Pose::<Body, World>::from_parts(rover, (), [0.5, -2.0, 1.5], rot).expect("finite pose");
    let body_from_world: Pose<World, Body> = world_from_body.inverse();

    assert_eq!(
        body_from_world.from_instance(),
        auga_core::FrameInstance::World
    );
    assert_eq!(
        body_from_world.to_instance(),
        auga_core::FrameInstance::Body(rover)
    );

    // Round trip returns the starting point.
    let p = [0.3, 0.4, -0.2];
    assert_close(
        body_from_world.transform_point(world_from_body.transform_point(p)),
        p,
    );

    // And composes to the identity on the Body side.
    let identity = world_from_body
        .then(&body_from_world)
        .expect("instances match by construction");
    assert_close(identity.transform_point(p), p);
    assert!(identity.rotation().angle() < EPS);
}

#[test]
fn singleton_frames_compose_without_ids() {
    let world_from_map =
        Pose::<Map, World>::from_parts((), (), [10.0, 0.0, 0.0], Rotation::identity())
            .expect("finite pose");
    let map_from_world = world_from_map.inverse();
    let round_trip = world_from_map
        .then(&map_from_world)
        .expect("singleton instances always match");
    assert_close(round_trip.translation(), [0.0, 0.0, 0.0]);
}

#[test]
fn composition_refuses_finite_translations_whose_sum_overflows() {
    let first = Pose::<Map, World>::from_parts((), (), [1.0e308, 0.0, 0.0], Rotation::identity())
        .expect("finite first pose");
    let second =
        Pose::<World, World>::from_parts((), (), [1.0e308, 0.0, 0.0], Rotation::identity())
            .expect("finite second pose");

    assert!(matches!(
        first.then(&second),
        Err(Error::NonFiniteComposition)
    ));
}

#[test]
fn invalid_rotations_are_rejected_not_fabricated() {
    assert!(matches!(
        Rotation::from_axis_angle([0.0, 0.0, 0.0], 1.0),
        Err(Error::InvalidRotation(_))
    ));
    assert!(matches!(
        Rotation::from_axis_angle([f64::NAN, 0.0, 0.0], 1.0),
        Err(Error::InvalidRotation(_))
    ));
    assert!(matches!(
        Rotation::from_axis_angle([0.0, 0.0, 1.0], f64::INFINITY),
        Err(Error::InvalidRotation(_))
    ));
    assert!(matches!(
        Rotation::from_axis_angle([f64::INFINITY, 0.0, 0.0], 1.0),
        Err(Error::InvalidRotation(_))
    ));
    assert!(matches!(
        Rotation::from_axis_angle([0.0, f64::NEG_INFINITY, 0.0], 1.0),
        Err(Error::InvalidRotation(_))
    ));
    assert!(matches!(
        Rotation::from_quaternion(f64::INFINITY, 0.0, 0.0, 0.0),
        Err(Error::InvalidRotation(_))
    ));
    assert!(matches!(
        Rotation::from_quaternion(0.0, 0.0, f64::NEG_INFINITY, 0.0),
        Err(Error::InvalidRotation(_))
    ));
    assert!(matches!(
        Rotation::from_quaternion(0.0, 0.0, 0.0, 0.0),
        Err(Error::InvalidRotation(_))
    ));
    // Non-unit but valid input is normalised, not rejected.
    let r = Rotation::from_quaternion(2.0, 0.0, 0.0, 0.0).expect("normalisable");
    assert!((r.angle()).abs() < EPS);
    let scaled = Rotation::from_quaternion(2.0, 2.0, 0.0, 0.0).expect("normalisable");
    let [w, x, y, z] = scaled.quaternion();
    assert!((w * w + x * x + y * y + z * z - 1.0).abs() < EPS);
    assert!((scaled.angle() - core::f64::consts::FRAC_PI_2).abs() < EPS);
}

#[test]
fn overflowing_squared_norms_are_rejected_not_normalised_to_zero() {
    // Finite components whose squared norm overflows: normalising would
    // divide by inf and return the zero quaternion as a "unit" rotation.
    for q in [
        [f64::MAX, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, -f64::MAX],
        [1e155, 1e155, 0.0, 0.0],
    ] {
        assert!(
            matches!(
                Rotation::from_quaternion(q[0], q[1], q[2], q[3]),
                Err(Error::InvalidRotation(_))
            ),
            "{q:?}"
        );
    }
    for axis in [
        [f64::MAX, 0.0, 0.0],
        [0.0, -f64::MAX, 0.0],
        [1e155, 0.0, 1e155],
    ] {
        assert!(
            matches!(
                Rotation::from_axis_angle(axis, 1.0),
                Err(Error::InvalidRotation(_))
            ),
            "{axis:?}"
        );
    }
    // Large but representable input still normalises.
    let r = Rotation::from_quaternion(1e150, 0.0, 0.0, 0.0).expect("normalisable");
    assert!(r.angle().abs() < EPS);
}

#[test]
fn rotation_quaternion_accessor_round_trips() {
    let r = Rotation::from_axis_angle([1.0, 2.0, 3.0], 0.3).expect("finite axis is valid");
    let [w, x, y, z] = r.quaternion();
    let r2 = Rotation::from_quaternion(w, x, y, z).expect("unit quaternion");
    assert!(
        r.inverse().then(&r2).angle() < EPS,
        "quaternion reconstruction preserves the rotation"
    );
}
