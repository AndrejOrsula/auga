#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "tests may panic when fixture invariants fail"
)]

use auga_core::hull::{BoxShape, GeometryProvenance, Hull, HullPart, InflationPolicy, Primitive};
use auga_core::{
    Covariance6, DemCell, DemColumn, DemProduct, Duration, FrameTransformUncertainty, Intrinsics,
    NonEmptySourceMask, Pose, PoseBuffer, PoseBuildError, PoseSource, PositiveFinite, ResolvedView,
    Rotation, Sensor, Shutter, SourceId, SurfaceEstimate, Timestamp, World,
};
use auga_fusion::dynamics::{GapPolicy, HullPolicyParams, MocapHull};
use auga_fusion::observability::{
    ObservabilityCell, ObservabilityError, ObservabilityMap, ObservabilityParams, Sample,
    SampleOccluders, SourceSamples, evaluate,
};

fn intrinsics() -> Intrinsics {
    Intrinsics::new(
        400,
        400,
        PositiveFinite::new(100.0).unwrap(),
        PositiveFinite::new(100.0).unwrap(),
        200.0,
        200.0,
    )
    .unwrap()
}

fn sample(
    source: SourceId,
    position: [f64; 3],
    rotation: Rotation,
    occluders: SampleOccluders,
) -> Sample {
    let intrinsics = intrinsics();
    Sample {
        view: ResolvedView {
            source,
            stamp: Timestamp::from_nanos(10),
            shutter: Shutter::Global,
            view: Pose::<Sensor, World>::from_parts(source, (), position, rotation).unwrap(),
            uncertainty: FrameTransformUncertainty {
                pose_covariance: Covariance6::from_row_major([0.0; 36]).unwrap(),
                calibration_covariance: Covariance6::from_row_major([0.0; 36]).unwrap(),
                stamp_std_dev: PositiveFinite::new(0.001).unwrap(),
            },
            intrinsics: Some(intrinsics),
        },
        occluders,
    }
}

fn sample_with_intrinsics(
    source: SourceId,
    position: [f64; 3],
    rotation: Rotation,
    intrinsics: Intrinsics,
    occluders: SampleOccluders,
) -> Sample {
    let mut sample = sample(source, position, rotation, occluders);
    sample.view.intrinsics = Some(intrinsics);
    sample
}

fn source(source: SourceId, samples: Vec<Sample>) -> SourceSamples {
    SourceSamples {
        source,
        intrinsics: intrinsics(),
        samples,
    }
}

fn grid(x: std::ops::RangeInclusive<i64>, y: std::ops::RangeInclusive<i64>) -> DemProduct {
    let mut cells = Vec::new();
    for gx in x {
        for gy in y.clone() {
            cells.push((DemColumn::new(gx, gy), measured(0.0)));
        }
    }
    DemProduct::new(cells).unwrap()
}

fn measured(height: f32) -> DemCell {
    DemCell::Observed {
        estimate: SurfaceEstimate {
            height,
            sigma: PositiveFinite::new(0.01).unwrap(),
            sources: NonEmptySourceMask::new(1).unwrap(),
        },
        age: Duration::ZERO,
    }
}

fn unknown() -> DemCell {
    DemCell::Unobserved {
        reason: auga_core::UnobservedReason::NeverObserved,
    }
}

fn down() -> Rotation {
    Rotation::from_axis_angle([1.0, 0.0, 0.0], core::f64::consts::PI).unwrap()
}

fn eval(dem: &DemProduct, sources: &[SourceSamples], qualified: &[SourceId]) -> ObservabilityMap {
    let params = ObservabilityParams::new(1.0, 100, 8, 32, 64).unwrap();
    evaluate(dem, sources, qualified, &params).unwrap()
}

fn surface(
    map: &ObservabilityMap,
    column: DemColumn,
) -> (&[auga_fusion::observability::SourceObservability], u32) {
    let cell = map
        .cells
        .iter()
        .find(|cell| match cell {
            ObservabilityCell::Surface { column: c, .. }
            | ObservabilityCell::NoSurface { column: c } => *c == column,
        })
        .unwrap();
    match cell {
        ObservabilityCell::Surface {
            per_source,
            qualified_sensor_count,
            ..
        } => (per_source, *qualified_sensor_count),
        ObservabilityCell::NoSurface { .. } => panic!("expected measured surface"),
    }
}

#[test]
fn nadir_flat_patch_incidence_matches_geometry() {
    let dem = grid(0..=4, 0..=4);
    let cam = sample(
        SourceId::new(1),
        [2.5, 2.5, 2.0],
        down(),
        SampleOccluders::default(),
    );
    let map = eval(
        &dem,
        &[source(SourceId::new(1), vec![cam])],
        &[SourceId::new(1)],
    );
    assert_eq!(
        surface(&map, DemColumn::new(2, 2)).0[0].incidence_min_rad,
        Some(0.0)
    );
    let incidence = surface(&map, DemColumn::new(3, 2)).0[0]
        .incidence_min_rad
        .unwrap();
    // Global voxel centres are one pitch apart; camera height is 2 m.
    assert!(
        (incidence - (1.0_f64 / 2.0).atan()).abs() < 1e-12,
        "got {incidence}"
    );
}

#[test]
fn outside_image_and_behind_camera_are_not_visible() {
    let dem = grid(0..=2, 0..=2);
    let narrow = Intrinsics::new(
        1,
        1,
        PositiveFinite::new(100.0).unwrap(),
        PositiveFinite::new(100.0).unwrap(),
        0.5,
        0.5,
    )
    .unwrap();
    let outside = sample_with_intrinsics(
        SourceId::new(2),
        [0.5, 0.5, 2.0],
        down(),
        narrow,
        SampleOccluders::default(),
    );
    let behind = sample(
        SourceId::new(3),
        [0.5, 0.5, 2.0],
        Rotation::identity(),
        SampleOccluders::default(),
    );
    let sources = [
        SourceSamples {
            source: SourceId::new(2),
            intrinsics: narrow,
            samples: vec![outside.clone(), outside],
        },
        source(SourceId::new(3), vec![behind.clone(), behind]),
    ];
    let map = eval(&dem, &sources, &[]);
    let rows = surface(&map, DemColumn::new(1, 1)).0;
    assert_eq!(rows[0].visible, 0);
    assert_eq!(rows[0].visible_fraction, Some(0.0));
    assert_eq!(rows[1].visible, 0);
    assert_eq!(rows[1].visible_fraction, Some(0.0));
}

#[test]
fn back_facing_measured_slope_is_not_visible() {
    let mut cells = Vec::new();
    for x in 0..=4 {
        for y in 0..=2 {
            cells.push((
                DemColumn::new(x, y),
                measured(if x >= 2 { 3.0 } else { 0.0 }),
            ));
        }
    }
    let dem = DemProduct::new(cells).unwrap();
    let yaw = Rotation::from_axis_angle([0.0, 1.0, 0.0], -1.8).unwrap();
    let cam = sample(
        SourceId::new(4),
        [4.5, 1.5, 4.0],
        yaw,
        SampleOccluders::default(),
    );
    let map = eval(&dem, &[source(SourceId::new(4), vec![cam])], &[]);
    assert_eq!(surface(&map, DemColumn::new(2, 1)).0[0].visible, 0);
}

#[test]
fn ridge_and_unknown_columns_follow_ray_height_rule() {
    let mut cells = Vec::new();
    for x in 0..=4 {
        for y in -1..=1 {
            cells.push((
                DemColumn::new(x, y),
                measured(if x == 1 { 3.0 } else { 0.0 }),
            ));
        }
    }
    let camera = sample(
        SourceId::new(5),
        [0.5, 0.5, 3.0],
        down(),
        SampleOccluders::default(),
    );
    let high = DemProduct::new(cells.clone()).unwrap();
    // Through column x=1 the ray ranges from z=2.5 m to z=1.5 m; 3 m blocks.
    assert_eq!(
        surface(
            &eval(
                &high,
                &[source(SourceId::new(5), vec![camera.clone()])],
                &[]
            ),
            DemColumn::new(3, 0)
        )
        .0[0]
            .visible,
        0
    );
    for (column, cell) in &mut cells {
        if column.x == 1 {
            *cell = measured(1.0);
        }
    }
    let low = DemProduct::new(cells).unwrap();
    let low_result = eval(&low, &[source(SourceId::new(5), vec![camera.clone()])], &[]);
    assert_eq!(
        surface(&low_result, DemColumn::new(3, 0)).0[0].visible,
        1,
        "row {:?}",
        surface(&low_result, DemColumn::new(3, 0)).0[0]
    );
    let mut missing = low.cells().to_vec();
    if let Some((_, cell)) = missing.iter_mut().find(|(c, _)| *c == DemColumn::new(1, 0)) {
        *cell = unknown();
    }
    let missing = DemProduct::new(missing).unwrap();
    assert_eq!(
        surface(
            &eval(&missing, &[source(SourceId::new(5), vec![camera])], &[]),
            DemColumn::new(3, 0)
        )
        .0[0]
            .unknown,
        1
    );
}

#[test]
fn measured_blocker_wins_over_unknown_column_on_same_ray() {
    let mut cells = Vec::new();
    for x in 0..=4 {
        for y in -1..=1 {
            let cell = if x == 1 {
                unknown()
            } else {
                measured(if x == 2 { 3.0 } else { 0.0 })
            };
            cells.push((DemColumn::new(x, y), cell));
        }
    }
    let dem = DemProduct::new(cells).unwrap();
    let id = SourceId::new(14);
    let camera = sample(id, [0.5, 0.5, 3.0], down(), SampleOccluders::default());
    let map = eval(&dem, &[source(id, vec![camera])], &[]);
    let row = &surface(&map, DemColumn::new(4, 0)).0[0];

    // The ray crosses unknown x=1 before the 3 m blocker at x=2.
    assert_eq!((row.samples, row.visible, row.unknown), (1, 0, 0));
}

#[test]
fn ray_outside_dem_extent_below_highest_measured_height_is_unknown() {
    let mut cells = Vec::new();
    for x in 1..=3 {
        for y in 0..=2 {
            cells.push((
                DemColumn::new(x, y),
                measured(if x == 3 && y == 2 { 3.0 } else { 0.0 }),
            ));
        }
    }
    let dem = DemProduct::new(cells).unwrap();
    let id = SourceId::new(13);
    let camera = sample(id, [-1.5, 1.5, 4.0], down(), SampleOccluders::default());
    let result = eval(&dem, &[source(id, vec![camera])], &[]);
    assert_eq!(surface(&result, DemColumn::new(2, 1)).0[0].unknown, 1);
}

#[test]
fn all_unobserved_dem_is_no_surface_everywhere() {
    let dem = DemProduct::new(vec![
        (DemColumn::new(0, 0), unknown()),
        (DemColumn::new(1, 0), unknown()),
    ])
    .unwrap();
    let id = SourceId::new(3);
    let view = sample(id, [0.5, 0.5, 2.0], down(), SampleOccluders::default());
    for sources in [Vec::new(), vec![source(id, vec![view])]] {
        let map = eval(&dem, &sources, &[]);
        assert_eq!(map.cells.len(), 2);
        assert!(
            map.cells
                .iter()
                .all(|cell| matches!(cell, ObservabilityCell::NoSurface { .. }))
        );
    }
}

#[test]
fn unobserved_target_is_no_surface_and_fractions_include_unknowns() {
    let mut cells = grid(0..=2, 0..=2).cells().to_vec();
    if let Some((_, cell)) = cells.iter_mut().find(|(c, _)| *c == DemColumn::new(0, 0)) {
        *cell = unknown();
    }
    let dem = DemProduct::new(cells).unwrap();
    let id = SourceId::new(6);
    let visible = sample(id, [1.5, 1.5, 2.0], down(), SampleOccluders::default());
    let mut uncovered = sample(id, [1.5, 1.5, 2.0], down(), SampleOccluders::default());
    uncovered
        .occluders
        .uncovered_bodies
        .push(auga_core::BodyId::new(1));
    let map = eval(&dem, &[source(id, vec![visible, uncovered])], &[id]);
    let (rows, count) = surface(&map, DemColumn::new(1, 1));
    assert_eq!((rows[0].visible, rows[0].unknown), (1, 1));
    assert_eq!(rows[0].visible_fraction, Some(0.5));
    assert_eq!(count, 1);
    assert!(map.cells.iter().any(|cell| matches!(cell, ObservabilityCell::NoSurface { column } if *column == DemColumn::new(0, 0))));
    let empty = eval(&dem, &[source(SourceId::new(7), Vec::new())], &[]);
    assert_eq!(
        surface(&empty, DemColumn::new(1, 1)).0[0].visible_fraction,
        None
    );
}

#[test]
fn qualified_count_ignores_nonqualified_visible_source() {
    let dem = grid(0..=2, 0..=2);
    let (a, b) = (SourceId::new(8), SourceId::new(9));
    let sources = [
        source(
            b,
            vec![
                sample(b, [1.5, 1.5, 2.0], down(), SampleOccluders::default()),
                sample(b, [1.5, 1.5, 2.0], down(), SampleOccluders::default()),
            ],
        ),
        source(
            a,
            vec![
                sample(a, [1.5, 1.5, 2.0], down(), SampleOccluders::default()),
                sample(a, [1.5, 1.5, 2.0], down(), SampleOccluders::default()),
            ],
        ),
    ];
    let result = eval(&dem, &sources, &[b]);
    let (rows, count) = surface(&result, DemColumn::new(1, 1));
    assert_eq!(
        rows.iter().map(|r| r.source).collect::<Vec<_>>(),
        vec![a, b]
    );
    assert_eq!(count, 1);
    assert!(!rows[0].qualified && rows[1].qualified);
    assert_eq!(rows[0].visible_fraction, Some(1.0));
    assert_eq!(rows[1].visible_fraction, Some(1.0));
}

#[test]
fn dynamics_exclusion_and_uncovered_window_affect_sample_at_instant() {
    let dem = grid(0..=4, 0..=2);
    let id = SourceId::new(10);
    let t = Timestamp::from_nanos(10);
    let body = auga_core::BodyId::new(21);
    let hull = Hull::new(
        body,
        "tracked rover",
        vec![
            HullPart::new(
                "chassis",
                Primitive::Box(BoxShape::new([0.1, 0.1, 0.1]).unwrap()),
                [0.0; 3],
                Rotation::identity(),
                GeometryProvenance::Assumed,
            )
            .unwrap(),
        ],
        InflationPolicy::new(0.0, 0.0, 1.0).unwrap(),
    )
    .unwrap();
    let mut poses = PoseBuffer::new();
    for stamp in [Timestamp::from_nanos(9), Timestamp::from_nanos(11)] {
        poses
            .ingest(auga_core::RigidBodySample {
                body,
                stamp,
                pose: Pose::<auga_core::Body, World>::from_parts(
                    body,
                    (),
                    [1.5, 0.5, 2.0],
                    Rotation::identity(),
                )
                .unwrap(),
                mean_marker_error: 0.001,
            })
            .unwrap();
    }
    let hulls = [hull];
    let policy_params = HullPolicyParams::new(
        Duration::from_millis(10),
        8,
        GapPolicy::DropCoverage,
        HullPolicyParams::SUPPRESS,
    )
    .unwrap();
    let mut policy = MocapHull::new(&hulls, &poses, policy_params);
    let mask = policy.plan(t, t);
    assert_eq!(mask.exclusions().len(), 1);
    assert!(mask.uncovered().is_empty());
    let bridge = mask.exclusions()[0].bridge_m;
    // A zero-length sub-step has bridge (v_max + ω_max·reach)·0/2 = 0.
    assert_eq!(bridge, 0.0);
    // The emitted box is the placed chassis bounds at t plus that zero bridge:
    // x=[1.4,1.6], y=[0.4,0.6], z=[1.9,2.1], so X's ray intersects it.
    let policy_occluders = SampleOccluders::from(&mask);
    let x = sample(id, [0.5, 0.5, 3.0], down(), policy_occluders);
    let map = eval(&dem, &[source(id, vec![x])], &[id]);
    assert_eq!(surface(&map, DemColumn::new(3, 0)).0[0].visible, 0);
    assert_eq!(
        surface(&map, DemColumn::new(3, 1)).0[0].visible,
        1,
        "row {:?}",
        surface(&map, DemColumn::new(3, 1)).0[0]
    );
    let unknown_body = auga_core::BodyId::new(22);
    let unknown_hull = Hull::new(
        unknown_body,
        "untracked rover",
        vec![
            HullPart::new(
                "chassis",
                Primitive::Box(BoxShape::new([0.1, 0.1, 0.1]).unwrap()),
                [0.0; 3],
                Rotation::identity(),
                GeometryProvenance::Assumed,
            )
            .unwrap(),
        ],
        InflationPolicy::new(0.0, 0.0, 1.0).unwrap(),
    )
    .unwrap();
    let unknown_hulls = [unknown_hull];
    let poses = PoseBuffer::new();
    let mut unknown_policy = MocapHull::new(&unknown_hulls, &poses, policy_params);
    let unknown_mask = unknown_policy.plan(Timestamp::from_nanos(10), Timestamp::from_nanos(10));
    assert!(
        !unknown_mask.uncovered().is_empty(),
        "missing pose is reported as uncovered"
    );
    let uncovered = sample(
        id,
        [0.5, 0.5, 3.0],
        down(),
        SampleOccluders::from(&unknown_mask),
    );
    let uncovered_map = eval(&dem, &[source(id, vec![uncovered])], &[id]);
    let uncovered_row = &surface(&uncovered_map, DemColumn::new(3, 0)).0[0];
    assert_eq!((uncovered_row.visible, uncovered_row.unknown), (0, 1));
}

#[test]
fn missing_central_difference_neighbour_keeps_visible_sample_without_incidence() {
    let dem = grid(0..=1, 0..=1);
    let id = SourceId::new(12);
    let camera = sample(id, [0.5, 0.5, 2.0], down(), SampleOccluders::default());
    let result = eval(&dem, &[source(id, vec![camera])], &[]);
    let row = &surface(&result, DemColumn::new(0, 0)).0[0];
    assert_eq!(row.visible, 1);
    assert_eq!(row.visible_without_normal, 1);
    assert_eq!(row.incidence_mean_rad, None);
}

#[test]
fn mismatched_intrinsics_and_invalid_parameters_are_typed_errors() {
    let dem = grid(0..=1, 0..=1);
    let id = SourceId::new(11);
    let other = Intrinsics::new(
        2,
        2,
        PositiveFinite::new(1.0).unwrap(),
        PositiveFinite::new(1.0).unwrap(),
        0.0,
        0.0,
    )
    .unwrap();
    let wrong = sample_with_intrinsics(
        id,
        [0.5, 0.5, 2.0],
        down(),
        other,
        SampleOccluders::default(),
    );
    let params = ObservabilityParams::new(1.0, 20, 2, 4, 20).unwrap();
    assert!(matches!(
        evaluate(&dem, &[source(id, vec![wrong])], &[], &params),
        Err(ObservabilityError::MismatchedView { .. })
    ));
    assert!(matches!(
        ObservabilityParams::new(f64::NAN, 1, 1, 1, 1),
        Err(ObservabilityError::InvalidParams)
    ));
    assert!(
        matches!(
            Pose::<Sensor, World>::from_parts(
                id,
                (),
                [f64::INFINITY, 0.0, 1.0],
                Rotation::identity()
            ),
            Err(PoseBuildError::NonFiniteTranslation { axis: 0 })
        ),
        "the core pose constructor refuses nonfinite translations before evaluation can receive them"
    );
}

#[test]
fn tiny_pitch_steep_slope_keeps_its_normal_and_is_back_facing() {
    // Pitch 1e-307 m; columns x >= 2 stand at 1000 m, the rest at 0. The old Δh / (2·pitch) = 1000 / 2e-307 overflowed to
    // infinity and was read as "no normal", skipping the facing test.
    // Computed as (-Δhₓ, -Δh_y, 2·pitch) / length the normal is
    // ≈ (-1, 0, 2e-310): it faces -x. The camera sits over column 7
    // (x = 7.5e-307) at 2000 m, so toward-camera ≈ (5e-307, 0, 1000) and
    // n·toward ≈ -5e-307 + 2e-310·1000 = -3e-307 < 0: back-facing.

    let pitch = 1.0e-307;
    let mut cells = Vec::new();
    for x in 0..=8 {
        for y in 0..=2 {
            cells.push((
                DemColumn::new(x, y),
                measured(if x >= 2 { 1000.0 } else { 0.0 }),
            ));
        }
    }
    let dem = DemProduct::new(cells).unwrap();
    let id = SourceId::new(11);
    let cam = sample(
        id,
        [7.5 * pitch, 1.5 * pitch, 2000.0],
        down(),
        SampleOccluders::default(),
    );
    let params = ObservabilityParams::new(pitch, 100, 8, 32, 64).unwrap();
    let map = evaluate(&dem, &[source(id, vec![cam])], &[], &params).unwrap();
    let row = &surface(&map, DemColumn::new(2, 1)).0[0];
    assert_eq!(row.samples, 1);
    assert_eq!(row.visible, 0, "{row:?}");
}

#[test]
fn occluder_scans_count_toward_the_evaluation_work_bound() {
    // 100 × 100 = 10,000 cells; one sample carrying 5,001 caller exclusions
    // means 10,000 × 5,001 = 50,010,000 occluder scans, one over the
    // 50,000,000 evaluation-work bound. The ray-work estimate alone,
    // 10,000 × (1 sample + 1 source) × 64 steps = 1,280,000, is far below
    // it, so only the occluder count can refuse this input. The per-sample
    // occluder cap is max_samples, so it is raised to 10,000 to admit the
    // 5,001 exclusions; per-sample caps alone do not bound the total.
    let dem = grid(0..=99, 0..=99);
    let id = SourceId::new(12);
    let far = auga_core::ExclusionVolume {
        volume: auga_core::Aabb::new(
            [1.0e6, 1.0e6, 1.0e6],
            [1.0e6 + 1.0, 1.0e6 + 1.0, 1.0e6 + 1.0],
        )
        .unwrap(),
        from: Timestamp::from_nanos(10),
        until: Timestamp::from_nanos(10),
    };
    let mut cam = sample(id, [50.5, 50.5, 2.0], down(), SampleOccluders::default());
    cam.occluders.exclusions = vec![far; 5_001];
    let params = ObservabilityParams::new(1.0, 10_000, 8, 10_000, 64).unwrap();
    let error = evaluate(&dem, &[source(id, vec![cam])], &[id], &params).unwrap_err();
    assert_eq!(
        error,
        ObservabilityError::LimitExceeded {
            what: "occluder scan work",
            limit: 50_000_000,
        }
    );
}
