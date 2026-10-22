#![allow(clippy::unwrap_used, clippy::expect_used)]

use auga_core::hull::{
    BoxShape, CapsuleShape, CylinderShape, GeometryProvenance, Hull, HullPart, InflationPolicy,
    Primitive, SphereShape,
};
use auga_core::seam::geometry::{FrameTransformUncertainty, Intrinsics, ResolvedView};
use auga_core::seam::pose::{PoseBuffer, SensorMount};
use auga_core::{
    Body, BodyId, Covariance6, Duration, Pose, PoseSource, PositiveFinite, RigidBodySample,
    RollingShutter, Rotation, RowOrder, Sensor, Shutter, SourceId, Timestamp, World,
};
use auga_fusion::dynamics::render::UncoveredReason;
use auga_fusion::dynamics::render::render_hulls;

const BODY: BodyId = BodyId::new(7);
const SOURCE: SourceId = SourceId::new(9);

fn hull(extents: [f64; 3], inflation_sigma: f64) -> Hull {
    primitive_hull(
        Primitive::Box(BoxShape::new(extents).unwrap()),
        inflation_sigma,
    )
}

fn primitive_hull(primitive: Primitive, inflation_sigma: f64) -> Hull {
    Hull::new(
        BODY,
        "test primitive",
        vec![
            HullPart::new(
                "body",
                primitive,
                [0.0; 3],
                Rotation::identity(),
                GeometryProvenance::Assumed,
            )
            .unwrap(),
        ],
        InflationPolicy::new(0.0, 0.0, inflation_sigma.max(1.0)).unwrap(),
    )
    .unwrap()
}

fn view(width: u32, height: u32, rolling: Option<Shutter>) -> ResolvedView {
    let mut uncertainty = [0.0; 36];
    for i in 0..6 {
        uncertainty[i * 6 + i] = 1e-6;
    }
    ResolvedView {
        source: SOURCE,
        stamp: Timestamp::from_nanos(4_000_000),
        shutter: rolling.unwrap_or(Shutter::Global),
        view: Pose::<Sensor, World>::identity(SOURCE, ()),
        uncertainty: FrameTransformUncertainty {
            pose_covariance: Covariance6::from_row_major(uncertainty).unwrap(),
            calibration_covariance: Covariance6::from_row_major([0.0; 36]).unwrap(),
            stamp_std_dev: PositiveFinite::new(1e-6).unwrap(),
        },
        intrinsics: Some(
            Intrinsics::new(
                width,
                height,
                PositiveFinite::new(4.0).unwrap(),
                PositiveFinite::new(4.0).unwrap(),
                4.0,
                f64::from(height) / 2.0,
            )
            .unwrap(),
        ),
    }
}

fn poses(samples: &[(i64, [f64; 3])], max_extrap_ms: i64) -> PoseBuffer {
    let buffer = PoseBuffer::new().with_max_extrapolation(Duration::from_millis(max_extrap_ms));
    insert_samples(buffer, samples)
}

fn insert_samples(buffer: PoseBuffer, samples: &[(i64, [f64; 3])]) -> PoseBuffer {
    insert_samples_with_error(buffer, samples, 0.001)
}

fn insert_samples_with_error(
    mut buffer: PoseBuffer,
    samples: &[(i64, [f64; 3])],
    mean_marker_error: f64,
) -> PoseBuffer {
    for (ns, position) in samples {
        buffer
            .ingest(RigidBodySample {
                body: BODY,
                stamp: Timestamp::from_nanos(*ns),
                pose: Pose::<Body, World>::from_parts(BODY, (), *position, Rotation::identity())
                    .unwrap(),
                mean_marker_error,
            })
            .unwrap();
    }
    buffer
}

fn moving_poses() -> PoseBuffer {
    // x(t) = 112.5 m/s · t from t=0 to 8 ms. The six row centres are
    // 0.667, 2, 3.333, 4.667, 6, 7.333 ms; x = .075, .225, .375,
    // .525, .675, .825 m respectively.
    insert_samples(
        PoseBuffer::new()
            .with_max_extrapolation(Duration::from_millis(20))
            .with_motion_envelope(
                PositiveFinite::new(120.0).unwrap(),
                PositiveFinite::new(1.0).unwrap(),
                PositiveFinite::new(1.0).unwrap(),
                PositiveFinite::new(1.0).unwrap(),
            ),
        &[(0, [0.0, 0.0, 4.0]), (8_000_000, [0.9, 0.0, 4.0])],
    )
}

fn rolling_view() -> ResolvedView {
    view(
        8,
        6,
        Some(Shutter::Rolling(
            RollingShutter::new(Duration::from_millis(8), RowOrder::TopFirst).unwrap(),
        )),
    )
}

#[test]
fn measured_surface_occludes_hull_only_when_hull_is_behind() {
    let camera = view(8, 6, None);
    let body_poses = poses(&[(4_000_000, [0.0, 0.0, 4.0])], 20);
    let rover = hull([0.5, 0.5, 0.5], 0.0);
    let behind = render_hulls(
        &camera,
        8,
        6,
        std::slice::from_ref(&rover),
        &body_poses,
        Some(&vec![3.0; 48]),
        None,
    )
    .unwrap();
    assert!(behind.pixels.iter().all(|p| *p == 0));
    let in_front = render_hulls(
        &camera,
        8,
        6,
        &[rover],
        &body_poses,
        Some(&vec![5.0; 48]),
        None,
    )
    .unwrap();
    assert!(in_front.pixels.contains(&1));
}

#[test]
fn indeterminate_sphere_intersection_falls_back_to_aabb() {
    let camera = view(8, 6, None);
    let body_poses = poses(&[(4_000_000, [0.0, 0.0, 2.0e200])], 20);
    let huge_sphere = primitive_hull(Primitive::Sphere(SphereShape::new(1.0e200).unwrap()), 0.0);
    let rendered = render_hulls(
        &camera,
        8,
        6,
        &[huge_sphere],
        &body_poses,
        Some(&vec![1.5e200; 48]),
        None,
    )
    .unwrap();
    assert_eq!(rendered.pixels[3 * 8 + 4], 1);
}

#[test]
fn rays_starting_inside_each_primitive_have_zero_entry() {
    let camera = view(8, 6, None);
    let body_poses = poses(&[(4_000_000, [0.0, 0.0, 0.0])], 20);
    let shapes = [
        Primitive::Sphere(SphereShape::new(0.5).unwrap()),
        Primitive::Cylinder(CylinderShape::new(0.5, 0.5).unwrap()),
        Primitive::Capsule(CapsuleShape::new(0.5, 0.5).unwrap()),
        Primitive::Box(BoxShape::new([0.5; 3]).unwrap()),
    ];
    for shape in shapes {
        let rendered = render_hulls(
            &camera,
            8,
            6,
            &[primitive_hull(shape, 0.0)],
            &body_poses,
            Some(&vec![0.1; 48]),
            None,
        )
        .unwrap();
        assert_eq!(rendered.pixels[3 * 8 + 4], 1, "{shape:?}");
    }
}

#[test]
fn off_axis_depth_compares_camera_axis_z_not_euclidean_range() {
    let camera = view(8, 6, None);
    let body_poses = poses(&[(4_000_000, [0.0, 0.0, 4.0])], 20);
    // Column 7, row 3 ray has normalized z=1/sqrt(1+0.875²+0.125²)≈0.7493.
    // At the box's z-entry 3.5 m, x=3.0625 and y=0.4375, inside this box.
    // Range is 3.5/0.7493≈4.67 m, so the comparison against
    // depth 4.0 incorrectly says hidden; axial z correctly says in front.
    let object = hull([3.2, 0.6, 0.5], 0.0);
    let rendered = render_hulls(
        &camera,
        8,
        6,
        &[object],
        &body_poses,
        Some(&vec![4.0; 48]),
        None,
    )
    .unwrap();
    assert_eq!(rendered.pixels[3 * 8 + 7], 1);
}

#[test]
fn outward_bound_overflow_masks_and_reports_the_whole_row() {
    let camera = view(8, 6, None);
    let body_poses = poses(&[(4_000_000, [f64::MAX, 0.0, 4.0])], 20);
    let rendered = render_hulls(
        &camera,
        8,
        6,
        &[hull([0.5, 0.5, 0.5], 0.0)],
        &body_poses,
        None,
        None,
    )
    .unwrap();
    assert!(rendered.pixels.iter().all(|pixel| *pixel == 1));
    assert_eq!(rendered.uncovered_rows.len(), 6);
    assert!(
        rendered
            .uncovered_rows
            .iter()
            .all(|r| r.reason == UncoveredReason::NonFiniteBounds)
    );
}

#[test]
fn rotated_slender_box_uses_its_body_for_depth_occlusion() {
    let camera = view(8, 6, None);
    let body_poses = poses(&[(4_000_000, [0.0, 0.0, 4.0])], 20);
    let part = HullPart::new(
        "slender",
        Primitive::Box(BoxShape::new([0.1, 0.5, 2.0]).unwrap()),
        [0.0; 3],
        Rotation::from_axis_angle([0.0, 1.0, 0.0], std::f64::consts::FRAC_PI_4).unwrap(),
        GeometryProvenance::Assumed,
    )
    .unwrap();
    let slender = Hull::new(
        BODY,
        "slender",
        vec![part],
        InflationPolicy::new(0.0, 0.0, 1.0).unwrap(),
    )
    .unwrap();
    // The rotated box's z half-bound is sqrt(1/2)*(2.0+0.1)≈1.485 m,
    // so its AABB begins near z=2.515 m,
    // before this 3.3 m surface. At row 3, column 3 the exact body entry is
    // behind 3.3 m; AABB depth testing spuriously masks it.
    let depth = render_hulls(
        &camera,
        8,
        6,
        &[slender],
        &body_poses,
        Some(&vec![3.3; 48]),
        None,
    )
    .unwrap();
    assert_eq!(depth.pixels[3 * 8 + 3], 0);
    let front = render_hulls(
        &camera,
        8,
        6,
        &[hull([0.8, 0.8, 0.2], 0.0)],
        &body_poses,
        Some(&vec![4.2; 48]),
        None,
    )
    .unwrap();
    assert_eq!(front.pixels[3 * 8 + 3], 1);
}

#[test]
fn rotated_slender_box_centre_ray_is_masked() {
    let camera = view(8, 6, None);
    let body_poses = poses(&[(4_000_000, [0.0, 0.0, 4.0])], 20);
    let part = HullPart::new(
        "grazing slender box",
        Primitive::Box(BoxShape::new([0.08, 0.35, 1.7]).unwrap()),
        [0.0; 3],
        Rotation::from_axis_angle([0.0, 1.0, 0.0], 0.713).unwrap(),
        GeometryProvenance::Assumed,
    )
    .unwrap();
    let hull = Hull::new(
        BODY,
        "grazing slender box",
        vec![part],
        InflationPolicy::new(0.0, 0.0, 1.0).unwrap(),
    )
    .unwrap();
    // This checks that the renderer's conservative prefilter admits a ray
    // through a rotated slender body before exact primitive testing.
    let rendered = render_hulls(&camera, 8, 6, &[hull], &body_poses, None, None).unwrap();
    assert_eq!(rendered.pixels[3 * 8 + 4], 1);
}

#[test]
fn rolling_rows_follow_their_own_pose_and_differ_from_one_instant() {
    // The hand-derived row spans below assume an exactly known camera, so
    // this test zeroes the fixture's camera pose covariance; camera
    // uncertainty may only add mask, which the end of the test checks.
    let uncertain_camera = rolling_view();
    let mut camera = uncertain_camera.clone();
    camera.uncertainty.pose_covariance = Covariance6::from_row_major([0.0; 36]).unwrap();
    let body_poses = moving_poses();
    let rover = hull([0.28, 10.0, 0.25], 0.0);
    let rendered = render_hulls(
        &camera,
        8,
        6,
        std::slice::from_ref(&rover),
        &body_poses,
        None,
        None,
    )
    .unwrap();
    // At the near face z=3.75 the half-width projects to .299 m. Pixel
    // centre x=.46875 (column 4) lies in rows 1–4 only for the six hand-placed
    // row poses; row 0 and row 5 lie just outside. A single x=.45 m pose hits
    // column 4 in every row, visibly shearing this result.
    for (row, expected) in [false, true, true, true, true, false]
        .into_iter()
        .enumerate()
    {
        let span: Vec<_> = rendered.pixels[row * 8..row * 8 + 8]
            .iter()
            .enumerate()
            .filter_map(|(col, p)| (*p != 0).then_some(col))
            .collect();
        assert_eq!(span, if expected { vec![4] } else { vec![] }, "row {row}");
    }
    assert!(rendered.uncovered_rows.is_empty());
    let uncertain = render_hulls(
        &uncertain_camera,
        8,
        6,
        std::slice::from_ref(&rover),
        &body_poses,
        None,
        None,
    )
    .unwrap();
    assert!(
        rendered
            .pixels
            .iter()
            .zip(&uncertain.pixels)
            .all(|(exact, widened)| *exact == 0 || *widened != 0)
    );
    // The fixture's 1 mm / 1 mrad camera σ reaches row 5's column-4 pixel,
    // which lies just outside the exact span.
    assert_ne!(uncertain.pixels[5 * 8 + 4], 0);
    let single_instant =
        render_hulls(&view(8, 6, None), 8, 6, &[rover], &body_poses, None, None).unwrap();
    for row in single_instant.pixels.chunks_exact(8) {
        assert_eq!(row.iter().filter(|p| **p != 0).count(), 1);
    }
}

#[test]
fn global_shutter_matches_the_single_stamp_render_and_is_deterministic() {
    let camera = view(8, 6, None);
    let body_poses = moving_poses();
    let rover = hull([0.28, 10.0, 0.25], 0.0);
    let first = render_hulls(
        &camera,
        8,
        6,
        std::slice::from_ref(&rover),
        &body_poses,
        None,
        None,
    )
    .unwrap();
    let second = render_hulls(&camera, 8, 6, &[rover], &body_poses, None, None).unwrap();
    assert_eq!(first, second);
    let expected: Vec<u8> = (0..48).map(|i| u8::from(i % 8 == 4)).collect();
    assert_eq!(first.pixels, expected);
}

#[test]
fn pose_sigma_inflation_grows_the_mask() {
    let camera = view(8, 6, None);
    let low_sigma = insert_samples_with_error(
        PoseBuffer::new().with_max_extrapolation(Duration::from_millis(20)),
        &[(4_000_000, [0.0, 0.0, 4.0])],
        0.001,
    );
    let high_sigma = insert_samples_with_error(
        PoseBuffer::new().with_max_extrapolation(Duration::from_millis(20)),
        &[(4_000_000, [0.0, 0.0, 4.0])],
        0.2,
    );
    let narrow = render_hulls(
        &camera,
        8,
        6,
        &[hull([0.10, 0.10, 0.10], 3.0)],
        &low_sigma,
        None,
        None,
    )
    .unwrap();
    let wide = render_hulls(
        &camera,
        8,
        6,
        &[hull([0.10, 0.10, 0.10], 3.0)],
        &high_sigma,
        None,
        None,
    )
    .unwrap();
    assert!(
        wide.pixels.iter().filter(|p| **p != 0).count()
            > narrow.pixels.iter().filter(|p| **p != 0).count()
    );
}

#[test]
fn failed_pose_coverage_masks_only_affected_rows_and_reports_them() {
    let camera = rolling_view();
    // Max interpolation span is 2 ms. The 2→5 ms dropout affects row times
    // 3.333 and 4.667 ms (rows 2 and 3), while surrounding rows resolve.
    let body_poses = insert_samples(
        PoseBuffer::new()
            .with_max_extrapolation(Duration::from_millis(2))
            .with_motion_envelope(
                PositiveFinite::new(120.0).unwrap(),
                PositiveFinite::new(1.0).unwrap(),
                PositiveFinite::new(1.0).unwrap(),
                PositiveFinite::new(1.0).unwrap(),
            ),
        &[
            (0, [0.0, 0.0, 4.0]),
            (1_000_000, [0.1, 0.0, 4.0]),
            (2_000_000, [0.2, 0.0, 4.0]),
            (5_000_000, [0.5, 0.0, 4.0]),
            (6_000_000, [0.6, 0.0, 4.0]),
            (7_000_000, [0.7, 0.0, 4.0]),
            (8_000_000, [0.8, 0.0, 4.0]),
        ],
    );
    let rendered = render_hulls(
        &camera,
        8,
        6,
        &[hull([0.25, 0.25, 0.25], 0.0)],
        &body_poses,
        None,
        None,
    )
    .unwrap();
    assert_eq!(
        rendered
            .uncovered_rows
            .iter()
            .map(|r| r.row)
            .collect::<Vec<_>>(),
        vec![2, 3]
    );
    for row in 0..6 {
        let values = &rendered.pixels[row * 8..row * 8 + 8];
        if row == 2 || row == 3 {
            assert!(values.iter().all(|p| *p == 1));
        } else {
            assert!(!values.iter().all(|p| *p == 1));
        }
    }
}

#[test]
fn mounted_camera_uses_a_fresh_pose_for_each_row() {
    let camera = rolling_view();
    let moving = moving_poses();
    let mount = SensorMount::new(
        SOURCE,
        BODY,
        Pose::<Sensor, Body>::from_parts(SOURCE, BODY, [0.5, 0.0, -2.0], Rotation::identity())
            .unwrap(),
        Covariance6::from_row_major([0.0; 36]).unwrap(),
        auga_core::CalibrationHash([1; 32]),
        auga_core::MountProvenance::Calibrated {
            tool: auga_core::BoundedText::new("test").unwrap(),
            tool_version: auga_core::BoundedText::new("0").unwrap(),
        },
    )
    .unwrap();
    let rover = hull([0.25, 0.25, 0.25], 0.0);
    let rendered = render_hulls(&camera, 8, 6, &[rover], &moving, None, Some(&mount)).unwrap();
    assert!(rendered.uncovered_rows.is_empty());
    // Camera and hull translate together. Relative centre is (-0.5,0,2);
    // box half-extents project to 1.14 px horizontally and vertically.
    // Pixel centres therefore intersect columns 2 and 3 in rows 2 and 3.
    for (r, row) in rendered.pixels.chunks_exact(8).enumerate() {
        let span = row
            .iter()
            .enumerate()
            .filter_map(|(c, p)| (*p != 0).then_some(c))
            .collect::<Vec<_>>();
        assert_eq!(
            span,
            if r == 2 || r == 3 { vec![2, 3] } else { vec![] },
            "row {r}"
        );
    }
    let world_fixed = render_hulls(
        &camera,
        8,
        6,
        &[hull([0.25, 0.25, 0.25], 0.0)],
        &moving,
        None,
        None,
    )
    .unwrap();
    assert_ne!(rendered.pixels, world_fixed.pixels);
}

#[test]
fn overflowing_aabb_slab_arithmetic_masks_the_pixel() {
    let camera = view(8, 6, None);
    // Box spans z in [1.5e308, 1.7e308] and x, y in ±1e308, all finite.
    // Pixel (row 3, column 7) has ray z ≈ 0.7493, so its z slab entry is
    // 1.5e308 / 0.7493 ≈ 2.0e308 > f64::MAX: the slab distance overflows
    // and the arithmetic can neither place the entry nor prove a miss, so
    // the pixel is masked. Before this fix the overflowed entry read as
    // "no hit" and, with no depth, the pixel stayed unmasked.
    let body_poses = poses(&[(4_000_000, [0.0, 0.0, 1.6e308])], 20);
    let wall = hull([1.0e308, 1.0e308, 1.0e307], 0.0);
    let rendered = render_hulls(&camera, 8, 6, &[wall], &body_poses, None, None).unwrap();
    assert!(
        rendered.uncovered_rows.is_empty(),
        "{:?}",
        rendered.uncovered_rows
    );
    assert_eq!(rendered.pixels[3 * 8 + 7], 1);
}

#[test]
fn every_failing_body_on_a_row_is_reported() {
    let camera = view(8, 6, None);
    let other = Hull::new(
        BodyId::new(8),
        "second primitive",
        vec![
            HullPart::new(
                "body",
                Primitive::Box(BoxShape::new([0.5; 3]).unwrap()),
                [0.0; 3],
                Rotation::identity(),
                GeometryProvenance::Assumed,
            )
            .unwrap(),
        ],
        InflationPolicy::new(0.0, 0.0, 1.0).unwrap(),
    )
    .unwrap();
    // No samples for either body: both placements fail on every row, and
    // each row reports both bodies in hull order.
    let empty = PoseBuffer::new();
    let rendered = render_hulls(
        &camera,
        8,
        6,
        &[hull([0.5; 3], 0.0), other],
        &empty,
        None,
        None,
    )
    .unwrap();
    assert!(rendered.pixels.iter().all(|pixel| *pixel == 1));
    let reported: Vec<_> = rendered
        .uncovered_rows
        .iter()
        .map(|r| (r.row, r.body))
        .collect();
    let expected: Vec<_> = (0..6)
        .flat_map(|row| [(row, Some(BODY)), (row, Some(BodyId::new(8)))])
        .collect();
    assert_eq!(reported, expected);
}

fn tangent_fixture(primitive: Primitive, cylinder: bool) -> (ResolvedView, Hull, PoseBuffer) {
    let shape = primitive_hull(primitive, 1.0);
    let initial = insert_samples_with_error(PoseBuffer::new(), &[(4_000_000, [0.0; 3])], 0.0);
    let placed = shape
        .place_at(&initial, Timestamp::from_nanos(4_000_000))
        .unwrap();
    let radius = match placed.parts()[0].primitive() {
        Primitive::Sphere(s) => s.radius(),
        Primitive::Cylinder(c) => c.radius(),
        _ => unreachable!(),
    };
    let mut camera = view(1, 1, None);
    camera.intrinsics = Some(
        Intrinsics::new(
            1,
            1,
            PositiveFinite::new(1.0).unwrap(),
            PositiveFinite::new(1.0).unwrap(),
            0.5,
            if cylinder { -0.5 } else { 0.5 },
        )
        .unwrap(),
    );
    // Deterministic search: z=i/1000 for i=1000..20000, first negative
    // discriminant. Sphere: r=1.000002, z=1.001, q=-2^-52.
    // Cylinder: r=1.0000032360679776, y=z=1.009, q=-2^-53.
    // x=radius gives a mathematically exact tangent for BOTH rays: sphere
    // d=(0,0,1); cylinder d=(0,1/sqrt(2),1/sqrt(2)), local tangent z=0.
    let center = if cylinder {
        [radius, 1.009, 1.009]
    } else {
        [radius, 0.0, 1.001]
    };
    let poses = insert_samples_with_error(PoseBuffer::new(), &[(4_000_000, center)], 0.0);
    (camera, shape, poses)
}

#[test]
fn near_tangent_sphere_with_valid_depth_is_masked() {
    let (camera, shape, poses) =
        tangent_fixture(Primitive::Sphere(SphereShape::new(1.0).unwrap()), false);
    let rendered = render_hulls(&camera, 1, 1, &[shape], &poses, Some(&[100.0]), None).unwrap();
    assert!(rendered.uncovered_rows.is_empty());
    assert_eq!(
        rendered.pixels,
        vec![1],
        "rounded sphere tangency must not become a miss"
    );
}

#[test]
fn near_tangent_cylinder_with_valid_depth_is_masked() {
    let (camera, shape, poses) = tangent_fixture(
        Primitive::Cylinder(CylinderShape::new(1.0, 2.0).unwrap()),
        true,
    );
    let rendered = render_hulls(&camera, 1, 1, &[shape], &poses, Some(&[100.0]), None).unwrap();
    assert!(rendered.uncovered_rows.is_empty());
    assert_eq!(
        rendered.pixels,
        vec![1],
        "rounded cylinder tangency must not become a miss"
    );
}

#[test]
fn clearly_missing_sphere_and_cylinder_inside_aabb_remain_unmasked() {
    // The axial ray x=y=0 crosses the square AABB of a radius ~1 part at
    // (0.9,0.9,4), but its radial distance sqrt(1.62)>1.00101 proves a miss.
    // The cylinder is axial; the sphere's 3D minimum has the same distance.
    let mut camera = view(1, 1, None);
    camera.intrinsics = Some(
        Intrinsics::new(
            1,
            1,
            PositiveFinite::new(1.0).unwrap(),
            PositiveFinite::new(1.0).unwrap(),
            0.5,
            0.5,
        )
        .unwrap(),
    );
    let poses = poses(&[(4_000_000, [0.9, 0.9, 4.0])], 20);
    for primitive in [
        Primitive::Sphere(SphereShape::new(1.0).unwrap()),
        Primitive::Cylinder(CylinderShape::new(1.0, 2.0).unwrap()),
    ] {
        let shape = primitive_hull(primitive, 1.0);
        let no_depth = render_hulls(
            &camera,
            1,
            1,
            std::slice::from_ref(&shape),
            &poses,
            None,
            None,
        )
        .unwrap();
        assert_eq!(no_depth.pixels, vec![1], "control must cross the AABB");
        let depth = render_hulls(&camera, 1, 1, &[shape], &poses, Some(&[100.0]), None).unwrap();
        assert_eq!(
            depth.pixels,
            vec![0],
            "robust primitive miss must survive an AABB hit"
        );
    }
}

// Camera body and hull body are independent so hull-pose inflation cannot
// accidentally satisfy a regression intended for camera uncertainty.
const CAMERA_BODY: BodyId = BodyId::new(12);

fn camera_uncertainty_fixture() -> (ResolvedView, PoseBuffer) {
    let mut camera = view(8, 6, None);
    camera.uncertainty.pose_covariance = Covariance6::from_row_major([0.0; 36]).unwrap();
    let mut buffer =
        insert_samples_with_error(PoseBuffer::new(), &[(4_000_000, [0.0, 0.0, 2.0])], 0.0);
    buffer
        .ingest(RigidBodySample {
            body: CAMERA_BODY,
            stamp: camera.stamp,
            pose: Pose::<Body, World>::identity(CAMERA_BODY, ()),
            mean_marker_error: 0.0,
        })
        .unwrap();
    (camera, buffer)
}

fn uncertain_mount(translation_sigma: f64, rotation_sigma: f64) -> SensorMount {
    let mut covariance = [0.0; 36];
    covariance[0] = translation_sigma * translation_sigma;
    covariance[28] = rotation_sigma * rotation_sigma;
    SensorMount::new(
        SOURCE,
        CAMERA_BODY,
        Pose::<Sensor, Body>::identity(SOURCE, CAMERA_BODY),
        Covariance6::from_row_major(covariance).unwrap(),
        auga_core::CalibrationHash([1; 32]),
        auga_core::MountProvenance::Calibrated {
            tool: auga_core::BoundedText::new("test").unwrap(),
            tool_version: auga_core::BoundedText::new("0").unwrap(),
        },
    )
    .unwrap()
}

fn assert_camera_uncertainty_adds_mask(mounted: bool, translation_sigma: f64, rotation_sigma: f64) {
    let (mut camera, buffer) = camera_uncertainty_fixture();
    let exact_mount = uncertain_mount(0.0, 0.0);
    let uncertain_mount = uncertain_mount(translation_sigma, rotation_sigma);
    // Column 5, row 3: x/z=0.375, y/z=0.125. At z=1.75 the
    // uninflated box is missed by >0.4 m in x. k=3 gives 0.6 m for
    // translation, or >0.54 m for rotation (r_max >=2.25 m).
    let rover = hull([0.25; 3], 3.0);
    for depth in [None, Some(vec![3.0; 48]), Some(vec![1.6; 48])] {
        let control = render_hulls(
            &camera,
            8,
            6,
            std::slice::from_ref(&rover),
            &buffer,
            depth.as_deref(),
            mounted.then_some(&exact_mount),
        )
        .unwrap();
        assert_eq!(control.pixels[3 * 8 + 5], 0);
        let mut uncertain_camera = camera.clone();
        uncertain_camera.uncertainty.calibration_covariance = uncertain_mount.covariance;
        let inflated = render_hulls(
            &uncertain_camera,
            8,
            6,
            std::slice::from_ref(&rover),
            &buffer,
            depth.as_deref(),
            mounted.then_some(&uncertain_mount),
        )
        .unwrap();
        assert!(inflated.uncovered_rows.is_empty());
        assert_eq!(inflated.pixels[3 * 8 + 5], 1, "depth {depth:?}");
        assert!(
            control
                .pixels
                .iter()
                .zip(&inflated.pixels)
                .all(|(a, b)| a <= b)
        );
    }
    // The unmounted path must also consume pose covariance, independently
    // of calibration covariance.
    if !mounted {
        camera.uncertainty.pose_covariance = uncertain_mount.covariance;
        let inflated = render_hulls(&camera, 8, 6, &[rover], &buffer, None, None).unwrap();
        assert_eq!(inflated.pixels[3 * 8 + 5], 1);
    }
}

#[test]
fn mounted_camera_rotation_uncertainty_adds_mask() {
    assert_camera_uncertainty_adds_mask(true, 0.0, 0.08);
}

#[test]
fn mounted_camera_translation_uncertainty_adds_mask() {
    assert_camera_uncertainty_adds_mask(true, 0.2, 0.0);
}

#[test]
fn unmounted_camera_view_uncertainty_adds_mask() {
    assert_camera_uncertainty_adds_mask(false, 0.0, 0.08);
    assert_camera_uncertainty_adds_mask(false, 0.2, 0.0);
}

#[test]
fn zero_camera_uncertainty_preserves_mounted_mask() {
    let (mut camera, buffer) = camera_uncertainty_fixture();
    let mut mount = uncertain_mount(0.0, 0.0);
    camera.view =
        Pose::<Sensor, World>::from_parts(SOURCE, (), [0.5, 0.0, 0.0], Rotation::identity())
            .unwrap();
    mount.body_from_sensor = Pose::<Sensor, Body>::from_parts(
        SOURCE,
        CAMERA_BODY,
        [0.5, 0.0, 0.0],
        Rotation::identity(),
    )
    .unwrap();
    // PoseBuffer enforces positive sigma floors, so a mounted pose cannot
    // carry literal zero. The claimed-exact unmounted view has the same
    // nominal pose; relative centre (-0.5,0,2) reproduces the literal mask
    // in mounted_camera_uses_a_fresh_pose_for_each_row, including its offset.
    let expected: Vec<_> = (0..6)
        .flat_map(|row| {
            (0..8).map(move |col| u8::from((row == 2 || row == 3) && (col == 2 || col == 3)))
        })
        .collect();
    for depth in [None, Some(vec![3.0; 48])] {
        for mount in [None, Some(&mount)] {
            let rendered = render_hulls(
                &camera,
                8,
                6,
                &[hull([0.25; 3], 1.0)],
                &buffer,
                depth.as_deref(),
                mount,
            )
            .unwrap();
            assert!(rendered.uncovered_rows.is_empty());
            assert_eq!(rendered.pixels, expected);
        }
    }
}

#[test]
fn camera_uncertainty_uses_each_hulls_sigma_multiplier() {
    let (camera, buffer) = camera_uncertainty_fixture();
    let mount = uncertain_mount(0.2, 0.0);
    for (k, expected) in [(1.0, 0), (3.0, 1)] {
        let rendered = render_hulls(
            &camera,
            8,
            6,
            &[hull([0.25; 3], k)],
            &buffer,
            None,
            Some(&mount),
        )
        .unwrap();
        assert!(rendered.uncovered_rows.is_empty());
        assert_eq!(rendered.pixels[3 * 8 + 5], expected, "k={k}");
    }
}

#[test]
fn camera_uncertainty_inflates_every_exact_primitive_before_depth_test() {
    let (camera, buffer) = camera_uncertainty_fixture();
    let mount = uncertain_mount(0.2, 0.0);
    for primitive in [
        Primitive::Box(BoxShape::new([0.25; 3]).unwrap()),
        Primitive::Sphere(SphereShape::new(0.25).unwrap()),
        Primitive::Cylinder(CylinderShape::new(0.25, 0.25).unwrap()),
        Primitive::Capsule(CapsuleShape::new(0.25, 0.25).unwrap()),
    ] {
        let shape = primitive_hull(primitive, 3.0);
        let rendered = render_hulls(
            &camera,
            8,
            6,
            &[shape],
            &buffer,
            Some(&[1.6; 48]),
            Some(&mount),
        )
        .unwrap();
        assert!(rendered.uncovered_rows.is_empty());
        assert_eq!(rendered.pixels[3 * 8 + 5], 1, "{primitive:?}");
    }
}

#[test]
fn unbounded_camera_inflation_masks_and_reports_each_row() {
    let (mut camera, buffer) = camera_uncertainty_fixture();
    let mut covariance = [0.0; 36];
    covariance[0] = f64::MAX;
    camera.uncertainty.pose_covariance = Covariance6::from_row_major(covariance).unwrap();
    let rendered = render_hulls(
        &camera,
        8,
        6,
        &[hull([0.25; 3], 1e155)],
        &buffer,
        None,
        None,
    )
    .unwrap();
    assert_eq!(rendered.pixels, vec![1; 48]);
    assert_eq!(rendered.uncovered_rows.len(), 6);
    for (row, report) in rendered.uncovered_rows.iter().enumerate() {
        assert_eq!(report.row as usize, row);
        assert_eq!(report.reason, UncoveredReason::NonFiniteBounds);
        assert_eq!(report.body, None);
    }
}
