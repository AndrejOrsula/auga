//! Ground truth is closed-form throughout — an accelerating, yawing body
//! whose exact pose at any instant is known — so every claim about
//! "the hull contains the true body" is checked against arithmetic rather
//! than against the implementation's own output.
//!
//! Rotational residuals use `2·atan2(|v|, |w|)` on the normalised relative
//! quaternion, never `2·acos|⟨q, q'⟩|`: the naive form loses all precision
//! exactly in the small-angle regime these tests live in.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "tests may panic on violated preconditions"
)]

use auga_core::hull::{
    BoxShape, CapsuleShape, CylinderShape, GeometryProvenance, Hull, HullError, HullPart,
    InflationPolicy, PlacedHull, PlacedPart, Primitive, SphereShape,
};
use auga_core::{
    Body, BodyId, Pose, PoseBuffer, PoseError, PoseSample, PoseSource, PositiveFinite,
    RigidBodySample, Rotation, Timestamp, World,
};

const BODY: u32 = 7;
const OTHER_BODY: u32 = 8;

/// Sample spacing of the synthetic tracker, seconds (100 Hz).
const H: f64 = 0.01;

/// Declared motion envelope for a synthetic body, all four limits.
///
/// **Justification, since under-declaring is out of contract.** The tracking
/// volume is a room: `5 m/s` (18 km/h) is far above anything a segmented synthetic composite
/// reaches indoors, and `5 rad/s` is a spin of 0.8 revolutions per second —
/// a synthetic composite pirouetting on the spot. `5 m/s²` is half a *g* through a rubber
/// contact patch on a smooth floor, and `5 rad/s²` reaches the declared yaw
/// rate in one second. The stock `(20, 20, 20, 20)` would be honest too (σ is
/// monotone in the declaration) but four times looser than the machine can be.
/// Every synthetic trajectory below stays strictly inside these numbers, and
/// the buffer refuses any bracket that contradicts them.
const MAX_SPEED: f64 = 5.0;
const MAX_ANGULAR_RATE: f64 = 5.0;
const MAX_ACCELERATION: f64 = 5.0;
const MAX_ANGULAR_ACCELERATION: f64 = 5.0;

/// True longitudinal acceleration of the synthetic trajectory, m/s².
const TRUE_ACCEL: f64 = 2.0;
/// True initial yaw rate of the synthetic trajectory, rad/s.
const TRUE_YAW_RATE: f64 = 1.0;
/// True yaw acceleration of the synthetic trajectory, rad/s². Non-zero on
/// purpose: with a constant yaw rate the SLERP would be *exact*, and the
/// rotational half of every claim below would be vacuous.
const TRUE_YAW_ACCEL: f64 = 1.0;
/// Mean marker residual the synthetic tracker reports, metres. Non-zero on
/// purpose: the σ the buffer reports then carries a measurement term, which
/// is the realistic case (and the synthetic mocap path cannot produce it —
/// `natnet::PlannedBody::tracked` hard-codes `0.0`).
const MARKER_ERROR_M: f64 = 5.0e-4;

fn body() -> BodyId {
    BodyId::new(BODY)
}

fn pf(v: f64) -> PositiveFinite<f64> {
    PositiveFinite::new(v).expect("positive finite")
}

fn t_at(seconds: f64) -> Timestamp {
    Timestamp::from_nanos((seconds * 1.0e9).round() as i64)
}

/// The closed-form true pose of the synthetic body at `t` seconds:
/// `x = ½·a·t²` along +x, yaw `ω·t + ½·β·t²` about +z.
///
/// Stays strictly inside the declared envelope over the 2 s the tests use:
/// peak speed `a·2 = 4 m/s < 5`, peak yaw rate `ω + β·2 = 3 rad/s < 5`,
/// `|p̈| = 2 m/s² < 5`, `|ω̇| = 1 rad/s² < 5`.
fn true_pose(t: f64) -> ([f64; 3], Rotation) {
    let yaw = TRUE_YAW_RATE * t + 0.5 * TRUE_YAW_ACCEL * t * t;
    (
        [0.5 * TRUE_ACCEL * t * t, 0.0, 0.0],
        Rotation::from_axis_angle([0.0, 0.0, 1.0], yaw).unwrap(),
    )
}

/// A pose buffer fed `count` samples of the synthetic trajectory at 100 Hz,
/// with the declared synthetic-body envelope.
fn synthetic_buffer(marker_error: f64) -> PoseBuffer {
    let mut buffer = PoseBuffer::new().with_motion_envelope(
        pf(MAX_SPEED),
        pf(MAX_ANGULAR_RATE),
        pf(MAX_ACCELERATION),
        pf(MAX_ANGULAR_ACCELERATION),
    );
    for i in 0..=200 {
        let t = f64::from(i) * H;
        let (translation, rotation) = true_pose(t);
        buffer
            .ingest(RigidBodySample {
                body: body(),
                stamp: t_at(t),
                pose: Pose::<Body, World>::from_parts(body(), (), translation, rotation)
                    .expect("finite pose"),
                mean_marker_error: marker_error,
            })
            .expect("valid pose sample");
    }
    buffer
}

/// A single-box hull centred on the body origin: 0.30 × 0.20 × 0.10 m
/// half-extents, so its eight corners are hand-checkable.
fn box_hull(margin: f64, hull_error: f64, k_sigma: f64) -> Hull {
    Hull::new(
        body(),
        "box",
        vec![
            HullPart::new(
                "box",
                Primitive::Box(BoxShape::new([0.30, 0.20, 0.10]).unwrap()),
                [0.0; 3],
                Rotation::identity(),
                GeometryProvenance::Assumed,
            )
            .unwrap(),
        ],
        InflationPolicy::new(margin, hull_error, k_sigma).unwrap(),
    )
    .unwrap()
}

/// The eight corners of `box_hull`, in the body frame.
fn box_corners() -> Vec<[f64; 3]> {
    let mut out = Vec::new();
    for sx in [-1.0, 1.0] {
        for sy in [-1.0, 1.0] {
            for sz in [-1.0, 1.0] {
                out.push([sx * 0.30, sy * 0.20, sz * 0.10]);
            }
        }
    }
    out
}

/// The shortest rotation angle between two rotations, radians, via
/// `2·atan2(|v|, |w|)` on the relative quaternion.
fn rot_angle_between(a: &Rotation, b: &Rotation) -> f64 {
    // a⁻¹ ∘ b, read left-to-right: apply b, then a⁻¹.
    let rel = b.then(&a.inverse());
    let [w, x, y, z] = rel.quaternion();
    let v = (x * x + y * y + z * z).sqrt();
    2.0 * v.atan2(w.abs())
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(v: [f64; 3], s: f64) -> [f64; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

/// A deterministic quasi-uniform set of unit directions — closed form, no RNG
/// on any path. `(n_theta + 1) · n_phi` of them.
///
/// **They are probe directions, not distinct ones.** Both poles are emitted
/// `n_phi` times over (`sin θ = 0` collapses the whole ring onto `±z`), so the
/// number of *distinct* directions is `(n_theta − 1) · n_phi + 2`. Any count
/// quoted from a loop over this set is a probe count.
fn unit_directions(n_theta: i32, n_phi: i32) -> Vec<[f64; 3]> {
    let mut out = Vec::new();
    for i in 0..=n_theta {
        let theta = core::f64::consts::PI * f64::from(i) / f64::from(n_theta);
        for j in 0..n_phi {
            let phi = core::f64::consts::TAU * f64::from(j) / f64::from(n_phi);
            out.push([
                theta.sin() * phi.cos(),
                theta.sin() * phi.sin(),
                theta.cos(),
            ]);
        }
    }
    out
}

/// `+1.0` for a non-negative argument, `-1.0` otherwise (never `0.0`, so a
/// support point is always taken on a face rather than at the centre).
fn sign_of(x: f64) -> f64 {
    if x < 0.0 { -1.0 } else { 1.0 }
}

/// The point of `prim` (in the primitive's own frame) that lies **farthest
/// along `dir`** — the arg-max of the support function.
///
/// This is deliberately a *different* derivation from
/// [`Primitive::extent_along`], which returns the arg-max's *value*: this one
/// names the point, that one names the number. Comparing them checks the
/// support function against an independent oracle rather than against itself,
/// and every point it returns is on the primitive's boundary, which is exactly
/// where an axis-aligned bound is tight.
fn support_point(prim: &Primitive, dir: [f64; 3]) -> [f64; 3] {
    let n = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    assert!(n > 0.0, "a support direction must be non-zero");
    let u = scale(dir, 1.0 / n);
    match prim {
        Primitive::Box(b) => {
            let [hx, hy, hz] = b.half_extents();
            [sign_of(u[0]) * hx, sign_of(u[1]) * hy, sign_of(u[2]) * hz]
        }
        Primitive::Cylinder(c) => {
            let radial = (u[0] * u[0] + u[1] * u[1]).sqrt();
            // On the axis any rim point is equally extreme; pick +x.
            let (ex, ey) = if radial > 0.0 {
                (u[0] / radial, u[1] / radial)
            } else {
                (1.0, 0.0)
            };
            [
                ex * c.radius(),
                ey * c.radius(),
                sign_of(u[2]) * c.half_height(),
            ]
        }
        Primitive::Capsule(c) => [
            u[0] * c.radius(),
            u[1] * c.radius(),
            u[2] * c.radius() + sign_of(u[2]) * c.half_height(),
        ],
        Primitive::Sphere(s) => scale(u, s.radius()),
        other => unreachable!("expected exactly four primitives, got {other:?}"),
    }
}

fn every_primitive() -> [Primitive; 4] {
    [
        Primitive::Box(BoxShape::new([0.30, 0.20, 0.10]).unwrap()),
        Primitive::Cylinder(CylinderShape::new(0.20, 0.05).unwrap()),
        Primitive::Capsule(CapsuleShape::new(0.05, 0.20).unwrap()),
        Primitive::Sphere(SphereShape::new(0.10).unwrap()),
    ]
}

/// Three non-identity part→body rotations. Identity is deliberately absent:
/// it is the one value that cannot separate `R_body ∘ R_part` from
/// `R_part ∘ R_body`.
fn non_identity_part_rotations() -> [Rotation; 3] {
    let half_pi = core::f64::consts::FRAC_PI_2;
    [
        Rotation::from_axis_angle([1.0, 0.0, 0.0], half_pi).unwrap(),
        Rotation::from_axis_angle([0.0, 1.0, 0.0], 1.9).unwrap(),
        Rotation::from_axis_angle([0.3, 0.5, 0.81], 2.4).unwrap(),
    ]
}

/// A one-part hull, for the probes below.
fn one_part_hull(
    primitive: Primitive,
    offset_translation: [f64; 3],
    offset_rotation: Rotation,
    policy: InflationPolicy,
) -> Hull {
    Hull::new(
        body(),
        "probe",
        vec![
            HullPart::new(
                "part",
                primitive,
                offset_translation,
                offset_rotation,
                GeometryProvenance::Assumed,
            )
            .unwrap(),
        ],
        policy,
    )
    .unwrap()
}

// --- Deterministic synthetic composite fixture ------------------------------

const BASE_HALF_EXTENTS: [f64; 3] = [0.14, 0.11, 0.07];
const BASE_OFFSET: [f64; 3] = [0.0, 0.0, 0.50];
const SEGMENT_RADIUS_M: f64 = 0.11;
const SEGMENT_HALF_HEIGHT_M: f64 = 0.07;
const SEGMENT_ARM_M: f64 = 0.17;
const COMPOSITE_LABELS: [&str; 5] = ["base", "segment_a", "segment_b", "segment_c", "segment_d"];

fn synthetic_composite_hull() -> Hull {
    let mut parts = vec![
        HullPart::new(
            COMPOSITE_LABELS[0],
            Primitive::Box(BoxShape::new(BASE_HALF_EXTENTS).unwrap()),
            BASE_OFFSET,
            Rotation::identity(),
            GeometryProvenance::Assumed,
        )
        .unwrap(),
    ];
    let corners = [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)];
    for (label, (sx, sy)) in COMPOSITE_LABELS[1..].iter().zip(corners) {
        parts.push(
            HullPart::new(
                *label,
                Primitive::Cylinder(
                    CylinderShape::new(SEGMENT_RADIUS_M, SEGMENT_HALF_HEIGHT_M).unwrap(),
                ),
                [sx * SEGMENT_ARM_M, sy * SEGMENT_ARM_M, 0.0],
                Rotation::identity(),
                GeometryProvenance::Assumed,
            )
            .unwrap(),
        );
    }
    Hull::new(
        body(),
        "synthetic_composite",
        parts,
        InflationPolicy::new(0.02, 0.05, 3.0).unwrap(),
    )
    .unwrap()
}

const UNSORTED_LABELS: [&str; 3] = ["mast", "center_box", "offset_cylinder"];

fn unsorted_hull() -> Hull {
    let parts = vec![
        HullPart::new(
            UNSORTED_LABELS[0],
            Primitive::Capsule(CapsuleShape::new(0.03, 0.10).unwrap()),
            [0.0, 0.0, 0.25],
            Rotation::identity(),
            GeometryProvenance::Assumed,
        )
        .unwrap(),
        HullPart::new(
            UNSORTED_LABELS[1],
            Primitive::Box(BoxShape::new([0.30, 0.20, 0.10]).unwrap()),
            [0.0, 0.0, 0.15],
            Rotation::identity(),
            GeometryProvenance::Assumed,
        )
        .unwrap(),
        HullPart::new(
            UNSORTED_LABELS[2],
            Primitive::Cylinder(CylinderShape::new(0.08, 0.05).unwrap()),
            [0.25, 0.0, 0.0],
            Rotation::identity(),
            GeometryProvenance::Assumed,
        )
        .unwrap(),
    ];
    Hull::new(
        body(),
        "synthetic_unsorted",
        parts,
        InflationPolicy::new(0.02, 0.05, 3.0).unwrap(),
    )
    .unwrap()
}

/// The index of the largest element of `values`, and the index of the
/// smallest — derived from the numbers rather than assumed from the order.
fn argmax_argmin(values: &[f64]) -> (usize, usize) {
    let by_value = |i: &usize, j: &usize| values[*i].total_cmp(&values[*j]);
    (
        (0..values.len()).max_by(by_value).expect("non-empty"),
        (0..values.len()).min_by(by_value).expect("non-empty"),
    )
}

// --- Primitives -------------------------------------------------------------

#[test]
fn primitive_containment_is_exact_on_every_shape() {
    let b = Primitive::Box(BoxShape::new([0.3, 0.2, 0.1]).unwrap());
    assert!(
        b.contains_local([0.3, 0.2, 0.1]),
        "closed box: corner inside"
    );
    assert!(!b.contains_local([0.3 + 1e-12, 0.0, 0.0]));
    assert!((b.circumradius() - (0.09_f64 + 0.04 + 0.01).sqrt()).abs() < 1e-15);

    let c = Primitive::Cylinder(CylinderShape::new(0.08, 0.04).unwrap());
    assert!(c.contains_local([0.08, 0.0, 0.04]), "rim of the end cap");
    assert!(!c.contains_local([0.08, 0.0, 0.0401]));
    assert!(!c.contains_local([0.06, 0.06, 0.0]), "0.0849 > 0.08");
    assert!((c.circumradius() - (0.08_f64.powi(2) + 0.04_f64.powi(2)).sqrt()).abs() < 1e-15);

    let k = Primitive::Capsule(CapsuleShape::new(0.05, 0.20).unwrap());
    assert!(k.contains_local([0.0, 0.0, 0.25]), "pole of the end cap");
    assert!(!k.contains_local([0.0, 0.0, 0.2501]));
    assert!(k.contains_local([0.05, 0.0, 0.0]));
    assert!((k.circumradius() - 0.25).abs() < 1e-15);

    let s = Primitive::Sphere(SphereShape::new(0.10).unwrap());
    assert!(s.contains_local([0.0, 0.0, 0.10]));
    assert!(!s.contains_local([0.06, 0.06, 0.06]), "0.1039 > 0.1");
    assert!((s.circumradius() - 0.10).abs() < 1e-15);

    // A non-finite coordinate is never inside anything.
    for p in [b, c, k, s] {
        assert!(!p.contains_local([f64::NAN, 0.0, 0.0]));
        assert!(!p.contains_local([f64::INFINITY, 0.0, 0.0]));
    }
}

#[test]
fn dimensions_are_validated_not_clamped() {
    assert!(matches!(
        BoxShape::new([0.1, -0.2, 0.1]),
        Err(HullError::InvalidDimension { .. })
    ));
    assert!(matches!(
        CylinderShape::new(f64::NAN, 0.1),
        Err(HullError::InvalidDimension { .. })
    ));
    assert!(matches!(
        SphereShape::new(f64::INFINITY),
        Err(HullError::InvalidDimension { .. })
    ));
    // Zero is legal — a zero-radius capsule is a segment, and inflation gives
    // it volume.
    assert!(CapsuleShape::new(0.0, 0.1).is_ok());
}

/// **Over-approximation, demonstrated.** Inflating by `m` must yield a solid
/// containing the Minkowski sum of the original with a ball of radius `m`:
/// every point within `m` of a point of the original is inside the inflated
/// shape. Sampled densely on the boundary, where the claim is tight.
#[test]
fn inflation_contains_the_minkowski_sum() {
    let m = 0.037;
    let shapes = [
        Primitive::Box(BoxShape::new([0.30, 0.20, 0.10]).unwrap()),
        Primitive::Cylinder(CylinderShape::new(0.105, 0.085).unwrap()),
        Primitive::Capsule(CapsuleShape::new(0.05, 0.20).unwrap()),
        Primitive::Sphere(SphereShape::new(0.10).unwrap()),
    ];
    // A deterministic quasi-uniform set of directions (no RNG on any path).
    let mut directions = Vec::new();
    for i in 0..17 {
        for j in 0..33 {
            let theta = core::f64::consts::PI * f64::from(i) / 16.0;
            let phi = core::f64::consts::TAU * f64::from(j) / 32.0;
            directions.push([
                theta.sin() * phi.cos(),
                theta.sin() * phi.sin(),
                theta.cos(),
            ]);
        }
    }

    for shape in shapes {
        let grown = shape.inflated(m).unwrap();
        let mut any_outside_original = false;
        for base in &directions {
            // A boundary-ish point of the original: walk out along the
            // direction until it leaves.
            let mut r = 0.0;
            while shape.contains_local([base[0] * r, base[1] * r, base[2] * r]) && r < 2.0 {
                r += 1.0e-4;
            }
            let surface = [
                base[0] * (r - 1.0e-4),
                base[1] * (r - 1.0e-4),
                base[2] * (r - 1.0e-4),
            ];
            for offset in &directions {
                // Every point within `m` of a point of the original.
                let p = [
                    surface[0] + offset[0] * m,
                    surface[1] + offset[1] * m,
                    surface[2] + offset[2] * m,
                ];
                assert!(
                    grown.contains_local(p),
                    "{shape:?} inflated by {m} must contain {p:?}"
                );
                if !shape.contains_local(p) {
                    any_outside_original = true;
                }
            }
        }
        // Non-vacuity: the test would pass trivially if every probe were
        // already inside the *uninflated* shape.
        assert!(
            any_outside_original,
            "{shape:?}: probes never left the original"
        );
    }
}

// --- The hull follows its body ---

#[test]
fn hull_follows_its_body_through_the_volume() {
    let buffer = synthetic_buffer(MARKER_ERROR_M);
    let hull = box_hull(0.02, 0.05, 3.0);

    let mut previous_center: Option<[f64; 3]> = None;
    for step in 0..=20 {
        let t = f64::from(step) * 0.1;
        let placed = hull.place_at(&buffer, t_at(t)).unwrap();
        let (expected_translation, expected_rotation) = true_pose(t);

        // The part origin sits exactly on the tracked body origin: it moved
        // with the body, and it is where the body is.
        let center = placed.parts()[0].center();
        assert!(
            dist(center, expected_translation) < 1.0e-9,
            "t={t}: hull centre {center:?} vs body {expected_translation:?}"
        );
        // …and it turned with the body.
        assert!(rot_angle_between(&placed.parts()[0].rotation(), &expected_rotation) < 1.0e-9);

        // Every body-fixed corner is inside the placed hull.
        let world_from_body =
            Pose::<Body, World>::from_parts(body(), (), expected_translation, expected_rotation)
                .expect("finite pose");
        for corner in box_corners() {
            assert!(placed.contains(world_from_body.transform_point(corner)));
        }

        if let Some(previous) = previous_center {
            assert!(
                dist(previous, center) > 0.0,
                "t={t}: the hull did not move at all"
            );
        }
        previous_center = Some(center);
    }

    // Total displacement over 2 s of the closed-form trajectory: ½·2·2² = 4 m.
    let first = hull.place_at(&buffer, t_at(0.0)).unwrap().parts()[0].center();
    let last = hull.place_at(&buffer, t_at(2.0)).unwrap().parts()[0].center();
    assert!((dist(first, last) - 4.0).abs() < 1.0e-9);
}

#[test]
fn a_rigidly_offset_part_orbits_the_body() {
    // A part 0.5 m ahead of the body origin: after a quarter turn about +z it
    // must be 0.5 m to the body's left, not still ahead of it.
    let hull = Hull::new(
        body(),
        "offset",
        vec![
            HullPart::new(
                "nose",
                Primitive::Sphere(SphereShape::new(0.05).unwrap()),
                [0.5, 0.0, 0.0],
                Rotation::identity(),
                GeometryProvenance::Assumed,
            )
            .unwrap(),
        ],
        InflationPolicy::new(0.0, 0.0, 1.0).unwrap(),
    )
    .unwrap();

    let quarter = Rotation::from_axis_angle([0.0, 0.0, 1.0], core::f64::consts::FRAC_PI_2).unwrap();
    let sample = PoseSample {
        pose: Pose::<Body, World>::from_parts(body(), (), [1.0, 2.0, 0.0], quarter)
            .expect("finite pose"),
        sigma_t: pf(1.0e-9),
        sigma_r: pf(1.0e-9),
        interpolated: false,
    };
    let placed = hull.place_with(&sample).unwrap();
    assert!(dist(placed.parts()[0].center(), [1.0, 2.5, 0.0]) < 1.0e-12);
}

#[test]
fn placement_refuses_a_finite_pose_and_offset_whose_center_overflows() {
    let hull = one_part_hull(
        Primitive::Sphere(SphereShape::new(0.05).unwrap()),
        [1.0e308, 0.0, 0.0],
        Rotation::identity(),
        InflationPolicy::new(0.0, 0.0, 1.0).unwrap(),
    );
    let sample = PoseSample {
        pose: Pose::<Body, World>::from_parts(
            body(),
            (),
            [1.0e308, 0.0, 0.0],
            Rotation::identity(),
        )
        .expect("finite pose components"),
        sigma_t: pf(1.0e-9),
        sigma_r: pf(1.0e-9),
        interpolated: false,
    };

    let error = hull.place_with(&sample).unwrap_err();
    assert!(error.to_string().contains("center"), "{error}");
}

/// **Rigid attachment has a rotational half, and this is it.**
///
/// Every other placement test in this file, and every offset in
/// `SYNTHETIC_EXAMPLE_TOML`, uses `Rotation::identity()` for the part offset —
/// the one value that cannot distinguish `R_body ∘ R_part` from
/// `R_part ∘ R_body`. Configuration exposes ZYX Euler angles precisely so a
/// part *can* be rotated in its body, so the composition order is pinned here.
///
/// The witness is the smallest one that separates the two orders: a rod along
/// its own +Z, rolled +90° about the **body's** X, on a body yawed +90° about
/// **world** Z. Part→body sends +Z to −Y; the body's yaw then sends −Y to +X,
/// so the rod lies along world **+X**. Composing the other way round leaves it
/// along world **−Y** — a part following its body with a 90°-wrong
/// orientation.
#[test]
fn a_rotated_part_composes_part_to_body_before_body_to_world() {
    let half_pi = core::f64::consts::FRAC_PI_2;
    let roll_about_body_x = Rotation::from_axis_angle([1.0, 0.0, 0.0], half_pi).unwrap();
    let yaw_about_world_z = Rotation::from_axis_angle([0.0, 0.0, 1.0], half_pi).unwrap();

    let hull = one_part_hull(
        Primitive::Cylinder(CylinderShape::new(0.02, 0.30).unwrap()),
        [0.0; 3],
        roll_about_body_x,
        InflationPolicy::new(0.0, 0.0, InflationPolicy::MIN_K_SIGMA).unwrap(),
    );
    let sample = PoseSample {
        pose: Pose::<Body, World>::from_parts(body(), (), [1.0, 2.0, 0.5], yaw_about_world_z)
            .expect("finite pose"),
        sigma_t: pf(1.0e-9),
        sigma_r: pf(1.0e-9),
        interpolated: false,
    };
    let placed = hull.place_with(&sample).unwrap();
    let part = &placed.parts()[0];

    // The rod's own axis, expressed in the world.
    let axis = part.rotation().rotate_vector([0.0, 0.0, 1.0]);
    assert!(
        dist(axis, [1.0, 0.0, 0.0]) < 1.0e-12,
        "rod axis is {axis:?}; the correct composition gives +X, the swapped one -Y"
    );

    // …and the same fact through `contains`, so the claim does not rest on an
    // accessor: 0.25 m along the rod (+X) is inside; 0.25 m along -Y, where
    // the swapped composition would have put the rod, is 0.25 m off the axis
    // of a 0.02 m rod and therefore outside.
    let center = part.center();
    assert!(
        placed.contains(add(center, [0.25, 0.0, 0.0])),
        "the rod does not extend along +X"
    );
    assert!(
        !placed.contains(add(center, [0.0, -0.25, 0.0])),
        "the rod extends along -Y: the composition order is swapped"
    );

    // The general statement the witness is an instance of, checked against
    // arithmetic: for arbitrary part rotations, body poses and part-local
    // points, the placed part sits where
    // `t_body + R_body·(offset + R_part·p)` says it does.
    let body_poses = [
        Rotation::identity(),
        yaw_about_world_z,
        Rotation::from_axis_angle([0.3, 0.5, 0.81], 2.4).unwrap(),
        Rotation::from_axis_angle([0.0, 1.0, 0.0], -1.1).unwrap(),
    ];
    let probe_points = [
        [0.0, 0.0, 0.30],
        [0.02, 0.0, 0.0],
        [0.0, -0.02, -0.30],
        [0.011, 0.013, 0.123],
    ];
    let offset = [0.35, -0.12, 0.08];
    let mut checked = 0_usize;
    for part_rotation in non_identity_part_rotations() {
        let hull = one_part_hull(
            Primitive::Cylinder(CylinderShape::new(0.02, 0.30).unwrap()),
            offset,
            part_rotation,
            InflationPolicy::new(0.0, 0.0, InflationPolicy::MIN_K_SIGMA).unwrap(),
        );
        for body_rotation in body_poses {
            let world_from_body =
                Pose::<Body, World>::from_parts(body(), (), [-0.4, 1.7, 0.25], body_rotation)
                    .expect("finite pose");
            let placed = hull
                .place_with(&PoseSample {
                    pose: world_from_body,
                    sigma_t: pf(1.0e-12),
                    sigma_r: pf(1.0e-12),
                    interpolated: false,
                })
                .unwrap();
            let part = &placed.parts()[0];
            for p in probe_points {
                let expected =
                    world_from_body.transform_point(add(offset, part_rotation.rotate_vector(p)));
                let actual = add(part.center(), part.rotation().rotate_vector(p));
                assert!(
                    dist(expected, actual) < 1.0e-12,
                    "part-local {p:?} lands at {actual:?}, arithmetic says {expected:?}"
                );
                // The point is on the rod's surface or inside it, so the
                // placed hull must contain it too.
                assert!(placed.contains(expected), "placed hull missed {expected:?}");
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 3 * 4 * 4);
}

/// Rotated part placement: a **rotated** part
/// follows its body through the volume, and the true part stays inside the
/// hull placed from the reported pose at every instant.
#[test]
fn a_rotated_part_follows_its_body_through_the_volume() {
    let buffer = synthetic_buffer(MARKER_ERROR_M);
    let part_rotation = Rotation::from_axis_angle([1.0, 0.0, 0.0], 0.9).unwrap();
    let offset = [0.30, -0.10, 0.05];
    let shape = Primitive::Capsule(CapsuleShape::new(0.05, 0.20).unwrap());
    let hull = one_part_hull(
        shape,
        offset,
        part_rotation,
        InflationPolicy::new(0.0, 0.0, 3.0).unwrap(),
    );
    let directions = unit_directions(7, 16);

    let mut moved = 0_usize;
    let mut previous: Option<[f64; 3]> = None;
    for step in 0..=20 {
        let t = 1.0 + f64::from(step) * 0.05 + 0.5 * H;
        let reported = buffer.at(body(), t_at(t)).unwrap();
        let placed = hull.place_with(&reported).unwrap();
        let part = &placed.parts()[0];

        // Where the part *truly* is, from the closed-form trajectory.
        let (true_translation, true_rotation) = true_pose(t);
        let truth = Pose::<Body, World>::from_parts(body(), (), true_translation, true_rotation)
            .expect("finite pose");
        let true_center = truth.transform_point(offset);
        // The part's own orientation in the world: part->body, then body->world.
        let true_part_rotation = part_rotation.then(&true_rotation);

        // Its orientation tracks the body, not merely its position.
        assert!(
            rot_angle_between(&part.rotation(), &true_part_rotation) < 1.0e-3,
            "t={t}: the rotated part did not follow the body's orientation"
        );

        // Every boundary point of the true part is inside the placed hull.
        for direction in &directions {
            let world = add(
                true_center,
                true_part_rotation.rotate_vector(support_point(&shape, *direction)),
            );
            assert!(
                placed.contains(world),
                "t={t}: the placed hull missed the true rotated part at {world:?}"
            );
        }

        if let Some(previous) = previous {
            assert!(dist(previous, part.center()) > 0.0, "t={t}: the part froze");
            moved += 1;
        }
        previous = Some(part.center());
    }
    assert_eq!(moved, 20);
}

// --- Inflation grows with the reported σ ---

#[test]
fn inflation_grows_with_reported_sigma_and_with_reach() {
    let policy = InflationPolicy::new(0.02, 0.05, 3.0).unwrap();

    // Monotone in σ_t, in σ_r, and in the lever arm.
    let base = policy.inflation_for(0.5, 1.0e-3, 1.0e-3);
    assert!(policy.inflation_for(0.5, 2.0e-3, 1.0e-3) > base);
    assert!(policy.inflation_for(0.5, 1.0e-3, 2.0e-3) > base);
    assert!(policy.inflation_for(1.0, 1.0e-3, 1.0e-3) > base);

    // The arithmetic, spelled out: 0.02 + 0.05 + 3·(1e-3 + 1e-3·0.5).
    assert!((base - (0.07 + 3.0 * 0.0015)).abs() < 1.0e-15);

    // And it reaches the placed hull.
    let hull = box_hull(0.02, 0.05, 3.0);
    let placed = |sigma_t: f64, sigma_r: f64| -> PlacedHull {
        hull.place_with(&PoseSample {
            pose: Pose::<Body, World>::from_parts(body(), (), [0.0; 3], Rotation::identity())
                .expect("finite pose"),
            sigma_t: pf(sigma_t),
            sigma_r: pf(sigma_r),
            interpolated: true,
        })
        .unwrap()
    };
    let tight = placed(1.0e-4, 1.0e-4);
    let loose = placed(1.0e-2, 1.0e-2);
    assert!(loose.max_inflation() > tight.max_inflation());

    // The volume of the axis-aligned bound grows with it, strictly.
    let volume = |h: &PlacedHull| {
        let (min, max) = h.bounds_f64();
        (0..3).map(|a| max[a] - min[a]).product::<f64>()
    };
    assert!(volume(&loose) > volume(&tight));
}

/// Run with `--nocapture` to read the numbers.
#[test]
fn measured_inflation_table() {
    let hull = box_hull(0.02, 0.05, 3.0);
    let reach = hull.parts()[0].reach();
    println!("reach (|offset| + circumradius) = {reach:.9} m");

    for marker_error in [0.0, MARKER_ERROR_M, 2.0 * MARKER_ERROR_M] {
        let buffer = synthetic_buffer(marker_error);
        // Mid-way between two samples: the interpolation term is largest.
        let t = t_at(1.0 + 0.5 * H);
        let sample = buffer.at(body(), t).unwrap();
        let placed = hull.place_at(&buffer, t).unwrap();
        let inflation = placed.parts()[0].inflation();
        println!(
            "mean_marker_error={marker_error:.6} m -> sigma_t={:.9} m, sigma_r={:.9} rad, \
             inflation={inflation:.9} m",
            sample.sigma_t.get(),
            sample.sigma_r.get()
        );
        // The arithmetic of `inflation_for`, recomputed independently here.
        let expected = 0.02 + 0.05 + 3.0 * (sample.sigma_t.get() + sample.sigma_r.get() * reach);
        assert!((inflation - expected).abs() < 1.0e-15);
    }

    // A query landing exactly on a sample instant carries no interpolation
    // term, so its inflation is strictly smaller than the mid-interval one.
    let buffer = synthetic_buffer(MARKER_ERROR_M);
    let on_sample = hull.place_at(&buffer, t_at(1.0)).unwrap();
    let mid = hull.place_at(&buffer, t_at(1.0 + 0.5 * H)).unwrap();
    println!(
        "on-sample inflation={:.9} m, mid-interval inflation={:.9} m",
        on_sample.max_inflation(),
        mid.max_inflation()
    );
    assert!(mid.max_inflation() > on_sample.max_inflation());
}

// --- Over-approximation ---

/// **The hull provably contains the true body.**
///
/// At a mid-interval instant the reported pose is a lerp+SLERP miss of the
/// closed-form truth. Every corner of the true body must lie inside the hull
/// placed from the *reported* pose — and the test is non-vacuous because the
/// same corners are checked against the *uninflated* hull, which misses at
/// least one of them.
#[test]
fn placed_hull_contains_the_true_body_and_inflation_is_what_saves_it() {
    let buffer = synthetic_buffer(MARKER_ERROR_M);
    // No margin, no declared hull error, the minimum legal coverage factor:
    // the pose σ term alone has to carry the containment.
    let hull = box_hull(0.0, 0.0, InflationPolicy::MIN_K_SIGMA);

    let mut missed_without_inflation = 0_usize;
    let mut checked = 0_usize;
    let mut worst_translation_error = 0.0_f64;
    let mut worst_rotation_error = 0.0_f64;

    for step in 0..40 {
        let t = 1.0 + f64::from(step) * H + 0.5 * H;
        let reported = buffer.at(body(), t_at(t)).unwrap();
        let (true_translation, true_rotation) = true_pose(t);
        let world_from_body =
            Pose::<Body, World>::from_parts(body(), (), true_translation, true_rotation)
                .expect("finite pose");

        worst_translation_error =
            worst_translation_error.max(dist(reported.pose.translation(), true_translation));
        worst_rotation_error =
            worst_rotation_error.max(rot_angle_between(&reported.pose.rotation(), &true_rotation));

        let placed = hull.place_with(&reported).unwrap();
        // The uninflated body, expressed in the *reported* body frame: this is
        // what a hull with no pose-error term would test.
        let reported_from_world = reported.pose.inverse();
        let bare = Primitive::Box(BoxShape::new([0.30, 0.20, 0.10]).unwrap());

        for corner in box_corners() {
            let world = world_from_body.transform_point(corner);
            assert!(
                placed.contains(world),
                "t={t}: inflated hull missed true corner {corner:?}"
            );
            checked += 1;
            if !bare.contains_local(reported_from_world.transform_point(world)) {
                missed_without_inflation += 1;
            }
        }
    }

    println!(
        "worst |t - t̂| = {worst_translation_error:.3e} m, worst δθ = {worst_rotation_error:.3e} rad"
    );
    println!(
        "corners checked = {checked}, missed by the uninflated hull = {missed_without_inflation}"
    );
    assert!(
        missed_without_inflation > 0,
        "vacuous: the uninflated hull already contained every true corner"
    );
}

/// The bound the inflation arithmetic rests on, checked against the truth:
/// the placement error of a body-fixed point never exceeds
/// `|t − t̂| + reach·δθ`.
///
/// The inequality is **asserted**, not printed — replacing `bound` with any
/// value below the worst observed placement error (`0.0` included) fails this
/// test. Two non-vacuity guards follow the loop: the reported pose really does
/// miss the truth, and the bound really is approached rather than being
/// satisfied by orders of magnitude.
#[test]
fn point_placement_error_is_bounded_by_translation_plus_reach_times_angle() {
    let buffer = synthetic_buffer(0.0);
    let mut worst_actual = 0.0_f64;
    let mut worst_ratio = 0.0_f64;
    for step in 0..40 {
        let t = 1.0 + f64::from(step) * H + 0.37 * H;
        let reported = buffer.at(body(), t_at(t)).unwrap();
        let (true_translation, true_rotation) = true_pose(t);

        let translation_error = dist(reported.pose.translation(), true_translation);
        let angle = rot_angle_between(&reported.pose.rotation(), &true_rotation);

        for corner in box_corners() {
            let reach = (corner[0].powi(2) + corner[1].powi(2) + corner[2].powi(2)).sqrt();
            let truth =
                Pose::<Body, World>::from_parts(body(), (), true_translation, true_rotation)
                    .expect("finite pose")
                    .transform_point(corner);
            let as_reported = reported.pose.transform_point(corner);
            let bound = translation_error + reach * angle;
            let actual = dist(truth, as_reported);
            assert!(
                actual <= bound * (1.0 + 1.0e-12),
                "t={t} corner={corner:?}: placement error {actual:.6e} m exceeds \
                 |t - t_hat| + reach*angle = {translation_error:.6e} + {reach:.6e}*{angle:.6e} \
                 = {bound:.6e} m (ratio {:.9})",
                actual / bound
            );
            worst_actual = worst_actual.max(actual);
            worst_ratio = worst_ratio.max(actual / bound);
        }
    }
    println!("worst placement error = {worst_actual:.6e} m, worst actual/bound = {worst_ratio:.9}");
    // Non-vacuity 1: the reported pose genuinely misses the truth, so the
    // assertion above had something to bound. A bound of 0.0 cannot pass it.
    assert!(
        worst_actual > 1.0e-9,
        "vacuous: the reported pose never missed the truth ({worst_actual:.3e} m)"
    );
    // Non-vacuity 2: the bound is approached, not merely satisfied. All that
    // separates them is the derivation's own slack (2*sin(dtheta/2) relaxed to
    // dtheta, plus the triangle inequality); the observed worst ratio is
    // 0.994265412, so the bound is tight, not decorative.
    assert!(
        worst_ratio > 0.5,
        "the bound was never approached: worst actual/bound = {worst_ratio:.9}"
    );
    // …and the figure that sentence quotes, pinned rather than left to drift:
    // the sweep is deterministic, so a change in the derivation's slack shows up
    // here instead of in a comment nothing checks. The guard above is what makes
    // the bound non-vacuous; this is what makes "tight" mean 0.994 and not 0.51.
    assert!(
        (0.99426541..0.99426542).contains(&worst_ratio),
        "the comment quotes 0.994265412; this run gives {worst_ratio:.9}"
    );
}

/// **The inflation budget, saturated — and a positive control proving the
/// probe can fail.**
///
/// The synthetic-trajectory tests above use the error the interpolator
/// actually makes, which is a few per cent of the budget the inflation buys.
/// That is honest but it does not *stress* the bound. Here the pose error is
/// constructed to consume the budget exactly: the reported and true poses
/// differ by precisely `k·σ_t` in translation and by a relative rotation of
/// precisely `k·σ_r`, in every direction and about every axis of a
/// deterministic sweep, for all four shapes at three offsets under three
/// non-identity part rotations. With `margin = hull_error = 0` and
/// `k = MIN_K_SIGMA`, the pose term alone has to carry containment.
///
/// The σ used is the pair `PoseBuffer` reports at rest for the stock
/// `(20, 20, 20, 20)` envelope at 20 ms — 2.000 mm and 22.050 mrad, measured by
/// `sigma_at_the_delivered_cadence_with_default_declaration` in
/// `tests/pose_sigma_matrix.rs` — so the numbers are representative rather than
/// invented. `SIGMA_R` below rounds that to 22.000 mrad; the same constant builds
/// both the pose error and the inflation this sweep tests, so the rounding moves
/// the two together rather than loosening one against the other.
///
/// **Positive control.** The identical sweep against a hull inflated from a σ
/// that under-reports by 1.3× must produce escapes. If it did not, the probe
/// would be measuring nothing.
#[test]
fn containment_holds_when_the_pose_error_saturates_the_inflation_budget() {
    const SIGMA_T: f64 = 2.000e-3;
    const SIGMA_R: f64 = 22.000e-3;
    const UNDER_REPORT: f64 = 1.3;

    let k = InflationPolicy::MIN_K_SIGMA;
    let policy = InflationPolicy::new(0.0, 0.0, k).unwrap();
    let offsets = [[0.0; 3], [0.35, -0.12, 0.08], [-0.50, 0.40, -0.30]];
    let translation_dirs = unit_directions(3, 6); // 24
    let rotation_axes = unit_directions(3, 6); // 24
    let support_dirs = unit_directions(5, 12); // 72
    // The three counts the comments above quote, held rather than described: the
    // `probes` relation at the end of this test is self-referential on both sides
    // and admits any of them.
    assert_eq!(
        translation_dirs.len(),
        24,
        "the comment quotes 24 translation dirs"
    );
    assert_eq!(
        rotation_axes.len(),
        24,
        "the comment quotes 24 rotation axes"
    );
    assert_eq!(
        support_dirs.len(),
        72,
        "the comment quotes 72 support directions"
    );

    let reported_pose = Pose::<Body, World>::from_parts(
        body(),
        (),
        [0.70, -0.30, 0.25],
        Rotation::from_axis_angle([0.2, -0.9, 0.35], 0.6).unwrap(),
    )
    .expect("finite pose");

    let mut probes = 0_usize;
    let mut escapes = 0_usize;
    let mut control_escapes = 0_usize;
    let mut worst_slack = f64::INFINITY;

    for primitive in every_primitive() {
        for offset in offsets {
            for part_rotation in non_identity_part_rotations() {
                let hull = one_part_hull(primitive, offset, part_rotation, policy);
                let honest = hull
                    .place_with(&PoseSample {
                        pose: reported_pose,
                        sigma_t: pf(SIGMA_T),
                        sigma_r: pf(SIGMA_R),
                        interpolated: true,
                    })
                    .unwrap();
                let under_reported = hull
                    .place_with(&PoseSample {
                        pose: reported_pose,
                        sigma_t: pf(SIGMA_T / UNDER_REPORT),
                        sigma_r: pf(SIGMA_R / UNDER_REPORT),
                        interpolated: true,
                    })
                    .unwrap();

                for translation_dir in &translation_dirs {
                    for axis in &rotation_axes {
                        // The true pose: exactly k·σ_t away in translation and
                        // exactly k·σ_r away in rotation.
                        let true_translation = add(
                            reported_pose.translation(),
                            scale(*translation_dir, k * SIGMA_T),
                        );
                        let delta = Rotation::from_axis_angle(*axis, k * SIGMA_R).unwrap();
                        let true_rotation = reported_pose.rotation().then(&delta);
                        // The construction is the claim: check it, do not
                        // assume it.
                        assert!(
                            (dist(true_translation, reported_pose.translation()) - k * SIGMA_T)
                                .abs()
                                < 1.0e-15
                        );
                        assert!(
                            (rot_angle_between(&reported_pose.rotation(), &true_rotation)
                                - k * SIGMA_R)
                                .abs()
                                < 1.0e-12
                        );

                        let truth = Pose::<Body, World>::from_parts(
                            body(),
                            (),
                            true_translation,
                            true_rotation,
                        )
                        .expect("finite pose");
                        let true_center = truth.transform_point(offset);
                        let true_part_rotation = part_rotation.then(&true_rotation);

                        for support_dir in &support_dirs {
                            let world = add(
                                true_center,
                                true_part_rotation
                                    .rotate_vector(support_point(&primitive, *support_dir)),
                            );
                            probes += 1;
                            if !honest.contains(world) {
                                escapes += 1;
                            }
                            if !under_reported.contains(world) {
                                control_escapes += 1;
                            }
                            // How far inside the inflated part the true point
                            // sits, along the ray from the placed centre.
                            let part = &honest.parts()[0];
                            let local = part.rotation().inverse().rotate_vector([
                                world[0] - part.center()[0],
                                world[1] - part.center()[1],
                                world[2] - part.center()[2],
                            ]);
                            worst_slack = worst_slack.min(slack_inside(part.primitive(), local));
                        }
                    }
                }
            }
        }
    }

    println!(
        "budget-saturating probe: {probes} probes, escapes = {escapes}, \
         worst containment slack = {worst_slack:.4e} m, \
         positive control at {UNDER_REPORT}x under-reported sigma: {control_escapes} escapes"
    );
    assert_eq!(
        escapes, 0,
        "the inflation did not contain the true body at full budget"
    );
    assert!(
        worst_slack >= 0.0,
        "worst containment slack {worst_slack:.4e} m is negative"
    );
    assert!(
        control_escapes > 0,
        "positive control found no escape at {UNDER_REPORT}x under-reported sigma: \
         the probe is measuring nothing"
    );
    assert_eq!(
        probes,
        4 * offsets.len() * 3 * translation_dirs.len() * rotation_axes.len() * support_dirs.len()
    );
}

/// How far inside `prim` the local point `p` sits, metres — positive inside,
/// negative outside. Exact for a sphere and a capsule; for a box and a
/// cylinder it is the smallest per-face slack, which is a lower bound on the
/// true distance to the boundary and therefore never overstates containment.
fn slack_inside(prim: &Primitive, p: [f64; 3]) -> f64 {
    let [x, y, z] = p;
    match prim {
        Primitive::Box(b) => {
            let [hx, hy, hz] = b.half_extents();
            (hx - x.abs()).min(hy - y.abs()).min(hz - z.abs())
        }
        Primitive::Cylinder(c) => {
            (c.radius() - (x * x + y * y).sqrt()).min(c.half_height() - z.abs())
        }
        Primitive::Capsule(c) => {
            let dz = (z.abs() - c.half_height()).max(0.0);
            c.radius() - (x * x + y * y + dz * dz).sqrt()
        }
        Primitive::Sphere(s) => s.radius() - (x * x + y * y + z * z).sqrt(),
        other => unreachable!("expected exactly four primitives, got {other:?}"),
    }
}

#[test]
fn axis_aligned_bound_rounds_outward_into_f32() {
    let hull = box_hull(0.02, 0.05, 3.0);
    // An awkward position: none of these coordinates is exact in f32.
    let sample = PoseSample {
        pose: Pose::<Body, World>::from_parts(
            body(),
            (),
            [1.234_567_890_123, -0.987_654_321_098, 0.135_791_113_151],
            Rotation::from_axis_angle([0.3, 0.5, 0.81], 0.7).unwrap(),
        )
        .expect("finite pose"),
        sigma_t: pf(3.7e-4),
        sigma_r: pf(9.1e-4),
        interpolated: true,
    };
    let placed = hull.place_with(&sample).unwrap();
    let (min, max) = placed.bounds_f64();
    let aabb = placed.aabb().unwrap();
    for axis in 0..3 {
        assert!(
            f64::from(aabb.min()[axis]) <= min[axis],
            "axis {axis}: f32 minimum rounded inward"
        );
        assert!(
            f64::from(aabb.max()[axis]) >= max[axis],
            "axis {axis}: f32 maximum rounded inward"
        );
    }
    // The support function is exact, so the f64 bound is tight: each face
    // touches the hull. Sample the box's own rotated corners.
    let rotation = placed.parts()[0].rotation();
    let center = placed.parts()[0].center();
    let Primitive::Box(grown) = placed.parts()[0].primitive() else {
        panic!("a box hull stays a box when inflated");
    };
    let [hx, hy, hz] = grown.half_extents();
    let mut touched = [false; 3];
    for sx in [-1.0, 1.0_f64] {
        for sy in [-1.0, 1.0_f64] {
            for sz in [-1.0, 1.0_f64] {
                let corner = rotation.rotate_vector([sx * hx, sy * hy, sz * hz]);
                for axis in 0..3 {
                    let world = center[axis] + corner[axis];
                    assert!(world >= min[axis] - 1e-12 && world <= max[axis] + 1e-12);
                    if (world - max[axis]).abs() < 1e-12 {
                        touched[axis] = true;
                    }
                }
            }
        }
    }
    assert_eq!(touched, [true; 3], "the f64 bound must be tight, not loose");
}

/// **The axis-aligned bound never under-approximates, for every primitive —
/// and it is exact, as the module doc claims.**
///
/// `axis_aligned_bound_rounds_outward_into_f32` above exercises a **box**
/// only, which leaves the cylinder, capsule and sphere arms of
/// [`Primitive::extent_along`] unguarded.
///
/// Two independent checks, for all four shapes under six rotations (identity
/// plus five awkward axes/angles) and with a non-identity part offset:
///
/// 1. **Never under-sized** — every one of 1 240 boundary points per
///    (shape, part rotation, body rotation) lies inside `bounds_f64()`, 89 280
///    probes in all. A support function that
///    under-estimates puts points outside their own bound.
/// 2. **Exact, not merely bounding** — for each of the six faces the support
///    *point* along that world axis (computed by [`support_point`], an
///    arg-max formula independent of `extent_along`'s value formula) lands
///    exactly on the face, to 1e-12 m.
#[test]
fn axis_aligned_bound_is_exact_for_every_primitive_under_rotation() {
    // Tiny sigma and no margin: the inflated primitive stays close to the
    // declared one, and the bound under test is the shape's own, not a
    // margin's.
    let policy = InflationPolicy::new(0.0, 0.0, InflationPolicy::MIN_K_SIGMA).unwrap();
    let body_rotations = [
        Rotation::identity(),
        Rotation::from_axis_angle([0.3, 0.5, 0.81], 0.9).unwrap(),
        Rotation::from_axis_angle([1.0, 0.0, 0.0], core::f64::consts::FRAC_PI_2).unwrap(),
        Rotation::from_axis_angle([0.0, 1.0, 0.0], 2.7).unwrap(),
        Rotation::from_axis_angle([1.0, 1.0, 1.0], 0.4).unwrap(),
        Rotation::from_axis_angle([-0.7, 0.2, 0.61], 2.9).unwrap(),
    ];
    let directions = unit_directions(19, 62); // 1 240 boundary probes
    let mut worst_excursion = 0.0_f64;
    let mut worst_face_error = 0.0_f64;
    let mut probes = 0_usize;

    for primitive in every_primitive() {
        for part_rotation in non_identity_part_rotations() {
            let hull = one_part_hull(primitive, [0.11, -0.23, 0.07], part_rotation, policy);
            for body_rotation in body_rotations {
                let sample = PoseSample {
                    pose: Pose::<Body, World>::from_parts(
                        body(),
                        (),
                        [1.234_567_89, -0.987_654_32, 0.135_791_11],
                        body_rotation,
                    )
                    .expect("finite pose"),
                    sigma_t: pf(1.0e-9),
                    sigma_r: pf(1.0e-9),
                    interpolated: false,
                };
                let placed = hull.place_with(&sample).unwrap();
                let part = &placed.parts()[0];
                let grown = *part.primitive();
                let rotation = part.rotation();
                let center = part.center();
                let (min, max) = part.bounds_f64();

                // 1. No boundary point of the shape lies outside its own bound.
                for direction in &directions {
                    let world = add(
                        center,
                        rotation.rotate_vector(support_point(&grown, *direction)),
                    );
                    for axis in 0..3 {
                        let out = (min[axis] - world[axis]).max(world[axis] - max[axis]);
                        worst_excursion = worst_excursion.max(out);
                        assert!(
                            out <= 1.0e-12,
                            "{grown:?} under rotation {rotation:?}: boundary point \
                             {world:?} is {out:.6e} m outside axis {axis} of its own \
                             bounds_f64 [{}, {}]",
                            min[axis],
                            max[axis]
                        );
                    }
                    probes += 1;
                }

                // 2. Each face is *touched* by the exact support point along
                //    that world axis: the bound is the support function, not a
                //    padded one.
                let columns = [
                    rotation.rotate_vector([1.0, 0.0, 0.0]),
                    rotation.rotate_vector([0.0, 1.0, 0.0]),
                    rotation.rotate_vector([0.0, 0.0, 1.0]),
                ];
                for axis in 0..3 {
                    // Row `axis` of the part->world rotation = that world axis
                    // written in part-local coordinates.
                    let row = [columns[0][axis], columns[1][axis], columns[2][axis]];
                    let hi =
                        center[axis] + rotation.rotate_vector(support_point(&grown, row))[axis];
                    let lo = center[axis]
                        + rotation.rotate_vector(support_point(&grown, scale(row, -1.0)))[axis];
                    worst_face_error = worst_face_error
                        .max((hi - max[axis]).abs())
                        .max((lo - min[axis]).abs());
                    assert!(
                        (hi - max[axis]).abs() < 1.0e-12,
                        "{grown:?}: axis {axis} maximum is {} but the support point reaches {hi}",
                        max[axis]
                    );
                    assert!(
                        (lo - min[axis]).abs() < 1.0e-12,
                        "{grown:?}: axis {axis} minimum is {} but the support point reaches {lo}",
                        min[axis]
                    );
                }
            }
        }
    }
    println!(
        "extent_along: {probes} boundary probes, worst excursion outside the bound = \
         {worst_excursion:.3e} m, worst face mismatch = {worst_face_error:.3e} m"
    );
    assert_eq!(probes, 4 * 3 * 6 * directions.len());
    // The two literals the doc comment above quotes, held rather than described:
    // the relation alone admitted any direction count.
    assert_eq!(
        directions.len(),
        1_240,
        "the comment quotes 1 240 boundary points"
    );
    assert_eq!(probes, 89_280, "the comment quotes 89 280 probes in all");
}

// --- Honest refusals --------------------------------------------------------

#[test]
fn a_hull_is_never_placed_on_a_pose_the_buffer_refuses() {
    let buffer = synthetic_buffer(MARKER_ERROR_M);
    let hull = box_hull(0.02, 0.05, 3.0);

    // Far past the last sample (2.0 s): beyond max_extrapolation.
    assert!(matches!(
        hull.place_at(&buffer, t_at(2.5)),
        Err(HullError::Pose(PoseError::Extrapolation))
    ));

    // A body the buffer never saw.
    let stranger = Hull::new(
        BodyId::new(OTHER_BODY),
        "stranger",
        vec![
            HullPart::new(
                "box",
                Primitive::Box(BoxShape::new([0.1; 3]).unwrap()),
                [0.0; 3],
                Rotation::identity(),
                GeometryProvenance::Assumed,
            )
            .unwrap(),
        ],
        InflationPolicy::new(0.02, 0.05, 3.0).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        stranger.place_at(&buffer, t_at(1.0)),
        Err(HullError::Pose(PoseError::UnknownBody(_)))
    ));

    // A tracking dropout: samples either side of a 200 ms hole.
    let mut gappy = PoseBuffer::new().with_motion_envelope(
        pf(MAX_SPEED),
        pf(MAX_ANGULAR_RATE),
        pf(MAX_ACCELERATION),
        pf(MAX_ANGULAR_ACCELERATION),
    );
    for t in [0.0, H, 0.4, 0.4 + H] {
        let (translation, rotation) = true_pose(t);
        gappy
            .ingest(RigidBodySample {
                body: body(),
                stamp: t_at(t),
                pose: Pose::<Body, World>::from_parts(body(), (), translation, rotation)
                    .expect("finite pose"),
                mean_marker_error: MARKER_ERROR_M,
            })
            .expect("valid pose sample");
    }
    assert!(matches!(
        hull.place_at(&gappy, t_at(0.2)),
        Err(HullError::Pose(PoseError::Gap))
    ));
}

#[test]
fn a_hull_refuses_another_bodys_pose() {
    let hull = box_hull(0.02, 0.05, 3.0);
    let sample = PoseSample {
        pose: Pose::<Body, World>::from_parts(
            BodyId::new(OTHER_BODY),
            (),
            [0.0; 3],
            Rotation::identity(),
        )
        .expect("finite pose"),
        sigma_t: pf(1.0e-3),
        sigma_r: pf(1.0e-3),
        interpolated: false,
    };
    assert!(matches!(hull.place_with(&sample), Err(HullError::Core(_))));
}

#[test]
fn an_empty_hull_and_an_optimistic_policy_are_rejected() {
    assert!(matches!(
        Hull::new(
            body(),
            "empty",
            Vec::new(),
            InflationPolicy::new(0.0, 0.0, 1.0).unwrap()
        ),
        Err(HullError::Empty { .. })
    ));
    // k_sigma below one standard deviation drops the reported pose error out
    // of the hull: rejected, not clamped.
    assert!(matches!(
        InflationPolicy::new(0.0, 0.0, 0.5),
        Err(HullError::InvalidInflation {
            what: "k_sigma",
            ..
        })
    ));
    assert!(matches!(
        InflationPolicy::new(-0.01, 0.0, 3.0),
        Err(HullError::InvalidInflation {
            what: "margin_m",
            ..
        })
    ));
    assert!(matches!(
        InflationPolicy::new(0.0, f64::NAN, 3.0),
        Err(HullError::InvalidInflation {
            what: "hull_error_m",
            ..
        })
    ));
}

/// Provenance is a four-way distinction and **`Cad` is not a measurement** —
/// a CAD model is design intent, not an observation of the built object. The
/// whole truth table is asserted, both predicates for every variant, plus the
/// token round trip and the refusal of anything outside the vocabulary.
#[test]
fn provenance_never_promotes_a_cad_or_spec_figure_to_a_measurement() {
    use GeometryProvenance::{Assumed, Cad, Measured, PublishedSpec};
    for (token, provenance, is_measured, is_provisional) in [
        ("published-spec", PublishedSpec, false, true),
        ("assumed", Assumed, false, true),
        ("measured", Measured, true, false),
        ("cad", Cad, false, false),
    ] {
        assert_eq!(GeometryProvenance::parse(token).unwrap(), provenance);
        assert_eq!(provenance.as_str(), token);
        assert_eq!(
            provenance.is_measured(),
            is_measured,
            "{token}.is_measured()"
        );
        assert_eq!(
            provenance.is_provisional(),
            is_provisional,
            "{token}.is_provisional()"
        );
    }
    // A hull built only from CAD is not provisional — and is still not
    // measured. Both halves matter: `Cad` has its own category.
    let cad = one_part_hull(
        Primitive::Sphere(SphereShape::new(0.1).unwrap()),
        [0.0; 3],
        Rotation::identity(),
        InflationPolicy::new(0.0, 0.0, 1.0).unwrap(),
    );
    assert!(cad.has_provisional_geometry(), "the fixture is `Assumed`");
    let cad = Hull::new(
        body(),
        "cad",
        vec![
            HullPart::new(
                "part",
                Primitive::Sphere(SphereShape::new(0.1).unwrap()),
                [0.0; 3],
                Rotation::identity(),
                GeometryProvenance::Cad,
            )
            .unwrap(),
        ],
        InflationPolicy::new(0.0, 0.0, 1.0).unwrap(),
    )
    .unwrap();
    assert!(!cad.has_provisional_geometry());
    assert!(!cad.parts()[0].provenance().is_measured());

    // Nothing outside the vocabulary is guessed at — least of all towards the
    // flattering answer.
    for token in ["", "cad-ish", "Measured", "spec", "published_spec"] {
        assert!(
            matches!(
                GeometryProvenance::parse(token),
                Err(HullError::UnknownProvenance { .. })
            ),
            "`{token}` was accepted"
        );
    }
}

// --- Composites: the union of the parts, never one of them ------------------

/// Hulls are "box, cylinder, capsule, sphere, **and composites**", and
/// a composite is where `PlacedHull`'s four aggregations live. Each of them is
/// a fold over the part list, and on a one-part hull every fold degenerates to
/// `parts[0]` — so this places the five-part synthetic composite and pins each one against
/// arithmetic:
///
/// - **`contains` is the union.** A point inside the base and inside no
///   segment is contained, and so is a point inside a segment and inside nothing
///   else. Under an intersection the synthetic composite would report its own base centre
///   as outside its own hull.
/// - **`bounds_f64` / `aabb` are the elementwise min/max over every part**, not
///   any single part's box.
/// - **`max_inflation` is the largest part inflation**, which here is the
///   base's, because its reach is the longest.
///
/// What this fixture *cannot* see: the synthetic composite's declared order is already
/// lexicographic and its longest-reach part is declared first, so on it alone
/// "declaration order" is indistinguishable from "sorted by label" and "the
/// largest inflation" from "the first part's".
/// `declaration_order_is_neither_alphabetical_nor_largest_first` is the
/// fixture that separates them.
#[test]
fn a_composite_hull_is_the_union_of_its_parts_and_bounds_all_of_them() {
    let buffer = synthetic_buffer(MARKER_ERROR_M);
    let hull = synthetic_composite_hull();
    let t = t_at(1.0 + 0.5 * H);
    let reported = buffer.at(body(), t).unwrap();
    let placed = hull.place_at(&buffer, t).unwrap();
    assert_eq!(placed.parts().len(), 5, "five parts, not one");
    let labels: Vec<&str> = placed.parts().iter().map(PlacedPart::label).collect();
    assert_eq!(labels, COMPOSITE_LABELS.to_vec());

    let policy = hull.inflation();
    let sigma_t = reported.sigma_t.get();
    let sigma_r = reported.sigma_r.get();
    let chassis_reach = hull.parts()[0].reach();
    let wheel_reach = hull.parts()[1].reach();
    let chassis_inflation = policy.inflation_for(chassis_reach, sigma_t, sigma_r);
    let wheel_inflation = policy.inflation_for(wheel_reach, sigma_t, sigma_r);
    println!(
        "composite: sigma_t = {sigma_t:.9} m, sigma_r = {sigma_r:.9} rad\n\
         chassis reach = {chassis_reach:.9} m -> inflation {chassis_inflation:.9} m\n\
         wheel   reach = {wheel_reach:.9} m -> inflation {wheel_inflation:.9} m"
    );

    // Non-vacuity, asserted rather than assumed: the parts really do differ,
    // so "largest" and "smallest" are different numbers; and the two witnesses
    // below are only witnesses if the inflation stays inside these bounds.
    assert!(
        chassis_inflation > wheel_inflation,
        "the two reaches must give different inflations, or `max` is untested"
    );
    assert!(
        SEGMENT_ARM_M * core::f64::consts::SQRT_2 > SEGMENT_RADIUS_M + wheel_inflation,
        "witness (a) assumes the chassis centre is outside every inflated wheel"
    );
    assert!(
        SEGMENT_RADIUS_M > chassis_inflation,
        "witness (b) assumes the wheel rim is outside the inflated chassis box"
    );

    // (d) `max_inflation` is the largest, not the smallest and not a fixed 0.
    assert!(
        (placed.max_inflation() - chassis_inflation).abs() < 1.0e-15,
        "max_inflation {} is not the chassis' {chassis_inflation}",
        placed.max_inflation()
    );
    // Deliberately *not* `placed.parts()[0].inflation()`: the synthetic composite declares
    // its longest-reach part first, so that form would encode the coincidence
    // rather than test the fold. This one is order-independent.
    assert_eq!(
        placed.max_inflation(),
        placed
            .parts()
            .iter()
            .map(PlacedPart::inflation)
            .fold(f64::NEG_INFINITY, f64::max)
    );
    for wheel in &placed.parts()[1..] {
        assert!(
            wheel.inflation() < placed.max_inflation(),
            "{}: inflation {} is not below the maximum {}",
            wheel.label(),
            wheel.inflation(),
            placed.max_inflation()
        );
    }

    // (a) and (b): containment is the union of the parts. Each witness is
    // inside exactly one part, so an intersection — or any fold that answers
    // for a single part — gets it wrong.
    for (which, in_body, holder) in [
        (
            "the synthetic base centre",
            BASE_OFFSET,
            COMPOSITE_LABELS[0],
        ),
        (
            "the synthetic segment rim",
            [SEGMENT_ARM_M + SEGMENT_RADIUS_M, SEGMENT_ARM_M, 0.0],
            COMPOSITE_LABELS[1],
        ),
    ] {
        let p = reported.pose.transform_point(in_body);
        assert!(
            placed.contains(p),
            "{which} at {p:?} is not inside the rover's own hull"
        );
        let holders: Vec<&str> = placed
            .parts()
            .iter()
            .filter(|part| part.contains(p))
            .map(PlacedPart::label)
            .collect();
        assert_eq!(
            holders,
            vec![holder],
            "{which} must lie inside exactly one part"
        );
    }

    // (c) the bound spans every part, and is nobody's own box.
    let (min, max) = placed.bounds_f64();
    println!("composite bound: min = {min:?}, max = {max:?}");
    let mut expected_min = [f64::INFINITY; 3];
    let mut expected_max = [f64::NEG_INFINITY; 3];
    for part in placed.parts() {
        let (pmin, pmax) = part.bounds_f64();
        for axis in 0..3 {
            assert!(
                min[axis] <= pmin[axis] && max[axis] >= pmax[axis],
                "{}: axis {axis} of its own bound [{}, {}] falls outside the hull bound [{}, {}]",
                part.label(),
                pmin[axis],
                pmax[axis],
                min[axis],
                max[axis]
            );
            expected_min[axis] = expected_min[axis].min(pmin[axis]);
            expected_max[axis] = expected_max[axis].max(pmax[axis]);
        }
        assert_ne!(
            part.bounds_f64(),
            (min, max),
            "the whole hull's bound collapsed onto `{}`",
            part.label()
        );
    }
    assert_eq!(
        (min, max),
        (expected_min, expected_max),
        "the hull bound is the elementwise min/max over the parts"
    );

    // The extremes genuinely come from *different* parts: the base box sets
    // the top of the bound, the segments hang below its bottom.
    let (chassis_min, chassis_max) = placed.parts()[0].bounds_f64();
    assert!(
        min[2] < chassis_min[2],
        "the wheels must hang below the chassis box"
    );
    assert!((max[2] - chassis_max[2]).abs() < 1.0e-15);
    for wheel in &placed.parts()[1..] {
        let (wmin, wmax) = wheel.bounds_f64();
        assert!(
            wmax[2] < chassis_max[2] && wmin[2] < chassis_min[2],
            "{}",
            wheel.label()
        );
    }

    // …and the `f32` bound rounds outward from all of it.
    let aabb = placed.aabb().unwrap();
    for part in placed.parts() {
        let (pmin, pmax) = part.bounds_f64();
        for axis in 0..3 {
            assert!(
                f64::from(aabb.min()[axis]) <= pmin[axis]
                    && f64::from(aabb.max()[axis]) >= pmax[axis],
                "{}: the f32 AABB does not contain its own f64 bound on axis {axis}",
                part.label()
            );
        }
    }
    for axis in 0..3 {
        assert!(
            f64::from(aabb.min()[axis]) <= min[axis] && f64::from(aabb.max()[axis]) >= max[axis]
        );
    }
}

/// **Declaration order is declaration order, and "the largest" is not "the
/// first".**
///
/// `PlacedHull::parts` is documented *"in declaration order"* and
/// `PlacedHull::max_inflation` as *"the largest dilation applied to any
/// part"*. Neither claim is observable on the synthetic composite or on the shipped
/// document: both declare their parts in lexicographic order with the
/// longest-reach part first, so `parts()` sorted by label and `max_inflation`
/// answering for `parts()[0]` return exactly the right answer on them. On this
/// hull the three candidate answers are three different answers, and the
/// documented one is asserted.
///
/// Concretely, this is what a suite without such a fixture misses: a
/// `max_inflation` that answers for the first part under-reports the dilation
/// of every hull whose largest part is not declared first — the flattering
/// direction, against a method whose whole purpose is to state the worst case.
#[test]
fn declaration_order_is_neither_alphabetical_nor_largest_first() {
    let hull = unsorted_hull();

    // Non-vacuity first, asserted rather than remembered: if a later edit made
    // these labels lexicographic, or moved the longest-reach part to an end of
    // the list, everything below would still pass while testing nothing.
    let mut sorted = UNSORTED_LABELS;
    sorted.sort_unstable();
    assert_ne!(
        sorted, UNSORTED_LABELS,
        "the declared order must not be alphabetical, or a sort is invisible"
    );
    let mut reverse_sorted = sorted;
    reverse_sorted.reverse();
    assert_ne!(
        reverse_sorted, UNSORTED_LABELS,
        "…nor reverse-alphabetical, for the same reason"
    );
    let reaches: Vec<f64> = hull.parts().iter().map(HullPart::reach).collect();
    let (largest, smallest) = argmax_argmin(&reaches);
    assert_eq!(
        (largest, smallest),
        (1, 2),
        "the longest reach must be neither first nor last, and the shortest \
         must not be first either: reaches {reaches:?}"
    );

    let buffer = synthetic_buffer(MARKER_ERROR_M);
    let t = t_at(1.0 + 0.5 * H);
    let reported = buffer.at(body(), t).unwrap();
    let placed = hull.place_at(&buffer, t).unwrap();

    // Declaration order — which here is neither the sorted order, nor its
    // reverse, nor the reverse of the declared order.
    let labels: Vec<&str> = placed.parts().iter().map(PlacedPart::label).collect();
    assert_eq!(
        labels,
        UNSORTED_LABELS.to_vec(),
        "`parts()` is in declaration order"
    );
    // Not merely the labels: placed part `i` is the placement of declared part
    // `i`, offset and all — so the list was not permuted underneath the names.
    for (declared, part) in hull.parts().iter().zip(placed.parts()) {
        assert_eq!(declared.label(), part.label());
        assert!(
            dist(
                part.center(),
                reported.pose.transform_point(declared.offset_translation())
            ) < 1.0e-15,
            "`{}` was placed from another part's offset",
            declared.label()
        );
    }

    // `max_inflation` is the largest — not the first part's, not the last
    // part's, and not the smallest.
    let inflations: Vec<f64> = placed.parts().iter().map(PlacedPart::inflation).collect();
    println!(
        "unsorted hull: labels {UNSORTED_LABELS:?}\n\
         reaches     {reaches:?}\n\
         inflations  {inflations:?}\n\
         max_inflation = {}",
        placed.max_inflation()
    );
    assert_eq!(placed.max_inflation(), inflations[largest]);
    for (index, inflation) in inflations.iter().enumerate() {
        if index != largest {
            assert!(
                *inflation < placed.max_inflation(),
                "`{}` (index {index}): inflation {inflation} is not below the \
                 maximum {}",
                UNSORTED_LABELS[index],
                placed.max_inflation()
            );
        }
    }
    // Spelled out, because these are the two answers the synthetic composite cannot reject.
    assert!(
        placed.max_inflation() > inflations[0],
        "answering for the *first* part is not answering for the largest"
    );
    assert!(
        placed.max_inflation() > inflations[smallest],
        "answering for the smallest part is not answering for the largest"
    );
}

/// Labels for `middling_hull`, the second half of the `max_inflation` oracle.
///
/// `UNSORTED_LABELS` separates "the largest" from "the first", "the last" and
/// "the smallest". As labelled it does not separate it from "the alphabetically
/// first" — its longest-reach part is `base`, the front of its own alphabet —
/// and **relabelling it alone would have fixed that**.
/// `declaration_order_is_neither_alphabetical_nor_largest_first` accepts four of
/// the six orders three distinct labels admit, and two of those four put the
/// middle-declared part at the alphabetical *back*, where a `max_inflation` keyed
/// on the alphabetically first part answers for a different one. That cheaper fix
/// existed; it was not seen, and this fixture was added instead.
///
/// What relabelling cannot buy is *both* ends at once. Separating "the largest"
/// from the alphabetically first **and** from the alphabetically last needs it
/// alphabetically in the middle, and the two orders that arrange that are exactly
/// the two that test forbids — alphabetical and its reverse.
/// `accepted_three_label_orders_leave_the_middle_part_at_an_alphabetical_end`
/// enumerates all six and pins both halves, so neither is believed here.
///
/// The limit is on three-part *lists*, not on fixtures: a four-part list has room
/// for both at once, `(b, c, a, d)` being one. Growing an existing fixture to four
/// parts is a wider change than adding this one — and this one also carries the
/// two geometry-keyed rules, `widest` and `biggest-boxed`, which no relabelling
/// reaches at all: both are keyed on geometry, and `UNSORTED_LABELS` supplies
/// nothing but the three `label` arguments, so relabelling and geometry are
/// disjoint edits. Relabelling to close the alphabetically-first rule leaves both
/// of these alive.
///
/// A `max_inflation` answering for the alphabetically-first part therefore
/// returns the right number on the synthetic composite, on the shipped document and on
/// `UNSORTED_LABELS`, while under-reporting on a hull where the two differ.
/// Every term of `inflation_for` except `k·σ_r·reach` is common to both parts,
/// so in exact arithmetic the shortfall is `k·σ_r·Δreach`, and it grows with the
/// reach disparity. What the code computes is the difference of two *rounded*
/// inflations, and for this fixture's own pair — `arm`, the alphabetically first,
/// against `dome`, the longest-reaching — that is not the same number: the
/// *computed shortfall* and the *product* land about a quarter of an ulp apart
/// and are not bitwise equal. (The two inflations themselves are about
/// 1.054e13 ulps apart; it is the two ways of writing their difference that
/// nearly agree, not the inflations.) Read the product as the under-report, not as an
/// identity in `f64`;
/// `the_derived_numbers_quoted_in_this_file_are_what_f64_computes` asserts it.
/// The test below prints both inflations, so the figure for this fixture is read
/// off rather than remembered. Large or small it is the flattering direction, the
/// one that cannot be recovered later.
///
/// This list pays for that with the property `UNSORTED_LABELS` carries instead:
/// it *is* alphabetical, and is not built to see a sort by label. What it is
/// built for is that the longest-reach part is alphabetically **between** the
/// other two, so "the largest" is neither "the alphabetically first" nor "the
/// alphabetically last".
const MIDDLING_LABELS: [&str; 3] = ["arm", "dome", "wheel"];

/// **The three-label claim above, enumerated rather than believed.**
///
/// The declaration-order cases are pinned to distinguish alphabetical and largest-first selection.
///
/// - a list is accepted **exactly when** its middle label is not alphabetically
///   middle, so the accepted lists are the four that put it at an end;
/// - **both ends occur, two orders each.** A relabelling can therefore separate
///   "the largest" from "the alphabetically first", or from "the alphabetically
///   last", but never from both — which is why `middling_hull` exists, and why a
///   relabelling of `UNSORTED_LABELS` would have sufficed for the first alone.
///
/// What it does not pin, stated so it is not mistaken for more than it is: the
/// two acceptance conditions are *restated* here from the sibling test's
/// assertions, because there is no way to read them programmatically. A change
/// to that test's preconditions would not be caught here.
#[test]
fn accepted_three_label_orders_leave_the_middle_part_at_an_alphabetical_end() {
    // The domain, pinned rather than claimed. `ORDERS` is typed `[[usize; 3]; 6]`.
    // The count is in the type — but the type is editable in the same stroke as
    // the array, which is exactly what removing an entry has to do to compile, so
    // the compiler does not carry it against an edit. And nothing in the type
    // confines the entries to the symmetric group. So "these are the six orders"
    // needs three facts, each checked below and none of them implied by the
    // others:
    //
    //   1. there are six of them        — `ORDERS.len()`;
    //   2. each is a permutation of the three indices — sorts to `[0, 1, 2]`;
    //   3. no two are equal             — the pairwise loop.
    //
    // Six distinct members of a set of size 3! = 6 are all of it, so together
    // they are exhaustiveness. Any one alone is not: without (2) a typo turns an
    // order into a non-permutation and silently drops one; without (1) an entry
    // and the array length can be removed together; without (3) an order can be
    // duplicated over another.
    const ORDERS: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    assert_eq!(
        ORDERS.len(),
        6,
        "three distinct labels admit 3! = 6 orders, and all of them belong here"
    );
    for (index, order) in ORDERS.iter().enumerate() {
        let mut as_set = *order;
        as_set.sort_unstable();
        assert_eq!(
            as_set,
            [0, 1, 2],
            "{order:?} is not a permutation of the three indices, so it stands \
             for no declaration order and has displaced one that does"
        );
        for other in &ORDERS[index + 1..] {
            assert_ne!(order, other, "the six orders must be distinct");
        }
    }

    // Over the real label sets this file uses, not over representatives.
    for labels in [UNSORTED_LABELS, MIDDLING_LABELS] {
        let mut alphabet = labels;
        alphabet.sort_unstable();
        let (mut largest_at_front, mut largest_at_back) = (0_u32, 0_u32);

        for order in ORDERS {
            let declared = order.map(|index| alphabet[index]);
            let mut ascending = declared;
            ascending.sort_unstable();
            let mut descending = ascending;
            descending.reverse();
            // The two conditions `declaration_order_…` asserts on its labels.
            let accepted = declared != ascending && declared != descending;
            // Where the middle-declared label — the longest-reach part, on any
            // fixture that also puts the longest reach at index 1 — falls in the
            // alphabet.
            let middle = alphabet
                .iter()
                .position(|label| *label == declared[1])
                .expect("declared out of this alphabet");

            assert_eq!(
                accepted,
                middle != 1,
                "{declared:?} is {}accepted, but its middle label `{}` is at \
                 alphabetical position {middle}",
                if accepted { "" } else { "not " },
                declared[1]
            );
            if accepted {
                if middle == 0 {
                    largest_at_front += 1;
                } else {
                    largest_at_back += 1;
                }
            }
        }

        println!(
            "{alphabet:?}: accepted orders put the middle-declared label at the \
             alphabetical front {largest_at_front}× and at the back {largest_at_back}×"
        );
        assert_eq!(
            (largest_at_front, largest_at_back),
            (2, 2),
            "{alphabet:?}: an accepted order must be able to put the \
             longest-reach part at either end of the alphabet — which is what \
             makes a relabelling enough for one end — and at neither end is it \
             in the middle, which is what makes it never enough for both"
        );
    }
}

/// A three-part hull whose longest-reach part is the alphabetical middle one,
/// and is neither the fattest part nor the most distant. Reaches,
/// `|offset| + circumradius`:
///
/// | part | `|offset|` | circumradius | reach, m |
/// |---|---|---|---|
/// | `arm` | 0.05 | `0.25 + 0.05` = 0.30 — **the fattest** | 0.35 |
/// | `dome` | 0.25 | 0.20 | **0.45 — the largest** |
/// | `segment` | 0.28 — **the most distant** | `√(0.04² + 0.03²)` = 0.05 | 0.33 |
///
/// Reach is a *sum*, so the part that dominates it need not dominate either
/// term. Every number here is chosen to make that visible: an aggregation that
/// answers for the widest part gets `arm`, one that answers for the most
/// distant gets `segment`, and both are wrong.
///
/// The `arm` capsule is deliberately squat — radius 0.25 against half-length
/// 0.05 — rather than slender. Its circumradius is `radius + half_length` either
/// way, though not to the bit: `0.25 + 0.05` lands on the `f64` nearest 0.30 and
/// `0.10 + 0.20` one ulp above it. That last bit moves no *reach-keyed* ordering:
/// swapping the two forms leaves the four reach-keyed preconditions passing and
/// fires only the box-volume one, which moves because the shape changed and not
/// because of the ulp. What the squat form buys is
/// the **largest placed bounding box** of the three, so an aggregation ranking
/// parts by the size of their boxes rather than by their dilation gets `arm` too,
/// and is also wrong. The slender form would leave that answer indistinguishable
/// from the right one.
fn middling_hull() -> Hull {
    let parts = vec![
        HullPart::new(
            MIDDLING_LABELS[0],
            Primitive::Capsule(CapsuleShape::new(0.25, 0.05).unwrap()),
            [0.0, 0.0, 0.05],
            Rotation::identity(),
            GeometryProvenance::Assumed,
        )
        .unwrap(),
        HullPart::new(
            MIDDLING_LABELS[1],
            Primitive::Sphere(SphereShape::new(0.20).unwrap()),
            [0.0, 0.25, 0.0],
            Rotation::identity(),
            GeometryProvenance::Assumed,
        )
        .unwrap(),
        HullPart::new(
            MIDDLING_LABELS[2],
            Primitive::Cylinder(CylinderShape::new(0.04, 0.03).unwrap()),
            [0.28, 0.0, 0.0],
            Rotation::identity(),
            GeometryProvenance::PublishedSpec,
        )
        .unwrap(),
    ];
    Hull::new(
        body(),
        "middling",
        parts,
        InflationPolicy::new(0.02, 0.05, 3.0).unwrap(),
    )
    .unwrap()
}

/// **"The largest" is not found by sorting the labels, nor by picking the
/// biggest part.**
///
/// `PlacedHull::max_inflation` is documented as *"The largest dilation applied
/// to **any** part"*. `declaration_order_is_neither_alphabetical_nor_largest_first`
/// pins that against the three answers a declaration-ordered fixture can
/// confuse it with — the first part, the last, and the smallest. This pins it
/// against five keyed ones, each named by the diagnostic below: the
/// alphabetically first part, the alphabetically last, the widest, the most
/// distant, and the one with the largest placed bounding box.
///
/// **Two of those five already failed before this fixture existed**, and it is
/// not what makes them fail: `UNSORTED_LABELS`'s longest-reach part is at the
/// front of the alphabet and is not its furthest out, so answering for the
/// alphabetically *last* or for the *most distant* part gets the wrong number
/// there. The other three — alphabetically first, widest, biggest-boxed — were
/// measured to pass every sweep in the workspace on the tree immediately before
/// this fixture was added. Those three are what it is for.
///
/// Concretely, this is what a suite without it misses: on every other hull in
/// this file **on which `max_inflation` is asserted**, the longest-reach part is
/// also the alphabetically first one, so `max_inflation` could look its answer
/// up by sorting the labels and still be right everywhere — and be low, in the
/// flattering direction, on the first hull whose parts are named differently.
/// (`a_mixed_provenance_hull_is_provisional_because_one_part_is` builds a hull
/// where they differ, but never asks it for an inflation.)
#[test]
fn the_largest_inflation_is_neither_the_alphabetical_nor_the_fattest_part() {
    let hull = middling_hull();

    // Non-vacuity first, derived from the geometry rather than remembered: if a
    // later edit moved the longest reach onto the widest part, onto the most
    // distant one, or onto either end of the alphabet, everything below would
    // still pass while separating nothing.
    //
    // These read `HullPart::reach()` — the product's own notion — deliberately,
    // where the `PlacedHull::parts` doctest reads only its literal array. That
    // fixture is spheres at zero offset, so its literals *are* its reaches; here
    // reach is `|offset| + circumradius` over a capsule, a sphere and a cylinder,
    // and spelling it out would be a second copy of `Primitive::circumradius` to
    // keep in step.
    //
    // What that costs, measured rather than argued, and claimed only as far as it
    // was measured. Two natural `reach()` defects — `+ 0.001` and `* 1.1` — leave
    // every precondition in this test passing; outside this file only three
    // doctests catch them, and inside it only
    // `the_derived_numbers_quoted_in_this_file_are_what_f64_computes`, which pins
    // the reaches bitwise and so fails on any change to them at all. So these
    // preconditions are no substitute for a check on `reach()` itself, and this
    // test should not be read as one.
    //
    // No wider class than those two is claimed here, because the two obvious
    // generalisations are both false, and both are refuted from inside this file.
    // *Order-preserving defects are invisible*: `reach() * 10.0` keeps the three
    // reaches in order and fires the widest-part precondition, which reads
    // `reach() - |offset|` — scaling a sum does not scale a difference of its
    // terms. *Distinct reaches keep distinct inflations*: `reach() * 1.0e-13`
    // keeps them distinct and in order and still collapses two of the three onto
    // one `f64`, firing the distinctness precondition below. What shrinks under an
    // ulp is not `k·σ_r·reach` — that term stays between three and five ulps of
    // the constant part of `inflation_for` — but the *gaps between the parts'
    // terms*, which scale with the reaches while the constant does not. `arm` and
    // `segment` end under an ulp apart and land on one value; `dome` is over an ulp
    // from each of them and stays separate, which is why the failure names exactly
    // those two. Every figure in this paragraph is asserted by
    // `the_derived_numbers_quoted_in_this_file_are_what_f64_computes`.
    //
    // When a defect does fire here it is reported as fixture drift rather than as
    // the product defect it is: dropping the `|offset|` term moves the argmax to
    // index 0 and fails the first precondition.
    let reaches: Vec<f64> = hull.parts().iter().map(HullPart::reach).collect();
    let (largest, smallest) = argmax_argmin(&reaches);
    assert_eq!(
        (largest, smallest),
        (1, 2),
        "the longest reach must be neither first nor last: reaches {reaches:?}"
    );
    let mut alphabetical = MIDDLING_LABELS;
    alphabetical.sort_unstable();
    assert_eq!(
        alphabetical
            .iter()
            .position(|label| *label == MIDDLING_LABELS[largest]),
        Some(1),
        "the longest-reach part must be alphabetically *between* the other two, \
         or `max_inflation` cannot be told from a lookup by sorted label: \
         {MIDDLING_LABELS:?}, longest reach `{}`",
        MIDDLING_LABELS[largest]
    );
    let widths: Vec<f64> = hull
        .parts()
        .iter()
        .map(|part| part.reach() - dist(part.offset_translation(), [0.0; 3]))
        .collect();
    let distances: Vec<f64> = hull
        .parts()
        .iter()
        .map(|part| dist(part.offset_translation(), [0.0; 3]))
        .collect();
    assert_ne!(
        argmax_argmin(&widths).0,
        largest,
        "the longest-reach part must not also be the widest: circumradii {widths:?}"
    );
    assert_ne!(
        argmax_argmin(&distances).0,
        largest,
        "…nor the most distant: |offset| {distances:?}"
    );

    let buffer = synthetic_buffer(MARKER_ERROR_M);
    let t = t_at(1.0 + 0.5 * H);
    let placed = hull.place_at(&buffer, t).unwrap();
    let inflations: Vec<f64> = placed.parts().iter().map(PlacedPart::inflation).collect();
    // The premise the diagnostic below rests on, asserted on the quantity it
    // actually compares. `argmax_argmin` breaks ties silently — `max_by` keeps
    // the last maximum, `min_by` the first minimum — so `(largest, smallest) ==
    // (1, 2)` holds even when two parts are inflated identically, and the
    // diagnostic then reports the *right* answer as a wrong one.
    //
    // Distinct *reaches* would not do, and asserting them does not work: reach
    // enters through `k·σ_r·reach`, so reaches 5.5e-17 apart — which `total_cmp`
    // calls distinct — land on one `f64` inflation, the difference falling a full
    // ulp short. This is that assertion made on the right quantity, and it
    // subsumes the reach form: equal reaches cannot give distinct inflations.
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        assert!(
            inflations[i].total_cmp(&inflations[j]).is_ne(),
            "`{}` and `{}` are inflated identically ({} m), so \"the largest\" is \
             not a single part: reaches {reaches:?}, inflations {inflations:?}",
            MIDDLING_LABELS[i],
            MIDDLING_LABELS[j],
            inflations[i]
        );
    }
    // The last of the five keyed rules, and the only one that needs the
    // placement to see it: the size of a part's own bounding box. It is not a
    // monotone function of reach, so a squat part can carry the biggest box
    // without reaching furthest.
    let boxes: Vec<f64> = placed
        .parts()
        .iter()
        .map(|part| {
            let (lo, hi) = part.bounds_f64();
            (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])
        })
        .collect();
    println!(
        "middling hull: labels {MIDDLING_LABELS:?}\n\
         reaches      {reaches:?}\n\
         circumradii  {widths:?}\n\
         |offset|     {distances:?}\n\
         box volumes  {boxes:?}\n\
         inflations   {inflations:?}\n\
         max_inflation = {}",
        placed.max_inflation()
    );
    assert_ne!(
        argmax_argmin(&boxes).0,
        largest,
        "…nor the part with the largest placed bound: box volumes {boxes:?}"
    );

    // A diagnostic, not a guard. It adds no killing power: the preconditions have
    // just asserted that the three inflations are pairwise distinct and that each
    // rule below resolves to a part which is not the longest-reaching one, so a
    // non-empty match implies a value other than `inflations[largest]` — which
    // the `assert_eq!` that follows already rejects. What it adds is the *name*
    // of the rule the returned answer is consistent with.
    //
    // It reports every rule that matches rather than the first: several of them
    // resolve to the same part — `arm` is the alphabetically first, the widest
    // and the biggest-boxed — and naming only one would be picking a winner
    // this fixture cannot separate. Which is exactly what it claims, and no
    // more: it tells each of the five apart from the *right* answer, not from
    // each other, and not from rules it does not list. `parts()[0]` is `arm`
    // here too, so a positional defect reports the same three names — the list
    // is a lead, not a verdict, and `declaration_order_is_neither_alphabetical_nor_largest_first`
    // is where that particular one is actually decided.
    let reported = placed.max_inflation();
    let index_of = |label: &str| {
        MIDDLING_LABELS
            .iter()
            .position(|candidate| *candidate == label)
            .expect("a label of this fixture")
    };
    let consistent: Vec<&str> = [
        ("alphabetically first", index_of(alphabetical[0])),
        ("alphabetically last", index_of(alphabetical[2])),
        ("widest", argmax_argmin(&widths).0),
        ("most distant", argmax_argmin(&distances).0),
        ("biggest-boxed", argmax_argmin(&boxes).0),
    ]
    .iter()
    .filter(|(_, index)| inflations[*index].total_cmp(&reported).is_eq())
    .map(|(rule, _)| *rule)
    .collect();
    assert!(
        consistent.is_empty(),
        "`max_inflation` returned {reported}, not `{}`'s {}: consistent with \
         answering for the {} part",
        MIDDLING_LABELS[largest],
        inflations[largest],
        consistent.join(" / ")
    );
    assert_eq!(
        placed.max_inflation(),
        inflations[largest],
        "`max_inflation` is `{}`'s, the longest-reach part",
        MIDDLING_LABELS[largest]
    );
}
/// The synthetic example config matches an independent `Hull` construction.
#[cfg(feature = "config")]
#[test]
fn synthetic_example_config_matches_independent_hull_fixture() {
    use GeometryProvenance::Assumed;

    let configured = auga_core::config::hull::HullSetConfig::synthetic_example()
        .unwrap()
        .build()
        .unwrap();
    let declared = &configured[0];
    let fixture = Hull::new(
        BodyId::new(7),
        "synthetic_example",
        vec![
            HullPart::new(
                "synthetic_box",
                Primitive::Box(BoxShape::new([0.10, 0.10, 0.10]).unwrap()),
                [0.0; 3],
                Rotation::identity(),
                Assumed,
            )
            .unwrap(),
        ],
        InflationPolicy::new(0.01, 0.01, 2.0).unwrap(),
    )
    .unwrap();

    assert_eq!(declared.label(), fixture.label(), "hull label drifted");
    assert_eq!(
        declared.inflation(),
        fixture.inflation(),
        "inflation policy drifted"
    );
    assert_eq!(
        declared.parts().len(),
        fixture.parts().len(),
        "part count drifted"
    );
    for (index, (from_config, direct)) in declared.parts().iter().zip(fixture.parts()).enumerate() {
        assert_eq!(
            from_config.label(),
            direct.label(),
            "part {index}: label drifted"
        );
        assert_eq!(
            from_config.primitive(),
            direct.primitive(),
            "part {index}: primitive drifted"
        );
        assert_eq!(
            from_config.offset_translation(),
            direct.offset_translation(),
            "part {index}: offset drifted"
        );
        assert_eq!(
            from_config.provenance(),
            direct.provenance(),
            "part {index}: provenance drifted"
        );
        assert!(
            from_config.offset_rotation().angle().abs() < 1.0e-15,
            "part {index}: config example rotates its offset"
        );
    }
}

/// `Hull::has_provisional_geometry` is **any part, not every part**.
///
/// A synthetic composite whose base has been measured but whose segments are still
/// specification figures *is* provisional, and the whole-hull summary must say
/// so: the method is documented as "the honest summary a consumer needs before
/// treating hull dimensions as facts". Answering `false` there is the
/// flattering direction. The all-provisional case the shipped document
/// exercises cannot see the difference — `any` and `all` agree on it — so the
/// mixed hull is the one that matters, in both part orders.
#[test]
fn a_mixed_provenance_hull_is_provisional_because_one_part_is() {
    use GeometryProvenance::{Assumed, Cad, Measured, PublishedSpec};

    let two_part = |first: GeometryProvenance, second: GeometryProvenance| -> Hull {
        Hull::new(
            body(),
            "mixed",
            vec![
                HullPart::new(
                    "first",
                    Primitive::Box(BoxShape::new([0.2, 0.2, 0.2]).unwrap()),
                    [0.0; 3],
                    Rotation::identity(),
                    first,
                )
                .unwrap(),
                HullPart::new(
                    "second",
                    Primitive::Sphere(SphereShape::new(0.1).unwrap()),
                    [0.3, 0.0, 0.0],
                    Rotation::identity(),
                    second,
                )
                .unwrap(),
            ],
            InflationPolicy::new(0.0, 0.0, InflationPolicy::MIN_K_SIGMA).unwrap(),
        )
        .unwrap()
    };

    // One provisional part is enough — in either position, so the answer is
    // neither "the first part's" nor "every part's".
    for (first, second) in [
        (Measured, PublishedSpec),
        (PublishedSpec, Measured),
        (Measured, Assumed),
        (Assumed, Measured),
        (Cad, Assumed),
        (Assumed, Cad),
    ] {
        assert!(
            two_part(first, second).has_provisional_geometry(),
            "({first:?}, {second:?}): one provisional part makes the hull provisional"
        );
    }
    // …and a hull with no provisional part at all is not provisional, whether
    // its parts were measured, taken from CAD, or one of each.
    for (first, second) in [(Measured, Measured), (Measured, Cad), (Cad, Cad)] {
        assert!(
            !two_part(first, second).has_provisional_geometry(),
            "({first:?}, {second:?}): nothing here is provisional"
        );
    }
    // The uniform case, for completeness: this is the one the shipped
    // provisional document exercises, and the one that proves nothing.
    assert!(two_part(PublishedSpec, Assumed).has_provisional_geometry());
    assert!(synthetic_composite_hull().has_provisional_geometry());
}

// --- Determinism ------------------------------------------------------------

#[test]
fn placement_is_deterministic_and_order_stable() {
    let buffer = synthetic_buffer(MARKER_ERROR_M);
    // Five parts, so "declaration order" is a property this test can actually
    // observe: on a one-part hull every ordering is the same one-item list.
    let hull = synthetic_composite_hull();
    let t = t_at(1.0 + 0.5 * H);
    let a = hull.place_at(&buffer, t).unwrap();
    for _ in 0..8 {
        assert_eq!(a, hull.place_at(&buffer, t).unwrap());
    }
    // Parts come back in declaration order, always — reversing the placement
    // loop, or sorting it, changes one of these two lists. `COMPOSITE_LABELS` is
    // (by accident of the shipped document) already lexicographic, so a *sort*
    // leaves it alone; `UNSORTED_LABELS` is neither sorted nor reverse-sorted,
    // so it detects both sorting and reversal.
    let labels: Vec<&str> = a.parts().iter().map(PlacedPart::label).collect();
    assert_eq!(labels, COMPOSITE_LABELS.to_vec());
    let unsorted = unsorted_hull().place_at(&buffer, t).unwrap();
    assert_eq!(
        unsorted
            .parts()
            .iter()
            .map(PlacedPart::label)
            .collect::<Vec<_>>(),
        UNSORTED_LABELS.to_vec()
    );
    // Not merely the labels: placed part `i` is the placement of declared
    // part `i`, offset and all.
    let pose = buffer.at(body(), t).unwrap().pose;
    for (declared, placed) in hull.parts().iter().zip(a.parts()) {
        assert_eq!(declared.label(), placed.label());
        assert!(
            dist(
                placed.center(),
                pose.transform_point(declared.offset_translation())
            ) < 1.0e-15,
            "`{}` was placed from another part's offset",
            declared.label()
        );
    }
    // The one-part hull is deterministic too.
    let one = box_hull(0.02, 0.05, 3.0).place_at(&buffer, t).unwrap();
    assert_eq!(
        one.parts()
            .iter()
            .map(PlacedPart::label)
            .collect::<Vec<_>>(),
        vec!["box"]
    );
}

/// Structural guard: hull implementation code does not depend on terrain,
/// evidence, or map-write types.
#[test]
fn hull_code_never_names_a_terrain_or_evidence_type() {
    const SOURCES: [(&str, &str); 4] = [
        ("hull/mod.rs", include_str!("../src/hull/mod.rs")),
        ("hull/place.rs", include_str!("../src/hull/place.rs")),
        (
            "hull/primitive.rs",
            include_str!("../src/hull/primitive.rs"),
        ),
        ("config/hull.rs", include_str!("../src/config/hull.rs")),
    ];
    const FORBIDDEN: [&str; 12] = [
        "GeometryObs",
        "GeometryEvidence",
        "GeometryProvider",
        "DemCell",
        "DemColumn",
        "SurfaceEstimate",
        "VoxelBlock",
        "Voxel",
        "MapStateHash",
        "ExclusionVolume",
        "DynamicsMask",
        "DynamicsPolicy",
    ];
    for (name, source) in SOURCES {
        for (number, line) in source.lines().enumerate() {
            // Scan all source text, including the embedded TOML. Only lines
            // beginning with `//` are exempt; trailing comments remain checked.
            if line.trim_start().starts_with("//") {
                continue;
            }
            for needle in FORBIDDEN {
                assert!(
                    !line.contains(needle),
                    "{name}:{}: hull code names `{needle}` — hull must not include \
                     becoming terrain or evidence",
                    number + 1
                );
            }
        }
    }

    // The TOML document really is inside the scanned region, rather than the
    // scan having walked past it.
    assert!(
        SOURCES[3].1.contains("pub const SYNTHETIC_EXAMPLE_TOML"),
        "the provisional hull document is no longer in config/hull.rs — \
         the scanner may no longer cover it"
    );

    // `include_str!` requires literal paths. Compare the explicit list with the
    // directory contents so every hull source file is covered.
    // (Integration tests run with the package root as the working directory.)
    let mut on_disk: Vec<String> = std::fs::read_dir("src/hull")
        .expect("`src/hull` relative to the auga_core package root")
        .map(|entry| {
            format!(
                "hull/{}",
                entry
                    .expect("readable directory entry")
                    .file_name()
                    .display()
            )
        })
        .collect();
    on_disk.push("config/hull.rs".to_owned());
    on_disk.sort();
    let mut listed: Vec<String> = SOURCES.iter().map(|(name, _)| (*name).to_owned()).collect();
    listed.sort();
    assert_eq!(
        listed, on_disk,
        "the source list is out of date with the hull module"
    );
}

/// A placed hull's only geometric output is a bound and a containment test.
/// It carries no height, no σ of a surface, no cell state — the things a
/// terrain product is made of.
#[test]
fn a_placed_hull_yields_only_a_bound_and_a_containment_test() {
    let buffer = synthetic_buffer(MARKER_ERROR_M);
    let hull = box_hull(0.02, 0.05, 3.0);
    let placed = hull.place_at(&buffer, t_at(1.0)).unwrap();

    // A bound in the map's own AABB type — usable for masking, and nothing
    // about it asserts that anything is *there*.
    let aabb = placed.aabb().unwrap();
    assert!(aabb.max()[2] > aabb.min()[2]);

    // The σ it carries is the *pose* σ it was inflated with, not a surface σ.
    assert!((placed.sigma_t() - buffer.at(body(), t_at(1.0)).unwrap().sigma_t.get()).abs() < 1e-18);

    // Containment answers "is this point inside the entity", never "is there
    // ground here": a point well above the hull is simply not contained, and
    // no height comes back either way.
    assert!(!placed.contains([0.0, 0.0, 10.0]));
}

/// Checks documented hull measurements and inflation arithmetic against the
/// public API and test fixtures. Coverage includes reach, circumradius,
/// separation, capsule dimensions, and the σ inflation terms.
#[test]
fn the_derived_numbers_quoted_in_this_file_are_what_f64_computes() {
    let hull = middling_hull();
    let placed = hull
        .place_at(&synthetic_buffer(MARKER_ERROR_M), t_at(1.0 + 0.5 * H))
        .unwrap();
    let policy = hull.inflation();
    let (sigma_t, sigma_r) = (placed.sigma_t(), placed.sigma_r());
    // The reach-free part of `inflation_for`, and one ulp of it. Everything the
    // comments measure in ulps is measured in ulps of this.
    let konst = policy.inflation_for(0.0, sigma_t, sigma_r);
    let ulp = konst.next_up() - konst;
    let term = |reach: f64| policy.k_sigma() * sigma_r * reach;

    // --- both hull doc tables: `|offset|`, circumradius and reach ------------
    // `unsorted_hull`'s table is the structurally identical sibling of
    // `middling_hull`'s and was checked by nothing until now.
    let check_table =
        |which: &str, parts: &[HullPart], labels: [&str; 3], rows: [(f64, f64, f64); 3]| {
            for (part, (offset, circumradius, reach)) in rows.iter().enumerate() {
                let declared = &parts[part];
                assert_eq!(
                    dist(declared.offset_translation(), [0.0; 3]).to_bits(),
                    offset.to_bits(),
                    "{which} `{}`: the doc table's |offset| is not what `f64` computes",
                    labels[part]
                );
                assert_eq!(
                    declared.primitive().circumradius().to_bits(),
                    circumradius.to_bits(),
                    "{which} `{}`: the doc table's circumradius is not what `f64` computes",
                    labels[part]
                );
                assert_eq!(
                    declared.reach().to_bits(),
                    reach.to_bits(),
                    "{which} `{}`: the doc table's reach is not what `f64` computes",
                    labels[part]
                );
            }
        };
    check_table(
        "middling_hull",
        hull.parts(),
        MIDDLING_LABELS,
        [(0.05, 0.30, 0.35), (0.25, 0.20, 0.45), (0.28, 0.05, 0.33)],
    );
    check_table(
        "unsorted_hull",
        unsorted_hull().parts(),
        UNSORTED_LABELS,
        [
            (0.25, 0.03 + 0.10, 0.38),
            (0.15, 0.14_f64.sqrt(), 0.5241657386773941),
            (0.25, 0.0089_f64.sqrt(), 0.344339811320566),
        ],
    );

    // --- the `reach() * 10.0` claim in the preconditions paragraph ----------
    // Held the same way the `* 1.0e-13` claim beside it already is: by applying
    // the scale in the test rather than to the source. Both halves of the claim
    // are asserted — the scale keeps the three reaches in order, and it still
    // moves the widest-part argmax onto the longest-reach part, because
    // `reach() - |offset|` is a difference and scaling a sum does not scale it.
    let declared_reaches: Vec<f64> = hull.parts().iter().map(HullPart::reach).collect();
    let scaled_reaches: Vec<f64> = declared_reaches.iter().map(|r| r * 10.0).collect();
    assert_eq!(
        argmax_argmin(&scaled_reaches),
        argmax_argmin(&declared_reaches),
        "`reach() * 10.0` must keep the three reaches in order: {scaled_reaches:?}"
    );
    let scaled_widths: Vec<f64> = hull
        .parts()
        .iter()
        .map(|part| part.reach() * 10.0 - dist(part.offset_translation(), [0.0; 3]))
        .collect();
    println!("reach()*10.0: reaches {scaled_reaches:?}  widths {scaled_widths:?}");
    assert_eq!(
        argmax_argmin(&scaled_widths).0,
        argmax_argmin(&declared_reaches).0,
        "`reach() * 10.0` must move the widest-part argmax onto the longest-reach \
         part — that is what fires the precondition: {scaled_widths:?}"
    );

    // --- the squat-vs-slender capsule: same sum, one ulp apart ---------------
    assert_eq!((0.25_f64 + 0.05).to_bits(), (0.30_f64).to_bits());
    assert_eq!((0.10_f64 + 0.20).to_bits(), (0.30_f64).next_up().to_bits());

    // --- the reach-defect paragraph, under the `* 1.0e-13` it names ----------
    let scaled: Vec<f64> = placed
        .parts()
        .iter()
        .map(|part| policy.inflation_for(part.reach() * 1.0e-13, sigma_t, sigma_r))
        .collect();
    for (part, label) in MIDDLING_LABELS.iter().enumerate() {
        let ulps = term(placed.parts()[part].reach() * 1.0e-13) / ulp;
        assert!(
            ulps > 1.0,
            "`{label}`: the *term* must stay above one ulp — that it does not is \
             the claim the comment used to make and measurement refuted: {ulps}"
        );
        assert!(
            (3.0..5.0).contains(&ulps),
            "`{label}`: the comment says three to five ulps, `f64` says {ulps}"
        );
    }
    assert_eq!(
        scaled[0].to_bits(),
        scaled[2].to_bits(),
        "`arm` and `wheel` must land on one value under the scale"
    );
    assert_ne!(
        scaled[1].to_bits(),
        scaled[0].to_bits(),
        "`dome` must stay separate under the scale"
    );
    let gap = |a: usize, b: usize| {
        (term(placed.parts()[a].reach() * 1.0e-13) - term(placed.parts()[b].reach() * 1.0e-13))
            .abs()
            / ulp
    };
    assert!(gap(0, 2) < 1.0, "`arm`↔`wheel` gap: {} ulps", gap(0, 2));
    assert!(gap(1, 0) > 1.0, "`dome`↔`arm` gap: {} ulps", gap(1, 0));
    assert!(gap(1, 2) > 1.0, "`dome`↔`wheel` gap: {} ulps", gap(1, 2));

    // --- the shortfall paragraph, on the unmutated fixture -------------------
    // `arm` is the alphabetically first part, `dome` the longest-reaching: the
    // pair the paragraph is about, and the only pair for which "shortfall" means
    // an under-report.
    let (arm, dome) = (&placed.parts()[0], &placed.parts()[1]);
    let computed = dome.inflation() - arm.inflation();
    // `k·σ_r·Δreach` as the comment writes it: one product of the reach
    // *difference*. The shortfall the code computes is the difference of the two
    // rounded *inflations*; over the reals those are the same number and in `f64`
    // they are not, which is the whole point of the sentence being pinned — so the
    // pin has to compute the one it names.
    let product = policy.k_sigma() * sigma_r * (dome.reach() - arm.reach());
    assert_ne!(
        computed.to_bits(),
        product.to_bits(),
        "the computed shortfall and `k·σ_r·Δreach` must differ, or the comment \
         claiming they are not the same number is wrong"
    );
    // Integer timestamp deltas give α = 5,000,000 / 10,000,000 = 1/2
    // exactly here. With that σ_r, the product of the reach difference and
    // the difference of the two reach terms happen to be bitwise equal.
    // The rounded full-inflation difference above remains a distinct value.
    assert_eq!(
        product.to_bits(),
        (term(dome.reach()) - term(arm.reach())).to_bits(),
        "`k·σ_r·Δreach` and the difference of the two terms coincide at α = 1/2"
    );
    // The magnitude that tells the two readings of "the two" apart: the
    // inflations themselves, against the two ways of writing their difference.
    let inflations_apart = computed / ulp;
    assert!(
        (1.0e13..1.1e13).contains(&inflations_apart),
        "the comment says the two inflations are about 1.054e13 ulps apart; \
         `f64` says {inflations_apart:e}"
    );
    let apart = (computed - product).abs() / ulp;
    println!(
        "shortfall versus product: {apart} ulp; product bits {}",
        product.to_bits()
    );
    assert!(
        (0.2..0.3).contains(&apart),
        "the comment says about a quarter of an ulp apart; `f64` says {apart}"
    );

    // --- the distinctness precondition's own worked case ---------------------
    let (near, far) = (0.44999999999999996_f64, 0.45_f64);
    assert!(
        (5.5e-17..5.6e-17).contains(&(far - near)),
        "the comment calls these reaches 5.5e-17 apart; they are {} apart",
        far - near
    );
    assert_eq!(
        policy.inflation_for(near, sigma_t, sigma_r).to_bits(),
        policy.inflation_for(far, sigma_t, sigma_r).to_bits(),
        "reaches that close must land on one inflation"
    );
}

/// [`Primitive::extent_along`] is the support function `max over p in S of
/// ⟨row, p⟩` for **any** direction, not only a unit rotation-matrix row: the
/// value scales linearly with `row` for every shape. The expected values are the closed-form support of each shape, computed
/// here from the shape's dimensions rather than through `extent_along`.
#[test]
fn extent_along_scales_with_a_non_unit_row() {
    let (r, h) = (0.05, 0.20);
    let row = [0.6, 0.0, 0.8]; // unit
    for scale in [0.5_f64, 1.0, 2.0, 3.0] {
        let scaled = row.map(|c| c * scale);
        let cases = [
            (
                "capsule",
                Primitive::Capsule(CapsuleShape::new(r, h).unwrap()),
                scale * (0.8 * h + r),
            ),
            (
                "sphere",
                Primitive::Sphere(SphereShape::new(r).unwrap()),
                scale * r,
            ),
            (
                "cylinder",
                Primitive::Cylinder(CylinderShape::new(r, h).unwrap()),
                scale * (0.6 * r + 0.8 * h),
            ),
            (
                "box",
                Primitive::Box(BoxShape::new([r, r, h]).unwrap()),
                scale * (0.6 * r + 0.8 * h),
            ),
        ];
        for (name, shape, want) in cases {
            let got = shape.extent_along(scaled);
            assert!(
                (got - want).abs() <= 1e-12,
                "{name} at |row| = {scale}: extent_along = {got}, support = {want}"
            );
        }
    }
}
