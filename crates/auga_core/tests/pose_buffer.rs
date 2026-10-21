//! Ground truth is closed-form (a straight constant-velocity path and an
//! exact circle), so interpolation error is known to the arithmetic. The
//! σ-bounds-error test quotes the measured curvature error against the
//! reported σ; the mount test hand-works the composition and the uncertainty
//! quadrature.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "tests may panic on violated preconditions"
)]

use auga_core::{
    Body, BodyId, Covariance6, Duration, Pose, PoseBuffer, PoseError, PoseSample, PoseSource,
    PositiveFinite, Rotation, Sensor, SensorMount, SourceId, Timestamp, World, sensor_pose_at,
};

const BODY: u32 = 7;

fn body() -> BodyId {
    BodyId::new(BODY)
}

fn t_ms(ms: f64) -> Timestamp {
    Timestamp::from_nanos((ms * 1.0e6) as i64)
}

/// A sample for `body()` at `stamp` with the given world translation and
/// rotation, zero marker residual.
fn sample(
    stamp: Timestamp,
    translation: [f64; 3],
    rotation: Rotation,
) -> auga_core::RigidBodySample {
    auga_core::RigidBodySample {
        body: body(),
        stamp,
        pose: Pose::<Body, World>::from_parts(body(), (), translation, rotation),
        mean_marker_error: 0.0,
    }
}

fn rot_z(angle: f64) -> Rotation {
    Rotation::from_axis_angle([0.0, 0.0, 1.0], angle).unwrap()
}

/// A robust orientation-difference metric (radians-scale): the largest
/// displacement the two rotations induce on the unit basis vectors. For a
/// small difference Δθ this is ≈ Δθ, and — unlike `2·acos(|⟨qa,qb⟩|)` — it
/// stays accurate near zero (no `acos`-of-almost-one precision loss).
fn rot_error(a: &Rotation, b: &Rotation) -> f64 {
    let mut worst = 0.0_f64;
    for v in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
        worst = worst.max(dist(a.rotate_vector(v), b.rotate_vector(v)));
    }
    worst
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

// --- Interpolation recovers a closed-form path ---

#[test]
fn interpolation_recovers_linear_path_and_constant_rate_slerp() {
    // Straight line at 0.3 m/s along +x; constant yaw rate 1 rad/s about +z.
    // Both are exactly recoverable: lerp is exact on a line, SLERP is exact
    // for constant angular velocity.
    let v = 0.3;
    let omega = 1.0;
    let mut buf = PoseBuffer::new();
    for i in 0..6 {
        let ms = f64::from(i) * 10.0;
        let secs = ms / 1000.0;
        buf.ingest(sample(t_ms(ms), [v * secs, 0.0, 0.0], rot_z(omega * secs)))
            .expect("valid pose sample");
    }

    // Query strictly between samples (t = 25 ms).
    let query = t_ms(25.0);
    let secs = 0.025;
    let ans = buf.at(body(), query).expect("interior query answered");
    assert!(ans.interpolated, "an interior instant is interpolated");

    let truth_pos = [v * secs, 0.0, 0.0];
    let truth_rot = rot_z(omega * secs);
    let pos_err = dist(ans.pose.translation(), truth_pos);
    let ang_err = rot_error(&ans.pose.rotation(), &truth_rot);
    assert!(pos_err < 1e-9, "linear lerp is exact, got {pos_err:e} m");
    assert!(
        ang_err < 1e-9,
        "constant-rate SLERP is exact, got {ang_err:e} rad"
    );

    // σ is strictly positive even though the recovery is exact.
    assert!(ans.sigma_t.get() > 0.0 && ans.sigma_r.get() > 0.0);
}

#[test]
fn tiny_angle_slerp_preserves_fractional_rotation_and_unit_norm() {
    // Interpolation can drift slightly from unit norm, so the norm assertion bounds the
    // drift rather than asserting its absence, against θ²/8 plus eight
    // binary64 epsilons: a conservative ceiling, four times a chord
    // interpolation's midpoint deficit of about θ²/32. The angle assertion
    // is the tight one.

    let axis = [1.0, 2.0, 3.0];
    let angle = 1.0e-6;
    let fractions = [0.125, 0.25, 0.5, 0.75, 0.875];
    let angle_bound = 8.0 * f64::EPSILON;
    let norm_bound = angle * angle / 8.0 + 8.0 * f64::EPSILON;

    let mut buf = PoseBuffer::new();
    buf.ingest(sample(t_ms(0.0), [0.0; 3], Rotation::identity()))
        .expect("valid pose sample");
    buf.ingest(sample(
        t_ms(10.0),
        [0.0; 3],
        Rotation::from_axis_angle(axis, angle).unwrap(),
    ))
    .expect("valid pose sample");

    for fraction in fractions {
        let ans = buf
            .at(body(), t_ms(10.0 * fraction))
            .expect("interior tiny-angle query answered");
        assert!(ans.interpolated, "fraction {fraction} is interior");

        let relative = ans.pose.rotation();
        let [w, x, y, z] = relative.quaternion();
        let norm = (w * w + x * x + y * y + z * z).sqrt();
        assert!(
            (norm - 1.0).abs() <= norm_bound,
            "angle {angle:e}, fraction {fraction}: quaternion norm {norm:.17e}"
        );

        // Use atan2 of the vector/scalar parts; `Rotation::angle()` loses
        // small angles when `acos(w)` rounds `w` to one.
        let actual_angle = 2.0 * (x * x + y * y + z * z).sqrt().atan2(w.abs());
        let expected_angle = fraction * angle;
        assert!(
            (actual_angle - expected_angle).abs() <= angle_bound,
            "angle {angle:e}, fraction {fraction}: got {actual_angle:.17e}, expected {expected_angle:.17e}, quaternion {relative:?}"
        );
    }
}

#[test]
fn exact_sample_instant_is_not_interpolated() {
    let mut buf = PoseBuffer::new();
    for i in 0..4 {
        let ms = f64::from(i) * 10.0;
        buf.ingest(sample(
            t_ms(ms),
            [f64::from(i), 0.0, 0.0],
            Rotation::identity(),
        ))
        .expect("valid pose sample");
    }
    let ans = buf.at(body(), t_ms(20.0)).expect("exact hit answered");
    assert!(
        !ans.interpolated,
        "an exact sample instant is not interpolated"
    );
    assert!((ans.pose.translation()[0] - 2.0).abs() < 1e-12);
}

#[test]
fn out_of_order_samples_are_sorted_before_interpolation() {
    let mut buf = PoseBuffer::new().with_motion_envelope(
        PositiveFinite::new(0.5).unwrap(),
        PositiveFinite::new(0.1).unwrap(),
        PositiveFinite::new(50.0).unwrap(),
        PositiveFinite::new(0.1).unwrap(),
    );
    // Deliver the middle sample late. Its insertion must preserve timestamp
    // order so a query between it and the final sample uses the right bracket.
    buf.ingest(sample(t_ms(0.0), [0.0, 0.0, 0.0], Rotation::identity()))
        .expect("valid pose sample");
    buf.ingest(sample(t_ms(20.0), [0.002, 0.0, 0.0], Rotation::identity()))
        .expect("valid pose sample");
    buf.ingest(sample(t_ms(10.0), [0.003, 0.0, 0.0], Rotation::identity()))
        .expect("valid pose sample");

    let ans = buf.at(body(), t_ms(15.0)).expect("interior query answered");
    assert!(ans.interpolated);
    assert!(
        (ans.pose.translation()[0] - 0.0025).abs() < 1e-12,
        "late sample must be inserted by timestamp, got {:?}",
        ans.pose.translation(),
    );
}

// --- Extrapolation past the bound returns Err ---

#[test]
fn extrapolation_past_the_bound_is_refused() {
    let mut buf = PoseBuffer::new().with_max_extrapolation(Duration::from_millis(20));
    for i in 0..5 {
        let ms = f64::from(i) * 10.0; // 0..40 ms
        buf.ingest(sample(
            t_ms(ms),
            [0.3 * ms / 1000.0, 0.0, 0.0],
            Rotation::identity(),
        ))
        .expect("valid pose sample");
    }
    // 21 ms past the last sample (40 ms) exceeds the 20 ms bound.
    let err = buf
        .at(body(), t_ms(61.0))
        .expect_err("past-bound query refused");
    assert_eq!(err, PoseError::Extrapolation);

    // Just inside the bound is answered (constant-velocity extrapolation).
    let ok = buf
        .at(body(), t_ms(55.0))
        .expect("within-bound extrapolation answered");
    assert!(ok.interpolated);
    // A straight path extrapolates exactly; σ still strictly positive.
    assert!((ok.pose.translation()[0] - 0.3 * 0.055).abs() < 1e-9);
    assert!(ok.sigma_t.get() > 0.0);
}

#[test]
fn unknown_body_is_reported_not_guessed() {
    let mut buf = PoseBuffer::new();
    buf.ingest(sample(t_ms(0.0), [0.0; 3], Rotation::identity()))
        .expect("valid pose sample");
    let other = BodyId::new(99);
    assert_eq!(
        buf.at(other, t_ms(0.0)).expect_err("unknown body refused"),
        PoseError::UnknownBody(other),
    );
}

// --- Reported σ bounds the actual interpolation error ---

#[test]
fn reported_sigma_bounds_the_curvature_interpolation_error() {
    // A circle of radius 1 m at 2 rad/s, sampled coarsely at 10 Hz (100 ms).
    // The mid-interval linear interpolation misses the arc by a non-trivial
    // sagitta; the reported σ_t must bound that miss.
    let r = 1.0;
    let omega = 2.0;
    let h_ms = 100.0;
    // Declared truthfully: this body really does travel at `ω·R` m/s and
    // accelerate at `ω²·R` m/s² (centripetal), and never rotates.
    let mut buf = PoseBuffer::new()
        .with_max_extrapolation(Duration::from_millis(200))
        .with_motion_envelope(
            PositiveFinite::new(1.05 * omega * r).unwrap(),
            PositiveFinite::new(1e-6).unwrap(),
            PositiveFinite::new(1.05 * omega * omega * r).unwrap(),
            PositiveFinite::new(1e-6).unwrap(),
        );
    for i in 0..5 {
        let ms = f64::from(i) * h_ms;
        let theta = omega * (ms / 1000.0);
        buf.ingest(sample(
            t_ms(ms),
            [r * theta.cos(), r * theta.sin(), 0.0],
            Rotation::identity(),
        ))
        .expect("valid pose sample");
    }

    // Midpoint of the interval [100 ms, 200 ms] → t = 150 ms.
    let query = t_ms(150.0);
    let ans = buf
        .at(body(), query)
        .expect("interior circle query answered");
    assert!(ans.interpolated);

    let theta_true = omega * 0.150;
    let truth = [r * theta_true.cos(), r * theta_true.sin(), 0.0];
    let actual_error = dist(ans.pose.translation(), truth);
    let reported_sigma = ans.sigma_t.get();

    // The error must be genuinely non-trivial (this is a curved case, not a
    // near-straight one) and the reported σ must bound it.
    assert!(
        actual_error > 3e-3,
        "curvature error should be non-trivial, got {actual_error:e} m",
    );
    assert!(
        reported_sigma >= actual_error,
        "reported σ_t {reported_sigma:e} m must bound interpolation error {actual_error:e} m",
    );
    // And not absurdly loose — within one order of magnitude.
    assert!(
        reported_sigma < 10.0 * actual_error,
        "σ_t {reported_sigma:e} should be a tight-ish bound on {actual_error:e}",
    );
    // Printed evidence (see with --nocapture).
    println!(
        "curvature interpolation: actual error = {:.4} mm, reported σ_t = {:.4} mm",
        actual_error * 1e3,
        reported_sigma * 1e3,
    );
}

// --- σ bounds the error at every inter-sample displacement ---

/// The sweep of inter-sample angular displacements, radians. Everything past
/// `π` is the grossly under-sampled regime where the *folded* displacement
/// the samples reveal (`2·acos|q₀·q₁| ∈ [0, π]`) is no longer the true one.
const SWEEP_RAD: [f64; 7] = [
    0.2,
    core::f64::consts::FRAC_PI_2,
    core::f64::consts::PI,
    3.4,
    4.0,
    5.0,
    core::f64::consts::TAU - 0.1,
];

/// Sample spacing for the sweep, seconds.
const SWEEP_H_S: f64 = 0.02;

/// Arc radius for the sweep, metres.
const SWEEP_R_M: f64 = 1.0;

/// The true geodesic rotation error between two orientations, radians —
/// `2·acos(|⟨qa, qb⟩|) ∈ [0, π]`. Unlike the basis-displacement metric used
/// elsewhere in this file (a *chord*, always `≤ 2`), this is the actual
/// angle, so asserting `σ_r ≥ this` is the strictly stronger claim.
fn rot_angle_error(a: &Rotation, b: &Rotation) -> f64 {
    let (qa, qb) = (a.quaternion(), b.quaternion());
    let dot: f64 = (0..4).map(|k| qa[k] * qb[k]).sum();
    2.0 * dot.abs().min(1.0).acos()
}

/// Fills a buffer with `n` samples of a circular arc of radius
/// [`SWEEP_R_M`], stepping `dtheta` radians every [`SWEEP_H_S`] seconds. The
/// body yaws with the arc when `rotating`, otherwise it holds identity — the
/// second case isolates *translational* curvature, with no orientation
/// evidence to corroborate it.
fn sweep_buffer(dtheta: f64, rotating: bool, envelope_margin: f64) -> PoseBuffer {
    let omega = dtheta / SWEEP_H_S;
    // The envelope is *declared*, and here it is declared truthfully: this
    // body really does travel at `omega·R` m/s and rotate at `omega` rad/s.
    let max_speed = PositiveFinite::new(envelope_margin * omega.abs() * SWEEP_R_M).unwrap();
    let max_rate = PositiveFinite::new(if rotating {
        envelope_margin * omega.abs()
    } else {
        1e-6 // a body declared (truthfully) not to rotate
    })
    .unwrap();
    // …and it really does accelerate at the centripetal `ω²·R` m/s², with a
    // *constant* rotation rate (so its angular acceleration is genuinely 0).
    let max_accel = PositiveFinite::new(envelope_margin * omega * omega * SWEEP_R_M).unwrap();
    let max_ang_accel = PositiveFinite::new(1e-6).unwrap();
    let mut buf = PoseBuffer::new()
        .with_max_extrapolation(Duration::from_millis(20))
        .with_motion_envelope(max_speed, max_rate, max_accel, max_ang_accel);
    for i in 0..6 {
        let secs = f64::from(i) * SWEEP_H_S;
        let theta = omega * secs;
        buf.ingest(sample(
            t_ms(secs * 1000.0),
            [SWEEP_R_M * theta.cos(), SWEEP_R_M * theta.sin(), 0.0],
            if rotating {
                rot_z(theta)
            } else {
                Rotation::identity()
            },
        ))
        .expect("valid pose sample");
    }
    buf
}

/// **The killing test.** The reported σ must bound the *true* interpolation
/// error at every inter-sample displacement — not just the small ones.
///
/// A curvature estimate taken from the samples themselves aliases in lockstep
/// with the lerp: on a uniformly sampled circle it made the reported σ_t
/// exactly `R·sin²(Δθ/2)` against a true miss of `R·(1 − cos(Δθ/2))`, i.e. a
/// margin of `1 + cos(Δθ/2)` that reaches 1.0 at Δθ = π and goes **below 1
/// (optimistic) past it** — 0.20 at Δθ = 5 rad. Nothing refused that regime,
/// because `max_extrapolation` bounds *time*, not displacement.
///
/// This sweeps Δθ across that regime on an exact circular arc with a closed
/// form for the truth, and asserts `σ ≥ error` at three interior fractions of
/// every bracket, for translation **and** rotation, both with the body yawing
/// along the arc and with it held still (translational curvature alone).
#[test]
fn reported_sigma_bounds_the_error_at_every_inter_sample_displacement() {
    for rotating in [true, false] {
        for &dtheta in &SWEEP_RAD {
            // A truthful declaration, with 5% margin (an envelope is a claim
            // about the body; the honest one contains its motion).
            let buf = sweep_buffer(dtheta, rotating, 1.05);
            let omega = dtheta / SWEEP_H_S;
            for alpha in [0.01_f64, 0.25, 0.5, 0.75, 0.99] {
                // Interior of the bracket [2·h, 3·h] — a triple exists on
                // both sides, so the curvature model is fully informed.
                let secs = (2.0 + alpha) * SWEEP_H_S;
                let ans = buf
                    .at(body(), t_ms(secs * 1000.0))
                    .expect("a bracket inside a truthfully declared envelope is answered");
                assert!(ans.interpolated);

                let theta = omega * secs;
                let truth_pos = [SWEEP_R_M * theta.cos(), SWEEP_R_M * theta.sin(), 0.0];
                let truth_rot = if rotating {
                    rot_z(theta)
                } else {
                    Rotation::identity()
                };
                let err_t = dist(ans.pose.translation(), truth_pos);
                let err_r = rot_angle_error(&ans.pose.rotation(), &truth_rot);

                // σ_r = π is *attained* in the wrapped regime (π is the
                // diameter of SO(3), and a half-bracket of a wrapped turn
                // misses by exactly that), so compare with a float slack.
                assert!(
                    ans.sigma_t.get() >= err_t - 1e-12,
                    "rotating={rotating} Δθ={dtheta:.4} α={alpha}: σ_t {:e} m is BELOW the true \
                     interpolation error {err_t:e} m",
                    ans.sigma_t.get(),
                );
                assert!(
                    ans.sigma_r.get() >= err_r - 1e-9,
                    "rotating={rotating} Δθ={dtheta:.4} α={alpha}: σ_r {:e} rad is BELOW the true \
                     rotational error {err_r:e} rad",
                    ans.sigma_r.get(),
                );
                if (alpha - 0.5).abs() < 1e-12 {
                    println!(
                        "rotating={rotating} Δθ={dtheta:.4} rad: err_t={err_t:.6} m σ_t={:.6} m \
                         (σ/err={:.3}) | err_r={err_r:.6} rad σ_r={:.6} rad",
                        ans.sigma_t.get(),
                        ans.sigma_t.get() / err_t,
                        ans.sigma_r.get(),
                    );
                }
            }

            // The same guarantee on the *extrapolation* side: half a sample
            // period past the last sample (the last sample sits at 5·h).
            let secs = 5.5 * SWEEP_H_S;
            let ans = buf
                .at(body(), t_ms(secs * 1000.0))
                .expect("within-bound extrapolation answered");
            let theta = omega * secs;
            let truth_pos = [SWEEP_R_M * theta.cos(), SWEEP_R_M * theta.sin(), 0.0];
            let truth_rot = if rotating {
                rot_z(theta)
            } else {
                Rotation::identity()
            };
            let err_t = dist(ans.pose.translation(), truth_pos);
            let err_r = rot_angle_error(&ans.pose.rotation(), &truth_rot);
            assert!(
                ans.sigma_t.get() >= err_t - 1e-12,
                "rotating={rotating} Δθ={dtheta:.4} extrapolated: σ_t {:e} m is BELOW the true \
                 extrapolation error {err_t:e} m",
                ans.sigma_t.get(),
            );
            assert!(
                ans.sigma_r.get() >= err_r - 1e-9,
                "rotating={rotating} Δθ={dtheta:.4} extrapolated: σ_r {:e} rad is BELOW the true \
                 extrapolation error {err_r:e} rad",
                ans.sigma_r.get(),
            );
            println!(
                "rotating={rotating} Δθ={dtheta:.4} rad EXTRAP: err_t={err_t:.6} m \
                 σ_t={:.6} m | err_r={err_r:.6} rad σ_r={:.6} rad",
                ans.sigma_t.get(),
                ans.sigma_r.get(),
            );
        }
    }
}

/// Falsification, one limit at a time. σ is conditional on the *declared*
/// envelope, so every limit the data can contradict must be checked — and a
/// contradiction must be a refusal, never an answer computed against an
/// assumption the samples have already disproved.
///
/// Four cases, one per declared limit, each with a matching control that
/// differs only in staying inside it. All four report [`PoseError::Gap`]:
/// the same cause (this stretch of history is not one continuous track
/// inside the declaration) reported with one meaning, on the interpolation
/// **and** the extrapolation path alike.
#[test]
fn a_bracket_that_falsifies_a_declared_limit_is_refused_not_guessed() {
    // Four samples 20 ms apart of a motion that violates exactly one declared
    // limit; `which` selects the limit and `wide` is the value that makes the
    // declaration true again. Motions, in order:
    //   0 speed             — 1 m per 20 ms = 50 m/s   vs a declared 10 m/s
    //   1 angular rate      — 1 rad per 20 ms = 50 rad/s vs a declared 10
    //   2 acceleration      — p = 100·t² ⇒ |p̈| = 200 m/s² vs a declared 50
    //   3 angular accel     — yaw = 10·t² ⇒ |ω̇| = 20 rad/s² vs a declared 0.1
    //                          (steps stay at 0.02 rad, so the rate limit,
    //                           declared 2 rad/s, is not what fires)
    let motion = |which: usize, i: i32| -> ([f64; 3], Rotation) {
        let t = f64::from(i) * SWEEP_H_S;
        match which {
            0 => ([f64::from(i), 0.0, 0.0], Rotation::identity()),
            1 => ([0.0; 3], rot_z(f64::from(i))),
            2 => ([100.0 * t * t, 0.0, 0.0], Rotation::identity()),
            _ => ([0.0; 3], rot_z(10.0 * t * t)),
        }
    };
    let declared: [[f64; 4]; 4] = [
        [10.0, 10.0, 1e4, 1e4],
        [10.0, 10.0, 1e4, 1e4],
        [1e4, 1e4, 50.0, 1e6],
        [1e4, 2.0, 1e6, 0.1],
    ];
    let names = [
        "max_speed",
        "max_angular_rate",
        "max_acceleration",
        "max_angular_acceleration",
    ];
    let wide = [100.0, 100.0, 1e4, 100.0];

    for which in 0..4 {
        let limit = names[which];
        let build = |e: [f64; 4]| {
            let mut buf = PoseBuffer::new()
                .with_max_extrapolation(Duration::from_millis(20))
                .with_motion_envelope(
                    PositiveFinite::new(e[0]).unwrap(),
                    PositiveFinite::new(e[1]).unwrap(),
                    PositiveFinite::new(e[2]).unwrap(),
                    PositiveFinite::new(e[3]).unwrap(),
                );
            for i in 0..4 {
                let (p, r) = motion(which, i);
                buf.ingest(sample(t_ms(f64::from(i) * SWEEP_H_S * 1000.0), p, r))
                    .expect("valid pose sample");
            }
            buf
        };
        // Interpolation inside the bracket [h, 2h] and extrapolation past the
        // last sample both refuse, with the same variant.
        let tight = build(declared[which]);
        let interior = t_ms(1.5 * SWEEP_H_S * 1000.0);
        let beyond = t_ms(3.5 * SWEEP_H_S * 1000.0);
        assert_eq!(
            tight.at(body(), interior).map(|_| ()),
            Err(PoseError::Gap),
            "{limit}: an interior query over a bracket that falsifies the declaration must refuse",
        );
        assert_eq!(
            tight.at(body(), beyond).map(|_| ()),
            Err(PoseError::Gap),
            "{limit}: an extrapolation anchored on a falsifying interval must refuse",
        );
        // The control: widen exactly the falsified limit and both are answered.
        let mut loosened = declared[which];
        loosened[which] = wide[which];
        let loose = build(loosened);
        assert!(
            loose.at(body(), interior).is_ok(),
            "{limit}: widening the one falsified limit must make the query answerable",
        );
        assert!(
            loose.at(body(), beyond).is_ok(),
            "{limit}: …on the extrapolation side too",
        );
    }
}

/// A triple whose halves straddle a tracking dropout describes two motions,
/// not one, so it is **not** evidence about either — it must neither refuse a
/// good bracket or understate σ.
#[test]
fn a_gap_straddling_triple_neither_refuses_nor_understates() {
    // Two contiguous runs of a circular arc, separated by an 80 ms dropout,
    // with the second run displaced so the straddling "interval" looks like a
    // wild acceleration. The brackets *inside* each run stay answerable and
    // their σ still bounds the truth.
    let omega = 5.0_f64;
    let a_max = 1.05 * omega * omega * SWEEP_R_M;
    let mut buf = PoseBuffer::new()
        .with_max_extrapolation(Duration::from_millis(20))
        .with_motion_envelope(
            PositiveFinite::new(1.05 * omega * SWEEP_R_M).unwrap(),
            PositiveFinite::new(1e-6).unwrap(),
            PositiveFinite::new(a_max).unwrap(),
            PositiveFinite::new(1e-6).unwrap(),
        );
    let arc = |secs: f64| {
        let theta = omega * secs;
        [SWEEP_R_M * theta.cos(), SWEEP_R_M * theta.sin(), 0.0]
    };
    let stamps_ms = [0.0, 20.0, 40.0, 120.0, 140.0, 160.0];
    for &ms in &stamps_ms {
        buf.ingest(sample(t_ms(ms), arc(ms / 1000.0), Rotation::identity()))
            .expect("valid pose sample");
    }
    // Inside the dropout: refused.
    assert_eq!(
        buf.at(body(), t_ms(80.0)).expect_err("inside the dropout"),
        PoseError::Gap,
    );
    // The bracket ending at the dropout, and the one starting after it, are
    // both answered — the straddling triple is skipped, not used to refuse.
    for &(ms, label) in &[(30.0_f64, "before the dropout"), (130.0, "after it")] {
        let ans = buf
            .at(body(), t_ms(ms))
            .unwrap_or_else(|e| panic!("bracket {label} must stay answerable, got {e:?}"));
        let err_t = dist(ans.pose.translation(), arc(ms / 1000.0));
        assert!(
            ans.sigma_t.get() >= err_t,
            "{label}: σ_t {:e} m below the true error {err_t:e} m",
            ans.sigma_t.get(),
        );
        // …and σ is the same as it would be with no dropout anywhere near,
        // i.e. the straddling triple did not shrink it.
        let expected = 2.0 * 0.5 * a_max * 0.01 * 0.01;
        assert!(
            (ans.sigma_t.get() - expected).abs() < 1e-12,
            "{label}: σ_t {:e} is not the declaration-derived {expected:e}",
            ans.sigma_t.get(),
        );
    }
}

/// Why the envelope has to be *declared* rather than inferred: a body going
/// `2π − 0.1` rad per sample and one going `0.1` rad per sample the other way
/// deposit the **same samples**, while their true mid-bracket misses differ by
/// three orders of magnitude. No σ computed from the samples alone can bound
/// both, so the buffer states the assumption instead of hiding it.
#[test]
fn a_wrapped_arc_is_indistinguishable_from_a_slow_one_in_the_samples() {
    let fast = sweep_buffer(core::f64::consts::TAU - 0.1, true, 1.05);
    let slow = sweep_buffer(-0.1, true, 1.05);
    for i in 0..6 {
        let t = t_ms(f64::from(i) * SWEEP_H_S * 1000.0);
        let a = fast.at(body(), t).expect("sample instant");
        let b = slow.at(body(), t).expect("sample instant");
        assert!(
            dist(a.pose.translation(), b.pose.translation()) < 1e-12,
            "sample {i}: the two trajectories deposit the same positions",
        );
        assert!(
            rot_angle_error(&a.pose.rotation(), &b.pose.rotation()) < 1e-12,
            "sample {i}: the two trajectories deposit the same orientations",
        );
    }
    // Same samples, wildly different truth at mid-bracket: 2R vs R·0.00125.
    let miss_fast = SWEEP_R_M * (1.0 - ((core::f64::consts::TAU - 0.1) / 2.0).cos());
    let miss_slow = SWEEP_R_M * (1.0 - (0.1_f64 / 2.0).cos());
    assert!(miss_fast > 1000.0 * miss_slow);
}

// --- Must-not: no lerp across a dropout -------------------------------------

#[test]
fn query_inside_a_dropout_is_a_gap_never_a_lerp() {
    let mut buf = PoseBuffer::new().with_max_extrapolation(Duration::from_millis(20));
    // A contiguous run 0..20 ms, then a dropout, then samples from 100 ms.
    // Positions are metres at 1 m/s (`ms / 1000`): a physical body, so the
    // buffer's displacement guard has no reason to fire and the *time* gap is
    // the only thing under test.
    for i in 0..3 {
        let ms = f64::from(i) * 10.0;
        buf.ingest(sample(
            t_ms(ms),
            [ms / 1000.0, 0.0, 0.0],
            Rotation::identity(),
        ))
        .expect("valid pose sample");
    }
    for i in 0..3 {
        let ms = 100.0 + f64::from(i) * 10.0;
        buf.ingest(sample(
            t_ms(ms),
            [ms / 1000.0, 0.0, 0.0],
            Rotation::identity(),
        ))
        .expect("valid pose sample");
    }
    // The 80 ms gap (20 ms → 100 ms) far exceeds the 20 ms bound → Gap.
    assert_eq!(
        buf.at(body(), t_ms(50.0)).expect_err("inside dropout"),
        PoseError::Gap,
    );
    // A normal 10 ms interval inside a contiguous run still interpolates.
    assert!(buf.at(body(), t_ms(5.0)).unwrap().interpolated);
}

// --- Mount composition and uncertainty quadrature ---

fn cov6_diag(d: [f64; 6]) -> Covariance6 {
    let mut m = [0.0; 36];
    for (i, v) in d.iter().enumerate() {
        m[i * 6 + i] = *v;
    }
    Covariance6::from_row_major(m).unwrap()
}

#[test]
fn mount_composition_and_uncertainty_are_hand_verified() {
    // Body pose at the query instant (exact sample hit so the composition is
    // clean): translation [1, 2, 0], yaw +90° about z.
    let body_pos = [1.0, 2.0, 0.0];
    let mut buf = PoseBuffer::new();
    // mean_marker_error 0.01 m → the exact-hit sample reports σ_t = 0.01.
    let s = auga_core::RigidBodySample {
        body: body(),
        stamp: t_ms(0.0),
        pose: Pose::<Body, World>::from_parts(
            body(),
            (),
            body_pos,
            rot_z(core::f64::consts::FRAC_PI_2),
        ),
        mean_marker_error: 0.01,
    };
    buf.ingest(s).expect("valid pose sample");

    // Mount: sensor 3 cm forward, 30 cm up, identity mount rotation.
    let sensor = SourceId::new(2);
    let lever = [0.1, 0.0, 0.3];
    let mount = SensorMount {
        sensor,
        body: body(),
        body_from_sensor: Pose::<Sensor, Body>::from_parts(
            sensor,
            body(),
            lever,
            Rotation::identity(),
        ),
        // Isotropic mount extrinsics: σ 2 mm translation, 1 mrad rotation.
        covariance: cov6_diag([4e-6, 4e-6, 4e-6, 1e-6, 1e-6, 1e-6]),
    };

    let clock = PositiveFinite::new(0.005_f64).unwrap(); // 5 ms clock σ
    let (pose, unc) = sensor_pose_at(&mount, &buf, t_ms(0.0), clock).expect("resolves");

    // Hand-computed sensor world position: R_z(90°)·[0.1,0,0.3] + [1,2,0].
    // R_z(90°)·(x,y,z) = (-y, x, z) ⇒ (0, 0.1, 0.3); + [1,2,0] = [1, 2.1, 0.3].
    let p = pose.translation();
    assert!(
        dist(p, [1.0, 2.1, 0.3]) < 1e-12,
        "sensor world position, got {p:?}"
    );
    assert_eq!(
        pose.from_instance(),
        auga_core::FrameInstance::Sensor(sensor)
    );
    assert_eq!(pose.to_instance(), auga_core::FrameInstance::World);

    // --- pose_covariance ---
    // σ_t = 0.01 (from marker error), σ_r = floor (~1e-6), lever |L| =
    // sqrt(0.1²+0.3²) = 0.316228 m. Translational variance folds the
    // lever-arm coupling: σ_t² + (σ_r·|L|)² ≈ 1e-4 (coupling ~1e-13,
    // negligible here but present).
    let pose_diag = unc.pose_covariance.diagonal();
    let l = (0.1_f64 * 0.1 + 0.3 * 0.3).sqrt();
    let sigma_r = 1e-6; // the floor at an exact hit
    let expected_trans_var = 0.01_f64 * 0.01 + (sigma_r * l) * (sigma_r * l);
    for (k, got) in pose_diag[..3].iter().enumerate() {
        assert!(
            (got - expected_trans_var).abs() < 1e-15,
            "pose translational variance axis {k}: {got} vs {expected_trans_var}",
        );
    }
    assert!((pose_diag[3] - sigma_r * sigma_r).abs() < 1e-18);

    // --- calibration_covariance ---
    // Isotropic mount cov rotated by R_z(90°) is unchanged (R·σ²I·Rᵀ = σ²I).
    let cal_diag = unc.calibration_covariance.diagonal();
    assert!((cal_diag[0] - 4e-6).abs() < 1e-12);
    assert!((cal_diag[1] - 4e-6).abs() < 1e-12);
    assert!((cal_diag[2] - 4e-6).abs() < 1e-12);
    assert!((cal_diag[3] - 1e-6).abs() < 1e-12);

    // --- clock term carried, not fabricated ---
    assert!((unc.stamp_std_dev.get() - 0.005).abs() < 1e-15);

    // --- the quadrature, by hand ---
    // A downstream consumer combining the pose and calibration translational
    // terms sees, per world axis:
    //   σ_total² = pose_trans_var + calib_trans_var
    //            = 1.0e-4 + 4.0e-6 = 1.04e-4  ⇒  σ_total ≈ 0.010198 m.
    let sigma_total = (pose_diag[0] + cal_diag[0]).sqrt();
    assert!(
        (sigma_total - 0.0101980).abs() < 1e-6,
        "hand-worked quadrature σ_total = {sigma_total} m",
    );
    println!(
        "mount quadrature: σ_pose={:.4} mm, σ_calib={:.4} mm, σ_total={:.4} mm, clock σ={:.1} ms",
        pose_diag[0].sqrt() * 1e3,
        cal_diag[0].sqrt() * 1e3,
        sigma_total * 1e3,
        unc.stamp_std_dev.get() * 1e3,
    );
}

#[test]
fn calibration_covariance_rotates_with_the_body_orientation() {
    // An ANISOTROPIC mount covariance and a 90° body yaw: R_z(90°) swaps the
    // x and y translational variances (R·diag(a,b,c)·Rᵀ = diag(b,a,c)).
    let mut buf = PoseBuffer::new();
    let s = auga_core::RigidBodySample {
        body: body(),
        stamp: t_ms(0.0),
        pose: Pose::<Body, World>::from_parts(
            body(),
            (),
            [0.0; 3],
            rot_z(core::f64::consts::FRAC_PI_2),
        ),
        mean_marker_error: 0.001,
    };
    buf.ingest(s).expect("valid pose sample");
    let sensor = SourceId::new(5);
    let mount = SensorMount {
        sensor,
        body: body(),
        body_from_sensor: Pose::<Sensor, Body>::from_parts(
            sensor,
            body(),
            [0.0; 3],
            Rotation::identity(),
        ),
        // Distinct x/y/z translational variances.
        covariance: cov6_diag([9.0e-6, 1.0e-6, 4.0e-6, 1e-6, 1e-6, 1e-6]),
    };
    let clock = PositiveFinite::new(0.001_f64).unwrap();
    let (_pose, unc) = sensor_pose_at(&mount, &buf, t_ms(0.0), clock).expect("resolves");
    let d = unc.calibration_covariance.diagonal();
    // x and y swapped by the 90° yaw; z unchanged.
    assert!(
        (d[0] - 1.0e-6).abs() < 1e-12,
        "x var becomes old-y, got {}",
        d[0]
    );
    assert!(
        (d[1] - 9.0e-6).abs() < 1e-12,
        "y var becomes old-x, got {}",
        d[1]
    );
    assert!(
        (d[2] - 4.0e-6).abs() < 1e-12,
        "z var unchanged, got {}",
        d[2]
    );
}

#[test]
fn lever_arm_couples_body_rotation_uncertainty_into_translation() {
    // On a coarsely-sampled *rotating* body the buffer reports a non-trivial
    // σ_r; the resolver must fold (σ_r·|L|)² into the sensor translational
    // variance. We read σ_r straight from the buffer and check the resolver
    // used exactly it.
    let mut buf = PoseBuffer::new().with_max_extrapolation(Duration::from_millis(200));
    // Angular acceleration: yaw = 3·t² (so yaw-rate changes) sampled at 10 Hz.
    for i in 0..5 {
        let ms = f64::from(i) * 100.0;
        let secs = ms / 1000.0;
        let yaw = 3.0 * secs * secs;
        buf.ingest(sample(t_ms(ms), [0.0; 3], rot_z(yaw)))
            .expect("valid pose sample");
    }
    let query = t_ms(150.0);
    let ps: PoseSample = buf.at(body(), query).expect("answered");
    let sigma_r = ps.sigma_r.get();
    assert!(
        sigma_r > 1e-4,
        "rotating body has a real σ_r, got {sigma_r:e}"
    );

    let sensor = SourceId::new(9);
    let lever = [0.4, 0.0, 0.0]; // |L| = 0.4 m
    let mount = SensorMount {
        sensor,
        body: body(),
        body_from_sensor: Pose::<Sensor, Body>::from_parts(
            sensor,
            body(),
            lever,
            Rotation::identity(),
        ),
        covariance: cov6_diag([1e-9, 1e-9, 1e-9, 1e-9, 1e-9, 1e-9]),
    };
    let clock = PositiveFinite::new(0.001_f64).unwrap();
    let (_pose, unc) = sensor_pose_at(&mount, &buf, query, clock).expect("resolves");

    let expected_trans_var =
        ps.sigma_t.get() * ps.sigma_t.get() + (sigma_r * 0.4) * (sigma_r * 0.4);
    let got = unc.pose_covariance.diagonal()[0];
    assert!(
        (got - expected_trans_var).abs() < 1e-15,
        "lever-arm coupling: got {got}, expected {expected_trans_var}",
    );
    // The coupling is the dominant term here (σ_t is at the floor).
    assert!(
        (sigma_r * 0.4).powi(2) > ps.sigma_t.get().powi(2),
        "the lever-arm term should dominate in this configuration",
    );
}

#[test]
fn resolver_propagates_buffer_failures() {
    let buf = PoseBuffer::new();
    let sensor = SourceId::new(1);
    let mount = SensorMount {
        sensor,
        body: body(),
        body_from_sensor: Pose::<Sensor, Body>::from_parts(
            sensor,
            body(),
            [0.0; 3],
            Rotation::identity(),
        ),
        covariance: cov6_diag([1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6]),
    };
    let clock = PositiveFinite::new(0.001_f64).unwrap();
    // Empty buffer → the body is unknown; the resolver surfaces it.
    assert_eq!(
        sensor_pose_at(&mount, &buf, t_ms(0.0), clock).map(|_| ()),
        Err(PoseError::UnknownBody(body())),
    );
}
