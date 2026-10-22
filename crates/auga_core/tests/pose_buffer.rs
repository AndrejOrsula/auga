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

use std::num::NonZeroUsize;

use auga_core::{
    Body, BodyId, Covariance6, Duration, GapReason, IntervalAssessment, Pose, PoseBuffer,
    PoseError, PoseSample, PoseSource, PositiveFinite, Rotation, Sensor, SensorMount, SourceId,
    Timestamp, World, sensor_pose_at,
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
        pose: Pose::<Body, World>::from_parts(body(), (), translation, rotation)
            .expect("finite pose"),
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

#[test]
fn large_epoch_interpolation_keeps_two_nanosecond_spacing() {
    let base = 9_000_000_000_000_000_000_i64;
    let mut buf = PoseBuffer::new().with_motion_envelope(
        PositiveFinite::new(1e9).unwrap(),
        PositiveFinite::new(20.0).unwrap(),
        PositiveFinite::new(20.0).unwrap(),
        PositiveFinite::new(20.0).unwrap(),
    );
    for (offset, x) in [(0, 0.0), (2, 2.0)] {
        buf.ingest(sample(
            Timestamp::from_nanos(base + offset),
            [x, 0.0, 0.0],
            Rotation::identity(),
        ))
        .unwrap();
    }
    let answer = buf
        .at(body(), Timestamp::from_nanos(base + 1))
        .expect("1 ns midpoint");
    assert_eq!(answer.pose.translation(), [1.0, 0.0, 0.0]);
    assert_eq!(
        buf.assess_interval(
            body(),
            Timestamp::from_nanos(base),
            Timestamp::from_nanos(base + 2)
        )
        .unwrap(),
        IntervalAssessment::Assessed
    );
    for (offset, x) in [(-1, -1.0), (3, 3.0)] {
        let answer = buf
            .at(body(), Timestamp::from_nanos(base + offset))
            .expect("1 ns extrapolation");
        assert!(dist(answer.pose.translation(), [x, 0.0, 0.0]) < 4.0 * f64::EPSILON);
    }
}

#[test]
fn timestamp_spans_beyond_i64_are_not_saturated_for_gap_or_reach_checks() {
    let unlimited = || {
        PoseBuffer::new()
            .with_retention(Duration::from_nanos(i64::MAX), NonZeroUsize::MAX)
            .with_max_extrapolation(Duration::from_nanos(i64::MAX))
    };
    let mut span = unlimited();
    for nanos in [i64::MIN, i64::MAX] {
        span.ingest(sample(
            Timestamp::from_nanos(nanos),
            [0.0; 3],
            Rotation::identity(),
        ))
        .unwrap();
    }
    let mut before = unlimited();
    let mut after = unlimited();
    for nanos in [i64::MAX - 1, i64::MAX] {
        before
            .ingest(sample(
                Timestamp::from_nanos(nanos),
                [0.0; 3],
                Rotation::identity(),
            ))
            .unwrap();
    }
    for nanos in [i64::MIN, i64::MIN + 1] {
        after
            .ingest(sample(
                Timestamp::from_nanos(nanos),
                [0.0; 3],
                Rotation::identity(),
            ))
            .unwrap();
    }
    assert_eq!(
        (
            span.at(body(), Timestamp::from_nanos(0)).map(|_| ()),
            span.assess_interval(
                body(),
                Timestamp::from_nanos(i64::MIN),
                Timestamp::from_nanos(i64::MAX)
            ),
            before
                .at(body(), Timestamp::from_nanos(i64::MIN))
                .map(|_| ()),
            after
                .at(body(), Timestamp::from_nanos(i64::MAX))
                .map(|_| ()),
        ),
        (
            Err(PoseError::Gap),
            Ok(IntervalAssessment::Gap(GapReason::Dropout)),
            Err(PoseError::Extrapolation),
            Err(PoseError::Extrapolation),
        )
    );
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
    //
    // At 1e-9 and 1e-12 rad the half-angle cosine 1 − θ²/8 rounds to exactly
    // 1 (it does below about 2.1e-8 rad), so the samples' quaternion dot
    // product is exactly 1 and nalgebra's SLERP returns the start rotation,
    // angle 0, at every fraction. The fraction must still be honoured, on the
    // relative rotation's axis-angle geodesic. Every step of
    // the small-angle path — axis normalisation, the atan2 angle, the
    // product with the fraction, the sine and cosine of the half-angle and
    // this test's own atan2 — rounds with a relative error of an ulp or so,
    // so eight ulps of the step bound them; 1e-15 rad is an absolute floor.
    let axis = [1.0, 2.0, 3.0];
    for (angle, angle_bound) in [
        (1.0e-6, 8.0 * f64::EPSILON),
        (1.0e-9, 8.0 * f64::EPSILON * 1.0e-9 + 1.0e-15),
        (1.0e-12, 8.0 * f64::EPSILON * 1.0e-12 + 1.0e-15),
    ] {
        assert_tiny_angle_slerp(axis, angle, angle_bound);
    }
}

fn assert_tiny_angle_slerp(axis: [f64; 3], angle: f64, angle_bound: f64) {
    let fractions = [0.125, 0.25, 0.5, 0.75, 0.875];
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
fn tiny_angle_extrapolation_continues_the_rotation_rate() {
    // The extrapolation path scales the last step's relative rotation by
    // dt / h, through the same SLERP. Samples 10 ms apart, one step of
    // `step` rad about a non-axis-aligned axis: 5 ms after the newest sample
    // the constant rate reaches 1.5·step about +axis; 5 ms before the oldest
    // it reaches 0.5·step about −axis. Below about 2.1e-8 rad the step's dot
    // product with the identity is exactly 1 and a plain SLERP returns the
    // identity (1·step after, 0 before). Bound as in the interpolation
    // test: eight ulps of the step plus 1e-15 rad.
    let axis = [1.0, 2.0, 3.0];
    for step in [1.0e-9, 1.0e-12] {
        let bound = 8.0 * f64::EPSILON * step + 1.0e-15;
        let mut buf = PoseBuffer::new();
        buf.ingest(sample(t_ms(0.0), [0.0; 3], Rotation::identity()))
            .expect("valid pose sample");
        buf.ingest(sample(
            t_ms(10.0),
            [0.0; 3],
            Rotation::from_axis_angle(axis, step).unwrap(),
        ))
        .expect("valid pose sample");

        for (query, expected, direction) in [
            (t_ms(15.0), 1.5 * step, 1.0),
            (t_ms(-5.0), 0.5 * step, -1.0),
        ] {
            let ans = buf
                .at(body(), query)
                .expect("extrapolation within the bound answered");
            assert!(ans.interpolated);
            let [w, x, y, z] = ans.pose.rotation().quaternion();
            let norm = (w * w + x * x + y * y + z * z).sqrt();
            assert!(
                (norm - 1.0).abs() <= 8.0 * f64::EPSILON,
                "step {step:e}, query {query:?}: quaternion norm {norm:.17e}"
            );
            let actual = 2.0 * (x * x + y * y + z * z).sqrt().atan2(w.abs());
            assert!(
                (actual - expected).abs() <= bound,
                "step {step:e}, query {query:?}: got {actual:.17e}, expected {expected:.17e}"
            );
            // About +axis after the newest sample, −axis before the oldest
            // (the sign of w fixes which of q and −q is read).
            let along = w.signum() * (x * axis[0] + y * axis[1] + z * axis[2]);
            assert_eq!(
                along.signum(),
                direction,
                "step {step:e}, query {query:?}: rotation about the wrong direction"
            );
        }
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
        )
        .expect("finite pose"),
        mean_marker_error: 0.01,
    };
    buf.ingest(s).expect("valid pose sample");

    // Mount: sensor 0.1 m forward, 30 cm up, identity mount rotation.
    let sensor = SourceId::new(2);
    let lever = [0.1, 0.0, 0.3];
    let mount = SensorMount::new(
        sensor,
        body(),
        Pose::<Sensor, Body>::from_parts(sensor, body(), lever, Rotation::identity())
            .expect("finite pose"),
        // Isotropic mount extrinsics: σ 2 mm translation, 1 mrad rotation.
        cov6_diag([4e-6, 4e-6, 4e-6, 1e-6, 1e-6, 1e-6]),
        auga_core::CalibrationHash([1; 32]),
        auga_core::MountProvenance::Calibrated {
            tool: auga_core::BoundedText::new("test").expect("valid fixture text"),
            tool_version: auga_core::BoundedText::new("0").expect("valid fixture text"),
        },
    )
    .expect("valid mount");

    let clock = PositiveFinite::new(0.005_f64).unwrap(); // 5 ms clock σ
    let (pose, unc) = sensor_pose_at(&mount, &buf, t_ms(0.0), clock).expect("resolves");
    assert_eq!(mount.calibration, auga_core::CalibrationHash([1; 32]));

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
        )
        .expect("finite pose"),
        mean_marker_error: 0.001,
    };
    buf.ingest(s).expect("valid pose sample");
    let sensor = SourceId::new(5);
    let mount = SensorMount::new(
        sensor,
        body(),
        Pose::<Sensor, Body>::from_parts(sensor, body(), [0.0; 3], Rotation::identity())
            .expect("finite pose"),
        cov6_diag([9.0e-6, 1.0e-6, 4.0e-6, 1e-6, 1e-6, 1e-6]),
        auga_core::CalibrationHash([1; 32]),
        auga_core::MountProvenance::Calibrated {
            tool: auga_core::BoundedText::new("test").expect("valid fixture text"),
            tool_version: auga_core::BoundedText::new("0").expect("valid fixture text"),
        },
    )
    .expect("valid mount");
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
    let mount = SensorMount::new(
        sensor,
        body(),
        Pose::<Sensor, Body>::from_parts(sensor, body(), lever, Rotation::identity())
            .expect("finite pose"),
        cov6_diag([1e-9, 1e-9, 1e-9, 1e-9, 1e-9, 1e-9]),
        auga_core::CalibrationHash([1; 32]),
        auga_core::MountProvenance::Calibrated {
            tool: auga_core::BoundedText::new("test").expect("valid fixture text"),
            tool_version: auga_core::BoundedText::new("0").expect("valid fixture text"),
        },
    )
    .expect("valid mount");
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
    let mount = SensorMount::new(
        sensor,
        body(),
        Pose::<Sensor, Body>::from_parts(sensor, body(), [0.0; 3], Rotation::identity())
            .expect("finite pose"),
        cov6_diag([1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6]),
        auga_core::CalibrationHash([1; 32]),
        auga_core::MountProvenance::Calibrated {
            tool: auga_core::BoundedText::new("test").expect("valid fixture text"),
            tool_version: auga_core::BoundedText::new("0").expect("valid fixture text"),
        },
    )
    .expect("valid mount");
    let clock = PositiveFinite::new(0.001_f64).unwrap();
    // Empty buffer → the body is unknown; the resolver surfaces it.
    assert_eq!(
        sensor_pose_at(&mount, &buf, t_ms(0.0), clock).map(|_| ()),
        Err(PoseError::UnknownBody(body())),
    );
}

#[test]
fn bounded_mount_text_rejects_invalid_values() {
    assert_eq!(
        auga_core::BoundedText::new(""),
        Err(auga_core::BoundedTextError::Empty)
    );
    assert_eq!(
        auga_core::BoundedText::new(&"x".repeat(257)),
        Err(auga_core::BoundedTextError::TooLong)
    );
    assert_eq!(
        auga_core::BoundedText::new("camera\nframe"),
        Err(auga_core::BoundedTextError::ControlCharacter)
    );
    assert_eq!(
        auga_core::BoundedText::new("camera frame")
            .unwrap()
            .as_str(),
        "camera frame"
    );
}

fn ns(nanos: i64) -> Timestamp {
    Timestamp::from_nanos(nanos)
}

fn count(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

/// A motionless sample of `body` at `stamp`.
fn still_of(body: BodyId, stamp: Timestamp) -> auga_core::RigidBodySample {
    auga_core::RigidBodySample {
        body,
        stamp,
        pose: Pose::<Body, World>::from_parts(body, (), [0.0; 3], Rotation::identity())
            .expect("finite pose"),
        mean_marker_error: 0.0,
    }
}

fn still(stamp: Timestamp) -> auga_core::RigidBodySample {
    still_of(body(), stamp)
}

/// Whether `t` is answered with the raw sample stored at exactly `t`.
fn is_raw_sample(buf: &PoseBuffer, body: BodyId, t: Timestamp) -> bool {
    buf.at(body, t).is_ok_and(|answer| !answer.interpolated)
}

#[test]
fn default_retention_keeps_ten_seconds_before_the_newest_sample() {
    // 10 ms samples from 0 to 10 s inclusive: 1,001 samples, far below the
    // 65,536 count bound, so only the 10 s window can act.
    let mut buf = PoseBuffer::new();
    for i in 0..=1_000_i64 {
        buf.ingest(still(ns(i * 10_000_000)))
            .expect("valid pose sample");
    }
    // The sample at 0 is exactly 10 s before the newest (10 s): the window
    // is inclusive, so it is kept, and nothing was evicted — 5 ms before it
    // is the ordinary extrapolated answer.
    assert!(is_raw_sample(&buf, body(), ns(0)));
    assert!(buf.at(body(), ns(-5_000_000)).is_ok_and(|a| a.interpolated));

    // A sample at 10.01 s puts the one at 0 10.01 s back: evicted. The one
    // at 10 ms is exactly 10 s back: kept.
    buf.ingest(still(ns(10_010_000_000)))
        .expect("valid pose sample");
    assert_eq!(
        buf.at(body(), ns(0)).expect_err("evicted"),
        PoseError::EvictedHistory
    );
    // Before the oldest retained sample, even within the 20 ms reach that
    // would otherwise extrapolate.
    assert_eq!(
        buf.at(body(), ns(5_000_000)).expect_err("evicted"),
        PoseError::EvictedHistory
    );
    assert!(is_raw_sample(&buf, body(), ns(10_000_000)));
    assert!(buf.at(body(), ns(15_000_000)).is_ok_and(|a| a.interpolated));
}

#[test]
fn default_retention_keeps_at_most_65536_samples() {
    // 100 µs samples: 65,537 of them span 6.5536 s, inside the 10 s window,
    // so only the count bound (2^16 = 65,536) can act.
    let mut buf = PoseBuffer::new();
    for i in 0..65_536_i64 {
        buf.ingest(still(ns(i * 100_000)))
            .expect("valid pose sample");
    }
    assert!(is_raw_sample(&buf, body(), ns(0)));

    buf.ingest(still(ns(65_536 * 100_000)))
        .expect("valid pose sample");
    assert_eq!(
        buf.at(body(), ns(0)).expect_err("evicted"),
        PoseError::EvictedHistory
    );
    assert!(is_raw_sample(&buf, body(), ns(100_000)));
    assert!(is_raw_sample(&buf, body(), ns(65_536 * 100_000)));
}

#[test]
fn configured_retention_window_is_inclusive_to_the_nanosecond() {
    let mut buf = PoseBuffer::new().with_retention(Duration::from_millis(30), count(1_000));
    for ms in [0, 10, 20, 30] {
        buf.ingest(still(ns(ms * 1_000_000)))
            .expect("valid pose sample");
    }
    // Newest 30,000,000 ns; the sample at 0 is exactly 30,000,000 ns back.
    assert!(is_raw_sample(&buf, body(), ns(0)));

    // Newest 30,000,001 ns: the sample at 0 is 30,000,001 ns back, one
    // nanosecond past the window; the one at 10 ms is 20,000,001 ns back.
    buf.ingest(still(ns(30_000_001)))
        .expect("valid pose sample");
    assert_eq!(
        buf.at(body(), ns(0)).expect_err("evicted"),
        PoseError::EvictedHistory
    );
    assert!(is_raw_sample(&buf, body(), ns(10_000_000)));
}

#[test]
fn eviction_drops_the_oldest_sample_first_whatever_the_arrival_order() {
    let ms = |ms: i64| ns(ms * 1_000_000);
    let mut buf = PoseBuffer::new().with_retention(Duration::from_secs(3_600), count(3));
    for stamp in [40, 10, 30] {
        buf.ingest(still(ms(stamp))).expect("valid pose sample");
    }
    // Three samples, nothing evicted: 5 ms before the first is extrapolated.
    assert!(buf.at(body(), ms(5)).is_ok_and(|a| a.interpolated));

    // A fourth sample, arriving between them: the oldest (10 ms) goes.
    buf.ingest(still(ms(20))).expect("valid pose sample");
    assert_eq!(
        buf.at(body(), ms(10)).expect_err("evicted"),
        PoseError::EvictedHistory
    );
    for stamp in [20, 30, 40] {
        assert!(is_raw_sample(&buf, body(), ms(stamp)), "{stamp} ms kept");
    }

    // A late sample older than everything retained is itself the oldest,
    // so it is the one evicted.
    buf.ingest(still(ms(5))).expect("valid pose sample");
    assert_eq!(
        buf.at(body(), ms(5)).expect_err("evicted"),
        PoseError::EvictedHistory
    );
    for stamp in [20, 30, 40] {
        assert!(is_raw_sample(&buf, body(), ms(stamp)), "{stamp} ms kept");
    }

    // A newer sample evicts the oldest retained one (20 ms).
    buf.ingest(still(ms(50))).expect("valid pose sample");
    assert_eq!(
        buf.at(body(), ms(20)).expect_err("evicted"),
        PoseError::EvictedHistory
    );

    // Replacing a retained sample does not grow the history: nothing goes.
    buf.ingest(sample(ms(30), [1.0e-3, 0.0, 0.0], Rotation::identity()))
        .expect("valid pose sample");
    for stamp in [30, 40, 50] {
        assert!(is_raw_sample(&buf, body(), ms(stamp)), "{stamp} ms kept");
    }
    assert_eq!(
        buf.at(body(), ms(30)).unwrap().pose.translation(),
        [1.0e-3, 0.0, 0.0]
    );
}

#[test]
fn a_body_never_evicted_keeps_its_ordinary_answers_before_its_first_sample() {
    let ms = |ms: i64| ns(ms * 1_000_000);
    let other = BodyId::new(8);
    let mut buf = PoseBuffer::new().with_retention(Duration::from_secs(3_600), count(2));
    // Interleaved: the count bound is per body, so `other`'s two samples
    // stay while `body()` loses its first.
    for stamp in [0, 10, 20] {
        buf.ingest(still(ms(stamp))).expect("valid pose sample");
        if stamp < 20 {
            buf.ingest(still_of(other, ms(stamp)))
                .expect("valid pose sample");
        }
    }
    assert_eq!(
        buf.at(body(), ms(5)).expect_err("evicted"),
        PoseError::EvictedHistory
    );
    assert_eq!(
        buf.at(body(), ms(-5)).expect_err("evicted"),
        PoseError::EvictedHistory
    );

    // `other` was never evicted: 5 ms before its first sample is
    // extrapolated, 25 ms before is past the 20 ms reach — never
    // `EvictedHistory`.
    assert!(is_raw_sample(&buf, other, ms(0)));
    assert!(buf.at(other, ms(-5)).is_ok_and(|a| a.interpolated));
    assert_eq!(
        buf.at(other, ms(-25)).expect_err("too far"),
        PoseError::Extrapolation
    );
    let unknown = BodyId::new(9);
    assert_eq!(
        buf.at(unknown, ms(0)).expect_err("unknown"),
        PoseError::UnknownBody(unknown)
    );
}

#[test]
fn tightening_retention_on_a_filled_buffer_evicts_at_once() {
    let ms = |ms: i64| ns(ms * 1_000_000);
    let filled = || {
        let mut buf = PoseBuffer::new();
        for stamp in (0..10).map(|i| i * 10) {
            buf.ingest(still(ms(stamp))).expect("valid pose sample");
        }
        buf
    };

    // Window: samples 0..=90 ms, newest 90 ms. A 30 ms window keeps the
    // samples at most 30 ms older — 60, 70, 80, 90 ms — and evicts 0..=50.
    let windowed = filled().with_retention(Duration::from_millis(30), count(100));
    assert_eq!(
        windowed.at(body(), ms(50)).expect_err("evicted"),
        PoseError::EvictedHistory
    );
    for stamp in [60, 70, 80, 90] {
        assert!(
            is_raw_sample(&windowed, body(), ms(stamp)),
            "{stamp} ms kept"
        );
    }

    // Count: a bound of 2 keeps only the newest two, 80 and 90 ms.
    let counted = filled().with_retention(Duration::from_secs(3_600), count(2));
    assert_eq!(
        counted.at(body(), ms(70)).expect_err("evicted"),
        PoseError::EvictedHistory
    );
    for stamp in [80, 90] {
        assert!(
            is_raw_sample(&counted, body(), ms(stamp)),
            "{stamp} ms kept"
        );
    }
}

#[test]
fn the_largest_window_is_no_time_bound() {
    // i64::MIN and i64::MAX ns are 2^64 − 1 ns apart, more than any
    // `Duration` holds; the largest window, i64::MAX ns, must keep both.
    let mut buf =
        PoseBuffer::new().with_retention(Duration::from_nanos(i64::MAX), NonZeroUsize::MAX);
    buf.ingest(still(ns(i64::MIN))).expect("valid pose sample");
    buf.ingest(still(ns(i64::MAX))).expect("valid pose sample");
    assert!(is_raw_sample(&buf, body(), ns(i64::MIN)));
    assert!(is_raw_sample(&buf, body(), ns(i64::MAX)));

    // One nanosecond less is an ordinary bound: the span exceeds it.
    let mut bounded =
        PoseBuffer::new().with_retention(Duration::from_nanos(i64::MAX - 1), NonZeroUsize::MAX);
    bounded
        .ingest(still(ns(i64::MIN)))
        .expect("valid pose sample");
    bounded
        .ingest(still(ns(i64::MAX)))
        .expect("valid pose sample");
    assert_eq!(
        bounded.at(body(), ns(i64::MIN)).expect_err("evicted"),
        PoseError::EvictedHistory
    );
}

/// A buffer of `body()` samples `(ms, x)` along +x, identity rotation, with
/// the declared `max_speed` and generous rotation and acceleration limits,
/// so that speed alone decides.
fn translating(max_speed: f64, samples: &[(i64, f64)]) -> PoseBuffer {
    let mut buf = PoseBuffer::new().with_motion_envelope(
        PositiveFinite::new(max_speed).unwrap(),
        PositiveFinite::new(20.0).unwrap(),
        PositiveFinite::new(1.0e9).unwrap(),
        PositiveFinite::new(20.0).unwrap(),
    );
    for &(nanos, x) in samples {
        buf.ingest(sample(ns(nanos), [x, 0.0, 0.0], Rotation::identity()))
            .expect("valid pose sample");
    }
    buf
}

const MS: i64 = 1_000_000;

#[test]
fn a_sampled_excursion_falsifies_the_interval_though_at_hits_the_sample() {
    // 0 → 5 m → 0 in 10 ms steps is 500 m/s against a declared 5 m/s.
    let buf = translating(5.0, &[(0, 0.0), (10 * MS, 5.0), (20 * MS, 0.0)]);
    // `at` answers the exact middle instant with the raw sample …
    let middle = buf.at(body(), ns(10 * MS)).expect("exact sample instant");
    assert!(!middle.interpolated);
    assert_eq!(middle.pose.translation(), [5.0, 0.0, 0.0]);
    assert_eq!(
        buf.at(body(), ns(5 * MS)).expect_err("falsified bracket"),
        PoseError::Gap
    );
    // … but the interval through it is falsified.
    for (from, until) in [(10 * MS, 10 * MS), (0, 20 * MS)] {
        assert_eq!(
            buf.assess_interval(body(), ns(from), ns(until)),
            Ok(IntervalAssessment::Gap(GapReason::Falsified)),
            "[{from}, {until}] ns"
        );
    }

    // The conformant twin, 2 m/s, is assessed over the same intervals.
    let twin = translating(5.0, &[(0, 0.0), (10 * MS, 0.02), (20 * MS, 0.04)]);
    for (from, until) in [(10 * MS, 10 * MS), (0, 20 * MS)] {
        assert_eq!(
            twin.assess_interval(body(), ns(from), ns(until)),
            Ok(IntervalAssessment::Assessed),
            "[{from}, {until}] ns"
        );
    }
}

#[test]
fn the_declared_speed_boundary_is_assessed_and_one_nanosecond_beyond_is_not() {
    // 0.05 m in 10,000,000 ns is exactly the declared 5 m/s. The envelope
    // comparison carries a relative slack of 1e-9 against rounding noise;
    // covering the same 0.05 m one nanosecond sooner is 0.05 / 0.009999999
    // ≈ 5.0000005 m/s, a relative excess of 1e-7 — a hundred times the
    // slack, so it falsifies.
    let at_limit = translating(5.0, &[(0, 0.0), (10_000_000, 0.05)]);
    assert_eq!(
        at_limit.assess_interval(body(), ns(0), ns(10_000_000)),
        Ok(IntervalAssessment::Assessed)
    );
    let beyond = translating(5.0, &[(0, 0.0), (9_999_999, 0.05)]);
    assert_eq!(
        beyond.assess_interval(body(), ns(0), ns(9_999_999)),
        Ok(IntervalAssessment::Gap(GapReason::Falsified))
    );
}

#[test]
fn interval_endpoints_are_included() {
    // The only violation is the last step, 20 → 30 ms (500 m/s). A query
    // ending at 19 ms meets no sample interval that includes it; one ending
    // at exactly 20 ms meets the interval starting there.
    let buf = translating(
        5.0,
        &[(0, 0.0), (10 * MS, 0.0), (20 * MS, 0.0), (30 * MS, 5.0)],
    );
    assert_eq!(
        buf.assess_interval(body(), ns(10 * MS), ns(19 * MS)),
        Ok(IntervalAssessment::Assessed)
    );
    assert_eq!(
        buf.assess_interval(body(), ns(10 * MS), ns(20 * MS)),
        Ok(IntervalAssessment::Gap(GapReason::Falsified))
    );
}

/// Only positive-length overlap inherits a dropout. A stationary outside
/// neighbour 10–50 ms meets [0,10] and the point [10,10] only at 10 ms;
/// its 40 ms span cannot impeach that sample. Moving its far endpoint 5 m
/// instead implies 125 m/s against 5 m/s and does impeach the sample.
#[test]
fn outside_endpoint_neighbours_contribute_only_falsification() {
    let stationary = translating(5.0, &[(0, 0.0), (10 * MS, 0.0), (50 * MS, 0.0)]);
    for (from, until) in [(0, 10 * MS), (10 * MS, 10 * MS)] {
        assert_eq!(
            stationary.assess_interval(body(), ns(from), ns(until)),
            Ok(IntervalAssessment::Assessed),
            "[{from}, {until}] ns"
        );
    }
    assert_eq!(
        stationary.assess_interval(body(), ns(10 * MS), ns(11 * MS)),
        Ok(IntervalAssessment::Gap(GapReason::Dropout))
    );
    // The same endpoint rule applies to a dropout before the query.
    let earlier = translating(5.0, &[(0, 0.0), (40 * MS, 0.0), (50 * MS, 0.0)]);
    for (from, until) in [(40 * MS, 50 * MS), (40 * MS, 40 * MS)] {
        assert_eq!(
            earlier.assess_interval(body(), ns(from), ns(until)),
            Ok(IntervalAssessment::Assessed)
        );
    }
    let falsified = translating(5.0, &[(0, 0.0), (10 * MS, 0.0), (50 * MS, 5.0)]);
    for (from, until) in [(0, 10 * MS), (10 * MS, 10 * MS)] {
        assert_eq!(
            falsified.assess_interval(body(), ns(from), ns(until)),
            Ok(IntervalAssessment::Gap(GapReason::Falsified))
        );
    }
}

#[test]
fn a_dropout_is_a_gap_never_a_falsification() {
    // Default bridging bound 20 ms; 10 → 50 ms is a 40 ms dropout.
    let buf = translating(
        5.0,
        &[(0, 0.0), (10 * MS, 0.0), (50 * MS, 0.0), (60 * MS, 0.0)],
    );
    assert_eq!(
        buf.assess_interval(body(), ns(0), ns(9 * MS)),
        Ok(IntervalAssessment::Assessed)
    );
    // [0,10] touches 10–50 only at 10; no motion falsifies the sample.
    assert_eq!(
        buf.assess_interval(body(), ns(0), ns(10 * MS)),
        Ok(IntervalAssessment::Assessed)
    );
    for (from, until) in [(20 * MS, 40 * MS), (0, 60 * MS)] {
        assert_eq!(
            buf.assess_interval(body(), ns(from), ns(until)),
            Ok(IntervalAssessment::Gap(GapReason::Dropout)),
            "[{from}, {until}] ns"
        );
    }

    // A falsified step after the dropout outranks it.
    let both = translating(
        5.0,
        &[
            (0, 0.0),
            (10 * MS, 0.0),
            (50 * MS, 0.0),
            (60 * MS, 5.0),
            (70 * MS, 0.0),
        ],
    );
    assert_eq!(
        both.assess_interval(body(), ns(0), ns(70 * MS)),
        Ok(IntervalAssessment::Gap(GapReason::Falsified))
    );
}

#[test]
fn coverage_beyond_the_samples_is_unassessable() {
    let buf = translating(5.0, &[(0, 0.0), (10 * MS, 0.0), (20 * MS, 0.0)]);
    // `at` extrapolates 5 ms past the newest and before the oldest sample …
    assert!(buf.at(body(), ns(25 * MS)).is_ok_and(|a| a.interpolated));
    assert!(buf.at(body(), ns(-5 * MS)).is_ok_and(|a| a.interpolated));
    // … but no sample assesses those stretches.
    for (from, until) in [(10 * MS, 25 * MS), (-5 * MS, 10 * MS)] {
        assert_eq!(
            buf.assess_interval(body(), ns(from), ns(until)),
            Ok(IntervalAssessment::Gap(GapReason::Unassessable)),
            "[{from}, {until}] ns"
        );
    }
    // A single sample meets no interval at all.
    let single = translating(5.0, &[(0, 0.0)]);
    assert!(is_raw_sample(&single, body(), ns(0)));
    assert_eq!(
        single.assess_interval(body(), ns(0), ns(0)),
        Ok(IntervalAssessment::Gap(GapReason::Unassessable))
    );
}

#[test]
fn interval_assessment_errors_are_typed() {
    let buf = translating(5.0, &[(0, 0.0), (10 * MS, 0.0)]);
    assert_eq!(
        buf.assess_interval(body(), ns(10 * MS), ns(0)),
        Err(PoseError::ReversedInterval {
            from: ns(10 * MS),
            until: ns(0),
        })
    );
    let unknown = BodyId::new(9);
    assert_eq!(
        buf.assess_interval(unknown, ns(0), ns(10 * MS)),
        Err(PoseError::UnknownBody(unknown))
    );
}

#[test]
fn interval_assessment_of_evicted_history_is_refused_or_unassessable() {
    let mut buf = PoseBuffer::new().with_retention(Duration::from_secs(3_600), count(4));
    for stamp in [0, 10, 20, 30, 40] {
        buf.ingest(still(ns(stamp * MS)))
            .expect("valid pose sample");
    }
    // Retained: 10, 20, 30, 40 ms; the sample at 0 was evicted.
    assert_eq!(
        buf.assess_interval(body(), ns(5 * MS), ns(20 * MS)),
        Err(PoseError::EvictedHistory)
    );
    // Reaching the oldest retained interval (10 → 20 ms) needs the evicted
    // sample for its checks while the query overlaps it with positive length.
    for from in [10, 15] {
        assert_eq!(
            buf.assess_interval(body(), ns(from * MS), ns(40 * MS)),
            Ok(IntervalAssessment::Gap(GapReason::Unassessable)),
            "from {from} ms"
        );
    }
    // Starting at 20 ms only touches the oldest interval at its endpoint;
    // missing earlier history outside the query cannot remove its coverage.
    assert_eq!(
        buf.assess_interval(body(), ns(20 * MS), ns(40 * MS)),
        Ok(IntervalAssessment::Assessed)
    );
    assert_eq!(
        buf.assess_interval(body(), ns(25 * MS), ns(40 * MS)),
        Ok(IntervalAssessment::Assessed)
    );
}
