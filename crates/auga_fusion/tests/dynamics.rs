//! Tests exercise closed-form trajectories with synthetic pose data.
//!
//! Run with `--nocapture` for the evidence lines.
//!
//! # What the three dynamics properties are measured by
//!
//! 1. *A hull driven through an analytic scene never becomes static
//!    terrain* —
//!    [`the_maximal_effect_on_a_voxel_is_the_identity`],
//!    [`the_mask_can_only_reduce_a_weight`] and the `compile_fail`
//!    doctests on `auga_fusion::dynamics`.
//! 2. *Exclusion follows `pose_at(t)` per sub-step* —
//!    [`substep_volumes_contain_the_closed_form_hull_at_every_instant`],
//!    [`each_substep_boundary_is_a_fresh_pose_at_query`] and
//!    [`one_pose_per_frame_would_have_missed_the_hull`].
//! 3. *A gap expands uncertainty **or** removes coverage rather than
//!    reusing a stale pose* — the policy takes the second branch, for **both** documented causes of
//!    `PoseError::Gap`:
//!    [`both_documented_causes_of_gap_are_present_in_the_fixtures`],
//!    [`dropout_gap_removes_coverage`],
//!    [`envelope_falsification_gap_removes_coverage`] and
//!    [`a_mixed_substep_emits_no_volume_and_reports_the_loss`] — the last
//!    covering the `(Ok, Err)` sub-step, where one boundary answers and the
//!    other does not, which is the first sub-step of every real dropout.
//!    All three coverage-loss tests measure the *residual* as well as the
//!    report: during a gap this mask attenuates **nothing**, including
//!    where the entity actually is.
//!
//! # The conditional bound
//!
//! The sub-step volume bounds the hull only where the buffer's declared
//! motion envelope holds across the whole sub-step. `PoseBuffer::at`
//! checks that declaration only on a bracket a query *interpolates
//! within* — never on an exact-sample hit, which is what a sub-step
//! boundary usually is — so the policy asks
//! `PoseBuffer::assess_interval` about every sub-step and emits a volume
//! only on `Assessed`.
//! [`a_falsified_bracket_inside_a_substep_is_refused_and_reported`]
//! measures that on the configuration that used to emit an unreported
//! volume; [`no_fixed_probe_of_the_pose_seam_sees_the_falsified_bracket`]
//! keeps the instrument showing that no rule reading only point answers
//! could have; and
//! [`a_dropout_inside_a_substep_is_reported_as_a_dropout`],
//! [`a_substep_past_the_newest_sample_is_reported_unassessable`],
//! [`an_evicted_history_substep_is_reported_as_evicted`] and
//! [`the_declared_speed_boundary_is_bounded_and_one_nanosecond_less_is_falsified`]
//! pin each refusal the gate reports. `Assessed` is sampled consistency,
//! not proof of continuous motion between samples.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "tests may panic on violated preconditions"
)]

use auga_bench::analytic::CircleTrajectory;
use auga_core::hull::{BoxShape, CylinderShape};
use auga_core::hull::{
    GeometryProvenance, Hull, HullPart, InflationPolicy, PlacedHull, Primitive, SphereShape,
};
use auga_core::map::Voxel;
use auga_core::{
    Aabb, Body, BodyId, Duration, DynCtx, DynamicsMask, DynamicsPolicy, GapReason,
    IntervalAssessment, Pose, PoseBuffer, PoseError, PoseSample, PoseSource, PositiveFinite,
    RigidBodySample, Rotation, Timestamp, World,
};
use auga_fusion::cpu::fuse_voxel;
use auga_fusion::dynamics::{
    GapPolicy, HullMask, HullPolicyParams, MocapHull, SubStepPlan, UncoveredReason,
};
use auga_fusion::response::{RESP_ONE, attenuate_weight};

// Fixtures

/// The tracked body every fixture uses.
const ROVER: BodyId = BodyId::new(7);

/// Declared synthetic rover motion envelope: translational speed 5 m/s,
/// angular speed 5 rad/s, translational acceleration 5 m/s², and angular
/// acceleration 5 rad/s². The stock envelope uses 20 for each rate.
///
/// Declaring more than actual motion is conservative because σ increases
/// monotonically with the envelope; declaring less violates the contract.
/// The fixture's analytic motion is checked against these values in
/// [`the_fixture_stays_inside_its_declared_envelope`].
const ENVELOPE: [f64; 4] = [5.0, 5.0, 5.0, 5.0];

/// The tracker residual the fixtures declare, metres. Not a measurement of
/// any real system: an assumed 0.5 mm mean marker error, stated so σ_t is
/// never zero.
const MEAN_MARKER_ERROR_M: f64 = 0.000_5;

/// Path radius of the analytic circle, metres.
const PATH_RADIUS_M: f64 = 0.80;
/// Angular rate of the analytic circle, rad/s.
const OMEGA_RAD_S: f64 = 1.2;

fn ts(ms: f64) -> Timestamp {
    #[allow(clippy::cast_possible_truncation)]
    Timestamp::from_nanos((ms * 1e6) as i64)
}

fn envelope_buffer() -> PoseBuffer {
    PoseBuffer::new().with_motion_envelope(
        PositiveFinite::new(ENVELOPE[0]).unwrap(),
        PositiveFinite::new(ENVELOPE[1]).unwrap(),
        PositiveFinite::new(ENVELOPE[2]).unwrap(),
        PositiveFinite::new(ENVELOPE[3]).unwrap(),
    )
}

fn circle(omega: f64) -> CircleTrajectory {
    CircleTrajectory::new(ROVER, [0.0, 0.0, 0.30], PATH_RADIUS_M, omega, 0.0, 0.15).unwrap()
}

/// The rover hull, declared so that the largest part is **neither first nor
/// last** — the fixture shape [`PlacedHull::max_inflation`]'s own example
/// uses, so that a `max_inflation` answering for `parts()[0]` is visible
/// here too.
fn rover_parts() -> Vec<HullPart> {
    vec![
        HullPart::new(
            "mast",
            Primitive::Sphere(SphereShape::new(0.03).unwrap()),
            [0.0, 0.0, 0.20],
            Rotation::identity(),
            GeometryProvenance::Assumed,
        )
        .unwrap(),
        HullPart::new(
            "chassis",
            Primitive::Box(BoxShape::new([0.45, 0.30, 0.12]).unwrap()),
            [0.0, 0.0, 0.0],
            Rotation::identity(),
            GeometryProvenance::PublishedSpec,
        )
        .unwrap(),
        HullPart::new(
            "wheel",
            Primitive::Cylinder(CylinderShape::new(0.09, 0.05).unwrap()),
            [0.15, 0.15, -0.06],
            Rotation::from_axis_angle([1.0, 0.0, 0.0], core::f64::consts::FRAC_PI_2).unwrap(),
            GeometryProvenance::Assumed,
        )
        .unwrap(),
    ]
}

/// The hull under test: 20 mm margin, 50 mm declared hull error, k = 3.
fn rover_hull() -> Hull {
    Hull::new(
        ROVER,
        "rover",
        rover_parts(),
        InflationPolicy::new(0.02, 0.05, 3.0).unwrap(),
    )
    .unwrap()
}

/// The same geometry with **no** margin, **no** declared hull error and
/// k = 1 — the closed-form truth the volumes are checked against. Placed
/// from the analytic pose with σ at 1 nm / 1 nrad, so the truth hull is the
/// declared geometry to within 4 nm.
fn truth_hull() -> Hull {
    Hull::new(
        ROVER,
        "rover-truth",
        rover_parts(),
        InflationPolicy::new(0.0, 0.0, 1.0).unwrap(),
    )
    .unwrap()
}

/// The exact placed hull at `t`, straight from the closed form — no buffer,
/// no interpolation.
fn truth_at(traj: &CircleTrajectory, t: Timestamp) -> PlacedHull {
    let sample = PoseSample {
        pose: traj.pose_at(t).unwrap(),
        sigma_t: PositiveFinite::new(1e-9).unwrap(),
        sigma_r: PositiveFinite::new(1e-9).unwrap(),
        interpolated: false,
    };
    truth_hull().place_with(&sample).unwrap()
}

/// Fills a buffer with `n` samples of `traj` at `step_ms` spacing starting
/// at `t0_ms`.
fn fill(traj: &CircleTrajectory, t0_ms: f64, step_ms: f64, n: usize) -> PoseBuffer {
    let mut poses = envelope_buffer();
    for i in 0..n {
        #[allow(clippy::cast_precision_loss)]
        let stamp = ts(t0_ms + step_ms * i as f64);
        poses
            .ingest(RigidBodySample {
                body: ROVER,
                stamp,
                pose: traj.pose_at(stamp).unwrap(),
                mean_marker_error: MEAN_MARKER_ERROR_M,
            })
            .expect("valid pose sample");
    }
    poses
}

fn params(max_substep_ms: i64, gap: GapPolicy, occupied: u32) -> HullPolicyParams {
    HullPolicyParams::new(Duration::from_millis(max_substep_ms), 4096, gap, occupied).unwrap()
}

#[test]
fn plan_budget_exceeded_emits_no_volumes_and_one_full_window_per_body() {
    let from = Timestamp::from_nanos(0);
    let until = Timestamp::from_nanos(500_001);
    let hull = truth_hull();
    let hulls = [hull.clone(), hull];
    let poses = PoseBuffer::new();
    let params = HullPolicyParams::new(
        Duration::from_nanos(1),
        HullPolicyParams::MAX_SUBSTEPS,
        GapPolicy::DropCoverage,
        HullPolicyParams::SUPPRESS,
    )
    .unwrap();

    let mask = MocapHull::new(&hulls, &poses, params).plan(from, until);

    assert!(mask.exclusions().is_empty());
    assert!(mask.renders().is_empty());
    // Two hulls share ROVER: one window for the body, not one per hull.
    assert_eq!(mask.uncovered().len(), 1);
    assert!(mask.uncovered().iter().all(|window| {
        window.body == ROVER
            && window.from == from
            && window.until == until
            && window.reason == UncoveredReason::PlanBudgetExceeded
    }));
}

/// The pose seam's refusal at `t`, or `None` when it answers.
/// `PoseSample` has no `PartialEq`, so a `Result` cannot be compared
/// directly.
fn refusal(poses: &PoseBuffer, t: Timestamp) -> Option<PoseError> {
    poses.at(ROVER, t).err()
}

/// How far the box `[min, max]` sticks **out** of `v`, metres. `<= 0` means
/// fully contained; the value is the largest single-face overshoot.
fn penetration(v: &Aabb, min: [f64; 3], max: [f64; 3]) -> f64 {
    let (lo, hi) = (v.min(), v.max());
    let mut worst = f64::NEG_INFINITY;
    for ax in 0..3 {
        worst = worst.max(f64::from(lo[ax]) - min[ax]);
        worst = worst.max(max[ax] - f64::from(hi[ax]));
    }
    worst
}

/// The sweep every "run it through the analytic scene" test shares:
/// 120 Hz fixture samples from −25 ms to 325 ms,
/// evaluated over `[0, 200] ms` in 10 ms sub-steps.
fn analytic_sweep() -> (CircleTrajectory, PoseBuffer) {
    let traj = circle(OMEGA_RAD_S);
    let poses = fill(&traj, -25.0, 1000.0 / 120.0, 43);
    (traj, poses)
}

const SWEEP_FROM_MS: f64 = 0.0;
const SWEEP_UNTIL_MS: f64 = 200.0;
const SWEEP_SUBSTEP_MS: i64 = 10;

// Fixture non-vacuity and declared envelope

#[test]
fn the_fixture_stays_inside_its_declared_envelope() {
    let traj = circle(OMEGA_RAD_S);
    // Closed forms for a circle of radius R at rate ω.
    let speed = OMEGA_RAD_S * PATH_RADIUS_M;
    let accel = OMEGA_RAD_S * OMEGA_RAD_S * PATH_RADIUS_M;
    let ang_rate = OMEGA_RAD_S;
    let ang_accel = 0.0_f64;
    println!(
        "fixture motion: |v| = {speed:.4} m/s, |a| = {accel:.4} m/s^2, \
         |w| = {ang_rate:.4} rad/s, |w'| = {ang_accel:.4} rad/s^2"
    );
    println!(
        "declared envelope: {:.1} m/s, {:.1} rad/s, {:.1} m/s^2, {:.1} rad/s^2",
        ENVELOPE[0], ENVELOPE[1], ENVELOPE[2], ENVELOPE[3]
    );
    assert!(speed < ENVELOPE[0], "declared speed must not be falsified");
    assert!(ang_rate < ENVELOPE[1]);
    assert!(accel < ENVELOPE[2]);
    assert!(ang_accel < ENVELOPE[3]);

    // …and the buffer agrees: a query mid-interval is answered, not
    // refused as an envelope falsification.
    let poses = fill(&traj, -25.0, 1000.0 / 120.0, 43);
    let mid = poses.at(ROVER, ts(4.0)).expect("declared envelope holds");
    println!(
        "120 Hz buffer at t = 4 ms: sigma_t = {:.6} mm, sigma_r = {:.6} mrad, interpolated = {}",
        mid.sigma_t.get() * 1e3,
        mid.sigma_r.get() * 1e3,
        mid.interpolated
    );
    // Non-vacuity of the declaration test: a *falsified* declaration is
    // refused, so the assertion above is not true of every buffer.
    let mut tight = PoseBuffer::new().with_motion_envelope(
        PositiveFinite::new(0.01).unwrap(),
        PositiveFinite::new(0.01).unwrap(),
        PositiveFinite::new(0.01).unwrap(),
        PositiveFinite::new(0.01).unwrap(),
    );
    for i in 0..4_i64 {
        let stamp = ts(i as f64 * 8.0);
        tight
            .ingest(RigidBodySample {
                body: ROVER,
                stamp,
                pose: traj.pose_at(stamp).unwrap(),
                mean_marker_error: MEAN_MARKER_ERROR_M,
            })
            .expect("valid pose sample");
    }
    assert_eq!(
        refusal(&tight, ts(4.0)),
        Some(PoseError::Gap),
        "an under-declared envelope must be refused, or the check above proves nothing"
    );
}

/// The uncertainty values are re-derived from the stated assumptions.
#[test]
fn inherited_sigma_figures_re_measured() {
    fn sigma_at_20ms(envelope: f64, yaw_rate_rad_s: f64) -> (f64, f64) {
        let mut poses = PoseBuffer::new().with_motion_envelope(
            PositiveFinite::new(envelope).unwrap(),
            PositiveFinite::new(envelope).unwrap(),
            PositiveFinite::new(envelope).unwrap(),
            PositiveFinite::new(envelope).unwrap(),
        );
        for i in 0..2_i64 {
            #[allow(clippy::cast_precision_loss)]
            let secs = i as f64 * 0.020;
            let stamp = ts(i as f64 * 20.0);
            poses
                .ingest(RigidBodySample {
                    body: ROVER,
                    stamp,
                    pose: Pose::<Body, World>::from_parts(
                        ROVER,
                        (),
                        [0.0; 3],
                        Rotation::from_axis_angle([0.0, 0.0, 1.0], yaw_rate_rad_s * secs).unwrap(),
                    )
                    .expect("finite pose"),
                    mean_marker_error: 0.0,
                })
                .expect("valid pose sample");
        }
        let s = poses.at(ROVER, ts(10.0)).unwrap();
        (s.sigma_t.get(), s.sigma_r.get())
    }

    let (st_stock, sr_stock) = sigma_at_20ms(20.0, 0.0);
    let (st_rover, sr_rover) = sigma_at_20ms(5.0, 0.0);
    let (_, sr_stock_spin) = sigma_at_20ms(20.0, 1.0);
    let (_, sr_rover_spin) = sigma_at_20ms(5.0, 1.0);
    println!("MEASURED, stationary body, 20 ms half-interval:");
    println!(
        "  stock (20,20,20,20): sigma_t = {:.4} mm, sigma_r = {:.4} mrad  \
         (expected: 2.000 mm / 22.05 mrad)",
        st_stock * 1e3,
        sr_stock * 1e3
    );
    println!(
        "  rover (5,5,5,5):     sigma_t = {:.4} mm, sigma_r = {:.4} mrad  \
         (expected: 0.500 mm / 1.800 mrad)",
        st_rover * 1e3,
        sr_rover * 1e3
    );
    println!("MEASURED, body additionally yawing at 1 rad/s:");
    println!("  stock: sigma_r = {:.4} mrad", sr_stock_spin * 1e3);
    println!("  rover: sigma_r = {:.4} mrad", sr_rover_spin * 1e3);

    // The translational figures reproduce exactly.
    assert!((st_stock * 1e3 - 2.000).abs() < 5e-4, "{st_stock}");
    assert!((st_rover * 1e3 - 0.500).abs() < 5e-4, "{st_rover}");
    // The rotational figures do NOT reproduce for a stationary body …
    assert!((sr_stock * 1e3 - 22.05).abs() > 1e-3);
    assert!((sr_rover * 1e3 - 1.800).abs() > 1e-3);
    // … and DO reproduce once the body yaws at 1 rad/s.
    assert!(
        (sr_stock_spin * 1e3 - 22.05).abs() < 5e-3,
        "stock spinning: {}",
        sr_stock_spin * 1e3
    );
    assert!(
        (sr_rover_spin * 1e3 - 1.800).abs() < 5e-3,
        "rover spinning: {}",
        sr_rover_spin * 1e3
    );
}

// Exclusion follows `pose_at(t)` per sub-step

#[test]
fn substep_volumes_contain_the_closed_form_hull_at_every_instant() {
    let (traj, poses) = analytic_sweep();
    let hulls = [rover_hull()];
    let mut policy = MocapHull::new(
        &hulls,
        &poses,
        params(
            SWEEP_SUBSTEP_MS,
            GapPolicy::DropCoverage,
            HullPolicyParams::SUPPRESS,
        ),
    );
    let mask = policy.plan(ts(SWEEP_FROM_MS), ts(SWEEP_UNTIL_MS));
    assert_eq!(mask.substeps(), 20, "200 ms / 10 ms");
    assert_eq!(mask.exclusions().len(), 20);
    assert!(mask.uncovered().is_empty(), "{:?}", mask.uncovered());

    const SAMPLES: usize = 2001;
    let mut checked = 0_usize;
    let mut worst = f64::NEG_INFINITY;
    let mut slack_min = f64::INFINITY;
    for i in 0..SAMPLES {
        #[allow(clippy::cast_precision_loss)]
        let frac = i as f64 / (SAMPLES - 1) as f64;
        let t = ts(SWEEP_FROM_MS + frac * (SWEEP_UNTIL_MS - SWEEP_FROM_MS));
        let (tmin, tmax) = truth_at(&traj, t).bounds_f64();
        let mut covered = false;
        for e in mask.exclusions() {
            if t >= e.volume.from && t <= e.volume.until {
                let p = penetration(&e.volume.volume, tmin, tmax);
                worst = worst.max(p);
                slack_min = slack_min.min(-p);
                assert!(
                    p <= 0.0,
                    "hull sticks {:.6} m out of the sub-step volume at t = {} ns",
                    p,
                    t.as_nanos()
                );
                covered = true;
            }
        }
        assert!(covered, "no sub-step covers t = {} ns", t.as_nanos());
        checked += 1;
    }
    println!(
        "{checked}/{SAMPLES} instants of the closed-form hull lie \
         inside their sub-step volume; worst overshoot {worst:.9} m (<= 0 = contained), \
         tightest margin {slack_min:.6} m"
    );
    assert_eq!(checked, SAMPLES);
    // Non-vacuity: the margin is finite, so the volumes are not
    // arena-sized boxes that would contain anything.
    assert!(
        slack_min < 0.35,
        "volumes are suspiciously loose: {slack_min}"
    );
}

#[test]
fn one_pose_per_frame_would_have_missed_the_hull() {
    // The wrong rule under test: one pose per *frame*, stretched over the
    // whole frame interval. Frame = 200 ms here so the miss is legible;
    // the same construction at any frame length gives the same shape of
    // answer, scaled by how far the body moved.
    fn miss(omega: f64) -> f64 {
        let traj = circle(omega);
        let poses = fill(&traj, -25.0, 1000.0 / 120.0, 43);
        let hull = rover_hull();
        let single = hull.place_at(&poses, ts(SWEEP_FROM_MS)).unwrap();
        let volume = single.aabb().unwrap();
        let mut worst = f64::NEG_INFINITY;
        for i in 0..=2000 {
            #[allow(clippy::cast_precision_loss)]
            let frac = f64::from(i) / 2000.0;
            let t = ts(SWEEP_FROM_MS + frac * (SWEEP_UNTIL_MS - SWEEP_FROM_MS));
            let (tmin, tmax) = truth_at(&traj, t).bounds_f64();
            worst = worst.max(penetration(&volume, tmin, tmax));
        }
        worst.max(0.0)
    }

    let moving = miss(OMEGA_RAD_S);
    let still = miss(0.0);
    println!(
        "one pose per 200 ms frame leaves the hull outside its own \
         exclusion volume by up to {:.1} mm ({moving:.6} m) for the {OMEGA_RAD_S} rad/s circle",
        moving * 1e3
    );
    println!(
        "  instrument non-vacuity: the same measurement on a STATIONARY body reports \
         {still:.9} m — the number tracks the motion, not the method"
    );
    assert!(
        moving > 0.10,
        "the fixture must actually move enough to expose the wrong rule: {moving}"
    );
    assert_eq!(
        still, 0.0,
        "a stationary body must expose no miss, or the instrument reports motion that is not there"
    );

    // …and the sub-stepped policy has no such miss over the same window:
    // that is `substep_volumes_contain_the_closed_form_hull_at_every_instant`.
}

/// The sub-step **bridge** is not decoration: the union of the two
/// boundary placements alone does not contain the hull at every instant
/// inside the sub-step, because a rotating box's axis-aligned extent has
/// interior maxima. Measured here, together with how conservative the
/// declared-envelope bound is relative to that need.
///
/// The containment half of this test is **directional only**: it fails for
/// a bridge of zero, but this fixture's actual need is ~200x smaller than
/// the declared-envelope bound, so containment would also pass for a bridge
/// two orders of magnitude too small. The *magnitude* is asserted
/// separately, against its closed form, in
/// [`the_substep_bridge_equals_its_declared_envelope_closed_form`].
#[test]
fn the_substep_bridge_covers_what_the_endpoints_miss() {
    // A tight hull (no margin, no declared hull error, k = 1, zero marker
    // residual) so the measurement is about the sweep, not about slack;
    // and a fast circle inside the declared envelope: |v| = 0.72 m/s,
    // |w| = 4.8 rad/s, |a| = 3.456 m/s².
    let traj = CircleTrajectory::new(ROVER, [0.0, 0.0, 0.30], 0.15, 4.8, 0.0, 0.15).unwrap();
    let mut poses = envelope_buffer();
    for i in 0..170 {
        #[allow(clippy::cast_precision_loss)]
        let stamp = ts(-25.0 + (1000.0 / 120.0) * i as f64);
        poses
            .ingest(RigidBodySample {
                body: ROVER,
                stamp,
                pose: traj.pose_at(stamp).unwrap(),
                mean_marker_error: 0.0,
            })
            .expect("valid pose sample");
    }
    let hull = truth_hull();
    let hulls = [Hull::new(
        ROVER,
        "tight",
        rover_parts(),
        InflationPolicy::new(0.0, 0.0, 1.0).unwrap(),
    )
    .unwrap()];
    let mut policy = MocapHull::new(
        &hulls,
        &poses,
        params(20, GapPolicy::DropCoverage, HullPolicyParams::SUPPRESS),
    );
    let mask = policy.plan(ts(0.0), ts(1300.0));
    assert_eq!(mask.substeps(), 65);
    assert_eq!(mask.exclusions().len(), 65);

    let mut worst_unbridged = f64::NEG_INFINITY;
    let mut worst_bridged = f64::NEG_INFINITY;
    let mut bridge_m = 0.0_f64;
    for e in mask.exclusions() {
        let (a, b) = (e.volume.from, e.volume.until);
        bridge_m = e.bridge_m;
        // The same union WITHOUT the bridging dilation.
        let (mut lo, mut hi) = hull.place_at(&poses, a).unwrap().bounds_f64();
        let (lo2, hi2) = hull.place_at(&poses, b).unwrap().bounds_f64();
        for ax in 0..3 {
            lo[ax] = lo[ax].min(lo2[ax]);
            hi[ax] = hi[ax].max(hi2[ax]);
        }
        let unbridged = Aabb::new(
            [lo[0] as f32, lo[1] as f32, lo[2] as f32],
            [hi[0] as f32, hi[1] as f32, hi[2] as f32],
        )
        .unwrap();
        for step in 0..=40 {
            let t = Timestamp::from_nanos(
                a.as_nanos() + (b.as_nanos() - a.as_nanos()) * i64::from(step) / 40,
            );
            let (tmin, tmax) = truth_at(&traj, t).bounds_f64();
            worst_unbridged = worst_unbridged.max(penetration(&unbridged, tmin, tmax));
            worst_bridged = worst_bridged.max(penetration(&e.volume.volume, tmin, tmax));
        }
    }
    println!(
        "over 65 sub-steps of 20 ms, the endpoint union ALONE leaves the \
         hull outside by up to {:.4} mm; the bridged volume contains it everywhere (worst \
         overshoot {:.6} mm). The bridge itself is {:.2} mm — the bound for a body at the \
         DECLARED 5 m/s / 5 rad/s limit, {:.0}x what this fixture's actual motion needs.",
        worst_unbridged * 1e3,
        worst_bridged * 1e3,
        bridge_m * 1e3,
        bridge_m / worst_unbridged.max(1e-9)
    );
    assert!(
        worst_unbridged > 0.0,
        "the endpoint union must actually miss, or the bridge proves nothing: {worst_unbridged}"
    );
    assert!(
        worst_bridged <= 0.0,
        "the bridged volume must contain the hull: {worst_bridged}"
    );
    println!(
        "  NOTE: containment alone is directional. This fixture needs {:.4} mm and gets \
         {:.2} mm, so containment would still pass for a bridge {:.0}x too small; the magnitude \
         is pinned by `the_substep_bridge_equals_its_declared_envelope_closed_form`.",
        worst_unbridged * 1e3,
        bridge_m * 1e3,
        bridge_m / worst_unbridged.max(1e-9)
    );
}

/// The bridge **magnitude**, asserted against the closed form the module
/// derives — `(v_max + w_max*max_reach)*h/2` — re-derived here from the
/// buffer's declared envelope and the hull's own largest part reach, for
/// every sub-step of five sub-step lengths.
///
/// Why this exists: no containment assertion in this suite measures the
/// constant (see the note printed by
/// [`the_substep_bridge_covers_what_the_endpoints_miss`]), so without this
/// the `0.5` factor would be pinned only by the golden digest.
#[test]
fn the_substep_bridge_equals_its_declared_envelope_closed_form() {
    let (_traj, poses) = analytic_sweep();
    let hulls = [rover_hull()];

    // Re-derived from the declaration and the geometry, not read back from
    // the policy.
    let max_reach = rover_parts()
        .iter()
        .map(HullPart::reach)
        .fold(0.0_f64, f64::max);
    let point_speed = poses.max_speed() + poses.max_angular_rate() * max_reach;

    let mut checked = 0_usize;
    for ms in [50_i64, 20, 10, 5, 2] {
        let mut policy = MocapHull::new(
            &hulls,
            &poses,
            params(ms, GapPolicy::DropCoverage, HullPolicyParams::SUPPRESS),
        );
        let mask = policy.plan(ts(SWEEP_FROM_MS), ts(SWEEP_UNTIL_MS));
        assert!(!mask.exclusions().is_empty());
        for e in mask.exclusions() {
            let h = (e.volume.until - e.volume.from).as_secs_f64();
            let expected = point_speed * 0.5 * h;
            assert!(
                (e.bridge_m - expected).abs() < 1e-15,
                "bridge at {ms} ms: {} vs closed form {expected}",
                e.bridge_m
            );
            checked += 1;
        }
    }
    assert!(checked > 0, "no bridge was measured: vacuous");

    // Instrument non-vacuity — the assertion must *discriminate*, not
    // merely hold. At h = 10 ms the closed form must differ, by far more
    // than the 1e-15 m tolerance, from the two nearest wrong rules: a whole
    // sub-step instead of half, and a translation-only bound that drops the
    // rotational term.
    let h = 0.010_f64;
    let right = point_speed * 0.5 * h;
    let whole_step = point_speed * h;
    let translation_only = poses.max_speed() * 0.5 * h;
    assert!(
        max_reach > 0.0,
        "the rotational term must be present at all"
    );
    assert!((right - whole_step).abs() > 1e-9, "{right} vs {whole_step}");
    assert!(
        (right - translation_only).abs() > 1e-9,
        "{right} vs {translation_only}"
    );
    println!(
        "{checked} sub-step bridges over 5 sub-step lengths equal \
         `(v_max + w_max*max_reach)*h/2` to < 1e-15 m. max_reach = {max_reach:.6} m, point-speed \
         bound = {point_speed:.6} m/s; at h = 10 ms the closed form is {:.6} mm, against \
         {:.6} mm for a whole-step rule and {:.6} mm for a translation-only rule — the assertion \
         separates all three.",
        right * 1e3,
        whole_step * 1e3,
        translation_only * 1e3
    );
}

#[test]
fn each_substep_boundary_is_a_fresh_pose_at_query() {
    let (_traj, poses) = analytic_sweep();
    let hulls = [rover_hull()];
    let mut policy = MocapHull::new(
        &hulls,
        &poses,
        params(
            SWEEP_SUBSTEP_MS,
            GapPolicy::DropCoverage,
            HullPolicyParams::SUPPRESS,
        ),
    );
    let mask = policy.plan(ts(SWEEP_FROM_MS), ts(SWEEP_UNTIL_MS));

    // One render per sub-step boundary, at distinct instants.
    assert_eq!(mask.renders().len(), 21);
    let plan = SubStepPlan::new(
        ts(SWEEP_FROM_MS),
        ts(SWEEP_UNTIL_MS),
        Duration::from_millis(SWEEP_SUBSTEP_MS),
        4096,
    );
    for (k, render) in mask.renders().iter().enumerate() {
        #[allow(clippy::cast_possible_truncation)]
        let expected = plan.boundary(k as u32);
        assert_eq!(render.stamp, expected, "render {k}");
        // The placement is exactly what the pose seam answers at that
        // instant — recomputed here from the buffer, independently.
        let independent = rover_hull().place_at(&poses, expected).unwrap();
        assert_eq!(render.hull, independent, "render {k} is not `pose_at(t)`");
    }

    // Every sub-step volume differs from every other: the exclusion tracks
    // the pose, it is not one box repeated.
    let mut boxes: Vec<([u32; 3], [u32; 3])> = mask
        .exclusions()
        .iter()
        .map(|e| {
            (
                e.volume.volume.min().map(f32::to_bits),
                e.volume.volume.max().map(f32::to_bits),
            )
        })
        .collect();
    let total = boxes.len();
    boxes.sort_unstable();
    boxes.dedup();
    println!(
        "{} distinct volumes over {total} sub-steps; \
         21 placements, each equal to `PoseBuffer::at` at its own boundary instant",
        boxes.len()
    );
    assert_eq!(boxes.len(), total, "sub-step volumes must not repeat");

    // Non-vacuity of the de-duplication instrument: it must collapse a
    // list that really does repeat.
    let mut repeated = vec![boxes[0], boxes[0], boxes[1]];
    repeated.sort_unstable();
    repeated.dedup();
    assert_eq!(repeated.len(), 2, "dedup instrument does not deduplicate");
}

#[test]
fn substep_count_follows_the_configured_length() {
    let (_traj, poses) = analytic_sweep();
    let hulls = [rover_hull()];
    for (ms, expected) in [(50_i64, 4_u32), (10, 20), (5, 40), (2, 100)] {
        let mut policy = MocapHull::new(
            &hulls,
            &poses,
            params(ms, GapPolicy::DropCoverage, HullPolicyParams::SUPPRESS),
        );
        let mask = policy.plan(ts(SWEEP_FROM_MS), ts(SWEEP_UNTIL_MS));
        assert_eq!(mask.substeps(), expected, "max_substep = {ms} ms");
        assert_eq!(mask.exclusions().len() as u32, expected);
        assert!(!mask.clamped());
    }
    // The cap is honoured and reported.
    let mut policy = MocapHull::new(
        &hulls,
        &poses,
        HullPolicyParams::new(
            Duration::from_millis(1),
            8,
            GapPolicy::DropCoverage,
            HullPolicyParams::SUPPRESS,
        )
        .unwrap(),
    );
    let mask = policy.plan(ts(SWEEP_FROM_MS), ts(SWEEP_UNTIL_MS));
    assert_eq!(mask.substeps(), 8);
    assert!(mask.clamped(), "hitting the cap must be reported");
}

#[test]
fn the_seam_window_runs_from_the_previous_instant() {
    let (_traj, poses) = analytic_sweep();
    let hulls = [rover_hull()];
    let mut policy = MocapHull::new(
        &hulls,
        &poses,
        params(
            SWEEP_SUBSTEP_MS,
            GapPolicy::DropCoverage,
            HullPolicyParams::SUPPRESS,
        ),
    );
    // First call: no earlier instant, so a single-instant window.
    let first = policy.mask_detailed(&DynCtx::new(ts(0.0)));
    assert_eq!(first.window(), (ts(0.0), ts(0.0)));
    assert_eq!(first.substeps(), 1);
    // Second call: the window closes the gap since the first, so the
    // covered intervals are contiguous — no unmasked hole in time.
    let second = policy.mask_detailed(&DynCtx::new(ts(50.0)));
    assert_eq!(second.window(), (ts(0.0), ts(50.0)));
    assert_eq!(second.substeps(), 5);
    assert_eq!(second.exclusions().first().unwrap().volume.from, ts(0.0));
    assert_eq!(second.exclusions().last().unwrap().volume.until, ts(50.0));
    // The integration path sees the same count of volumes, and besides them only
    // the per-mask factor
    // (`the_seam_projection_carries_the_configured_occupied_weight`).
    let seam = DynamicsPolicy::mask(&mut policy, &DynCtx::new(ts(100.0)));
    assert_eq!(seam.exclusions().len(), 5);
    assert_eq!(policy.last_evaluated(), Some(ts(100.0)));
}

#[test]
fn an_out_of_order_call_does_not_move_the_evaluation_cursor_backwards() {
    let (_traj, poses) = analytic_sweep();
    let hulls = [rover_hull()];
    let mut policy = MocapHull::new(
        &hulls,
        &poses,
        params(
            SWEEP_SUBSTEP_MS,
            GapPolicy::DropCoverage,
            HullPolicyParams::SUPPRESS,
        ),
    );
    policy.mask_detailed(&DynCtx::new(ts(0.0)));
    policy.mask_detailed(&DynCtx::new(ts(100.0)));
    assert_eq!(policy.last_evaluated(), Some(ts(100.0)));

    // An older context must not replace the maximum instant already seen.
    policy.mask_detailed(&DynCtx::new(ts(50.0)));
    assert_eq!(policy.last_evaluated(), Some(ts(100.0)));
}

// Tracking gaps

/// Buffer with a **tracking dropout**: two clusters 60 ms apart, which is
/// wider than the 20 ms `max_extrapolation`. Cause 1 of `PoseError::Gap`.
fn dropout_buffer() -> (CircleTrajectory, PoseBuffer) {
    let traj = circle(OMEGA_RAD_S);
    let mut poses = envelope_buffer();
    for ms in [
        0.0, 10.0, 20.0, 30.0, 40.0, 100.0, 110.0, 120.0, 130.0, 140.0,
    ] {
        let stamp = ts(ms);
        poses
            .ingest(RigidBodySample {
                body: ROVER,
                stamp,
                pose: traj.pose_at(stamp).unwrap(),
                mean_marker_error: MEAN_MARKER_ERROR_M,
            })
            .expect("valid pose sample");
    }
    (traj, poses)
}

/// Buffer whose samples are all **10 ms apart** — inside
/// `max_extrapolation`, so this is *not* a dropout — but whose observed
/// motion falsifies the declared 5 m/s envelope with a 1 m jump. Cause 2 of
/// `PoseError::Gap`.
fn falsified_envelope_buffer() -> PoseBuffer {
    let mut poses = envelope_buffer();
    for (i, x) in [0.0_f64, 0.01, 1.01, 1.02].into_iter().enumerate() {
        #[allow(clippy::cast_precision_loss)]
        let stamp = ts(i as f64 * 10.0);
        poses
            .ingest(RigidBodySample {
                body: ROVER,
                stamp,
                pose: Pose::<Body, World>::from_parts(
                    ROVER,
                    (),
                    [x, 0.0, 0.30],
                    Rotation::identity(),
                )
                .expect("finite pose"),
                mean_marker_error: MEAN_MARKER_ERROR_M,
            })
            .expect("valid pose sample");
    }
    poses
}

#[test]
fn both_documented_causes_of_gap_are_present_in_the_fixtures() {
    // Cause 1 — separation wider than `max_extrapolation`.
    let (_traj, poses) = dropout_buffer();
    assert_eq!(poses.max_extrapolation(), Duration::from_millis(20));
    for ms in [50.0, 60.0, 70.0, 80.0, 90.0] {
        assert_eq!(
            refusal(&poses, ts(ms)),
            Some(PoseError::Gap),
            "cause 1 at {ms} ms"
        );
    }
    // …and the surrounding stretches DO answer, so the fixture is a
    // dropout rather than an empty buffer.
    assert!(poses.at(ROVER, ts(35.0)).is_ok());
    assert!(poses.at(ROVER, ts(105.0)).is_ok());

    // Cause 2 — samples close enough in time, motion outside the
    // declaration.
    let poses = falsified_envelope_buffer();
    for pair in [(0.0, 10.0), (10.0, 20.0), (20.0, 30.0)] {
        let sep = ts(pair.1) - ts(pair.0);
        assert!(
            sep <= poses.max_extrapolation(),
            "cause 2 fixture must not also be a time dropout: {sep:?}"
        );
    }
    assert_eq!(
        refusal(&poses, ts(15.0)),
        Some(PoseError::Gap),
        "cause 2: chord 1.00 m over 10 ms = 100 m/s falsifies the declared 5 m/s"
    );
    // Non-vacuity: an exact sample instant is still answered, so the
    // refusal above is about the bracket, not about the body.
    assert!(poses.at(ROVER, ts(0.0)).is_ok());
    println!(
        "both documented causes of `PoseError::Gap` reproduced — \
         (1) 60 ms dropout > 20 ms max_extrapolation, (2) 1.00 m chord in 10 ms vs a declared \
         5 m/s, with all sample spacings <= max_extrapolation"
    );
}

/// The coverage loss must be **reported**, not merely absent: the uncovered
/// windows must name the body, carry the refusal's own reason, and tile the
/// evaluated window exactly — one per sub-step, contiguous, `from` to
/// `until`, no hole and no overlap. A policy that quietly emitted nothing
/// at all fails the tiling; one that emitted a volume from any pose fails
/// the first two assertions.
fn assert_loss_is_reported(
    mask: &HullMask,
    from: Timestamp,
    until: Timestamp,
    substeps: u32,
    reason: UncoveredReason,
) {
    assert_eq!(mask.substeps(), substeps);
    assert!(
        mask.exclusions().is_empty(),
        "no volume may be emitted across a gap: {:?}",
        mask.exclusions()
    );
    assert!(
        mask.renders().is_empty(),
        "no placement is possible across a gap: {} emitted",
        mask.renders().len()
    );
    assert_eq!(
        u32::try_from(mask.uncovered().len()).unwrap(),
        substeps,
        "every lost sub-step must be reported"
    );
    let mut cursor = from;
    for w in mask.uncovered() {
        assert_eq!(w.body, ROVER, "the loss must name the body");
        assert_eq!(w.reason, reason);
        assert_eq!(w.from, cursor, "uncovered windows must be contiguous");
        assert!(w.until > w.from, "an uncovered window must span time");
        cursor = w.until;
    }
    assert_eq!(
        cursor, until,
        "the reported loss must cover the whole window"
    );
}

/// How many of `points` this mask attenuates at `t`, and how many it leaves
/// at the exact arithmetic identity.
fn probe(mask: &HullMask, points: &[[f32; 3]], t: Timestamp) -> (usize, usize) {
    let (mut masked, mut neutral) = (0_usize, 0_usize);
    for p in points {
        if mask.weight_factor_q16(*p, t) == RESP_ONE {
            for w in [0_u16, 1, 64, 4096, u16::MAX] {
                assert_eq!(mask.attenuate(w, *p, t), w, "RESP_ONE must be the identity");
            }
            neutral += 1;
        } else {
            masked += 1;
        }
    }
    (masked, neutral)
}

/// The centre of the closed-form hull at `t` — a point certainly inside the
/// entity, the witness for what a mask does (or does not do) where the
/// entity actually is.
fn truth_centre(traj: &CircleTrajectory, t: Timestamp) -> [f32; 3] {
    let (lo, hi) = truth_at(traj, t).bounds_f64();
    #[allow(clippy::cast_possible_truncation)]
    core::array::from_fn(|ax| ((lo[ax] + hi[ax]) * 0.5) as f32)
}

#[test]
fn dropout_gap_removes_coverage() {
    let (traj, poses) = dropout_buffer();
    let hulls = [rover_hull()];
    let mut policy = MocapHull::new(
        &hulls,
        &poses,
        params(10, GapPolicy::DropCoverage, HullPolicyParams::SUPPRESS),
    );
    // By hand: every sub-step of [50, 90] ms lies strictly inside the one
    // sample interval 40 -> 100 ms, which is the only interval meeting it;
    // 60 ms > the 20 ms `max_extrapolation`, so the seam's interval answer
    // is `Gap(Dropout)` and that is the reported reason.
    let mask = policy.plan(ts(50.0), ts(90.0));
    assert_loss_is_reported(
        &mask,
        ts(50.0),
        ts(90.0),
        4,
        UncoveredReason::Interval(GapReason::Dropout),
    );

    // The RESIDUAL, measured rather than argued: the entity is still
    // physically there, and this mask does nothing about it. The witnesses
    // are the closed-form hull's own centre at each instant of the gap.
    let gap_instants: Vec<Timestamp> = [50.0, 60.0, 70.0, 80.0, 90.0].map(ts).to_vec();
    let witnesses: Vec<[f32; 3]> = gap_instants
        .iter()
        .map(|t| truth_centre(&traj, *t))
        .collect();
    let (mut masked, mut neutral) = (0_usize, 0_usize);
    for (t, p) in gap_instants.iter().zip(&witnesses) {
        let (m, n) = probe(&mask, core::slice::from_ref(p), *t);
        masked += m;
        neutral += n;
    }
    assert_eq!(masked, 0);
    assert_eq!(neutral, gap_instants.len());

    // Instrument non-vacuity, both directions.
    //  (a) The same probe CAN see masking: over the tracked stretch the
    //      same witness construction is fully suppressed at every instant.
    let tracked = policy.plan(ts(0.0), ts(40.0));
    assert_eq!(tracked.exclusions().len(), 4);
    assert!(tracked.uncovered().is_empty());
    let tracked_instants: Vec<Timestamp> = [0.0, 10.0, 20.0, 30.0, 40.0].map(ts).to_vec();
    let (mut t_masked, mut t_neutral) = (0_usize, 0_usize);
    for t in &tracked_instants {
        let (m, n) = probe(&tracked, &[truth_centre(&traj, *t)], *t);
        t_masked += m;
        t_neutral += n;
    }
    assert_eq!(
        t_masked,
        tracked_instants.len(),
        "the probe must be able to observe masking, or the gap result proves nothing"
    );
    assert_eq!(t_neutral, 0);
    //  (b) The witnesses really move, so the mask is not being asked the
    //      same question five times — and *how far* they move is the size
    //      of the residual, so it is computed here rather than left to be
    //      read off one axis of the printed triple below.
    assert!(
        witnesses[0] != witnesses[4],
        "the entity must move across the gap: {witnesses:?}"
    );
    let delta: [f64; 3] =
        core::array::from_fn(|ax| f64::from(witnesses[4][ax]) - f64::from(witnesses[0][ax]));
    let residual_m = delta.iter().map(|d| d * d).sum::<f64>().sqrt();
    // Closed form for the same 40 ms of this circular fixture: the arc
    // length `R·ω·Δt`. The witnesses trace a chord of it, so the measured
    // value is slightly the smaller of the two.
    let closed_form_m = PATH_RADIUS_M * OMEGA_RAD_S * 0.040;
    assert!(
        residual_m <= closed_form_m && closed_form_m - residual_m < 1.0e-4,
        "unmasked displacement {residual_m:.6} m must be the chord of the closed-form arc \
         {closed_form_m:.6} m"
    );
    // …and it is an order of magnitude larger than the x-component of the
    // same triple. Reading that one component off the printed triple gives
    // ~3 mm; the two assertions below fail on that reading.
    assert!(
        residual_m > 0.030,
        "the residual must be tens of millimetres, not millimetres: {residual_m}"
    );
    assert!(
        residual_m > 10.0 * delta[0].abs(),
        "the x-component alone is not the residual: {:e} vs {:e}",
        delta[0].abs(),
        residual_m
    );

    println!(
        "4/4 sub-steps of [50, 90] ms reported \
         `UncoveredReason::Interval(GapReason::Dropout)`, tiling the window contiguously; \
         0 exclusion volumes, 0 placements, 0 poses reused."
    );
    println!(
        "  RESIDUAL, measured: at all {} instants of the gap the entity's own centre \
         ({:.4}, {:.4}, {:.4}) -> ({:.4}, {:.4}, {:.4}) m gets weight factor exactly {RESP_ONE} \
         and `attenuate(w) == w` for every w — {masked} masked, {neutral} neutral. The same \
         probe over the tracked stretch: {t_masked} masked, {t_neutral} neutral. The policy \
         REPORTS the under-exclusion; it does not remove it.",
        gap_instants.len(),
        witnesses[0][0],
        witnesses[0][1],
        witnesses[0][2],
        witnesses[4][0],
        witnesses[4][1],
        witnesses[4][2],
    );
    println!(
        "  RESIDUAL, size: over the 40 ms gap that centre moves {:.4} mm in a straight line \
         (closed-form arc R*omega*dt = {:.4} mm; the witnesses trace its chord). Per axis the \
         move is ({:.4}, {:.4}, {:.4}) mm — the displacement is the NORM of that triple, not \
         any one of its components.",
        residual_m * 1e3,
        closed_form_m * 1e3,
        delta[0] * 1e3,
        delta[1] * 1e3,
        delta[2] * 1e3,
    );
}

/// The **mixed sub-step**: one boundary the buffer answers, the other it
/// refuses. This is the first sub-step of every real dropout, and it is the
/// branch class the removed gap-inflation arm lived in — so it is the one
/// place where "build the volume from whichever boundary placed" or
/// "substitute a stale render on refusal" would look plausible and be
/// unsound. Every other gap fixture here refuses at *every* boundary and
/// therefore cannot see it.
///
/// `plan(40, 60)` on the dropout fixture, 10 ms sub-steps: 40 ms is an
/// ingested sample, 50 ms and 60 ms are inside the 60 ms dropout. So
/// `[40, 50]` is `(Ok, Err)` — mixed — and `[50, 60]` is `(Err, Err)`.
///
/// Both sub-steps meet the sample interval 40 -> 100 ms (60 ms > the
/// 20 ms `max_extrapolation`), so the interval gate refuses both before
/// either placement is used and the reported reason is the seam's
/// `Gap(Dropout)`, not the placement's `PoseGap`.
#[test]
fn a_mixed_substep_emits_no_volume_and_reports_the_loss() {
    let (traj, poses) = dropout_buffer();
    let hulls = [rover_hull()];
    let mut policy = MocapHull::new(
        &hulls,
        &poses,
        params(10, GapPolicy::DropCoverage, HullPolicyParams::SUPPRESS),
    );

    // The fixture really is mixed, asserted at the buffer before the policy
    // is involved: one of this sub-step's two boundaries answers.
    assert!(
        poses.at(ROVER, ts(40.0)).is_ok(),
        "the 40 ms boundary must answer, or this is not a mixed sub-step"
    );
    assert_eq!(refusal(&poses, ts(50.0)), Some(PoseError::Gap));
    assert_eq!(refusal(&poses, ts(60.0)), Some(PoseError::Gap));

    let mask = policy.plan(ts(40.0), ts(60.0));
    assert_eq!(mask.substeps(), 2);

    // Exactly one boundary placed, so exactly one render — and the mixed
    // sub-step must not turn that single placement into a volume.
    assert_eq!(
        mask.renders().len(),
        1,
        "one boundary answered, so exactly one render: {} emitted",
        mask.renders().len()
    );
    assert_eq!(mask.renders()[0].stamp, ts(40.0));
    assert_eq!(mask.renders()[0].body, ROVER);
    assert!(
        mask.exclusions().is_empty(),
        "no volume may be built from a sub-step one of whose boundaries the buffer refused: {:?}",
        mask.exclusions()
    );

    // …and *both* sub-steps, the mixed one included, are reported lost,
    // contiguously and with the refusal's own reason. A one-sided volume
    // would take the first of these two away.
    assert_eq!(
        mask.uncovered().len(),
        2,
        "the mixed sub-step's loss must be reported too"
    );
    let mut cursor = ts(40.0);
    for w in mask.uncovered() {
        assert_eq!(w.body, ROVER, "the loss must name the body");
        assert_eq!(w.reason, UncoveredReason::Interval(GapReason::Dropout));
        assert_eq!(w.from, cursor, "uncovered windows must be contiguous");
        assert!(w.until > w.from, "an uncovered window must span time");
        cursor = w.until;
    }
    assert_eq!(cursor, ts(60.0), "the reported loss must cover [40, 60] ms");

    // Nothing is masked inside the mixed sub-step, at the entity's own
    // position included: one surviving render is not a cover.
    let inside_mixed = ts(45.0);
    let (masked, neutral) = probe(&mask, &[truth_centre(&traj, inside_mixed)], inside_mixed);
    assert_eq!(masked, 0);
    assert_eq!(neutral, 1);

    // Instrument non-vacuity, same policy, same probe, one sub-step
    // earlier — where both boundaries answer — a volume IS emitted and the
    // same witness construction IS masked.
    let covered = policy.plan(ts(30.0), ts(40.0));
    assert_eq!(covered.exclusions().len(), 1);
    assert_eq!(covered.renders().len(), 2);
    assert!(covered.uncovered().is_empty());
    let (c_masked, c_neutral) = probe(&covered, &[truth_centre(&traj, ts(35.0))], ts(35.0));
    assert_eq!(
        c_masked, 1,
        "the probe must be able to observe masking, or the mixed result proves nothing"
    );
    assert_eq!(c_neutral, 0);

    println!(
        "plan([40, 60] ms) over the dropout fixture — \
         (Ok, Err) then (Err, Err) — gives {} exclusions, {} uncovered windows and {} render; \
         the answered 40 ms boundary produces a render and NOT a volume, and the mixed \
         sub-step's coverage loss is reported like any other. Control at [30, 40] ms \
         (both boundaries answered): {} exclusion, {} uncovered, {} renders, {c_masked} of 1 \
         masked.",
        mask.exclusions().len(),
        mask.uncovered().len(),
        mask.renders().len(),
        covered.exclusions().len(),
        covered.uncovered().len(),
        covered.renders().len(),
    );
}

#[test]
fn envelope_falsification_gap_removes_coverage() {
    let poses = falsified_envelope_buffer();
    let hulls = [rover_hull()];
    let mut policy = MocapHull::new(
        &hulls,
        &poses,
        params(2, GapPolicy::DropCoverage, HullPolicyParams::SUPPRESS),
    );
    // By hand: every sub-step of [12, 18] ms lies strictly inside the one
    // sample interval 10 -> 20 ms, 10 ms long (no dropout), whose chord of
    // 1.00 m is 100 m/s against the declared 5 m/s: `Gap(Falsified)`.
    let mask = policy.plan(ts(12.0), ts(18.0));
    assert_loss_is_reported(
        &mask,
        ts(12.0),
        ts(18.0),
        3,
        UncoveredReason::Interval(GapReason::Falsified),
    );

    // The RESIDUAL for this cause. There is no closed-form truth here: the
    // declaration the buffer would interpolate under has been falsified,
    // which is precisely why it refuses. So the witnesses are the two
    // *answered* sample positions bracketing the gap — x = 0.01 m at 10 ms
    // and x = 1.01 m at 20 ms, both at z = 0.30 m. Wherever the entity was
    // during [12, 18] ms, this mask attenuates neither of them.
    let witnesses = [[0.01_f32, 0.0, 0.30], [1.01_f32, 0.0, 0.30]];
    let mut neutral = 0_usize;
    for step in 0..=6 {
        let t = ts(12.0 + f64::from(step));
        let (m, n) = probe(&mask, &witnesses, t);
        assert_eq!(m, 0, "nothing may be masked during the gap at {t:?}");
        neutral += n;
    }
    assert_eq!(neutral, 7 * witnesses.len());

    // Instrument non-vacuity. Not inside this fixture any more: the
    // degenerate window at its 0 ms sample meets the interval 0 -> 10 ms,
    // whose checks include the triple 0 / 10 / 20 ms, and that triple's
    // velocity change (1 m/s to 100 m/s in 10 ms) falsifies the declared
    // 5 m/s^2 — so the gate refuses it too. The conformant straight line
    // at 2 m/s has the same 10 ms spacing and the same body height; the
    // degenerate window at its 0 ms sample DOES produce an exclusion that
    // masks the body's own centre.
    let refused = MocapHull::new(
        &hulls,
        &poses,
        params(2, GapPolicy::DropCoverage, HullPolicyParams::SUPPRESS),
    )
    .plan(ts(0.0), ts(0.0));
    assert!(refused.exclusions().is_empty());
    assert_eq!(
        refused.uncovered().first().map(|w| w.reason),
        Some(UncoveredReason::Interval(GapReason::Falsified))
    );
    let conformant = straight_line_buffer(2.0);
    let mut at_a_sample = MocapHull::new(
        &hulls,
        &conformant,
        params(2, GapPolicy::DropCoverage, HullPolicyParams::SUPPRESS),
    );
    let tracked = at_a_sample.plan(ts(0.0), ts(0.0));
    assert_eq!(tracked.exclusions().len(), 1);
    assert!(tracked.uncovered().is_empty());
    let (t_masked, t_neutral) = probe(&tracked, &[[0.0_f32, 0.0, 0.30]], ts(0.0));
    assert_eq!(
        t_masked, 1,
        "the probe must be able to observe masking, or the gap result proves nothing"
    );
    assert_eq!(t_neutral, 0);

    println!(
        "3/3 sub-steps of [12, 18] ms reported \
         `UncoveredReason::Interval(GapReason::Falsified)` — a falsified motion envelope, not a \
         time dropout — tiling the window contiguously; 0 exclusion volumes, 0 placements, \
         0 poses reused."
    );
    println!(
        "  RESIDUAL, measured: over 7 instants x 2 bracketing sample positions ({neutral} \
         probes) the weight factor is exactly {RESP_ONE} and `attenuate(w) == w`; the same \
         probe at the 0 ms sample of a conformant 2 m/s line masks {t_masked} of 1. The policy \
         REPORTS the under-exclusion; it does not remove it."
    );
}

// The conditional bound: a falsified bracket inside a sub-step

/// The excursion the fixtures below make inside one sub-step, metres. 5 m
/// across a 10 ms bracket is 500 m/s against a declared 5 m/s.
const EXCURSION_M: f64 = 5.0;

/// One sample of a body sitting at `[x, 0, 0.30]` with identity rotation.
fn ingest_at(poses: &mut PoseBuffer, ms: f64, x: f64) {
    poses
        .ingest(RigidBodySample {
            body: ROVER,
            stamp: ts(ms),
            pose: Pose::<Body, World>::from_parts(ROVER, (), [x, 0.0, 0.30], Rotation::identity())
                .expect("finite pose"),
            mean_marker_error: MEAN_MARKER_ERROR_M,
        })
        .expect("valid pose sample");
}

/// A buffer over `[0, 20] ms` with a sample at 0 ms, at 20 ms and at every
/// instant in `also` — all at the origin — plus one sample at
/// `excursion_ms` displaced `x` metres along +x.
///
/// With `x = EXCURSION_M` the declared envelope is falsified in the two
/// brackets adjacent to `excursion_ms` and nowhere else; with `x = 0.0` the
/// body is stationary and the same instants are the **conformant twin**,
/// sample for sample.
fn interior_excursion_buffer(also: &[f64], excursion_ms: f64, x: f64) -> PoseBuffer {
    let mut poses = envelope_buffer();
    for ms in [0.0, 20.0].iter().chain(also.iter()) {
        assert!(
            (ms - excursion_ms).abs() > 1e-9,
            "the excursion must not land on a sample this fixture places at the origin: {ms} ms"
        );
        ingest_at(&mut poses, *ms, 0.0);
    }
    ingest_at(&mut poses, excursion_ms, x);
    poses
}

/// Samples at 0 / 10 / 20 ms on a straight line at `v` m/s from the origin —
/// constant velocity, zero acceleration, so the declared envelope holds
/// everywhere for `v` below it.
fn straight_line_buffer(v: f64) -> PoseBuffer {
    let mut poses = envelope_buffer();
    for i in 0..3 {
        let ms = 10.0 * f64::from(i);
        ingest_at(&mut poses, ms, v * ms * 1e-3);
    }
    poses
}

/// The separation along +x between `v`'s upper face and the lower face of
/// the box starting at `min`, metres. Positive means strictly disjoint: the
/// box begins that far beyond where the volume ends.
fn x_gap(v: &Aabb, min: [f64; 3]) -> f64 {
    min[0] - f64::from(v.max()[0])
}

/// This is the construction that `HullRender::total_dilation_m`'s contract is
/// written about, and it is *not* the emitted `ExclusionVolume`.
fn render_union(mask: &HullMask, poses: &PoseBuffer) -> ([f64; 3], [f64; 3]) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for r in mask.renders() {
        let (dlo, dhi) = truth_hull().place_at(poses, r.stamp).unwrap().bounds_f64();
        let d = r.total_dilation_m();
        for ax in 0..3 {
            lo[ax] = lo[ax].min(dlo[ax] - d);
            hi[ax] = hi[ax].max(dhi[ax] + d);
        }
    }
    (lo, hi)
}

/// The sub-step bound is a bound **only where the declared envelope holds
/// across the whole sub-step**, so the policy claims it only over a
/// sub-step the pose seam assesses.
///
/// `PoseBuffer::at` checks the declaration on a bracket a query
/// *interpolates within* (and on the interval an extrapolation continues
/// from); an exact-sample hit returns the stored sample with no check at
/// all. Sub-step boundaries normally land on sample instants, so a bracket
/// lying strictly inside a sub-step whose two boundaries are exact hits is
/// examined by no placement. `PoseBuffer::assess_interval` examines it.
///
/// Three samples 10 ms apart, one 20 ms sub-step, `GapPolicy::DropCoverage`,
/// `SUPPRESS`: with a 5 m excursion at the 10 ms sample (500 m/s against a
/// declared 5 m/s) the sub-step emits **no volume** and is reported
/// `Interval(GapReason::Falsified)`; the conformant twins — the same
/// instants stationary, and a straight line at 2 m/s — keep their bound.
#[test]
fn a_falsified_bracket_inside_a_substep_is_refused_and_reported() {
    let poses = interior_excursion_buffer(&[], 10.0, EXCURSION_M);

    // 1 · The seam answers all three sample instants — the 10 ms excursion
    //     included — and refuses every interior instant it has to
    //     interpolate for. No boundary placement sees the falsified bracket.
    for ms in [0.0, 10.0, 20.0] {
        let s = poses
            .at(ROVER, ts(ms))
            .unwrap_or_else(|e| panic!("sample instant {ms} ms must be answered: {e:?}"));
        assert!(
            !s.interpolated,
            "sample instant {ms} ms must be an exact hit, or it is not the case under test"
        );
    }
    for ms in [2.5, 5.0, 7.5, 12.5, 15.0, 17.5] {
        assert_eq!(
            refusal(&poses, ts(ms)),
            Some(PoseError::Gap),
            "an interpolated instant inside the falsified bracket must be refused: {ms} ms"
        );
    }
    let observed_speed = EXCURSION_M / 0.010;
    assert!(
        observed_speed > 50.0 * ENVELOPE[0],
        "the fixture must falsify the declaration by a wide margin: {observed_speed} m/s \
         against {} m/s",
        ENVELOPE[0]
    );

    // 2 · Both boundaries of the single sub-step are exact-sample hits, so
    //     both place and both render — and the interval gate still refuses
    //     the sub-step: no volume, one reported window over all of it.
    let hulls = [rover_hull()];
    let mut policy = MocapHull::new(
        &hulls,
        &poses,
        params(20, GapPolicy::DropCoverage, HullPolicyParams::SUPPRESS),
    );
    let mask = policy.plan(ts(0.0), ts(20.0));
    assert_eq!(mask.substeps(), 1);
    assert!(
        mask.exclusions().is_empty(),
        "no volume over a falsified sub-step: {:?}",
        mask.exclusions()
    );
    assert_eq!(mask.renders().len(), 2, "both boundaries placed");
    let [window] = mask.uncovered() else {
        panic!("one sub-step, one reported window: {:?}", mask.uncovered());
    };
    assert_eq!(window.body, ROVER);
    assert_eq!((window.from, window.until), (ts(0.0), ts(20.0)));
    assert_eq!(
        window.reason,
        UncoveredReason::Interval(GapReason::Falsified)
    );

    // 3 · Nothing masks the entity at its own answered 10 ms sample — the
    //     residual is unchanged — but it is now inside a reported window.
    let inside = rover_hull()
        .place_at(&poses, ts(10.0))
        .expect("the buffer answers its own sample");
    let (lo, hi) = inside.bounds_f64();
    #[allow(clippy::cast_possible_truncation)]
    let centre: [f32; 3] = core::array::from_fn(|ax| ((lo[ax] + hi[ax]) * 0.5) as f32);
    let (masked, neutral) = probe(&mask, &[centre], ts(10.0));
    assert_eq!(masked, 0, "nothing masks the entity where it actually is");
    assert_eq!(neutral, 1);
    assert!(window.from <= ts(10.0) && ts(10.0) <= window.until);

    let (_union_lo, union_hi) = render_union(&mask, &poses);
    let (dlo10, _dhi10) = truth_hull()
        .place_at(&poses, ts(10.0))
        .unwrap()
        .bounds_f64();
    let render_gap_m = dlo10[0] - union_hi[0];
    assert!(
        render_gap_m > 3.8,
        "the declared hull at the answered 10 ms sample is metres outside the render union: \
         {render_gap_m:.6} m"
    );

    // 4 · Conformant twins keep their bound. The same three instants with
    //     the 10 ms sample at the origin…
    let twin = interior_excursion_buffer(&[], 10.0, 0.0);
    let twin_mask = MocapHull::new(
        &hulls,
        &twin,
        params(20, GapPolicy::DropCoverage, HullPolicyParams::SUPPRESS),
    )
    .plan(ts(0.0), ts(20.0));
    assert_eq!(twin_mask.exclusions().len(), 1);
    assert!(twin_mask.uncovered().is_empty());
    let (twin_lo, twin_hi) = rover_hull().place_at(&twin, ts(10.0)).unwrap().bounds_f64();
    let twin_pen = penetration(&twin_mask.exclusions()[0].volume.volume, twin_lo, twin_hi);
    assert!(
        twin_pen < 0.0,
        "the stationary twin's interior sample is contained: {twin_pen:.6} m"
    );

    //   …and a straight line at 2 m/s, whose interior instant is contained
    //   and masked — so the probe can observe masking and the result above
    //   is not the instrument failing to look.
    let ok_poses = straight_line_buffer(2.0);
    assert!(
        ok_poses.at(ROVER, ts(5.0)).is_ok(),
        "the control's interior must be answered, or it is not a control"
    );
    let mut ok_policy = MocapHull::new(
        &hulls,
        &ok_poses,
        params(20, GapPolicy::DropCoverage, HullPolicyParams::SUPPRESS),
    );
    let ok_mask = ok_policy.plan(ts(0.0), ts(20.0));
    assert_eq!(ok_mask.exclusions().len(), 1);
    assert!(ok_mask.uncovered().is_empty());
    let ok_inside = rover_hull().place_at(&ok_poses, ts(10.0)).unwrap();
    let (ok_lo, ok_hi) = ok_inside.bounds_f64();
    let ok_pen = penetration(&ok_mask.exclusions()[0].volume.volume, ok_lo, ok_hi);
    assert!(
        ok_pen < 0.0,
        "with the declaration intact the interior instant is contained: {ok_pen:.6} m"
    );
    #[allow(clippy::cast_possible_truncation)]
    let ok_centre: [f32; 3] = core::array::from_fn(|ax| ((ok_lo[ax] + ok_hi[ax]) * 0.5) as f32);
    let (c_masked, c_neutral) = probe(&ok_mask, &[ok_centre], ts(10.0));
    assert_eq!(
        c_masked, 1,
        "the probe must be able to observe masking, or the result above proves nothing"
    );
    assert_eq!(c_neutral, 0);

    // 5 · The same refusal on this suite's existing cause-2 fixture, with
    //     no new geometry: `falsified_envelope_buffer` puts a 1.00 m step
    //     between its 10 ms and 20 ms samples, both boundaries of the single
    //     sub-step `[10, 20] ms`.
    let cause2 = falsified_envelope_buffer();
    for ms in [12.0, 15.0, 18.0] {
        assert_eq!(
            refusal(&cause2, ts(ms)),
            Some(PoseError::Gap),
            "every interior instant of [10, 20] ms must be refused: {ms} ms"
        );
    }
    let c2 = MocapHull::new(
        &hulls,
        &cause2,
        params(20, GapPolicy::DropCoverage, HullPolicyParams::SUPPRESS),
    )
    .plan(ts(10.0), ts(20.0));
    assert_eq!(c2.substeps(), 1);
    assert!(c2.exclusions().is_empty(), "{:?}", c2.exclusions());
    assert_eq!(c2.renders().len(), 2);
    assert_eq!(
        c2.uncovered()
            .iter()
            .map(|w| (w.from, w.until, w.reason))
            .collect::<Vec<_>>(),
        vec![(
            ts(10.0),
            ts(20.0),
            UncoveredReason::Interval(GapReason::Falsified)
        )]
    );

    println!(
        "CONDITIONAL BOUND: samples at 0/10/20 ms, a {EXCURSION_M:.1} m excursion at \
         10 ms ({observed_speed:.0} m/s against a declared {:.1} m/s), one 20 ms sub-step. \
         plan([0, 20] ms) gives {} exclusions, {} uncovered ({:?}), {} renders; the entity's \
         centre at its answered 10 ms sample: {masked} of 1 masked, inside the reported \
         window. Stationary twin: {} exclusion, contains its interior by {:.4} m; 2 m/s line: \
         {} exclusion, contains its interior by {:.4} m, masks {c_masked} of 1. Cause-2 \
         fixture plan([10, 20] ms): {} exclusions, {} uncovered.",
        ENVELOPE[0],
        mask.exclusions().len(),
        mask.uncovered().len(),
        window.reason,
        mask.renders().len(),
        twin_mask.exclusions().len(),
        -twin_pen,
        ok_mask.exclusions().len(),
        -ok_pen,
        c2.exclusions().len(),
        c2.uncovered().len(),
    );
}

/// Why the repair needed an interval question rather than more point
/// queries, measured rather than argued — and that `plan`, which now asks
/// it, tells the two worlds apart.
///
/// `PoseBuffer` exposes no way to enumerate a body's samples, so a policy
/// reading only `at` answers cannot know how many brackets a sub-step
/// spans; the only thing it could do is query more instants. This test
/// builds, for each of four fixed interior-probe sets, a **pair** of buffers
/// with identical sample instants that answer every one of those instants —
/// and both sub-step boundaries — with identical poses, while one of the two
/// carries a 5 m excursion strictly between two of them. No rule that is a
/// function of those point answers can tell them apart; that claim is about
/// probe-based rules on these fixtures and nothing more.
///
/// `MocapHull::plan` asks `PoseBuffer::assess_interval` about the whole
/// sub-step, so it does tell them apart: the falsified world emits
/// no volume and reports `Interval(GapReason::Falsified)`, the twin keeps
/// its bound.
#[test]
fn no_fixed_probe_of_the_pose_seam_sees_the_falsified_bracket() {
    let hulls = [rover_hull()];
    let mut rows: Vec<(u32, f64)> = Vec::new();

    for k in [1_u32, 3, 7, 15] {
        // `k` uniformly spaced interior probe instants, with a sample at
        // every one of them; the excursion goes strictly between the first
        // probe and 0 ms, so it is on no probe.
        let probes: Vec<f64> = (1..=k)
            .map(|j| 20.0 * f64::from(j) / f64::from(k + 1))
            .collect();
        let excursion_ms = 0.5 * probes[0];
        let falsified = interior_excursion_buffer(&probes, excursion_ms, EXCURSION_M);
        let twin = interior_excursion_buffer(&probes, excursion_ms, 0.0);

        // Every instant a probing rule could read — the two boundaries and
        // the k probes — is an ingested sample in both worlds, answered
        // without interpolation, and the two worlds place the hull
        // *identically* there.
        let queried: Vec<f64> = [0.0, 20.0]
            .into_iter()
            .chain(probes.iter().copied())
            .collect();
        for ms in &queried {
            let s = falsified
                .at(ROVER, ts(*ms))
                .unwrap_or_else(|e| panic!("{ms} ms must be answered: {e:?}"));
            assert!(!s.interpolated, "{ms} ms must be an exact-sample hit");
            let a = rover_hull().place_at(&falsified, ts(*ms)).unwrap();
            let b = rover_hull().place_at(&twin, ts(*ms)).unwrap();
            assert_eq!(
                a.bounds_f64(),
                b.bounds_f64(),
                "the two worlds must be indistinguishable at {ms} ms, or this measures nothing"
            );
        }
        // …and the buffer does know the difference, where it is asked a
        // question it answers by interpolating.
        assert_eq!(
            refusal(&falsified, ts(0.5 * excursion_ms)),
            Some(PoseError::Gap),
            "the falsified bracket must still be refused where the seam interpolates"
        );
        assert!(twin.at(ROVER, ts(0.5 * excursion_ms)).is_ok());

        // …and `plan`, which asks about the whole interval, separates the
        // worlds the point answers cannot: no volume and a reported
        // falsification in one, the bound in the other.
        let mask_f = MocapHull::new(
            &hulls,
            &falsified,
            params(20, GapPolicy::DropCoverage, HullPolicyParams::SUPPRESS),
        )
        .plan(ts(0.0), ts(20.0));
        let mask_t = MocapHull::new(
            &hulls,
            &twin,
            params(20, GapPolicy::DropCoverage, HullPolicyParams::SUPPRESS),
        )
        .plan(ts(0.0), ts(20.0));
        assert!(mask_f.exclusions().is_empty(), "k = {k}");
        assert_eq!(
            mask_f
                .uncovered()
                .iter()
                .map(|w| (w.from, w.until, w.reason))
                .collect::<Vec<_>>(),
            vec![(
                ts(0.0),
                ts(20.0),
                UncoveredReason::Interval(GapReason::Falsified)
            )],
            "k = {k}"
        );
        assert_eq!(mask_t.exclusions().len(), 1, "k = {k}");
        assert!(mask_t.uncovered().is_empty(), "k = {k}");

        // The twin's bound contains the twin's own sample at the excursion
        // instant; the falsified world's sample there is metres away from
        // that same box — the volume the falsified world no longer emits.
        let vol_t = mask_t.exclusions()[0].volume.volume;
        let (lo_t, hi_t) = rover_hull()
            .place_at(&twin, ts(excursion_ms))
            .unwrap()
            .bounds_f64();
        assert!(penetration(&vol_t, lo_t, hi_t) < 0.0, "k = {k}");
        let (lo, _hi) = rover_hull()
            .place_at(&falsified, ts(excursion_ms))
            .unwrap()
            .bounds_f64();
        let gap_m = x_gap(&vol_t, lo);
        assert!(gap_m > 3.8, "k = {k}: gap {gap_m:.6} m");
        rows.push((k, gap_m));
    }

    // The other point-query repair — having `at()` check the bracket(s)
    // enclosing an exact-sample hit — is defeated by the same construction
    // as soon as the sub-step spans more than a boundary's own
    // neighbourhood. The interval question is not. Samples every 2 ms from 0 to 20 ms with the excursion
    // at 10 ms: `envelope_holds` for the bracket enclosing a boundary
    // examines that bracket and the triples adjacent to it, and both of
    // those are conformant here. The stand-in for that hypothetical check
    // is an interpolating query strictly inside the enclosing bracket,
    // which runs exactly it.
    let dense: Vec<f64> = (1..10)
        .map(|j| 2.0 * f64::from(j))
        .filter(|ms| (ms - 10.0).abs() > 1e-9)
        .collect();
    let poses = interior_excursion_buffer(&dense, 10.0, EXCURSION_M);
    for ms in [1.0, 19.0] {
        assert!(
            poses.at(ROVER, ts(ms)).is_ok(),
            "the bracket enclosing a boundary is conformant at {ms} ms — so checking it on an \
             exact-sample hit would answer `Ok` too"
        );
    }
    for ms in [9.0, 11.0] {
        assert_eq!(
            refusal(&poses, ts(ms)),
            Some(PoseError::Gap),
            "the interior bracket is falsified and the seam says so — where it is asked"
        );
    }
    let mask = MocapHull::new(
        &hulls,
        &poses,
        params(20, GapPolicy::DropCoverage, HullPolicyParams::SUPPRESS),
    )
    .plan(ts(0.0), ts(20.0));
    assert!(mask.exclusions().is_empty(), "{:?}", mask.exclusions());
    assert_eq!(
        mask.uncovered()
            .iter()
            .map(|w| w.reason)
            .collect::<Vec<_>>(),
        vec![UncoveredReason::Interval(GapReason::Falsified)]
    );
    assert_eq!(
        poses.assess_interval(ROVER, ts(0.0), ts(20.0)),
        Ok(IntervalAssessment::Gap(GapReason::Falsified))
    );

    let summary: Vec<String> = rows
        .iter()
        .map(|(k, g)| format!("k={k}: {g:.4} m"))
        .collect();
    println!(
        "WHY A PROBE IS NOT A REPAIR: for {} uniform interior-probe sets, every probe instant and \
         both sub-step boundaries are exact-sample hits answered identically by the falsified \
         buffer and by its stationary twin — a rule reading only those answers cannot separate \
         the two worlds. `plan` asks about the whole interval and does: the falsified world \
         emits no volume and reports `Interval(Falsified)`, the twin keeps a volume its own \
         sample is inside and the falsified sample is outside by [{}].",
        rows.len(),
        summary.join(", "),
    );
    println!(
        "  …and checking the bracket that ENCLOSES an exact-sample hit would not have repaired it \
         either: with samples every 2 ms and the excursion at 10 ms, the brackets enclosing both \
         boundaries are conformant (1 ms and 19 ms answer `Ok`) while 9 ms and 11 ms refuse. \
         The interval question over [0, 20] ms answers `Gap(Falsified)`, and `plan` emits no \
         volume and reports the window."
    );
}

// a hull never becomes static terrain

#[test]
fn the_mask_can_only_reduce_a_weight() {
    let (traj, poses) = analytic_sweep();
    let hulls = [rover_hull()];
    let mut policy = MocapHull::new(
        &hulls,
        &poses,
        params(
            SWEEP_SUBSTEP_MS,
            GapPolicy::DropCoverage,
            HullPolicyParams::SUPPRESS,
        ),
    );
    let mask = policy.plan(ts(SWEEP_FROM_MS), ts(SWEEP_UNTIL_MS));

    let bounds = mask
        .bounding_volume()
        .expect("the sweep excludes something");
    let mut inside = 0_usize;
    let mut outside = 0_usize;
    let mut total = 0_usize;
    for ix in 0..12 {
        for iy in 0..12 {
            for iz in 0..5 {
                let p = [
                    lerp(bounds.min()[0], bounds.max()[0], ix, 12),
                    lerp(bounds.min()[1], bounds.max()[1], iy, 12),
                    lerp(bounds.min()[2], bounds.max()[2], iz, 5),
                ];
                for step in 0..21 {
                    #[allow(clippy::cast_precision_loss)]
                    let t = ts(SWEEP_FROM_MS + f64::from(step) * 10.0);
                    let f = mask.weight_factor_q16(p, t);
                    assert!(f <= RESP_ONE, "attenuation must never amplify: {f}");
                    if f == RESP_ONE {
                        outside += 1;
                    } else {
                        assert_eq!(f, 0, "SUPPRESS means exactly zero");
                        inside += 1;
                    }
                    for w in [0_u16, 1, 7, 64, 1024, u16::MAX] {
                        let attenuated = mask.attenuate(w, p, t);
                        assert!(attenuated <= w);
                        assert_eq!(
                            attenuated,
                            attenuate_weight(w, f),
                            "same attenuate_weight result"
                        );
                        total += 1;
                    }
                }
            }
        }
    }
    println!(
        "{total} (point, instant, weight) triples over the swept region — \
         {inside} inside an active exclusion (factor 0), {outside} outside (factor {RESP_ONE}, the \
         exact identity); no triple raised a weight"
    );
    // Non-vacuity: the grid must actually hit both sides, or "never
    // amplifies" would hold on an empty set.
    assert!(inside > 0, "the grid never entered an exclusion");
    assert!(outside > 0, "the grid never left an exclusion");
    let _ = traj;
}

#[test]
fn the_maximal_effect_on_a_voxel_is_the_identity() {
    // The strongest thing the policy can do to a static update is set its
    // weight to zero, and `fuse_voxel` documents `w == 0` as a no-op. What
    // is measured below is exactly that and no more: at `SUPPRESS` the
    // policy's own factor makes the update bit-identical to `prev`, over
    // the seven signed distances swept. It is not a claim that nothing
    // else can add to the map — at `NO_ATTENUATION` this policy simply
    // does not attenuate, and other evidence paths are untouched by it.
    let prev = Voxel {
        sdf: -4096,
        weight: 64,
        m2: 17,
        rgb: [1, 2, 3],
        sources: 0b0000_0101,
    };
    let mut identical = 0_usize;
    let mut changed = 0_usize;
    for d in [-32767_i16, -4096, -1, 0, 1, 4096, 32767] {
        assert_eq!(fuse_voxel(prev, d, 0, 64, 0b0000_1000), prev);
        identical += 1;
        // Non-vacuity: the same call with the *unattenuated* weight does
        // change the voxel, so the identity above is a property of the
        // zero weight and not of these inputs.
        if fuse_voxel(prev, d, 8, 64, 0b0000_1000) != prev {
            changed += 1;
        }
    }
    println!(
        "{identical}/{identical} zero-weight updates left the voxel \
         bit-identical; {changed}/{identical} of the same updates at weight 8 changed it"
    );
    assert_eq!(identical, 7);
    assert_eq!(
        changed, 7,
        "the instrument must see a real change every time"
    );
}

#[test]
fn nothing_is_left_behind_after_the_entity_leaves() {
    let (_traj, poses) = analytic_sweep();
    let hulls = [rover_hull()];
    let mut policy = MocapHull::new(
        &hulls,
        &poses,
        params(
            SWEEP_SUBSTEP_MS,
            GapPolicy::DropCoverage,
            HullPolicyParams::SUPPRESS,
        ),
    );
    let mask = policy.plan(ts(SWEEP_FROM_MS), ts(SWEEP_UNTIL_MS));
    let bounds = mask.bounding_volume().unwrap();
    let (_, until) = mask.window();

    // Points that WERE suppressed while the entity was there.
    let mut was_suppressed = 0_usize;
    let mut after_neutral = 0_usize;
    for ix in 0..24 {
        for iy in 0..24 {
            let p = [
                lerp(bounds.min()[0], bounds.max()[0], ix, 24),
                lerp(bounds.min()[1], bounds.max()[1], iy, 24),
                0.30_f32,
            ];
            let mut hit = false;
            for step in 0..=200 {
                let t = ts(SWEEP_FROM_MS + f64::from(step));
                if mask.weight_factor_q16(p, t) == 0 {
                    hit = true;
                    break;
                }
            }
            if hit {
                was_suppressed += 1;
                // …and one nanosecond after the last interval closes, the
                // very same point is back to the exact identity: not free,
                // not occupied, not anything.
                for after in [1_i64, 1_000_000, 60_000_000_000] {
                    let t = Timestamp::from_nanos(until.as_nanos() + after);
                    assert_eq!(mask.weight_factor_q16(p, t), RESP_ONE, "at +{after} ns");
                    for w in [0_u16, 1, 64, 4096, u16::MAX] {
                        assert_eq!(mask.attenuate(w, p, t), w, "identity at +{after} ns");
                    }
                    after_neutral += 1;
                }
            }
        }
    }
    println!(
        "No residue: {was_suppressed} swept-path points were fully suppressed while \
         the entity occupied them; all of them return exactly RESP_ONE at +1 ns, +1 ms and +60 s \
         past the mask's last interval ({after_neutral} checks)"
    );
    assert!(was_suppressed > 0, "the sweep suppressed nothing: vacuous");
    assert_eq!(after_neutral, was_suppressed * 3);
}

#[test]
fn the_mask_only_attenuation_stance_is_the_exact_identity() {
    let (_traj, poses) = analytic_sweep();
    let hulls = [rover_hull()];
    let mut policy = MocapHull::new(
        &hulls,
        &poses,
        params(
            SWEEP_SUBSTEP_MS,
            GapPolicy::DropCoverage,
            HullPolicyParams::NO_ATTENUATION,
        ),
    );
    let mask = policy.plan(ts(SWEEP_FROM_MS), ts(SWEEP_UNTIL_MS));
    let e = mask.exclusions().first().unwrap();
    let centre = [
        f32::midpoint(e.volume.volume.min()[0], e.volume.volume.max()[0]),
        f32::midpoint(e.volume.volume.min()[1], e.volume.volume.max()[1]),
        f32::midpoint(e.volume.volume.min()[2], e.volume.volume.max()[2]),
    ];
    assert!(
        mask.occupied(centre, e.volume.from),
        "fixture must be inside"
    );
    assert_eq!(mask.weight_factor_q16(centre, e.volume.from), RESP_ONE);
    for w in [0_u16, 1, 7, 64, 819, 4096, u16::MAX] {
        assert_eq!(mask.attenuate(w, centre, e.volume.from), w);
    }
    // An empty mask is neutral everywhere, by construction.
    let empty = HullMask::empty();
    assert_eq!(empty.weight_factor_q16([1e6, -1e6, 0.0], ts(0.0)), RESP_ONE);
}

#[test]
fn render_geometry_carries_its_uncertainty_and_uses_max_inflation() {
    // Fixture non-vacuity, read off the declaration alone: the largest
    // part must be declared neither first nor last, or `max_inflation`
    // cannot be told from `parts()[0].inflation()`.
    let parts = rover_parts();
    let reaches: Vec<f64> = parts.iter().map(HullPart::reach).collect();
    let largest = (0..reaches.len())
        .max_by(|i, j| reaches[*i].total_cmp(&reaches[*j]))
        .unwrap();
    assert_eq!(
        largest, 1,
        "largest part must be declared second: reaches {reaches:?}"
    );
    let names: Vec<&str> = parts.iter().map(HullPart::label).collect();
    let mut sorted = names.clone();
    sorted.sort_unstable();
    assert_ne!(sorted, names, "declared order must not be alphabetical");
    sorted.reverse();
    assert_ne!(sorted, names, "…nor reverse-alphabetical");

    let (_traj, poses) = analytic_sweep();
    let hulls = [rover_hull()];
    let mut policy = MocapHull::new(
        &hulls,
        &poses,
        params(
            SWEEP_SUBSTEP_MS,
            GapPolicy::DropCoverage,
            HullPolicyParams::SUPPRESS,
        ),
    );
    let mask = policy.plan(ts(SWEEP_FROM_MS), ts(SWEEP_UNTIL_MS));
    // An INTERPOLATED boundary, where sigma_r is not at its floor: at an
    // exact sample instant the rotational sigma is 1e-6 rad and every
    // part's inflation agrees to 12 decimal places, which would leave the
    // `max_inflation` fold and `parts()[0]` indistinguishable in practice.
    let render = &mask.renders()[1];
    assert!(
        render.hull.sigma_r() > 1e-5,
        "fixture must not sit on the sigma_r floor"
    );

    let first_part = render.hull.parts()[0].inflation();
    let max = render.hull.max_inflation();
    assert!(
        (max - first_part).abs() > 1e-9,
        "the fixture must separate `max_inflation` from `parts()[0]`: {max} vs {first_part}"
    );
    assert!((max - render.hull.parts()[1].inflation()).abs() < 1e-15);
    assert!(
        (render.total_dilation_m() - (max + render.extra_dilation_m)).abs() < 1e-15,
        "total dilation must be the largest part's, plus the sweep bound"
    );
    // The uncertainty the render carries is the σ of its own instant.
    let independent = rover_hull().place_at(&poses, render.stamp).unwrap();
    assert_eq!(render.hull.sigma_t(), independent.sigma_t());
    assert_eq!(render.hull.sigma_r(), independent.sigma_r());
    assert!(render.hull.sigma_t() > 0.0 && render.hull.sigma_r() > 0.0);
    // Provenance survives to the consumer: nothing here is a measurement
    // of a physical rover.
    assert!(
        render
            .hull
            .parts()
            .iter()
            .any(|p| p.provenance().is_provisional())
    );
    println!(
        "Render geometry: {} placements; render at {} ns carries \
         sigma_t = {:.6} mm, sigma_r = {:.6} mrad; per-part inflation \
         [{:.6}, {:.6}, {:.6}] mm -> max_inflation = {:.6} mm (parts()[0] = {:.6} mm); \
         extra sweep dilation = {:.4} mm, total = {:.4} mm",
        mask.renders().len(),
        render.stamp.as_nanos(),
        render.hull.sigma_t() * 1e3,
        render.hull.sigma_r() * 1e3,
        render.hull.parts()[0].inflation() * 1e3,
        render.hull.parts()[1].inflation() * 1e3,
        render.hull.parts()[2].inflation() * 1e3,
        max * 1e3,
        first_part * 1e3,
        render.extra_dilation_m * 1e3,
        render.total_dilation_m() * 1e3
    );
}

// Determinism

/// GOLDEN VALUE — the analytic sweep's canonical digest, hex. Produced by
/// the run itself; do not edit it to make a changed implementation pass.
///
/// The serialized fields retain the same order; the coverage provenance field is omitted because it is not part of the encoding.
///
/// The encoding below lists its fields one by one (a bounded region: the
/// body of `digest`).
const PINNED_SWEEP_DIGEST: &str =
    "23f87db0972769d6f8854e0f4c67e9d9eb4f8993b67f109a82a87e851cca267f";

/// Feeds a float to the digest at a fixed, documented resolution instead of
/// bit-for-bit.
///
/// `to_bits()` made this digest sensitive to the last ULP of every intermediate
/// value, and last-ULP results are **not portable across hosts**: with the same
/// rustc 1.98.1 and the same LLVM, two hosts
/// produced different digests from identical source. The discrepancy
/// accumulates across the full floating-point computation, not in a single
/// trigonometric call. A bitwise digest of accumulated floating point is the
/// wrong instrument for the question being asked.
///
/// Nothing this test guards lives in the last bit. Its own failure message says
/// what it is for — *"if it moves, the swept geometry moved"* — and swept
/// geometry moves in millimetres. Nine significant digits is about `1e-9`
/// relative, so on metre-scale coordinates it resolves a **nanometre**: six
/// orders below the smallest change worth catching, and several above the noise
/// it must ignore. Scientific notation makes that relative rather than
/// absolute, so it holds for `sigma_t` and inflations alike whatever their unit.
///
/// `+ 0.0` normalises `-0.0` to `0.0`, which would otherwise format differently
/// and reintroduce a difference that means nothing.
fn qf(x: impl Into<f64>) -> String {
    let x: f64 = x.into();
    format!("{:.8e}", x + 0.0)
}

/// The same, for the `f32` fields (the AABB corners are `f32`).
///
/// Six significant digits, not nine: an `f32` carries about 7.2 decimal digits,
/// so nine would preserve its noise instead of discarding it. Six is still far
/// finer than any geometric change this test is meant to notice.
fn qf32(x: f32) -> String {
    format!("{:.5e}", x + 0.0)
}

fn digest(mask: &HullMask) -> String {
    let mut h = blake3::Hasher::new();
    let (from, until) = mask.window();
    h.update(&from.as_nanos().to_le_bytes());
    h.update(&until.as_nanos().to_le_bytes());
    h.update(&mask.substeps().to_le_bytes());
    h.update(&[u8::from(mask.clamped())]);
    h.update(&mask.occupied_weight_q16().to_le_bytes());
    for e in mask.exclusions() {
        h.update(&e.body.get().to_le_bytes());
        for v in e.volume.volume.min() {
            h.update(qf32(v).as_bytes());
        }
        for v in e.volume.volume.max() {
            h.update(qf32(v).as_bytes());
        }
        h.update(&e.volume.from.as_nanos().to_le_bytes());
        h.update(&e.volume.until.as_nanos().to_le_bytes());
        h.update(qf(e.bridge_m).as_bytes());
        h.update(qf(e.max_inflation_m).as_bytes());
    }
    for w in mask.uncovered() {
        h.update(&w.body.get().to_le_bytes());
        h.update(&w.from.as_nanos().to_le_bytes());
        h.update(&w.until.as_nanos().to_le_bytes());
        h.update(format!("{:?}", w.reason).as_bytes());
    }
    for r in mask.renders() {
        h.update(&r.body.get().to_le_bytes());
        h.update(&r.stamp.as_nanos().to_le_bytes());
        h.update(qf(r.hull.sigma_t()).as_bytes());
        h.update(qf(r.hull.sigma_r()).as_bytes());
        h.update(qf(r.total_dilation_m()).as_bytes());
        for part in r.hull.parts() {
            for c in part.center() {
                h.update(qf(c).as_bytes());
            }
            h.update(qf(part.inflation()).as_bytes());
        }
    }
    h.finalize().to_hex().to_string()
}

#[test]
fn the_sweep_is_deterministic_and_pinned() {
    let run = || {
        let (_traj, poses) = analytic_sweep();
        let hulls = [rover_hull()];
        let mut policy = MocapHull::new(
            &hulls,
            &poses,
            params(
                SWEEP_SUBSTEP_MS,
                GapPolicy::DropCoverage,
                HullPolicyParams::SUPPRESS,
            ),
        );
        digest(&policy.plan(ts(SWEEP_FROM_MS), ts(SWEEP_UNTIL_MS)))
    };
    let a = run();
    let b = run();
    println!("Determinism: analytic-sweep digest = {a}");
    assert_eq!(a, b, "two runs of the same inputs must agree");
    assert_eq!(
        a, PINNED_SWEEP_DIGEST,
        "the pinned dynamics digest changed. Update this pin only when the documented \
         behavior changes; if it moves, the swept geometry moved."
    );
    // Non-vacuity of the digest instrument: a mask that differs must hash
    // differently.
    let (_traj, poses) = analytic_sweep();
    let hulls = [rover_hull()];
    let mut other = MocapHull::new(
        &hulls,
        &poses,
        params(5, GapPolicy::DropCoverage, HullPolicyParams::SUPPRESS),
    );
    let different = digest(&other.plan(ts(SWEEP_FROM_MS), ts(SWEEP_UNTIL_MS)));
    assert_ne!(a, different, "the digest ignores the sub-step schedule");
}

// Seam conformance and parameter validation

#[test]
fn the_policy_satisfies_the_frozen_seam() {
    fn assert_send<T: Send>() {}
    assert_send::<MocapHull<'_>>();

    let (_traj, poses) = analytic_sweep();
    let hulls = [rover_hull()];
    let mut policy = MocapHull::new(
        &hulls,
        &poses,
        params(
            SWEEP_SUBSTEP_MS,
            GapPolicy::DropCoverage,
            HullPolicyParams::SUPPRESS,
        ),
    );
    // Used through the trait object, exactly as a fusion pipeline would.
    let dynamic: &mut dyn DynamicsPolicy = &mut policy;
    let first = dynamic.mask(&DynCtx::new(ts(0.0)));
    let second = dynamic.mask(&DynCtx::new(ts(100.0)));
    assert_eq!(first.exclusions().len(), 1);
    assert_eq!(second.exclusions().len(), 10);
    // A policy with no hulls says so explicitly, and says nothing else.
    let none: [Hull; 0] = [];
    let mut quiet = MocapHull::new(
        &none,
        &poses,
        params(
            SWEEP_SUBSTEP_MS,
            GapPolicy::DropCoverage,
            HullPolicyParams::SUPPRESS,
        ),
    );
    let empty = quiet.mask(&DynCtx::new(ts(0.0)));
    assert!(empty.exclusions().is_empty());
}

#[test]
fn parameters_are_validated_not_defaulted() {
    assert!(
        HullPolicyParams::new(
            Duration::ZERO,
            8,
            GapPolicy::DropCoverage,
            HullPolicyParams::SUPPRESS
        )
        .is_err()
    );
    assert!(
        HullPolicyParams::new(
            Duration::from_millis(1),
            0,
            GapPolicy::DropCoverage,
            HullPolicyParams::SUPPRESS
        )
        .is_err()
    );
    assert!(
        HullPolicyParams::new(
            Duration::from_millis(1),
            8,
            GapPolicy::DropCoverage,
            RESP_ONE + 1
        )
        .is_err()
    );
    // …and the legal combination is accepted, so the three refusals above
    // are about the values and not about the constructor.
    let ok = HullPolicyParams::new(
        Duration::from_millis(1),
        8,
        GapPolicy::DropCoverage,
        HullPolicyParams::SUPPRESS,
    );
    assert!(ok.is_ok());
    // The gap stance is a positional argument and neither it nor
    // `HullPolicyParams` has a `Default`, so it is always written out at
    // the call site.

    assert_eq!(ok.unwrap().gap(), GapPolicy::DropCoverage);
}

#[test]
fn an_unknown_body_is_reported_never_guessed() {
    let poses = envelope_buffer();
    let hulls = [rover_hull()];
    let mut policy = MocapHull::new(
        &hulls,
        &poses,
        params(10, GapPolicy::DropCoverage, HullPolicyParams::SUPPRESS),
    );
    let mask = policy.plan(ts(0.0), ts(20.0));
    assert!(mask.exclusions().is_empty());
    assert_eq!(mask.uncovered().len(), 2);
    for w in mask.uncovered() {
        assert_eq!(w.reason, UncoveredReason::UnknownBody);
    }
    // The render union is EMPTY over a non-empty window — the measurement
    // `HullRender::total_dilation_m`'s contract cites this test for the refusal half
    // of its scope: where `uncovered()` speaks, the union claims nothing.

    assert!(
        mask.renders().is_empty(),
        "a body the buffer has never seen can produce no render: {} emitted",
        mask.renders().len()
    );
    assert_eq!(mask.window(), (ts(0.0), ts(20.0)));
    println!(
        "Render contract: unknown body over a non-empty [0, 20] ms window — \
         {} renders, {} exclusions, {} uncovered windows. An empty union of renders over a \
         window that is not empty: where `uncovered()` speaks, the union claims nothing. An \
         empty `uncovered()` is sampled consistency, not proof.",
        mask.renders().len(),
        mask.exclusions().len(),
        mask.uncovered().len()
    );
}

fn lerp(lo: f32, hi: f32, i: u32, n: u32) -> f32 {
    #[allow(clippy::cast_precision_loss)]
    let frac = i as f32 / (n - 1) as f32;
    lo + (hi - lo) * frac
}

/// A ball of radius 0.5 m on the body origin: reach = |offset| +
/// circumradius = 0 + 0.5 = 0.5 m. No margin, no hull error, k = 1.
fn ball_hull() -> Hull {
    Hull::new(
        ROVER,
        "ball",
        vec![
            HullPart::new(
                "ball",
                Primitive::Sphere(SphereShape::new(0.5).unwrap()),
                [0.0; 3],
                Rotation::identity(),
                GeometryProvenance::Assumed,
            )
            .unwrap(),
        ],
        InflationPolicy::new(0.0, 0.0, 1.0).unwrap(),
    )
    .unwrap()
}

/// Declared envelope 1.5 m/s and 1 rad/s, so every point of
/// [`ball_hull`] moves at most `v + ω·reach = 1.5 + 1.0·0.5 = 2.0` m/s.
const BALL_POINT_SPEED_M_S: f64 = 2.0;

/// A stationary [`ball_hull`] body at the origin, sampled at each stamp
/// (nanoseconds), under the 1.5 m/s / 1 rad/s envelope.
///
/// `PoseBuffer::new()` keeps 10 s and 65,536 samples per body.
/// The full-domain test below puts samples 2^64 − 1 ns apart, so the default
/// window would evict the earlier one: this buffer has no time bound
/// (`Duration::from_nanos(i64::MAX)`) and keeps the default count.
fn ball_buffer(stamps_ns: &[i64]) -> PoseBuffer {
    let defaults = PoseBuffer::new();
    let count = defaults.retention_count();
    let mut poses = defaults
        .with_retention(Duration::from_nanos(i64::MAX), count)
        .with_motion_envelope(
            PositiveFinite::new(1.5).unwrap(),
            PositiveFinite::new(1.0).unwrap(),
            PositiveFinite::new(1.0).unwrap(),
            PositiveFinite::new(1.0).unwrap(),
        );
    for &ns in stamps_ns {
        poses
            .ingest(RigidBodySample {
                body: ROVER,
                stamp: Timestamp::from_nanos(ns),
                pose: Pose::<Body, World>::from_parts(ROVER, (), [0.0; 3], Rotation::identity())
                    .expect("finite pose"),
                mean_marker_error: MEAN_MARKER_ERROR_M,
            })
            .expect("valid pose sample");
    }
    poses
}

/// The parameter and mask accessors read back what was configured. The
/// plan reads the fields directly, so nothing else observes the getters.
#[test]
fn configured_parameters_read_back_through_their_accessors() {
    let params = HullPolicyParams::new(
        Duration::from_millis(3),
        37,
        GapPolicy::DropCoverage,
        40_000,
    )
    .unwrap();
    assert_eq!(params.max_substep(), Duration::from_millis(3));
    assert_eq!(params.max_substeps(), 37);
    assert_eq!(params.occupied_weight_q16(), 40_000);

    let poses = ball_buffer(&[0, 10_000_000]);
    let hulls = [ball_hull()];
    let mut policy = MocapHull::new(&hulls, &poses, params);
    assert_eq!(policy.params().max_substeps(), 37);
    let mask = policy.plan(ts(0.0), ts(10.0));
    assert_eq!(mask.occupied_weight_q16(), 40_000);
    // …and that factor is what an occupied point gets.
    assert_eq!(mask.weight_factor_q16([0.0; 3], ts(5.0)), 40_000);
}

/// A window wholly before the first sample by more than
/// `max_extrapolation` (20 ms default) is reported with the interval
/// gate's own reason, `Interval(GapReason::Unassessable)` — the seam cannot
/// assess any part of a query before its first sample — not folded
/// into `PoseOther`. Assessment takes precedence over placement refusal.
#[test]
fn a_window_before_the_first_sample_is_reported_unassessable() {
    // Samples at 100 ms and 110 ms; the window [0, 10] ms sits 100 ms and
    // 90 ms before the first sample.
    let poses = ball_buffer(&[100_000_000, 110_000_000]);
    for t in [ts(0.0), ts(10.0)] {
        assert_eq!(refusal(&poses, t), Some(PoseError::Extrapolation));
    }
    let hulls = [ball_hull()];
    let mut policy = MocapHull::new(
        &hulls,
        &poses,
        params(10, GapPolicy::DropCoverage, HullPolicyParams::SUPPRESS),
    );
    let mask = policy.plan(ts(0.0), ts(10.0));
    assert!(mask.exclusions().is_empty());
    assert!(mask.renders().is_empty());
    assert_eq!(mask.uncovered().len(), 1);
    let window = mask.uncovered()[0];
    assert_eq!((window.from, window.until), (ts(0.0), ts(10.0)));
    assert_eq!(
        window.reason,
        UncoveredReason::Interval(GapReason::Unassessable)
    );
}

/// Sub-steps of unequal length: each render is dilated by the bridge of
/// its **own** longest neighbouring sub-step.
///
/// An 8 ns window at `max_substep = 1 ns` wants 8 sub-steps and is capped at
/// 6, so its boundaries are `⌊8·i/6⌋` = 0, 1, 2, 4, 5, 6, 8 ns and its
/// sub-step lengths are 1, 1, 2, 1, 1, 2 ns. At 2.0 m/s a sub-step of `h` ns
/// bridges `2.0 · h/2 · 1e-9 = h · 1e-9` m. Boundary `k` takes the longer of
/// sub-steps `k − 1` and `k`: 1, 1, 2, 2, 1, 2, 2 ns.
#[test]
fn uneven_substeps_dilate_each_render_by_its_longest_neighbour() {
    let poses = ball_buffer(&[0, 8]);
    let hulls = [ball_hull()];
    let params = HullPolicyParams::new(
        Duration::from_nanos(1),
        6,
        GapPolicy::DropCoverage,
        HullPolicyParams::SUPPRESS,
    )
    .unwrap();
    let mut policy = MocapHull::new(&hulls, &poses, params);
    let mask = policy.plan(Timestamp::from_nanos(0), Timestamp::from_nanos(8));
    assert_eq!(mask.substeps(), 6);
    assert!(mask.clamped());
    assert!(mask.uncovered().is_empty());

    let close = |got: f64, ns: f64| {
        let want = BALL_POINT_SPEED_M_S * 0.5 * ns * 1e-9;
        (got - want).abs() <= want * 1e-12
    };

    let substep_ns = [1.0, 1.0, 2.0, 1.0, 1.0, 2.0];
    assert_eq!(mask.exclusions().len(), substep_ns.len());
    for (k, (e, ns)) in mask.exclusions().iter().zip(substep_ns).enumerate() {
        assert!(
            close(e.bridge_m, ns),
            "sub-step {k}: bridge {} m",
            e.bridge_m
        );
    }

    let boundary_ns = [0_i64, 1, 2, 4, 5, 6, 8];
    let longest_neighbour_ns = [1.0, 1.0, 2.0, 2.0, 1.0, 2.0, 2.0];
    assert_eq!(mask.renders().len(), boundary_ns.len());
    for (k, render) in mask.renders().iter().enumerate() {
        assert_eq!(render.stamp, Timestamp::from_nanos(boundary_ns[k]));
        assert!(
            close(render.extra_dilation_m, longest_neighbour_ns[k]),
            "boundary {k}: extra dilation {} m",
            render.extra_dilation_m
        );
    }
}

#[test]
fn a_full_domain_substep_is_reported_as_a_dropout() {
    let from = Timestamp::from_nanos(i64::MIN);
    let until = Timestamp::from_nanos(i64::MAX);
    let poses =
        ball_buffer(&[i64::MIN, i64::MAX]).with_max_extrapolation(Duration::from_nanos(i64::MAX));
    let hulls = [ball_hull()];
    let params = HullPolicyParams::new(
        Duration::from_nanos(i64::MAX),
        1,
        GapPolicy::DropCoverage,
        HullPolicyParams::SUPPRESS,
    )
    .unwrap();
    let mask = MocapHull::new(&hulls, &poses, params).plan(from, until);
    assert_eq!(mask.substeps(), 1);
    assert_eq!(mask.renders().len(), 2);
    assert!(mask.exclusions().is_empty());
    assert_eq!(
        reported(&mask),
        vec![(from, until, UncoveredReason::Interval(GapReason::Dropout))]
    );
}

/// A boundary before the oldest retained sample of a body whose history was
/// evicted is reported `EvictedHistory`, its own reason — not folded into
/// `PoseOther`, preserving its distinct reason.
///
/// Retention of 2 samples; stationary samples ingested at 0, 10, 20 and
/// 30 ms, so 20 and 30 ms are retained and the history is marked evicted.
/// `plan(10, 20)` in one 10 ms sub-step. By hand: the 10 ms boundary
/// precedes the oldest retained sample — `PoseError::EvictedHistory` — and
/// the 20 ms boundary is an exact retained sample. No volume, one render,
/// one window `[10, 20] ms` reported `EvictedHistory`.
#[test]
fn an_evicted_boundary_is_reported_as_evicted_history() {
    let mut poses = envelope_buffer().with_retention(
        Duration::from_secs(3600),
        core::num::NonZeroUsize::new(2).unwrap(),
    );
    for ms in [0.0, 10.0, 20.0, 30.0] {
        ingest_at(&mut poses, ms, 0.0);
    }
    assert_eq!(refusal(&poses, ts(10.0)), Some(PoseError::EvictedHistory));
    assert!(poses.at(ROVER, ts(20.0)).is_ok());
    let hulls = [rover_hull()];
    let mask = MocapHull::new(
        &hulls,
        &poses,
        params(10, GapPolicy::DropCoverage, HullPolicyParams::SUPPRESS),
    )
    .plan(ts(10.0), ts(20.0));
    assert_eq!(mask.substeps(), 1);
    assert!(mask.exclusions().is_empty(), "{:?}", mask.exclusions());
    assert_eq!(
        mask.renders().len(),
        1,
        "only the retained 20 ms boundary places"
    );
    assert_eq!(
        mask.uncovered()
            .iter()
            .map(|w| (w.body, w.from, w.until, w.reason))
            .collect::<Vec<_>>(),
        vec![(ROVER, ts(10.0), ts(20.0), UncoveredReason::EvictedHistory)]
    );
}

/// `HullMask::to_dynamics_mask` and `DynamicsPolicy::mask` carry the
/// policy's configured Q0.16 occupied-weight factor to the seam unchanged, with the same volumes; the empty mask projects the neutral
/// 65,536.
#[test]
fn the_seam_projection_carries_the_configured_occupied_weight() {
    let (_traj, poses) = analytic_sweep();
    let hulls = [rover_hull()];
    for occupied in [32_768_u32, HullPolicyParams::SUPPRESS] {
        let mut policy = MocapHull::new(
            &hulls,
            &poses,
            params(10, GapPolicy::DropCoverage, occupied),
        );
        let detailed = policy.plan(ts(0.0), ts(40.0));
        assert!(!detailed.exclusions().is_empty());
        let projected = detailed.to_dynamics_mask();
        assert_eq!(projected.occupied_weight_q16(), occupied);
        let volumes: Vec<_> = detailed.exclusions().iter().map(|e| e.volume).collect();
        assert_eq!(projected.exclusions(), volumes.as_slice());

        // The same through the frozen trait, on a fresh policy.
        let mut seam_policy = MocapHull::new(
            &hulls,
            &poses,
            params(10, GapPolicy::DropCoverage, occupied),
        );
        let seam: DynamicsMask = DynamicsPolicy::mask(&mut seam_policy, &DynCtx::new(ts(10.0)));
        assert_eq!(seam.occupied_weight_q16(), occupied);
        assert!(!seam.exclusions().is_empty());
    }
    assert_eq!(
        HullMask::empty().to_dynamics_mask().occupied_weight_q16(),
        65_536
    );
    assert_eq!(DynamicsMask::empty().occupied_weight_q16(), 65_536);
}

/// The reported windows of `mask`, as `(from, until, reason)`.
fn reported(mask: &HullMask) -> Vec<(Timestamp, Timestamp, UncoveredReason)> {
    mask.uncovered()
        .iter()
        .map(|w| {
            assert_eq!(w.body, ROVER, "the loss must name the body");
            (w.from, w.until, w.reason)
        })
        .collect()
}

/// A dropout strictly inside one sub-step whose two boundaries are exact
/// samples: both boundaries place, and no placement sees the dropout.
///
/// Stationary samples at 0, 10, 40 and 50 ms; one 50 ms sub-step. By
/// hand: the sample intervals meeting `[0, 50]` are 0-10, 10-40 and
/// 40-50 ms; 10-40 is 30 ms, more than the 20 ms `max_extrapolation`, and
/// none is falsified (the body does not move), so the seam's answer is
/// `Gap(Dropout)`. No volume; one window, `Interval(Dropout)`.
#[test]
fn a_dropout_inside_a_substep_is_reported_as_a_dropout() {
    let mut poses = envelope_buffer();
    for ms in [0.0, 10.0, 40.0, 50.0] {
        ingest_at(&mut poses, ms, 0.0);
    }
    assert_eq!(refusal(&poses, ts(25.0)), Some(PoseError::Gap));
    let hulls = [rover_hull()];
    let mask = MocapHull::new(
        &hulls,
        &poses,
        params(50, GapPolicy::DropCoverage, HullPolicyParams::SUPPRESS),
    )
    .plan(ts(0.0), ts(50.0));
    assert_eq!(mask.substeps(), 1);
    assert_eq!(
        mask.renders().len(),
        2,
        "both exact-sample boundaries place"
    );
    assert!(mask.exclusions().is_empty(), "{:?}", mask.exclusions());
    assert_eq!(
        reported(&mask),
        vec![(
            ts(0.0),
            ts(50.0),
            UncoveredReason::Interval(GapReason::Dropout)
        )]
    );

    // Control: the same sub-step over the same stationary body sampled
    // every 10 ms — no interval longer than `max_extrapolation` — keeps
    // its bound.
    let mut dense = envelope_buffer();
    for ms in [0.0, 10.0, 20.0, 30.0, 40.0, 50.0] {
        ingest_at(&mut dense, ms, 0.0);
    }
    let control = MocapHull::new(
        &hulls,
        &dense,
        params(50, GapPolicy::DropCoverage, HullPolicyParams::SUPPRESS),
    )
    .plan(ts(0.0), ts(50.0));
    assert_eq!(control.exclusions().len(), 1);
    assert!(control.uncovered().is_empty());
}

/// A sub-step reaching past the newest sample: the placement there
/// extrapolates and succeeds, but the seam cannot assess an interval it
/// has no sample to close.
///
/// Stationary samples at 0 and 10 ms; `plan(0, 15)` in 5 ms sub-steps. By
/// hand: `[0, 5]` and `[5, 10]` meet only the 10 ms interval 0-10 and lie
/// inside `[first, last]` — `Assessed`. `[10, 15]` ends 5 ms after the
/// newest sample — `Unassessable` — although the placement at 15 ms
/// (5 ms <= 20 ms `max_extrapolation`, anchored on a conformant interval)
/// is answered.
#[test]
fn a_substep_past_the_newest_sample_is_reported_unassessable() {
    let mut poses = envelope_buffer();
    for ms in [0.0, 10.0] {
        ingest_at(&mut poses, ms, 0.0);
    }
    assert!(
        poses.at(ROVER, ts(15.0)).is_ok(),
        "the 15 ms boundary must place, or this is a placement refusal"
    );
    let hulls = [rover_hull()];
    let mask = MocapHull::new(
        &hulls,
        &poses,
        params(5, GapPolicy::DropCoverage, HullPolicyParams::SUPPRESS),
    )
    .plan(ts(0.0), ts(15.0));
    assert_eq!(mask.substeps(), 3);
    assert_eq!(mask.renders().len(), 4, "every boundary places");
    assert_eq!(
        mask.exclusions()
            .iter()
            .map(|e| (e.volume.from, e.volume.until))
            .collect::<Vec<_>>(),
        vec![(ts(0.0), ts(5.0)), (ts(5.0), ts(10.0))]
    );
    assert_eq!(
        reported(&mask),
        vec![(
            ts(10.0),
            ts(15.0),
            UncoveredReason::Interval(GapReason::Unassessable)
        )]
    );
}

/// A sub-step reaching before the oldest retained sample of a body whose
/// history was evicted is reported `EvictedHistory`, its own reason, not
/// `PoseOther`.
///
/// Retention of 2 samples, stationary samples ingested at 0, 10, 20 and
/// 30 ms, so 20 and 30 ms are retained and the history is marked evicted.
/// `plan(10, 30)` in 10 ms sub-steps. By hand: `[10, 20]` starts before
/// the oldest retained sample — the seam's `EvictedHistory` error.
/// `[20, 30]` reaches the oldest retained interval, whose triple check
/// would need the evicted 10 ms sample — `Unassessable`. No volume.
#[test]
fn an_evicted_history_substep_is_reported_as_evicted() {
    let mut poses = envelope_buffer().with_retention(
        Duration::from_secs(3600),
        core::num::NonZeroUsize::new(2).unwrap(),
    );
    for ms in [0.0, 10.0, 20.0, 30.0] {
        ingest_at(&mut poses, ms, 0.0);
    }
    assert_eq!(refusal(&poses, ts(10.0)), Some(PoseError::EvictedHistory));
    let hulls = [rover_hull()];
    let mask = MocapHull::new(
        &hulls,
        &poses,
        params(10, GapPolicy::DropCoverage, HullPolicyParams::SUPPRESS),
    )
    .plan(ts(10.0), ts(30.0));
    assert!(mask.exclusions().is_empty(), "{:?}", mask.exclusions());
    assert_eq!(mask.renders().len(), 2, "20 and 30 ms place");
    assert_eq!(
        reported(&mask),
        vec![
            (ts(10.0), ts(20.0), UncoveredReason::EvictedHistory),
            (
                ts(20.0),
                ts(30.0),
                UncoveredReason::Interval(GapReason::Unassessable)
            ),
        ]
    );
}

/// The exact declared-speed boundary keeps its bound; one nanosecond less
/// time for the same chord is a falsification.
///
/// [`ball_hull`] (radius 0.5 m, reach 0.5 m, no margin, no hull error,
/// k = 1) under the suite envelope 5 m/s, 5 rad/s, 5 m/s², 5 rad/s², two
/// samples with identity rotation, the second 0.05 m along +x. By hand:
///
/// - **At 10,000,000 ns** the chord speed is 0.05 m / 0.01 s = 5 m/s,
///   exactly the declared speed (the seam accepts `chord <= v·h·(1 + 1e-9)`);
///   two samples carry no triple. `Assessed`, one volume. Its bridge is
///   `(v + ω·reach)·h/2 = (5 + 5·0.5)·0.01/2 = 0.0375` m. Each exact-sample
///   placement inflates the ball by `k·(σ_t + σ_r·reach)` =
///   `0.0005 + 1e-6·0.5` = 0.0005005 m (σ_t is the 0.5 mm marker error, σ_r
///   the 1e-6 rad floor). So the volume is
///   x ∈ [−0.5005005 − 0.0375, 0.05 + 0.5005005 + 0.0375] =
///   [−0.5380005, 0.5880005] m and y, z ∈ [−0.5380005, 0.5380005] m, each
///   face rounded outward to `f32` (well inside 1e-6 m).
/// - **At 9,999,999 ns** the chord speed is 0.05 / 0.009999999 =
///   5.0000005 m/s, a relative excess of 1e-7 over the declared 5 m/s —
///   above the 1e-9 slack. `Gap(Falsified)`: no volume, one window.
#[test]
fn the_declared_speed_boundary_is_bounded_and_one_nanosecond_less_is_falsified() {
    let buffer = |second_ns: i64| {
        let mut poses = envelope_buffer();
        for (ns, x) in [(0_i64, 0.0_f64), (second_ns, 0.05)] {
            poses
                .ingest(RigidBodySample {
                    body: ROVER,
                    stamp: Timestamp::from_nanos(ns),
                    pose: Pose::<Body, World>::from_parts(
                        ROVER,
                        (),
                        [x, 0.0, 0.0],
                        Rotation::identity(),
                    )
                    .expect("finite pose"),
                    mean_marker_error: MEAN_MARKER_ERROR_M,
                })
                .expect("valid pose sample");
        }
        poses
    };
    let hulls = [ball_hull()];

    // At the boundary: the bound.
    let until = Timestamp::from_nanos(10_000_000);
    let poses = buffer(10_000_000);
    let mask = MocapHull::new(
        &hulls,
        &poses,
        params(10, GapPolicy::DropCoverage, HullPolicyParams::SUPPRESS),
    )
    .plan(ts(0.0), until);
    assert!(mask.uncovered().is_empty(), "{:?}", mask.uncovered());
    let [exclusion] = mask.exclusions() else {
        panic!("one sub-step, one volume: {:?}", mask.exclusions());
    };
    assert_eq!(
        (exclusion.volume.from, exclusion.volume.until),
        (ts(0.0), until)
    );
    assert!(
        (exclusion.bridge_m - 0.0375).abs() < 1e-15,
        "bridge {} m, want 0.0375 m",
        exclusion.bridge_m
    );
    assert!(
        (exclusion.max_inflation_m - 0.000_500_5).abs() < 1e-12,
        "inflation {} m, want 0.0005005 m",
        exclusion.max_inflation_m
    );
    let (lo, hi) = (exclusion.volume.volume.min(), exclusion.volume.volume.max());
    let want_lo = [-0.538_000_5, -0.538_000_5, -0.538_000_5];
    let want_hi = [0.588_000_5, 0.538_000_5, 0.538_000_5];
    for ax in 0..3 {
        assert!(
            f64::from(lo[ax]) <= want_lo[ax] && want_lo[ax] - f64::from(lo[ax]) < 1e-6,
            "axis {ax}: min {} m, want {} m rounded outward",
            lo[ax],
            want_lo[ax]
        );
        assert!(
            f64::from(hi[ax]) >= want_hi[ax] && f64::from(hi[ax]) - want_hi[ax] < 1e-6,
            "axis {ax}: max {} m, want {} m rounded outward",
            hi[ax],
            want_hi[ax]
        );
    }

    // One nanosecond less: falsified, reported, no volume.
    let until = Timestamp::from_nanos(9_999_999);
    let poses = buffer(9_999_999);
    let mask = MocapHull::new(
        &hulls,
        &poses,
        params(10, GapPolicy::DropCoverage, HullPolicyParams::SUPPRESS),
    )
    .plan(ts(0.0), until);
    assert!(mask.exclusions().is_empty(), "{:?}", mask.exclusions());
    assert_eq!(
        mask.renders().len(),
        2,
        "both exact-sample boundaries place"
    );
    assert_eq!(
        reported(&mask),
        vec![(
            ts(0.0),
            until,
            UncoveredReason::Interval(GapReason::Falsified)
        )]
    );
}
