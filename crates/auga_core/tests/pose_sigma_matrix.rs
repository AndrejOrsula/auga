//! The point of this file is that it is *not* a single-family oracle. A σ
//! fitted to the samples' shape passes a circular-arc sweep and fails on an
//! accelerating straight line; a σ built on a finite second difference passes
//! a constant-rate rotation and fails on a rate that varies between samples.
//! So each family here isolates one assumption the bound is *not* allowed to
//! make: path shape, traversal timing, rotation-rate uniformity, rotation-axis
//! constancy, sample-spacing uniformity, and continuity of the track.
//!
//! Every family carries a **declared** motion envelope, and every family's
//! declaration is checked numerically against its own closed-form truth before
//! it is used (see `declaration_is_truthful`) — the σ guarantee is conditional
//! on that declaration, so a test that declared an envelope the trajectory
//! violates would be testing nothing.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "tests may panic on violated preconditions; grid indices are exact"
)]

use auga_core::{
    Body, BodyId, Duration, Pose, PoseBuffer, PoseSource, PositiveFinite, Rotation, Timestamp,
    World,
};

const BODY: u32 = 7;
/// Nominal sample period, nanoseconds (20 ms — the delivered cadence).
const H_NS: i64 = 20_000_000;
/// The query fractions swept inside every bracket.
const ALPHAS: [f64; 5] = [0.01, 0.25, 0.5, 0.75, 0.99];
/// Extrapolation reaches swept past each end sample, nanoseconds.
const EXTRAP_NS: [i64; 4] = [1_000_000, 5_000_000, 10_000_000, 20_000_000];

fn body() -> BodyId {
    BodyId::new(BODY)
}

fn pf(v: f64) -> PositiveFinite<f64> {
    PositiveFinite::new(v).unwrap()
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// The true geodesic rotation error, `2·acos(|⟨qa, qb⟩|) ∈ [0, π]` — the
/// actual angle, not a chord, so asserting `σ_r ≥ this` is the strong claim.
fn rot_angle_error(a: &Rotation, b: &Rotation) -> f64 {
    let (qa, qb) = (a.quaternion(), b.quaternion());
    let dot: f64 = (0..4).map(|k| qa[k] * qb[k]).sum();
    2.0 * dot.abs().min(1.0).acos()
}

// --- quaternion helpers (w, x, y, z) ---------------------------------------

fn qmul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

fn qaxis(axis: [f64; 3], angle: f64) -> [f64; 4] {
    let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let (s, c) = ((angle / 2.0).sin() / n, (angle / 2.0).cos());
    [c, axis[0] * s, axis[1] * s, axis[2] * s]
}

fn rot(q: [f64; 4]) -> Rotation {
    Rotation::from_quaternion(q[0], q[1], q[2], q[3]).unwrap()
}

fn rot_z(angle: f64) -> Rotation {
    Rotation::from_axis_angle([0.0, 0.0, 1.0], angle).unwrap()
}

fn align(reference: [f64; 4], q: [f64; 4]) -> [f64; 4] {
    let dot: f64 = (0..4).map(|k| reference[k] * q[k]).sum();
    if dot < 0.0 {
        [-q[0], -q[1], -q[2], -q[3]]
    } else {
        q
    }
}

fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn norm4(v: [f64; 4]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]).sqrt()
}

// --- the family harness -----------------------------------------------------

type Truth = Box<dyn Fn(f64) -> ([f64; 3], Rotation)>;

/// One closed-form trajectory, the instants it is sampled at, and the motion
/// envelope its owner declares for it: `(v_max, ω_max, a_max, β_max)`.
struct Family {
    name: String,
    truth: Truth,
    stamps_ns: Vec<i64>,
    env: (f64, f64, f64, f64),
}

impl Family {
    fn at(&self, ns: i64) -> ([f64; 3], Rotation) {
        (self.truth)(ns as f64 * 1e-9)
    }

    fn buffer(&self) -> PoseBuffer {
        let (v, w, a, b) = self.env;
        let mut buf = PoseBuffer::new()
            .with_max_extrapolation(Duration::from_millis(20))
            .with_motion_envelope(pf(v), pf(w), pf(a), pf(b));
        for &ns in &self.stamps_ns {
            let (p, r) = self.at(ns);
            buf.ingest(auga_core::RigidBodySample {
                body: body(),
                stamp: Timestamp::from_nanos(ns),
                pose: Pose::<Body, World>::from_parts(body(), (), p, r).expect("finite pose"),
                mean_marker_error: 0.0,
            })
            .expect("valid pose sample");
        }
        buf
    }
}

/// Checks numerically that the family's *declared* envelope really does
/// contain its truth, over the whole span the queries can reach.
///
/// This is a grid check, so it is a sanity guard rather than a proof — but it
/// is the guard that matters: the σ guarantee is conditional on the
/// declaration, so a family whose declaration its own trajectory violates
/// would prove nothing about σ.
fn declaration_is_truthful(f: &Family) {
    let (v_max, w_max, a_max, b_max) = f.env;
    let q_max = 0.25 * w_max * w_max + 0.5 * b_max;
    let t0 = *f.stamps_ns.first().unwrap() as f64 * 1e-9 - 0.02;
    let t1 = *f.stamps_ns.last().unwrap() as f64 * 1e-9 + 0.02;
    let d = 1e-5_f64;
    let n = ((t1 - t0) / d) as i64;
    let (mut wp, mut wq, mut wv, mut ww) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for k in 1..n {
        let t = t0 + (k as f64) * d;
        let (pm, qm) = (f.truth)(t - d);
        let (p0, q0) = (f.truth)(t);
        let (pp, qp) = (f.truth)(t + d);
        wv = wv.max(norm3(core::array::from_fn(|i| (pp[i] - pm[i]) / (2.0 * d))));
        wp = wp.max(norm3(core::array::from_fn(|i| {
            (pm[i] - 2.0 * p0[i] + pp[i]) / (d * d)
        })));
        let a = q0.quaternion();
        let b = align(a, qm.quaternion());
        let c = align(a, qp.quaternion());
        // |q̇| = ½|ω| and |q̈| ≤ ¼|ω|² + ½|ω̇| — the two quantities the
        // rotational bound is built from.
        ww = ww.max(2.0 * norm4(core::array::from_fn(|i| (c[i] - b[i]) / (2.0 * d))));
        wq = wq.max(norm4(core::array::from_fn(|i| {
            (b[i] - 2.0 * a[i] + c[i]) / (d * d)
        })));
    }
    // A grid maximum can land a rounding step above an exactly-declared
    // limit; the buffer's own falsification guard carries the same slack.
    let slack = 1.0 + 1e-6;
    assert!(
        wv <= v_max * slack,
        "{}: observed |ṗ| {wv:.4} exceeds the declared {v_max:.4} m/s",
        f.name
    );
    assert!(
        ww <= w_max * slack,
        "{}: observed |ω| {ww:.4} exceeds the declared {w_max:.4} rad/s",
        f.name
    );
    assert!(
        wp <= a_max * slack,
        "{}: observed |p̈| {wp:.4} exceeds the declared {a_max:.4} m/s²",
        f.name
    );
    assert!(
        wq <= q_max * slack,
        "{}: observed |q̈| {wq:.6} exceeds the declared ¼ω_max²+½β_max = {q_max:.6}",
        f.name
    );
}

/// The worst (smallest) `σ / error` ratio a family produced, and where.
struct Worst {
    ratio_t: f64,
    ratio_r: f64,
    at_t: String,
    at_r: String,
    answered: usize,
    refused: usize,
}

/// Sweeps every interior bracket at every [`ALPHAS`] fraction and every
/// extrapolation reach past both ends, asserting `σ_t ≥ err_t` and
/// `σ_r ≥ err_r` (geodesic) — or an honest refusal.
fn sweep(f: &Family) -> Worst {
    declaration_is_truthful(f);
    let buf = f.buffer();
    let mut w = Worst {
        ratio_t: f64::INFINITY,
        ratio_r: f64::INFINITY,
        at_t: String::new(),
        at_r: String::new(),
        answered: 0,
        refused: 0,
    };

    let mut queries: Vec<(i64, String)> = Vec::new();
    for pair in f.stamps_ns.windows(2) {
        let (s0, s1) = (pair[0], pair[1]);
        for a in ALPHAS {
            let ns = s0 + ((s1 - s0) as f64 * a).round() as i64;
            if ns > s0 && ns < s1 {
                queries.push((ns, format!("α={a}")));
            }
        }
    }
    let first = *f.stamps_ns.first().unwrap();
    let last = *f.stamps_ns.last().unwrap();
    for dt in EXTRAP_NS {
        queries.push((last + dt, format!("extrap +{}ms", dt / 1_000_000)));
        queries.push((first - dt, format!("extrap −{}ms", dt / 1_000_000)));
    }

    for (ns, label) in queries {
        let Ok(ans) = buf.at(body(), Timestamp::from_nanos(ns)) else {
            w.refused += 1;
            continue;
        };
        w.answered += 1;
        let (truth_p, truth_r) = f.at(ns);
        let err_t = dist(ans.pose.translation(), truth_p);
        let err_r = rot_angle_error(&ans.pose.rotation(), &truth_r);
        let (sig_t, sig_r) = (ans.sigma_t.get(), ans.sigma_r.get());
        assert!(
            sig_t >= err_t - 1e-12,
            "{} @ {label}: σ_t {sig_t:e} m is BELOW the true error {err_t:e} m",
            f.name,
        );
        assert!(
            sig_r >= err_r - 1e-9,
            "{} @ {label}: σ_r {sig_r:e} rad is BELOW the true geodesic error {err_r:e} rad",
            f.name,
        );
        if err_t > 1e-12 && sig_t / err_t < w.ratio_t {
            w.ratio_t = sig_t / err_t;
            w.at_t = format!("{label}: err {err_t:.6e} m, σ {sig_t:.6e} m");
        }
        if err_r > 1e-6 && sig_r / err_r < w.ratio_r {
            w.ratio_r = sig_r / err_r;
            w.at_r = format!("{label}: err {err_r:.6e} rad, σ {sig_r:.6e} rad");
        }
    }
    assert!(
        w.answered > 0,
        "{}: every query was refused — the family proves nothing",
        f.name
    );
    println!(
        "{:<44} answered {:>3} refused {:>3} | worst σ_t/err {:>8.3} [{}] | worst σ_r/err {:>10.3} \
         [{}]",
        f.name, w.answered, w.refused, w.ratio_t, w.at_t, w.ratio_r, w.at_r,
    );
    w
}

// --- the eight families -----------------------------------------------------

fn uniform_stamps(n: usize) -> Vec<i64> {
    (0..n as i64).map(|i| i * H_NS).collect()
}

/// 1. Uniform circular arc — constant curvature, uniform traversal.
fn uniform_arc(omega: f64) -> Family {
    let r = 1.0;
    Family {
        name: format!("1. uniform arc (ω={omega} rad/s)"),
        truth: Box::new(move |t| {
            let th = omega * t;
            ([r * th.cos(), r * th.sin(), 0.0], rot_z(th))
        }),
        stamps_ns: uniform_stamps(6),
        env: (
            1.05 * omega * r,
            1.05 * omega,
            1.05 * omega * omega * r,
            1e-6,
        ),
    }
}

/// 2. Straight line at constant acceleration — zero curvature, so a
///    shape-fitted bound reports zero error here. The true miss is
///    `½·a·(t−t₀)(t₁−t)`, which is exactly what the theorem gives.
fn accelerating_line(a: f64) -> Family {
    let span = 0.12; // seconds reachable including extrapolation
    Family {
        name: format!("2. straight line, a={a} m/s²"),
        truth: Box::new(move |t| ([0.5 * a * t * t, 0.0, 0.0], Rotation::identity())),
        stamps_ns: uniform_stamps(6),
        env: (a * span * 1.05, 1e-6, a, 1e-6),
    }
}

/// 3. The same line with ~1 µm of lateral jitter, so the local sample triple
///    has a huge but *finite* circumradius rather than being exactly
///    collinear — the finite-jitter case also checks the near-collinear limit.
fn jittered_line(a: f64) -> Family {
    let span = 0.12;
    let amp = 1e-6;
    let p = 0.08; // jitter period, s
    let w = core::f64::consts::TAU / p;
    Family {
        name: format!("3. near-straight + 1µm jitter, a={a} m/s²"),
        truth: Box::new(move |t| {
            (
                [0.5 * a * t * t, amp * (w * t).sin(), 0.0],
                Rotation::identity(),
            )
        }),
        stamps_ns: uniform_stamps(6),
        env: (
            a * span * 1.05 + amp * w,
            1e-6,
            a + amp * w * w * 1.05,
            1e-6,
        ),
    }
}

/// 4. A genuine circle traversed **non-uniformly**: `θ(t) = 250·t² − 20·t`,
///    chosen so the bracket `[40 ms, 60 ms]` advances by exactly 0.1 rad with
///    a within-bracket profile `θ(u) = θ₀ + 0.1·u²`.
///    Constant curvature, non-constant speed: the case a circumradius model
///    gets wrong by 10×.
fn non_uniform_arc() -> Family {
    let r = 1.0;
    let theta = |t: f64| 250.0 * t * t - 20.0 * t;
    Family {
        name: "4. non-uniformly traversed arc".to_string(),
        truth: Box::new(move |t| {
            let th = theta(t);
            ([r * th.cos(), r * th.sin(), 0.0], Rotation::identity())
        }),
        stamps_ns: vec![H_NS, 2 * H_NS, 3 * H_NS, 4 * H_NS],
        // |θ̇| ≤ 30 rad/s and |θ̈| = 500 rad/s² over the reachable span
        // [0 ms, 100 ms], so |p̈| = R·√(θ̇⁴ + θ̈²) ≤ √(30⁴ + 500²) ≈ 1029.6.
        env: (31.0, 1e-6, 1050.0, 1e-6),
    }
}

/// 5. Fixed-axis yaw at a **non-uniform rate**, arranged so the sample-to-
///    sample angles are exactly equal (0.3 rad per 20 ms) and the finite
///    second difference of the samples is therefore exactly zero. The
///    within-bracket deviation peaks at 0.03 rad.
fn non_uniform_yaw() -> Family {
    let w0 = 15.0_f64;
    let c = 0.015_f64;
    let p = H_NS as f64 * 1e-9;
    let k = core::f64::consts::TAU / p;
    Family {
        name: "5. non-uniform fixed-axis yaw".to_string(),
        truth: Box::new(move |t| ([0.0; 3], rot_z(w0 * t + c * (1.0 - (k * t).cos())))),
        stamps_ns: uniform_stamps(6),
        // |ω| ≤ ω₀ + c·k = 19.712 rad/s, |ω̇| ≤ c·k² = 1480.4 rad/s².
        env: (1e-6, 19.8, 1e-6, 1500.0),
    }
}

/// 6a. A **changing rotation axis**: `q(t) = Rx(c·t)·Ry(c·t)`. Body angular
///     velocity `ω = c·(cos c t, 1, sin c t)`, so `|ω| = c√2` is constant
///     while the axis sweeps — the case a fixed-axis argument cannot cover.
fn coning_axis() -> Family {
    let c = 7.5_f64;
    Family {
        name: "6a. changing axis (coning)".to_string(),
        truth: Box::new(move |t| {
            (
                [0.0; 3],
                rot(qmul(
                    qaxis([1.0, 0.0, 0.0], c * t),
                    qaxis([0.0, 1.0, 0.0], c * t),
                )),
            )
        }),
        stamps_ns: uniform_stamps(6),
        // |ω| = c√2 = 10.607 rad/s, |ω̇| = c² = 56.25 rad/s².
        env: (1e-6, 10.7, 1e-6, 57.0),
    }
}

/// 6b. A twice differentiable axis switch: 0.15 rad
///     about x over the first half of each bracket, then 0.15 rad about y over
///     the second, with a raised-cosine rate profile
///     `s(w) = w − sin(2πw)/2π` (so `ṡ` and `s̈` vanish at every seam and the
///     motion is genuinely C²). At mid-bracket the truth is exactly
///     `q_k·Rx(0.15)` at the bracket midpoint.
fn axis_switch() -> Family {
    let step = 0.15_f64;
    let h = H_NS as f64 * 1e-9;
    let s = |w: f64| w - (core::f64::consts::TAU * w).sin() / core::f64::consts::TAU;
    Family {
        name: "6b. axis switch within the bracket".to_string(),
        truth: Box::new(move |t| {
            let k = (t / h).floor();
            let u = t / h - k;
            let mut q = [1.0, 0.0, 0.0, 0.0];
            let whole = qmul(qaxis([1.0, 0.0, 0.0], step), qaxis([0.0, 1.0, 0.0], step));
            let mut i = 0.0;
            while i < k {
                q = qmul(q, whole);
                i += 1.0;
            }
            while i > k {
                q = qmul(
                    q,
                    qmul(qaxis([0.0, 1.0, 0.0], -step), qaxis([1.0, 0.0, 0.0], -step)),
                );
                i -= 1.0;
            }
            let q = if u <= 0.5 {
                qmul(q, qaxis([1.0, 0.0, 0.0], step * s(2.0 * u)))
            } else {
                qmul(
                    qmul(q, qaxis([1.0, 0.0, 0.0], step)),
                    qaxis([0.0, 1.0, 0.0], step * s(2.0 * u - 1.0)),
                )
            };
            ([0.0; 3], rot(q))
        }),
        stamps_ns: uniform_stamps(6),
        // peak rate = step·2·(2/h) = 30 rad/s; |ω̇| ≤ step·2π·(2/h)² = 9424.8.
        env: (1e-6, 31.0, 1e-6, 9500.0),
    }
}

/// 7a. Helix — curvature plus a component the circle model does not see.
fn helix() -> Family {
    let (r, omega, pitch) = (1.0_f64, 5.0_f64, 0.5_f64);
    Family {
        name: "7a. helix".to_string(),
        truth: Box::new(move |t| {
            let th = omega * t;
            ([r * th.cos(), r * th.sin(), pitch * t], rot_z(th))
        }),
        stamps_ns: uniform_stamps(6),
        env: (
            1.05 * (r * omega).hypot(pitch),
            1.05 * omega,
            1.05 * r * omega * omega,
            1e-6,
        ),
    }
}

/// 7b. Non-uniform sample spacing (1 / 20 / 2 / 15 / 1 ms) on the same circle:
///     the `α`-dependent remainder factor has to track `h` per bracket.
fn non_uniform_spacing() -> Family {
    let (r, omega) = (1.0_f64, 5.0_f64);
    let mut stamps = vec![0_i64];
    for ms in [1_i64, 20, 2, 15, 1] {
        let last = *stamps.last().unwrap();
        stamps.push(last + ms * 1_000_000);
    }
    Family {
        name: "7b. non-uniform sample spacing".to_string(),
        truth: Box::new(move |t| {
            let th = omega * t;
            ([r * th.cos(), r * th.sin(), 0.0], rot_z(th))
        }),
        stamps_ns: stamps,
        env: (
            1.05 * r * omega,
            1.05 * omega,
            1.05 * r * omega * omega,
            1e-6,
        ),
    }
}

#[test]
fn sigma_bounds_the_true_error_across_every_motion_family() {
    println!("\n--- σ matrix (σ ≥ error, or an honest refusal) ---");
    let mut families: Vec<Family> = vec![uniform_arc(5.0), uniform_arc(0.5)];
    for a in [1.0, 10.0, 100.0, 400.0] {
        families.push(accelerating_line(a));
        families.push(jittered_line(a));
    }
    families.push(non_uniform_arc());
    families.push(non_uniform_yaw());
    families.push(coning_axis());
    families.push(axis_switch());
    families.push(helix());
    families.push(non_uniform_spacing());

    for f in &families {
        let w = sweep(f);
        assert!(
            w.ratio_t >= 1.0 && w.ratio_r >= 1.0,
            "{}: a σ/error ratio below 1 is an optimistic σ",
            f.name
        );
    }
}

// --- Bounded trajectory cases ----------------------------------------------

/// An accelerating straight line tests the reachability bound for a path with
/// zero curvature. The bound `½·a_max·(t−t₀)(t₁−t)` is the exact interpolation
/// error of a parabola, so σ/error equals the safety factor 2.0.
#[test]
fn accelerating_straight_line_gets_an_honest_sigma() {
    println!("\n--- accelerating line: p = ½·a·t², h = 20 ms, declared a_max = a ---");
    for a in [1.0_f64, 10.0, 100.0, 400.0] {
        let f = accelerating_line(a);
        declaration_is_truthful(&f);
        let buf = f.buffer();
        // Interior, mid-bracket [40 ms, 60 ms].
        let ns = 2 * H_NS + H_NS / 2;
        let ans = buf.at(body(), Timestamp::from_nanos(ns)).expect("answered");
        let err = dist(ans.pose.translation(), f.at(ns).0);
        let sig = ans.sigma_t.get();
        assert!(err > 0.0 && sig >= err, "a={a}: σ {sig:e} vs err {err:e}");
        println!(
            "  a={a:>5} interior α=0.5   err {err:.6e} m  σ_t {sig:.6e} m  σ/err {:.3}",
            sig / err
        );
        assert!(
            (sig / err - 2.0).abs() < 1e-6,
            "a={a}: the parabola is the equality case, so σ/err must be exactly the safety \
             factor; got {}",
            sig / err
        );
        // Extrapolation.
        for dt_ns in EXTRAP_NS {
            let ns = 5 * H_NS + dt_ns;
            let ans = buf.at(body(), Timestamp::from_nanos(ns)).expect("answered");
            let err = dist(ans.pose.translation(), f.at(ns).0);
            let sig = ans.sigma_t.get();
            assert!(sig >= err, "a={a} dt={dt_ns}: σ {sig:e} vs err {err:e}");
            println!(
                "  a={a:>5} extrap +{:>2}ms   err {err:.6e} m  σ_t {sig:.6e} m  σ/err {:.3}",
                dt_ns / 1_000_000,
                sig / err
            );
        }
    }
}

/// Under the default 20 m/s² envelope, in-range trajectories are answered
/// with σ at least the true error; trajectories outside the envelope are
/// refused.
#[test]
fn default_envelope_answers_or_refuses_without_understating_sigma() {
    for a in [1.0_f64, 10.0, 100.0, 400.0] {
        let mut buf = PoseBuffer::new();
        for i in 0..6_i64 {
            let t = (i * H_NS) as f64 * 1e-9;
            buf.ingest(auga_core::RigidBodySample {
                body: body(),
                stamp: Timestamp::from_nanos(i * H_NS),
                pose: Pose::<Body, World>::from_parts(
                    body(),
                    (),
                    [0.5 * a * t * t, 0.0, 0.0],
                    Rotation::identity(),
                )
                .expect("finite pose"),
                mean_marker_error: 0.0,
            })
            .expect("valid pose sample");
        }
        let ns = 2 * H_NS + H_NS / 2;
        let t = ns as f64 * 1e-9;
        match buf.at(body(), Timestamp::from_nanos(ns)) {
            Ok(ans) => {
                assert!(
                    a <= 20.0,
                    "a={a} exceeds the default 20 m/s² yet was answered"
                );
                let err = dist(ans.pose.translation(), [0.5 * a * t * t, 0.0, 0.0]);
                assert!(
                    ans.sigma_t.get() >= err,
                    "a={a}: σ_t {:e} below err {err:e}",
                    ans.sigma_t.get()
                );
            }
            Err(e) => {
                assert!(
                    a > 20.0,
                    "a={a} is inside the default envelope yet was refused"
                );
                assert_eq!(e, auga_core::PoseError::Gap);
            }
        }
    }
}

/// A circle traversed at non-uniform speed checks that the bound accounts for
/// within-bracket acceleration even when curvature is constant.
#[test]
fn non_uniformly_traversed_arc_gets_an_honest_sigma() {
    println!("\n--- circle: θ(u) = θ₀ + 0.1·u² across [40 ms, 60 ms] ---");
    let f = non_uniform_arc();
    declaration_is_truthful(&f);
    let buf = f.buffer();
    for a in [0.25_f64, 0.5, 0.75] {
        let ns = 2 * H_NS + (H_NS as f64 * a) as i64;
        let ans = buf.at(body(), Timestamp::from_nanos(ns)).expect("answered");
        let err = dist(ans.pose.translation(), f.at(ns).0);
        let sig = ans.sigma_t.get();
        assert!(sig >= err, "α={a}: σ_t {sig:e} below err {err:e}");
        println!(
            "  α={a}  err {err:.6e} m  σ_t {sig:.6e} m  σ/err {:.3}",
            sig / err
        );
    }
}

/// These trajectories test a fixed-axis rotation with varying angular rate,
/// whose sampled increments are equal, and a rotation whose axis turns inside
/// the bracket.
#[test]
fn non_uniform_and_changing_axis_rotation_get_honest_sigma() {
    println!("\n--- rotation with varying rate and axis ---");
    for f in [non_uniform_yaw(), axis_switch()] {
        declaration_is_truthful(&f);
        let buf = f.buffer();
        for a in [0.25_f64, 0.5, 0.75] {
            let ns = 2 * H_NS + (H_NS as f64 * a) as i64;
            let ans = buf.at(body(), Timestamp::from_nanos(ns)).expect("answered");
            let err = rot_angle_error(&ans.pose.rotation(), &f.at(ns).1);
            let sig = ans.sigma_r.get();
            assert!(
                sig >= err,
                "{} α={a}: σ_r {sig:e} below err {err:e}",
                f.name
            );
            println!(
                "  {:<40} α={a}  err {err:.6e} rad  σ_r {sig:.6e} rad  σ/err {:.3}",
                f.name,
                sig / err
            );
        }
        // The premise of the repro: the sample-to-sample second difference of
        // the rotation angles really is (near) zero, so any σ built on it
        // would report (near) nothing here.
        if f.name.starts_with("5.") {
            let d0 = rot_angle_error(&f.at(H_NS).1, &f.at(2 * H_NS).1);
            let d1 = rot_angle_error(&f.at(2 * H_NS).1, &f.at(3 * H_NS).1);
            assert!(
                (d0 - d1).abs() < 1e-12,
                "the repro requires equal sample-to-sample angles, got {d0} vs {d1}"
            );
        }
    }
}

// --- term-by-term pinning ---------------------------------------------------

/// Every term of the σ formula, pinned to the arithmetic the documentation
/// states. Deleting or halving **any** of them moves one of these numbers.
///
/// The bracket: two samples 20 ms apart, 0.3 m of chord, 0.4 rad of rotation,
/// declared `(v, ω, a, β) = (30, 25, 40, 12)`.
#[test]
fn the_sigma_formula_is_pinned_term_by_term() {
    let h = 0.02_f64;
    let chord = 0.3_f64;
    let angle = 0.4_f64;
    let (v, w, a, b) = (30.0_f64, 25.0_f64, 40.0_f64, 12.0_f64);
    let mut buf = PoseBuffer::new().with_motion_envelope(pf(v), pf(w), pf(a), pf(b));
    for i in 0..2_i64 {
        buf.ingest(auga_core::RigidBodySample {
            body: body(),
            stamp: Timestamp::from_nanos(i * H_NS),
            pose: Pose::<Body, World>::from_parts(
                body(),
                (),
                [chord * i as f64, 0.0, 0.0],
                rot_z(angle * i as f64),
            )
            .expect("finite pose"),
            mean_marker_error: 0.0,
        })
        .expect("valid pose sample");
    }
    let safety = 2.0_f64;
    for alpha in [0.01_f64, 0.25, 0.5, 0.75, 0.99] {
        let ns = (H_NS as f64 * alpha) as i64;
        let alpha = ns as f64 / H_NS as f64;
        let ans = buf.at(body(), Timestamp::from_nanos(ns)).expect("answered");
        let (d0, d1) = (alpha * h, (1.0 - alpha) * h);
        let (span, near) = (d0 * d1, d0.min(d1));

        let want_t = (safety * 0.5 * a * span).min((v + chord / h) * near);
        assert!(
            (ans.sigma_t.get() - want_t).abs() < 1e-12,
            "σ_t at α={alpha}: got {}, want {want_t}",
            ans.sigma_t.get()
        );

        let k = 0.25 * w * w + 0.5 * b + 0.25 * (angle / h).powi(2);
        let e = safety * 0.5 * k * span;
        let geo = if e < core::f64::consts::SQRT_2 {
            4.0 * (0.5 * e).asin()
        } else {
            core::f64::consts::PI
        };
        let want_r = geo.min((w + angle / h) * near).min(core::f64::consts::PI);
        assert!(
            (ans.sigma_r.get() - want_r).abs() < 1e-12,
            "σ_r at α={alpha}: got {}, want {want_r}",
            ans.sigma_r.get()
        );
    }
    // Extrapolation uses the same two-point remainder with the query outside
    // the bracket: distances dt and dt + h.
    for dt_ns in EXTRAP_NS {
        let dt = dt_ns as f64 * 1e-9;
        let ans = buf
            .at(body(), Timestamp::from_nanos(H_NS + dt_ns))
            .expect("answered");
        let (span, near) = (dt * (dt + h), dt);
        let want_t = (safety * 0.5 * a * span).min((v + chord / h) * near);
        assert!(
            (ans.sigma_t.get() - want_t).abs() < 1e-12,
            "extrapolated σ_t at dt={dt}: got {}, want {want_t}",
            ans.sigma_t.get()
        );
    }
}

/// The **reachability arm** is load-bearing: with a wide acceleration
/// declaration and a narrow speed declaration it is the smaller bound.
#[test]
fn the_reachability_arm_governs_when_it_is_the_smaller_bound() {
    let (v, w, a, b) = (0.1_f64, 0.1, 1.0e6, 1.0e6);
    let mut buf = PoseBuffer::new().with_motion_envelope(pf(v), pf(w), pf(a), pf(b));
    for i in 0..3_i64 {
        buf.ingest(auga_core::RigidBodySample {
            body: body(),
            stamp: Timestamp::from_nanos(i * H_NS),
            pose: Pose::<Body, World>::from_parts(
                body(),
                (),
                [0.001 * i as f64, 0.0, 0.0],
                rot_z(0.001 * i as f64),
            )
            .expect("finite pose"),
            mean_marker_error: 0.0,
        })
        .expect("valid pose sample");
    }
    let ans = buf
        .at(body(), Timestamp::from_nanos(H_NS / 2))
        .expect("answered");
    // Reachability: (v_max + c/h)·near = (0.1 + 0.05)·0.01 = 1.5e-3 m.
    // The acceleration arm would be 2·½·1e6·1e-4 = 100 m.
    let reach = (v + 0.001 / 0.02) * 0.01;
    assert!(
        (ans.sigma_t.get() - reach).abs() < 1e-12,
        "σ_t must be the reachability bound {reach:e}, got {:e}",
        ans.sigma_t.get()
    );
    assert!(
        ans.sigma_t.get() < 1.0e-2,
        "dropping the reachability arm would give ~100 m here, got {:e}",
        ans.sigma_t.get()
    );
    let reach_r = (w + 0.001 / 0.02) * 0.01;
    assert!(
        (ans.sigma_r.get() - reach_r).abs() < 1e-12,
        "σ_r must be the reachability bound {reach_r:e}, got {:e}",
        ans.sigma_r.get()
    );
}

/// σ is **monotone non-decreasing** in every declared limit — over-declaring
/// is the safe direction, so a caller who is unsure can always widen.
#[test]
fn sigma_is_monotone_in_every_declared_limit() {
    let build = |v: f64, w: f64, a: f64, b: f64| {
        let mut buf = PoseBuffer::new().with_motion_envelope(pf(v), pf(w), pf(a), pf(b));
        for i in 0..3_i64 {
            let t = (i * H_NS) as f64 * 1e-9;
            buf.ingest(auga_core::RigidBodySample {
                body: body(),
                stamp: Timestamp::from_nanos(i * H_NS),
                pose: Pose::<Body, World>::from_parts(
                    body(),
                    (),
                    [0.05 * t, 0.0, 0.0],
                    rot_z(0.5 * t),
                )
                .expect("finite pose"),
                mean_marker_error: 0.0,
            })
            .expect("valid pose sample");
        }
        let ans = buf
            .at(body(), Timestamp::from_nanos(H_NS / 2))
            .expect("answered");
        (ans.sigma_t.get(), ans.sigma_r.get())
    };
    let base = (2.0_f64, 2.0_f64, 2.0_f64, 2.0_f64);
    let (t0, r0) = build(base.0, base.1, base.2, base.3);
    for step in 1..40 {
        let f = 1.0 + f64::from(step) * 0.5;
        for which in 0..4 {
            let e = match which {
                0 => (base.0 * f, base.1, base.2, base.3),
                1 => (base.0, base.1 * f, base.2, base.3),
                2 => (base.0, base.1, base.2 * f, base.3),
                _ => (base.0, base.1, base.2, base.3 * f),
            };
            let (t, r) = build(e.0, e.1, e.2, e.3);
            assert!(
                t >= t0 - 1e-15 && r >= r0 - 1e-15,
                "widening limit {which} by ×{f} shrank σ: ({t0:e},{r0:e}) → ({t:e},{r:e})",
            );
        }
    }
}

/// The usability number the integration note quotes: what σ actually is at the
/// delivered 20 ms cadence with the stock declaration, mid-bracket.
#[test]
fn sigma_at_the_delivered_cadence_with_default_declaration() {
    let mut buf = PoseBuffer::new();
    for i in 0..3_i64 {
        buf.ingest(auga_core::RigidBodySample {
            body: body(),
            stamp: Timestamp::from_nanos(i * H_NS),
            pose: Pose::<Body, World>::from_parts(
                body(),
                (),
                [0.02 * i as f64, 0.0, 0.0],
                rot_z(0.02 * i as f64),
            )
            .expect("finite pose"),
            mean_marker_error: 0.0,
        })
        .expect("valid pose sample");
    }
    let ans = buf
        .at(body(), Timestamp::from_nanos(H_NS / 2))
        .expect("answered");
    println!(
        "\ndefault declaration (20 m/s, 20 rad/s, 20 m/s², 20 rad/s²), h = 20 ms, α = 0.5:\n  \
         σ_t = {:.3} mm   σ_r = {:.3} mrad",
        ans.sigma_t.get() * 1e3,
        ans.sigma_r.get() * 1e3,
    );
    // 2·½·20·(0.01·0.01) = 2.0 mm.
    assert!((ans.sigma_t.get() - 2.0e-3).abs() < 1e-9);
    assert!(ans.sigma_r.get() < 0.03 && ans.sigma_r.get() > 0.02);
}

/// The second impossibility result behind the declared envelope (the first is
/// the wrapped arc, in `pose_buffer.rs`): a body at rest between two samples
/// and a body that darts out and back between them deposit the **same
/// samples**. No σ derived from samples alone bounds both, which is why the
/// second-derivative limit has to be declared rather than inferred.
#[test]
fn a_dart_out_and_back_is_indistinguishable_from_rest_in_the_samples() {
    let h = H_NS as f64 * 1e-9;
    let rest = |_t: f64| 0.0_f64;
    // x(t) = A·sin²(π·t/h): zero and flat-free at both ends, peak A at
    // mid-bracket, |ẍ| ≤ 2A(π/h)².
    let amp = 0.001_f64;
    let dart = |t: f64| amp * (core::f64::consts::PI * t / h).sin().powi(2);
    for &t in &[0.0_f64, h] {
        assert!((dart(t) - rest(t)).abs() < 1e-15, "same samples at t={t}");
    }
    assert!(
        (dart(h / 2.0) - rest(h / 2.0)).abs() > 9.0e-4,
        "different truth in between"
    );
    // The declaration is exactly what separates them: the dart needs
    // |ẍ| = 2A(π/h)² ≈ 49.3 m/s², the rest needs 0.
    let needed = 2.0 * amp * (core::f64::consts::PI / h).powi(2);
    assert!(
        needed > 49.0 && needed < 50.0,
        "|ẍ| for the dart = {needed}"
    );
}
