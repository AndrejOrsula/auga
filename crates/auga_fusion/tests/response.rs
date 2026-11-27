//! Synthetic response tests use analytic geometry and caller-supplied stamps.

use auga_bench::analytic::{EvidenceCtx, InclinedPlane, SampleRegion, SigmaModel, generate};
use auga_core::config::FusionResponseConfig;
use auga_core::map::{Map, MapParams, Voxel};
use auga_core::{
    Buf, Duration, FrameInstance, FrameRef, GeometryEvidence, GeometryObs, Intrinsics, Pose,
    PositiveFinite, ProviderId, RaySegment, Rotation, Sensor, SourceId, Timestamp, ValidityMask,
    World, seed_for,
};
use auga_fusion::cpu::{CpuIntegrator, IntegratorParams};
use auga_fusion::response::{
    RESP_ONE, ResponseParams, attenuate_weight, derive_w_max, recency_q16,
};

// Shared fixture: 25 mm voxels, truncation 4 voxels = 0.1 m; a flat
// analytic surface at z = 0.5 and one target voxel just beneath it.

/// Truncation distance of the test lattice, metres.
const TRUNC: f64 = 0.1;
/// The surface plane height, metres.
const SURFACE_Z: f64 = 0.5;
/// The surveilled voxel: its centre (0.0125, 0.0125, 0.4875) sits 12.5 mm
/// below the surface, so its established sdf is −0.125 band = −4096 fixed
/// — a *negative* (inside-material) voxel that free-space evidence must
/// flip and push clearly free.
const TARGET: [f64; 3] = [0.0125, 0.0125, 0.4875];
/// The established target sdf in fixed units: −0.0125/0.1 · 32767 → −4096.
const TARGET_SDF_ESTABLISHED: i16 = -4096;
/// "Reads clearly free": at least half the band on the free side.
const FORGOTTEN_SDF: i16 = 16384;
/// Curve-harness safety bound — no knob setting below needs this many.
const MAX_CUT_OBS: usize = 4000;

fn test_map() -> Map {
    Map::new(MapParams {
        voxel_size: 0.025,
        truncation_voxels: 4.0,
        block_capacity: 4096,
        bounds: None,
    })
    .expect("valid params")
}

fn truth_ctx(provider: u32, stamp: Timestamp) -> EvidenceCtx {
    let sigma = SigmaModel::truth().expect("constants valid");
    EvidenceCtx {
        provider: ProviderId::new(provider),
        stamp,
        frame: sigma.frame_uncertainty().expect("diagonal covariance"),
        sigma,
    }
}

/// A hand-built `OrientedSurfacePoints` observation in the `World` frame.
fn points_obs(stamp: Timestamp, xyz: Vec<[f32; 3]>, normals: Vec<[f32; 3]>) -> GeometryObs {
    let ctx = truth_ctx(2, stamp);
    let n = xyz.len();
    GeometryObs {
        provider: ctx.provider,
        stamp,
        evidence: GeometryEvidence::OrientedSurfacePoints {
            xyz: Buf::from_vec(xyz),
            normals: Buf::from_vec(normals),
            frame: FrameRef {
                instance: FrameInstance::World,
            },
            uncertainty: auga_core::OrientedPointUncertainty {
                position_covariance: Buf::from_vec(vec![
                    ctx.sigma
                        .position_covariance()
                        .expect("diagonal covariance");
                    n
                ]),
                normal_angular_std_dev: Buf::from_vec(vec![ctx.sigma.normal_angle_std_rad; n]),
                frame: ctx.frame,
            },
        },
        validity: ValidityMask::from_bools(&vec![true; n]),
    }
}

/// A hand-built `FreeSpaceRays` observation in the `World` frame.
fn rays_obs(stamp: Timestamp, rays: Vec<RaySegment>) -> GeometryObs {
    let ctx = truth_ctx(4, stamp);
    let n = rays.len();
    GeometryObs {
        provider: ctx.provider,
        stamp,
        evidence: GeometryEvidence::FreeSpaceRays {
            rays: Buf::from_vec(rays),
            frame: FrameRef {
                instance: FrameInstance::World,
            },
            uncertainty: auga_core::RayUncertainty {
                confidence: Buf::from_vec(vec![ctx.sigma.ray_confidence; n]),
                frame: ctx.frame,
            },
        },
        validity: ValidityMask::from_bools(&vec![true; n]),
    }
}

/// One surface-establishing observation: a single oriented point on the
/// surface directly above the target voxel (its influence ball covers the
/// target; `d = −0.0125` there).
fn surface_obs(stamp: Timestamp) -> GeometryObs {
    #[allow(clippy::cast_possible_truncation)]
    let p = [TARGET[0] as f32, TARGET[1] as f32, SURFACE_Z as f32];
    points_obs(stamp, vec![p], vec![[0.0, 0.0, 1.0]])
}

/// One post-cut contradicting observation: the analytic "cut" removed all
/// material between z = 0.5 and z = 0.3 in this column, so a sensor above
/// now observes free space along the whole segment down to the new
/// surface. With carving on, the segment pushes the target voxel (well
/// inside the observed-free interior) toward `+trunc`.
fn cut_obs(stamp: Timestamp) -> GeometryObs {
    #[allow(clippy::cast_possible_truncation)]
    let (x, y) = (TARGET[0] as f32, TARGET[1] as f32);
    let seg = RaySegment::new([x, y, 1.0], [x, y, 0.3]).expect("finite");
    rays_obs(stamp, vec![seg])
}

/// The target voxel's stored state.
fn target_voxel(map: &Map) -> Voxel {
    #[allow(clippy::cast_possible_truncation)]
    let (id, vi) = map
        .locate([TARGET[0] as f32, TARGET[1] as f32, TARGET[2] as f32])
        .expect("in lattice");
    map.block(id).expect("allocated").voxel(vi)
}

/// Builds the established surface: repeated identical surface
/// observations until the target voxel's weight saturates at `w_max`.
/// Stamps advance 1 ms per observation from `t0`; returns the stamp after
/// the last build observation.
fn build_surface(map: &mut Map, cpu: &mut CpuIntegrator, t0: Timestamp) -> Timestamp {
    let w_max = cpu.params().w_max;
    let per_obs = cpu.params().w_provider;
    let n = usize::from(w_max.div_ceil(per_obs)) + 2;
    let mut t = t0;
    for _ in 0..n {
        cpu.integrate(map, &surface_obs(t)).expect("supported");
        t = t + Duration::from_millis(1);
    }
    let v = target_voxel(map);
    assert_eq!(v.sdf, TARGET_SDF_ESTABLISHED, "established surface sdf");
    assert_eq!(v.weight, w_max, "established surface at saturation");
    t
}

/// Streams fresh (never stale) contradicting observations until the
/// target voxel reads clearly free; returns the measured count.
fn observations_to_forget_fresh(cpu: &mut CpuIntegrator) -> usize {
    let mut map = test_map();
    let mut t = build_surface(&mut map, cpu, Timestamp::from_nanos(10_000_000_000));
    for count in 1..=MAX_CUT_OBS {
        cpu.integrate(&mut map, &cut_obs(t)).expect("supported");
        t = t + Duration::from_millis(10);
        if target_voxel(&map).sdf >= FORGOTTEN_SDF {
            return count;
        }
    }
    panic!("cut not forgotten within {MAX_CUT_OBS} observations");
}

// Core behavior: the cut-forgetting experiment and the three knob curves.

/// The baseline experiment: with a deployment-flavoured config (carving
/// on, contradiction decay λ = 0.5, W_max derived as 4 s · 16 Hz / 2 =
/// 32), a programmatic cut is forgotten within a **measured, committed**
/// number of observations — and the measurement is deterministic.
#[test]
fn cut_is_forgotten_within_a_measured_number_of_observations() {
    let cfg = FusionResponseConfig {
        lambda: 0.5,
        contradiction_w_min: 0,
        contradiction_weight_min: 8,
        carve: true,
        ..FusionResponseConfig::neutral()
    };
    let mut cpu = CpuIntegrator::from_config(&cfg, 1).expect("valid config");
    assert_eq!(cpu.params().w_max, 32, "W_max derived, not asserted");
    let n = observations_to_forget_fresh(&mut cpu);
    // Committed measurement (deterministic — integer arithmetic on
    // analytic evidence). λ = 0.5 collapses the stored weight in the
    // first two contradicting observations (32 → 16 → 9), after which the
    // freed voxel accumulates ordinary positive evidence to the
    // clearly-free threshold; W_max = 32 alone (λ = 1) takes ~27
    // observations on the same geometry (see the W_max curve).
    assert_eq!(n, 12, "measured observations-to-forget changed");
}

/// Knob curve 1 — `W_max` (derived from target_forget_seconds · obs_rate
/// / 2, never set directly): PREDICTION — more accumulated evidence takes
/// MORE observations to forget. λ and τ neutral so the knob is isolated.
#[test]
fn w_max_curve_more_accumulated_evidence_forgets_slower() {
    // Three derivations spanning 16, 32, 64 out of (target_s, rate_hz).
    let derivations = [(2.0, 16.0), (4.0, 16.0), (8.0, 16.0)];
    let mut counts = Vec::new();
    for (target_s, rate_hz) in derivations {
        let w_max = derive_w_max(target_s, rate_hz).expect("valid");
        let response = ResponseParams {
            carve: true,
            ..ResponseParams::NEUTRAL
        };
        let mut cpu = CpuIntegrator::with_response(
            IntegratorParams {
                w_max,
                w_provider: 1,
            },
            response,
        )
        .expect("valid");
        counts.push((w_max, observations_to_forget_fresh(&mut cpu)));
    }
    eprintln!("W_max curve (W_max, observations-to-forget): {counts:?}");
    assert_eq!(
        counts.iter().map(|&(w, _)| w).collect::<Vec<_>>(),
        vec![16, 32, 64],
        "the derivation must produce the intended W_max triple"
    );
    for pair in counts.windows(2) {
        assert!(
            pair[0].1 < pair[1].1,
            "PREDICTED direction violated: W_max {} forgot in {} obs, W_max {} in {} \
             (larger W_max must take strictly more observations)",
            pair[0].0,
            pair[0].1,
            pair[1].0,
            pair[1].1
        );
    }
}

/// Knob curve 2 — contradiction decay `λ`: PREDICTION — smaller λ
/// collapses stored weight faster, so forgetting takes FEWER
/// observations; the count is strictly increasing in λ. W_max fixed at
/// 64, τ neutral.
#[test]
fn lambda_curve_stronger_decay_forgets_faster() {
    let lambdas = [0.35_f64, 0.6, 0.9];
    let mut counts = Vec::new();
    for lambda in lambdas {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let lambda_q16 = (lambda * f64::from(RESP_ONE)).round() as u32;
        let response = ResponseParams {
            lambda_q16,
            contradict_w_min: 0,
            contradict_weight_min: 8,
            carve: true,
            ..ResponseParams::NEUTRAL
        };
        let mut cpu = CpuIntegrator::with_response(
            IntegratorParams {
                w_max: 64,
                w_provider: 1,
            },
            response,
        )
        .expect("valid");
        counts.push((lambda, observations_to_forget_fresh(&mut cpu)));
    }
    eprintln!("λ curve (λ, observations-to-forget): {counts:?}");
    for pair in counts.windows(2) {
        assert!(
            pair[0].1 < pair[1].1,
            "PREDICTED direction violated: λ {} forgot in {} obs, λ {} in {} \
             (larger λ must take strictly more observations)",
            pair[0].0,
            pair[0].1,
            pair[1].0,
            pair[1].1
        );
    }
    // The λ → 1 limit is the neutral (W_max-only) behaviour — strictly
    // slower than every decayed run above.
    let response = ResponseParams {
        carve: true,
        ..ResponseParams::NEUTRAL
    };
    let mut neutral = CpuIntegrator::with_response(
        IntegratorParams {
            w_max: 64,
            w_provider: 1,
        },
        response,
    )
    .expect("valid");
    let neutral_count = observations_to_forget_fresh(&mut neutral);
    assert!(
        counts.last().expect("non-empty").1 < neutral_count,
        "λ = 1 (no decay) must be the slowest"
    );
}

/// Feed stale contradictory observations until the voxel reads free. A fresh
/// observation elsewhere in the block advances its timestamp while this
/// provider re-emits acquisition-time geometry; stale evidence is
/// weighted by `r = exp(−age/τ)`.
fn observations_to_forget_stale(cpu: &mut CpuIntegrator, age_behind: Duration) -> usize {
    let mut map = test_map();
    let mut t = build_surface(&mut map, cpu, Timestamp::from_nanos(10_000_000_000));
    // The clock advancer: an oriented point in the SAME block as the
    // target voxel but > trunc away from it (block edge is 0.2 m; the
    // point sits at the opposite corner), so it advances the block's
    // `last_update` without touching the target voxel.
    let advancer = || {
        points_obs(
            Timestamp::ORIGIN, // stamp replaced per call below
            vec![[0.1875, 0.1875, 0.4125]],
            vec![[0.0, 0.0, 1.0]],
        )
    };
    for count in 1..=MAX_CUT_OBS {
        t = t + Duration::from_millis(10);
        let mut fresh = advancer();
        fresh.stamp = t;
        cpu.integrate(&mut map, &fresh).expect("supported");
        let stale_stamp = t - age_behind;
        cpu.integrate(&mut map, &cut_obs(stale_stamp))
            .expect("supported");
        if target_voxel(&map).sdf >= FORGOTTEN_SDF {
            return count;
        }
    }
    panic!("stale cut stream never forgot the surface within {MAX_CUT_OBS} observations");
}

/// Knob curve 3 — recency `τ`: PREDICTION — with contradicting
/// observations arriving a fixed 250 ms behind the block state, larger τ
/// attenuates them less (r closer to 1), so forgetting takes FEWER
/// observations; the count is strictly decreasing in τ. λ neutral,
/// W_max fixed, `w_provider = 64` so the attenuated weights resolve.
#[test]
fn tau_curve_longer_memory_constant_forgets_faster_under_staleness() {
    let age = Duration::from_millis(250);
    let taus = [100_i64, 300, 1000];
    let mut counts = Vec::new();
    for tau_ms in taus {
        let response = ResponseParams {
            tau: Duration::from_millis(tau_ms),
            horizon: Duration::from_secs(10),
            carve: true,
            ..ResponseParams::NEUTRAL
        };
        let mut cpu = CpuIntegrator::with_response(
            IntegratorParams {
                w_max: 256,
                w_provider: 64,
            },
            response,
        )
        .expect("valid");
        counts.push((tau_ms, observations_to_forget_stale(&mut cpu, age)));
    }
    eprintln!("τ curve (τ ms, observations-to-forget): {counts:?}");
    for pair in counts.windows(2) {
        assert!(
            pair[0].1 > pair[1].1,
            "PREDICTED direction violated: τ {} ms forgot in {} obs, τ {} ms in {} \
             (larger τ must take strictly fewer observations under staleness)",
            pair[0].0,
            pair[0].1,
            pair[1].0,
            pair[1].1
        );
    }
}

// Horizon rejection (rejected AND counted) and in-horizon attenuation.

/// The exponent conversion rounds the exact half-LSB upward: 1 ns · 2¹⁶ /
/// 131072 ns = 0.5, so Q0.16 exponent `x = 1` and the committed exp(−x)
/// table returns 65535. Truncating the division would use x = 0 and return
/// RESP_ONE instead.
#[test]
fn recency_rounds_the_half_lsb_exponent_up() {
    assert_eq!(
        recency_q16(Duration::from_nanos(1), Duration::from_nanos(131_072)),
        65_535
    );
}

/// An observation whose age exceeds the horizon is rejected for the stale
/// block — counted, with the block's voxels untouched — while blocks it
/// freshly allocates still update (age 0 there).
#[test]
fn past_horizon_observation_is_rejected_and_counted() {
    let response = ResponseParams {
        tau: Duration::from_millis(500),
        horizon: Duration::from_secs(1),
        carve: true,
        ..ResponseParams::NEUTRAL
    };
    let mut cpu = CpuIntegrator::with_response(
        IntegratorParams {
            w_max: 64,
            w_provider: 1,
        },
        response,
    )
    .expect("valid");
    let mut map = test_map();
    let t_end = build_surface(&mut map, &mut cpu, Timestamp::from_nanos(10_000_000_000));
    let before = target_voxel(&map);

    // Stamped 2 s behind the target block's last_update: past the 1 s
    // horizon.
    let stale = cut_obs(t_end - Duration::from_secs(2));
    let stats = cpu.integrate(&mut map, &stale).expect("supported");
    // Two blocks carry a build-time `last_update` older than the horizon:
    // the target block (updated by the surface points) and its z-neighbour
    // (allocated by the surface marks at build time, never voxel-updated —
    // allocation records the allocating stamp).
    assert_eq!(
        stats.rejected_stale_blocks, 2,
        "exactly the two build-time blocks are past-horizon"
    );
    assert_eq!(
        target_voxel(&map),
        before,
        "a rejected observation must not touch the stale block's voxels"
    );
    // The same observation still carved the blocks it freshly allocated
    // along the segment (their age is 0 by allocation).
    assert!(stats.fused_updates > 0, "fresh blocks along the ray update");

    // Control: the same age inside a wider horizon is NOT rejected (τ
    // widened alongside so the attenuated w = 1 does not round to zero:
    // age/τ = 0.5 ⇒ w_eff = rnd(1 · 39750 / 65536) = 1).
    let mut cpu2 = CpuIntegrator::with_response(
        IntegratorParams {
            w_max: 64,
            w_provider: 1,
        },
        ResponseParams {
            tau: Duration::from_secs(4),
            horizon: Duration::from_secs(3),
            ..response
        },
    )
    .expect("valid");
    let mut map2 = test_map();
    let t_end2 = build_surface(&mut map2, &mut cpu2, Timestamp::from_nanos(10_000_000_000));
    let stats2 = cpu2
        .integrate(&mut map2, &cut_obs(t_end2 - Duration::from_secs(2)))
        .expect("supported");
    assert_eq!(stats2.rejected_stale_blocks, 0);
    assert_ne!(
        target_voxel(&map2),
        before,
        "inside the horizon the (attenuated) update applies"
    );
}

#[test]
fn observation_at_exact_horizon_is_accepted() {
    let response = ResponseParams {
        tau: Duration::from_secs(4),
        horizon: Duration::from_secs(1),
        carve: true,
        ..ResponseParams::NEUTRAL
    };
    let mut cpu = CpuIntegrator::with_response(
        IntegratorParams {
            w_max: 64,
            w_provider: 1,
        },
        response,
    )
    .expect("valid");
    let mut map = test_map();
    let t_end = build_surface(&mut map, &mut cpu, Timestamp::from_nanos(10_000_000_000));
    let before = target_voxel(&map);
    let stats = cpu
        // Build observations are stamped 1 ms before the returned `t_end`;
        // subtract 1001 ms to make the block age exactly the 1000 ms horizon.
        .integrate(&mut map, &cut_obs(t_end - Duration::from_millis(1001)))
        .expect("supported");
    assert_eq!(
        stats.rejected_stale_blocks, 0,
        "age equal to horizon remains accepted"
    );
    assert_ne!(
        target_voxel(&map),
        before,
        "accepted update changes target voxel"
    );
}

/// An in-horizon stale observation is attenuated by exactly
/// `w_eff = rnd(w_provider · r(age) / 65536)` with `r ∈ (0, 65536)` —
/// attenuation strictly inside (0, 1), applied, and matching the
/// documented integer arithmetic (independently recomputed constants).
#[test]
fn inside_horizon_observation_is_attenuated_strictly_between_zero_and_one() {
    let tau = Duration::from_millis(500);
    let age = Duration::from_millis(250);
    let w_provider: u16 = 64;
    let response = ResponseParams {
        tau,
        horizon: Duration::from_secs(1),
        carve: true,
        ..ResponseParams::NEUTRAL
    };
    let mut cpu = CpuIntegrator::with_response(
        IntegratorParams {
            w_max: 1000,
            w_provider,
        },
        response,
    )
    .expect("valid");
    let mut map = test_map();
    let t_end = build_surface(&mut map, &mut cpu, Timestamp::from_nanos(10_000_000_000));
    let before = target_voxel(&map);

    let stats = cpu
        .integrate(&mut map, &cut_obs(t_end - age))
        .expect("supported");
    assert_eq!(stats.rejected_stale_blocks, 0);
    let after = target_voxel(&map);

    // Hand-derived expectation: age/τ = 0.5 ⇒ exponent x = 32768 (bit 15
    // only) ⇒ r = table[15] = 39750; w_eff = rnd(64 · 39750 / 65536) =
    // rnd(38.8…) = 39.
    let r = recency_q16(age, tau);
    assert_eq!(r, 39750, "r(250 ms, τ = 500 ms) is the committed constant");
    assert!(0 < r && r < RESP_ONE, "attenuation strictly inside (0, 1)");
    let w_eff = attenuate_weight(w_provider, r);
    assert_eq!(w_eff, 39, "independently recomputed effective weight");
    assert!(0 < w_eff && w_eff < w_provider);
    // The stored weight sits at the W_max cap (1000), so the applied
    // weight is visible in the MEAN, hand-derived for both weights:
    //   w = 39 (attenuated): rnd((1000·(−4096) + 39·32767)/1039) = −2712
    //   w = 64 (unattenuated control):
    //                        rnd((1000·(−4096) + 64·32767)/1064) = −1879
    assert_eq!(before.weight, 1000, "established at the cap");
    assert_eq!(after.weight, 1000, "stays at the cap");
    assert_eq!(
        after.sdf, -2712,
        "the attenuated weight — not w_provider — reached the mean"
    );

    // Fresh control on an identical build: age 0 ⇒ r = 1 ⇒ w = 64.
    let mut cpu_fresh = CpuIntegrator::with_response(
        IntegratorParams {
            w_max: 1000,
            w_provider,
        },
        response,
    )
    .expect("valid");
    let mut map_fresh = test_map();
    let t2 = build_surface(
        &mut map_fresh,
        &mut cpu_fresh,
        Timestamp::from_nanos(10_000_000_000),
    );
    cpu_fresh
        .integrate(&mut map_fresh, &cut_obs(t2))
        .expect("supported");
    assert_eq!(
        target_voxel(&map_fresh).sdf,
        -1879,
        "unattenuated control must move further"
    );
}

/// A stale observation attenuated all the way to zero weight is skipped
/// and counted — never silently fused with w = 0.
#[test]
fn fully_faded_observation_is_skipped_and_counted() {
    let response = ResponseParams {
        tau: Duration::from_millis(10),
        horizon: Duration::from_secs(10), // inside horizon, but r → 0
        carve: true,
        ..ResponseParams::NEUTRAL
    };
    let mut cpu = CpuIntegrator::with_response(
        IntegratorParams {
            w_max: 64,
            w_provider: 1,
        },
        response,
    )
    .expect("valid");
    let mut map = test_map();
    let t_end = build_surface(&mut map, &mut cpu, Timestamp::from_nanos(10_000_000_000));
    let before = target_voxel(&map);
    // age = 1 s = 100 τ ⇒ r = 0 ⇒ w_eff = 0.
    let stats = cpu
        .integrate(&mut map, &cut_obs(t_end - Duration::from_secs(1)))
        .expect("supported");
    // Both build-time blocks (updated target block + allocated-only
    // neighbour) are ~100 τ stale: fully faded, skipped and counted.
    assert_eq!(stats.faded_out_blocks, 2);
    assert_eq!(stats.rejected_stale_blocks, 0);
    assert_eq!(target_voxel(&map), before);
}

// Carving discipline.

#[test]
fn full_ray_carving_frees_the_whole_segment() {
    let probe = [0.0125_f32, 0.0125, 0.7875]; // mid-ray, 0.4875 m from the far end
    let run = |carve: bool| {
        let response = ResponseParams {
            carve,
            ..ResponseParams::NEUTRAL
        };
        let mut cpu = CpuIntegrator::with_response(
            IntegratorParams {
                w_max: 64,
                w_provider: 1,
            },
            response,
        )
        .expect("valid");
        let mut map = test_map();
        cpu.integrate(&mut map, &cut_obs(Timestamp::from_nanos(1_000)))
            .expect("supported");
        let (id, vi) = map.locate(probe).expect("in lattice");
        map.block(id).map(|b| b.voxel(vi))
    };
    let carved = run(true).expect("carving allocates the sight-line");
    assert_eq!(
        (carved.sdf, carved.weight),
        (32767, 1),
        "mid-segment voxel pushed fully free (encode clamps d > trunc at +trunc)"
    );
    match run(false) {
        None => {}
        Some(v) => assert_eq!(
            v.weight, 0,
            "band-only mode must leave the mid-segment voxel untouched"
        ),
    }
}

/// With carving on, dense depth evidence pushes a voxel on the sight-line
/// (between sensor and measured surface, beyond the band) to +trunc; with
/// carving off it stays untouched. Single-pixel hand-built depth map.
#[test]
fn depth_carving_frees_the_observed_sight_line() {
    let source = SourceId::new(1);
    // Nadir camera at z = 2.0 over the surface z = 0.5: pixel depth 1.5.
    let rot = Rotation::from_axis_angle([1.0, 0.0, 0.0], core::f64::consts::PI).expect("unit");
    let view: Pose<Sensor, World> =
        Pose::from_parts(source, (), [0.0125, 0.0125, 2.0], rot).expect("finite pose");
    let intr = Intrinsics::new(
        1,
        1,
        PositiveFinite::new(1.0).expect("positive"),
        PositiveFinite::new(1.0).expect("positive"),
        0.5,
        0.5,
    )
    .expect("valid intrinsics");
    let ctx = truth_ctx(1, Timestamp::from_nanos(1_000));
    let sigma = SigmaModel::truth().expect("constants valid");
    let obs = GeometryObs {
        provider: ctx.provider,
        stamp: ctx.stamp,
        evidence: GeometryEvidence::DepthMap {
            depth: Buf::from_vec(vec![1.5_f32]),
            intrinsics: intr,
            view,
            uncertainty: auga_core::DepthUncertainty {
                range_std_dev: Buf::from_vec(vec![sigma.range_std_m]),
                view: ctx.frame,
            },
        },
        validity: ValidityMask::from_bools(&[true]),
    };
    // A voxel on the sight-line, 1 m above the surface: z_s = 0.5,
    // d = 1.5 − 0.5 = 1.0 ≫ trunc.
    let probe = [0.0125_f32, 0.0125, 1.4875];
    let run = |carve: bool| {
        let response = ResponseParams {
            carve,
            ..ResponseParams::NEUTRAL
        };
        let mut cpu = CpuIntegrator::with_response(
            IntegratorParams {
                w_max: 64,
                w_provider: 1,
            },
            response,
        )
        .expect("valid");
        let mut map = test_map();
        cpu.integrate(&mut map, &obs).expect("supported");
        let (id, vi) = map.locate(probe).expect("in lattice");
        map.block(id).map(|b| b.voxel(vi))
    };
    let carved = run(true).expect("carving allocates the sight-line");
    assert!(
        carved.weight > 0 && carved.sdf == 32767,
        "sight-line voxel pushed fully free, got {carved:?}"
    );
    match run(false) {
        None => {}
        Some(v) => assert_eq!(
            v.weight, 0,
            "without carving, the far free side stays untouched"
        ),
    }
    // Carving must never touch the occluded side: below the surface by
    // more than the band.
    let deep = [0.0125_f32, 0.0125, 0.2875]; // d = 1.5 − 1.7125 < −trunc
    let response = ResponseParams {
        carve: true,
        ..ResponseParams::NEUTRAL
    };
    let mut cpu = CpuIntegrator::with_response(
        IntegratorParams {
            w_max: 64,
            w_provider: 1,
        },
        response,
    )
    .expect("valid");
    let mut map = test_map();
    cpu.integrate(&mut map, &obs).expect("supported");
    let (id, vi) = map.locate(deep).expect("in lattice");
    if let Some(b) = map.block(id) {
        assert_eq!(b.voxel(vi).weight, 0, "occluded side always untouched");
    }
}

/// A carving integrator with unit provider weight.
fn carving_cpu() -> CpuIntegrator {
    CpuIntegrator::with_response(
        IntegratorParams {
            w_max: 64,
            w_provider: 1,
        },
        ResponseParams {
            carve: true,
            ..ResponseParams::NEUTRAL
        },
    )
    .expect("valid")
}

/// A long off-axis sight-line is carved, not rejected as degenerate. The
/// single pixel looks along the (1, 1, 1) diagonal from the origin with
/// depth 1.5 m, so the apex-to-band slab's AABB spans 13 × 13 × 9 = 1521
/// blocks (0.2 m edge): under the per-axis span bound, beyond 1024 blocks
/// in total. Wide-angle depth cameras carve such slabs at every off-centre
/// pixel.
#[test]
fn depth_carving_keeps_long_off_axis_sight_lines() {
    let source = SourceId::new(1);
    let view: Pose<Sensor, World> =
        Pose::from_parts(source, (), [0.0, 0.0, 0.0], Rotation::identity()).expect("finite pose");
    // Pixel 0 spans x/z, y/z ∈ [0.5, 1.5]; its centre ray is (1, 1, 1).
    let intr = Intrinsics::new(
        1,
        1,
        PositiveFinite::new(1.0).expect("positive"),
        PositiveFinite::new(1.0).expect("positive"),
        -0.5,
        -0.5,
    )
    .expect("valid intrinsics");
    let ctx = truth_ctx(1, Timestamp::from_nanos(1_000));
    let sigma = SigmaModel::truth().expect("constants valid");
    let obs = GeometryObs {
        provider: ctx.provider,
        stamp: ctx.stamp,
        evidence: GeometryEvidence::DepthMap {
            depth: Buf::from_vec(vec![1.5_f32]),
            intrinsics: intr,
            view,
            uncertainty: auga_core::DepthUncertainty {
                range_std_dev: Buf::from_vec(vec![sigma.range_std_m]),
                view: ctx.frame,
            },
        },
        validity: ValidityMask::from_bools(&[true]),
    };
    let mut cpu = carving_cpu();
    let mut map = test_map();
    let stats = cpu.integrate(&mut map, &obs).expect("supported");
    assert_eq!(
        stats.skipped_degenerate, 0,
        "the sight-line slab is legitimate"
    );
    // Marked piecewise along the sight-line, not as the whole AABB.
    assert!(
        map.len() < 1024,
        "{} blocks allocated for one thin sight-line",
        map.len()
    );
    // A voxel centre on the centre ray, 0.7375 m in front of the surface.
    let probe = [0.7625_f32, 0.7625, 0.7625];
    let (id, vi) = map.locate(probe).expect("in lattice");
    let carved = map
        .block(id)
        .map(|b| b.voxel(vi))
        .expect("carving allocates the sight-line");
    assert!(
        carved.weight > 0 && carved.sdf == 32767,
        "sight-line voxel pushed fully free, got {carved:?}"
    );
}

/// A long diagonal free-space ray is carved along its whole length. Its
/// half-voxel-inflated AABB spans 13 blocks per axis (0 ..= 12), 2197 in
/// total.
#[test]
fn full_ray_carving_keeps_long_diagonal_rays() {
    let seg = RaySegment::new([0.0125, 0.0125, 0.0125], [2.5125, 2.5125, 2.5125]).expect("finite");
    let mut cpu = carving_cpu();
    let mut map = test_map();
    let stats = cpu
        .integrate(&mut map, &rays_obs(Timestamp::from_nanos(1_000), vec![seg]))
        .expect("supported");
    assert_eq!(stats.skipped_degenerate, 0, "the carved ray is legitimate");
    // Marked piecewise along the ray, not as the whole 13³-block AABB.
    assert!(
        map.len() < 1024,
        "{} blocks allocated for one thin ray",
        map.len()
    );
    let probe = [1.2625_f32, 1.2625, 1.2625]; // mid-ray voxel centre
    let (id, vi) = map.locate(probe).expect("in lattice");
    let carved = map
        .block(id)
        .map(|b| b.voxel(vi))
        .expect("carving allocates the ray");
    assert_eq!(
        (carved.sdf, carved.weight),
        (32767, 1),
        "mid-ray voxel pushed fully free"
    );
}

/// Far from the origin an `f32` voxel centre can round into another voxel,
/// so an update could classify one voxel by another's position. With 1 m
/// voxels a ray along `y` at `x = 2²⁹` sits beyond the mark lattice (2¹⁹
/// blocks, 2²² voxels per axis): rejected and counted, the map untouched.
/// Before the lattice bound it was accepted and its update visited voxels
/// whose centres had rounded onto the ray from up to 12 m away.
#[test]
fn carving_beyond_the_mark_lattice_is_rejected() {
    let mut map = Map::new(MapParams {
        voxel_size: 1.0,
        truncation_voxels: 1.0,
        block_capacity: 64,
        bounds: None,
    })
    .expect("valid params");
    let seg =
        RaySegment::new([536_870_912.0, 0.5, 0.5], [536_870_912.0, 1.5, 0.5]).expect("finite");
    let stats = carving_cpu()
        .integrate(&mut map, &rays_obs(Timestamp::from_nanos(1_000), vec![seg]))
        .expect("supported");
    assert_eq!(stats.skipped_degenerate, 1, "beyond the mark lattice");
    assert!(map.is_empty(), "a rejected element marks nothing");
}

/// Just inside the mark lattice the same ray is carved: `x = 2²² − 15.5`
/// is voxel `2²² − 16`'s centre, in block `2¹⁹ − 2`.
#[test]
fn carving_just_inside_the_mark_lattice_is_kept() {
    let mut map = Map::new(MapParams {
        voxel_size: 1.0,
        truncation_voxels: 1.0,
        block_capacity: 64,
        bounds: None,
    })
    .expect("valid params");
    let x = 4_194_288.5_f32;
    let seg = RaySegment::new([x, 0.5, 0.5], [x, 8.5, 0.5]).expect("finite");
    let stats = carving_cpu()
        .integrate(&mut map, &rays_obs(Timestamp::from_nanos(1_000), vec![seg]))
        .expect("supported");
    assert_eq!(stats.skipped_degenerate, 0, "inside the mark lattice");
    let (id, vi) = map.locate([x, 3.5, 0.5]).expect("in lattice");
    let carved = map
        .block(id)
        .map(|b| b.voxel(vi))
        .expect("carving allocates the ray");
    assert!(
        carved.weight > 0 && carved.sdf > 0,
        "mid-ray voxel pushed free: {carved:?}"
    );
}

// The neutral-equivalence proof (GPU-compatibility argument).

fn baseline_stream(stamps: [i64; 5]) -> Vec<GeometryObs> {
    let scene = InclinedPlane::new(0.08, -0.05, 0.25).expect("non-vacuous plane");
    let source = SourceId::new(1);
    let intr = Intrinsics::new(
        16,
        16,
        PositiveFinite::new(16.0).expect("positive"),
        PositiveFinite::new(16.0).expect("positive"),
        8.0,
        8.0,
    )
    .expect("valid intrinsics");
    let region = SampleRegion::new(-0.4, 0.9, -0.8, 0.4).expect("valid region");
    let seed_pts = seed_for(&[7; 32], "fusion/test/points");
    let seed_rays = seed_for(&[7; 32], "fusion/test/rays");
    let rot = Rotation::from_axis_angle([1.0, 0.0, 0.0], core::f64::consts::PI).expect("unit");

    let mut obs = Vec::new();
    for (i, cam) in [[0.35, -0.2, 2.0], [0.15, -0.35, 1.8], [0.55, -0.05, 2.2]]
        .into_iter()
        .enumerate()
    {
        let ctx = truth_ctx(1, Timestamp::from_nanos(stamps[i]));
        let view = Pose::from_parts(source, (), cam, rot).expect("finite pose");
        obs.push(generate::depth_map(&scene, &ctx, &intr, &view, 10.0).expect("valid render"));
    }
    let ctx = truth_ctx(2, Timestamp::from_nanos(stamps[3]));
    obs.push(generate::oriented_points(&scene, &ctx, &region, 64, seed_pts).expect("valid"));
    let ctx = truth_ctx(4, Timestamp::from_nanos(stamps[4]));
    obs.push(
        generate::free_space_rays(&scene, &ctx, [0.3, -0.2, 2.5], &region, 32, seed_rays)
            .expect("free viewpoint"),
    );
    obs
}

/// They must produce identical state hashes and
/// zero response interventions. The fixed-point law is independently pinned
/// by the hand-computed tests in `tests/cpu.rs`.
#[test]
fn neutral_config_reproduces_baseline_bit_exactly() {
    let stamps = [1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000];
    let run = |mut cpu: CpuIntegrator| {
        let mut map = test_map();
        let mut totals = (0_usize, 0_usize);
        for o in baseline_stream(stamps) {
            let s = cpu.integrate(&mut map, &o).expect("supported");
            totals.0 += s.rejected_stale_blocks;
            totals.1 += s.faded_out_blocks;
        }
        (map.state_hash(), totals)
    };

    let params = IntegratorParams {
        w_max: 32,
        w_provider: 1,
    };
    let (h_new, t_new) = run(CpuIntegrator::new(params).expect("valid"));
    let (h_resp, t_resp) =
        run(CpuIntegrator::with_response(params, ResponseParams::NEUTRAL).expect("valid"));
    let from_cfg =
        CpuIntegrator::from_config(&FusionResponseConfig::neutral(), 1).expect("valid config");
    assert_eq!(
        from_cfg.params().w_max,
        32,
        "W_max must come from the derivation (4 s · 16 Hz / 2), not a constant"
    );
    let (h_cfg, t_cfg) = run(from_cfg);

    assert_eq!(h_new, h_resp, "explicit neutral triad differs");
    assert_eq!(h_new, h_cfg, "neutral config differs");
    assert_eq!(t_new, (0, 0));
    assert_eq!(t_resp, (0, 0));
    assert_eq!(t_cfg, (0, 0), "neutral must never reject or fade");
    assert_ne!(
        h_new,
        test_map().state_hash(),
        "the runs must actually have fused something"
    );
}

/// The same geometry with monotone vs badly out-of-order (stale)
/// stamps hashes identically, with nothing rejected or faded.
#[test]
fn neutral_config_is_stamp_invariant_even_for_stale_streams() {
    let run = |stamps: [i64; 5]| {
        let mut cpu =
            CpuIntegrator::from_config(&FusionResponseConfig::neutral(), 1).expect("valid config");
        let mut map = test_map();
        let mut interventions = 0;
        for o in baseline_stream(stamps) {
            let s = cpu.integrate(&mut map, &o).expect("supported");
            interventions += s.rejected_stale_blocks + s.faded_out_blocks;
        }
        (map.state_hash(), interventions)
    };
    let (monotone, i_mono) = run([1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000]);
    // Each observation up to an hour older than the map state it touches.
    let (stale, i_stale) = run([
        3_600_000_000_000,
        1_000_000,
        3_500_000_000_000,
        2_000_000,
        3_400_000_000_000,
    ]);
    assert_eq!(monotone, stale, "neutral voxel state must ignore stamps");
    assert_eq!((i_mono, i_stale), (0, 0));
}

/// An active (non-neutral) recency config genuinely changes behaviour on
/// the stale stream — the control proving the neutral test above is not
/// vacuous.
#[test]
fn active_recency_config_diverges_on_the_stale_stream_control() {
    let stamps = [
        3_600_000_000_000,
        1_000_000,
        3_500_000_000_000,
        2_000_000,
        3_400_000_000_000,
    ];
    let run = |response: ResponseParams| {
        let mut cpu = CpuIntegrator::with_response(
            IntegratorParams {
                w_max: 32,
                w_provider: 1,
            },
            response,
        )
        .expect("valid");
        let mut map = test_map();
        let mut interventions = 0;
        for o in baseline_stream(stamps) {
            let s = cpu.integrate(&mut map, &o).expect("supported");
            interventions += s.rejected_stale_blocks + s.faded_out_blocks;
        }
        (map.state_hash(), interventions)
    };
    let (h_neutral, _) = run(ResponseParams::NEUTRAL);
    let (h_active, interventions) = run(ResponseParams {
        tau: Duration::from_millis(500),
        horizon: Duration::from_secs(600),
        ..ResponseParams::NEUTRAL
    });
    assert_ne!(h_neutral, h_active, "active recency must change the state");
    assert!(
        interventions > 0,
        "active recency settings must reject or fade stale blocks"
    );
}

// Wiring: derivation reaches the integrator; invalid configs are refused.

#[test]
fn from_config_wires_the_derivation_and_validates() {
    let cfg = FusionResponseConfig {
        target_forget_seconds: 2.0,
        obs_rate_hz: 45.0,
        ..FusionResponseConfig::neutral()
    };
    let cpu = CpuIntegrator::from_config(&cfg, 3).expect("valid");
    assert_eq!(cpu.params().w_max, 45, "2 s · 45 Hz / 2 = 45");
    assert_eq!(cpu.params().w_provider, 3);

    let bad = FusionResponseConfig {
        lambda: 2.0,
        ..FusionResponseConfig::neutral()
    };
    assert!(CpuIntegrator::from_config(&bad, 1).is_err());
    assert!(CpuIntegrator::from_config(&FusionResponseConfig::neutral(), 0).is_err());
}

/// TRUNC is genuinely the test lattice's truncation distance (guards the
/// hand-derived geometry above against a fixture drift).
#[test]
fn fixture_constants_match_the_map() {
    let map = test_map();
    // f32 storage of 0.1 m: exact only to f32 resolution.
    assert!((f64::from(map.truncation_distance()) - TRUNC).abs() < 1e-7);
    let v = target_voxel_id_sanity(&map);
    assert!(v, "target voxel centre must be exactly on the lattice");
}

fn target_voxel_id_sanity(map: &Map) -> bool {
    #[allow(clippy::cast_possible_truncation)]
    let (id, vi) = map
        .locate([TARGET[0] as f32, TARGET[1] as f32, TARGET[2] as f32])
        .expect("in lattice");
    let c = auga_core::map::voxel_center(id, vi, map.voxel_size());
    (f64::from(c[0]) - TARGET[0]).abs() < 1e-6
        && (f64::from(c[1]) - TARGET[1]).abs() < 1e-6
        && (f64::from(c[2]) - TARGET[2]).abs() < 1e-6
}
