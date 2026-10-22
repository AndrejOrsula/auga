use auga_bench::analytic::{
    AnalyticScene, EvidenceCtx, InclinedPlane, SampleRegion, SigmaModel, generate,
};
use auga_core::map::{
    Aabb, Map, MapParams, VOXELS_PER_BLOCK, Voxel, VoxelIndex, sdf_from_fixed, sdf_to_fixed,
};
use auga_core::{
    Buf, FrameInstance, FrameRef, GeometryEvidence, GeometryObs, Intrinsics, NormalUncertainty,
    Pose, PositiveFinite, ProviderId, RaySegment, RayUncertainty, Rotation, Sensor, SourceId,
    Timestamp, ValidityMask, World, seed_for,
};
use auga_fusion::cpu::{
    CpuIntegrator, IntegrateError, IntegrateStats, IntegratorParams, M2_FIXED_ONE, fuse_voxel,
    fuse_voxel_response, source_bit,
};
use auga_fusion::gpu::{parity_m2_tol_lsb, parity_sdf_tol_lsb};
use auga_fusion::response::{RESP_ONE, ResponseParams};
use std::collections::BTreeMap;

/// The shared test lattice: 25 mm voxels, truncation 4 voxels = 0.1 m.
fn test_map(block_capacity: usize) -> Map {
    Map::new(MapParams {
        voxel_size: 0.025,
        truncation_voxels: 4.0,
        block_capacity,
        bounds: None,
    })
    .expect("valid params")
}

fn integrator(w_max: u16, w_provider: u16) -> CpuIntegrator {
    CpuIntegrator::new(IntegratorParams { w_max, w_provider }).expect("valid params")
}

/// A nadir (straight-down) camera pose: the optical frame's `+z` (forward)
/// maps to world `−z`, `+x` stays world `+x`, `+y` maps to world `−y`
/// (rotation by π about the x axis).
fn nadir_view(source: SourceId, position: [f64; 3]) -> Pose<Sensor, World> {
    let rot = Rotation::from_axis_angle([1.0, 0.0, 0.0], core::f64::consts::PI).expect("unit axis");
    Pose::from_parts(source, (), position, rot).expect("finite pose")
}

fn truth_ctx(provider: u32, stamp_nanos: i64) -> EvidenceCtx {
    let sigma = SigmaModel::truth().expect("constants valid");
    EvidenceCtx {
        provider: ProviderId::new(provider),
        stamp: Timestamp::from_nanos(stamp_nanos),
        frame: sigma.frame_uncertainty().expect("diagonal covariance"),
        sigma,
    }
}

/// A hand-built `FreeSpaceRays` observation in the `World` frame.
fn rays_obs(provider: u32, stamp_nanos: i64, rays: Vec<RaySegment>) -> GeometryObs {
    let ctx = truth_ctx(provider, stamp_nanos);
    let n = rays.len();
    GeometryObs {
        provider: ctx.provider,
        stamp: ctx.stamp,
        evidence: GeometryEvidence::FreeSpaceRays {
            rays: Buf::from_vec(rays),
            frame: FrameRef {
                instance: FrameInstance::World,
            },
            uncertainty: RayUncertainty {
                confidence: Buf::from_vec(vec![ctx.sigma.ray_confidence; n]),
                frame: ctx.frame,
            },
        },
        validity: ValidityMask::from_bools(&vec![true; n]),
    }
}

/// A hand-built `OrientedSurfacePoints` observation in the `World` frame.
fn points_obs(
    provider: u32,
    stamp_nanos: i64,
    xyz: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
) -> GeometryObs {
    let ctx = truth_ctx(provider, stamp_nanos);
    let n = xyz.len();
    GeometryObs {
        provider: ctx.provider,
        stamp: ctx.stamp,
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

// Fixed-point update: the hand-computed bit-exact fixed-point update.

/// Every expected value below is DERIVED BY HAND in this comment — none is
/// computed by the code under test.
///
/// Setup: truncation = 0.1 m, `w_max = 64`, empty voxel, provider bit for
/// id 3 = `0b1000`.
///
/// Encode facts: the f32 values
/// 0.05, 0.025 and 0.1 share the mantissa-ratio property (0.05 = 0.1/2 and
/// 0.025 = 0.1/4 exactly in binary — same mantissa, shifted exponent), so
/// the f64 divisions are EXACT:
///   q(0.05) = round( 0.5 · 32767) = round( 16383.5 ) = +16384
///                                       (ties away from zero)
///   q(−0.025)= round(−0.25 · 32767) = round(−8191.75) = −8192
///   q(0.1) = round( 1.0 · 32767) = +32767
///
/// Update 1 — d = 0.05 m, w = 1, on the empty voxel (0, 0, 0, 0):
///   mean : (0·0 + 1·16384) / (0 + 1) = 16384        → sdf  = 16384
///   W    : min(0 + 1, 64)                           → W    = 1
///   m2   : r0 = 16384 − 0 = 16384; r1 = 16384 − 16384 = 0
///          inc = rnd(1·16384·0·256 / 32767²) = 0    → m2   = 0
///   src  : 0 | 0b1000                               → 0b1000
///
/// Update 2 — d = −0.025 m, w = 1:
///   mean : (1·16384 + 1·(−8192)) / 2 = 8192/2 = 4096 exactly
///                                                   → sdf  = 4096
///   W    : min(1 + 1, 64)                           → W    = 2
///   m2   : r0 = −8192 − 16384 = −24576
///          r1 = −8192 − 4096  = −12288
///          num = 1 · (−24576)·(−12288) · 256
///              = 301 989 888 · 256 = 77 309 411 328
///          den = 32767² = 1 073 676 289
///          77 309 411 328 / 1 073 676 289 = 72 rem 4 718 520
///          (72 · 1 073 676 289 = 77 304 692 808); the remainder is
///          below den/2 = 536 838 144.5, so rnd → 72
///                                                   → m2   = 72
///          [sanity: (−0.75)·(−0.375)·256 = 72.0 in exact real
///           arithmetic — the fixed-point path lands on the same value]
///
/// Update 3 — d = 0.1 m (the band edge), w = 3 (exercises w > 1 and a
/// non-trivial rounding):
///   mean : (2·4096 + 3·32767) / (2 + 3) = (8192 + 98301)/5
///        = 106493/5 = 21298.6 → rnd (0.6 above half) → sdf  = 21299
///   W    : min(2 + 3, 64)                            → W    = 5
///   m2   : r0 = 32767 − 4096  = 28671
///          r1 = 32767 − 21299 = 11468
///          num = 3 · 28671 · 11468 · 256
///              = 3 · 328 799 028 · 256 = 252 517 653 504
///          252 517 653 504 / 1 073 676 289 = 235 rem 203 725 589
///          (235 · 1 073 676 289 = 252 313 927 915); remainder below
///          den/2, rnd → 235
///          m2 = 72 + 235                             → m2   = 307
#[test]
fn hand_computed_update_matches_to_the_last_bit() {
    let trunc = 0.1_f32;
    let bit = source_bit(ProviderId::new(3)).expect("id 3 is representable");
    assert_eq!(bit, 0b1000);

    // Pin the three encodes the derivation relies on.
    assert_eq!(sdf_to_fixed(0.05, trunc), Some(16384));
    assert_eq!(sdf_to_fixed(-0.025, trunc), Some(-8192));
    assert_eq!(sdf_to_fixed(0.1, trunc), Some(32767));

    let v0 = Voxel::default();
    let v1 = fuse_voxel(v0, 16384, 1, 64, bit);
    assert_eq!(
        (v1.sdf, v1.weight, v1.m2, v1.sources),
        (16384, 1, 0, 0b1000),
        "update 1 diverges from the hand derivation"
    );

    let v2 = fuse_voxel(v1, -8192, 1, 64, bit);
    assert_eq!(
        (v2.sdf, v2.weight, v2.m2, v2.sources),
        (4096, 2, 72, 0b1000),
        "update 2 diverges from the hand derivation"
    );

    let v3 = fuse_voxel(v2, 32767, 3, 64, bit);
    assert_eq!(
        (v3.sdf, v3.weight, v3.m2, v3.sources),
        (21299, 5, 307, 0b1000),
        "update 3 diverges from the hand derivation"
    );

    assert_eq!(v3.rgb, [0, 0, 0]);
}

/// The documented tie rule (round half away from zero) at the mean step,
/// both signs, on raw lattice values.
#[test]
fn mean_rounding_ties_away_from_zero() {
    // (1·1 + 1·2)/2 = 1.5 → 2
    let pos = fuse_voxel(
        Voxel {
            sdf: 1,
            weight: 1,
            ..Voxel::default()
        },
        2,
        1,
        64,
        0b1,
    );
    assert_eq!(pos.sdf, 2);
    // (1·(−1) + 1·(−2))/2 = −1.5 → −2
    let neg = fuse_voxel(
        Voxel {
            sdf: -1,
            weight: 1,
            ..Voxel::default()
        },
        -2,
        1,
        64,
        0b1,
    );
    assert_eq!(neg.sdf, -2);
}

// Weighted variance: weighted Welford vs an independent two-pass variance.

/// Feeds a fixed sequence of unit-weight distances through `fuse_voxel`
/// and compares the accumulated m2 against a naive TWO-PASS sum of
/// squared deviations computed here in the test — an independent
/// computation sharing no code with the integrator.
///
/// Inputs to the two-pass reference are the QUANTISED normalised values
/// `d̂ᵢ = q(dᵢ)/32767`: the encode step is pinned separately (the
/// bit-exact test above and `sdf_to_fixed`'s own doctests), so this test
/// isolates the Welford recurrence itself.
///
/// Tolerance derivation (the documented fixed-point quantisation bounds):
/// with exact arithmetic, sequential Welford over n unit-weight samples
/// is IDENTICAL to the two-pass sum Σ(d̂ᵢ − mean)². The fixed-point path
/// deviates only by
///   (a) m2 increment rounding: ≤ 0.5 lsb = 0.5/256 band² per step;
///   (b) the stored running mean is rounded to the 1/32767 lattice each
///       step (≤ 0.5 lsb); it enters each increment through two residuals
///       of magnitude ≤ 2, and the per-step mean perturbations can
///       accumulate across steps, so the m2 effect is bounded by
///       n · (2·2·(n·0.5/32767)) = 2n²/32767.
/// Total: n·0.5/256 + 2n²/32767; for n = 12 that is 0.0234 + 0.0088 ≈
/// 0.033 band². The asserted bound 0.05 band² adds slack for the (tiny)
/// f64 rounding in the reference itself; the signal (M2 ≈ 2 band²) is
/// ~60× larger, so the check is far from vacuous.
#[test]
fn welford_m2_matches_independent_two_pass_variance() {
    let trunc = 0.1_f32;
    let d_metres: [f32; 12] = [
        0.05, -0.025, 0.03, 0.01, -0.04, 0.075, 0.0, -0.06, 0.02, 0.09, -0.01, 0.045,
    ];
    let n = d_metres.len();

    // Fixed-point sequential path (the code under test).
    let mut v = Voxel::default();
    let mut quantised = Vec::with_capacity(n);
    for &d in &d_metres {
        let q = sdf_to_fixed(d, trunc).expect("finite in-band input");
        quantised.push(f64::from(q) / 32767.0);
        v = fuse_voxel(v, q, 1, 64, 0b1);
    }
    assert_eq!(v.weight, n as u16);

    // Independent two-pass reference (naive, exact-ish f64).
    let mean: f64 = quantised.iter().sum::<f64>() / n as f64;
    let m2_two_pass: f64 = quantised.iter().map(|d| (d - mean) * (d - mean)).sum();

    let m2_fixed = f64::from(v.m2) / f64::from(M2_FIXED_ONE);
    let err = (m2_fixed - m2_two_pass).abs();
    assert!(
        err <= 0.05,
        "welford m2 {m2_fixed} vs two-pass {m2_two_pass}: err {err} exceeds the \
         documented quantisation bound"
    );
    // The stored mean tracks the two-pass mean within the same bounds.
    let mean_fixed = f64::from(v.sdf) / 32767.0;
    assert!(
        (mean_fixed - mean).abs() <= n as f64 * 0.5 / 32767.0 + 1e-9,
        "stored mean {mean_fixed} vs two-pass mean {mean}"
    );
    // Non-vacuity: the sequence genuinely has spread.
    assert!(m2_two_pass > 1.0, "test inputs must carry real variance");
}

// Saturation edges.

#[test]
fn saturation_edges_are_explicit() {
    // W caps at w_max and stays there; the mean still moves.

    let at_cap = Voxel {
        sdf: 0,
        weight: 64,
        ..Voxel::default()
    };
    let v = fuse_voxel(at_cap, 32767, 1, 64, 0b1);
    assert_eq!(v.weight, 64, "W' = min(W + w, W_max)");
    assert_eq!(v.sdf, 504, "mean uses W + w = 65: rnd(32767/65) = 504");

    // m2 saturates at u16::MAX instead of wrapping.
    let near_ceiling = Voxel {
        sdf: -32767,
        weight: 1,
        m2: 65530,
        ..Voxel::default()
    };
    // r0 = 65534, mean = 0 exactly, r1 = 32767:
    // inc = rnd(65534·32767·256/32767²) = rnd(65534·256/32767) = 512.
    let v = fuse_voxel(near_ceiling, 32767, 1, 64, 0b1);
    assert_eq!(v.sdf, 0);
    assert_eq!(v.m2, u16::MAX, "m2 clamps at the Q8.8 ceiling");

    // m2 already at the ceiling stays there.
    let ceiling = Voxel {
        sdf: 32767,
        weight: 64,
        m2: u16::MAX,
        ..Voxel::default()
    };
    let v = fuse_voxel(ceiling, -32767, 64, 64, 0b1);
    assert_eq!(v.m2, u16::MAX);

    // Extreme weights: u16::MAX everywhere, no wrap anywhere.
    let heavy = Voxel {
        sdf: -32767,
        weight: u16::MAX,
        m2: 0,
        ..Voxel::default()
    };
    let v = fuse_voxel(heavy, 32767, u16::MAX, u16::MAX, 0b1);
    assert_eq!(v.weight, u16::MAX);
    assert_eq!(v.sdf, 0, "(W·(−32767) + w·32767)/(W + w) = 0 for W = w");

    // m2 never decreases (the increment is mathematically non-negative).
    let mut v = Voxel::default();
    let mut prev_m2 = 0_u16;
    for q in [32767_i16, -32767, 16384, -8192, 0, 32767, -32767] {
        v = fuse_voxel(v, q, 3, 64, 0b1);
        assert!(v.m2 >= prev_m2, "m2 must be monotone non-decreasing");
        prev_m2 = v.m2;
    }
}

// Determinism: identical runs, scrambled-where-legal input order.

/// The full pipeline twice from scratch — depth maps, oriented points and
/// free-space rays over an analytic scene — must produce bit-identical
/// map-state hashes.
#[test]
fn two_identical_runs_hash_identically() {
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

    let observations = || {
        let mut obs = Vec::new();
        for (i, cam) in [[0.35, -0.2, 2.0], [0.15, -0.35, 1.8], [0.55, -0.05, 2.2]]
            .into_iter()
            .enumerate()
        {
            let ctx = truth_ctx(1, 1_000_000 * (i as i64 + 1));
            let view = nadir_view(source, cam);
            obs.push(generate::depth_map(&scene, &ctx, &intr, &view, 10.0).expect("valid render"));
        }
        let ctx = truth_ctx(2, 4_000_000);
        obs.push(generate::oriented_points(&scene, &ctx, &region, 64, seed_pts).expect("valid"));
        let ctx = truth_ctx(4, 5_000_000);
        obs.push(
            generate::free_space_rays(&scene, &ctx, [0.3, -0.2, 2.5], &region, 32, seed_rays)
                .expect("free viewpoint"),
        );
        obs
    };

    let run = || {
        let mut map = test_map(8192);
        let mut cpu = integrator(64, 1);
        for o in observations() {
            cpu.integrate(&mut map, &o).expect("all evidence supported");
        }
        map.state_hash()
    };
    let a = run();
    let b = run();
    assert_eq!(a, b, "two identical runs must hash identically");
    assert_ne!(
        a,
        test_map(8192).state_hash(),
        "the runs must actually have fused something"
    );
}

/// Where element order is provably irrelevant — oriented points whose
/// influence balls are pairwise disjoint — scrambling the buffer order
/// must not change the state hash.
#[test]
fn disjoint_points_scrambled_order_hashes_identically() {
    // Pairwise distances ≥ 1 m ≫ 2·trunc = 0.2 m: no voxel lies in two
    // influence balls, so per-voxel update order cannot differ.
    let p1 = [0.0125_f32, 0.0125, 0.2];
    let p2 = [1.0125_f32, 0.0125, 0.24];
    let p3 = [0.0125_f32, 1.0125, 0.28];
    let up = [0.0_f32, 0.0, 1.0];

    let run = |xyz: Vec<[f32; 3]>| {
        let mut map = test_map(512);
        let mut cpu = integrator(64, 1);
        let n = xyz.len();
        let obs = points_obs(2, 7_000, xyz, vec![up; n]);
        cpu.integrate(&mut map, &obs).expect("supported evidence");
        map.state_hash()
    };
    assert_eq!(
        run(vec![p1, p2, p3]),
        run(vec![p3, p1, p2]),
        "disjoint-ball point order is not allowed to reach the state"
    );
}

/// A +Z free-side normal gives positive signed distance above the point and
/// negative signed distance below it.
#[test]
fn oriented_point_sdf_polarity_follows_the_normal() {
    let point = [0.0125_f32, 0.0125, 0.2];
    let up = [0.0_f32, 0.0, 1.0];
    let obs = points_obs(2, 8_000, vec![point], vec![up]);
    let mut map = test_map(512);
    let mut cpu = integrator(64, 1);

    cpu.integrate(&mut map, &obs).expect("supported evidence");

    let above_pos = [point[0], point[1], point[2] + 0.025];
    let (above_id, above_i) = map.locate(above_pos).expect("above in lattice");
    let above = map.block(above_id).expect("above allocated").voxel(above_i);
    let below_pos = [point[0], point[1], point[2] - 0.025];
    let (below_id, below_i) = map.locate(below_pos).expect("below in lattice");
    let below = map.block(below_id).expect("below allocated").voxel(below_i);

    assert!(above.weight > 0 && above.sdf > 0, "above point: {above:?}");
    assert!(below.weight > 0 && below.sdf < 0, "below point: {below:?}");
}

// Band discipline: out-of-band voxels untouched; carving only within band.

/// After integrating one depth map, every voxel that was touched must
/// pass the documented projective band rule (recomputed independently
/// here), and columns far from the surface must be untouched.
#[test]
fn depth_updates_stay_inside_the_truncation_band() {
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
    let cam = [0.35, -0.2, 2.0];
    let view = nadir_view(source, cam);
    let ctx = truth_ctx(1, 1_000);
    let obs = generate::depth_map(&scene, &ctx, &intr, &view, 10.0).expect("valid render");

    let mut map = test_map(8192);
    let mut cpu = integrator(64, 1);
    let stats = cpu.integrate(&mut map, &obs).expect("supported evidence");
    assert!(stats.fused_updates > 0, "the scene must actually be seen");

    // Re-derive the projective rule per touched voxel, independently.
    let (depth, w, h) = match &obs.evidence {
        GeometryEvidence::DepthMap {
            depth, intrinsics, ..
        } => (
            depth.as_slice(),
            intrinsics.width() as usize,
            intrinsics.height() as usize,
        ),
        _ => unreachable!("constructed as DepthMap above"),
    };
    let trunc = f64::from(map.truncation_distance());
    let world_to_sensor = view.inverse();
    let mut touched = 0_u64;
    for (id, _meta, block) in map.iter_sorted() {
        for linear in 0..512 {
            let vi = auga_core::map::VoxelIndex::from_linear(linear).expect("linear < 512");
            let v = block.voxel(vi);
            if v.weight == 0 {
                continue;
            }
            touched += 1;
            let c = auga_core::map::voxel_center(id, vi, map.voxel_size());
            let s = world_to_sensor.transform_point([
                f64::from(c[0]),
                f64::from(c[1]),
                f64::from(c[2]),
            ]);
            assert!(s[2] > 0.0, "touched voxel behind the camera at {id}");
            let u = ((s[0] / s[2]) * 16.0 + 8.0).floor();
            let vv = ((s[1] / s[2]) * 16.0 + 8.0).floor();
            assert!(
                u >= 0.0 && u < w as f64 && vv >= 0.0 && vv < h as f64,
                "touched voxel projects outside the image"
            );
            let idx = vv as usize * w + u as usize;
            assert_eq!(
                obs.validity.get(idx),
                Some(true),
                "touched via invalid pixel"
            );
            let d = f64::from(depth[idx]) - s[2];
            assert!(
                d.abs() <= trunc + 1e-12,
                "voxel at {id} updated outside the band: d = {d}"
            );
        }
    }
    assert!(touched > 0);

    // Probe far off-band points: half a metre above the surface, under
    // the camera — must be unallocated or unweighted.
    for (x, y) in [(0.35_f64, -0.2), (0.2, -0.3), (0.5, -0.1)] {
        let z = scene.dem_height(x, y) + 0.5;
        #[allow(clippy::cast_possible_truncation)]
        let p = [x as f32, y as f32, z as f32];
        if let Ok((id, vi)) = map.locate(p)
            && let Some(block) = map.block(id)
        {
            assert_eq!(
                block.voxel(vi).weight,
                0,
                "far-off-band voxel at {p:?} was touched"
            );
        }
    }
}

#[test]
fn free_ray_carves_only_within_the_band() {
    // Straight down the voxel-centre column x = y = 0.0125:
    // origin z = 1.0125, end z = 0.0, L ≈ 1.0125, trunc = 0.1.
    // Band: s ∈ [L − 0.1, L] ⇒ voxel-centre z ∈ [0, 0.1] — exactly the
    // four centres 0.0125, 0.0375, 0.0625, 0.0875, each half a voxel away
    // from the band edges so f32→f64 rounding cannot flip membership
    // (r = 0 on the column, half-voxel rule passes).
    let seg =
        RaySegment::new([0.0125, 0.0125, 1.0125], [0.0125, 0.0125, 0.0]).expect("finite segment");
    let obs = rays_obs(0, 9_000, vec![seg]);

    let mut map = test_map(256);
    let mut cpu = integrator(64, 1);
    let stats = cpu.integrate(&mut map, &obs).expect("supported evidence");
    assert_eq!(
        stats.fused_updates, 4,
        "exactly the four band voxels on the column update"
    );

    // The four band voxels: weight 1, free-side (non-negative) sdf,
    // provider bit 0 set.
    for k in 0..4 {
        let z = 0.0125 + 0.025 * f64::from(k);
        #[allow(clippy::cast_possible_truncation)]
        let (id, vi) = map.locate([0.0125, 0.0125, z as f32]).expect("in lattice");
        let v = map.block(id).expect("band block allocated").voxel(vi);
        assert_eq!(v.weight, 1, "band voxel at z = {z} not updated");
        assert!(v.sdf >= 0, "a free-space ray must never push negative");
        assert_eq!(v.sources, 0b1);
    }
    for z in [0.1625_f32, 0.2875, 0.5125, 0.7375, 0.9875] {
        if let Ok((id, vi)) = map.locate([0.0125, 0.0125, z])
            && let Some(block) = map.block(id)
        {
            assert_eq!(
                block.voxel(vi).weight,
                0,
                "mid-ray voxel at z = {z} was carved (band discipline)"
            );
        }
    }
    // Off-line neighbour column (r = 0.025 > half-voxel 0.0125).
    for k in 0..4 {
        let z = 0.0125 + 0.025 * f64::from(k);
        #[allow(clippy::cast_possible_truncation)]
        if let Ok((id, vi)) = map.locate([0.0375, 0.0125, z as f32])
            && let Some(block) = map.block(id)
        {
            assert_eq!(
                block.voxel(vi).weight,
                0,
                "off-line voxel at z = {z} inside half-voxel rule violation"
            );
        }
    }
}

/// Integrating a few exact depth maps of the inclined plane must put the
/// fused zero crossing near the true surface — within a voxel.
#[test]
fn plane_zero_crossing_lands_near_the_true_surface() {
    let scene = InclinedPlane::new(0.08, -0.05, 0.25).expect("non-vacuous plane");
    let source = SourceId::new(1);
    let intr = Intrinsics::new(
        24,
        24,
        PositiveFinite::new(24.0).expect("positive"),
        PositiveFinite::new(24.0).expect("positive"),
        12.0,
        12.0,
    )
    .expect("valid intrinsics");
    let mut map = test_map(16384);
    let mut cpu = integrator(64, 1);
    for (i, cam) in [[0.35, -0.2, 2.0], [0.30, -0.25, 1.9], [0.40, -0.15, 2.1]]
        .into_iter()
        .enumerate()
    {
        let ctx = truth_ctx(1, 1_000_000 * (i as i64 + 1));
        let view = nadir_view(source, cam);
        let obs = generate::depth_map(&scene, &ctx, &intr, &view, 10.0).expect("valid render");
        cpu.integrate(&mut map, &obs).expect("supported evidence");
    }

    let voxel = f64::from(map.voxel_size());
    let mut columns_checked = 0;
    // Voxel-centre columns under the cameras.
    for x in [0.2125_f64, 0.3375, 0.4875] {
        for y in [-0.3375_f64, -0.2125, -0.0625] {
            let h_true = scene.dem_height(x, y);
            // Walk the column downward; find the first adjacent observed
            // pair with a sign change (positive above → negative below).
            let mut crossing = None;
            let mut z = h_true + 3.0 * voxel;
            while z > h_true - 3.0 * voxel {
                let z_lower = z - voxel;
                let upper = column_sample(&map, x, y, z);
                let lower = column_sample(&map, x, y, z_lower);
                if let (Some(su), Some(sl)) = (upper, lower)
                    && su > 0.0
                    && sl <= 0.0
                {
                    // Linear interpolation of the crossing.
                    crossing = Some(z_lower + voxel * sl / (sl - su));
                    break;
                }
                z = z_lower;
            }
            let z_cross = crossing
                .unwrap_or_else(|| panic!("no observed zero crossing in column ({x}, {y})"));
            let err = (z_cross - h_true).abs();
            assert!(
                err <= voxel,
                "column ({x}, {y}): crossing {z_cross} vs true {h_true}, err {err} > voxel"
            );
            columns_checked += 1;
        }
    }
    assert_eq!(columns_checked, 9);
}

/// The decoded sdf (metres) at the voxel centre containing `(x, y, z)`,
/// or `None` while unobserved.
fn column_sample(map: &Map, x: f64, y: f64, z: f64) -> Option<f64> {
    #[allow(clippy::cast_possible_truncation)]
    let (id, vi) = map.locate([x as f32, y as f32, z as f32]).ok()?;
    let v = map.block(id)?.voxel(vi);
    if v.weight == 0 {
        return None;
    }
    sdf_from_fixed(v.sdf, map.truncation_distance()).map(f64::from)
}

// Seam rejections, malformed evidence, bitmask bound, block metadata.

#[test]
fn provider_ids_beyond_the_mask_are_rejected() {
    let mut map = test_map(64);
    let mut cpu = integrator(64, 1);
    let mut obs = rays_obs(0, 1, vec![]);
    obs.provider = ProviderId::new(8);
    assert!(matches!(
        cpu.integrate(&mut map, &obs),
        Err(IntegrateError::ProviderUnrepresentable { .. })
    ));
    assert!(map.is_empty(), "rejected before touching the map");
}

#[test]
fn normals_evidence_is_honestly_rejected() {
    let sigma = SigmaModel::truth().expect("constants valid");
    let intr = Intrinsics::new(
        2,
        2,
        PositiveFinite::new(2.0).expect("positive"),
        PositiveFinite::new(2.0).expect("positive"),
        1.0,
        1.0,
    )
    .expect("valid intrinsics");
    let obs = GeometryObs {
        provider: ProviderId::new(0),
        stamp: Timestamp::ORIGIN,
        evidence: GeometryEvidence::Normals {
            n: Buf::from_vec(vec![[0.0, 0.0, 1.0]; 4]),
            intrinsics: intr,
            view: nadir_view(SourceId::new(1), [0.0, 0.0, 1.0]),
            uncertainty: NormalUncertainty {
                angular_std_dev: Buf::from_vec(vec![
                    PositiveFinite::new(1e-9_f32)
                        .expect("positive");
                    4
                ]),
                view: sigma.frame_uncertainty().expect("diagonal covariance"),
            },
        },
        validity: ValidityMask::from_bools(&[true; 4]),
    };
    let mut map = test_map(64);
    let mut cpu = integrator(64, 1);
    assert!(matches!(
        cpu.integrate(&mut map, &obs),
        Err(IntegrateError::UnsupportedEvidence { .. })
    ));
    assert!(map.is_empty());
}

#[test]
fn non_world_frames_are_rejected() {
    let mut obs = rays_obs(0, 1, vec![]);
    if let GeometryEvidence::FreeSpaceRays { frame, .. } = &mut obs.evidence {
        frame.instance = FrameInstance::Body(auga_core::BodyId::new(7));
    }
    let mut map = test_map(64);
    let mut cpu = integrator(64, 1);
    assert!(matches!(
        cpu.integrate(&mut map, &obs),
        Err(IntegrateError::UnsupportedEvidence { .. })
    ));
}

#[test]
fn mismatched_buffers_are_rejected() {
    let mut obs = points_obs(
        2,
        1,
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        vec![[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
    );
    if let GeometryEvidence::OrientedSurfacePoints { normals, .. } = &mut obs.evidence {
        *normals = Buf::from_vec(vec![[0.0, 0.0, 1.0]]);
    }
    let mut map = test_map(64);
    let mut cpu = integrator(64, 1);
    assert!(matches!(
        cpu.integrate(&mut map, &obs),
        Err(IntegrateError::MalformedEvidence { .. })
    ));
    assert!(map.is_empty(), "rejected before touching the map");
}

#[test]
fn invalid_params_are_rejected() {
    assert!(matches!(
        CpuIntegrator::new(IntegratorParams {
            w_max: 0,
            w_provider: 1
        }),
        Err(IntegrateError::InvalidParams { .. })
    ));
    assert!(matches!(
        CpuIntegrator::new(IntegratorParams {
            w_max: 64,
            w_provider: 0
        }),
        Err(IntegrateError::InvalidParams { .. })
    ));
}

/// Updated blocks record the observation stamp and one obs_count
/// increment per observation; masked-out elements are counted, not fused.
#[test]
fn block_meta_and_validity_accounting() {
    let p_in = [0.0125_f32, 0.0125, 0.2];
    let p_masked = [2.0125_f32, 0.0125, 0.2];
    let up = [0.0_f32, 0.0, 1.0];
    let mut obs = points_obs(2, 11_000, vec![p_in, p_masked], vec![up, up]);
    obs.validity = ValidityMask::from_bools(&[true, false]);

    let mut map = test_map(512);
    let mut cpu = integrator(64, 1);
    let stats = cpu.integrate(&mut map, &obs).expect("supported evidence");
    assert_eq!(stats.skipped_invalid, 1, "the masked point is counted");
    assert!(stats.fused_updates > 0);
    assert!(stats.updated_blocks > 0);

    let (id, _) = map.locate(p_in).expect("in lattice");
    let meta = map.meta(id).expect("updated block allocated");
    assert_eq!(meta.last_update, Timestamp::from_nanos(11_000));
    assert_eq!(meta.obs_count, 1);

    // The masked point's neighbourhood must not even be allocated.
    let (masked_id, _) = map.locate(p_masked).expect("in lattice");
    assert!(
        map.block(masked_id).is_none(),
        "masked point allocated blocks"
    );

    // A second observation of the same point increments obs_count once.
    let obs2 = points_obs(2, 12_000, vec![p_in], vec![up]);
    cpu.integrate(&mut map, &obs2).expect("supported evidence");
    let meta = map.meta(id).expect("still allocated");
    assert_eq!(meta.last_update, Timestamp::from_nanos(12_000));
    assert_eq!(meta.obs_count, 2);
}

#[test]
fn invalid_positive_depth_is_counted_without_allocating_or_fusing() {
    let scene = InclinedPlane::new(0.08, -0.05, 0.25).expect("non-vacuous plane");
    let intr = Intrinsics::new(
        1,
        1,
        PositiveFinite::new(16.0).expect("positive"),
        PositiveFinite::new(16.0).expect("positive"),
        0.5,
        0.5,
    )
    .expect("valid intrinsics");
    let view = nadir_view(SourceId::new(1), [0.0125, 0.0125, 2.0]);
    let ctx = truth_ctx(1, 13_000);
    let mut obs = generate::depth_map(&scene, &ctx, &intr, &view, 10.0).expect("valid render");
    let GeometryEvidence::DepthMap { depth, .. } = &obs.evidence else {
        unreachable!("constructed as DepthMap above");
    };
    assert_eq!(depth.as_slice().len(), 1);
    assert!(depth.as_slice()[0].is_finite() && depth.as_slice()[0] > 0.0);
    obs.validity = ValidityMask::from_bools(&[false]);

    let mut map = test_map(64);
    let mut cpu = integrator(64, 1);
    let stats = cpu.integrate(&mut map, &obs).expect("supported evidence");

    assert_eq!(stats.skipped_invalid, 1, "masked depth pixel is counted");
    assert_eq!(stats.fused_updates, 0, "masked depth pixel is not fused");
    assert_eq!(stats.updated_blocks, 0);
    assert!(map.is_empty(), "masked depth pixel allocated TSDF blocks");
}

/// Two providers touching the same voxel OR their bits together.
#[test]
fn sources_bitmask_accumulates_providers() {
    let p = [0.0125_f32, 0.0125, 0.2];
    let up = [0.0_f32, 0.0, 1.0];
    let mut map = test_map(512);
    let mut cpu = integrator(64, 1);
    cpu.integrate(&mut map, &points_obs(2, 1_000, vec![p], vec![up]))
        .expect("supported");
    cpu.integrate(&mut map, &points_obs(5, 2_000, vec![p], vec![up]))
        .expect("supported");
    let (id, vi) = map.locate(p).expect("in lattice");
    let v = map.block(id).expect("allocated").voxel(vi);
    assert_eq!(v.sources, 0b0010_0100, "bits 2 and 5 set");
    assert_eq!(v.weight, 2);
}

// Exact boundaries, counters and mark-phase coverage on a unit lattice:
// 1 m voxels (8 m blocks) and truncation 2 voxels = 2 m, so every voxel
// centre is a half-integer and each expected value below is exact in f32
// and f64 and derived by hand in its doc comment.

/// 1 m voxels, truncation 2 m, unbounded.
fn unit_map(block_capacity: usize) -> Map {
    Map::new(MapParams {
        voxel_size: 1.0,
        truncation_voxels: 2.0,
        block_capacity,
        bounds: None,
    })
    .expect("valid params")
}

/// The neutral response with free-space carving switched on.
fn carving_integrator() -> CpuIntegrator {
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
    .expect("valid params")
}

/// Square-pixel intrinsics `fx = fy = f`, principal point `(c, c)`.
fn square_intrinsics(width: u32, height: u32, f: f64, c: f64) -> Intrinsics {
    let f = PositiveFinite::new(f).expect("positive focal length");
    Intrinsics::new(width, height, f, f, c, c).expect("valid intrinsics")
}

/// A hand-built one-camera `DepthMap` from provider 1: identity rotation
/// (optical axis = world `+z`), optical centre at `position`, row-major
/// `depths`, every pixel flagged valid.
fn depth_obs(intrinsics: Intrinsics, position: [f64; 3], depths: Vec<f32>) -> GeometryObs {
    let ctx = truth_ctx(1, 1_000);
    let n = depths.len();
    GeometryObs {
        provider: ctx.provider,
        stamp: ctx.stamp,
        evidence: GeometryEvidence::DepthMap {
            depth: Buf::from_vec(depths),
            intrinsics,
            view: Pose::from_parts(SourceId::new(1), (), position, Rotation::identity())
                .expect("finite pose"),
            uncertainty: auga_core::DepthUncertainty {
                range_std_dev: Buf::from_vec(vec![ctx.sigma.range_std_m; n]),
                view: ctx.frame,
            },
        },
        validity: ValidityMask::from_bools(&vec![true; n]),
    }
}

/// Every voxel with weight > 0 as `global voxel index → (sdf, weight)`; on
/// the unit lattice the index is the centre minus ½.
fn fused_voxels(map: &Map) -> BTreeMap<[i64; 3], (i16, u16)> {
    let mut out = BTreeMap::new();
    for (id, _, block) in map.iter_sorted() {
        for linear in 0..VOXELS_PER_BLOCK {
            let vi = VoxelIndex::from_linear(linear).expect("linear < 512");
            let v = block.voxel(vi);
            if v.weight > 0 {
                out.insert(id.global_voxel(vi), (v.sdf, v.weight));
            }
        }
    }
    out
}

/// The allocated block ids as `[x, y, z]`, sorted.
fn allocated_blocks(map: &Map) -> Vec<[i32; 3]> {
    let mut ids: Vec<[i32; 3]> = map
        .iter_sorted()
        .map(|(id, _, _)| [id.x, id.y, id.z])
        .collect();
    ids.sort_unstable();
    ids
}

/// Contradiction decay fires only on a STRICT sign flip with `w` and the
/// stored `W` both STRICTLY above their thresholds. Every
/// expected voxel is derived by hand from the fixed-point law (half-away
/// rounding, `W_max = 64`, `λ = ½`):
///
/// - prev (−4096, W 64), d = +32767, w = 1, no decay: mean =
///   rnd(−229377/65 = −3528.88) = −3529, W = min(65, 64) = 64, m2 =
///   rnd(36863·36296·256/32767² = 319.02) = 319.
/// - same, decayed first (W → rnd(64·32768/65536) = 32): mean =
///   rnd(−98305/33 = −2978.94) = −2979, W = 33, m2 =
///   rnd(36863·35746·256/32767² = 314.18) = 314.
/// - prev sdf 0 (a zero is not a flip), no decay: mean = rnd(32767/65 =
///   504.11) = 504, W = 64, m2 = rnd(32767·32263·256/32767² = 252.06) = 252.
/// - d = 0 (not a flip), no decay: mean = rnd(−262144/65 = −4032.98) =
///   −4033, W = 64, m2 = rnd(4096·4033·256/32767² = 3.94) = 4.
#[test]
fn contradiction_decay_uses_strict_sign_and_thresholds() {
    let prev = Voxel {
        sdf: -4096,
        weight: 64,
        m2: 0,
        rgb: [0; 3],
        sources: 1,
    };
    let lambda_half = ResponseParams {
        lambda_q16: RESP_ONE / 2,
        ..ResponseParams::NEUTRAL
    };
    let triple = |v: Voxel| (v.sdf, v.weight, v.m2);
    let no_decay = (-3529, 64, 319);
    let decayed = (-2979, 33, 314);

    // Control: thresholds 0, a strict flip ⇒ decay.
    let v = fuse_voxel_response(prev, 32767, 1, 64, 1, &lambda_half);
    assert_eq!(triple(v), decayed);

    // A zero on either side is not a flip.
    let zero_prev = Voxel { sdf: 0, ..prev };
    let v = fuse_voxel_response(zero_prev, 32767, 1, 64, 1, &lambda_half);
    assert_eq!(triple(v), (504, 64, 252), "stored zero is not a flip");
    let v = fuse_voxel_response(prev, 0, 1, 64, 1, &lambda_half);
    assert_eq!(triple(v), (-4033, 64, 4), "observed zero is not a flip");

    // w equal to its threshold does not decay (strict w > w_min).
    let w_at_min = ResponseParams {
        contradict_w_min: 1,
        ..lambda_half
    };
    let v = fuse_voxel_response(prev, 32767, 1, 64, 1, &w_at_min);
    assert_eq!(triple(v), no_decay, "w == contradict_w_min");

    // W equal to its threshold does not decay; one below it does.
    let weight_at_min = ResponseParams {
        contradict_weight_min: 64,
        ..lambda_half
    };
    let v = fuse_voxel_response(prev, 32767, 1, 64, 1, &weight_at_min);
    assert_eq!(triple(v), no_decay, "W == contradict_weight_min");
    let weight_below = ResponseParams {
        contradict_weight_min: 63,
        ..lambda_half
    };
    let v = fuse_voxel_response(prev, 32767, 1, 64, 1, &weight_below);
    assert_eq!(triple(v), decayed, "W > contradict_weight_min");

    // Both conditions are required: w below its threshold blocks decay
    // even though W clears its own.
    let w_too_small = ResponseParams {
        contradict_w_min: 5,
        contradict_weight_min: 0,
        ..lambda_half
    };
    let v = fuse_voxel_response(prev, 32767, 1, 64, 1, &w_too_small);
    assert_eq!(
        triple(v),
        no_decay,
        "w ≤ contradict_w_min alone blocks decay"
    );
}

/// The depth projective rule, exactly. A 1 × 2 image (fx = fy = 1,
/// principal point 0) at the origin looking down `+z`, both pixels 12.5 m:
/// pixel (0, v) sees x/z ∈ [0, 1) and y/z ∈ [v, v + 1). A voxel centre
/// (x, y, z) is fused iff 0 ≤ x < z (the right edge u = width is outside),
/// 0 ≤ y < 2z, and d = 12.5 − z ∈ [−2, 2] (both band ends inclusive), i.e.
/// z ∈ {10.5, …, 14.5}. d = 2, 1, 0, −1, −2 encodes to 32767, 16384
/// (½·32767 = 16383.5 rounds away), 0, −16384, −32767. Count:
/// Σ_{k=10}^{14} k·(2k + 1) = 210 + 253 + 300 + 351 + 406 = 1520.
///
/// Marks: pixel (0, 0)'s slab spans x, y ∈ [0, 14.5], pixel (0, 1)'s
/// x ∈ [0, 14.5], y ∈ [10.5, 29], both z ∈ [10.5, 14.5]: blocks x 0..=1,
/// y 0..=3, z 1 — 8 blocks, each holding fused voxels.
#[test]
fn depth_projection_fuses_exactly_the_hand_derived_voxels() {
    let obs = depth_obs(
        square_intrinsics(1, 2, 1.0, 0.0),
        [0.0, 0.0, 0.0],
        vec![12.5, 12.5],
    );
    let mut map = unit_map(16);
    let stats = integrator(64, 1)
        .integrate(&mut map, &obs)
        .expect("supported evidence");

    let mut expected = BTreeMap::new();
    for (k, sdf) in [
        (10, 32767),
        (11, 16384),
        (12, 0),
        (13, -16384),
        (14, -32767),
    ] {
        // z = k + ½; x = gx + ½ < z ⇔ gx < k; y = gy + ½ < 2z ⇔ gy ≤ 2k.
        for gy in 0..=2 * k {
            for gx in 0..k {
                expected.insert([gx, gy, k], (sdf, 1_u16));
            }
        }
    }
    assert_eq!(expected.len(), 1520);
    assert_eq!(fused_voxels(&map), expected);
    assert_eq!(stats.fused_updates, 1520);
    assert_eq!(stats.updated_blocks, 8);
    assert_eq!(stats.skipped_invalid, 0);
    assert_eq!(stats.skipped_degenerate, 0);
    let mut blocks = Vec::new();
    for x in 0..=1 {
        for y in 0..=3 {
            blocks.push([x, y, 1]);
        }
    }
    assert_eq!(allocated_blocks(&map), blocks);
}

/// Only a positive finite depth is a measurement; a finite but absurd one
/// is degenerate. Pixels [0, +∞, −1, f32::MAX], all flagged valid: the
/// first three are each counted once as invalid; the last passes the
/// validity rule but its slab (x up to 4·3.4e38 m) leaves the mark
/// lattice, so it is counted once as degenerate. Nothing is marked or
/// fused.
#[test]
fn depth_validity_and_degenerate_slabs_are_counted_once() {
    let obs = depth_obs(
        square_intrinsics(4, 1, 1.0, 0.0),
        [0.0, 0.0, 0.0],
        vec![0.0, f32::INFINITY, -1.0, f32::MAX],
    );
    let mut map = unit_map(16);
    let stats = integrator(64, 1)
        .integrate(&mut map, &obs)
        .expect("supported evidence");
    assert_eq!(stats.skipped_invalid, 3);
    assert_eq!(stats.skipped_degenerate, 1);
    assert_eq!(stats.fused_updates, 0);
    assert_eq!(stats.updated_blocks, 0);
    assert!(map.is_empty());
}

/// The point influence ball is inclusive at the truncation radius. Point
/// (4.5, 4.5, 4.5) on a voxel centre, normal `+z`, truncation 2: the fused
/// centres are the integer offsets o with |o|² ≤ 4 — 1 + 6 + 12 + 8 + 6 =
/// 33 (|o|² = 0, 1, 2, 3, 4) — and d = n·(c − p) = o_z encodes to
/// o_z/2·32767 ∈ {±32767, ±16384, 0}. The ball's AABB [2.5, 6.5]³ lies in
/// block (0, 0, 0).
#[test]
fn point_influence_ball_is_inclusive_at_truncation() {
    let obs = points_obs(1, 1_000, vec![[4.5, 4.5, 4.5]], vec![[0.0, 0.0, 1.0]]);
    let mut map = unit_map(8);
    let stats = integrator(64, 1)
        .integrate(&mut map, &obs)
        .expect("supported evidence");

    let mut expected = BTreeMap::new();
    for oz in -2_i64..=2 {
        for oy in -2_i64..=2 {
            for ox in -2_i64..=2 {
                if ox * ox + oy * oy + oz * oz <= 4 {
                    let sdf = match oz {
                        -2 => -32767,
                        -1 => -16384,
                        0 => 0,
                        1 => 16384,
                        _ => 32767,
                    };
                    expected.insert([4 + ox, 4 + oy, 4 + oz], (sdf, 1_u16));
                }
            }
        }
    }
    assert_eq!(expected.len(), 33);
    assert_eq!(fused_voxels(&map), expected);
    assert_eq!(stats.fused_updates, 33);
    assert_eq!(stats.updated_blocks, 1);
    assert_eq!(stats.skipped_invalid, 0);
    assert_eq!(stats.skipped_degenerate, 0);
    assert_eq!(allocated_blocks(&map), vec![[0, 0, 0]]);
}

/// A non-finite point is invalid and an out-of-lattice point degenerate,
/// each counted exactly once; neither marks nor fuses anything.
#[test]
fn invalid_and_degenerate_points_are_counted_once() {
    let up = [0.0_f32, 0.0, 1.0];
    let obs = points_obs(
        1,
        1_000,
        vec![[f32::NAN, 0.0, 0.0], [1.0e30, 0.0, 0.0]],
        vec![up, up],
    );
    let mut map = unit_map(8);
    let stats = integrator(64, 1)
        .integrate(&mut map, &obs)
        .expect("supported evidence");
    assert_eq!(stats.skipped_invalid, 1);
    assert_eq!(stats.skipped_degenerate, 1);
    assert_eq!(stats.fused_updates, 0);
    assert!(map.is_empty());
}

/// A masked-out ray is counted invalid once; a zero-length ray (no
/// direction) is counted degenerate once; neither marks anything.
#[test]
fn invalid_and_degenerate_rays_are_counted_once() {
    let ray = RaySegment::new([0.5, 0.5, 0.5], [0.5, 0.5, 6.5]).expect("finite");
    let point = RaySegment::new([1.5, 1.5, 1.5], [1.5, 1.5, 1.5]).expect("finite");
    let mut obs = rays_obs(1, 1_000, vec![ray, point]);
    obs.validity = ValidityMask::from_bools(&[false, true]);
    let mut map = unit_map(8);
    let stats = integrator(64, 1)
        .integrate(&mut map, &obs)
        .expect("supported evidence");
    assert_eq!(stats.skipped_invalid, 1);
    assert_eq!(stats.skipped_degenerate, 1);
    assert_eq!(stats.fused_updates, 0);
    assert!(map.is_empty());
}

/// Band-only ray rule, exactly, along each axis. Ray X runs from
/// (0.5, 8, 4.5) to (25.5, 8, 4.5): L = 25, direction `+x` exactly, band
/// s ∈ [L − 2, L] = [23, 25]. On-line centres: x = 0.5 + s for s = 23, 24,
/// 25 (both band ends inclusive) with d = L − s = 2, 1, 0 ⇒ 32767, 16384,
/// 0. The perpendicular offset is (0, y − 8, z − 4.5): only y ∈ {7.5, 8.5},
/// z = 4.5 give r² = ¼ ≤ (½)² (inclusive); the next ring has r² ≥ 1. Mark
/// AABB: the band [23.5, 25.5] × {8} × {4.5} inflated by ½ voxel =
/// [23, 26] × [7.5, 8.5] × [4, 5] ⇒ blocks x 2..=3, y 0..=1, z 0, every
/// one holding fused voxels.
///
/// Rays Y and Z are the same ray with the axes rotated cyclically
/// (along, face, centre) = (y, z, x) and (z, x, y), so each coordinate
/// is in turn the ray axis, the block-face axis and the voxel-centre axis.
#[test]
fn band_ray_fuses_exactly_the_hand_derived_voxels_on_every_axis() {
    // Axis permutations: (along, face, centre).
    for (along, face, centre) in [(0_usize, 1_usize, 2_usize), (1, 2, 0), (2, 0, 1)] {
        let place = |a: f32, f: f32, c: f32| {
            let mut p = [0.0_f32; 3];
            p[along] = a;
            p[face] = f;
            p[centre] = c;
            p
        };
        let seg = RaySegment::new(place(0.5, 8.0, 4.5), place(25.5, 8.0, 4.5)).expect("finite");
        let mut map = unit_map(16);
        let stats = integrator(64, 1)
            .integrate(&mut map, &rays_obs(1, 1_000, vec![seg]))
            .expect("supported evidence");

        let mut expected = BTreeMap::new();
        for (g_along, sdf) in [(23_i64, 32767_i16), (24, 16384), (25, 0)] {
            for g_face in [7_i64, 8] {
                let mut g = [0_i64; 3];
                g[along] = g_along;
                g[face] = g_face;
                g[centre] = 4;
                expected.insert(g, (sdf, 1_u16));
            }
        }
        assert_eq!(fused_voxels(&map), expected, "axis {along}");
        assert_eq!(stats.fused_updates, 6, "axis {along}");
        assert_eq!(stats.updated_blocks, 4, "axis {along}");
        let mut blocks = Vec::new();
        for b_along in [2, 3] {
            for b_face in [0, 1] {
                let mut b = [0_i32; 3];
                b[along] = b_along;
                b[face] = b_face;
                blocks.push(b);
            }
        }
        blocks.sort_unstable();
        assert_eq!(allocated_blocks(&map), blocks, "axis {along}");
    }
}

/// A carved off-axis depth sight-line is marked piecewise and the pieces
/// cover the whole slab: the fused voxels are exactly those the per-voxel
/// rule accepts. One pixel (fx = fy = 1, principal point −½) sees
/// x/z, y/z ∈ [½, 3/2) from the origin; depth 60 m, so the carved slab is
/// z ∈ [0, 62] and its AABB [0, 93] × [0, 93] × [0, 62] spans
/// 12 × 12 × 8 = 1152 > 1024 blocks: 12 pieces.
///
/// Oracle, in exact integers for half-integer centres (X = 2x, Y = 2y,
/// Z = 2z): fused iff Z ≤ 2X < 3Z, Z ≤ 2Y < 3Z and d = 60 − z ≥ −2. With
/// carving the far free side is fused too, d clamped at +2: z ≤ 57.5 ⇒
/// 32767; z = 58.5, 59.5, 60.5, 61.5 ⇒ d = 1.5, 0.5, −0.5, −1.5 ⇒ ±0.75·32767
/// = ±24575.25 ⇒ ±24575 and ±0.25·32767 = ±8191.75 ⇒ ±8192.
#[test]
fn carved_depth_pieces_cover_every_accepted_voxel() {
    let obs = depth_obs(
        square_intrinsics(1, 1, 1.0, -0.5),
        [0.0, 0.0, 0.0],
        vec![60.0],
    );
    let mut map = unit_map(512);
    let stats = carving_integrator()
        .integrate(&mut map, &obs)
        .expect("supported evidence");
    assert_eq!(stats.skipped_degenerate, 0, "the carved slab is legitimate");

    let mut expected = BTreeMap::new();
    for gz in 0_i64..=61 {
        let z2 = 2 * gz + 1;
        let sdf = match gz {
            58 => 24575,
            59 => 8192,
            60 => -8192,
            61 => -24575,
            _ => 32767,
        };
        for gy in 0_i64..100 {
            let y2 = 2 * gy + 1;
            if !(z2 <= 2 * y2 && 2 * y2 < 3 * z2) {
                continue;
            }
            for gx in 0_i64..100 {
                let x2 = 2 * gx + 1;
                if z2 <= 2 * x2 && 2 * x2 < 3 * z2 {
                    expected.insert([gx, gy, gz], (sdf, 1_u16));
                }
            }
        }
    }
    // Independent enumeration of the same rule (a separate script) found
    // 79 422 centres.
    assert_eq!(expected.len(), 79_422);
    let fused = fused_voxels(&map);
    let missing = expected.keys().filter(|g| !fused.contains_key(*g)).count();
    assert_eq!(missing, 0, "accepted voxels left unmarked");
    assert_eq!(fused, expected);
    assert_eq!(stats.fused_updates, 79_422);
}

/// Closed-form piece marks of a carved on-axis sight-line (module docs,
/// "Mark phase"): one pixel with fx = fy = 20 and principal point ½ sees
/// x/z, y/z ∈ [−1/40, 1/40] from the apex `t`; the slab z ∈ [0, z1] splits
/// into P equal pieces, P = the largest per-axis block span of the whole
/// AABB, and piece i (z ∈ z1·[i, i + 1]/P = [za, zb]) has the AABB
/// `t ± (zb/40, zb/40, ·)` laterally and `t_z + [za, zb]` axially.
/// Returns (P, Σ blocks over pieces).
fn on_axis_cone_marks(t: [f64; 3], z1: f64) -> (u32, i64) {
    let span = |lo: f64, hi: f64| (hi / 8.0).floor() as i64 - (lo / 8.0).floor() as i64 + 1;
    let half = z1 / 40.0;
    let largest = span(t[0] - half, t[0] + half)
        .max(span(t[1] - half, t[1] + half))
        .max(span(t[2], t[2] + z1));
    let pieces = u32::try_from(largest).expect("small");
    let mut marks = 0;
    for i in 0..pieces {
        let za = z1 * f64::from(i) / f64::from(pieces);
        let zb = z1 * f64::from(i + 1) / f64::from(pieces);
        let h = zb / 40.0;
        marks += span(t[0] - h, t[0] + h) * span(t[1] - h, t[1] + h) * span(t[2] + za, t[2] + zb);
    }
    (pieces, marks)
}

/// Integrates one carved on-axis depth pixel (see [`on_axis_cone_marks`])
/// with its apex at `APEX` into a map bounded to the column
/// [0.5, 7.5]² × [0.5, 63.5], so only blocks (0, 0, 0..=7) can allocate.
fn carved_budget_cone(depth: f32) -> (IntegrateStats, Map) {
    let bounds = Aabb::new([0.5, 0.5, 0.5], [7.5, 7.5, 63.5]).expect("valid corners");
    let mut map = Map::new(MapParams {
        voxel_size: 1.0,
        truncation_voxels: 2.0,
        block_capacity: bounds.worst_case_block_count(1.0).expect("fits"),
        bounds: Some(bounds),
    })
    .expect("valid params");
    let obs = depth_obs(square_intrinsics(1, 1, 20.0, 0.5), APEX, vec![depth]);
    let stats = carving_integrator()
        .integrate(&mut map, &obs)
        .expect("supported evidence");
    (stats, map)
}

/// Apex of the budget cones, inside block (0, 0, 0) and ≥ 2.375 m from its
/// faces.
const APEX: [f64; 3] = [2.875, 4.375, 2.375];

/// The carved-element mark budget `MAX_CARVED_MARKS = 16 · 1024 = 16384`
/// is inclusive. At depth 1542 m (z1 = 1544 m) the 194 pieces mark exactly
/// 16384 blocks and the element is accepted; at depth 1543 m (z1 = 1545 m)
/// they mark 16405 and the element is refused, counted once, and marks
/// nothing. The cone stays inside x, y block 0 up to z ≈ 72 m (lateral
/// half-width ≤ 1.8 m), so the accepted element allocates exactly the 8
/// in-bounds blocks (0, 0, 0..=7).
#[test]
fn carved_mark_budget_is_inclusive_at_16384_blocks() {
    // Every piece AABB face of both cones lies ≥ 2 mm from a block face
    // (checked by the separate script), so f64 rounding cannot move a mark.
    assert_eq!(on_axis_cone_marks(APEX, 1544.0), (194, 16_384));
    assert_eq!(on_axis_cone_marks(APEX, 1545.0), (194, 16_405));

    let (stats, map) = carved_budget_cone(1542.0);
    assert_eq!(stats.skipped_degenerate, 0, "exactly at budget: accepted");
    assert_eq!(map.len(), 8);
    assert!(stats.fused_updates > 0);

    let (stats, map) = carved_budget_cone(1543.0);
    assert_eq!(stats.skipped_degenerate, 1, "over budget: refused once");
    assert_eq!(stats.fused_updates, 0);
    assert!(map.is_empty(), "a refused element marks nothing");
}

/// The sdf tolerance
/// is `E0 + ⌈(W_max + w)/w⌉` with `E0 = 2` (a tolerance rounds up):
/// (64, 4) ⇒ 2 + 17 = 19; (64, 3) ⇒ 2 + ⌈67/3⌉ = 25; (32767, 32767) ⇒
/// 2 + 2 = 4. The m2 tolerance per update is
/// `⌈w·65534·(2E0 + e*)·256/32767²⌉ + 1`; for (32767, 32767) with e* = 4,
/// 65534 = 2·32767 makes the numerator 32767²·2·8·256 — exactly 4096 —
/// so 4097 per update.
#[test]
fn gpu_parity_tolerances_beyond_unit_weight() {
    assert_eq!(parity_sdf_tol_lsb(64, 4), 19);
    assert_eq!(parity_sdf_tol_lsb(64, 3), 25);
    assert_eq!(parity_sdf_tol_lsb(32767, 32767), 4);
    assert_eq!(parity_m2_tol_lsb(32767, 32767, 1), 4097);
    assert_eq!(parity_m2_tol_lsb(32767, 32767, 3), 3 * 4097);
}
