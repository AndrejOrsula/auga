#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "tests may panic on violated preconditions"
)]

use auga_bench::analytic::{
    AnalyticDepthProvider, AnalyticError, AnalyticScene, CircleTrajectory, EvidenceCtx,
    InclinedPlane, SampleRegion, SigmaModel, SphereOnPlane, generate,
};
use auga_core::{
    BodyId, GeometryEvidence, GeometryObs, GeometryProvider, Intrinsics, Pose, PositiveFinite,
    ProviderBatch, ProviderError, ProviderId, ResolvedView, Rotation, Sensor, Shutter, SourceId,
    Timestamp, World, seed_for,
};

/// The run-identity hash every test seed derives from.
const HASH: [u8; 32] = [0x51; 32];

fn plane() -> InclinedPlane {
    InclinedPlane::new(0.3, -0.15, 0.8).expect("non-vacuous parameters")
}

fn sphere_on_plane() -> SphereOnPlane {
    SphereOnPlane::new(0.2, 0.4, -0.3, 0.5).expect("non-vacuous parameters")
}

fn ctx(stamp_ns: i64) -> EvidenceCtx {
    let sigma = SigmaModel::truth().expect("constants valid");
    EvidenceCtx {
        provider: ProviderId::new(9),
        stamp: Timestamp::from_nanos(stamp_ns),
        frame: sigma.frame_uncertainty().expect("diagonal covariance"),
        sigma,
    }
}

fn intrinsics() -> Intrinsics {
    Intrinsics::new(
        64,
        48,
        PositiveFinite::new(60.0).unwrap(),
        PositiveFinite::new(60.0).unwrap(),
        32.0,
        24.0,
    )
    .expect("valid pinhole")
}

/// An oblique downward view from ~3 m: sensor +z (optical axis) tilted
/// 0.3 rad off straight-down.
fn oblique_view(source: SourceId) -> Pose<Sensor, World> {
    let rot = Rotation::from_axis_angle([1.0, 0.0, 0.0], core::f64::consts::PI - 0.3)
        .expect("finite axis-angle");
    Pose::from_parts(source, (), [0.2, -0.1, 3.0], rot).expect("finite pose")
}

fn region() -> SampleRegion {
    SampleRegion::new(-1.2, 1.6, -1.4, 1.1).expect("finite bounds")
}

// Analytic self-consistency: generated evidence agrees with the closed-form
// SDF at the generated points.

fn assert_depth_consistent(scene: &impl AnalyticScene, name: &str) {
    let source = SourceId::new(3);
    let view = oblique_view(source);
    let obs = generate::depth_map(scene, &ctx(1_000), &intrinsics(), &view, 20.0)
        .expect("render succeeds");
    let GeometryEvidence::DepthMap {
        depth, intrinsics, ..
    } = &obs.evidence
    else {
        panic!("depth generator must emit DepthMap");
    };
    let (w, h) = (intrinsics.width() as usize, intrinsics.height() as usize);
    assert_eq!(depth.len(), w * h);
    assert_eq!(obs.validity.len(), w * h);
    let mut checked = 0;
    for v in 0..h {
        for u in 0..w {
            let i = v * w + u;
            if obs.validity.get(i) != Some(true) {
                continue;
            }
            let t = f64::from(depth.as_slice()[i]);
            assert!(t > 0.0, "{name}: valid pixel must have positive depth");
            let dir = [
                (u as f64 + 0.5 - intrinsics.cx()) / intrinsics.fx(),
                (v as f64 + 0.5 - intrinsics.cy()) / intrinsics.fy(),
                1.0,
            ];
            let p = view.transform_point([dir[0] * t, dir[1] * t, dir[2] * t]);
            let s = scene.sdf(p);
            assert!(
                s.abs() < 1e-4,
                "{name}: reconstructed pixel ({u},{v}) off surface: sdf = {s}"
            );
            checked += 1;
        }
    }
    assert!(
        checked > w * h / 2,
        "{name}: too few valid pixels ({checked}) — the view must see the scene"
    );
}

#[test]
fn depth_maps_agree_with_the_closed_form_sdf() {
    assert_depth_consistent(&plane(), "inclined plane");
    assert_depth_consistent(&sphere_on_plane(), "sphere on plane");
}

fn assert_points_consistent(scene: &impl AnalyticScene, name: &str) {
    let seed = seed_for(&HASH, "bench/analytic/points");
    let obs =
        generate::oriented_points(scene, &ctx(2_000), &region(), 256, seed).expect("generates");
    let GeometryEvidence::OrientedSurfacePoints { xyz, normals, .. } = &obs.evidence else {
        panic!("points generator must emit OrientedSurfacePoints");
    };
    assert_eq!(xyz.len(), 256);
    assert_eq!(normals.len(), 256);
    let delta = 0.1;
    for (p, n) in xyz.as_slice().iter().zip(normals.as_slice()) {
        let p = [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])];
        let n = [f64::from(n[0]), f64::from(n[1]), f64::from(n[2])];
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-6, "{name}: normal must be unit");
        let s0 = scene.sdf(p);
        assert!(s0.abs() < 1e-6, "{name}: point off surface: sdf = {s0}");
        // The free side really is free and the material side really is
        // material — this orientation probe is what a sign-flipped
        // consumer fails (see the non-vacuity tests).
        let above = scene.sdf([
            p[0] + delta * n[0],
            p[1] + delta * n[1],
            p[2] + delta * n[2],
        ]);
        let below = scene.sdf([
            p[0] - delta * n[0],
            p[1] - delta * n[1],
            p[2] - delta * n[2],
        ]);
        assert!(
            (above - delta).abs() < 1e-6,
            "{name}: +δ along the normal must read +δ, got {above}"
        );
        assert!(
            below < 0.0,
            "{name}: −δ along the normal must be inside material, got {below}"
        );
    }
}

#[test]
fn oriented_points_lie_on_surface_with_true_free_side_normals() {
    assert_points_consistent(&plane(), "inclined plane");
    assert_points_consistent(&sphere_on_plane(), "sphere on plane");
}

fn assert_rays_consistent(scene: &impl AnalyticScene, name: &str) {
    let seed = seed_for(&HASH, "bench/analytic/rays");
    let origin = [0.3, 0.2, 4.0];
    let obs = generate::free_space_rays(scene, &ctx(3_000), origin, &region(), 128, seed)
        .expect("generates");
    let GeometryEvidence::FreeSpaceRays { rays, .. } = &obs.evidence else {
        panic!("ray generator must emit FreeSpaceRays");
    };
    assert!(rays.len() > 100, "{name}: nearly all rays must hit");
    for ray in rays.as_slice() {
        let o = ray.origin().map(f64::from);
        let e = ray.end().map(f64::from);
        let s_end = scene.sdf(e);
        assert!(
            s_end.abs() < 1e-4,
            "{name}: ray end must be on the surface, sdf = {s_end}"
        );
        for k in 1..10 {
            let t = f64::from(k) / 10.0;
            let p = [
                o[0] + t * (e[0] - o[0]),
                o[1] + t * (e[1] - o[1]),
                o[2] + t * (e[2] - o[2]),
            ];
            assert!(
                scene.sdf(p) > 0.0,
                "{name}: ray interior at t={t} not in free space"
            );
        }
    }
}

#[test]
fn free_space_rays_are_genuinely_free_and_end_on_surface() {
    assert_rays_consistent(&plane(), "inclined plane");
    assert_rays_consistent(&sphere_on_plane(), "sphere on plane");
    let inside = generate::free_space_rays(&plane(), &ctx(0), [0.0, 0.0, -100.0], &region(), 4, 1);
    assert!(
        matches!(inside, Err(AnalyticError::ViewpointInsideSurface)),
        "an origin inside material must be rejected, got {inside:?}"
    );
}

#[test]
fn dem_height_agrees_with_the_sdf_zero_crossing() {
    let scenes: [&dyn AnalyticScene; 2] = [&plane(), &sphere_on_plane()];
    for (si, scene) in scenes.iter().enumerate() {
        for ix in 0..25 {
            for iy in 0..25 {
                let x = -1.5 + 3.0 * f64::from(ix) / 24.0;
                let y = -1.5 + 3.0 * f64::from(iy) / 24.0;
                let h = scene.dem_height(x, y);
                let s = scene.sdf([x, y, h]);
                assert!(s.abs() < 1e-9, "scene {si} at ({x}, {y}): sdf(h) = {s}");
                assert!(scene.sdf([x, y, h + 0.05]) > 0.0, "above DEM is free");
                assert!(scene.sdf([x, y, h - 0.05]) < 0.0, "below DEM is material");
            }
        }
    }
}

#[test]
fn inclined_plane_parameters_and_heights_match_independent_values() {
    let scene = plane();
    assert_eq!(scene.slope_x(), 0.3);
    assert_eq!(scene.slope_y(), -0.15);
    assert_eq!(scene.offset(), 0.8);

    for ([x, y], expected) in [([2.0, -1.0], 1.55), ([-0.4, 1.2], 0.5)] {
        let height = scene.dem_height(x, y);
        assert!(
            (height - expected).abs() < 1e-12,
            "at ({x}, {y}), expected independent height {expected}, got {height}"
        );
    }
}

// Byte-level determinism per seed.

/// Flattens every numeric field of a [`GeometryObs`] into bytes, so equality
/// is bit-equality of all payload data, not approximate agreement.
fn fingerprint(obs: &GeometryObs) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&obs.provider.get().to_le_bytes());
    out.extend_from_slice(&obs.stamp.as_nanos().to_le_bytes());
    for i in 0..obs.validity.len() {
        out.push(u8::from(obs.validity.get(i) == Some(true)));
    }
    let push_f32 = |out: &mut Vec<u8>, v: f32| out.extend_from_slice(&v.to_le_bytes());
    match &obs.evidence {
        GeometryEvidence::DepthMap {
            depth,
            intrinsics,
            view,
            uncertainty,
        } => {
            for &d in depth.as_slice() {
                push_f32(&mut out, d);
            }
            out.extend_from_slice(&intrinsics.width().to_le_bytes());
            out.extend_from_slice(&intrinsics.height().to_le_bytes());
            for v in [
                intrinsics.fx(),
                intrinsics.fy(),
                intrinsics.cx(),
                intrinsics.cy(),
            ] {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for v in view.translation() {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for v in view.rotation().quaternion() {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for s in uncertainty.range_std_dev.as_slice() {
                push_f32(&mut out, s.get());
            }
        }
        GeometryEvidence::OrientedSurfacePoints {
            xyz,
            normals,
            uncertainty,
            ..
        } => {
            for p in xyz.as_slice().iter().chain(normals.as_slice()) {
                for &v in p {
                    push_f32(&mut out, v);
                }
            }
            for c in uncertainty.position_covariance.as_slice() {
                for &v in c.as_row_major() {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        GeometryEvidence::FreeSpaceRays {
            rays, uncertainty, ..
        } => {
            for r in rays.as_slice() {
                for v in r.origin().into_iter().chain(r.end()) {
                    push_f32(&mut out, v);
                }
            }
            for c in uncertainty.confidence.as_slice() {
                out.extend_from_slice(&c.get().to_le_bytes());
            }
        }
        GeometryEvidence::Normals { n, .. } => {
            for p in n.as_slice() {
                for &v in p {
                    push_f32(&mut out, v);
                }
            }
        }
    }
    out
}

#[test]
fn identical_seeds_produce_byte_identical_evidence() {
    let scene = sphere_on_plane();
    let c = ctx(4_000);
    let seed = seed_for(&HASH, "bench/analytic/determinism");
    let reg = region();

    let a = generate::oriented_points(&scene, &c, &reg, 512, seed).unwrap();
    let b = generate::oriented_points(&scene, &c, &reg, 512, seed).unwrap();
    assert_eq!(
        fingerprint(&a),
        fingerprint(&b),
        "points: same seed, same bytes"
    );

    let ra = generate::free_space_rays(&scene, &c, [0.0, 0.1, 5.0], &reg, 256, seed).unwrap();
    let rb = generate::free_space_rays(&scene, &c, [0.0, 0.1, 5.0], &reg, 256, seed).unwrap();
    assert_eq!(
        fingerprint(&ra),
        fingerprint(&rb),
        "rays: same seed, same bytes"
    );

    let view = oblique_view(SourceId::new(3));
    let da = generate::depth_map(&scene, &c, &intrinsics(), &view, 20.0).unwrap();
    let db = generate::depth_map(&scene, &c, &intrinsics(), &view, 20.0).unwrap();
    assert_eq!(
        fingerprint(&da),
        fingerprint(&db),
        "depth: same inputs, same bytes"
    );
}

#[test]
fn different_seed_streams_draw_different_sample_positions() {
    let scene = plane();
    let c = ctx(0);
    let reg = region();
    let a = generate::oriented_points(&scene, &c, &reg, 64, seed_for(&HASH, "stream-a")).unwrap();
    let b = generate::oriented_points(&scene, &c, &reg, 64, seed_for(&HASH, "stream-b")).unwrap();
    assert_ne!(
        fingerprint(&a),
        fingerprint(&b),
        "distinct streams must not share randomness"
    );
}

// NON-VACUITY: a deliberately broken consumer is CAUGHT by
// the scene truth. Each broken evaluator below models a real defect class;
// the oracle is disagreement with the closed-form SDF at generated evidence
// points (on-surface and ±δ along the true normals).

/// Probe points derived from generated evidence: every surface sample plus
/// its ±δ offsets along the true normal.
fn probes(scene: &impl AnalyticScene, delta: f64) -> Vec<[f64; 3]> {
    let obs = generate::oriented_points(
        scene,
        &ctx(0),
        &region(),
        128,
        seed_for(&HASH, "bench/analytic/mutation"),
    )
    .unwrap();
    let GeometryEvidence::OrientedSurfacePoints { xyz, normals, .. } = &obs.evidence else {
        panic!("expected points");
    };
    let mut out = Vec::new();
    for (p, n) in xyz.as_slice().iter().zip(normals.as_slice()) {
        let p = [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])];
        let n = [f64::from(n[0]), f64::from(n[1]), f64::from(n[2])];
        out.push(p);
        out.push([
            p[0] + delta * n[0],
            p[1] + delta * n[1],
            p[2] + delta * n[2],
        ]);
        out.push([
            p[0] - delta * n[0],
            p[1] - delta * n[1],
            p[2] - delta * n[2],
        ]);
    }
    out
}

/// Largest disagreement between a consumer's SDF evaluation and the truth
/// over the probe set.
fn max_disagreement(
    scene: &impl AnalyticScene,
    eval: impl Fn([f64; 3]) -> f64,
    probes: &[[f64; 3]],
) -> f64 {
    probes
        .iter()
        .map(|&p| (eval(p) - scene.sdf(p)).abs())
        .fold(0.0, f64::max)
}

/// The threshold above which a defect counts as caught: well above f32/f64
/// noise, well below every deliberate defect's analytic signature.
const CAUGHT: f64 = 1e-3;

/// A named broken consumer: the defect class and its wrong SDF evaluation.
type BrokenConsumer<'a> = (&'a str, &'a dyn Fn([f64; 3]) -> f64);

fn assert_catches(
    scene: &(impl AnalyticScene + Clone),
    name: &str,
    caught_classes: &[BrokenConsumer<'_>],
) {
    let probes = probes(scene, 0.1);
    let honest = max_disagreement(scene, |p| scene.sdf(p), &probes);
    assert!(
        honest < 1e-12,
        "{name}: the correct consumer must agree with truth exactly, got {honest}"
    );
    for (defect, eval) in caught_classes {
        let err = max_disagreement(scene, eval, &probes);
        assert!(
            err > CAUGHT,
            "{name}: defect '{defect}' NOT caught — max disagreement {err} \
             (vacuous oracle)"
        );
    }
}

#[test]
fn broken_consumers_are_caught_by_the_inclined_plane_truth() {
    let s = plane();
    let half_voxel = 0.025; // half of a 5 cm voxel
    assert_catches(
        &s,
        "inclined plane",
        &[
            ("sign-flipped SDF", &|p| -s.sdf(p)),
            ("x/y axes swapped", &|p: [f64; 3]| s.sdf([p[1], p[0], p[2]])),
            ("5% metric scale error", &|p: [f64; 3]| {
                s.sdf([p[0] * 1.05, p[1] * 1.05, p[2] * 1.05])
            }),
            ("off-by-half-voxel x shift", &|p: [f64; 3]| {
                s.sdf([p[0] + half_voxel, p[1], p[2]])
            }),
        ],
    );
}

#[test]
fn broken_consumers_are_caught_by_the_sphere_on_plane_truth() {
    let s = sphere_on_plane();
    let half_voxel = 0.025;
    assert_catches(
        &s,
        "sphere on plane",
        &[
            ("sign-flipped SDF", &|p| -s.sdf(p)),
            ("x/y axes swapped", &|p: [f64; 3]| s.sdf([p[1], p[0], p[2]])),
            ("5% metric scale error", &|p: [f64; 3]| {
                s.sdf([p[0] * 1.05, p[1] * 1.05, p[2] * 1.05])
            }),
            ("off-by-half-voxel x shift", &|p: [f64; 3]| {
                s.sdf([p[0] + half_voxel, p[1], p[2]])
            }),
            // Curvature blindness: a consumer replacing the sphere by its
            // tangent plane at the cap (only the plane scene cannot see
            // this class).
            (
                "sphere linearised to its cap tangent plane",
                &|p: [f64; 3]| {
                    let top = s.ground_z() + 2.0 * s.radius();
                    (p[2] - top).min(p[2] - s.ground_z())
                },
            ),
        ],
    );
}

/// The constructors themselves refuse vacuous parameter choices — the
/// lens-5 counterexample (a symmetric scene a broken consumer also
/// satisfies) is unrepresentable, not merely discouraged.
#[test]
fn vacuous_scene_parameters_are_rejected_at_construction() {
    for bad in [
        InclinedPlane::new(0.0, 0.2, 1.0),  // no x-slope
        InclinedPlane::new(0.3, 0.3, 1.0),  // swap-symmetric
        InclinedPlane::new(0.3, -0.1, 0.0), // through the origin
    ] {
        assert!(matches!(bad, Err(AnalyticError::Vacuous(_))), "{bad:?}");
    }
    assert!(matches!(
        SphereOnPlane::new(0.2, 0.5, 0.5, 0.4), // on the x = y diagonal
        Err(AnalyticError::Vacuous(_))
    ));
    assert!(
        SphereOnPlane::new(0.0, 0.4, -0.3, 0.5).is_ok(),
        "ground at 0 is fine — the sphere breaks the symmetry"
    );
}

// The GeometryProvider seam: first real implementor.

fn resolved_view(source: SourceId, stamp_ns: i64, with_intrinsics: bool) -> ResolvedView {
    let sigma = SigmaModel::truth().unwrap();
    ResolvedView {
        source,
        stamp: Timestamp::from_nanos(stamp_ns),
        view: oblique_view(source),
        // The analytic bench models a global-shutter camera.
        shutter: Shutter::Global,
        uncertainty: sigma.frame_uncertainty().unwrap(),
        intrinsics: with_intrinsics.then(intrinsics),
    }
}

#[test]
fn provider_produces_depth_stamped_with_acquisition_time() {
    let source = SourceId::new(3);
    let mut provider = AnalyticDepthProvider::new(
        ProviderId::new(9),
        source,
        sphere_on_plane(),
        SigmaModel::truth().unwrap(),
        20.0,
    );
    assert_eq!(provider.id(), ProviderId::new(9));
    assert_eq!(provider.demand().sources, vec![source]);
    assert!(provider.manifest().name.contains("analytic"));

    let stamp_ns = 7_000_000;
    let batch = ProviderBatch::new(vec![], vec![resolved_view(source, stamp_ns, true)]);
    let out = provider.produce(batch).expect("produce succeeds");
    assert_eq!(out.len(), 1);
    assert_eq!(
        out[0].stamp,
        Timestamp::from_nanos(stamp_ns),
        "stamped with the input's acquisition instant, never completion time"
    );

    // Identical to the direct generator: the provider adds no hidden state.
    let direct = generate::depth_map(
        &sphere_on_plane(),
        &EvidenceCtx {
            provider: ProviderId::new(9),
            stamp: Timestamp::from_nanos(stamp_ns),
            sigma: SigmaModel::truth().unwrap(),
            frame: SigmaModel::truth().unwrap().frame_uncertainty().unwrap(),
        },
        &intrinsics(),
        &oblique_view(source),
        20.0,
    )
    .unwrap();
    assert_eq!(fingerprint(&out[0]), fingerprint(&direct));
}

#[test]
fn provider_reports_missing_inputs_instead_of_guessing() {
    let source = SourceId::new(3);
    let mut provider = AnalyticDepthProvider::new(
        ProviderId::new(9),
        source,
        plane(),
        SigmaModel::truth().unwrap(),
        20.0,
    );

    let no_intrinsics = ProviderBatch::new(vec![], vec![resolved_view(source, 0, false)]);
    assert!(matches!(
        provider.produce(no_intrinsics),
        Err(ProviderError::MissingInput(_))
    ));

    let wrong_source = ProviderBatch::new(vec![], vec![resolved_view(SourceId::new(4), 0, true)]);
    assert!(matches!(
        provider.produce(wrong_source),
        Err(ProviderError::MissingInput(_))
    ));
}

// Dynamic-exclusion trajectories: closed-form path + exact volume queries.

fn trajectory() -> CircleTrajectory {
    CircleTrajectory::new(BodyId::new(7), [1.0, 2.0, 0.5], 2.0, 0.7, 0.3, 0.4)
        .expect("valid trajectory")
}

#[test]
fn trajectory_pose_follows_the_closed_form_circle() {
    let tr = trajectory();
    for k in 0..20 {
        let t = Timestamp::from_nanos(k * 250_000_000);
        let p = tr.position_at(t);
        let d = [(p[0] - 1.0), (p[1] - 2.0), (p[2] - 0.5)];
        let radial = (d[0] * d[0] + d[1] * d[1]).sqrt();
        assert!((radial - 2.0).abs() < 1e-9, "on the circle at t {t:?}");
        assert!(d[2].abs() < 1e-12, "planar path");

        let pose = tr.pose_at(t).expect("finite yaw");
        assert_eq!(pose.translation(), p);
        // Body +x is the unit tangent (velocity direction for ω > 0).
        let theta = 0.3 + 0.7 * t.as_secs_f64();
        let tangent = [-theta.sin(), theta.cos(), 0.0];
        let body_x = pose.transform_vector([1.0, 0.0, 0.0]);
        let dot: f64 = (0..3).map(|i| tangent[i] * body_x[i]).sum();
        assert!((dot - 1.0).abs() < 1e-9, "heading along the tangent");
    }
}

#[test]
fn occupied_volume_queries_are_exact_and_mutually_consistent() {
    let tr = trajectory();
    let t = Timestamp::from_nanos(3_141_000_000);
    let c = tr.position_at(t);

    assert!(tr.occupies(c, t), "the hull centre is occupied");
    assert!(tr.occupies([c[0] + 0.399, c[1], c[2]], t), "just inside");
    assert!(!tr.occupies([c[0] + 0.401, c[1], c[2]], t), "just outside");
    // Δθ = 0.7 · (5 − 3.141) ≈ 1.3 rad ⇒ chord ≈ 2.4 m ≫ hull radius.
    assert!(
        !tr.occupies(c, Timestamp::from_nanos(5_000_000_000)),
        "moved on"
    );

    let aabb = tr.occupied_aabb_at(t).expect("finite box");
    let lo = aabb.min();
    let hi = aabb.max();
    for axis in 0..3 {
        let expected_lo = (c[axis] - 0.4) as f32;
        let expected_hi = (c[axis] + 0.4) as f32;
        assert_eq!(lo[axis], expected_lo, "tight lower bound on axis {axis}");
        assert_eq!(hi[axis], expected_hi, "tight upper bound on axis {axis}");
    }
    // Everything occupied is inside the box (128 deterministic samples).
    let mut rng = auga_bench::analytic::SplitMix64::new(seed_for(&HASH, "dyn/consistency"));
    for _ in 0..128 {
        let p = [
            c[0] + rng.next_f64_in(-0.6, 0.6),
            c[1] + rng.next_f64_in(-0.6, 0.6),
            c[2] + rng.next_f64_in(-0.6, 0.6),
        ];
        if tr.occupies(p, t) {
            assert!(aabb.contains([p[0] as f32, p[1] as f32, p[2] as f32]));
        }
    }
}

#[test]
fn swept_exclusion_bounds_the_arc_exactly() {
    let tr = trajectory();
    // θ runs 0.3 → 0.3 + 0.7·10 = 7.3 > 2π: the sweep covers a full turn.
    let from = Timestamp::ORIGIN;
    let until = Timestamp::from_nanos(10_000_000_000);
    let margin = 1e-9; // exact trajectory: the stated dilation is ε
    let ex = tr
        .exclusion_between(from, until, margin)
        .expect("valid interval");
    assert_eq!((ex.from, ex.until), (from, until));

    // Full turn ⇒ the box is centre ± (R + hull + margin), exactly.
    let lo = ex.volume.min();
    let hi = ex.volume.max();
    for (axis, (c, extent)) in [(0, (1.0, 2.4)), (1, (2.0, 2.4)), (2, (0.5, 0.4))] {
        assert!(
            (f64::from(lo[axis]) - (c - extent)).abs() < 1e-6
                && (f64::from(hi[axis]) - (c + extent)).abs() < 1e-6,
            "axis {axis}: exact swept bounds"
        );
    }

    // Every occupied point at every sampled instant lies inside the volume.
    for k in 0..=40 {
        let t = Timestamp::from_nanos(k * 250_000_000);
        let c = tr.position_at(t);
        for corner in [
            [c[0] + 0.39, c[1], c[2]],
            [c[0] - 0.39, c[1], c[2]],
            [c[0], c[1] + 0.39, c[2]],
            [c[0], c[1], c[2] - 0.39],
        ] {
            assert!(tr.occupies(corner, t));
            assert!(
                ex.volume
                    .contains([corner[0] as f32, corner[1] as f32, corner[2] as f32])
            );
        }
    }

    // A short arc is tighter than the full turn: quarter arc from θ = 0.3.
    let short = tr
        .exclusion_between(from, Timestamp::from_nanos(1_000_000_000), margin)
        .unwrap();
    assert!(short.volume.max()[0] < ex.volume.max()[0]);
    assert!(
        tr.exclusion_between(until, from, margin).is_err(),
        "reversed interval rejected"
    );
}

#[test]
fn provider_manifest_declares_sigma_model() {
    let provider = AnalyticDepthProvider::new(
        ProviderId::new(9),
        SourceId::new(3),
        sphere_on_plane(),
        SigmaModel::truth().unwrap(),
        20.0,
    );
    let manifest = provider.manifest();
    assert_eq!(manifest.name, "analytic-depth (closed-form bench truth)");
    assert_eq!(manifest.licence, None);
    assert_eq!(manifest.evidence(), &[auga_core::EvidenceKind::DepthMap]);
    assert_eq!(
        manifest.uncertainty(),
        &auga_core::UncertaintyDeclaration::EstimatedModel {
            model_id: "auga_bench.analytic.sigma_model".into(),
            version: "1".into(),
        }
    );
}
