//! Gated (`--features gpu` + runtime device probe): the i64 op-set
//! conformance kernel, CPU↔GPU parity on committed analytic scenes for
//! all three evidence kinds, and same-machine GPU determinism.

use auga_core::map::{VOXELS_PER_BLOCK, Voxel, VoxelBlock, VoxelIndex};
use auga_fusion::gpu::{geom, layout, parity_m2_tol_lsb, parity_sdf_tol_lsb};

fn fixture_block(seed: u16) -> VoxelBlock {
    let mut b = VoxelBlock::default();
    for linear in 0..VOXELS_PER_BLOCK {
        let vi = VoxelIndex::from_linear(linear).expect("linear < 512");
        let s = (linear as u16).wrapping_mul(seed | 1);
        b.set_voxel(
            vi,
            Voxel {
                sdf: (s as i16).wrapping_sub(9000),
                weight: s.rotate_left(3),
                m2: s ^ 0x5AA5,
                rgb: [s as u8, (s >> 8) as u8, (linear % 251) as u8],
                sources: (s % 256) as u8,
            },
        );
    }
    b
}

#[test]
fn block_image_round_trips_block_state() {
    let b = fixture_block(37);
    let mut words = [0_u32; layout::WORDS_PER_BLOCK_IMAGE];
    layout::pack_block(&b, &mut words);
    assert_eq!(layout::unpack_block(&words), b);
}

/// Also checks the byte stream used by the device.
#[test]
fn device_words_round_trip_through_block_state() {
    let b = fixture_block(101);
    let mut words = [0_u32; layout::WORDS_PER_BLOCK_IMAGE];
    layout::pack_block(&b, &mut words);
    let bytes = layout::words_to_le_bytes(&words).unwrap();
    assert_eq!(bytes.len(), 5120, "block image is 5120 device bytes");
    let back = layout::words_from_le_bytes(&bytes).unwrap();
    let mut image = [0_u32; layout::WORDS_PER_BLOCK_IMAGE];
    image.copy_from_slice(&back);
    let mut repacked = [0_u32; layout::WORDS_PER_BLOCK_IMAGE];
    layout::pack_block(&layout::unpack_block(&image), &mut repacked);
    assert_eq!(repacked, image);
}

#[test]
fn launch_geometry_matches_linear_order() {
    // Per-block: quads in unit order concatenate to 0..512.
    let mut linear = Vec::new();
    for q in 0..geom::THREADS_PER_BLOCK_IMAGE {
        let first = geom::quad_first_linear(q);
        linear.extend(first..first + geom::VOXELS_PER_THREAD);
    }
    assert_eq!(linear, (0..VOXELS_PER_BLOCK).collect::<Vec<_>>());

    // Across blocks: the kernel's flattened cube index enumerates block
    // images exactly once each on the host-mirrored grid.
    for n_blocks in [1_u32, 7, 500, 66_000] {
        let (gx, gy) = geom::cube_grid(n_blocks);
        let mut seen = vec![false; n_blocks as usize];
        for cy in 0..gy {
            for cx in 0..gx {
                let b = geom::flattened_cube_index(cx, cy, gx);
                if b < n_blocks as usize {
                    assert!(!seen[b], "block {b} owned twice");
                    seen[b] = true;
                }
            }
        }
        assert!(seen.iter().all(|&s| s), "grid must cover all {n_blocks}");
    }
}

#[test]
fn parity_tolerances_are_the_documented_golden_numbers() {
    assert_eq!(parity_sdf_tol_lsb(64, 1), 67);
    assert_eq!(parity_m2_tol_lsb(64, 1, 8), 24);
}

/// The steady-state hot path of the packing helpers never allocates per
/// call once buffers exist (spot check: pack into a reused image).
#[test]
fn pack_reuses_the_caller_buffer() {
    let b = fixture_block(3);
    let mut words = [0xDEAD_BEEF_u32; layout::WORDS_PER_BLOCK_IMAGE];
    layout::pack_block(&b, &mut words);
    let first = words[0];
    assert_eq!(first, 0xDCDB_DCD8, "pack must overwrite the caller buffer");
    layout::pack_block(&b, &mut words);
    assert_eq!(words[0], first);
}

#[allow(clippy::items_after_test_module)] // cfg-gated device suite below
#[cfg(feature = "gpu")]
#[allow(clippy::unwrap_used, reason = "test fixtures may panic")]
mod device_suite {
    use auga_bench::analytic::{EvidenceCtx, InclinedPlane, SampleRegion, SigmaModel, generate};
    use auga_core::map::{Map, MapParams};
    use auga_core::{
        Buf, FrameInstance, FrameRef, GeometryEvidence, GeometryObs, Intrinsics, Pose,
        PositiveFinite, ProviderId, Rotation, Sensor, SourceId, Timestamp, ValidityMask, World,
        seed_for,
    };
    use auga_fusion::cpu::{CpuIntegrator, IntegrateStats, IntegratorParams};
    use auga_fusion::gpu::device::{
        GpuContext, GpuError, GpuIntegrator, i64_conformance_reference,
    };
    use auga_fusion::gpu::{layout, parity_m2_tol_lsb, parity_sdf_tol_lsb};

    /// The runtime device probe: `Some` on a usable adapter, `None` (with
    /// the diagnostic message provided) otherwise. Never panics.
    fn probe() -> Option<GpuContext> {
        match GpuContext::new() {
            Ok(ctx) => {
                println!("gpu test device: {}", ctx.adapter());
                Some(ctx)
            }
            Err(GpuError::Unavailable { reason }) => {
                println!("SKIP (gpu unavailable): {reason}");
                None
            }
            Err(e) => {
                println!("SKIP (gpu probe failed): {e}");
                None
            }
        }
    }

    fn test_map(block_capacity: usize) -> Map {
        Map::new(MapParams {
            voxel_size: 0.025,
            truncation_voxels: 4.0,
            block_capacity,
            bounds: None,
        })
        .expect("valid params")
    }

    const PARAMS: IntegratorParams = IntegratorParams {
        w_max: 64,
        w_provider: 1,
    };

    fn truth_ctx(provider: u32, stamp_nanos: i64) -> EvidenceCtx {
        let sigma = SigmaModel::truth().expect("constants valid");
        EvidenceCtx {
            provider: ProviderId::new(provider),
            stamp: Timestamp::from_nanos(stamp_nanos),
            frame: sigma.frame_uncertainty().expect("diagonal covariance"),
            sigma,
        }
    }

    fn nadir_view(source: SourceId, position: [f64; 3]) -> Pose<Sensor, World> {
        let rot =
            Rotation::from_axis_angle([1.0, 0.0, 0.0], core::f64::consts::PI).expect("unit axis");
        Pose::from_parts(source, (), position, rot).expect("finite pose")
    }

    /// A hand-built oriented-points observation in the `World` frame.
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

    #[derive(Debug, Default)]
    struct ParityReport {
        compared_voxels: u64,
        max_sdf_delta: i64,
        max_m2_delta: i64,
        rgb_mismatches: u64,
        max_weight: u16,
        /// Class B: block-set or visitation (weight/sources) divergence.
        boundary: u64,
        block_metadata_mismatches: u64,
    }

    fn compare_maps(cpu: &Map, gpu: &Map) -> ParityReport {
        let mut r = ParityReport::default();
        let cpu_ids: Vec<_> = cpu.iter_sorted().map(|(id, _, _)| id).collect();
        let gpu_blocks: Vec<_> = gpu.iter_sorted().collect();
        let gpu_ids: Vec<_> = gpu_blocks.iter().map(|(id, _, _)| *id).collect();
        if cpu_ids != gpu_ids {
            r.boundary += cpu_ids.len().abs_diff(gpu_ids.len()).max(1) as u64;
        }
        for (id, cm, cb) in cpu.iter_sorted() {
            let Ok(index) = gpu_blocks.binary_search_by_key(&id, |(gpu_id, _, _)| *gpu_id) else {
                r.boundary += 1;
                continue;
            };
            let (_, gm, gb) = gpu_blocks[index];
            if *gm != *cm {
                r.block_metadata_mismatches += 1;
            }
            for linear in 0..auga_core::map::VOXELS_PER_BLOCK {
                let vi = auga_core::map::VoxelIndex::from_linear(linear).expect("linear < 512");
                let cv = cb.voxel(vi);
                let gv = gb.voxel(vi);
                if cv.weight != gv.weight || cv.sources != gv.sources {
                    r.boundary += 1;
                }
                r.compared_voxels += 1;
                if cv.rgb != gv.rgb {
                    r.rgb_mismatches += 1;
                }
                r.max_sdf_delta = r
                    .max_sdf_delta
                    .max((i64::from(cv.sdf) - i64::from(gv.sdf)).abs());
                r.max_m2_delta = r
                    .max_m2_delta
                    .max((i64::from(cv.m2) - i64::from(gv.m2)).abs());
                r.max_weight = r.max_weight.max(cv.weight);
            }
        }
        r
    }

    /// Seed an allocated map with stable, nonzero RGB values. The fusion
    /// paths currently preserve RGB, so parity must compare existing color
    /// state instead of passing vacuously on the default zero value.
    fn seed_rgb(map: &mut Map) {
        let ids: Vec<_> = map.iter_sorted().map(|(id, _, _)| id).collect();
        for id in ids {
            if let Some(block) = map.block_mut(id) {
                for linear in 0..auga_core::map::VOXELS_PER_BLOCK {
                    let vi = auga_core::map::VoxelIndex::from_linear(linear).expect("linear < 512");
                    let mut voxel = block.voxel(vi);
                    voxel.rgb = [
                        (linear as u8).wrapping_add(1),
                        ((linear >> 2) as u8).wrapping_add(37),
                        ((linear >> 4) as u8).wrapping_add(91),
                    ];
                    block.set_voxel(vi, voxel);
                }
            }
        }
    }

    /// The RGB comparison must report a deliberately changed observed voxel.
    fn assert_rgb_mismatch_is_detected(cpu: &Map, gpu: &mut Map) {
        let observed = cpu.iter_sorted().find_map(|(id, _, block)| {
            (0..auga_core::map::VOXELS_PER_BLOCK).find_map(|linear| {
                let vi = auga_core::map::VoxelIndex::from_linear(linear)?;
                (block.voxel(vi).weight > 0).then_some((id, vi))
            })
        });
        let Some((id, vi)) = observed else {
            panic!("parity fixture must contain an observed voxel");
        };
        let Some(block) = gpu.block_mut(id) else {
            panic!("parity fixture block must exist in both maps");
        };
        let mut voxel = block.voxel(vi);
        voxel.rgb[0] ^= 0xFF;
        block.set_voxel(vi, voxel);
        assert!(
            compare_maps(cpu, gpu).rgb_mismatches > 0,
            "RGB comparison must detect a changed observed voxel"
        );
    }

    /// Integrates `obs` once into each map and checks parity with the
    /// single-pass bound (`max_updates` per voxel). Then seeds the same
    /// nonzero RGB into both maps, integrates `obs` again and checks the
    /// accumulated state, RGB included: each voxel has now received up to
    /// `2 * max_updates` agreed updates, which is the M2 bound's input.
    fn assert_two_pass_parity(
        cpu: &mut CpuIntegrator,
        gpu: &mut GpuIntegrator,
        cpu_map: &mut Map,
        gpu_map: &mut Map,
        obs: &GeometryObs,
        max_updates: u64,
        what: &str,
    ) {
        let cpu_stats = cpu.integrate(cpu_map, obs).expect("cpu ok");
        let gpu_stats = gpu.integrate(gpu_map, obs).expect("gpu ok");
        let r = compare_maps(cpu_map, gpu_map);
        assert_parity(&r, &cpu_stats, &gpu_stats, max_updates, what);

        seed_rgb(cpu_map);
        seed_rgb(gpu_map);
        let cpu_stats = cpu.integrate(cpu_map, obs).expect("cpu second pass ok");
        let gpu_stats = gpu.integrate(gpu_map, obs).expect("gpu second pass ok");
        let r = compare_maps(cpu_map, gpu_map);
        assert_parity(
            &r,
            &cpu_stats,
            &gpu_stats,
            2 * max_updates,
            &format!("{what} (second pass, seeded RGB)"),
        );
    }

    fn assert_parity(
        r: &ParityReport,
        cpu_stats: &IntegrateStats,
        gpu_stats: &IntegrateStats,
        max_updates: u64,
        what: &str,
    ) {
        println!(
            "{what}: compared={} max_sdf_delta={} max_m2_delta={} rgb_mismatches={} boundary={} \
             block_metadata_mismatches={} \
             cpu_stats={cpu_stats:?} gpu_stats={gpu_stats:?}",
            r.compared_voxels,
            r.max_sdf_delta,
            r.max_m2_delta,
            r.rgb_mismatches,
            r.boundary,
            r.block_metadata_mismatches
        );
        assert!(r.compared_voxels > 0, "{what}: no voxels were compared");
        assert_eq!(
            r.boundary, 0,
            "{what}: committed scenes are built off-boundary; Class B must be 0"
        );
        assert_eq!(
            r.block_metadata_mismatches, 0,
            "{what}: block metadata must agree"
        );
        assert_eq!(r.rgb_mismatches, 0, "{what}: RGB state must agree");
        assert_eq!(
            (cpu_stats.skipped_invalid, cpu_stats.skipped_degenerate),
            (gpu_stats.skipped_invalid, gpu_stats.skipped_degenerate),
            "{what}: skip counters must agree"
        );
        // With Class B == 0 the update sets are identical, so the fused
        // counters must be too.
        assert_eq!(
            (cpu_stats.fused_updates, cpu_stats.updated_blocks),
            (gpu_stats.fused_updates, gpu_stats.updated_blocks),
            "{what}: fused counters must agree when no boundary voxel exists"
        );
        let sdf_tol = parity_sdf_tol_lsb(PARAMS.w_max, PARAMS.w_provider);
        let m2_tol = parity_m2_tol_lsb(PARAMS.w_max, PARAMS.w_provider, max_updates);
        assert!(
            r.max_sdf_delta <= sdf_tol,
            "{what}: sdf delta {} > tolerance {sdf_tol}",
            r.max_sdf_delta
        );
        assert!(
            r.max_m2_delta <= m2_tol,
            "{what}: m2 delta {} > tolerance {m2_tol}",
            r.max_m2_delta
        );
    }

    /// The i64 op-set the fuse law relies on is bit-exact on this device
    /// (regression pin for the documented 0.10 i64-select workaround).
    #[test]
    fn device_i64_conformance() {
        let Some(ctx) = probe() else { return };
        let gpu = GpuIntegrator::new(ctx, PARAMS).expect("valid params");
        let out = gpu.run_i64_conformance(1024).expect("conformance run");
        let expect: Vec<u32> = (0..1024).map(i64_conformance_reference).collect();
        assert_eq!(out, expect, "i64 kernel op-set must match the CPU mirror");
    }

    /// Oriented points: same scene through both integrators.
    #[test]
    fn parity_oriented_points() {
        let Some(ctx) = probe() else { return };
        // Irregular offsets
        // keep every centre ≥ ~1 mm away from the threshold.

        let xyz = vec![
            [0.0131_f32, 0.0117, 0.2143],
            [0.2119_f32, 0.1132, 0.2601],
            [-0.1883_f32, 0.0619, 0.1657],
            [0.0611_f32, -0.2379, 0.3149],
        ];
        let up = [0.0_f32, 0.0, 1.0];
        let obs = points_obs(2, 7_000, xyz.clone(), vec![up; xyz.len()]);

        let mut cpu_map = test_map(4096);
        let mut cpu = CpuIntegrator::new(PARAMS).expect("valid params");
        let mut gpu_map = test_map(4096);
        let mut gpu = GpuIntegrator::new(ctx, PARAMS).expect("valid params");
        // The first pass allocates the shared scene blocks; the second
        // checks that both paths preserve nonzero RGB while updating geometry.
        assert_two_pass_parity(
            &mut cpu,
            &mut gpu,
            &mut cpu_map,
            &mut gpu_map,
            &obs,
            4,
            "points",
        );
        assert_rgb_mismatch_is_detected(&cpu_map, &mut gpu_map);
    }

    /// Free-space rays: same scene through both integrators.
    #[test]
    fn parity_free_space_rays() {
        let Some(ctx) = probe() else { return };
        let scene = InclinedPlane::new(0.08, -0.05, 0.25).expect("non-vacuous plane");
        let region = SampleRegion::new(-0.4, 0.9, -0.8, 0.4).expect("valid region");
        let ctx_rays = truth_ctx(4, 5_000_000);
        let obs = generate::free_space_rays(
            &scene,
            &ctx_rays,
            [0.3, -0.2, 2.5],
            &region,
            32,
            seed_for(&[7; 32], "fusion/test/rays"),
        )
        .expect("free viewpoint");

        let mut cpu_map = test_map(8192);
        let mut cpu = CpuIntegrator::new(PARAMS).expect("valid params");
        let mut gpu_map = test_map(8192);
        let mut gpu = GpuIntegrator::new(ctx, PARAMS).expect("valid params");
        assert_two_pass_parity(
            &mut cpu,
            &mut gpu,
            &mut cpu_map,
            &mut gpu_map,
            &obs,
            32,
            "rays",
        );
    }

    /// Depth map: the analytic inclined plane rendered through the same
    /// nadir camera as the CPU suite.
    #[test]
    fn parity_depth_map() {
        let Some(ctx) = probe() else { return };
        let scene = InclinedPlane::new(0.08, -0.05, 0.25).expect("non-vacuous plane");
        let intr = Intrinsics::new(
            16,
            16,
            PositiveFinite::new(16.0).expect("positive"),
            PositiveFinite::new(16.0).expect("positive"),
            8.0,
            8.0,
        )
        .expect("valid intrinsics");
        let view = nadir_view(SourceId::new(1), [0.35, -0.2, 2.0]);
        let ctx_depth = truth_ctx(1, 1_000_000);
        let obs =
            generate::depth_map(&scene, &ctx_depth, &intr, &view, 10.0).expect("valid render");

        let mut cpu_map = test_map(8192);
        let mut cpu = CpuIntegrator::new(PARAMS).expect("valid params");
        let mut gpu_map = test_map(8192);
        let mut gpu = GpuIntegrator::new(ctx, PARAMS).expect("valid params");
        assert_two_pass_parity(
            &mut cpu,
            &mut gpu,
            &mut cpu_map,
            &mut gpu_map,
            &obs,
            1,
            "depth",
        );
    }

    #[test]
    fn gpu_two_runs_hash_identically() {
        let Some(ctx_a) = probe() else { return };
        let Some(ctx_b) = probe() else { return };
        let scene = InclinedPlane::new(0.08, -0.05, 0.25).expect("non-vacuous plane");
        let region = SampleRegion::new(-0.4, 0.9, -0.8, 0.4).expect("valid region");
        let mk_obs = || {
            let ctx_pts = truth_ctx(2, 4_000_000);
            generate::oriented_points(
                &scene,
                &ctx_pts,
                &region,
                64,
                seed_for(&[7; 32], "fusion/test/points"),
            )
            .expect("valid")
        };
        let run = |ctx: GpuContext| {
            let mut map = test_map(8192);
            let mut gpu = GpuIntegrator::new(ctx, PARAMS).expect("valid params");
            gpu.integrate(&mut map, &mk_obs()).expect("gpu ok");
            map.state_hash()
        };
        assert_eq!(
            run(ctx_a),
            run(ctx_b),
            "same-machine GPU runs must agree bit-exactly"
        );
    }

    /// The GPU integrator rejects exactly what the CPU integrator rejects.
    #[test]
    fn rejection_parity_normals_and_frames() {
        let Some(ctx) = probe() else { return };
        let mut gpu = GpuIntegrator::new(ctx, PARAMS).expect("valid params");
        let mut map = test_map(64);
        // Provider above the bitmask range.
        let mut obs = points_obs(2, 1, vec![[0.0, 0.0, 0.2]], vec![[0.0, 0.0, 1.0]]);
        obs.provider = ProviderId::new(8);
        let err = gpu.integrate(&mut map, &obs);
        assert!(
            matches!(
                err,
                Err(GpuError::Integrate(
                    auga_fusion::cpu::IntegrateError::ProviderUnrepresentable { .. }
                ))
            ),
            "provider 8 must be rejected: {err:?}"
        );
        assert!(map.is_empty(), "rejection must leave the map untouched");

        // A non-unit normal on an active point fails the whole observation
        // on both paths, before any mark or allocation.
        let obs = points_obs(2, 1, vec![[0.0, 0.0, 0.2]], vec![[0.0, 0.0, 2.0]]);
        let mut cpu_map = test_map(64);
        let mut cpu = CpuIntegrator::new(PARAMS).expect("valid params");
        let cpu_err = cpu.integrate(&mut cpu_map, &obs);
        let err = gpu.integrate(&mut map, &obs);
        assert!(
            matches!(
                cpu_err,
                Err(auga_fusion::cpu::IntegrateError::InvalidNormal { index: 0 })
            ),
            "cpu must reject the non-unit normal: {cpu_err:?}"
        );
        assert!(
            matches!(
                err,
                Err(GpuError::Integrate(
                    auga_fusion::cpu::IntegrateError::InvalidNormal { index: 0 }
                ))
            ),
            "gpu must reject the non-unit normal: {err:?}"
        );
        assert!(
            map.is_empty() && cpu_map.is_empty(),
            "rejection marks nothing"
        );
    }

    /// A point beyond the mark lattice is skipped as degenerate on both
    /// paths: with 1 m voxels, `x = 2²⁹` lies in block `2²⁶`, far outside
    /// `±2¹⁹`, where an `f32` voxel centre no longer resolves its voxel.
    #[test]
    fn mark_lattice_parity() {
        let Some(ctx) = probe() else { return };
        let far_map = || {
            Map::new(MapParams {
                voxel_size: 1.0,
                truncation_voxels: 1.0,
                block_capacity: 64,
                bounds: None,
            })
            .expect("valid params")
        };
        let obs = points_obs(2, 1, vec![[536_870_912.0, 0.5, 0.5]], vec![[0.0, 0.0, 1.0]]);
        let mut cpu_map = far_map();
        let mut cpu = CpuIntegrator::new(PARAMS).expect("valid params");
        let cpu_stats = cpu.integrate(&mut cpu_map, &obs).expect("cpu ok");
        let mut gpu_map = far_map();
        let mut gpu = GpuIntegrator::new(ctx, PARAMS).expect("valid params");
        let gpu_stats = gpu.integrate(&mut gpu_map, &obs).expect("gpu ok");
        assert_eq!(cpu_stats.skipped_degenerate, 1, "cpu: {cpu_stats:?}");
        assert_eq!(gpu_stats.skipped_degenerate, 1, "gpu: {gpu_stats:?}");
        assert!(cpu_map.is_empty() && gpu_map.is_empty(), "nothing marked");
    }
    // GPUMASK fixtures: deterministic analytic evidence, with a stationary
    // box covering only the left side. Actual emitted faces (including pose
    // inflation) are checked for clearance, rather than predicted here.
    fn dynamics_mask(
        factor: u32,
        stamp: i64,
        copies: usize,
        tracked: bool,
    ) -> auga_fusion::dynamics::HullMask {
        use auga_core::hull::{
            BoxShape, GeometryProvenance, Hull, HullPart, InflationPolicy, Primitive,
        };
        use auga_core::{Body, BodyId, Duration, PoseBuffer, PoseSource, RigidBodySample};
        use auga_fusion::dynamics::{GapPolicy, HullPolicyParams, MocapHull};
        let body = BodyId::new(3);
        let hull = Hull::new(
            body,
            "mask fixture",
            vec![
                HullPart::new(
                    "box",
                    Primitive::Box(BoxShape::new([0.51, 1.3, 0.7]).unwrap()),
                    [0.0; 3],
                    Rotation::identity(),
                    GeometryProvenance::Assumed,
                )
                .unwrap(),
            ],
            InflationPolicy::new(0.0, 0.0, 1.0).unwrap(),
        )
        .unwrap();
        let hulls = vec![hull; copies];
        let mut poses = PoseBuffer::new();
        if tracked {
            // Assessment needs covered neighbouring brackets even at this
            // exact sampled instant; one isolated pose is not a bound.
            for sample_stamp in [stamp - 1_000_000, stamp, stamp + 1_000_000] {
                poses
                    .ingest(RigidBodySample {
                        body,
                        stamp: Timestamp::from_nanos(sample_stamp),
                        pose: Pose::<Body, World>::from_parts(
                            body,
                            (),
                            [-0.5, -0.2, 0.25],
                            Rotation::identity(),
                        )
                        .unwrap(),
                        mean_marker_error: 0.0005,
                    })
                    .unwrap();
            }
        }
        let params = HullPolicyParams::new(
            Duration::from_millis(10),
            64,
            GapPolicy::DropCoverage,
            factor,
        )
        .unwrap();
        let mask = MocapHull::new(&hulls, &poses, params)
            .plan(Timestamp::from_nanos(stamp), Timestamp::from_nanos(stamp));
        if tracked {
            assert_eq!(mask.exclusions().len(), copies);
            assert!(mask.uncovered().is_empty());
        } else {
            assert!(!mask.uncovered().is_empty());
        }
        mask
    }

    fn mask_observations() -> Vec<GeometryObs> {
        let scene = InclinedPlane::new(0.08, -0.05, 0.25).unwrap();
        let region = SampleRegion::new(-0.4, 0.9, -0.8, 0.4).unwrap();
        let ctx = truth_ctx(1, 1_000_000);
        let intr = Intrinsics::new(
            16,
            16,
            PositiveFinite::new(16.0).unwrap(),
            PositiveFinite::new(16.0).unwrap(),
            8.0,
            8.0,
        )
        .unwrap();
        let view = nadir_view(SourceId::new(1), [0.35, -0.2, 2.0]);
        vec![
            generate::depth_map(&scene, &ctx, &intr, &view, 10.0).unwrap(),
            generate::oriented_points(
                &scene,
                &ctx,
                &region,
                32,
                seed_for(&[5; 32], "fusion/test/masked-points"),
            )
            .unwrap(),
            generate::free_space_rays(
                &scene,
                &ctx,
                [0.3, -0.2, 2.5],
                &region,
                32,
                seed_for(&[7; 32], "fusion/test/rays"),
            )
            .unwrap(),
        ]
    }

    fn assert_mask_clearance(obs: &GeometryObs, mask: &auga_fusion::dynamics::HullMask) {
        // 10 micrometres exceeds 64 f32 ulps at these faces (|face| < 2 m).
        // This is a fixture-selection margin, not an integration tolerance.
        const CLEARANCE_M: f64 = 1e-5;
        let locations: Vec<[f64; 3]> = match &obs.evidence {
            GeometryEvidence::OrientedSurfacePoints { xyz, .. } => {
                xyz.as_slice().iter().map(|p| p.map(f64::from)).collect()
            }
            GeometryEvidence::FreeSpaceRays { rays, .. } => rays
                .as_slice()
                .iter()
                .map(|r| r.end().map(f64::from))
                .collect(),
            GeometryEvidence::DepthMap {
                depth,
                intrinsics,
                view,
                ..
            } => depth
                .as_slice()
                .iter()
                .enumerate()
                .map(|(i, d)| {
                    let u = (i % intrinsics.width() as usize) as f64 + 0.5;
                    let v = (i / intrinsics.width() as usize) as f64 + 0.5;
                    let d = f64::from(*d);
                    view.transform_point([
                        (u - intrinsics.cx()) / intrinsics.fx() * d,
                        (v - intrinsics.cy()) / intrinsics.fy() * d,
                        d,
                    ])
                })
                .collect(),
            _ => unreachable!(),
        };
        for e in mask.exclusions() {
            for p in &locations {
                for (axis, coordinate) in p.iter().enumerate() {
                    for face in [e.volume.volume.min()[axis], e.volume.volume.max()[axis]] {
                        assert!(
                            (coordinate - f64::from(face)).abs() > CLEARANCE_M,
                            "fixture hit {p:?} too close to face {face}"
                        );
                    }
                }
            }
        }
    }

    fn masked_parity(factor: u32, active: bool) {
        let Some(ctx) = probe() else { return };
        // w=3 makes half attenuation observable: round(3/2)=2. Two
        // overlapping boxes must apply the one per-mask factor only once.
        let params = IntegratorParams {
            w_provider: 3,
            ..PARAMS
        };
        let mut gpu = GpuIntegrator::new(ctx, params).unwrap();
        let mut suppressed_voxels = 0;
        for obs in mask_observations() {
            let mask = dynamics_mask(factor, if active { 1_000_000 } else { 1_000_001 }, 2, true);
            assert_mask_clearance(&obs, &mask);
            let mut cm = test_map(8192);
            let mut gm = test_map(8192);
            let mut cpu = CpuIntegrator::new(params).unwrap();
            let cs = cpu.integrate_masked(&mut cm, &obs, &mask).unwrap();
            let gs = gpu.integrate_masked(&mut gm, &obs, &mask).unwrap();
            assert_eq!(gs, cs, "all masked counters");
            let report = compare_maps(&cm, &gm);
            // Existing w=1 tolerances stay unchanged. For this fixture's
            // w=2 or w=3, the sdf bound is tighter and the m2 helper still
            // gives 3 lsb/update, hence the same 32-update bound.
            assert_parity(&report, &cs, &gs, 32, "masked");
            assert!(gs.fused_updates > 0);
            if active && factor == 0 {
                assert!(gs.excluded_elements > 0);
                suppressed_voxels += gs.suppressed_voxels;
            } else {
                assert_eq!(gs.excluded_elements, 0);
            }
            let mut unmasked = test_map(8192);
            gpu.integrate(&mut unmasked, &obs).unwrap();
            if active {
                assert_ne!(
                    gm.state_hash(),
                    unmasked.state_hash(),
                    "mask must change actual map state"
                );
            } else {
                assert_eq!(gm.state_hash(), unmasked.state_hash());
            }
            let mut repeat = test_map(8192);
            assert_eq!(gpu.integrate_masked(&mut repeat, &obs, &mask).unwrap(), gs);
            assert_eq!(gm.state_hash(), repeat.state_hash(), "masked determinism");
        }
        if active && factor == 0 {
            assert!(
                suppressed_voxels > 0,
                "the fixtures must exercise voxel suppression as well as element exclusion"
            );
        }
    }

    #[test]
    fn masked_partial_depth_points_rays_parity() {
        masked_parity(0, true);
    }

    #[test]
    fn masked_inactive_time_depth_points_rays_parity() {
        masked_parity(0, false);
    }

    #[test]
    fn masked_attenuated_depth_points_rays_parity() {
        masked_parity(32768, true);
    }

    #[test]
    fn masked_rounded_zero_depth_points_rays_parity() {
        masked_parity(1, true);
    }

    #[test]
    fn masked_empty_is_bit_identical_to_unmasked() {
        let Some(ctx) = probe() else { return };
        let mut gpu = GpuIntegrator::new(ctx, PARAMS).unwrap();
        for obs in mask_observations() {
            let mut ordinary = test_map(8192);
            let mut masked = test_map(8192);
            let a = gpu.integrate(&mut ordinary, &obs).unwrap();
            let b = gpu
                .integrate_masked(&mut masked, &obs, &auga_fusion::dynamics::HullMask::empty())
                .unwrap();
            assert_eq!(a, b);
            assert_eq!(ordinary.state_hash(), masked.state_hash());
            println!(
                "empty mask {:?}: hash={}",
                obs.evidence.kind(),
                ordinary.state_hash().to_hex()
            );
            let mut cm = test_map(8192);
            let cs = CpuIntegrator::new(PARAMS)
                .unwrap()
                .integrate(&mut cm, &obs)
                .unwrap();
            assert_eq!(a, cs);
            assert_parity(&compare_maps(&cm, &masked), &cs, &b, 32, "empty mask");
        }
    }

    #[test]
    fn masked_uncovered_observation_is_untouched_with_reason() {
        let Some(ctx) = probe() else { return };
        let mut gpu = GpuIntegrator::new(ctx, PARAMS).unwrap();
        let mask = dynamics_mask(0, 1_000_000, 2, false);
        for obs in mask_observations() {
            let mut gm = test_map(8192);
            let mut cm = test_map(8192);
            let mut cpu = CpuIntegrator::new(PARAMS).unwrap();
            // Seed existing voxels and metadata: suppression must preserve both.
            gpu.integrate(&mut gm, &obs).unwrap();
            cpu.integrate(&mut cm, &obs).unwrap();
            let gpu_before: Vec<_> = gm
                .iter_sorted()
                .map(|(id, meta, block)| (id, *meta, block.clone()))
                .collect();
            let cpu_before: Vec<_> = cm
                .iter_sorted()
                .map(|(id, meta, block)| (id, *meta, block.clone()))
                .collect();
            let gs = gpu.integrate_masked(&mut gm, &obs, &mask).unwrap();
            let cs = cpu.integrate_masked(&mut cm, &obs, &mask).unwrap();
            assert_eq!(gs, cs);
            assert_eq!(gs.suppressed_observations, 1);
            assert_eq!(gs.suppression_reason, Some(mask.uncovered()[0].reason));
            assert_eq!(
                gm.iter_sorted()
                    .map(|(id, meta, block)| (id, *meta, block.clone()))
                    .collect::<Vec<_>>(),
                gpu_before,
                "GPU suppressed observation must leave map untouched"
            );
            assert_eq!(
                cm.iter_sorted()
                    .map(|(id, meta, block)| (id, *meta, block.clone()))
                    .collect::<Vec<_>>(),
                cpu_before,
                "CPU suppressed observation must leave map untouched"
            );
            let mut outside = obs.clone();
            outside.stamp = Timestamp::from_nanos(1_000_001);
            let mut om = test_map(8192);
            let mut um = test_map(8192);
            assert_eq!(
                gpu.integrate_masked(&mut om, &outside, &mask).unwrap(),
                gpu.integrate(&mut um, &outside).unwrap()
            );
            assert_eq!(om.state_hash(), um.state_hash());
        }
    }

    #[test]
    fn masked_over_limit_is_typed_and_untouched() {
        let Some(ctx) = probe() else { return };
        let mut gpu = GpuIntegrator::new(ctx, PARAMS).unwrap();
        let count = layout::MAX_MASK_VOLUMES + 1;
        let mask = dynamics_mask(0, 1_000_000, count, true);
        let obs = mask_observations().remove(1);
        let mut map = test_map(8192);
        gpu.integrate(&mut map, &obs).unwrap();
        let before = map.state_hash();
        assert_eq!(
            gpu.integrate_masked(&mut map, &obs, &mask),
            Err(GpuError::Mask(layout::MaskUploadError::TooManyVolumes {
                count,
                limit: layout::MAX_MASK_VOLUMES
            }))
        );
        assert_eq!(map.state_hash(), before);
    }

    #[test]
    fn masked_closed_face_and_adjacent_f32_locations() {
        use auga_core::RaySegment;
        let Some(ctx) = probe() else { return };
        let mut gpu = GpuIntegrator::new(ctx, PARAMS).unwrap();
        let mask = dynamics_mask(0, 1_000_000, 1, true);
        let face = mask.exclusions()[0].volume.volume.max()[0];
        // Exact representable translation and zero sensor x: depth hit x
        // equals face on both backends. Zero gate tolerance, no epsilon.
        // Adjacent representable inputs pin closed containment on each side.
        for (x, excluded) in [(face.next_down(), 1), (face, 1), (face.next_up(), 0)] {
            let mut fixtures = mask_observations();
            if let GeometryEvidence::DepthMap {
                depth,
                intrinsics,
                view,
                ..
            } = &mut fixtures[0].evidence
            {
                *depth = Buf::from_vec(vec![0.25]);
                *intrinsics = Intrinsics::new(
                    1,
                    1,
                    PositiveFinite::new(1.0).unwrap(),
                    PositiveFinite::new(1.0).unwrap(),
                    0.5,
                    0.5,
                )
                .unwrap();
                *view = Pose::from_parts(
                    SourceId::new(1),
                    (),
                    [f64::from(x), 0.0, 0.0],
                    Rotation::identity(),
                )
                .unwrap();
            }
            fixtures[0].validity = ValidityMask::from_bools(&[true]);
            fixtures[1] = points_obs(1, 1_000_000, vec![[x, 0.0, 0.25]], vec![[0.0, 0.0, 1.0]]);
            if let GeometryEvidence::FreeSpaceRays { rays, .. } = &mut fixtures[2].evidence {
                *rays = Buf::from_vec(vec![
                    RaySegment::new([x, 0.0125, 1.0], [x, 0.0125, 0.25]).unwrap(),
                ]);
            }
            fixtures[2].validity = ValidityMask::from_bools(&[true]);
            for obs in fixtures {
                let mut gm = test_map(8192);
                let mut cm = test_map(8192);
                let gs = gpu.integrate_masked(&mut gm, &obs, &mask).unwrap();
                let cs = CpuIntegrator::new(PARAMS)
                    .unwrap()
                    .integrate_masked(&mut cm, &obs, &mask)
                    .unwrap();
                assert_eq!(gs.excluded_elements, excluded, "x={x:?}, face={face:?}");
                assert_eq!(gs, cs);
                if excluded == 1 {
                    assert!(gm.is_empty());
                    assert!(cm.is_empty());
                } else {
                    assert!(gs.fused_updates > 0);
                }
            }
        }
    }
}
