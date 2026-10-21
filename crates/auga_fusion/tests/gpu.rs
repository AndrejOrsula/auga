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
    let bytes = layout::words_to_le_bytes(&words);
    assert_eq!(bytes.len(), 5120, "block image is 5120 device bytes");
    let back = layout::words_from_le_bytes(&bytes);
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
    use auga_fusion::gpu::{parity_m2_tol_lsb, parity_sdf_tol_lsb};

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
        Pose::from_parts(source, (), position, rot)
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
        agreed_voxels: u64,
        max_sdf_delta: i64,
        max_m2_delta: i64,
        rgb_mismatches: u64,
        max_weight: u16,
        /// Class B: block-set or visitation (weight/sources) divergence.
        boundary: u64,
    }

    fn compare_maps(cpu: &Map, gpu: &Map) -> ParityReport {
        let mut r = ParityReport::default();
        let cpu_ids: Vec<_> = cpu.iter_sorted().map(|(id, _, _)| id).collect();
        let gpu_ids: Vec<_> = gpu.iter_sorted().map(|(id, _, _)| id).collect();
        if cpu_ids != gpu_ids {
            r.boundary += cpu_ids.len().abs_diff(gpu_ids.len()).max(1) as u64;
        }
        for (id, _, cb) in cpu.iter_sorted() {
            let Some(gb) = gpu.block(id) else {
                r.boundary += 1;
                continue;
            };
            for linear in 0..auga_core::map::VOXELS_PER_BLOCK {
                let vi = auga_core::map::VoxelIndex::from_linear(linear).expect("linear < 512");
                let cv = cb.voxel(vi);
                let gv = gb.voxel(vi);
                if cv.weight != gv.weight || cv.sources != gv.sources {
                    r.boundary += 1;
                    continue;
                }
                if cv.weight == 0 {
                    continue;
                }
                r.agreed_voxels += 1;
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
            "{what}: agreed={} max_sdf_delta={} max_m2_delta={} rgb_mismatches={} boundary={} \
             cpu_stats={cpu_stats:?} gpu_stats={gpu_stats:?}",
            r.agreed_voxels, r.max_sdf_delta, r.max_m2_delta, r.rgb_mismatches, r.boundary
        );
        assert!(r.agreed_voxels > 0, "{what}: nothing was fused on both");
        assert_eq!(
            r.boundary, 0,
            "{what}: committed scenes are built off-boundary; Class B must be 0"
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
}
