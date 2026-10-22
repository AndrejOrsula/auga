use core::num::NonZeroU8;

use auga_core::map::{Map, MapParams};
use auga_core::{
    Buf, Covariance6, DepthUncertainty, FrameInstance, FrameRef, FrameTransformUncertainty,
    GeometryEvidence, GeometryObs, Intrinsics, OrientedPointUncertainty, Pose, Probability,
    ProviderId, RaySegment, RayUncertainty, Rotation, Sensor, SourceId, Timestamp, ValidityMask,
    World,
};
use auga_core::{Duration, PositiveFinite};
use auga_fusion::cpu::{CpuIntegrator, IntegrateError, IntegrateStats, IntegratorParams};
use auga_fusion::response::{RESP_ONE, ResponseParams, apply_factor_q16};
use auga_fusion::weights::product_q16;
use auga_fusion::{ConfidenceCurve, IncidenceCurve, LorentzCurve, WeightCurves};

fn scale(value: f64) -> PositiveFinite<f64> {
    PositiveFinite::new(value).expect("positive finite test scale")
}

#[test]
fn lorentz_curve_values_invalid_inputs_and_monotonicity() {
    let curve = LorentzCurve::Scale(scale(0.5));
    assert_eq!(curve.factor_q16(0.0), RESP_ONE);
    assert_eq!(curve.factor_q16(0.5), RESP_ONE / 2);
    assert_eq!(curve.factor_q16(1.0), RESP_ONE / 5);
    assert_eq!(curve.factor_q16(50.0), 7);
    assert_eq!(curve.factor_q16(-0.1), 0);
    assert_eq!(curve.factor_q16(f64::NAN), 0);
    assert_eq!(curve.factor_q16(f64::INFINITY), 0);
    let values = [0.0, 0.1, 0.5, 1.0, 10.0, 1e6].map(|sigma| curve.factor_q16(sigma));
    assert!(values.windows(2).all(|pair| pair[0] >= pair[1]));
}

#[test]
fn neutral_curves_are_exact_identity() {
    assert_eq!(LorentzCurve::NEUTRAL.factor_q16(f64::NAN), RESP_ONE);
    assert_eq!(IncidenceCurve::NEUTRAL.factor_q16(f64::NAN), RESP_ONE);
    assert_eq!(ConfidenceCurve::NEUTRAL.factor_q16(f64::NAN), RESP_ONE);
    assert_eq!(WeightCurves::default(), WeightCurves::NEUTRAL);
    assert!(WeightCurves::default().is_neutral());
    assert_eq!(apply_factor_q16(1234, RESP_ONE), 1234);
}

#[test]
fn confidence_curve_is_linear_and_invalid_inputs_are_zero() {
    let curve = ConfidenceCurve::Linear;
    assert_eq!(curve.factor_q16(0.0), 0);
    assert_eq!(curve.factor_q16(0.25), 16384);
    assert_eq!(curve.factor_q16(0.5), 32768);
    assert_eq!(curve.factor_q16(1.0), 65536);
    for invalid in [-0.1, 1.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(curve.factor(invalid), 0.0);
        assert_eq!(curve.factor_q16(invalid), 0);
        assert_eq!(ConfidenceCurve::NEUTRAL.factor_q16(invalid), RESP_ONE);
    }
    for curves in [
        WeightCurves {
            normal_angle: LorentzCurve::Scale(scale(0.5)),
            ..WeightCurves::NEUTRAL
        },
        WeightCurves {
            ray_confidence: curve,
            ..WeightCurves::NEUTRAL
        },
        WeightCurves {
            stamp_speed: Some(scale(1.0)),
            ..WeightCurves::NEUTRAL
        },
    ] {
        assert!(!curves.is_neutral());
    }
}

#[test]
fn incidence_uses_repeated_multiplication_and_rejects_bad_cosines() {
    for (power, expected) in [(1, 32768), (2, 16384), (3, 8192)] {
        let curve = IncidenceCurve::Exponent(NonZeroU8::new(power).expect("nonzero"));
        assert_eq!(curve.factor_q16(1.0), RESP_ONE);
        assert_eq!(curve.factor_q16(0.5), expected);
        assert_eq!(curve.factor_q16(-0.5), 0);
        assert_eq!(curve.factor_q16(-1.0), 0);
        assert_eq!(curve.factor_q16(1.01), 0);
        assert_eq!(curve.factor_q16(f64::NAN), 0);
    }
}

#[test]
fn factor_product_rounds_half_away_and_clamps() {
    assert_eq!(product_q16(&[0.5 / f64::from(RESP_ONE)]), 1);
    assert_eq!(product_q16(&[2.0]), RESP_ONE);
    assert_eq!(product_q16(&[f64::NAN]), 0);
    assert_eq!(product_q16(&[-0.1]), 0);
}

fn depth_observation(sigma: f32) -> GeometryObs {
    depth_observation_with(sigma, [0.0; 3], 1.0)
}

fn depth_observation_with(sigma: f32, pose_variance: [f64; 3], depth: f32) -> GeometryObs {
    let mut pose_rows = [0.0; 36];
    for (axis, variance) in pose_variance.into_iter().enumerate() {
        pose_rows[axis * 6 + axis] = variance;
    }
    let pose_covariance = Covariance6::from_row_major(pose_rows).expect("pose covariance");
    let zero_pose = Covariance6::from_row_major([0.0; 36]).expect("zero covariance");
    let uncertainty = FrameTransformUncertainty {
        pose_covariance,
        calibration_covariance: zero_pose,
        stamp_std_dev: PositiveFinite::new(1e-6).expect("positive timestamp uncertainty"),
    };
    let source = SourceId::new(1);
    GeometryObs {
        provider: ProviderId::new(0),
        stamp: Timestamp::from_nanos(1),
        evidence: GeometryEvidence::DepthMap {
            depth: Buf::from_vec(vec![depth]),
            intrinsics: Intrinsics::new(1, 1, scale(1.0), scale(1.0), 0.5, 0.5)
                .expect("valid intrinsics"),
            view: Pose::<Sensor, World>::from_parts(source, (), [0.0; 3], Rotation::identity())
                .expect("finite pose"),
            uncertainty: DepthUncertainty {
                range_std_dev: Buf::from_vec(vec![
                    PositiveFinite::new(sigma).expect("positive sigma"),
                ]),
                view: uncertainty,
            },
        },
        validity: ValidityMask::from_bools(&[true]),
    }
}

fn integration_map() -> Map {
    Map::new(MapParams {
        voxel_size: 0.1,
        truncation_voxels: 2.0,
        block_capacity: 32,
        bounds: None,
    })
    .expect("valid map")
}

#[test]
fn neutral_integrator_curves_are_bit_identical_to_default() {
    let obs_a = depth_observation(0.25);
    let obs_b = depth_observation(0.25);
    let mut default_map = integration_map();
    let mut neutral_map = integration_map();
    let params = IntegratorParams {
        w_max: 64,
        w_provider: 11,
    };
    let mut default_integrator = CpuIntegrator::new(params).expect("valid integrator");
    let mut neutral_integrator = CpuIntegrator::new(params)
        .expect("valid integrator")
        .with_weight_curves(WeightCurves::NEUTRAL);
    let default_stats = default_integrator
        .integrate(&mut default_map, &obs_a)
        .expect("integrates");
    let neutral_stats = neutral_integrator
        .integrate(&mut neutral_map, &obs_b)
        .expect("integrates");
    assert_eq!(default_stats, neutral_stats);
    assert_eq!(default_map.state_hash(), neutral_map.state_hash());
}

#[test]
fn recency_horizon_rejects_age_larger_than_timestamp_range() {
    let params = IntegratorParams {
        w_max: 64,
        w_provider: 11,
    };
    let response = ResponseParams {
        tau: Duration::from_nanos(1),
        horizon: Duration::from_nanos(i64::MAX),
        ..ResponseParams::NEUTRAL
    };
    let mut integrator = CpuIntegrator::with_response(params, response).expect("valid integrator");
    let mut map = integration_map();

    let mut newest = depth_observation(0.25);
    newest.stamp = Timestamp::from_nanos(i64::MAX);
    integrator
        .integrate(&mut map, &newest)
        .expect("integrates newest observation");

    let mut oldest = depth_observation(0.25);
    oldest.stamp = Timestamp::from_nanos(i64::MIN);
    let stats = integrator
        .integrate(&mut map, &oldest)
        .expect("integrates old observation");

    assert!(stats.rejected_stale_blocks > 0);
}

#[test]
fn geometry_curve_reduces_single_observation_weight_by_hand_value() {
    let obs_a = depth_observation(0.0_f32.max(f32::MIN_POSITIVE));
    let obs_b = depth_observation(0.5);
    let mut low_map = integration_map();
    let mut high_map = integration_map();
    let params = IntegratorParams {
        w_max: 64,
        w_provider: 10,
    };
    let curves = WeightCurves {
        geometry: LorentzCurve::Scale(scale(0.5)),
        ..WeightCurves::NEUTRAL
    };
    let mut low = CpuIntegrator::new(params).expect("valid integrator");
    let mut high = CpuIntegrator::new(params)
        .expect("valid integrator")
        .with_weight_curves(curves);
    low.integrate(&mut low_map, &obs_a).expect("integrates");
    high.integrate(&mut high_map, &obs_b).expect("integrates");
    let low_voxel = low_map
        .iter_sorted()
        .find_map(|(_, _, block)| {
            (0..512).find_map(|linear| {
                let index = auga_core::map::VoxelIndex::from_linear(linear)?;
                let voxel = block.voxel(index);
                (voxel.weight > 0).then_some(voxel)
            })
        })
        .expect("observed voxel");
    let high_voxel = high_map
        .iter_sorted()
        .find_map(|(_, _, block)| {
            (0..512).find_map(|linear| {
                let index = auga_core::map::VoxelIndex::from_linear(linear)?;
                let voxel = block.voxel(index);
                (voxel.weight > 0).then_some(voxel)
            })
        })
        .expect("observed voxel");
    assert_eq!(low_voxel.weight, 10);
    assert_eq!(high_voxel.weight, 5);
}

#[test]
fn pose_curve_uses_translational_covariance() {
    let obs = depth_observation_with(0.25, [0.25, 0.0, 0.0], 1.0);
    let mut map = integration_map();
    let mut integrator = CpuIntegrator::new(IntegratorParams {
        w_max: 64,
        w_provider: 10,
    })
    .expect("valid integrator")
    .with_weight_curves(WeightCurves {
        pose: LorentzCurve::Scale(scale(0.5)),
        ..WeightCurves::NEUTRAL
    });
    integrator.integrate(&mut map, &obs).expect("integrates");
    let weight = map
        .iter_sorted()
        .find_map(|(_, _, block)| {
            (0..512).find_map(|linear| {
                let index = auga_core::map::VoxelIndex::from_linear(linear)?;
                let voxel = block.voxel(index);
                (voxel.weight > 0).then_some(voxel.weight)
            })
        })
        .expect("observed voxel");
    assert_eq!(weight, 5);
}

#[test]
fn range_curve_uses_euclidean_pixel_ray_distance() {
    let obs = depth_observation_with(0.25, [0.0; 3], 1.0);
    let mut map = integration_map();
    let mut integrator = CpuIntegrator::new(IntegratorParams {
        w_max: 64,
        w_provider: 10,
    })
    .expect("valid integrator")
    .with_weight_curves(WeightCurves {
        range: LorentzCurve::Scale(scale(0.5)),
        ..WeightCurves::NEUTRAL
    });
    integrator.integrate(&mut map, &obs).expect("integrates");
    let weight = map
        .iter_sorted()
        .find_map(|(_, _, block)| {
            (0..512).find_map(|linear| {
                let index = auga_core::map::VoxelIndex::from_linear(linear)?;
                let voxel = block.voxel(index);
                (voxel.weight > 0).then_some(voxel.weight)
            })
        })
        .expect("observed voxel");
    assert_eq!(weight, 2);
}

#[test]
fn point_geometry_curve_projects_covariance_along_surface_normal() {
    let frame_covariance = Covariance6::from_row_major([0.0; 36]).expect("zero covariance");
    let mut position_rows = [0.0; 9];
    position_rows[8] = 0.25;
    let position_covariance =
        auga_core::Covariance3::from_row_major(position_rows).expect("position covariance");
    let obs = GeometryObs {
        provider: ProviderId::new(0),
        stamp: Timestamp::from_nanos(1),
        evidence: GeometryEvidence::OrientedSurfacePoints {
            xyz: Buf::from_vec(vec![[0.0, 0.0, 1.0]]),
            normals: Buf::from_vec(vec![[0.0, 0.0, 1.0]]),
            frame: FrameRef {
                instance: FrameInstance::World,
            },
            uncertainty: OrientedPointUncertainty {
                position_covariance: Buf::from_vec(vec![position_covariance]),
                normal_angular_std_dev: Buf::from_vec(vec![
                    PositiveFinite::new(0.01_f32).expect("positive"),
                ]),
                frame: FrameTransformUncertainty {
                    pose_covariance: frame_covariance,
                    calibration_covariance: frame_covariance,
                    stamp_std_dev: PositiveFinite::new(1e-6).expect("positive"),
                },
            },
        },
        validity: ValidityMask::from_bools(&[true]),
    };
    let mut map = integration_map();
    let mut integrator = CpuIntegrator::new(IntegratorParams {
        w_max: 64,
        w_provider: 10,
    })
    .expect("valid integrator")
    .with_weight_curves(WeightCurves {
        geometry: LorentzCurve::Scale(scale(0.5)),
        ..WeightCurves::NEUTRAL
    });
    integrator.integrate(&mut map, &obs).expect("integrates");
    let weight = map
        .iter_sorted()
        .find_map(|(_, _, block)| {
            (0..512).find_map(|linear| {
                let index = auga_core::map::VoxelIndex::from_linear(linear)?;
                let voxel = block.voxel(index);
                (voxel.weight > 0).then_some(voxel.weight)
            })
        })
        .expect("observed voxel");
    assert_eq!(weight, 5);
}

fn point_observation_with_position_covariance(
    covariances: Vec<auga_core::Covariance3>,
) -> GeometryObs {
    let frame_covariance = Covariance6::from_row_major([0.0; 36]).expect("zero covariance");
    GeometryObs {
        provider: ProviderId::new(0),
        stamp: Timestamp::from_nanos(1),
        evidence: GeometryEvidence::OrientedSurfacePoints {
            xyz: Buf::from_vec(vec![[0.35, 0.35, 0.35]]),
            normals: Buf::from_vec(vec![[0.0, 0.0, 1.0]]),
            frame: FrameRef {
                instance: FrameInstance::World,
            },
            uncertainty: OrientedPointUncertainty {
                position_covariance: Buf::from_vec(covariances),
                normal_angular_std_dev: Buf::from_vec(vec![
                    PositiveFinite::new(0.01_f32).expect("positive"),
                ]),
                frame: FrameTransformUncertainty {
                    pose_covariance: frame_covariance,
                    calibration_covariance: frame_covariance,
                    stamp_std_dev: PositiveFinite::new(1e-6).expect("positive"),
                },
            },
        },
        validity: ValidityMask::from_bools(&[true]),
    }
}

#[test]
fn faded_out_points_count_only_voxels_inside_the_influence_ball() {
    let mut covariance_rows = [0.0; 9];
    covariance_rows[8] = 1.0e6;
    let covariance =
        auga_core::Covariance3::from_row_major(covariance_rows).expect("position covariance");
    let obs = point_observation_with_position_covariance(vec![covariance]);
    let mut map = Map::new(MapParams {
        voxel_size: 0.1,
        truncation_voxels: 1.9,
        block_capacity: 32,
        bounds: None,
    })
    .expect("valid map");
    let mut integrator = CpuIntegrator::new(IntegratorParams {
        w_max: 64,
        w_provider: 10,
    })
    .expect("valid integrator")
    .with_weight_curves(WeightCurves {
        geometry: LorentzCurve::Scale(scale(0.5)),
        ..WeightCurves::NEUTRAL
    });

    let stats = integrator.integrate(&mut map, &obs).expect("integrates");

    // The point is voxel center (3,3,3) in one block. The 1.9-voxel radius
    // contains exactly the 3×3×3 centers with offsets in {-1,0,1}; even a
    // corner is only sqrt(3) voxels away. All 27 have zero curve weight;
    // every other block voxel lies outside the ball.
    assert_eq!(stats.faded_out_voxels, 27);
    assert_eq!(stats.fused_updates, 0);
}

#[test]
fn curve_rounding_to_zero_is_counted() {
    let obs = depth_observation(1_000.0);
    let mut map = integration_map();
    let mut integrator = CpuIntegrator::new(IntegratorParams {
        w_max: 64,
        w_provider: 1,
    })
    .expect("valid integrator")
    .with_weight_curves(WeightCurves {
        geometry: LorentzCurve::Scale(scale(0.5)),
        ..WeightCurves::NEUTRAL
    });
    let stats = integrator.integrate(&mut map, &obs).expect("integrates");
    assert!(stats.faded_out_voxels > 0);
    assert_eq!(stats.fused_updates, 0);
}

#[test]
fn two_active_factors_multiply_before_one_rounding() {
    // 0.5 · 0.2 = 0.1; 0.1 · 65536 = 6553.6, rounded to 6554.
    assert_eq!(product_q16(&[0.5, 0.2]), 6554);
    let curve = LorentzCurve::Scale(scale(0.5));
    assert_eq!(product_q16(&[curve.factor(0.5), curve.factor(1.0)]), 6554);
}

/// A depth observation whose range-σ buffer is shorter than its depth
/// buffer.
fn depth_observation_with_empty_range_sigma() -> GeometryObs {
    let mut obs = depth_observation(0.25);
    if let GeometryEvidence::DepthMap { uncertainty, .. } = &mut obs.evidence {
        uncertainty.range_std_dev = Buf::from_vec(Vec::new());
    }
    obs
}

#[test]
fn curves_that_do_not_read_range_sigma_accept_a_mismatched_sigma_buffer() {
    for curves in [
        WeightCurves::NEUTRAL,
        WeightCurves {
            pose: LorentzCurve::Scale(scale(0.5)),
            range: LorentzCurve::Scale(scale(0.5)),
            ..WeightCurves::NEUTRAL
        },
    ] {
        let mut map = integration_map();
        let mut integrator = CpuIntegrator::new(IntegratorParams {
            w_max: 64,
            w_provider: 10,
        })
        .expect("valid integrator")
        .with_weight_curves(curves);
        let stats = integrator
            .integrate(&mut map, &depth_observation_with_empty_range_sigma())
            .expect("range σ is not read, so its length is not checked");
        assert!(stats.fused_updates > 0, "{curves:?}");
    }
}

#[test]
fn an_active_geometry_curve_refuses_a_mismatched_sigma_buffer() {
    let mut map = integration_map();
    let mut integrator = CpuIntegrator::new(IntegratorParams {
        w_max: 64,
        w_provider: 10,
    })
    .expect("valid integrator")
    .with_weight_curves(WeightCurves {
        geometry: LorentzCurve::Scale(scale(0.5)),
        ..WeightCurves::NEUTRAL
    });
    let error = integrator
        .integrate(&mut map, &depth_observation_with_empty_range_sigma())
        .expect_err("geometry curve reads range σ");
    assert!(
        format!("{error:?}").contains("range uncertainty length != depth buffer length"),
        "{error:?}"
    );
}

#[test]
fn point_geometry_curve_requires_matching_position_covariance_but_neutral_accepts() {
    let obs = point_observation_with_position_covariance(Vec::new());
    let mut neutral_map = integration_map();
    let mut neutral = CpuIntegrator::new(IntegratorParams {
        w_max: 64,
        w_provider: 10,
    })
    .expect("valid integrator");
    let stats = neutral
        .integrate(&mut neutral_map, &obs)
        .expect("neutral curve does not read position covariance");
    assert!(stats.fused_updates > 0);

    let mut active_map = integration_map();
    let mut active = CpuIntegrator::new(IntegratorParams {
        w_max: 64,
        w_provider: 10,
    })
    .expect("valid integrator")
    .with_weight_curves(WeightCurves {
        geometry: LorentzCurve::Scale(scale(0.5)),
        ..WeightCurves::NEUTRAL
    });
    let error = active
        .integrate(&mut active_map, &obs)
        .expect_err("active geometry curve reads point covariance");
    assert!(
        format!("{error:?}").contains("position uncertainty length != point count"),
        "{error:?}"
    );
}

fn point_observation() -> GeometryObs {
    point_observation_with_position_covariance(vec![
        auga_core::Covariance3::from_row_major([0.0; 9]).expect("zero covariance"),
    ])
}

fn ray_observation(confidence: f64) -> GeometryObs {
    let mut obs = point_observation();
    let GeometryEvidence::OrientedSurfacePoints {
        frame, uncertainty, ..
    } = obs.evidence
    else {
        unreachable!("point fixture");
    };
    obs.evidence = GeometryEvidence::FreeSpaceRays {
        rays: Buf::from_vec(vec![
            RaySegment::new([0.35, 0.35, 1.05], [0.35, 0.35, 0.15]).expect("finite ray"),
        ]),
        frame,
        uncertainty: RayUncertainty {
            confidence: Buf::from_vec(vec![Probability::new(confidence).expect("probability")]),
            frame: uncertainty.frame,
        },
    };
    obs
}

fn frame_uncertainty_mut(obs: &mut GeometryObs) -> &mut FrameTransformUncertainty {
    match &mut obs.evidence {
        GeometryEvidence::DepthMap { uncertainty, .. } => &mut uncertainty.view,
        GeometryEvidence::OrientedSurfacePoints { uncertainty, .. } => &mut uncertainty.frame,
        GeometryEvidence::FreeSpaceRays { uncertainty, .. } => &mut uncertainty.frame,
        GeometryEvidence::Normals { .. } => unreachable!("supported fixtures only"),
    }
}

fn fuse_weight_fixture(
    obs: &GeometryObs,
    curves: WeightCurves,
    carve: bool,
) -> (Map, IntegrateStats) {
    fuse_weight_fixture_with_weight(obs, curves, carve, 13)
}

fn fuse_weight_fixture_with_weight(
    obs: &GeometryObs,
    curves: WeightCurves,
    carve: bool,
    w_provider: u16,
) -> (Map, IntegrateStats) {
    let mut map = integration_map();
    let mut integrator = CpuIntegrator::with_response(
        IntegratorParams {
            w_max: u16::MAX,
            w_provider,
        },
        ResponseParams {
            carve,
            ..ResponseParams::NEUTRAL
        },
    )
    .expect("valid integrator")
    .with_weight_curves(curves);
    let stats = integrator.integrate(&mut map, obs).expect("integrates");
    (map, stats)
}

fn assert_fused_weight(map: &Map, stats: IntegrateStats, expected: u16) {
    let weights: Vec<_> = map
        .iter_sorted()
        .flat_map(|(_, _, block)| {
            (0..512).filter_map(|linear| {
                let weight = block
                    .voxel(auga_core::map::VoxelIndex::from_linear(linear)?)
                    .weight;
                (weight > 0).then_some(weight)
            })
        })
        .collect();
    if expected == 0 {
        assert!(weights.is_empty());
        assert_eq!(stats.fused_updates, 0);
        assert!(stats.faded_out_voxels > 0);
    } else {
        assert!(!weights.is_empty());
        assert!(stats.fused_updates > 0);
        assert!(
            weights.iter().all(|weight| *weight == expected),
            "{weights:?}"
        );
    }
}

#[test]
fn normal_angle_curve_multiplies_point_weight_by_hand_q16() {
    let mut obs = point_observation();
    for (sigma, expected) in [(0.5_f32, 7), (f32::MAX, 0)] {
        if let GeometryEvidence::OrientedSurfacePoints { uncertainty, .. } = &mut obs.evidence {
            uncertainty.normal_angular_std_dev = Buf::from_vec(vec![
                PositiveFinite::new(sigma).expect("valid test fixture"),
            ]);
        }
        // a(0.5) at scale 0.5 = 1/2, Q16 = 32768; rnd(13/2) = 7.
        // At f32::MAX the factor rounds to zero.
        let (map, stats) = fuse_weight_fixture(
            &obs,
            WeightCurves {
                normal_angle: LorentzCurve::Scale(scale(0.5)),
                ..WeightCurves::NEUTRAL
            },
            false,
        );
        assert_fused_weight(&map, stats, expected);
    }
}

#[test]
fn new_factors_preserve_full_q16_precision_in_fused_weights() {
    let mut points = point_observation();
    if let GeometryEvidence::OrientedSurfacePoints { uncertainty, .. } = &mut points.evidence {
        uncertainty.normal_angular_std_dev =
            Buf::from_vec(vec![PositiveFinite::new(0.5_f32).expect("positive sigma")]);
    }
    for mut obs in [points, ray_observation(0.5)] {
        let mut rows = [0.0; 36];
        rows[0] = 1.0;
        frame_uncertainty_mut(&mut obs).pose_covariance =
            Covariance6::from_row_major(rows).expect("valid covariance");
        // Pose m(1) at scale 0.5 = 0.2; normal/confidence factor = 0.5.
        // Product 0.1 rounds to Q16 = 6554. With provider weight 65535:
        // rnd(65535 * 6554 / 65536) = 6554.
        let curves = WeightCurves {
            pose: LorentzCurve::Scale(scale(0.5)),
            normal_angle: LorentzCurve::Scale(scale(0.5)),
            ray_confidence: ConfidenceCurve::Linear,
            ..WeightCurves::NEUTRAL
        };
        let (map, stats) = fuse_weight_fixture_with_weight(&obs, curves, true, u16::MAX);
        assert_fused_weight(&map, stats, 6554);

        // Timestamp motion: sqrt(1² + (2 * 1)²) = sqrt(5), scale 1,
        // m = 1/6; Q16 = 10923; rnd(65535 * 10923 / 65536) = 10923.
        frame_uncertainty_mut(&mut obs).stamp_std_dev = scale(1.0);
        let (map, stats) = fuse_weight_fixture_with_weight(
            &obs,
            WeightCurves {
                pose: LorentzCurve::Scale(scale(1.0)),
                stamp_speed: Some(scale(2.0)),
                ..WeightCurves::NEUTRAL
            },
            true,
            u16::MAX,
        );
        assert_fused_weight(&map, stats, 10923);
    }
}

#[test]
fn ray_confidence_and_pose_multiply_before_one_q16_rounding() {
    for carve in [false, true] {
        for (confidence, pose_active, expected) in [
            (0.5, false, 7),
            (1.0, true, 7),
            (0.5, true, 3),
            (0.0, false, 0),
        ] {
            let mut obs = ray_observation(confidence);
            let mut pose_rows = [0.0; 36];
            pose_rows[0] = 0.25;
            frame_uncertainty_mut(&mut obs).pose_covariance =
                Covariance6::from_row_major(pose_rows).expect("valid test fixture");
            // Pose factor = 1/2. Combined factor = 1/4 (Q16 = 16384)
            // at confidence 1/2; rnd(13/4) = 3, rather than two roundings.
            let (map, stats) = fuse_weight_fixture(
                &obs,
                WeightCurves {
                    pose: if pose_active {
                        LorentzCurve::Scale(scale(0.5))
                    } else {
                        LorentzCurve::NEUTRAL
                    },
                    ray_confidence: ConfidenceCurve::Linear,
                    ..WeightCurves::NEUTRAL
                },
                carve,
            );
            assert_fused_weight(&map, stats, expected);
        }
    }
}

#[test]
fn timestamp_motion_reaches_depth_points_and_rays_and_none_omits_it() {
    for mut obs in [
        depth_observation(0.25),
        point_observation(),
        ray_observation(1.0),
    ] {
        let frame = frame_uncertainty_mut(&mut obs);
        let mut pose_rows = [0.0; 36];
        pose_rows[0] = 9.0;
        frame.pose_covariance = Covariance6::from_row_major(pose_rows).expect("valid test fixture");
        frame.stamp_std_dev = scale(2.0);
        for (stamp_speed, expected) in [(None, 10), (Some(scale(2.0)), 7)] {
            // No bound: σ = 3, m = 25/34, Q16 = 48188, rnd(13*m) = 10.
            // v = 2, σ_t = 2: σ_eff = sqrt(3² + 4²) = 5;
            // at scale 5, m = 1/2, Q16 = 32768, rnd(13*m) = 7.
            let (map, stats) = fuse_weight_fixture(
                &obs,
                WeightCurves {
                    pose: LorentzCurve::Scale(scale(5.0)),
                    stamp_speed,
                    ..WeightCurves::NEUTRAL
                },
                true,
            );
            assert_fused_weight(&map, stats, expected);
        }
        let (map, stats) = fuse_weight_fixture(
            &obs,
            WeightCurves {
                pose: LorentzCurve::Scale(scale(5.0)),
                stamp_speed: Some(scale(f64::MAX)),
                ..WeightCurves::NEUTRAL
            },
            true,
        );
        assert_fused_weight(&map, stats, 0);
    }
}

#[test]
fn normal_angle_and_pose_factors_share_one_rounding() {
    let mut obs = point_observation();
    if let GeometryEvidence::OrientedSurfacePoints { uncertainty, .. } = &mut obs.evidence {
        uncertainty.normal_angular_std_dev = Buf::from_vec(vec![
            PositiveFinite::new(0.5_f32).expect("valid test fixture"),
        ]);
        let mut rows = [0.0; 36];
        rows[0] = 0.25;
        uncertainty.frame.pose_covariance =
            Covariance6::from_row_major(rows).expect("valid test fixture");
    }
    // 1/2 * 1/2 = 1/4; Q16 = 16384; rnd(13/4) = 3.
    let (map, stats) = fuse_weight_fixture(
        &obs,
        WeightCurves {
            normal_angle: LorentzCurve::Scale(scale(0.5)),
            pose: LorentzCurve::Scale(scale(0.5)),
            ..WeightCurves::NEUTRAL
        },
        false,
    );
    assert_fused_weight(&map, stats, 3);
}

#[test]
fn neutral_new_terms_preserve_bytes_even_with_other_curves_active() {
    for mut obs in [
        depth_observation(0.25),
        point_observation(),
        ray_observation(1.0),
    ] {
        let mut changed = obs.clone();
        frame_uncertainty_mut(&mut changed).stamp_std_dev = scale(f64::MAX);
        match &mut changed.evidence {
            GeometryEvidence::OrientedSurfacePoints { uncertainty, .. } => {
                uncertainty.normal_angular_std_dev = Buf::from_vec(Vec::new());
            }
            GeometryEvidence::FreeSpaceRays { uncertainty, .. } => {
                uncertainty.confidence = Buf::from_vec(Vec::new());
            }
            _ => {}
        }
        for curves in [
            WeightCurves::NEUTRAL,
            WeightCurves {
                pose: LorentzCurve::Scale(scale(0.5)),
                geometry: LorentzCurve::Scale(scale(0.5)),
                ..WeightCurves::NEUTRAL
            },
        ] {
            let (base, base_stats) = fuse_weight_fixture(&obs, curves, true);
            let (changed_map, changed_stats) = fuse_weight_fixture(&changed, curves, true);
            assert!(base_stats.fused_updates > 0);
            assert_eq!(base_stats, changed_stats);
            assert_eq!(base.state_hash(), changed_map.state_hash());
        }
        // A speed bound alone has no effect with a neutral pose curve.
        frame_uncertainty_mut(&mut obs).stamp_std_dev = scale(f64::MAX);
        let (base, base_stats) = fuse_weight_fixture(&obs, WeightCurves::NEUTRAL, true);
        let (bound, bound_stats) = fuse_weight_fixture(
            &obs,
            WeightCurves {
                stamp_speed: Some(scale(f64::MAX)),
                ..WeightCurves::NEUTRAL
            },
            true,
        );
        assert_eq!(base_stats, bound_stats);
        assert_eq!(base.state_hash(), bound.state_hash());
    }
}

#[test]
fn new_uncertainty_lengths_are_checked_only_for_their_active_curve() {
    for length in [0, 2] {
        let mut points = point_observation();
        if let GeometryEvidence::OrientedSurfacePoints { uncertainty, .. } = &mut points.evidence {
            uncertainty.normal_angular_std_dev =
                Buf::from_vec(vec![
                    PositiveFinite::new(0.5_f32)
                        .expect("valid test fixture");
                    length
                ]);
        }
        let mut rays = ray_observation(1.0);
        if let GeometryEvidence::FreeSpaceRays { uncertainty, .. } = &mut rays.evidence {
            uncertainty.confidence = Buf::from_vec(vec![
                Probability::new(1.0)
                    .expect("valid test fixture");
                length
            ]);
        }
        for (obs, curves, what) in [
            (
                points,
                WeightCurves {
                    normal_angle: LorentzCurve::Scale(scale(0.5)),
                    ..WeightCurves::NEUTRAL
                },
                "normal angular uncertainty length != point count",
            ),
            (
                rays,
                WeightCurves {
                    ray_confidence: ConfidenceCurve::Linear,
                    ..WeightCurves::NEUTRAL
                },
                "confidence length != ray count",
            ),
        ] {
            let mut map = integration_map();
            let before = map.state_hash();
            let mut integrator = CpuIntegrator::new(IntegratorParams {
                w_max: 64,
                w_provider: 13,
            })
            .expect("valid test fixture")
            .with_weight_curves(curves);
            assert_eq!(
                integrator.integrate(&mut map, &obs),
                Err(IntegrateError::MalformedEvidence { what })
            );
            assert_eq!(map.state_hash(), before);
            assert!(map.is_empty());
            let (map, stats) = fuse_weight_fixture(&obs, WeightCurves::NEUTRAL, true);
            assert_fused_weight(&map, stats, 13);
        }
    }
}
