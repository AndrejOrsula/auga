use core::num::NonZeroU8;

use auga_core::PositiveFinite;
use auga_core::map::{Map, MapParams};
use auga_core::{
    Buf, Covariance6, DepthUncertainty, FrameInstance, FrameRef, FrameTransformUncertainty,
    GeometryEvidence, GeometryObs, Intrinsics, OrientedPointUncertainty, Pose, ProviderId,
    Rotation, Sensor, SourceId, Timestamp, ValidityMask, World,
};
use auga_fusion::cpu::{CpuIntegrator, IntegratorParams};
use auga_fusion::response::{RESP_ONE, apply_factor_q16};
use auga_fusion::weights::product_q16;
use auga_fusion::{IncidenceCurve, LorentzCurve, WeightCurves};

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
    assert_eq!(WeightCurves::default(), WeightCurves::NEUTRAL);
    assert!(WeightCurves::default().is_neutral());
    assert_eq!(apply_factor_q16(1234, RESP_ONE), 1234);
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
