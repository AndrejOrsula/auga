use auga_core::map::{Map, MapParams};
use auga_core::{
    Buf, Covariance6, DemCell, DemColumn, DepthBuf, Duration, FrameTransformUncertainty,
    GeometryEvidence, GeometryProvider, Intrinsics, Payload, PositiveFinite, ProviderBatch,
    ProviderError, ProviderId, ResolvedView, Rotation, Sensor, SourceId, Timestamp, ValidityMask,
    World,
};
use auga_fusion::{
    RgbdCalibration, RgbdProvider,
    cpu::{CpuIntegrator, IntegratorParams},
    dem::{DemSigmaInputs, DemView, DemViewParams},
};

fn intrinsics(width: u32, height: u32) -> Intrinsics {
    Intrinsics::new(
        width,
        height,
        PositiveFinite::new(100.0).expect("positive focal length"),
        PositiveFinite::new(100.0).expect("positive focal length"),
        f64::from(width) / 2.0,
        f64::from(height) / 2.0,
    )
    .expect("valid intrinsics")
}

fn uncertainty() -> FrameTransformUncertainty {
    let mut pose_covariance = [0.0; 36];
    let mut calibration_covariance = [0.0; 36];
    for diagonal in 0..6 {
        pose_covariance[diagonal * 6 + diagonal] = 1e-4;
        calibration_covariance[diagonal * 6 + diagonal] = 2e-4;
    }
    FrameTransformUncertainty {
        pose_covariance: Covariance6::from_row_major(pose_covariance)
            .expect("valid pose covariance"),
        calibration_covariance: Covariance6::from_row_major(calibration_covariance)
            .expect("valid calibration covariance"),
        stamp_std_dev: PositiveFinite::new(0.002).expect("positive timestamp error"),
    }
}

fn view(source: SourceId, stamp: Timestamp, intr: Option<Intrinsics>) -> ResolvedView {
    ResolvedView {
        source,
        stamp,
        view: auga_core::Pose::<Sensor, World>::identity(source, ()),
        uncertainty: uncertainty(),
        intrinsics: intr,
        // This in-memory RGB-D fixture models a global-shutter camera.
        shutter: auga_core::Shutter::Global,
    }
}

fn calibration(baseline: f64, disparity_noise: f64) -> RgbdCalibration {
    RgbdCalibration::new(
        "calibration-7".to_owned(),
        PositiveFinite::new(baseline).expect("positive baseline"),
        PositiveFinite::new(disparity_noise).expect("positive disparity noise"),
        "measured fixture values".to_owned(),
    )
    .expect("complete calibration")
}

fn depth(width: u32, height: u32, values: Vec<f32>, flags: &[bool]) -> DepthBuf {
    DepthBuf::new(
        width,
        height,
        Buf::from_vec(values),
        ValidityMask::from_bools(flags),
    )
    .expect("consistent depth fixture")
}

fn run(
    depths: Vec<f32>,
    flags: &[bool],
    source: SourceId,
    stamp: Timestamp,
    intr: Option<Intrinsics>,
) -> Result<Vec<auga_core::GeometryObs>, ProviderError> {
    let mut provider = RgbdProvider::new(ProviderId::new(2), source, calibration(0.2, 0.5));
    provider.produce(ProviderBatch::new(
        vec![auga_core::Observation {
            source,
            seq: 3,
            stamp,
            payload: Payload::Depth(depth(5, 1, depths, flags)),
        }],
        vec![view(source, stamp, intr)],
    ))
}

#[test]
fn preserves_invalid_pixels_and_computes_axial_stereo_sigma() {
    let source = SourceId::new(5);
    let stamp = Timestamp::from_nanos(123_456);
    let obs = run(
        vec![2.0, 0.0, f32::NAN, -1.0, 3.0],
        &[true, true, true, true, true],
        source,
        stamp,
        Some(
            Intrinsics::new(
                5,
                1,
                PositiveFinite::new(200.0).expect("positive x focal length"),
                PositiveFinite::new(100.0).expect("positive y focal length"),
                2.5,
                0.5,
            )
            .expect("valid unequal-focal intrinsics"),
        ),
    )
    .expect("valid depth frame")
    .remove(0);
    assert_eq!(obs.stamp, stamp);
    assert_eq!(obs.provider, ProviderId::new(2));
    for (index, expected) in [true, false, false, false, true].into_iter().enumerate() {
        assert_eq!(obs.validity.get(index), Some(expected));
    }
    let GeometryEvidence::DepthMap {
        depth,
        uncertainty: depth_uncertainty,
        view: out_view,
        ..
    } = obs.evidence
    else {
        panic!("provider emits DepthMap")
    };
    assert_eq!(depth.as_slice()[0], 2.0);
    assert!(depth.as_slice()[1].is_nan());
    assert!(depth.as_slice()[2].is_nan());
    assert!(depth.as_slice()[3].is_nan());
    assert_eq!(
        depth_uncertainty.range_std_dev.as_slice()[1].get(),
        f32::MAX
    );
    // σ = 2²·0.5 / (fx=200·0.2) = 0.05 m; fy is deliberately 100.
    assert!((depth_uncertainty.range_std_dev.as_slice()[0].get() - 0.05).abs() < 1e-7);
    let expected_view_uncertainty = uncertainty();
    assert_ne!(
        expected_view_uncertainty.pose_covariance,
        expected_view_uncertainty.calibration_covariance
    );
    assert_eq!(depth_uncertainty.view, expected_view_uncertainty);
    assert_eq!(
        out_view.from_instance(),
        auga_core::FrameInstance::Sensor(source)
    );
}

#[test]
fn rejects_negative_depth_with_input_mask_true() {
    // Include a second valid pixel because frames with no usable sample are rejected.
    let source = SourceId::new(5);
    let stamp = Timestamp::from_nanos(123);
    let mut provider = provider(source);
    let result = provider
        .produce(ProviderBatch::new(
            vec![observation(
                source,
                stamp,
                Payload::Depth(depth(2, 1, vec![-1.0, 2.0], &[true, true])),
            )],
            vec![view(source, stamp, Some(intrinsics(2, 1)))],
        ))
        .expect("valid second pixel keeps frame accepted");
    let geometry = result.first().expect("one output geometry");
    assert_eq!(geometry.validity.get(0), Some(false));
    let GeometryEvidence::DepthMap { depth, .. } = &geometry.evidence else {
        panic!("DepthMap expected")
    };
    assert!(depth.as_slice()[0].is_nan());
}

#[test]
fn rejects_zero_depth_with_input_mask_true() {
    // Include a second valid pixel because frames with no usable sample are rejected.
    let source = SourceId::new(5);
    let stamp = Timestamp::from_nanos(123);
    let mut provider = provider(source);
    let result = provider
        .produce(ProviderBatch::new(
            vec![observation(
                source,
                stamp,
                Payload::Depth(depth(2, 1, vec![0.0, 2.0], &[true, true])),
            )],
            vec![view(source, stamp, Some(intrinsics(2, 1)))],
        ))
        .expect("valid second pixel keeps frame accepted");
    let geometry = result.first().expect("one output geometry");
    assert_eq!(geometry.validity.get(0), Some(false));
    let GeometryEvidence::DepthMap { depth, .. } = &geometry.evidence else {
        panic!("DepthMap expected")
    };
    assert!(depth.as_slice()[0].is_nan());
}

#[test]
fn rejects_non_finite_depth_with_input_mask_true() {
    // Include a second valid pixel because frames with no usable sample are rejected.
    let source = SourceId::new(5);
    let stamp = Timestamp::from_nanos(123);
    let mut provider = provider(source);
    let result = provider
        .produce(ProviderBatch::new(
            vec![observation(
                source,
                stamp,
                Payload::Depth(depth(2, 1, vec![f32::INFINITY, 2.0], &[true, true])),
            )],
            vec![view(source, stamp, Some(intrinsics(2, 1)))],
        ))
        .expect("valid second pixel keeps frame accepted");
    let geometry = result.first().expect("one output geometry");
    assert_eq!(geometry.validity.get(0), Some(false));
    let GeometryEvidence::DepthMap { depth, .. } = &geometry.evidence else {
        panic!("DepthMap expected")
    };
    assert!(depth.as_slice()[0].is_nan());
}

#[test]
fn sigma_scales_quadratically_with_depth_and_inversely_with_baseline() {
    let source = SourceId::new(5);
    let stamp = Timestamp::ORIGIN;
    let run_sigma = |baseline, z| {
        let mut provider =
            RgbdProvider::new(ProviderId::new(2), source, calibration(baseline, 0.5));
        let result = provider
            .produce(ProviderBatch::new(
                vec![auga_core::Observation {
                    source,
                    seq: 0,
                    stamp,
                    payload: Payload::Depth(depth(1, 1, vec![z], &[true])),
                }],
                vec![view(source, stamp, Some(intrinsics(1, 1)))],
            ))
            .expect("valid one-pixel frame");
        let GeometryEvidence::DepthMap { uncertainty, .. } = &result[0].evidence else {
            panic!("DepthMap expected")
        };
        uncertainty.range_std_dev.as_slice()[0].get()
    };
    let sigma_1 = run_sigma(0.2, 1.0);
    let sigma_2 = run_sigma(0.2, 2.0);
    let sigma_double_baseline = run_sigma(0.4, 1.0);
    assert!((sigma_2 / sigma_1 - 4.0).abs() < 1e-6);
    assert!((sigma_double_baseline / sigma_1 - 0.5).abs() < 1e-6);
}

#[test]
fn sigma_formula_avoids_overflowing_intermediate_products() {
    let source = SourceId::new(5);
    let stamp = Timestamp::ORIGIN;
    let baseline = PositiveFinite::new(1.0e40).expect("finite baseline");
    let noise = PositiveFinite::new(1.0e300).expect("finite disparity noise");
    let calibration = RgbdCalibration::new(
        "extreme-scale".to_owned(),
        baseline,
        noise,
        "independent arithmetic fixture".to_owned(),
    )
    .expect("calibration");
    let fx = PositiveFinite::new(1.0e300).expect("finite focal length");
    let fy = PositiveFinite::new(1.0).expect("finite focal length");
    let intr = Intrinsics::new(1, 1, fx, fy, 0.5, 0.5).expect("intrinsics");
    let mut provider = RgbdProvider::new(ProviderId::new(2), source, calibration);
    let result = provider
        .produce(ProviderBatch::new(
            vec![observation(
                source,
                stamp,
                Payload::Depth(depth(1, 1, vec![1.0e20_f32], &[true])),
            )],
            vec![view(source, stamp, Some(intr))],
        ))
        .expect("rescaled finite uncertainty");
    let GeometryEvidence::DepthMap { uncertainty, .. } = &result[0].evidence else {
        panic!("DepthMap expected")
    };
    let sigma = uncertainty.range_std_dev.as_slice()[0].get();
    assert!((sigma - 1.0).abs() <= 1.0e-6, "sigma {sigma}");
}

#[test]
fn sigma_survives_an_underflowing_ratio_times_an_overflowing_ratio() {
    // z / baseline = 1e-30 / 1e300 underflows f64 to 0 while noise / fx =
    // 1e300 / 1e-30 overflows to infinity, so the direct product is 0 · ∞ =
    // NaN. By hand, σ = z² · noise / (fx · baseline) = 1e-60 · 1e300 /
    // (1e-30 · 1e300) = 1e-30, well inside f32's range.
    let source = SourceId::new(5);
    let stamp = Timestamp::ORIGIN;
    let calibration = RgbdCalibration::new(
        "underflow-times-overflow".to_owned(),
        PositiveFinite::new(1.0e300).expect("finite baseline"),
        PositiveFinite::new(1.0e300).expect("finite disparity noise"),
        "independent arithmetic fixture".to_owned(),
    )
    .expect("calibration");
    let fx = PositiveFinite::new(1.0e-30).expect("finite focal length");
    let fy = PositiveFinite::new(1.0).expect("finite focal length");
    let intr = Intrinsics::new(1, 1, fx, fy, 0.5, 0.5).expect("intrinsics");
    let mut provider = RgbdProvider::new(ProviderId::new(2), source, calibration);
    let result = provider
        .produce(ProviderBatch::new(
            vec![observation(
                source,
                stamp,
                Payload::Depth(depth(1, 1, vec![1.0e-30_f32], &[true])),
            )],
            vec![view(source, stamp, Some(intr))],
        ))
        .expect("σ inside f32 range despite out-of-range intermediates");
    let GeometryEvidence::DepthMap { uncertainty, .. } = &result[0].evidence else {
        panic!("DepthMap expected")
    };
    let sigma = f64::from(uncertainty.range_std_dev.as_slice()[0].get());
    assert!((sigma / 1.0e-30 - 1.0).abs() <= 1.0e-6, "sigma {sigma}");
}

fn observation(source: SourceId, stamp: Timestamp, payload: Payload) -> auga_core::Observation {
    auga_core::Observation {
        source,
        seq: 0,
        stamp,
        payload,
    }
}

fn one_pixel_depth() -> Payload {
    Payload::Depth(depth(1, 1, vec![2.0], &[true]))
}

fn provider(source: SourceId) -> RgbdProvider {
    RgbdProvider::new(ProviderId::new(2), source, calibration(0.2, 0.5))
}

#[test]
fn demand_uses_configured_source_and_self_paced_cadence() {
    let source = SourceId::new(5);
    let demand = provider(source).demand();

    assert_eq!(demand.sources, vec![source]);
    assert_eq!(demand.cadence_hz, None);
}

#[test]
fn rejects_source_mismatched_view() {
    let source = SourceId::new(5);
    let stamp = Timestamp::from_nanos(9);
    let mut provider = provider(source);
    let result = provider.produce(ProviderBatch::new(
        vec![observation(source, stamp, one_pixel_depth())],
        vec![view(SourceId::new(6), stamp, Some(intrinsics(1, 1)))],
    ));
    assert!(matches!(result, Err(ProviderError::MissingInput(_))));
}

#[test]
fn rejects_stamp_mismatched_view() {
    let source = SourceId::new(5);
    let stamp = Timestamp::from_nanos(9);
    let mut provider = provider(source);
    let result = provider.produce(ProviderBatch::new(
        vec![observation(source, stamp, one_pixel_depth())],
        vec![view(
            source,
            Timestamp::from_nanos(10),
            Some(intrinsics(1, 1)),
        )],
    ));
    assert!(matches!(result, Err(ProviderError::MissingInput(_))));
}

#[test]
fn rejects_missing_intrinsics() {
    let source = SourceId::new(5);
    let stamp = Timestamp::from_nanos(9);
    let mut provider = provider(source);
    let result = provider.produce(ProviderBatch::new(
        vec![observation(source, stamp, one_pixel_depth())],
        vec![view(source, stamp, None)],
    ));
    assert!(matches!(result, Err(ProviderError::MissingInput(_))));
}

#[test]
fn rejects_depth_intrinsics_dimension_mismatch() {
    let source = SourceId::new(5);
    let stamp = Timestamp::from_nanos(9);
    let mut provider = provider(source);
    let result = provider.produce(ProviderBatch::new(
        vec![observation(source, stamp, one_pixel_depth())],
        vec![view(source, stamp, Some(intrinsics(2, 1)))],
    ));
    assert!(matches!(result, Err(ProviderError::Failed(_))));
}

#[test]
fn rejects_non_depth_payload() {
    let source = SourceId::new(5);
    let stamp = Timestamp::from_nanos(9);
    let mut provider = provider(source);
    let result = provider.produce(ProviderBatch::new(
        vec![observation(
            source,
            stamp,
            Payload::Image(
                auga_core::ImageBuf::new(
                    1,
                    1,
                    auga_core::PixelFormat::Mono8,
                    Buf::from_vec(vec![0]),
                )
                .expect("valid image"),
            ),
        )],
        vec![view(source, stamp, Some(intrinsics(1, 1)))],
    ));
    assert!(matches!(result, Err(ProviderError::Failed(_))));
}

#[test]
fn rejects_frame_with_no_valid_pixels() {
    let source = SourceId::new(5);
    let stamp = Timestamp::from_nanos(9);
    let mut provider = provider(source);
    let result = provider.produce(ProviderBatch::new(
        vec![observation(
            source,
            stamp,
            Payload::Depth(depth(1, 1, vec![0.0], &[true])),
        )],
        vec![view(source, stamp, Some(intrinsics(1, 1)))],
    ));
    assert!(matches!(result, Err(ProviderError::Failed(_))));
}

#[test]
fn rejects_view_pose_for_different_sensor_instance() {
    let source = SourceId::new(5);
    let stamp = Timestamp::from_nanos(9);
    let mut provider = provider(source);
    let mut mismatched = view(source, stamp, Some(intrinsics(1, 1)));
    mismatched.view = auga_core::Pose::<Sensor, World>::identity(SourceId::new(6), ());
    let result = provider.produce(ProviderBatch::new(
        vec![observation(source, stamp, one_pixel_depth())],
        vec![mismatched],
    ));
    assert!(matches!(result, Err(ProviderError::Failed(_))));
}

#[test]
fn rejects_ambiguous_matching_views() {
    let source = SourceId::new(5);
    let stamp = Timestamp::from_nanos(9);
    let mut provider = provider(source);
    let result = provider.produce(ProviderBatch::new(
        vec![observation(source, stamp, one_pixel_depth())],
        vec![
            view(source, stamp, Some(intrinsics(1, 1))),
            view(source, stamp, Some(intrinsics(1, 1))),
        ],
    ));
    assert!(matches!(result, Err(ProviderError::Failed(_))));
}

#[test]
fn calibration_requires_reference_and_provenance() {
    let positive = PositiveFinite::new(0.1).expect("positive value");
    assert_eq!(
        RgbdCalibration::new(" ".to_owned(), positive, positive, "measured".to_owned()),
        Err(auga_fusion::RgbdCalibrationError::EmptyReference)
    );
    assert_eq!(
        RgbdCalibration::new("cal".to_owned(), positive, positive, " ".to_owned()),
        Err(auga_fusion::RgbdCalibrationError::EmptyProvenance)
    );
}

#[test]
fn copies_the_resolved_sensor_pose() {
    let source = SourceId::new(5);
    let stamp = Timestamp::from_nanos(42);
    let moved = auga_core::Pose::<Sensor, World>::from_parts(
        source,
        (),
        [1.0, 2.0, 3.0],
        Rotation::identity(),
    )
    .expect("finite pose");
    let resolved = ResolvedView {
        source,
        stamp,
        view: moved,
        uncertainty: uncertainty(),
        intrinsics: Some(intrinsics(1, 1)),
        // This synthetic RGB-D view has a global shutter.
        shutter: auga_core::Shutter::Global,
    };
    let mut provider = RgbdProvider::new(ProviderId::new(2), source, calibration(0.2, 0.5));
    let result = provider
        .produce(ProviderBatch::new(
            vec![auga_core::Observation {
                source,
                seq: 1,
                stamp,
                payload: Payload::Depth(depth(1, 1, vec![2.0], &[true])),
            }],
            vec![resolved],
        ))
        .expect("valid frame");
    let GeometryEvidence::DepthMap {
        view,
        depth,
        intrinsics,
        ..
    } = &result[0].evidence
    else {
        panic!("DepthMap expected")
    };
    assert_eq!(view.translation(), [1.0, 2.0, 3.0]);
    let z = f64::from(depth.as_slice()[0]);
    let point_sensor = [
        (0.5 - intrinsics.cx()) / intrinsics.fx() * z,
        (0.5 - intrinsics.cy()) / intrinsics.fy() * z,
        z,
    ];
    let point_world = view.transform_point(point_sensor);
    assert_eq!(point_world, [1.0, 2.0, 5.0]);
}

fn assert_tilted_plane_round_trip(rotation: Rotation, translation: [f64; 3]) {
    let source = SourceId::new(5);
    let stamp = Timestamp::from_nanos(42);
    let intr = intrinsics(8, 6);
    let pose = auga_core::Pose::<Sensor, World>::from_parts(source, (), translation, rotation)
        .expect("finite pose");
    // Plane n·p = d is tilted in both image axes, so it tests axial depth
    // reconstruction away from a fronto-parallel special case.
    let normal = [0.23, -0.17, 1.0];
    let plane_d = 3.0;
    let mut depths = Vec::new();
    for v in 0..intr.height() {
        for u in 0..intr.width() {
            let ray_sensor = [
                (f64::from(u) + 0.5 - intr.cx()) / intr.fx(),
                (f64::from(v) + 0.5 - intr.cy()) / intr.fy(),
                1.0,
            ];
            let ray_world = pose.transform_vector(ray_sensor);
            let numerator = plane_d
                - normal
                    .iter()
                    .zip(pose.translation())
                    .map(|(n, o)| n * o)
                    .sum::<f64>();
            let denominator = normal
                .iter()
                .zip(ray_world)
                .map(|(n, d)| n * d)
                .sum::<f64>();
            let z = numerator / denominator;
            assert!(
                z.is_finite() && z > 0.0,
                "plane must be in front of every pixel"
            );
            depths.push(z as f32);
        }
    }

    let mut provider = provider(source);
    let result = provider
        .produce(ProviderBatch::new(
            vec![observation(
                source,
                stamp,
                Payload::Depth(depth(
                    intr.width(),
                    intr.height(),
                    depths,
                    &vec![true; (intr.width() * intr.height()) as usize],
                )),
            )],
            vec![ResolvedView {
                source,
                stamp,
                view: pose,
                uncertainty: uncertainty(),
                intrinsics: Some(intr),
                // The synthetic RGB-D fixture has a global shutter.
                shutter: auga_core::Shutter::Global,
            }],
        ))
        .expect("plane frame converts");
    let geometry = result.first().expect("one output geometry");
    let GeometryEvidence::DepthMap {
        depth,
        intrinsics,
        view,
        ..
    } = &geometry.evidence
    else {
        panic!("DepthMap expected")
    };
    let max_depth = depth
        .as_slice()
        .iter()
        .copied()
        .map(f64::from)
        .fold(0.0_f64, f64::max);
    let normal_norm = normal
        .iter()
        .map(|component| component * component)
        .sum::<f64>()
        .sqrt();
    // Stored axial z is rounded to f32, whose absolute rounding error is at
    // most f32::EPSILON·max_depth. Projecting that error onto n bounds the
    // plane residual; the factor 2 covers the f32 binade boundary.
    let plane_tolerance = 2.0 * f64::from(f32::EPSILON) * max_depth * normal_norm + 1e-12;
    for v in 0..intrinsics.height() {
        for u in 0..intrinsics.width() {
            let index = (v * intrinsics.width() + u) as usize;
            assert_eq!(geometry.validity.get(index), Some(true));
            let z = f64::from(depth.as_slice()[index]);
            let point_sensor = [
                (f64::from(u) + 0.5 - intrinsics.cx()) / intrinsics.fx() * z,
                (f64::from(v) + 0.5 - intrinsics.cy()) / intrinsics.fy() * z,
                z,
            ];
            let point_world = view.transform_point(point_sensor);
            let residual = normal
                .iter()
                .zip(point_world)
                .map(|(n, p)| n * p)
                .sum::<f64>()
                - plane_d;
            assert!(
                residual.abs() <= plane_tolerance,
                "pixel ({u},{v}) residual {residual}, tolerance {plane_tolerance}"
            );
        }
    }
}

#[test]
fn round_trips_tilted_plane_with_identity_sensor_pose() {
    assert_tilted_plane_round_trip(Rotation::identity(), [0.0, 0.0, 0.0]);
}

#[test]
fn round_trips_tilted_plane_with_rotated_translated_sensor_pose() {
    let rotation = Rotation::from_axis_angle([0.0, 1.0, 0.0], 0.18)
        .expect("valid rotation")
        .then(&Rotation::from_axis_angle([1.0, 0.0, 0.0], -0.11).expect("valid rotation"));
    assert_tilted_plane_round_trip(rotation, [0.2, -0.1, 0.15]);
}

#[test]
fn invalid_pixels_contribute_nothing_when_fused() {
    let source = SourceId::new(5);
    let stamp = Timestamp::from_nanos(99);
    let intr = Intrinsics::new(
        2,
        1,
        PositiveFinite::new(2.0).expect("positive focal length"),
        PositiveFinite::new(2.0).expect("positive focal length"),
        0.0,
        0.5,
    )
    .expect("valid intrinsics");
    let mut provider = RgbdProvider::new(ProviderId::new(2), source, calibration(0.2, 0.5));
    let mut observations = provider
        .produce(ProviderBatch::new(
            vec![auga_core::Observation {
                source,
                seq: 1,
                stamp,
                payload: Payload::Depth(depth(2, 1, vec![2.0, 3.0], &[true, false])),
            }],
            vec![view(source, stamp, Some(intr))],
        ))
        .expect("valid first pixel");
    let observation = observations.remove(0);

    let mut map = Map::new(MapParams {
        voxel_size: 0.025,
        truncation_voxels: 4.0,
        block_capacity: 128,
        bounds: None,
    })
    .expect("valid map");
    let mut cpu = CpuIntegrator::new(IntegratorParams {
        w_max: 64,
        w_provider: 1,
    })
    .expect("valid integrator");
    let stats = cpu
        .integrate(&mut map, &observation)
        .expect("depth evidence");
    assert!(stats.fused_updates > 0, "valid sample reaches fusion");

    // Pixel 0 has centre ray (0.5, 0, 2); pixel 1's masked source depth is
    // 3 m at x=2.25. Its output is NaN and false in the mask, so its voxel
    // remains untouched.
    let (invalid_block, invalid_voxel) = map.locate([2.25, 0.0, 3.0]).expect("in lattice");
    assert!(
        map.block(invalid_block)
            .is_none_or(|block| block.voxel(invalid_voxel).weight == 0),
        "invalid pixel must not update a voxel"
    );
}

#[test]
fn cpu_fusion_of_rgbd_plane_produces_expected_dem_heights() {
    let source = SourceId::new(5);
    let stamp = Timestamp::from_nanos(100);
    let intr = intrinsics(16, 16);
    let frame = depth(16, 16, vec![2.0; 16 * 16], &vec![true; 16 * 16]);
    let pose = auga_core::Pose::<Sensor, World>::from_parts(
        source,
        (),
        [0.0, 0.0, 3.0],
        Rotation::from_axis_angle([1.0, 0.0, 0.0], std::f64::consts::PI)
            .expect("valid downward-facing sensor rotation"),
    )
    .expect("finite pose");
    let mut provider = provider(source);
    let result = provider
        .produce(ProviderBatch::new(
            vec![observation(source, stamp, Payload::Depth(frame))],
            vec![ResolvedView {
                source,
                stamp,
                view: pose,
                uncertainty: uncertainty(),
                intrinsics: Some(intr),
                // The synthetic RGB-D fixture has a global shutter.
                shutter: auga_core::Shutter::Global,
            }],
        ))
        .expect("plane depth frame converts");
    let geometry = result.first().expect("one output geometry");

    let mut map = Map::new(MapParams {
        voxel_size: 0.025,
        truncation_voxels: 4.0,
        block_capacity: 128,
        bounds: None,
    })
    .expect("valid map");
    let mut cpu = CpuIntegrator::new(IntegratorParams {
        w_max: 64,
        w_provider: 1,
    })
    .expect("valid integrator");
    let stats = cpu
        .integrate(&mut map, geometry)
        .expect("plane depth evidence");
    assert!(stats.fused_updates > 0, "plane pixels reach fusion");

    let mut dem = DemView::new(
        DemViewParams {
            stale_after: Duration::from_secs(60),
            sigma: DemSigmaInputs::new(0.0, 0.0, 0.0).expect("zero σ inputs are valid"),
        },
        stamp,
    )
    .expect("valid DEM view");
    let patch = dem.rebuild(&map);
    let mut observed = 0_usize;
    for (column, cell) in patch.cells() {
        if let DemCell::Observed { estimate, .. } = cell {
            observed += 1;
            assert!(
                (f64::from(estimate.height) - 1.0).abs() <= f64::from(map.voxel_size()),
                "column {column:?} has height {}, expected the 1 m plane",
                estimate.height
            );
        }
    }
    assert!(observed > 0, "plane fusion yields observed DEM columns");
    assert!(patch.get(DemColumn::new(0, 0)).is_some());
}

#[test]
fn calibration_accessors_return_the_supplied_identity() {
    let calibration = calibration(0.2, 0.5);
    assert_eq!(calibration.reference(), "calibration-7");
    assert_eq!(calibration.provenance(), "measured fixture values");
    let provider = RgbdProvider::new(ProviderId::new(2), SourceId::new(5), calibration);
    assert_eq!(provider.calibration().reference(), "calibration-7");
    assert_eq!(
        provider.calibration().provenance(),
        "measured fixture values"
    );
}

/// Runs one 1 × 1 depth pixel at `z` through a provider with unit focal
/// length and the given stereo constants: `σ = z² · noise / (1 · baseline)`.
fn unit_focal_sigma(z: f32, baseline: f64, noise: f64) -> Result<f32, ProviderError> {
    let source = SourceId::new(5);
    let stamp = Timestamp::ORIGIN;
    let calibration = RgbdCalibration::new(
        "range-edge".to_owned(),
        PositiveFinite::new(baseline).expect("positive baseline"),
        PositiveFinite::new(noise).expect("positive disparity noise"),
        "independent arithmetic fixture".to_owned(),
    )
    .expect("calibration");
    let one = PositiveFinite::new(1.0).expect("unit focal length");
    let intr = Intrinsics::new(1, 1, one, one, 0.5, 0.5).expect("intrinsics");
    let mut provider = RgbdProvider::new(ProviderId::new(2), source, calibration);
    let result = provider.produce(ProviderBatch::new(
        vec![observation(
            source,
            stamp,
            Payload::Depth(depth(1, 1, vec![z], &[true])),
        )],
        vec![view(source, stamp, Some(intr))],
    ))?;
    let GeometryEvidence::DepthMap { uncertainty, .. } = &result[0].evidence else {
        return Err(ProviderError::Failed(
            "test fixture: provider emitted no DepthMap".to_owned(),
        ));
    };
    Ok(uncertainty.range_std_dev.as_slice()[0].get())
}

/// The f32 range check is inclusive at both ends and refuses with its own
/// message outside them. With z = baseline = fx = 1, σ equals the
/// disparity noise exactly, so the edges are set by hand: the smallest
/// positive f32 is 2⁻¹⁴⁹, the largest is `f32::MAX`; 2⁻¹⁵¹ and 2¹²⁸ lie
/// just outside (2⁻¹⁵¹ would round to f32 zero, 2¹²⁸ to infinity).
#[test]
fn sigma_range_check_is_inclusive_and_names_its_refusal() {
    let smallest = f32::from_bits(1);
    assert_eq!(
        unit_focal_sigma(1.0, 1.0, 2.0_f64.powi(-149)).expect("σ = 2⁻¹⁴⁹ is representable"),
        smallest
    );
    assert_eq!(
        unit_focal_sigma(1.0, 1.0, f64::from(f32::MAX)).expect("σ = f32::MAX is representable"),
        f32::MAX
    );
    let refusal =
        ProviderError::Failed("computed depth uncertainty is outside f32 range".to_owned());
    assert_eq!(
        unit_focal_sigma(1.0, 1.0, 2.0_f64.powi(-151)).expect_err("below f32 range"),
        refusal
    );
    assert_eq!(
        unit_focal_sigma(1.0, 1.0, 2.0_f64.powi(128)).expect_err("above f32 range"),
        refusal
    );
}

/// A subnormal `f64` baseline is still split exactly: by hand
/// σ = z² · noise / (fx · baseline) = 1 · 2⁻¹⁰⁰⁰ / (1 · 2⁻¹⁰⁷⁴) = 2⁷⁴,
/// although the direct `z / baseline = 2¹⁰⁷⁴` overflows `f64`. A
/// three-ulp subnormal baseline (3 · 2⁻¹⁰⁷⁴) gives 2⁷⁴ / 3.
#[test]
fn sigma_is_exact_for_a_subnormal_baseline() {
    let tiny = f64::from_bits(1);
    assert_eq!(tiny, 2.0_f64.powi(-1000) * 2.0_f64.powi(-74));
    let sigma = unit_focal_sigma(1.0, tiny, 2.0_f64.powi(-1000)).expect("σ inside f32 range");
    assert_eq!(sigma, 2.0_f32.powi(74));
    let sigma =
        unit_focal_sigma(1.0, f64::from_bits(3), 2.0_f64.powi(-1000)).expect("σ inside f32 range");
    #[allow(clippy::cast_possible_truncation)] // the f32 rounding under test
    let expected = (2.0_f64.powi(74) / 3.0) as f32;
    assert_eq!(sigma, expected);
}

#[test]
fn provider_manifest_declares_stereo_model() {
    let provider = RgbdProvider::new(ProviderId::new(2), SourceId::new(5), calibration(0.2, 0.5));
    let manifest = provider.manifest();
    assert_eq!(manifest.name, "rgbd");
    assert_eq!(manifest.licence, None);
    assert_eq!(manifest.evidence(), &[auga_core::EvidenceKind::DepthMap]);
    assert_eq!(
        manifest.uncertainty(),
        &auga_core::UncertaintyDeclaration::EstimatedModel {
            model_id: "auga_fusion.rgbd.stereo_depth".into(),
            version: "1".into(),
        }
    );
}
