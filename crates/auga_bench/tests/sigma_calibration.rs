use auga_bench::accuracy::{
    BinVerdict, CalibrationInput, CalibrationSample, CalibrationVariant, PopulationVerdict,
    SIGMA_RATIO_MAX, SIGMA_RATIO_MIN, evaluate_sigma_calibration,
    evaluate_sigma_calibration_from_gt,
};
use auga_core::ProviderId;

#[test]
fn public_api_reports_fixed_band_bins_coverage_and_scale() {
    let input = CalibrationInput {
        samples: vec![
            CalibrationSample {
                providers: vec![ProviderId::new(2)],
                variant: CalibrationVariant::Observed,
                sigma_m: 1.0,
                error_m: 1.0,
            },
            CalibrationSample {
                providers: vec![ProviderId::new(2)],
                variant: CalibrationVariant::Observed,
                sigma_m: 2.0,
                error_m: 2.0,
            },
        ],
        unobserved: 1,
        out_of_domain: 1,
    };
    let report = evaluate_sigma_calibration(&input, &[0.5, 1.5, 2.5], 1, "declared-model", 1.2)
        .expect("valid calibration");
    assert_eq!(report.ratio_band, [SIGMA_RATIO_MIN, SIGMA_RATIO_MAX]);
    assert_eq!(report.sigma_scale, 1.2);
    assert_eq!(report.coverage.observed, 2);
    assert_eq!(report.coverage.unobserved, 1);
    assert_eq!(report.coverage.out_of_domain, 1);
    assert_eq!(report.coverage.observed_fraction(), 2.0 / 3.0);
    assert_eq!(report.populations[0].bins[0].verdict, BinVerdict::Pass);
    assert_eq!(report.populations[0].verdict, PopulationVerdict::Pass);
}

#[test]
fn adequately_populated_under_and_over_calibrated_bins_fail() {
    let input = CalibrationInput {
        samples: vec![
            sample(0, 0.69),
            sample(0, 0.69),
            sample(0, 0.69),
            sample(1, 1.41),
            sample(1, 1.41),
            sample(1, 1.41),
        ],
        ..Default::default()
    };

    let report = evaluate_sigma_calibration(&input, &[0.5, 1.5], 3, "declared-model", 2.0)
        .expect("valid calibration");

    assert_eq!(report.sigma_scale, 2.0);
    assert_eq!(report.populations.len(), 2);
    assert_eq!(report.populations[0].bins[0].count, 3);
    assert!((report.populations[0].bins[0].ratio.unwrap() - 0.69).abs() < 1e-12);
    assert_eq!(report.populations[0].bins[0].verdict, BinVerdict::Fail);
    assert!(matches!(
        report.populations[0].verdict,
        PopulationVerdict::Fail { .. }
    ));
    assert_eq!(report.populations[1].bins[0].count, 3);
    assert!((report.populations[1].bins[0].ratio.unwrap() - 1.41).abs() < 1e-12);
    assert_eq!(report.populations[1].bins[0].verdict, BinVerdict::Fail);
    assert!(matches!(
        report.populations[1].verdict,
        PopulationVerdict::Fail { .. }
    ));
}

fn sample(provider: u32, error_m: f64) -> CalibrationSample {
    CalibrationSample {
        providers: vec![ProviderId::new(provider)],
        variant: CalibrationVariant::Observed,
        sigma_m: 1.0,
        error_m,
    }
}

#[test]
fn exact_ratio_band_boundaries_pass() {
    let input = CalibrationInput {
        samples: vec![
            CalibrationSample {
                providers: vec![ProviderId::new(0)],
                variant: CalibrationVariant::Observed,
                sigma_m: 1.0,
                error_m: SIGMA_RATIO_MIN,
            },
            CalibrationSample {
                providers: vec![ProviderId::new(1)],
                variant: CalibrationVariant::Observed,
                sigma_m: 1.0,
                error_m: SIGMA_RATIO_MAX,
            },
        ],
        ..Default::default()
    };

    let report = evaluate_sigma_calibration(&input, &[0.5, 1.5], 1, "declared-model", 1.25)
        .expect("valid calibration");

    assert_eq!(report.sigma_scale, 1.25);
    assert_eq!(report.populations.len(), 2);
    assert_eq!(report.populations[0].bins[0].ratio, Some(SIGMA_RATIO_MIN));
    assert_eq!(report.populations[0].bins[0].verdict, BinVerdict::Pass);
    assert_eq!(report.populations[0].verdict, PopulationVerdict::Pass);
    assert_eq!(report.populations[1].bins[0].ratio, Some(SIGMA_RATIO_MAX));
    assert_eq!(report.populations[1].bins[0].verdict, BinVerdict::Pass);
    assert_eq!(report.populations[1].verdict, PopulationVerdict::Pass);
}

#[test]
fn gt_points_adapter_uses_floor_for_non_origin_cell_coordinates() {
    use auga_core::ground_truth::GroundTruthFile;
    use auga_core::map::{BlockId, Map, MapParams, SDF_FIXED_ONE, Voxel, VoxelIndex};
    use auga_core::{Duration, Timestamp};
    use auga_fusion::dem::{DemSigmaInputs, DemView, DemViewParams};

    let mut map = Map::new(MapParams {
        voxel_size: 0.1,
        truncation_voxels: 1.0,
        block_capacity: 2,
        bounds: None,
    })
    .unwrap();
    let id = BlockId::new(0, 0, 0);
    let stamp = Timestamp::ORIGIN;
    let block = map.allocate(id, stamp).unwrap();
    for (z, sdf) in [(5_u8, SDF_FIXED_ONE), (4, -SDF_FIXED_ONE)] {
        block.set_voxel(
            VoxelIndex::new(0, 0, z).unwrap(),
            Voxel {
                sdf,
                weight: 1,
                sources: 0b1,
                ..Voxel::default()
            },
        );
    }
    map.record_observation(id, stamp);
    let mut view = DemView::new(
        DemViewParams {
            stale_after: Duration::from_secs(1),
            sigma: DemSigmaInputs::new(0.0, 0.0, 0.0).unwrap(),
        },
        stamp,
    )
    .unwrap();
    view.rebuild(&map);

    // x=0.06 m lies inside measured [0.0, 0.1); rounding would select column 1.
    let point = GT_POINT.replace(
        "position_m = [0.0, 0.0, 0.0]",
        "position_m = [0.06, 0.0, 0.0]",
    );
    let file = GroundTruthFile::parse(&point).unwrap();
    let report =
        evaluate_sigma_calibration_from_gt(&file, &view, 0.1, &[0.001, 1.0], 1, "dem-v1", 1.0)
            .unwrap();

    assert_eq!(report.coverage.observed, 1);
    assert_eq!(report.coverage.unobserved, 0);
    assert_eq!(
        report.populations[0].key.providers,
        vec![ProviderId::new(0)]
    );
}

#[test]
fn gt_points_adapter_keeps_aged_dem_cells_stale() {
    use auga_core::ground_truth::GroundTruthFile;
    use auga_core::map::{BlockId, Map, MapParams, SDF_FIXED_ONE, Voxel, VoxelIndex};
    use auga_core::{Duration, Timestamp};
    use auga_fusion::dem::{DemSigmaInputs, DemView, DemViewParams};

    let mut map = Map::new(MapParams {
        voxel_size: 0.1,
        truncation_voxels: 1.0,
        block_capacity: 2,
        bounds: None,
    })
    .unwrap();
    let id = BlockId::new(0, 0, 0);
    let stamp = Timestamp::ORIGIN;
    let block = map.allocate(id, stamp).unwrap();
    for (z, sdf) in [(5_u8, SDF_FIXED_ONE), (4, -SDF_FIXED_ONE)] {
        block.set_voxel(
            VoxelIndex::new(0, 0, z).unwrap(),
            Voxel {
                sdf,
                weight: 1,
                sources: 0b1,
                ..Voxel::default()
            },
        );
    }
    map.record_observation(id, stamp);
    let stale_after = Duration::from_secs(1);
    let mut view = DemView::new(
        DemViewParams {
            stale_after,
            sigma: DemSigmaInputs::new(0.0, 0.0, 0.0).unwrap(),
        },
        stamp + stale_after + Duration::from_nanos(1),
    )
    .unwrap();
    view.rebuild(&map);
    let file = GroundTruthFile::parse(GT_POINT).unwrap();
    let report =
        evaluate_sigma_calibration_from_gt(&file, &view, 0.1, &[0.001, 1.0], 1, "dem-v1", 1.0)
            .unwrap();

    assert_eq!(report.coverage.observed, 0);
    assert_eq!(report.coverage.stale, 1);
    assert_eq!(report.populations.len(), 1);
    assert_eq!(report.populations[0].key.variant, CalibrationVariant::Stale);
    assert_eq!(report.populations[0].observed, 0);
    assert_eq!(report.populations[0].stale, 1);
}

const GT_POINT: &str = r#"format_version = 1
unplanned_points = 0
coverage = []

[header]
tool = "auga capture ground-truth"
tool_version = "0.1.0"
body = 3
penetration_sigma_m = 0.0

[header.session]
config_hash = "0000000000000000000000000000000000000000000000000000000000000000"
calibration_hash = "1111111111111111111111111111111111111111111111111111111111111111"
stream_hash = "2222222222222222222222222222222222222222222222222222222222222222"

[header.pivot_artifact]
tip_offset_m = [0.1, 0.0, 0.2]
rms_m = 1e-6
rotation_spread = 0.44
sample_count = 60
session_config_hash = "0000000000000000000000000000000000000000000000000000000000000000"
session_calibration_hash = "1111111111111111111111111111111111111111111111111111111111111111"
session_stream_hash = "3333333333333333333333333333333333333333333333333333333333333333"

[header.config.dwell]
radius_m = 0.005
min_duration_s = 0.5
min_samples = 5
max_gap_s = 0.05

[header.config.sigma]
penetration_m = 0.0

[header.config.plan.grid]
x_min_m = 0.0
x_max_m = 1.0
y_min_m = 0.0
y_max_m = 1.0
rows = 1
cols = 1
target_per_cell = 1

[[points]]
position_m = [0.0, 0.0, 0.0]
sigma_gt_m = 0.0
stratum = "grid:r0:c0"
t_start_ns = 0
t_end_ns = 1

[points.sigma]
scatter_m = 0.0
mean_marker_error_m = 0.0
tracking_m = 0.0
pivot_m = 0.0
penetration_m = 0.0

[points.dwell]
samples = 60
duration_s = 0.59
scatter_m = 0.0
"#;
