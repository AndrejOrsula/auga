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

/// A 0.1 m-voxel view with one surface crossing in each of columns (0, 0) and (1, 0),
/// both from provider 0, and a 1 m vertical pose σ, so both cells predict σ ≈ 1 m. Every
/// other column of block (0, 0, 0) is in the domain and unobserved.
fn two_cell_view() -> auga_fusion::dem::DemView {
    use auga_core::map::{BlockId, Map, MapParams, SDF_FIXED_ONE, Voxel, VoxelIndex};
    use auga_core::{Duration, Timestamp};
    use auga_fusion::dem::{DemSigmaInputs, DemView, DemViewParams};

    let mut map = Map::new(MapParams {
        voxel_size: 0.1,
        truncation_voxels: 1.0,
        block_capacity: 2,
        bounds: None,
    })
    .expect("valid map parameters");
    let id = BlockId::new(0, 0, 0);
    let stamp = Timestamp::ORIGIN;
    let block = map.allocate(id, stamp).expect("allocate block (0, 0, 0)");
    for x in [0_u8, 1] {
        for (z, sdf) in [(5_u8, SDF_FIXED_ONE), (4, -SDF_FIXED_ONE)] {
            block.set_voxel(
                VoxelIndex::new(x, 0, z).expect("in-block voxel index"),
                Voxel {
                    sdf,
                    weight: 1,
                    sources: 0b1,
                    ..Voxel::default()
                },
            );
        }
    }
    map.record_observation(id, stamp);
    let mut view = DemView::new(
        DemViewParams {
            stale_after: Duration::from_secs(1),
            sigma: DemSigmaInputs::new(1.0, 0.0, 0.0).expect("valid σ inputs"),
        },
        stamp,
    )
    .expect("valid view parameters");
    view.rebuild(&map);
    view
}

/// The DEM height and predicted σ of an `Observed` fixture column, metres.
fn observed(view: &auga_fusion::dem::DemView, column: auga_core::DemColumn) -> (f64, f64) {
    match view.cell(column) {
        Some(auga_core::DemCell::Observed { estimate, .. }) => {
            (f64::from(estimate.height), f64::from(estimate.sigma.get()))
        }
        other => panic!("fixture column {column:?} must be Observed, got {other:?}"),
    }
}

/// [`GT_POINT`] with its one point replaced by `points` (position, σ_gt).
fn gt_file(points: &[([f64; 3], f64)]) -> auga_core::ground_truth::GroundTruthFile {
    let mut file =
        auga_core::ground_truth::GroundTruthFile::parse(GT_POINT).expect("parse GT_POINT");
    let template = file.points[0].clone();
    file.points = points
        .iter()
        .map(|&(position_m, sigma_gt_m)| {
            let mut point = template.clone();
            point.position_m = position_m;
            point.sigma_gt_m = sigma_gt_m;
            point
        })
        .collect();
    file
}

#[test]
fn ground_truth_scores_each_dem_cell_once_not_each_point() {
    use auga_core::DemColumn;

    let view = two_cell_view();
    let (ha, sigma_a) = observed(&view, DemColumn::new(0, 0));
    let (hb, sigma_b) = observed(&view, DemColumn::new(1, 0));
    // Identical columns predict one σ, dominated by the stated 1 m pose term.
    assert_eq!(sigma_a, sigma_b);
    let sigma = sigma_a;
    assert!((1.0..1.001).contains(&sigma), "fixture σ {sigma}");
    // 100 exact contacts spread over cell (0, 0) and one 1.4 m miss in cell (1, 0).
    let mut points: Vec<([f64; 3], f64)> = (0..100_u32)
        .map(|k| ([0.001 + 0.0009 * f64::from(k), 0.05, ha], 0.0))
        .collect();
    points.push(([0.15, 0.05, hb - 1.4], 0.0));
    let file = gt_file(&points);

    let report =
        evaluate_sigma_calibration_from_gt(&file, &view, 0.1, &[0.5, 2.0], 2, "dem-v1", 1.0)
            .unwrap();

    // By hand, per cell: residuals 0 and 1.4 m under one σ, so
    // RMSE = √((0² + 1.4²)/2) = 1.4/√2 ≈ 0.98995 m and the ratio ≈ 0.990, inside
    // [0.7, 1.4]: Pass.
    let per_cell = 1.4 / 2.0_f64.sqrt() / sigma;
    assert!((per_cell - 0.990).abs() < 0.001, "{per_cell}");
    assert!((SIGMA_RATIO_MIN..=SIGMA_RATIO_MAX).contains(&per_cell));
    // By hand, per point (the defect): 101 samples, RMSE = √(1.4²/101) = 1.4/√101
    // ≈ 0.1393 m and the ratio ≈ 0.139, below 0.7: Fail.
    let per_point = 1.4 / 101.0_f64.sqrt() / sigma;
    assert!((per_point - 0.139).abs() < 0.001, "{per_point}");
    assert!(per_point < SIGMA_RATIO_MIN);

    assert_eq!(report.coverage.observed, 2, "two cells, not 101 points");
    assert_eq!(report.coverage.unobserved, 0);
    assert_eq!(report.populations.len(), 1);
    assert_eq!(report.populations[0].measured, 2);
    let bin = &report.populations[0].bins[0];
    assert_eq!(bin.count, 2);
    let ratio = bin.ratio.expect("two cells meet the minimum of two");
    assert!(
        (ratio - per_cell).abs() < 1e-9,
        "ratio {ratio}, by hand {per_cell}"
    );
    assert_eq!(bin.verdict, BinVerdict::Pass);
    assert_eq!(report.populations[0].verdict, PopulationVerdict::Pass);

    // The same evidence scored once per point, through the unchanged evaluator, fails.
    let per_point_input = CalibrationInput {
        samples: (0..101)
            .map(|k| CalibrationSample {
                providers: vec![ProviderId::new(0)],
                variant: CalibrationVariant::Observed,
                sigma_m: sigma,
                error_m: if k == 100 { 1.4 } else { 0.0 },
            })
            .collect(),
        ..Default::default()
    };
    let per_point_report =
        evaluate_sigma_calibration(&per_point_input, &[0.5, 2.0], 2, "dem-v1", 1.0).unwrap();
    let per_point_bin = &per_point_report.populations[0].bins[0];
    let per_point_ratio = per_point_bin.ratio.expect("101 samples");
    assert!(
        (per_point_ratio - per_point).abs() < 1e-9,
        "ratio {per_point_ratio}, by hand {per_point}"
    );
    assert_eq!(per_point_bin.verdict, BinVerdict::Fail);
}

#[test]
fn ground_truth_coverage_counts_each_unmeasured_cell_once() {
    use auga_core::{DemCell, DemColumn};

    let view = two_cell_view();
    assert!(
        matches!(
            view.cell(DemColumn::new(3, 0)),
            Some(DemCell::Unobserved { .. })
        ),
        "fixture: column (3, 0) is in the domain and unobserved"
    );
    assert!(
        view.cell(DemColumn::new(50, 0)).is_none(),
        "fixture: column (50, 0) is out of the domain"
    );
    let (ha, _) = observed(&view, DemColumn::new(0, 0));
    // One measured cell, then two points in unobserved column (3, 0) and two in
    // out-of-domain column (50, 0).
    let file = gt_file(&[
        ([0.05, 0.05, ha], 0.0),
        ([0.31, 0.05, 0.0], 0.0),
        ([0.39, 0.05, 0.0], 0.0),
        ([5.01, 0.05, 0.0], 0.0),
        ([5.09, 0.05, 0.0], 0.0),
    ]);

    let report =
        evaluate_sigma_calibration_from_gt(&file, &view, 0.1, &[0.5, 2.0], 1, "dem-v1", 1.0)
            .unwrap();

    // Cells, by hand: Observed 1; unobserved 2 (column (3, 0) and out-of-domain column
    // (50, 0)), of which out of domain 1; observed fraction 1 / (1 + 0 + 2).
    assert_eq!(
        (
            report.coverage.observed,
            report.coverage.stale,
            report.coverage.unobserved,
            report.coverage.out_of_domain
        ),
        (1, 0, 2, 1)
    );
    assert_eq!(report.coverage.observed_fraction(), 1.0 / 3.0);
}

const GT_POINT: &str = r#"format_version = 2
unplanned_points = 0
coverage = []

[header]
tool = "auga capture ground-truth"
tool_version = "0.1.0"
body = 3

[header.protocol_identity]
schema_version = 1
protocol_id = "test-protocol"
protocol_version = "1"
definition_hash = "0000000000000000000000000000000000000000000000000000000000000000"

[header.material]
material_id = "test-material"
penetration_sigma_m = 0.001
maturity = "provisional"
characterisation_hash = "1111111111111111111111111111111111111111111111111111111111111111"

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
sigma_gt_m = 0.001
stratum = "grid:r0:c0"
t_start_ns = 0
t_end_ns = 1

[points.sigma]
scatter_m = 0.0
mean_marker_error_m = 0.0
tracking_m = 0.0
pivot_m = 0.0
penetration_m = 0.001

[points.dwell]
samples = 60
duration_s = 0.59
scatter_m = 0.0
"#;
