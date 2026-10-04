use auga_bench::accuracy::{
    BinVerdict, CalibrationInput, CalibrationSample, CalibrationVariant, PopulationVerdict,
    SIGMA_RATIO_MAX, SIGMA_RATIO_MIN, evaluate_sigma_calibration,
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
