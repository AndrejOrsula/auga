//! The twin's **rendered** nadir depth of the arena heightfield bed is fused
//! through the REAL `CpuIntegrator` + `DemView` and the extracted DEM is scored
//! against the exact analytic DEM.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "tests may panic on violated preconditions"
)]

use auga_bench::fidelity::{
    A2A_GATE_RMS_M, DemScene, FidelitySession, committed_analytic_dem, fidelity_matrix,
    run_fidelity,
};
use auga_core::{Duration, ProviderId};

/// The highest sub-mm bound the twin-fusion RMS is allowed to reach. Summing an
/// analytic-fusion term and a discretization term in quadrature stays well
/// under half a millimetre. A twin that injected a *second error source* (a
/// convention bug, a systematic bias) would blow past this by millimetres.
/// This is 20× tighter than the 1 mm RMS limit itself — the check is not vacuous.
const DISCRETIZATION_RMS_BOUND_M: f64 = 0.5e-3;

/// A systematic bias (rendered surface consistently above/below truth) is the
/// signature of a twin *defect*, distinct from zero-mean discretization noise.
/// Bilinear-DEM-vs-triangulated-mesh disagreement is near zero-mean; this
/// bound rejects a real offset.
const BIAS_BOUND_M: f64 = 0.3e-3;

/// GOLDEN — the fused map-state hash of the 10 mm twin-fidelity session (the
/// determinism pin, fixed-hash test). The whole path (committed rendered depth →
/// integrator) is a pure function of the fixture; re-rendering the fixture
/// headless reproduces the depth bytes, and fusion reproduces this hash. DO NOT
/// edit to make a changed fixture/pipeline pass — re-pin with a change log
/// entry.
const PINNED_MAP_HASH_10MM: &str =
    "9f681dd7eceb09287137248d26a13d03450cb3d1b01748cb27b50119a2710be9";
const PINNED_MAP_HASH_5MM: &str =
    "0f0e663189cd91c17dac34a7d2ad560abe58a193819cf66e78072bce420a50aa";

/// THE twin-fidelity gate: fusing the twin's rendered depth is as accurate as
/// fusing analytic depth — the twin is a faithful geometry source.
#[test]
fn twin_rendered_depth_reproduces_analytic_a2a() {
    let session = FidelitySession::load_committed().expect("fidelity fixture loads");
    let dem = DemScene::new(committed_analytic_dem().expect("analytic DEM loads"));
    let scenarios = fidelity_matrix();
    let identities: Vec<_> = scenarios
        .iter()
        .map(|scenario| (scenario.name, scenario.voxel_size))
        .collect();
    assert_eq!(
        identities,
        [("bed-nadir-10mm", 0.010), ("bed-nadir-5mm", 0.005)],
        "twin fidelity must cover the bed at both distinct voxel sizes exactly once"
    );

    for scenario in scenarios {
        let report = run_fidelity(
            &session,
            &dem,
            &scenario,
            ProviderId::new(1),
            1_000_000,
            1_000_000,
            Duration::from_secs(60),
        )
        .expect("fidelity scenario runs");
        println!("{report}\n");

        let errors = report
            .accuracy
            .errors
            .expect("the twin-fusion DEM must actually observe cells");

        // (1) The 1 mm RMS limit itself — the acceptance threshold.
        assert!(
            errors.rms_m <= A2A_GATE_RMS_M,
            "`{}`: twin-fusion RMS {:.4} mm > {:.0} mm 1 mm RMS limit — TWIN DEFECT, report loudly",
            report.name,
            errors.rms_m * 1e3,
            A2A_GATE_RMS_M * 1e3,
        );
        // (2) Sub-mm / discretization-limited: the twin added no second error
        //     source beyond rendering discretization.
        assert!(
            errors.rms_m <= DISCRETIZATION_RMS_BOUND_M,
            "`{}`: twin-fusion RMS {:.4} mm exceeds the discretization bound {:.3} mm — \
             the twin is injecting error of its own; do NOT loosen this bound",
            report.name,
            errors.rms_m * 1e3,
            DISCRETIZATION_RMS_BOUND_M * 1e3,
        );
        // (3) No systematic bias — discretization is zero-mean; a real offset
        //     is a convention/geometry defect.
        assert!(
            errors.bias_m.abs() <= BIAS_BOUND_M,
            "`{}`: twin-fusion bias {:+.4} mm exceeds {:.3} mm — systematic bias is a TWIN DEFECT",
            report.name,
            errors.bias_m * 1e3,
            BIAS_BOUND_M * 1e3,
        );
        // The evaluated square must be genuinely covered (not a sliver).
        assert!(
            report
                .accuracy
                .observed_fraction()
                .expect("valid DEM counts")
                >= 0.95,
            "`{}`: only {:.1}% Observed — the check does not cover its region",
            report.name,
            report
                .accuracy
                .observed_fraction()
                .expect("valid DEM counts")
                * 100.0,
        );
        // Honesty wiring: gaps always reported.
        let text = report.to_string();
        assert!(
            text.contains("Unobserved"),
            "report must state gaps: {text}"
        );
        assert!(text.contains("Stale"), "report must state staleness");
        assert!(report.stats.fused_updates > 0, "something must have fused");

        // (4) Determinism pin (fixed-hash check): the fused map-state hash is fixed.
        let pin = match report.name.as_str() {
            "bed-nadir-10mm" => PINNED_MAP_HASH_10MM,
            "bed-nadir-5mm" => PINNED_MAP_HASH_5MM,
            other => panic!("unexpected scenario {other}"),
        };
        assert_eq!(
            report.map_hash.to_string(),
            pin,
            "GOLDEN FAILURE for `{}` (do not re-pin without a change log entry)",
            report.name,
        );
    }
}

/// Two independent runs over the same fixture are byte-identical (nothing reads
/// a clock; the whole path is a pure function of the committed depth).
#[test]
fn twin_fidelity_is_deterministic() {
    let session = FidelitySession::load_committed().expect("load");
    let dem = DemScene::new(committed_analytic_dem().expect("dem"));
    let scenario = fidelity_matrix()[0];
    let run = || {
        run_fidelity(
            &session,
            &dem,
            &scenario,
            ProviderId::new(1),
            1_000_000,
            1_000_000,
            Duration::from_secs(60),
        )
        .expect("runs")
    };
    let a = run();
    let b = run();
    assert_eq!(a.map_hash, b.map_hash, "same fixture ⇒ identical fused map");
    assert_eq!(
        a.accuracy.errors.unwrap().rms_m,
        b.accuracy.errors.unwrap().rms_m,
        "same fixture ⇒ identical RMS"
    );
}
