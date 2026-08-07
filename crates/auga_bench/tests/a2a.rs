#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "tests may panic on violated preconditions"
)]

use auga_bench::accuracy::{
    A2A_TARGET_RMS_M, EnvLabel, EvalRegion, NadirCamera, SessionParams, a2a_matrix, evaluate_dem,
    run_depth_session, run_scenario,
};
use auga_bench::analytic::InclinedPlane;
use auga_core::{Duration, ProviderId};

fn test_env() -> EnvLabel {
    EnvLabel::host("CPU reference (hand-written CpuIntegrator)")
}

/// THE 1 mm RMS LIMIT: every committed scenario (2 scenes × 2 voxel sizes,
/// 10 mm + 5 mm) measures ≤ 1 mm RMS over `Observed` cells. The measured
/// value is printed (run with `--nocapture` for the full evidence lines).
#[test]
fn a2a_rms_is_at_most_one_millimetre_per_scene_and_voxel_size() {
    let matrix = a2a_matrix();
    assert!(
        matrix.len() >= 4,
        "the scenario matrix requires >= 2 scenes x >= 2 voxel sizes"
    );
    for scenario in matrix {
        let report = run_scenario(&scenario, test_env()).expect("scenario must run");
        println!("{report}\n");
        let errors = report
            .accuracy
            .errors
            .expect("analytic accuracy must actually observe cells");
        assert!(
            errors.rms_m <= A2A_TARGET_RMS_M,
            "analytic accuracy FAILED for `{}`: measured RMS {:.4} mm > {:.0} mm — if the machinery is \
             correct, this points to a fusion bottleneck; report loudly",
            report.name,
            errors.rms_m * 1e3,
            A2A_TARGET_RMS_M * 1e3,
        );
        // The evaluated square must be genuinely covered, not passed on
        // a sliver of observed cells.
        assert!(
            report.accuracy.observed_fraction() >= 0.90,
            "`{}`: only {:.1}% Observed — the experiment does not cover its own region",
            report.name,
            report.accuracy.observed_fraction() * 100.0,
        );
        // Honesty wiring: the printed report always carries the gap
        // fractions and the memory measurement.
        let text = report.to_string();
        assert!(
            text.contains("Unobserved"),
            "report must state gaps: {text}"
        );
        assert!(
            text.contains("Stale"),
            "report must state staleness: {text}"
        );
        assert!(
            text.contains("map memory (measured)"),
            "report must state memory: {text}"
        );
        assert!(
            text.contains("environment:"),
            "report must include an environment label: {text}"
        );
        assert!(report.stats.fused_updates > 0, "something must have fused");
    }
}

/// A region wider than the evidence coverage reports its gaps as
/// `Unobserved` — never silently excluded, never scored.
#[test]
fn uncovered_cells_are_reported_as_unobserved_fractions() {
    let scene = InclinedPlane::new(0.12, -0.07, 0.30).expect("non-vacuous");
    let cameras = [NadirCamera {
        width: 64,
        height: 64,
        focal_px: 160.0,
        position: [0.0, 0.0, 2.05],
    }];
    let params = SessionParams {
        voxel_size: 0.01,
        truncation_voxels: 4.0,
        block_capacity: 2048,
        w_max: 64,
        w_provider: 1,
        carve: false,
    };
    let (_, view) = run_depth_session(
        &scene,
        &cameras,
        &params,
        5.0,
        ProviderId::new(1),
        1_000_000,
        1_000_000,
        Duration::from_secs(60),
    )
    .expect("session runs");
    // The 64-px view spans ~0.7 m; evaluate 2 m — most cells are gaps.
    let region = EvalRegion::from_metres(-1.0, 1.0, -1.0, 1.0, 0.01).expect("valid");
    let accuracy = evaluate_dem(&view, &scene, &region, 0.01);
    assert!(accuracy.observed > 0, "the covered middle is observed");
    assert!(
        accuracy.unobserved > 0,
        "the uncovered rim must be reported"
    );
    assert!(
        accuracy.unobserved_fraction() > 0.5,
        "most of the 2 m square is uncovered: {accuracy}"
    );
    let sum =
        accuracy.observed_fraction() + accuracy.stale_fraction() + accuracy.unobserved_fraction();
    assert!(
        (sum - 1.0).abs() < 1e-12,
        "fractions account for every cell"
    );
    assert!(accuracy.to_string().contains("Unobserved"));
}

#[test]
fn carving_session_runs_and_fuses() {
    let scene = InclinedPlane::new(0.12, -0.07, 0.30).expect("non-vacuous");
    let cameras = [NadirCamera {
        width: 128,
        height: 128,
        focal_px: 320.0,
        position: [0.0, 0.01, 2.05],
    }];
    let params = SessionParams {
        voxel_size: 0.01,
        truncation_voxels: 4.0,
        block_capacity: 4096,
        w_max: 64,
        w_provider: 1,
        carve: true,
    };
    let (output, view) = run_depth_session(
        &scene,
        &cameras,
        &params,
        5.0,
        ProviderId::new(1),
        1_000_000,
        1_000_000,
        Duration::from_secs(60),
    )
    .expect("carving session runs");
    assert!(output.stats.fused_updates > 0, "carving must fuse");
    let region = EvalRegion::from_metres(-0.2, 0.2, -0.2, 0.2, 0.01).expect("valid");
    let accuracy = evaluate_dem(&view, &scene, &region, 0.01);
    let errors = accuracy.errors.expect("plane is observed");
    // Carving over an unoccluded plane must not corrupt the surface: the
    // sight-line pushes stop at the band's far edge (d saturates +trunc).
    assert!(
        errors.rms_m <= A2A_TARGET_RMS_M,
        "carved plane RMS {:.4} mm blew the 1 mm RMS target",
        errors.rms_m * 1e3
    );
}

/// Advancing the caller-supplied session time past `stale_after` turns
/// measured cells `Stale`: they leave the scored set but stay counted —
/// and with zero `Observed` cells no error statistic is fabricated.
#[test]
fn stale_cells_are_counted_but_never_scored() {
    let scene = InclinedPlane::new(0.12, -0.07, 0.30).expect("non-vacuous");
    let cameras = [NadirCamera {
        width: 64,
        height: 64,
        focal_px: 160.0,
        position: [0.0, 0.0, 2.05],
    }];
    let params = SessionParams {
        voxel_size: 0.01,
        truncation_voxels: 4.0,
        block_capacity: 2048,
        w_max: 64,
        w_provider: 1,
        carve: false,
    };
    let (_, mut view) = run_depth_session(
        &scene,
        &cameras,
        &params,
        5.0,
        ProviderId::new(1),
        1_000_000,
        1_000_000,
        Duration::from_secs(60),
    )
    .expect("session runs");
    let region = EvalRegion::from_metres(-0.1, 0.1, -0.1, 0.1, 0.01).expect("valid");
    let fresh = evaluate_dem(&view, &scene, &region, 0.01);
    assert!(fresh.observed > 0);
    assert_eq!(fresh.stale, 0);

    // 120 s later (> stale_after = 60 s): classification only, no rescan.
    view.set_now(auga_core::Timestamp::from_nanos(
        1_000_000 + 120_000_000_000,
    ));
    let aged = evaluate_dem(&view, &scene, &region, 0.01);
    assert_eq!(
        aged.stale, fresh.observed,
        "every measured cell is now Stale"
    );
    assert_eq!(aged.observed, 0);
    assert!(aged.errors.is_none(), "no Observed cells -> no statistic");
    assert!(aged.to_string().contains("no Observed cell"));
}
