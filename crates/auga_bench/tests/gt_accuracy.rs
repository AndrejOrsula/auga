//! Process-level, end to end: analytic scene → real
//! [`CpuIntegrator`](auga_fusion::cpu::CpuIntegrator) → real
//! [`DemView`](auga_fusion::dem::DemView) → a ground-truth artifact written
//! as TOML text, read back through [`auga_bench::ground_truth::load`], and
//! judged by [`auga_bench::accuracy::evaluate_gt_points`].
//!
//! **The two populations are compared directly**: with one ground-truth point
//! at each column centre, the point and cell statistics for the same view are
//! *bit-identical*. Moving those points four tenths of a cell off centre on the
//! same map, truth function, columns, and count multiplies RMS by about five
//! while leaving the noise term unchanged. The statistics measure different
//! quantities despite matching at the column centres.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "tests may panic on violated preconditions"
)]

use std::fmt::Write as _;
use std::path::PathBuf;

use auga_bench::accuracy::{
    EvalRegion, GtPointAccuracy, NadirCamera, SessionParams, evaluate_dem, evaluate_gt_points,
    extract_dem, run_depth_session,
};
use auga_bench::analytic::{AnalyticScene, InclinedPlane};
use auga_bench::ground_truth::load;
use auga_core::{DemColumn, Duration, ProviderId, Timestamp};
use auga_fusion::dem::{DemSigmaInputs, DemView, DemViewParams};

/// The committed miniature session for this file. Deliberately **not** the
/// tier-1 golden's session (`tests/golden.rs` owns that one and nothing
/// here may move its pins): a different plane, a different camera and a
/// different stamp.
const VOXEL_M: f32 = 0.01;
const PLANE: (f64, f64, f64) = (0.15, -0.08, 0.20);
const STAMP_NANOS: i64 = 4_000_000;

/// The evaluated square, metres — inside the nadir view's footprint but
/// close enough to its edge that the DEM has honest gaps to account for.
const EVAL: (f64, f64) = (-0.15, 0.15);

fn scene() -> InclinedPlane {
    InclinedPlane::new(PLANE.0, PLANE.1, PLANE.2).expect("non-vacuous plane")
}

/// Fuses the miniature session and extracts its DEM at `now`.
fn session(now_nanos: i64, stale_after: Duration) -> DemView {
    let camera = NadirCamera {
        width: 64,
        height: 64,
        focal_px: 320.0,
        position: [0.005, -0.01, 1.6],
    };
    let params = SessionParams {
        voxel_size: VOXEL_M,
        truncation_voxels: 4.0,
        block_capacity: 1024,
        w_max: 64,
        w_provider: 1,
        carve: false,
    };
    let (output, _) = run_depth_session(
        &scene(),
        &[camera],
        &params,
        5.0,
        ProviderId::new(1),
        STAMP_NANOS,
        1_000_000,
        Duration::from_secs(60),
    )
    .expect("session fuses");
    extract_dem(&output.map, Timestamp::from_nanos(now_nanos), stale_after).expect("view builds")
}

fn column_centres() -> Vec<(f64, f64)> {
    let region = EvalRegion::from_metres(EVAL.0, EVAL.1, EVAL.0, EVAL.1, VOXEL_M).expect("region");
    let v = f64::from(VOXEL_M);
    region
        .columns()
        .map(|c| ((c.x as f64 + 0.5) * v, (c.y as f64 + 0.5) * v))
        .collect()
}

/// One ground-truth point to write: position, σ_gt and stratum label.
struct Point {
    position_m: [f64; 3],
    sigma_gt_m: f64,
    stratum: &'static str,
}

/// Truth from the scene at `(x, y)`, with a stated σ_gt.
fn truth_point(x: f64, y: f64, sigma_gt_m: f64, stratum: &'static str) -> Point {
    Point {
        position_m: [x, y, scene().dem_height(x, y)],
        sigma_gt_m,
        stratum,
    }
}

/// Renders a complete, valid ground-truth artifact. Floats are written with
/// `{:?}` — Rust's shortest round-tripping form — so a truth height survives
/// the text exactly and the comparison below is not a comparison of
/// serialisation error.
fn artifact(points: &[Point], coverage: &[(&str, u32, u32)], unplanned: u32) -> String {
    let mut out = String::new();
    // `points` and `coverage` are required keys of the format: an empty one
    // is written as `[]` (which is what `toml::to_string` emits for an empty
    // `Vec`), and it must precede the tables, TOML-style.
    let empty_points = if points.is_empty() {
        "\npoints = []"
    } else {
        ""
    };
    let empty_coverage = if coverage.is_empty() {
        "\ncoverage = []"
    } else {
        ""
    };
    write!(
        out,
        "format_version = 2
unplanned_points = {unplanned}{empty_points}{empty_coverage}

[header]
tool = \"auga capture ground-truth\"
tool_version = \"0.1.0\"
body = 3

[header.protocol_identity]
schema_version = 1
protocol_id = \"probe-contact\"
protocol_version = \"1\"
definition_hash = \"0000000000000000000000000000000000000000000000000000000000000000\"

[header.material]
material_id = \"loose-regolith\"
penetration_sigma_m = 0.003
maturity = \"provisional\"
characterisation_hash = \"1111111111111111111111111111111111111111111111111111111111111111\"

[header.session]
config_hash = \"0000000000000000000000000000000000000000000000000000000000000000\"
calibration_hash = \"af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262\"
stream_hash = \"acb40725fdc630be3467a554961f11ec2215f368edfd842fe3845e4c2d0488e1\"

[header.pivot_artifact]
tip_offset_m = [0.1234, -0.0567, 0.21]
rms_m = 4.3118028398592294e-16
rotation_spread = 0.4496540488790522
sample_count = 60
session_config_hash = \"0000000000000000000000000000000000000000000000000000000000000000\"
session_calibration_hash = \"af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262\"
session_stream_hash = \"732a7262a8c9e9dce6c8ea320eb34727c5052cb1d2a2982999d4543c0bf34b2f\"

[header.config.dwell]
radius_m = 0.005
min_duration_s = 0.5
min_samples = 5
max_gap_s = 0.05

[header.config.plan.grid]
x_min_m = -0.15
x_max_m = 0.15
y_min_m = -0.15
y_max_m = 0.15
rows = 1
cols = 1
target_per_cell = 10
"
    )
    .expect("String write cannot fail");
    for (i, p) in points.iter().enumerate() {
        let t = 1_000_000_i64 * (i as i64 + 1);
        write!(
            out,
            "
[[points]]
position_m = [{:?}, {:?}, {:?}]
sigma_gt_m = {:?}
stratum = \"{}\"
t_start_ns = {t}
t_end_ns = {}

[points.sigma]
scatter_m = 0.0
mean_marker_error_m = 0.0002
tracking_m = 0.0002
pivot_m = 4.3118028398592294e-16
penetration_m = 0.003

[points.dwell]
samples = 60
duration_s = 0.59
scatter_m = 0.0
",
            p.position_m[0],
            p.position_m[1],
            p.position_m[2],
            p.sigma_gt_m,
            p.stratum,
            t + 590_000_000,
        )
        .expect("String write cannot fail");
    }
    for (stratum, target, captured) in coverage {
        write!(
            out,
            "
[[coverage]]
stratum = \"{stratum}\"
target = {target}
captured = {captured}
"
        )
        .expect("String write cannot fail");
    }
    out
}

/// Writes the artifact under `CARGO_TARGET_TMPDIR`, loads it back through
/// the real reader and evaluates it against `view`.
fn evaluate(name: &str, text: &str, view: &DemView) -> GtPointAccuracy {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::write(&path, text).unwrap();
    let file = load(&path).unwrap();
    evaluate_gt_points(&file, view, VOXEL_M).unwrap()
}

/// Compare point and cell statistics on identical ground truth: one point at every
/// column centre of the evaluated square, carrying the scene's exact height:
/// the point statistic and the cell statistic of the *same* view are
/// bit-identical, over the same count, with the same gaps counted.
///
/// That is the one configuration in which the two populations are the same
/// quantity — and it is why the percentile convention is shared while the
/// type is not.
#[test]
fn at_column_centres_the_point_statistic_equals_the_cell_statistic_exactly() {
    let view = session(STAMP_NANOS, Duration::from_secs(60));
    let points: Vec<Point> = column_centres()
        .into_iter()
        .map(|(x, y)| truth_point(x, y, 0.003, "grid:r0:c0"))
        .collect();
    let n = points.len();
    let accuracy = evaluate(
        "gt_centres.toml",
        &artifact(&points, &[("grid:r0:c0", n as u32, n as u32)], 0),
        &view,
    );

    let region = EvalRegion::from_metres(EVAL.0, EVAL.1, EVAL.0, EVAL.1, VOXEL_M).expect("region");
    let cells = evaluate_dem(&view, &scene(), &region, VOXEL_M).expect("evaluation succeeds");

    assert_eq!(accuracy.total(), Some(n), "every point is accounted for");
    assert_eq!(
        cells.total(),
        Some(n),
        "the region has one column per point"
    );
    assert_eq!(
        accuracy.observed, cells.observed,
        "the same cells are Observed either way"
    );
    assert_eq!(accuracy.stale, cells.stale);
    assert_eq!(accuracy.unobserved, cells.unobserved);
    assert!(
        accuracy.observed > 0 && accuracy.unobserved > 0,
        "the fixture must exercise both a scored and a gap population: \
         observed {} unobserved {}",
        accuracy.observed,
        accuracy.unobserved
    );

    let points_stats = accuracy.observed_errors.expect("observed > 0");
    let cells_stats = cells.errors.expect("observed > 0");
    assert_eq!(points_stats.n, cells.observed);
    for (name, point_value, cell_value) in [
        ("rms", points_stats.rms_m, cells_stats.rms_m),
        ("bias", points_stats.bias_m, cells_stats.bias_m),
        ("max", points_stats.max_m, cells_stats.max_m),
    ] {
        assert!(
            point_value == cell_value,
            "{name}: point population {point_value:.17e} != cell population {cell_value:.17e} \
             — with a point at every column centre these must be the same number"
        );
    }
    assert!(
        (accuracy.observed_fraction().unwrap() - cells.observed_fraction().unwrap()).abs() < 1e-15,
        "the observability fractions must agree too"
    );
}

/// The same points, in the **same columns**, on the same map, moved off
/// centre: the RMS moves by more than 4×. The DEM is piecewise constant per
/// column, so a point away from its column's centre carries a sub-cell term
/// `≈ |∇h · offset|` — a property of comparing a cell-wise product against a
/// point measurement, and the reason a point-population RMS may not be read
/// as a cell population's even when the two populations have the same size.
///
/// The offset is `(+0.4, −0.4)` cells — the plane's steepest in-cell
/// direction, since its `x` and `y` slopes have opposite signs, and still
/// well inside the cell, so not one point changes column.
#[test]
fn off_centre_points_are_a_different_number_on_the_same_map() {
    let view = session(STAMP_NANOS, Duration::from_secs(60));
    let v = f64::from(VOXEL_M);
    let offset = 0.4 * v;
    let centres = column_centres();

    let at_centres: Vec<Point> = centres
        .iter()
        .map(|&(x, y)| truth_point(x, y, 0.003, "grid:r0:c0"))
        .collect();
    let n = at_centres.len() as u32;
    let centre = evaluate(
        "gt_centres_b.toml",
        &artifact(&at_centres, &[("grid:r0:c0", n, n)], 0),
        &view,
    );
    let centre_stats = centre.observed_errors.expect("observed > 0");

    let off_centre: Vec<Point> = centres
        .iter()
        .map(|&(x, y)| truth_point(x + offset, y - offset, 0.003, "grid:r0:c0"))
        .collect();
    let off = evaluate(
        "gt_off_centre.toml",
        &artifact(&off_centre, &[("grid:r0:c0", n, n)], 0),
        &view,
    );
    let off_stats = off.observed_errors.expect("observed > 0");

    assert_eq!(
        (off.observed, off.stale, off.unobserved),
        (centre.observed, centre.stale, centre.unobserved),
        "the offset must not move a point out of its column: same columns, same states"
    );
    assert_eq!(off_stats.n, centre_stats.n, "same population size");
    assert!(
        off_stats.rms_m > 4.0 * centre_stats.rms_m,
        "off-centre RMS {:.4} mm must be far above the cell-centre RMS {:.4} mm — \
         otherwise the sub-cell term this test exists to show is not being measured",
        off_stats.rms_m * 1e3,
        centre_stats.rms_m * 1e3,
    );
    // What the geometry predicts, in closed form: the plane's height change
    // over the offset, `|a·Δx + b·Δy|` = `|a − b|·offset` for this diagonal.
    let predicted = (PLANE.0 - PLANE.1).abs() * offset;
    assert!(
        (0.9 * predicted..1.2 * predicted).contains(&off_stats.rms_m),
        "off-centre RMS {:.4} mm is not the plane's own sub-cell term ({:.4} mm); \
         if it is not that, this test is measuring something else",
        off_stats.rms_m * 1e3,
        predicted * 1e3,
    );
    // **This is why bias is reported apart from noise.** Shifting every
    // point by the same vector adds a constant to every error, so the whole
    // 5× move in RMS is bias: the noise term is unchanged to within a part
    // in a million, and an RMS quoted alone would read as five times worse
    // measurement when nothing about the measurement got noisier.
    assert!(
        off_stats.bias_m.abs() > 4.0 * centre_stats.bias_m.abs(),
        "off-centre bias {:.4} mm vs {:.4} mm",
        off_stats.bias_m * 1e3,
        centre_stats.bias_m * 1e3,
    );
    assert!(
        (off_stats.std_m - centre_stats.std_m).abs() < 1e-9,
        "the noise term must not move: {:.6} mm vs {:.6} mm",
        off_stats.std_m * 1e3,
        centre_stats.std_m * 1e3,
    );
    assert!(
        (off_stats.bias_m.abs() - predicted).abs() < 0.05 * predicted,
        "the bias {:.4} mm is the plane's own height change over the offset ({:.4} mm)",
        off_stats.bias_m * 1e3,
        predicted * 1e3,
    );
}

/// A headline figure must include its
/// observability fraction and its σ_gt. Everything the display owes is
/// present on a fixture with real numbers in it — including on a
/// population with **no** gaps, so a fraction line that only appeared when
/// something was missing would fail here.
#[test]
fn a_headline_figure_never_prints_without_its_accounting() {
    let view = session(STAMP_NANOS, Duration::from_secs(60));
    // A handful of interior points, all comfortably inside the view.
    let points: Vec<Point> = [
        (-0.02, 0.01, 0.003),
        (0.0, 0.0, 0.003),
        (0.03, -0.02, 0.003),
        (0.05, 0.04, 0.003),
    ]
    .into_iter()
    .map(|(x, y, z)| truth_point(x, y, z, "cluster:crater_rim"))
    .collect();
    let accuracy = evaluate(
        "gt_headline.toml",
        &artifact(&points, &[("cluster:crater_rim", 20, 4)], 2),
        &view,
    );
    assert_eq!(
        accuracy.observed, 4,
        "all four interior points are Observed"
    );
    assert_eq!(accuracy.unobserved, 0, "no gap in this fixture");

    // The header reports the carried uncertainty in millimetres and preserves its value.
    assert_eq!(accuracy.penetration_sigma_m, 0.003, "the header's σ term");

    let shown = accuracy.to_string();
    let observed = accuracy
        .observed_errors
        .as_ref()
        .expect("four Observed points");
    // Independently convert the typed metre value to the display unit. This
    // catches a formatter that prints `rms_m` under an `mm` label.
    let expected_rms_mm = observed.rms_m * 1_000.0;
    assert!(
        expected_rms_mm > 0.1,
        "fixture must have a nonzero, display-distinguishable RMS: {expected_rms_mm} mm"
    );
    let expected_rms =
        format!("over 4 ground-truth points in Observed cells: RMS {expected_rms_mm:.4} mm");
    assert!(
        shown.contains(&expected_rms),
        "formatted Observed RMS must use the millimetre conversion `{expected_rms}`:\n{shown}"
    );
    for owed in [
        "over 4 ground-truth points in Observed cells",
        "RMS",
        "MAE",
        "p95",
        "bias",
        "reported separately from noise",
        "their σ_gt",
        "point cell states (gaps never silently excluded)",
        "Observed 4 (100.00%)",
        "σ_gt over all 4 evaluated points",
        "header penetration σ 3.0000 mm",
        "coverage against plan: 4 captured of 20 targeted over 1 strata",
        "1 short of target",
        "2 unplanned points",
    ] {
        assert!(shown.contains(owed), "missing `{owed}` from:\n{shown}");
    }
    // The DEM error is millimetre-accurate here and σ_gt is 3 mm; the
    // σ_gt caveat applies to this figure.
    assert!(shown.contains("σ_gt caveat"), "{shown}");
}

/// Numeric headline metrics come from this known error population, not just
/// their labels. Four absolute errors are 1, 2, 3 and 20 mm: MAE is 6.5 mm,
/// while nearest-rank p95 is 20 mm (the median is 2 mm).
#[test]
fn headline_mae_and_p95_match_independently_known_point_errors() {
    let view = session(STAMP_NANOS, Duration::from_secs(60));
    let cell = view
        .cell(DemColumn::new(0, 0))
        .expect("the interior column is extracted");
    let dem_height_m = f64::from(cell.estimate().expect("interior is observed").height);
    let errors_m = [0.001, 0.002, 0.003, 0.020];
    let points: Vec<Point> = errors_m
        .iter()
        .map(|&error_m| Point {
            position_m: [0.005, 0.005, dem_height_m - error_m],
            sigma_gt_m: 0.003,
            stratum: "cluster:metric_oracle",
        })
        .collect();
    let accuracy = evaluate(
        "gt_numeric_metrics.toml",
        &artifact(&points, &[("cluster:metric_oracle", 4, 4)], 0),
        &view,
    );
    assert_eq!(accuracy.observed, 4, "all metric-oracle points are scored");

    // Hand calculation from the fixture: (1 + 2 + 3 + 20) / 4 = 6.5 mm.
    // Sorted absolute errors are [1, 2, 3, 20] mm; ceil(.95 × 4) − 1 = 3,
    // so p95 is 20 mm, distinct from the nearest-rank median (2 mm).
    let shown = accuracy.to_string();
    assert!(
        shown.contains("MAE 6.5000 mm"),
        "expected hand-calculated MAE from [1, 2, 3, 20] mm:\n{shown}"
    );
    assert!(
        shown.contains("|err| p95 20.0000 / max 20.0000 mm"),
        "expected nearest-rank p95 from [1, 2, 3, 20] mm, distinct from median 2 mm:\n{shown}"
    );
}

/// A voxel size that cannot place a point in a column is refused before
/// anything is scored — the parameter is not defaulted, and an evaluation
/// against a nonsense grid is not a small error, it is no measurement.
#[test]
fn an_unusable_voxel_size_is_refused_before_anything_is_scored() {
    let view = session(STAMP_NANOS, Duration::from_secs(60));
    let points = [truth_point(0.0, 0.0, 0.003, "grid:r0:c0")];
    let text = artifact(&points, &[("grid:r0:c0", 10, 1)], 0);
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("gt_voxel.toml");
    std::fs::write(&path, &text).unwrap();
    let file = load(&path).unwrap();
    for bad in [0.0_f32, -0.01, f32::NAN, f32::INFINITY] {
        let error = evaluate_gt_points(&file, &view, bad).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("voxel_size must be finite and > 0"),
            "{bad}: {error}"
        );
    }
    // Control: the same file and the same view at the real voxel size do
    // produce a figure, so the refusals above are the voxel size.
    let accuracy = evaluate_gt_points(&file, &view, VOXEL_M).unwrap();
    assert_eq!(accuracy.total(), Some(1));
}

#[test]
fn evaluator_requires_the_view_map_voxel_size_bit_for_bit() {
    let view = session(STAMP_NANOS, Duration::from_secs(60));
    let points = [truth_point(0.0, 0.0, 0.003, "grid:r0:c0")];
    let text = artifact(&points, &[("grid:r0:c0", 1, 1)], 0);
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("gt_voxel_binding.toml");
    std::fs::write(&path, text).unwrap();
    let file = load(&path).unwrap();

    let scored = evaluate_gt_points(&file, &view, VOXEL_M).unwrap();
    assert_eq!(scored.total(), Some(1));

    let error =
        evaluate_gt_points(&file, &view, f32::from_bits(VOXEL_M.to_bits() + 1)).unwrap_err();
    assert!(matches!(
        error,
        auga_bench::accuracy::AccuracyError::VoxelSizeMismatch { requested, view: Some(actual) }
            if requested.to_bits() == f32::from_bits(VOXEL_M.to_bits() + 1).to_bits()
                && actual.to_bits() == VOXEL_M.to_bits()
    ));
    assert!(error.to_string().contains("requested"));
    assert!(error.to_string().contains("DEM view"));
}

#[test]
fn evaluator_rejects_a_view_that_has_not_been_populated_from_a_map() {
    let view = DemView::new(
        DemViewParams {
            stale_after: Duration::ZERO,
            sigma: DemSigmaInputs::new(0.0, 0.0, 0.0).unwrap(),
        },
        Timestamp::ORIGIN,
    )
    .unwrap();
    assert_eq!(view.voxel_size(), None);
    let points = [truth_point(0.0, 0.0, 0.003, "grid:r0:c0")];
    let text = artifact(&points, &[("grid:r0:c0", 1, 1)], 0);
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("gt_unpopulated_view.toml");
    std::fs::write(&path, text).unwrap();
    let file = load(&path).unwrap();
    let error = evaluate_gt_points(&file, &view, VOXEL_M).unwrap_err();
    assert!(matches!(
        error,
        auga_bench::accuracy::AccuracyError::VoxelSizeMismatch { requested, view: None }
            if requested.to_bits() == VOXEL_M.to_bits()
    ));
    assert!(error.to_string().contains("requested"));
    assert!(error.to_string().contains("None"));
}

/// Two strata short by the same amount: the worst-shortfall report keeps the
/// **first** in file order, because a report that reshuffles on a tie is not
/// deterministic and its doc comment says so.
#[test]
fn a_tied_worst_shortfall_keeps_the_first_row_in_file_order() {
    let view = session(STAMP_NANOS, Duration::from_secs(60));
    let points = [truth_point(0.0, 0.0, 0.003, "grid:r0:c0")];
    let accuracy = evaluate(
        "gt_tie.toml",
        &artifact(&points, &[("grid:r0:c0", 10, 4), ("grid:r0:c1", 10, 4)], 0),
        &view,
    );
    assert_eq!(accuracy.coverage.strata, 2);
    assert_eq!(accuracy.coverage.short_strata, 2);
    let worst = accuracy
        .coverage
        .worst_shortfall
        .as_ref()
        .expect("both are short");
    assert_eq!(worst.stratum, "grid:r0:c0", "the tie keeps the first row");
    assert_eq!((worst.captured, worst.target), (4, 10));
    assert!(
        accuracy
            .to_string()
            .contains("(worst `grid:r0:c0`: 4 of 10)"),
        "{accuracy}"
    );
}

/// Points that land where the map has no estimate are counted, never
/// scored, and the refusal is what gets printed — no number is invented
/// from an empty population.
#[test]
fn points_outside_the_map_produce_a_refusal_not_a_number() {
    let view = session(STAMP_NANOS, Duration::from_secs(60));
    let points: Vec<Point> = [(3.0, 3.0), (-4.0, 2.5)]
        .into_iter()
        .map(|(x, y)| truth_point(x, y, 0.003, "unplanned"))
        .collect();
    let accuracy = evaluate(
        "gt_outside.toml",
        &artifact(&points, &[("grid:r0:c0", 10, 0)], 2),
        &view,
    );
    assert_eq!(accuracy.observed, 0);
    assert_eq!(accuracy.unobserved, 2);
    assert_eq!(
        accuracy.outside_domain, 2,
        "both lay outside the DEM's extracted domain"
    );
    assert_eq!(
        accuracy.observed_errors, None,
        "no population, no statistic"
    );
    assert_eq!(accuracy.stale_errors, None);

    let shown = accuracy.to_string();
    assert!(
        shown.contains("over 0 ground-truth points in Observed cells: no error statistic"),
        "{shown}"
    );
    assert!(
        !shown.contains("RMS 0.0000 mm"),
        "nothing fabricated:\n{shown}"
    );
    assert!(shown.contains("Observed 0 (0.00%)"), "{shown}");
    assert!(
        shown.contains("2 outside the DEM's extracted domain"),
        "{shown}"
    );
    // σ_gt is still reported for points that could not be scored: it is the
    // uncertainty of the truth, not of the map.
    assert!(
        shown.contains("σ_gt over all 2 evaluated points"),
        "{shown}"
    );
}

/// A `Stale` cell is scored **separately** and never merged into the
/// headline: the same points, the same map, judged at a later session time.
#[test]
fn stale_cells_are_a_separate_population_from_observed_ones() {
    let fresh = session(STAMP_NANOS, Duration::from_secs(60));
    let late = session(STAMP_NANOS + 3_600_000_000_000, Duration::from_secs(1));
    let points: Vec<Point> = [(-0.02, 0.01), (0.0, 0.0), (0.03, -0.02)]
        .into_iter()
        .map(|(x, y)| truth_point(x, y, 0.003, "grid:r0:c0"))
        .collect();
    let text = artifact(&points, &[("grid:r0:c0", 10, 3)], 0);

    let now = evaluate("gt_fresh.toml", &text, &fresh);
    assert_eq!((now.observed, now.stale), (3, 0));
    assert!(now.observed_errors.is_some() && now.stale_errors.is_none());

    let later = evaluate("gt_stale.toml", &text, &late);
    assert_eq!(
        (later.observed, later.stale),
        (0, 3),
        "every cell is Stale at the later session time"
    );
    assert_eq!(
        later.observed_errors, None,
        "a Stale population must never fill the Observed headline"
    );
    let stale_stats = later.stale_errors.expect("three Stale points");
    assert_eq!(stale_stats.n, 3);
    let shown = later.to_string();
    assert!(
        shown.contains("over 0 ground-truth points in Observed cells: no error statistic"),
        "{shown}"
    );
    assert!(
        shown.contains("over 3 ground-truth points in Stale cells: RMS"),
        "{shown}"
    );
    assert!(shown.contains("Stale 3 (100.00%)"), "{shown}");
}

/// A point that cannot be placed or cannot carry an uncertainty is refused
/// by index, and **nothing** is scored: a partial figure over a population
/// nobody chose is worse than no figure. A non-finite position is refused
/// earlier, when the artifact is parsed, and the refusal names the same
/// index; a finite but negative σ_gt parses and is refused by the
/// evaluator.
#[test]
fn an_unscorable_point_refuses_the_whole_evaluation_by_index() {
    let view = session(STAMP_NANOS, Duration::from_secs(60));
    // Point 0 is ordinary; point 1 carries the anchors, each unique in the
    // file, so every refusal below must name index **1**.
    let base = artifact(
        &[
            truth_point(0.01, 0.01, 0.003, "grid:r0:c0"),
            Point {
                position_m: [0.0, 0.0, 0.2],
                sigma_gt_m: 0.0035,
                stratum: "grid:r0:c0",
            },
        ],
        &[("grid:r0:c0", 10, 2)],
        0,
    );
    let parse_refusals = [
        (
            "gt_nan_xy.toml",
            "position_m = [0.0, 0.0, 0.2]",
            "position_m = [nan, 0.0, 0.2]",
            "points[1].position_m[0] must be finite",
        ),
        (
            "gt_inf_z.toml",
            "position_m = [0.0, 0.0, 0.2]",
            "position_m = [0.0, 0.0, inf]",
            "points[1].position_m[2] must be finite",
        ),
    ];
    for (name, needle, replacement, expected) in parse_refusals {
        let text = base.replacen(needle, replacement, 1);
        assert_ne!(text, base, "{name}: no anchor for `{needle}`");
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
        std::fs::write(&path, &text).unwrap();
        let message = load(&path).unwrap_err().to_string();
        assert!(message.contains(expected), "{name}: {message}");
    }
    let cases = [(
        "gt_neg_sigma.toml",
        "sigma_gt_m = 0.0035",
        "sigma_gt_m = -0.0035",
        "sigma_gt_m",
    )];
    for (name, needle, replacement, expected) in cases {
        let text = base.replacen(needle, replacement, 1);
        assert_ne!(text, base, "{name}: no anchor for `{needle}`");
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
        std::fs::write(&path, &text).unwrap();
        let file = load(&path).unwrap();
        let error = evaluate_gt_points(&file, &view, VOXEL_M).unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("ground-truth point 1 cannot be scored"),
            "{name}: the refusal must name the offending index: {message}"
        );
        assert!(message.contains(expected), "{name}: {message}");
    }
    // Control: the unmutated fixture evaluates, so the refusals above are
    // the mutation and not the fixture.
    let accuracy = evaluate("gt_refusal_control.toml", &base, &view);
    assert_eq!(accuracy.total(), Some(2));
}

/// A σ_gt of exactly zero is admitted — exact synthetic truth has
/// no probe and no penetration error — and the caveat does not fire for it.
#[test]
fn an_exact_truth_with_zero_sigma_is_admitted() {
    let view = session(STAMP_NANOS, Duration::from_secs(60));
    let points: Vec<Point> = [(0.0, 0.0), (0.02, 0.02)]
        .into_iter()
        .map(|(x, y)| truth_point(x, y, 0.0, "grid:r0:c0"))
        .collect();
    let accuracy = evaluate(
        "gt_zero_sigma.toml",
        &artifact(&points, &[("grid:r0:c0", 2, 2)], 0),
        &view,
    );
    let stats = accuracy.observed_errors.expect("observed > 0");
    assert_eq!(stats.sigma_gt.rms_m, 0.0);
    assert!(
        !stats.is_below_sigma_gt(),
        "nothing is below a zero uncertainty"
    );
    let shown = accuracy.to_string();
    assert!(!shown.contains("σ_gt caveat"), "{shown}");
    assert!(
        shown.contains("σ_gt over all 2 evaluated points"),
        "{shown}"
    );
}

/// The degenerate extreme: an artifact with no point at all. Everything
/// refuses, the accounting still prints, and no fraction is a `NaN`.
#[test]
fn an_artifact_with_no_point_reports_nothing_rather_than_zero() {
    let view = session(STAMP_NANOS, Duration::from_secs(60));
    let accuracy = evaluate(
        "gt_empty.toml",
        &artifact(&[], &[("grid:r0:c0", 10, 0)], 0),
        &view,
    );
    assert_eq!(accuracy.total(), Some(0));
    assert_eq!(accuracy.observed_errors, None);
    assert_eq!(accuracy.stale_errors, None);
    assert_eq!(accuracy.sigma_gt, None);
    assert_eq!(accuracy.observed_fraction(), Some(0.0));
    assert!(accuracy.observed_fraction().is_some_and(f64::is_finite));
    let shown = accuracy.to_string();
    assert!(
        shown.contains("σ_gt over all 0 evaluated points: none"),
        "{shown}"
    );
    assert!(shown.contains("of 0 evaluated points"), "{shown}");
    assert!(
        shown.contains("coverage against plan: 0 captured of 10 targeted"),
        "the plan asked for ten and got none — the loudest thing an empty \
         artifact has to say:\n{shown}"
    );
}
