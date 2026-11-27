//! Tests `DemView` interpolation, uncertainty, freshness, gap handling,
//! incremental updates, and determinism.

#![allow(
    clippy::unwrap_used,
    reason = "tests may panic on violated preconditions"
)]

use auga_bench::analytic::{AnalyticScene, InclinedPlane, SphereOnPlane};
use auga_core::map::{BlockId, Map, MapParams, SDF_FIXED_ONE, VoxelIndex, sdf_to_fixed};
use auga_core::{
    Covariance6, DemCell, DemColumn, DerivedView, DirtySet, Duration, FrameTransformUncertainty,
    PositiveFinite, Timestamp, UnobservedReason,
};
use auga_fusion::dem::{DemSigmaInputs, DemView, DemViewParams};

const VOXEL_SIZE: f32 = 0.05;
const TRUNC_VOXELS: f32 = 4.0; // truncation distance 0.2 m

fn new_map() -> Map {
    Map::new(MapParams {
        voxel_size: VOXEL_SIZE,
        truncation_voxels: TRUNC_VOXELS,
        block_capacity: 4096,
        bounds: None,
    })
    .expect("valid map params")
}

fn zero_sigma() -> DemSigmaInputs {
    DemSigmaInputs::new(0.0, 0.0, 0.0).expect("zeros are stated, valid inputs")
}

fn new_view(sigma: DemSigmaInputs, stale_after: Duration, now: Timestamp) -> DemView {
    DemView::new(DemViewParams { stale_after, sigma }, now).expect("valid view params")
}

/// Writes one observed voxel at global voxel coordinates, band-encoded.
fn set_voxel_at(map: &mut Map, gx: i64, gy: i64, gz: i64, d: f32, sources: u8, stamp: Timestamp) {
    set_voxel_full(map, gx, gy, gz, d, 1, 0, sources, stamp);
}

#[allow(clippy::too_many_arguments)] // test helper, explicit over bundled
fn set_voxel_full(
    map: &mut Map,
    gx: i64,
    gy: i64,
    gz: i64,
    d: f32,
    weight: u16,
    m2: u16,
    sources: u8,
    stamp: Timestamp,
) {
    let trunc = map.truncation_distance();
    let id = BlockId::new(
        i32::try_from(gx.div_euclid(8)).expect("test coordinates fit i32"),
        i32::try_from(gy.div_euclid(8)).expect("test coordinates fit i32"),
        i32::try_from(gz.div_euclid(8)).expect("test coordinates fit i32"),
    );
    let vi = VoxelIndex::new(
        u8::try_from(gx.rem_euclid(8)).expect("rem_euclid(8) < 8"),
        u8::try_from(gy.rem_euclid(8)).expect("rem_euclid(8) < 8"),
        u8::try_from(gz.rem_euclid(8)).expect("rem_euclid(8) < 8"),
    )
    .expect("rem_euclid(8) < 8");
    let block = map.allocate(id, stamp).expect("capacity sized for tests");
    let mut vox = block.voxel(vi);
    vox.sdf = sdf_to_fixed(d, trunc).expect("finite test sdf");
    vox.weight = weight;
    vox.m2 = m2;
    vox.sources = sources;
    block.set_voxel(vi, vox);
    map.record_observation(id, stamp);
}

/// Samples `scene.sdf` at every voxel centre of the columns
/// `gx ∈ x_range, gy ∈ y_range` within the truncation band around the
/// column's top surface, weight 1, m2 0, sources 0b1 — truth by
/// mathematics, no integrator in the loop.
fn fill_scene(
    map: &mut Map,
    scene: &impl AnalyticScene,
    x_range: std::ops::Range<i64>,
    y_range: std::ops::Range<i64>,
    stamp: Timestamp,
) {
    let v = f64::from(map.voxel_size());
    let trunc = f64::from(map.truncation_distance());
    for gx in x_range {
        for gy in y_range.clone() {
            let cx = (gx as f64 + 0.5) * v;
            let cy = (gy as f64 + 0.5) * v;
            let h = scene.dem_height(cx, cy);
            let gz_lo = ((h - 2.0 * trunc) / v).floor() as i64;
            let gz_hi = ((h + 2.0 * trunc) / v).ceil() as i64;
            for gz in gz_lo..=gz_hi {
                let cz = (gz as f64 + 0.5) * v;
                let s = scene.sdf([cx, cy, cz]);
                if s.abs() <= trunc {
                    #[allow(clippy::cast_possible_truncation)] // |s| <= trunc, exact enough in f32
                    set_voxel_at(map, gx, gy, gz, s as f32, 0b1, stamp);
                }
            }
        }
    }
}

fn all_dirty(map: &Map) -> DirtySet {
    DirtySet::from_blocks(map.iter_sorted().map(|(id, _, _)| id).collect())
}

fn observed_estimate(cell: &DemCell) -> &auga_core::SurfaceEstimate {
    match cell {
        DemCell::Observed { estimate, .. } => estimate,
        other => panic!("expected Observed, got {other:?}"),
    }
}

// Sub-voxel interpolation against analytic truth

/// Plane scene: the TSDF is linear in z, so the lerp is exact up to the
/// fixed-point quantisation of its two endpoints.
///
/// With trunc = 0.2 and cosθ = 1/√(1+a²+b²), the bound is ≈ 6.4 µm;
/// asserted with 1.5× headroom for the f32 decode/encode rounding.
#[test]
fn plane_heights_match_truth_within_quantisation() {
    let scene = InclinedPlane::new(0.3, -0.15, 0.8).expect("non-vacuous plane");
    let mut map = new_map();
    let stamp = Timestamp::from_nanos(1_000);
    fill_scene(&mut map, &scene, 0..16, 0..16, stamp);

    let mut view = new_view(zero_sigma(), Duration::from_secs(60), stamp);
    let patch = view.update(&map, &all_dirty(&map));
    assert_eq!(patch.len(), 16 * 16);

    let v = f64::from(VOXEL_SIZE);
    let lsb = f64::from(map.truncation_distance()) / f64::from(SDF_FIXED_ONE);
    let cos_theta = 1.0 / (1.0 + 0.3_f64 * 0.3 + 0.15 * 0.15).sqrt();
    let tol = 1.5 * lsb / cos_theta;
    for (column, cell) in patch.cells() {
        let estimate = observed_estimate(cell);
        let truth = scene.dem_height((column.x as f64 + 0.5) * v, (column.y as f64 + 0.5) * v);
        let err = (f64::from(estimate.height) - truth).abs();
        assert!(
            err <= tol,
            "column {column:?}: |{h} - {truth}| = {err} > {tol}",
            h = estimate.height
        );
        assert_eq!(estimate.sources.bits(), 0b1);
    }
}

/// Sphere-on-plane scene: curvature makes the lerp second-order inexact.
///
/// Tolerances, derived: cap columns are restricted to ρ ≤ r/2 where the
/// surface slope gives cosθ ≥ cos 30° ≈ 0.866 and the vertical second
/// derivative of the sphere distance is ≤ ρ²/(r − v)³·(r − v)² ≈
/// ρ²/dist³ ≤ (r/2)²/(r − v)³; lerp bias ≤ (v²/8)·|s''|, plus the
/// quantisation bound of the plane test — total < 6e-4 m for r = 0.35,
/// v = 0.05. Ground columns use ρ ≥ 0.40 ≥ r + 0.05: there the crossing's
/// bracketing voxels (|ground sdf| ≤ v) satisfy
/// `sphere dist ≈ √(ρ²+r²) − r ≥ 0.18 > v`, so the union SDF equals the
/// flat plane at both endpoints and the flat-plane quantisation bound
/// applies (a kink higher in the band cannot create a crossing — the
/// sphere distance never changes sign outside the sphere).
#[test]
fn sphere_heights_match_truth_within_derived_tolerance() {
    let scene = SphereOnPlane::new(0.24, 0.1, -0.05, 0.35).expect("non-vacuous sphere");
    let mut map = new_map();
    let stamp = Timestamp::from_nanos(1_000);
    fill_scene(&mut map, &scene, -10..12, -12..10, stamp);

    let mut view = new_view(zero_sigma(), Duration::from_secs(60), stamp);
    let patch = view.update(&map, &all_dirty(&map));

    let v = f64::from(VOXEL_SIZE);
    let trunc = f64::from(map.truncation_distance());
    let lsb = trunc / f64::from(SDF_FIXED_ONE);
    let r = scene.radius();
    let (cx, cy) = (scene.centre()[0], scene.centre()[1]);
    let cap_tol = 6e-4;
    let ground_tol = 1.5 * lsb;
    let mut cap_checked = 0_u32;
    let mut ground_checked = 0_u32;
    for (column, cell) in patch.cells() {
        // The patch also covers allocated-but-never-filled edge columns
        // (block footprints are 8 columns wide); they are NeverObserved and
        // outside this test's accuracy region.
        if !(-10..12).contains(&column.x) || !(-12..10).contains(&column.y) {
            continue;
        }
        let x = (column.x as f64 + 0.5) * v;
        let y = (column.y as f64 + 0.5) * v;
        let rho = ((x - cx).powi(2) + (y - cy).powi(2)).sqrt();
        let (tol, counter) = if rho <= r / 2.0 {
            (cap_tol, &mut cap_checked)
        } else if rho >= 0.40 {
            (ground_tol, &mut ground_checked)
        } else {
            continue;
        };
        let estimate = observed_estimate(cell);
        let truth = scene.dem_height(x, y);
        let err = (f64::from(estimate.height) - truth).abs();
        assert!(
            err <= tol,
            "column {column:?} (rho {rho:.3}): |{h} - {truth}| = {err} > {tol}",
            h = estimate.height
        );
        *counter += 1;
    }
    assert!(cap_checked >= 20, "cap region must actually be exercised");
    assert!(
        ground_checked >= 50,
        "ground region must actually be exercised"
    );
}

// Five-term σ composition

/// One hand-built column: crossing midway between voxel centres at
/// z = 0.075 and z = 0.125 (sdf ±0.025), plus a padding pair.
fn single_crossing_map(stamp: Timestamp, m2: u16) -> Map {
    single_crossing_map_weighted(stamp, m2, 1)
}

fn single_crossing_map_weighted(stamp: Timestamp, m2: u16, weight: u16) -> Map {
    let mut map = new_map();
    for (gz, d) in [(3_i64, 0.075_f32), (2, 0.025), (1, -0.025), (0, -0.075)] {
        set_voxel_full(&mut map, 4, 4, gz, d, weight, m2, 0b1, stamp);
    }
    map
}

const COLUMN: DemColumn = DemColumn::new(4, 4);

/// Independent recomputation of σ_interp² and σ_voxel² for the
/// `single_crossing_map` bracketing pair (sdf ±0.025 m, trunc 0.2 m).
fn expected_map_variances(map: &Map, m2: u16, weight: u16) -> (f64, f64) {
    let trunc = f64::from(map.truncation_distance());
    let v = f64::from(VOXEL_SIZE);
    // Decoded endpoints (encode rounds to the nearest of 32767 steps).
    let s_u = f64::from(sdf_to_fixed(0.025, map.truncation_distance()).unwrap()) / 32767.0 * trunc;
    let s_l = -s_u;
    let span = s_u - s_l;
    let j_u = v * (-s_l) / (span * span);
    let j_l = v * s_u / (span * span);
    let lsb = trunc / 32767.0;
    let var_interp = (j_u * j_u + j_l * j_l) * lsb * lsb / 12.0;
    let weight_f64 = f64::from(weight);
    let var_per_voxel = f64::from(m2) / 256.0 / (weight_f64 * weight_f64) * trunc * trunc;
    let var_voxel = (j_u * j_u + j_l * j_l) * var_per_voxel;
    (var_interp, var_voxel)
}

#[test]
fn zero_inputs_sigma_is_exactly_voxel_plus_interp() {
    let stamp = Timestamp::from_nanos(1_000);
    // m2 = 64 → 0.25 band² of accumulated disagreement per voxel.
    let map = single_crossing_map(stamp, 64);
    let mut view = new_view(zero_sigma(), Duration::from_secs(60), stamp);
    let patch = view.update(&map, &all_dirty(&map));
    let estimate = observed_estimate(patch.get(COLUMN).expect("column extracted"));

    let (var_interp, var_voxel) = expected_map_variances(&map, 64, 1);
    let expected = (var_interp + var_voxel).sqrt();
    let got = f64::from(estimate.sigma.get());
    assert!(
        (got - expected).abs() <= expected * 1e-6,
        "sigma {got} != voxel+interp {expected}"
    );
    // And the crossing itself: exact midpoint of the centre pair (up to
    // the f32 report precision of the height field).
    assert!((f64::from(estimate.height) - 0.1).abs() < 1e-6);
}

#[test]
fn voxel_variance_is_divided_by_squared_accumulated_weight() {
    let stamp = Timestamp::from_nanos(1_000);
    let map = single_crossing_map_weighted(stamp, 64, 4);
    let mut view = new_view(zero_sigma(), Duration::from_secs(60), stamp);
    let patch = view.update(&map, &all_dirty(&map));
    let estimate = observed_estimate(patch.get(COLUMN).expect("column extracted"));
    let (var_interp, var_voxel) = expected_map_variances(&map, 64, 4);
    let expected = (var_interp + var_voxel).sqrt();
    let got = f64::from(estimate.sigma.get());
    assert!(
        (got - expected).abs() <= expected * 1e-6,
        "weighted sigma {got} != independent expectation {expected}"
    );
}

#[test]
fn nonzero_pose_and_calibration_inputs_propagate_into_sigma() {
    let stamp = Timestamp::from_nanos(1_000);
    let map = single_crossing_map(stamp, 0);

    let mut base = new_view(zero_sigma(), Duration::from_secs(60), stamp);
    let sigma0 = f64::from(
        observed_estimate(base.update(&map, &all_dirty(&map)).get(COLUMN).unwrap())
            .sigma
            .get(),
    );

    let inputs = DemSigmaInputs::new(3e-3, 4e-3, 0.0).expect("valid inputs");
    let mut view = new_view(inputs, Duration::from_secs(60), stamp);
    let sigma1 = f64::from(
        observed_estimate(view.update(&map, &all_dirty(&map)).get(COLUMN).unwrap())
            .sigma
            .get(),
    );

    // RSS: σ1² − σ0² = pose² + calib² = 9e-6 + 16e-6.
    let delta = sigma1 * sigma1 - sigma0 * sigma0;
    let expected = 25e-6;
    assert!(
        (delta - expected).abs() <= expected * 1e-3,
        "sigma² delta {delta} != pose²+calib² {expected}"
    );
}

#[test]
fn sigma_inputs_derive_from_frame_transform_uncertainty() {
    let mut pose_diag = [0.0_f64; 36];
    let mut calib_diag = [0.0_f64; 36];
    for i in 0..6 {
        pose_diag[i * 6 + i] = 1e-4;
        calib_diag[i * 6 + i] = 4e-4;
    }
    pose_diag[2 * 6 + 2] = 9e-6; // z-translation variance → 3 mm
    calib_diag[2 * 6 + 2] = 16e-6; // → 4 mm
    let uncertainty = FrameTransformUncertainty {
        pose_covariance: Covariance6::from_row_major(pose_diag).expect("valid"),
        calibration_covariance: Covariance6::from_row_major(calib_diag).expect("valid"),
        stamp_std_dev: PositiveFinite::new(1e-9).expect("positive"),
    };
    let inputs = DemSigmaInputs::from_frame_uncertainty(&uncertainty, 0.0).expect("valid");
    assert!((inputs.pose_std_m() - 3e-3).abs() < 1e-12);
    assert!((inputs.calib_std_m() - 4e-3).abs() < 1e-12);
}

#[test]
fn plumbed_age_rate_grows_sigma_with_age() {
    let stamp = Timestamp::from_nanos(1_000);
    let map = single_crossing_map(stamp, 0);

    let mut base = new_view(zero_sigma(), Duration::from_secs(60), stamp);
    let sigma0 = f64::from(
        observed_estimate(base.update(&map, &all_dirty(&map)).get(COLUMN).unwrap())
            .sigma
            .get(),
    );

    let inputs = DemSigmaInputs::new(0.0, 0.0, 2e-3).expect("valid inputs");
    let now = stamp + Duration::from_secs(10);
    let mut view = new_view(inputs, Duration::from_secs(60), now);
    let cell = view.update(&map, &all_dirty(&map));
    let cell = cell.get(COLUMN).unwrap();
    let DemCell::Observed { estimate, age } = cell else {
        panic!("within threshold must be Observed, got {cell:?}");
    };
    assert_eq!(*age, Duration::from_secs(10));
    let sigma = f64::from(estimate.sigma.get());
    // σ² − σ0² = (rate · age)² = (0.02)².
    let delta = sigma * sigma - sigma0 * sigma0;
    let expected = 4e-4;
    assert!(
        (delta - expected).abs() <= expected * 1e-3,
        "sigma² delta {delta} != (rate·age)² {expected}"
    );
}

// Stale classification

#[test]
fn stale_is_a_threshold_on_caller_supplied_now_and_never_observed() {
    let stamp = Timestamp::from_nanos(1_000);
    let map = single_crossing_map(stamp, 0);
    let stale_after = Duration::from_secs(5);

    // age == threshold: still Observed (strictly-older rule).
    let mut view = new_view(zero_sigma(), stale_after, stamp + stale_after);
    let patch = view.update(&map, &all_dirty(&map));
    let at_threshold = patch.get(COLUMN).unwrap();
    assert!(
        matches!(at_threshold, DemCell::Observed { .. }),
        "age == stale_after must still be Observed, got {at_threshold:?}"
    );
    let observed_height = observed_estimate(at_threshold).height;

    // One nanosecond older: Stale, same estimate — never Observed.
    view.set_now(stamp + stale_after + Duration::from_nanos(1));
    let stale = view.cell(COLUMN).expect("column stored");
    let DemCell::Stale { estimate, age } = stale else {
        panic!("past the threshold must be Stale, got {stale:?}");
    };
    assert_eq!(estimate.height, observed_height);
    assert_eq!(age, stale_after + Duration::from_nanos(1));
}

#[test]
fn age_uses_the_older_block_and_saturates_at_zero() {
    // Crossing straddles a z block boundary: upper voxel gz 8 (block
    // z=1), lower gz 7 (block z=0); the blocks carry different stamps.
    let t_old = Timestamp::from_nanos(1_000_000_000);
    let t_new = Timestamp::from_nanos(2_000_000_000);
    let mut map = new_map();
    set_voxel_at(&mut map, 4, 4, 8, 0.025, 0b1, t_new);
    set_voxel_at(&mut map, 4, 4, 7, -0.025, 0b1, t_old);

    let mut view = new_view(zero_sigma(), Duration::from_secs(60), t_new);
    let patch = view.update(&map, &all_dirty(&map));
    let cell = patch.get(COLUMN).unwrap();
    let DemCell::Observed { age, .. } = cell else {
        panic!("expected Observed, got {cell:?}");
    };
    // Conservative: age against the OLDER block's last_update.
    assert_eq!(*age, Duration::from_secs(1));

    // A `now` before the evidence saturates the age at zero.
    view.set_now(Timestamp::ORIGIN);
    let cell = view.cell(COLUMN).unwrap();
    assert_eq!(cell.age(), Some(Duration::ZERO));
}

#[test]
fn removing_last_block_replaces_stale_dem_cells_after_dirty_extraction() {
    let stamp = Timestamp::from_nanos(1_000);
    let mut map = single_crossing_map(stamp, 0);
    let block_id = BlockId::new(0, 0, 0);
    let mut view = new_view(zero_sigma(), Duration::from_secs(60), stamp);
    assert!(matches!(
        view.update(&map, &all_dirty(&map)).get(COLUMN),
        Some(DemCell::Observed { .. })
    ));
    assert!(map.remove(block_id), "test block is allocated");
    let patch = view.update(&map, &DirtySet::from_blocks(vec![block_id]));
    assert_eq!(
        patch.get(COLUMN),
        Some(&DemCell::Unobserved {
            reason: UnobservedReason::NeverObserved
        })
    );
}

#[test]
fn zero_sdf_is_included_as_the_lower_crossing_endpoint() {
    let stamp = Timestamp::from_nanos(1_000);
    let mut map = new_map();
    set_voxel_at(&mut map, 4, 4, 3, 0.075, 0b1, stamp);
    set_voxel_at(&mut map, 4, 4, 2, 0.0, 0b1, stamp);
    let mut view = new_view(zero_sigma(), Duration::from_secs(60), stamp);

    let patch = view.update(&map, &all_dirty(&map));

    assert!(
        matches!(
            patch.get(COLUMN),
            Some(DemCell::Observed { estimate, .. }) if (f64::from(estimate.height) - 0.125).abs() < 1e-6
        ),
        "zero lower endpoint should produce a measured crossing: {:?}",
        patch.get(COLUMN)
    );
}

#[test]
fn zero_sdf_on_free_side_does_not_form_a_crossing() {
    let stamp = Timestamp::from_nanos(1_000);
    let mut map = new_map();
    set_voxel_at(&mut map, 4, 4, 3, 0.0, 0b1, stamp);
    set_voxel_at(&mut map, 4, 4, 2, -0.025, 0b1, stamp);
    let mut view = new_view(zero_sigma(), Duration::from_secs(60), stamp);

    let patch = view.update(&map, &all_dirty(&map));

    assert_eq!(
        patch.get(COLUMN),
        Some(&DemCell::Unobserved {
            reason: UnobservedReason::NoCrossing
        })
    );
}

// Crossing rule: topmost, adjacency, no gap filling

#[test]
fn topmost_crossing_wins_over_a_lower_surface() {
    // Overhang pattern down the column: + + − − + − ⇒ crossings at
    // (gz 8, gz 7) and (gz 5, gz 4); the upper one is the DEM surface.
    let stamp = Timestamp::from_nanos(1_000);
    let mut map = new_map();
    for (gz, d) in [
        (9_i64, 0.075_f32),
        (8, 0.025),
        (7, -0.025),
        (6, -0.075),
        (5, 0.025),
        (4, -0.025),
    ] {
        set_voxel_at(&mut map, 4, 4, gz, d, 0b1, stamp);
    }
    let mut view = new_view(zero_sigma(), Duration::from_secs(60), stamp);
    let patch = view.update(&map, &all_dirty(&map));
    let estimate = observed_estimate(patch.get(COLUMN).unwrap());
    // Upper crossing: midway between centres 0.425 and 0.375 (up to the
    // f32 report precision of the height field).
    assert!(
        (f64::from(estimate.height) - 0.4).abs() < 1e-6,
        "topmost crossing must win, got {}",
        estimate.height
    );
}

#[test]
fn a_vertical_gap_is_never_interpolated_across() {
    // + at gz 9, UNOBSERVED at gz 8, − at gz 7: the sign change is
    // bridged only by unobserved space ⇒ NoCrossing, not a lerp.
    let stamp = Timestamp::from_nanos(1_000);
    let mut map = new_map();
    set_voxel_at(&mut map, 4, 4, 9, 0.075, 0b1, stamp);
    set_voxel_at(&mut map, 4, 4, 7, -0.075, 0b1, stamp);
    let mut view = new_view(zero_sigma(), Duration::from_secs(60), stamp);
    let patch = view.update(&map, &all_dirty(&map));
    assert_eq!(
        patch.get(COLUMN),
        Some(&DemCell::Unobserved {
            reason: UnobservedReason::NoCrossing
        })
    );
}

#[test]
fn an_unallocated_block_gap_is_never_interpolated_across() {
    // + at gz 16 (bottom face of block z=2), − at gz 7 (top face of
    // block z=0), block z=1 NEVER ALLOCATED: the sign change straddles a
    // whole missing block, so no voxel-level `weight == 0` reset ever
    // runs between the pair — only the lattice-adjacency rule
    // (`gz_upper == gz_lower + 1`) stands between this column and a
    // fabricated surface inside the 8-voxel unmeasured span. It must
    // report NoCrossing, never Observed.
    let stamp = Timestamp::from_nanos(1_000);
    let mut map = new_map();
    set_voxel_at(&mut map, 4, 4, 16, 0.075, 0b1, stamp);
    set_voxel_at(&mut map, 4, 4, 7, -0.075, 0b1, stamp);
    assert_eq!(map.len(), 2, "the intervening block must not exist");
    let mut view = new_view(zero_sigma(), Duration::from_secs(60), stamp);
    let patch = view.update(&map, &all_dirty(&map));
    assert_eq!(
        patch.get(COLUMN),
        Some(&DemCell::Unobserved {
            reason: UnobservedReason::NoCrossing
        })
    );
}

#[test]
fn all_free_column_reports_no_crossing() {
    let stamp = Timestamp::from_nanos(1_000);
    let mut map = new_map();
    for gz in 0..4_i64 {
        set_voxel_at(&mut map, 4, 4, gz, 0.1, 0b1, stamp);
    }
    let mut view = new_view(zero_sigma(), Duration::from_secs(60), stamp);
    let patch = view.update(&map, &all_dirty(&map));
    assert_eq!(
        patch.get(COLUMN),
        Some(&DemCell::Unobserved {
            reason: UnobservedReason::NoCrossing
        })
    );
}

#[test]
fn horizontal_gaps_stay_unobserved_never_borrowed() {
    // Two observed strips inside one block footprint, an untouched strip
    // between them: the gap columns report NeverObserved — no neighbour
    // is ever borrowed.
    let scene = InclinedPlane::new(0.3, -0.15, 0.8).expect("non-vacuous plane");
    let mut map = new_map();
    let stamp = Timestamp::from_nanos(1_000);
    fill_scene(&mut map, &scene, 0..2, 0..8, stamp);
    fill_scene(&mut map, &scene, 6..8, 0..8, stamp);

    let mut view = new_view(zero_sigma(), Duration::from_secs(60), stamp);
    let patch = view.update(&map, &all_dirty(&map));
    for gy in 0..8_i64 {
        for gx in 0..2_i64 {
            assert!(matches!(
                patch.get(DemColumn::new(gx, gy)),
                Some(DemCell::Observed { .. })
            ));
        }
        for gx in 2..6_i64 {
            assert_eq!(
                patch.get(DemColumn::new(gx, gy)),
                Some(&DemCell::Unobserved {
                    reason: UnobservedReason::NeverObserved
                }),
                "gap column ({gx}, {gy}) must stay Unobserved"
            );
        }
    }
    // A footprint never touched by any block is out of the DEM domain
    // entirely — absent, not defaulted.
    assert_eq!(patch.get(DemColumn::new(100, 100)), None);
    assert_eq!(view.cell(DemColumn::new(100, 100)), None);
}

#[test]
fn provenance_union_of_the_bracketing_pair() {
    let stamp = Timestamp::from_nanos(1_000);
    let mut map = new_map();
    set_voxel_at(&mut map, 4, 4, 3, 0.025, 0b01, stamp);
    set_voxel_at(&mut map, 4, 4, 2, -0.025, 0b10, stamp);
    let mut view = new_view(zero_sigma(), Duration::from_secs(60), stamp);
    let patch = view.update(&map, &all_dirty(&map));
    let estimate = observed_estimate(patch.get(COLUMN).unwrap());
    assert_eq!(estimate.sources.bits(), 0b11);
}

// Incremental dirty-set behaviour

#[test]
fn only_dirty_footprints_are_recomputed() {
    let scene = InclinedPlane::new(0.3, -0.15, 0.8).expect("non-vacuous plane");
    let mut map = new_map();
    let stamp = Timestamp::from_nanos(1_000);
    fill_scene(&mut map, &scene, 0..16, 0..8, stamp); // footprints (0,0), (1,0)

    let mut view = new_view(zero_sigma(), Duration::from_secs(60), stamp);
    let full = view.update(&map, &all_dirty(&map));
    assert_eq!(full.len(), 128);
    let after_full = view.columns_scanned();
    assert_eq!(after_full, 128, "two footprints × 64 columns");

    // Empty dirty set: nothing scanned, empty patch.
    let empty = view.update(&map, &DirtySet::empty());
    assert!(empty.is_empty());
    assert_eq!(view.columns_scanned(), after_full);

    // One dirty block: exactly its footprint's 64 columns rescanned.
    let one_block = map
        .iter_sorted()
        .map(|(id, _, _)| id)
        .find(|id| (id.x, id.y) == (0, 0))
        .expect("footprint (0,0) allocated");
    let patch = view.update(&map, &DirtySet::from_blocks(vec![one_block]));
    assert_eq!(patch.len(), 64);
    assert_eq!(view.columns_scanned(), after_full + 64);
    assert!(patch.cells().iter().all(|(c, _)| c.x < 8));
}

#[test]
fn clean_columns_are_not_recomputed_poisoning_proof() {
    let scene = InclinedPlane::new(0.3, -0.15, 0.8).expect("non-vacuous plane");
    let mut map = new_map();
    let stamp = Timestamp::from_nanos(1_000);
    fill_scene(&mut map, &scene, 0..16, 0..8, stamp);

    let mut view = new_view(zero_sigma(), Duration::from_secs(60), stamp);
    view.update(&map, &all_dirty(&map));
    let probe = DemColumn::new(12, 4); // footprint (1, 0)
    let before = view.cell(probe).expect("stored");
    let height_before = observed_estimate(&before).height;

    // Poison footprint (1,0)'s blocks WITHOUT marking them dirty: flip
    // every observed voxel to free space.
    let poisoned: Vec<BlockId> = map
        .iter_sorted()
        .map(|(id, _, _)| id)
        .filter(|id| (id.x, id.y) == (1, 0))
        .collect();
    let trunc = map.truncation_distance();
    for id in &poisoned {
        let block = map.block_mut(*id).expect("allocated");
        for linear in 0..auga_core::map::VOXELS_PER_BLOCK {
            let vi = VoxelIndex::from_linear(linear).expect("linear < 512");
            let mut vox = block.voxel(vi);
            if vox.weight > 0 {
                vox.sdf = sdf_to_fixed(trunc, trunc).expect("finite");
                block.set_voxel(vi, vox);
            }
        }
    }

    // Updating a DIFFERENT footprint must not touch the poisoned column.
    let clean_block = map
        .iter_sorted()
        .map(|(id, _, _)| id)
        .find(|id| (id.x, id.y) == (0, 0))
        .expect("footprint (0,0) allocated");
    let patch = view.update(&map, &DirtySet::from_blocks(vec![clean_block]));
    assert!(
        patch.get(probe).is_none(),
        "patch must not cover clean columns"
    );
    let after = view.cell(probe).expect("still stored");
    assert_eq!(
        observed_estimate(&after).height,
        height_before,
        "clean column was recomputed (poison leaked into the output)"
    );

    // The column changes once its poisoned blocks are marked dirty.
    let patch = view.update(&map, &DirtySet::from_blocks(poisoned));
    assert_eq!(
        patch.get(probe),
        Some(&DemCell::Unobserved {
            reason: UnobservedReason::NoCrossing
        })
    );
}

#[test]
fn rebuild_matches_incremental_and_snapshot() {
    let scene = SphereOnPlane::new(0.24, 0.1, -0.05, 0.35).expect("non-vacuous sphere");
    let mut map = new_map();
    let stamp = Timestamp::from_nanos(1_000);
    fill_scene(&mut map, &scene, -8..8, -8..8, stamp);

    let mut incremental = new_view(zero_sigma(), Duration::from_secs(60), stamp);
    // Feed the dirty set one block at a time (order scrambled by taking
    // them in reverse) — the accumulated DEM must equal a full rebuild.
    let ids: Vec<BlockId> = map.iter_sorted().map(|(id, _, _)| id).collect();
    for id in ids.iter().rev() {
        incremental.update(&map, &DirtySet::from_blocks(vec![*id]));
    }

    let mut fresh = new_view(zero_sigma(), Duration::from_secs(60), stamp);
    let rebuilt = fresh.rebuild(&map);
    assert_eq!(incremental.snapshot(), rebuilt);
    assert_eq!(fresh.snapshot(), rebuilt);
}

// Determinism

#[test]
fn extraction_is_deterministic_to_the_byte() {
    let scene = InclinedPlane::new(0.3, -0.15, 0.8).expect("non-vacuous plane");
    let mut map = new_map();
    let stamp = Timestamp::from_nanos(1_000);
    fill_scene(&mut map, &scene, -8..8, -8..8, stamp);
    let dirty = all_dirty(&map);

    let mut a = new_view(zero_sigma(), Duration::from_secs(60), stamp);
    let mut b = new_view(zero_sigma(), Duration::from_secs(60), stamp);
    let pa = a.update(&map, &dirty);
    let pb = b.update(&map, &dirty);
    assert_eq!(pa, pb);
    assert_eq!(
        format!("{pa:?}").into_bytes(),
        format!("{pb:?}").into_bytes(),
        "two runs must be byte-identical"
    );
    // Sorted, duplicate-free column order.
    assert!(pa.cells().windows(2).all(|w| w[0].0 < w[1].0));
}

// Public accessor and representability edge cases

/// The stated age rate reads back exactly as stated. Classification reads
/// the field directly, so nothing else observes this accessor.
#[test]
fn age_rate_accessor_returns_the_stated_rate() {
    let inputs = DemSigmaInputs::new(1e-3, 2e-3, 2.5e-3).expect("finite, non-negative inputs");
    assert_eq!(inputs.pose_std_m(), 1e-3);
    assert_eq!(inputs.calib_std_m(), 2e-3);
    assert_eq!(inputs.age_std_m_per_s(), 2.5e-3);
}

/// σ_interp on its own, against its closed form.
///
/// With `m2 = 0` (σ_voxel = 0) and zero plumbed inputs at age zero,
/// σ² = σ_interp². The bracketing pair of `single_crossing_map` stores
/// ±0.025 m in a 0.2 m band: 0.025 / 0.2 · 32767 = 4095.875 rounds to 4096
/// codes, so it decodes to s_u = −s_l = s = 4096·lsb. Then
/// J_u = J_l = v·s/(2s)² = v/(4s), and
/// σ_interp² = (J_u² + J_l²)·lsb²/12 = v²·lsb²/(96·s²), so
/// σ = v / (4096·√96) — independent of the band. For v = 0.05 m that is
/// 1.2459e-6 m.
#[test]
fn interp_only_sigma_matches_its_closed_form() {
    let stamp = Timestamp::from_nanos(1_000);
    let map = single_crossing_map(stamp, 0);
    let mut view = new_view(zero_sigma(), Duration::from_secs(60), stamp);
    let patch = view.update(&map, &all_dirty(&map));
    let estimate = observed_estimate(patch.get(COLUMN).expect("column extracted"));

    let expected = f64::from(VOXEL_SIZE) / (4096.0 * 96.0_f64.sqrt());
    let got = f64::from(estimate.sigma.get());
    assert!(
        (got - expected).abs() <= expected * 1e-6,
        "interp-only sigma {got} != v/(4096·√96) = {expected}"
    );
}

/// A `now` so far before the evidence that `now − last_update` leaves the
/// signed nanosecond range is still a caller inconsistency, and its age
/// saturates to zero (module docs) — it is not the positive overflow that
/// means "older than every threshold". Here `now = i64::MIN` ns and the
/// evidence stamp is 1 000 ns, so `i64::MIN − 1 000` overflows.
#[test]
fn a_now_far_before_the_evidence_is_fresh_not_stale() {
    let stamp = Timestamp::from_nanos(1_000);
    let now = Timestamp::from_nanos(i64::MIN);
    // The span really does overflow, so this is the overflow path.
    assert!(now.checked_duration_since(stamp).is_none());

    let map = single_crossing_map(stamp, 0);
    let mut view = new_view(zero_sigma(), Duration::from_secs(60), now);
    let patch = view.update(&map, &all_dirty(&map));
    let cell = patch.get(COLUMN).expect("column extracted");
    let DemCell::Observed { estimate, age } = cell else {
        panic!("a now before the evidence must read as fresh, got {cell:?}");
    };
    assert_eq!(*age, Duration::ZERO);
    // Midway between the voxel centres at z = 0.075 and z = 0.125.
    assert!((f64::from(estimate.height) - 0.1).abs() < 1e-6);
}

/// Sparse dirty footprints: an earlier footprint whose only block was
/// removed, followed by a later footprint that still holds a crossing.
/// Footprint (−1, 0) has no allocated block left, so its run is empty; it
/// must not consume footprint (0, 0)'s blocks.
#[test]
fn an_emptied_earlier_footprint_does_not_hide_a_later_one() {
    let stamp = Timestamp::from_nanos(1_000);
    let mut map = single_crossing_map(stamp, 0);
    set_voxel_at(&mut map, -4, 4, 2, 0.025, 0b1, stamp);
    let removed = BlockId::new(-1, 0, 0);
    assert!(map.remove(removed), "test block is allocated");
    let kept = BlockId::new(0, 0, 0);

    let mut view = new_view(zero_sigma(), Duration::from_secs(60), stamp);
    let patch = view.update(&map, &DirtySet::from_blocks(vec![removed, kept]));

    // Two footprints, 64 columns each.
    assert_eq!(patch.len(), 128);
    assert_eq!(view.columns_scanned(), 128);
    assert_eq!(
        patch.get(DemColumn::new(-4, 4)),
        Some(&DemCell::Unobserved {
            reason: UnobservedReason::NeverObserved
        })
    );
    let estimate = observed_estimate(patch.get(COLUMN).expect("column extracted"));
    assert!((f64::from(estimate.height) - 0.1).abs() < 1e-6);
}
