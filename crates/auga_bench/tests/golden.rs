//! The golden is a MINIATURE deterministic session on the tier-1 CPU
//! path: exact analytic evidence (one depth map + oriented points +
//! free-space rays, all seeds derived from a fixed run-identity hash)
//! fused by the hand-written `CpuIntegrator`, judged by the real
//! `DemView`. The artifacts it produces are pinned.
//!
//! Any change to the update law, traversal rules, encode, DEM extraction
//! or hash layout fails these tests LOUDLY. Do not edit the pinned values
//! to make a changed implementation pass — a legitimate spec change needs
//! a change log entry first.
//!
//! Environment claim: bit-identical in the pinned
//! CPU-golden environment (CI's linux/x86_64 toolchain per
//! `rust-toolchain.toml`). The arithmetic below deliberately avoids every
//! platform-varying operation: camera rotations are exact rational
//! quaternions (no libm trigonometry) and all float work is IEEE-exact
//! (+, −, ×, /, √), so the same values are expected — though not claimed
//! — on other IEEE-754 hosts.

#![cfg(feature = "golden")]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "tests may panic on violated preconditions"
)]

use auga_bench::accuracy::{
    DemAccuracy, EvalRegion, NadirCamera, SessionParams, evaluate_dem, extract_dem,
    integrate_session,
};
use auga_bench::analytic::{EvidenceCtx, InclinedPlane, SampleRegion, SigmaModel, generate};
use auga_bench::capture::sha256;
use auga_bench::golden::compare_hashes;
use auga_core::map::MapStateHash;
use auga_core::{DemCell, DemColumn, Duration, ProviderId, SourceId, Timestamp, seed_for};

/// The fixed run-identity hash every golden seed derives from.
const HASH: [u8; 32] = [0xA8; 32];

/// GOLDEN VALUE — the miniature session's canonical map-state hash, hex.
/// DO NOT EDIT to make a changed implementation pass (module docs).
const PINNED_MAP_HASH: &str = "4241917885cc3ebbbb3d08f0c256a904b7ceec74c5fd8f8d46e32aa3158e5c93";

/// GOLDEN VALUES — the session's pinned accuracy numbers (metres).
/// Exact f64 equality: every operation on the path is IEEE-exact
/// (verified identical between dev and release profiles at pin time).
/// The 22 `Unobserved` cells are the depth view's own coverage edge —
/// honestly counted, part of the pinned state.
const PINNED_OBSERVED: usize = 1134;
const PINNED_UNOBSERVED: usize = 22;
const PINNED_RMS_M: f64 = 8.949733403480767e-5;
const PINNED_BIAS_M: f64 = 2.3415348306958357e-6;
const PINNED_P99_M: f64 = 3.7290351465343874e-4;
const PINNED_P50_M: f64 = 2.4340953677898236e-5;
const PINNED_P90_M: f64 = 1.3873735442759827e-4;
/// SHA-256 of the versioned Observed-cell dump: header, count, then one
/// `(x, y, height)` record per cell in `EvalRegion::columns` order, which is
/// ascending `(x, y)`.
const PINNED_OBSERVED_DUMP_SHA256: &str =
    "c0beb2a4649d869d1a347aebcf94554344993ead4c5c6932aeb0cc6a490dcb77";
const PINNED_MAX_M: f64 = 5.473523400723879e-4;

/// The committed miniature session, exactly (any edit changes the golden
/// and must re-pin only after documenting the change).
fn mini_session() -> (
    auga_core::map::Map,
    auga_fusion::dem::DemView,
    EvalRegion,
    DemAccuracy,
) {
    let scene = InclinedPlane::new(0.2, -0.1, 0.25).expect("non-vacuous plane");
    let sigma = SigmaModel::truth().expect("constants valid");
    let frame = sigma.frame_uncertainty().expect("diagonal covariance");
    let region = SampleRegion::new(-0.2, 0.2, -0.2, 0.2).expect("valid region");

    let camera = NadirCamera {
        width: 64,
        height: 64,
        focal_px: 320.0,
        position: [0.01, -0.02, 1.6],
    };
    let depth_obs = generate::depth_map(
        &scene,
        &EvidenceCtx {
            provider: ProviderId::new(1),
            stamp: Timestamp::from_nanos(1_000_000),
            frame,
            sigma,
        },
        &camera.intrinsics().expect("valid intrinsics"),
        &camera.view(SourceId::new(1)).expect("exact quaternion"),
        5.0,
    )
    .expect("valid render");
    let points_obs = generate::oriented_points(
        &scene,
        &EvidenceCtx {
            provider: ProviderId::new(2),
            stamp: Timestamp::from_nanos(2_000_000),
            frame,
            sigma,
        },
        &region,
        96,
        seed_for(&HASH, "bench/golden/points"),
    )
    .expect("valid points");
    let rays_obs = generate::free_space_rays(
        &scene,
        &EvidenceCtx {
            provider: ProviderId::new(4),
            stamp: Timestamp::from_nanos(3_000_000),
            frame,
            sigma,
        },
        [0.05, -0.05, 1.8],
        &region,
        24,
        seed_for(&HASH, "bench/golden/rays"),
    )
    .expect("free viewpoint");

    let output = integrate_session(
        &SessionParams {
            voxel_size: 0.01,
            truncation_voxels: 4.0,
            block_capacity: 1024,
            w_max: 64,
            w_provider: 1,
            carve: false,
        },
        &[depth_obs, points_obs, rays_obs],
    )
    .expect("session integrates");
    assert!(
        output.stats.fused_updates > 0,
        "the golden must fuse something"
    );

    let view = extract_dem(
        &output.map,
        Timestamp::from_nanos(3_000_000),
        Duration::from_secs(60),
    )
    .expect("view constructs");
    let eval = EvalRegion::from_metres(-0.17, 0.17, -0.17, 0.17, 0.01).expect("valid region");
    let accuracy = evaluate_dem(&view, &scene, &eval, 0.01).expect("evaluation succeeds");
    (output.map, view, eval, accuracy)
}

#[test]
fn golden_map_state_hash_is_pinned() {
    let (map, _, _, _) = mini_session();
    let mut expected_bytes = [0_u8; 32];
    for (i, byte) in expected_bytes.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&PINNED_MAP_HASH[2 * i..2 * i + 2], 16)
            .expect("pinned hex is valid");
    }
    let comparison = compare_hashes(MapStateHash::from_bytes(expected_bytes), map.state_hash());
    assert!(
        comparison.is_match(),
        "GOLDEN FAILURE (do not re-pin without a change log entry): {comparison}"
    );
}

/// The pinned accuracy numbers of the same session (exact equality —
/// module docs).
#[test]
fn golden_accuracy_numbers_are_pinned() {
    let (_, _, _, accuracy) = mini_session();
    assert_eq!(accuracy.observed, PINNED_OBSERVED, "Observed cell count");
    assert_eq!(
        accuracy.stale, 0,
        "no cell is stale at the session's own now"
    );
    assert_eq!(
        accuracy.unobserved, PINNED_UNOBSERVED,
        "Unobserved cell count"
    );
    let errors = accuracy.errors.expect("observed > 0");
    for (name, measured, pinned) in [
        ("rms", errors.rms_m, PINNED_RMS_M),
        ("bias", errors.bias_m, PINNED_BIAS_M),
        ("p99", errors.p99_m, PINNED_P99_M),
        ("max", errors.max_m, PINNED_MAX_M),
    ] {
        assert!(
            measured == pinned,
            "GOLDEN FAILURE on {name}: measured {measured:.17e} != pinned {pinned:.17e} \
             (do not re-pin without a change log entry)"
        );
    }
}

/// Independently derives the cell population and errors from the DEM view.
/// The dump format is versioned text plus sorted little-endian records:
/// `x:i64, y:i64, reported_height:f32` for each Observed cell in the eval
/// region. Truth uses the plane's explicit equation, not `dem_height` or
/// evaluator helpers.
fn independent_observed_cells(
    view: &auga_fusion::dem::DemView,
    region: &EvalRegion,
) -> (Vec<f64>, [u8; 32]) {
    let mut abs_errors = Vec::new();
    let mut dump = b"auga-y15-observed-dem-v1\0".to_vec();
    let mut records = Vec::new();
    let voxel_size = f64::from(region.voxel_size());
    for column in region.columns() {
        let Some(DemCell::Observed { estimate, .. }) = view.cell(column) else {
            continue;
        };
        let x = (column.x as f64 + 0.5) * voxel_size;
        let y = (column.y as f64 + 0.5) * voxel_size;
        let truth = 0.2 * x - 0.1 * y + 0.25;
        abs_errors.push((f64::from(estimate.height) - truth).abs());
        records.push((column, estimate.height));
    }
    dump.extend_from_slice(
        &u64::try_from(records.len())
            .expect("observed cell count fits the canonical dump")
            .to_le_bytes(),
    );
    for (DemColumn { x, y }, height) in records {
        dump.extend_from_slice(&x.to_le_bytes());
        dump.extend_from_slice(&y.to_le_bytes());
        dump.extend_from_slice(&height.to_bits().to_le_bytes());
    }
    (abs_errors, sha256::sha256(&dump))
}

/// Computes nearest rank with integer arithmetic: rank = ceil(q*n), 1-based.
fn independent_nearest_rank(values: &[f64], numerator: usize, denominator: usize) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let rank = (numerator * sorted.len()).div_ceil(denominator);
    sorted[rank - 1]
}

#[test]
fn golden_percentiles_match_independent_observed_cell_oracle() {
    let (_, view, region, accuracy) = mini_session();
    let (abs_errors, dump_hash) = independent_observed_cells(&view, &region);
    let p50 = independent_nearest_rank(&abs_errors, 50, 100);
    let p90 = independent_nearest_rank(&abs_errors, 90, 100);
    let measured = accuracy.errors.expect("observed cells exist");

    assert_eq!(measured.p50_m, p50, "p50 differs from independent oracle");
    assert_eq!(measured.p90_m, p90, "p90 differs from independent oracle");
    assert_eq!(measured.p50_m, PINNED_P50_M, "p50 pinned literal");
    assert_eq!(measured.p90_m, PINNED_P90_M, "p90 pinned literal");
    assert_eq!(sha256::hex(&dump_hash), PINNED_OBSERVED_DUMP_SHA256);
}

/// Determinism, proven not assumed: two from-scratch runs of the session
/// are bit-identical in both the map-state hash and every accuracy
/// number.
#[test]
fn golden_session_is_deterministic_across_two_runs() {
    let (map_a, _, _, acc_a) = mini_session();
    let (map_b, _, _, acc_b) = mini_session();
    assert_eq!(
        map_a.state_hash(),
        map_b.state_hash(),
        "two identical runs must hash identically"
    );
    assert_eq!(acc_a, acc_b, "accuracy numbers must be bit-identical");
}
