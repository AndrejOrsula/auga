//! The worked index example below derives its expected numbers by hand in
//! comments — the point of the exercise is that the expectations are *not*
//! produced by the code under test.

use auga_core::Timestamp;
use auga_core::map::{
    Aabb, BlockId, Map, MapError, MapParams, SDF_FIXED_ONE, Voxel, VoxelIndex, locate_point,
    sdf_from_fixed, sdf_to_fixed, voxel_center,
};

fn params(bounds: Option<Aabb>, capacity: usize) -> MapParams {
    MapParams {
        voxel_size: 0.05,
        truncation_voxels: 4.0,
        block_capacity: capacity,
        bounds,
    }
}

/// Hand-checked worked example, including negative
/// coordinates — flooring vs truncation is the classic defect.
///
/// Setup: voxel_size = 0.05 m, so a block edge is 8 · 0.05 = 0.4 m.
/// World point p = (1.23, −0.07, 0.32).
///
/// Per axis, global voxel g = ⌊p / 0.05⌋, block = ⌊g / 8⌋ (Euclidean),
/// voxel = g mod 8 (Euclidean, always 0..8):
///
///   x: 1.23 / 0.05 = 24.6      → g = ⌊24.6⌋  = 24
///      block = ⌊24 / 8⌋ = 3      voxel = 24 − 3·8      = 0
///   y: −0.07 / 0.05 = −1.4     → g = ⌊−1.4⌋ = −2   (floor, NOT trunc −1)
///      block = ⌊−2 / 8⌋ = −1     voxel = −2 − (−1)·8   = 6
///   z: 0.32 / 0.05 = 6.4       → g = ⌊6.4⌋   = 6
///      block = ⌊6 / 8⌋ = 0       voxel = 6 − 0·8       = 6
///
/// Expected: BlockId (3, −1, 0); VoxelIndex (0, 6, 6);
/// linear = x + 8·y + 64·z = 0 + 48 + 384 = 432.
///
/// Inverse check: block (3, −1, 0) min corner = (3·0.4, −1·0.4, 0·0.4)
/// = (1.2, −0.4, 0.0); voxel centre = corner + (idx + ½)·0.05
/// = (1.2 + 0.025, −0.4 + 6.05·0.05, 0 + 6.5·0.05)
/// = (1.225, −0.075, 0.325) — and indeed contains p? Not required (the
/// centre is the voxel's centre, p is anywhere inside the voxel); the
/// voxel spans [1.2, 1.25) × [−0.1, −0.05) × [0.3, 0.35), which contains
/// (1.23, −0.07, 0.32). ✓
#[test]
fn worked_index_example_with_negative_coordinates() {
    let p = [1.23_f32, -0.07, 0.32];
    let (block, voxel) = locate_point(p, 0.05).expect("finite point, valid voxel size");
    assert_eq!(block, BlockId::new(3, -1, 0));
    assert_eq!((voxel.x(), voxel.y(), voxel.z()), (0, 6, 6));
    assert_eq!(voxel.linear(), 432);
    assert_eq!(block.min_corner(0.05), [1.2, -0.4, 0.0]);
    // Voxel centres are float products; compare within 1 ulp-scale slack.
    let centre = voxel_center(block, voxel, 0.05);
    for (got, want) in centre.iter().zip([1.225_f32, -0.075, 0.325]) {
        assert!((got - want).abs() < 1e-6, "centre {centre:?}");
    }
    // Same result through a Map with no bounds.
    let map = Map::new(params(None, 1)).expect("valid params");
    assert_eq!(
        map.locate(p).expect("in bounds (unbounded)"),
        (block, voxel)
    );
}

/// Block-boundary-exact coordinates, hand-derived with an exactly
/// representable voxel size (0.25 m → block edge 2.0 m):
///
///   p = (−2.0, 0.5, 0.0):
///   x: −2.0 / 0.25 = −8 exactly → g = −8; block = ⌊−8/8⌋ = −1; voxel = 0
///      (the boundary point belongs to the *upper* block: [−2.0, 0.0)).
///   y:  0.5 / 0.25 =  2 exactly → g =  2; block = 0; voxel = 2
///   z:  0.0 / 0.25 =  0         → g =  0; block = 0; voxel = 0
#[test]
fn block_boundary_exact_case() {
    let (block, voxel) = locate_point([-2.0, 0.5, 0.0], 0.25).expect("exact input");
    assert_eq!(block, BlockId::new(-1, 0, 0));
    assert_eq!((voxel.x(), voxel.y(), voxel.z()), (0, 2, 0));
    // One voxel below the boundary: x = −2.0 − 0.25 = −2.25 → g = −9;
    // block = ⌊−9/8⌋ = −2 (Euclidean); voxel = −9 − (−2)·8 = 7.
    let (block, voxel) = locate_point([-2.25, 0.5, 0.0], 0.25).expect("exact input");
    assert_eq!(block, BlockId::new(-2, 0, 0));
    assert_eq!(voxel.x(), 7);
}

#[test]
fn bounds_reject_rather_than_clip() {
    let aabb = Aabb::new([-1.0, -1.0, 0.0], [1.0, 1.0, 0.5]).expect("valid corners");
    let map = Map::new(params(Some(aabb), 8)).expect("valid params");

    // Boundary-exact points are inside (closed box) and locate fine.
    assert!(map.locate([1.0, 1.0, 0.5]).is_ok());
    assert!(map.locate([-1.0, -1.0, 0.0]).is_ok());

    // Just outside: hard-rejected with the offending point, never clipped.
    let p = [1.0001_f32, 0.0, 0.25];
    match map.locate(p) {
        Err(MapError::OutOfBounds { point }) => assert_eq!(point, p),
        other => panic!("expected OutOfBounds, got {other:?}"),
    }
    assert!(map.locate([0.0, -1.0001, 0.25]).is_err());
    assert!(map.locate([0.0, 0.0, -0.0001]).is_err());
    assert!(
        map.locate([f32::NAN, 0.0, 0.25]).is_err(),
        "NaN is not in any bounds"
    );
}

#[test]
fn allocation_respects_bounds() {
    let aabb = Aabb::new([-1.0, -1.0, 0.0], [1.0, 1.0, 0.5]).expect("valid corners");
    let mut map = Map::new(params(Some(aabb), 8)).expect("valid params");
    let t = Timestamp::ORIGIN;

    // Block (0,0,0) spans [0, 0.4)³ — intersects the bounds.
    assert!(map.allocate(BlockId::new(0, 0, 0), t).is_ok());
    // Block (2,0,0) spans x ∈ [0.8, 1.2] — straddles x = 1.0: allocatable.
    assert!(map.allocate(BlockId::new(2, 0, 0), t).is_ok());
    // Block (3,0,0) spans x ∈ [1.2, 1.6] — fully outside: rejected.
    assert!(matches!(
        map.allocate(BlockId::new(3, 0, 0), t),
        Err(MapError::OutOfBounds { .. })
    ));
}

#[test]
fn bounded_empty_map_has_zero_blocks() {
    let aabb = Aabb::new([-5.5, -3.5, -0.5], [5.5, 3.5, 1.0]).expect("valid corners");
    let map = Map::new(params(Some(aabb), 4096)).expect("valid params");
    assert_eq!(map.len(), 0);
    assert!(map.is_empty());
    assert_eq!(map.iter_sorted().count(), 0);
    assert_eq!(
        map.block_capacity(),
        4096,
        "bounds size the pool, nothing more"
    );
}

#[test]
fn slab_exhaustion_is_an_error_not_growth() {
    let mut map = Map::new(params(None, 2)).expect("valid params");
    let t = Timestamp::ORIGIN;
    map.allocate(BlockId::new(0, 0, 0), t).expect("slot 1 of 2");
    map.allocate(BlockId::new(1, 0, 0), t).expect("slot 2 of 2");
    match map.allocate(BlockId::new(2, 0, 0), t) {
        Err(MapError::PoolExhausted { capacity }) => assert_eq!(capacity, 2),
        other => panic!("expected PoolExhausted, got {other:?}"),
    }
    // Re-allocating an existing block is not an allocation.
    assert!(map.allocate(BlockId::new(1, 0, 0), t).is_ok());
    // Removal frees the slot for reuse.
    assert!(map.remove(BlockId::new(0, 0, 0)));
    assert!(map.allocate(BlockId::new(2, 0, 0), t).is_ok());
    assert_eq!(map.len(), 2);
}

#[test]
fn scrambled_allocation_iterates_in_sorted_blockid_order() {
    let mut map = Map::new(params(None, 16)).expect("valid params");
    let scrambled = [
        BlockId::new(4, 0, -2),
        BlockId::new(-7, 3, 0),
        BlockId::new(0, 0, 0),
        BlockId::new(4, -1, 9),
        BlockId::new(-7, -3, 5),
        BlockId::new(0, 0, -1),
        BlockId::new(12, 0, 0),
    ];
    for (i, id) in scrambled.iter().enumerate() {
        map.allocate(*id, Timestamp::from_nanos(i as i64))
            .expect("under capacity");
    }
    let visited: Vec<BlockId> = map.iter_sorted().map(|(id, _, _)| id).collect();
    let mut expected = scrambled.to_vec();
    expected.sort_unstable();
    assert_eq!(visited, expected);
    // Stable across repeated traversals.
    let again: Vec<BlockId> = map.iter_sorted().map(|(id, _, _)| id).collect();
    assert_eq!(visited, again);
}

#[test]
fn metadata_is_caller_clocked() {
    let mut map = Map::new(params(None, 4)).expect("valid params");
    let id = BlockId::new(1, 2, 3);
    let t0 = Timestamp::from_nanos(1_000);
    map.allocate(id, t0).expect("under capacity");
    let meta = map.meta(id).expect("allocated");
    assert_eq!(meta.last_update, t0);
    assert_eq!(meta.obs_count, 0);

    let t1 = Timestamp::from_nanos(2_000);
    assert!(map.record_observation(id, t1));
    let meta = map.meta(id).expect("allocated");
    assert_eq!(meta.last_update, t1);
    assert_eq!(meta.obs_count, 1);
    assert!(
        !map.record_observation(BlockId::new(9, 9, 9), t1),
        "unallocated"
    );
}

#[test]
fn reallocating_observed_block_preserves_metadata() {
    let mut map = Map::new(params(None, 4)).expect("valid params");
    let id = BlockId::new(1, 2, 3);
    let allocated_at = Timestamp::from_nanos(1_000);
    let observed_at = Timestamp::from_nanos(2_000);
    let reallocated_at = Timestamp::from_nanos(3_000);

    map.allocate(id, allocated_at).expect("first allocation");
    assert!(map.record_observation(id, observed_at));
    let before = *map.meta(id).expect("allocated metadata");
    assert_eq!(before.last_update, observed_at);
    assert_eq!(before.obs_count, 1);

    map.allocate(id, reallocated_at)
        .expect("existing block needs no new slot");
    let after = map.meta(id).expect("still allocated metadata");
    // Re-allocation finds the existing block. It is not an observation, so
    // the caller-clocked update time and count remain at the values above.
    assert_eq!(after.last_update, observed_at);
    assert_eq!(after.obs_count, 1);
    assert_eq!(*after, before);
}

#[test]
fn voxel_write_read_through_the_map() {
    let mut map = Map::new(params(None, 4)).expect("valid params");
    let p = [1.23_f32, -0.07, 0.32];
    let (id, vi) = map.locate(p).expect("unbounded");
    let trunc = map.truncation_distance(); // 4.0 · 0.05 = 0.2 m
    assert!((trunc - 0.2).abs() < 1e-6);
    let sdf = sdf_to_fixed(0.05, trunc).expect("finite");
    let block = map.allocate(id, Timestamp::ORIGIN).expect("under capacity");
    block.set_voxel(
        vi,
        Voxel {
            sdf,
            weight: 1,
            ..Voxel::default()
        },
    );
    let read = map.block(id).expect("allocated").voxel(vi);
    assert_eq!(read.sdf, sdf);
    let back = sdf_from_fixed(read.sdf, trunc).expect("valid truncation");
    assert!((back - 0.05).abs() <= trunc / f32::from(SDF_FIXED_ONE));
}

#[test]
fn invalid_params_are_rejected() {
    for bad_voxel in [0.0_f32, -0.05, f32::NAN, f32::INFINITY] {
        let p = MapParams {
            voxel_size: bad_voxel,
            ..params(None, 1)
        };
        assert!(
            matches!(Map::new(p), Err(MapError::InvalidParams { .. })),
            "voxel {bad_voxel}"
        );
    }
    let p = MapParams {
        truncation_voxels: -1.0,
        ..params(None, 1)
    };
    assert!(Map::new(p).is_err());
}

#[test]
fn derived_truncation_must_be_finite_and_positive() {
    const DERIVED_ERROR: &str = "voxel_size * truncation_voxels must be finite and positive";

    // These products are independently constructed here so the expected
    // rejection follows the representability contract, not a constructor
    // threshold or a duplicated implementation detail.
    for (voxel_size, truncation_voxels) in [
        (f32::MAX, 2.0_f32),
        (1e38_f32, 4.0_f32),
        (1e-30_f32, 1e-30_f32),
        (1e-20_f32, 1e-30_f32),
    ] {
        let derived = voxel_size * truncation_voxels;
        assert!(
            !derived.is_finite() || derived <= 0.0,
            "fixture must be non-representable: {voxel_size} * {truncation_voxels} = {derived}"
        );
        let result = Map::new(MapParams {
            voxel_size,
            truncation_voxels,
            block_capacity: 1,
            bounds: None,
        });
        assert!(
            matches!(result, Err(MapError::InvalidParams { what }) if what == DERIVED_ERROR),
            "derived product {voxel_size} * {truncation_voxels} must be rejected: {result:?}"
        );
    }

    // Finite controls, including the smallest representable positive f32,
    // remain valid. A zero-capacity map still constructs without storage.
    for (voxel_size, truncation_voxels) in [
        (f32::MAX, 1.0_f32),
        (1e38_f32, 3.0_f32),
        (f32::from_bits(1), 1.0_f32),
    ] {
        let derived = voxel_size * truncation_voxels;
        assert!(
            derived.is_finite() && derived > 0.0,
            "fixture must be finite and positive: {voxel_size} * {truncation_voxels} = {derived}"
        );
        let map = Map::new(MapParams {
            voxel_size,
            truncation_voxels,
            block_capacity: 0,
            bounds: None,
        })
        .expect("finite positive derived truncation is valid");
        assert_eq!(map.truncation_distance(), derived);
        assert_eq!(map.block_capacity(), 0);
        assert!(map.is_empty());
    }
}

#[test]
fn zero_capacity_map_remains_valid_and_exhausts_on_allocation() {
    let mut map = Map::new(params(None, 0)).expect("zero capacity is valid");
    assert_eq!(map.block_capacity(), 0);
    assert!(map.is_empty());
    assert!(matches!(
        map.allocate(BlockId::new(0, 0, 0), Timestamp::ORIGIN),
        Err(MapError::PoolExhausted { capacity: 0 })
    ));
}

#[test]
fn voxel_index_bounds_are_checked() {
    assert!(VoxelIndex::new(7, 7, 7).is_some());
    assert!(VoxelIndex::new(8, 0, 0).is_none());
    assert!(VoxelIndex::new(0, 255, 0).is_none());
    assert_eq!(VoxelIndex::new(7, 7, 7).map(|v| v.linear()), Some(511));
}
