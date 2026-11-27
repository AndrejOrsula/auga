use auga_core::Timestamp;
use auga_core::map::{Aabb, BlockId, Map, MapParams};
use auga_fusion::alloc::BlockAllocator;

const VOXEL: f32 = 0.05;

fn bounds() -> Aabb {
    Aabb::new([-1.0, -1.0, 0.0], [1.0, 1.0, 0.5]).expect("valid corners")
}

fn bounded_map() -> Map {
    let b = bounds();
    let capacity = b
        .worst_case_block_count(VOXEL)
        .expect("worst case fits usize");
    Map::new(MapParams {
        voxel_size: VOXEL,
        truncation_voxels: 4.0,
        block_capacity: capacity,
        bounds: Some(b),
    })
    .expect("valid params")
}

/// Deterministic in-place shuffle (xorshift64*), so scrambled-order tests
/// need no RNG dependency and reproduce exactly.
fn shuffle<T>(items: &mut [T], mut seed: u64) {
    for i in (1..items.len()).rev() {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let j = (seed % (i as u64 + 1)) as usize;
        items.swap(i, j);
    }
}

/// Bounds `[-1, -1, 0] .. [1, 1, 0.5]` with 0.05 m voxels give 0.4 m
/// blocks. A block is in bounds when its closed span intersects the closed
/// AABB, including face contact: `b ∈ [⌈min/s − 1⌉, ⌊max/s⌋]` per axis.
/// This gives 6 blocks on x and y (`b = -3..=2`), 3 on z (`b = -1..=1`),
/// or 108 total. The negative and positive edge blocks touch the bounds;
/// their outside neighbours do not.
#[test]
fn worst_case_block_count_hand_worked_example() {
    assert_eq!(bounds().worst_case_block_count(VOXEL), Some(108));
}

/// Compare the formula with `Map::block_in_bounds` enumeration, including
/// face-exact and non-representable bounds.
#[test]
fn worst_case_block_count_matches_map_acceptance() {
    let cases: [(Aabb, f32); 4] = [
        (bounds(), VOXEL),
        (
            Aabb::new([0.0; 3], [0.4, 0.4, 0.4]).expect("valid"),
            0.05, // block-edge-exact box: touching neighbours must count
        ),
        (
            Aabb::new([-0.35, 0.1, -0.7], [0.15, 0.1, 0.63]).expect("valid"),
            0.03, // degenerate y extent, non-representable edges
        ),
        (
            Aabb::new([-2.0, -1.5, -0.25], [2.0, 1.5, 0.75]).expect("valid"),
            0.1,
        ),
    ];
    for (aabb, voxel) in cases {
        let counted = aabb
            .worst_case_block_count(voxel)
            .expect("worst case fits usize");
        // Capacity does not affect `block_in_bounds`.
        let map = Map::new(MapParams {
            voxel_size: voxel,
            truncation_voxels: 4.0,
            block_capacity: 1,
            bounds: Some(aabb),
        })
        .expect("valid params");
        let mut brute = 0usize;
        for x in -50..50 {
            for y in -50..50 {
                for z in -50..50 {
                    if map.block_in_bounds(BlockId::new(x, y, z)) {
                        brute += 1;
                    }
                }
            }
        }
        assert_eq!(counted, brute, "bounds {aabb:?} voxel {voxel}");
    }
}

#[test]
fn scrambled_marks_give_identical_slots_and_state_hash() {
    // Two batches of world points; batch 2 overlaps batch 1's blocks.
    let batch1: Vec<[f32; 3]> = (0..40)
        .map(|i| {
            let f = i as f32;
            [-0.9 + 0.045 * f, 0.8 - 0.04 * f, 0.01 * f]
        })
        .collect();
    let batch2: Vec<[f32; 3]> = (0..40)
        .map(|i| {
            let f = i as f32;
            [0.95 - 0.046 * f, -0.85 + 0.041 * f, 0.5 - 0.012 * f]
        })
        .collect();

    let run = |seed: u64| {
        let mut map = bounded_map();
        let mut alloc = BlockAllocator::with_mark_capacity(64).expect("reserve marks");
        for (n, batch) in [&batch1, &batch2].into_iter().enumerate() {
            let mut points = batch.clone();
            shuffle(&mut points, seed + n as u64);
            for p in points {
                alloc.mark_point(&map, p).expect("reserve mark");
            }
            alloc
                .compact(&mut map, Timestamp::ORIGIN)
                .expect("pool sized from bounds cannot exhaust");
        }
        let slots: Vec<(BlockId, usize)> = map
            .iter_sorted()
            .map(|(id, _, _)| {
                let h = map.handle(id).expect("iterated blocks are allocated");
                (id, h.index())
            })
            .collect();
        (slots, map.state_hash())
    };

    let (slots0, hash0) = run(0);
    assert!(!slots0.is_empty(), "the workload allocates blocks");
    for seed in 1..8 {
        let (slots, hash) = run(seed);
        assert_eq!(slots, slots0, "slot assignment differs at seed {seed}");
        assert_eq!(hash, hash0, "state hash differs at seed {seed}");
    }
}

/// Repeated bounded-map workloads leave pool and mark-buffer capacities
/// unchanged when both are pre-sized.
#[test]
fn steady_state_workload_never_grows_pool_or_mark_buffer() {
    let mut map = bounded_map();
    let pool_capacity = map.block_capacity();
    // Worst-case marks per batch here: 60 point marks. Pre-size to that.
    let mut alloc = BlockAllocator::with_mark_capacity(60).expect("reserve marks");
    let mark_capacity = alloc.mark_capacity();

    for round in 0..50 {
        let phase = (round % 7) as f32;
        for i in 0..60 {
            let f = i as f32;
            // A moving sweep across the whole bounded volume.
            let p = [
                -1.0 + 0.033 * (f + phase),
                1.0 - 0.031 * (f + phase),
                0.25 + 0.2 * ((0.3 * (f - phase)).sin()),
            ];
            alloc.mark_point(&map, p).expect("reserve mark");
        }
        alloc
            .compact(&mut map, Timestamp::ORIGIN)
            .expect("pool sized from bounds cannot exhaust");
        assert_eq!(map.block_capacity(), pool_capacity, "round {round}");
        assert_eq!(alloc.mark_capacity(), mark_capacity, "round {round}");
        assert!(map.len() <= pool_capacity, "round {round}");
    }
    assert!(!map.is_empty(), "the sweep allocated blocks");
}

/// Both mark paths reject and count out-of-bounds input: points at mark time
/// and raw block ids at compaction. No rejected block reaches the map.
#[test]
fn out_of_bounds_marks_are_rejected_and_counted() {
    let mut map = bounded_map();
    let mut alloc = BlockAllocator::new();

    // Point path: rejected at mark time.
    assert!(
        !alloc
            .mark_point(&map, [1.5, 0.0, 0.1])
            .expect("reserve mark")
    );
    assert!(
        !alloc
            .mark_point(&map, [0.0, 0.0, -0.2])
            .expect("reserve mark")
    );
    assert!(
        alloc
            .mark_point(&map, [0.0, 0.0, 0.1])
            .expect("reserve mark")
    );
    assert_eq!(alloc.rejected_out_of_bounds(), 2);
    assert_eq!(alloc.marks().len(), 1, "rejected points are never marked");

    // Block-id path (GPU seam): rejected and counted at compact time.
    alloc
        .mark_id(BlockId::new(100, 0, 0))
        .expect("reserve mark"); // far outside
    alloc.mark_id(BlockId::new(0, 0, -5)).expect("reserve mark"); // below the floor
    let stats = alloc
        .compact(&mut map, Timestamp::ORIGIN)
        .expect("in-bounds part fits");
    assert_eq!(stats.newly_allocated, 1);
    assert_eq!(stats.rejected_out_of_bounds, 2);
    assert_eq!(alloc.rejected_out_of_bounds(), 4, "counter accumulates");
    assert_eq!(map.len(), 1, "no out-of-bounds block was allocated");
    assert!(map.handle(BlockId::new(100, 0, 0)).is_none());
}

#[test]
fn fresh_block_metadata_uses_compaction_timestamp() {
    let mut map = bounded_map();
    let mut alloc = BlockAllocator::new();
    let id = BlockId::new(0, 0, 0);
    let requested_time = Timestamp::from_nanos(123_456_789);

    alloc.mark_id(id).expect("reserve mark");
    let stats = alloc
        .compact(&mut map, requested_time)
        .expect("bounded map has capacity");

    assert_eq!(stats.newly_allocated, 1);
    let meta = map.meta(id).expect("compacted block has metadata");
    assert_eq!(meta.last_update, requested_time);
    assert_eq!(meta.obs_count, 0);
}

#[test]
fn mark_capacity_reports_the_reserved_buffer() {
    let mut alloc = BlockAllocator::with_mark_capacity(64).expect("reserve marks");
    assert!(alloc.mark_capacity() >= 64, "{}", alloc.mark_capacity());
    for x in 0..100 {
        alloc.mark_id(BlockId::new(x, 0, 0)).expect("reserve mark");
    }
    assert_eq!(alloc.marks().len(), 100);
    assert!(alloc.mark_capacity() >= 100, "{}", alloc.mark_capacity());
}
