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

/// Sizing: hand-worked worst-case block count from bounds + voxel size.
///
/// Bounds `[-1, -1, 0] .. [1, 1, 0.5]` m, voxel 0.05 m, so the block edge
/// is `s = 8 · 0.05 = 0.4` m. A block `b` is allocatable iff its closed
/// span `[b·s, b·s + s]` intersects the closed bounds (Map::block_in_bounds
/// — touching faces count), i.e. `b ∈ [⌈min/s − 1⌉, ⌊max/s⌋]` per axis:
///
/// - x (and y): min/s = −1/0.4 = −2.5, max/s = 2.5
///   → b ∈ [⌈−3.5⌉, ⌊2.5⌋] = [−3, 2] → 6 blocks.
///   Check the edges: block −3 spans [−1.2, −0.8], and −0.8 ≥ −1 so it can
///   hold the boundary point x = −1; block −4 spans [−1.6, −1.2], entirely
///   outside. Block 2 spans [0.8, 1.2] ∋ 1.0; block 3 starts at 1.2 > 1.
/// - z: min/s = 0, max/s = 0.5/0.4 = 1.25
///   → b ∈ [⌈−1⌉, ⌊1.25⌋] = [−1, 1] → 3 blocks.
///   Block −1 spans [−0.4, 0.0] and touches the z = 0 face; block 1 spans
///   [0.4, 0.8] ∋ 0.5.
///
/// Total: 6 · 6 · 3 = 108 blocks.
#[test]
fn worst_case_block_count_hand_worked_example() {
    assert_eq!(bounds().worst_case_block_count(VOXEL), Some(108));
}

/// The sizing formula agrees exactly with the map's acceptance rule: the
/// count equals a brute-force enumeration of `Map::block_in_bounds` over a
/// superset lattice range, for several bounds/voxel combinations including
/// face-exact and awkward non-representable edges.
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
        // A map with these bounds and any capacity gives access to the
        // acceptance rule; capacity is irrelevant to `block_in_bounds`.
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

/// Determinism: scrambled mark input produces identical
/// slot assignments and an identical map state hash, including across
/// multi-batch histories where the pool's prior state matters.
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

/// No steady-state hot-loop allocation for a bounded map: with the pool
/// sized from bounds and the mark buffer pre-sized, repeated workloads
/// leave pool capacity and mark-buffer capacity constant.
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

/// Out-of-bounds observations are rejected AND counted, on both mark
/// paths: world points at mark time, raw block ids (the GPU seam) at
/// compact time. Nothing out of bounds ever reaches the map.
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

/// Compaction records the caller-supplied session time on freshly allocated
/// blocks instead of silently substituting the origin timestamp.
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

/// `mark_capacity` reports the real mark-buffer capacity: at least the
/// requested pre-size, and at least the number of marks it holds (a
/// `Vec` never holds more elements than its capacity).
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
