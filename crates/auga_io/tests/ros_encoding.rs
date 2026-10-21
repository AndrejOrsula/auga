//! ROS message encoding tests use a synthetic DEM lattice.
//!
//! Run with `--nocapture` for the evidence lines.
//!
//! # Why the sweep is written the way it is
//!
//! The claim "unobserved elevation is NaN" is worthless if the patch under
//! test happens to contain no unobserved cell — and equally worthless if the
//! predicate that checks it would pass on a message that violated it. So
//! [`violations`] is a single function that returns every broken invariant
//! it finds, and it is called three times on the same code path:
//!
//! 1. on the real message (must be empty);
//! 2. on a copy with a NaN-elevation cell's `state` code flipped to
//!    `Observed` (must fire).
//!
//! And the sweep counts each [`CellState`] it saw, asserting every one of
//! the four is present, so no branch of it is vacuous.

#![cfg(feature = "ros")]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "tests may panic on violated preconditions"
)]

use std::collections::BTreeMap;

use auga_core::map::{BlockId, Map, MapParams, Voxel, VoxelIndex, sdf_to_fixed};
use auga_core::{DemCell, DemColumn, DerivedView, DirtySet, Duration, Timestamp, UnobservedReason};
use auga_fusion::dem::{DemPatch, DemSigmaInputs, DemView, DemViewParams};
use auga_io::ros::msg::GridMap;
use auga_io::ros::{
    CellState, DemWindow, LAYER_AGE, LAYER_ELEVATION, LAYER_STATE, LAYER_VARIANCE, LAYERS, census,
    grid_map, header, point_cloud2,
};

const VOXEL_SIZE: f32 = 0.05;
const TRUNC_VOXELS: f32 = 4.0;
/// Cells older than this are `Stale`.
const STALE_AFTER: Duration = Duration::from_secs(1);
/// The old block's observation instant.
const OLD_NS: i64 = 0;
/// The fresh block's observation instant, and the classification `now`.
const NEW_NS: i64 = 10_000_000_000;

/// A map with three deliberately different column outcomes:
///
/// - block `(0, 0, 0)`, observed long ago, holds one column with a zero
///   crossing (→ `Stale`) and one column that is observed but entirely on
///   the free side (→ `Unobserved { NoCrossing }`); every other column in
///   its footprint has `weight == 0` (→ `Unobserved { NeverObserved }`);
/// - block `(1, 0, 0)`, observed at `now`, holds one column with a zero
///   crossing (→ `Observed`).
fn fixture_map() -> Map {
    let mut map = Map::new(MapParams {
        voxel_size: VOXEL_SIZE,
        truncation_voxels: TRUNC_VOXELS,
        block_capacity: 64,
        bounds: None,
    })
    .expect("valid map params");
    let trunc = map.truncation_distance();

    // --- the old block ------------------------------------------------
    let old_id = BlockId::new(0, 0, 0);
    let old_stamp = Timestamp::from_nanos(OLD_NS);
    let block = map.allocate(old_id, old_stamp).expect("allocates");
    // A crossing in the (4, 4) lane: free above, material below.
    for (lz, d) in [(3_u8, 0.075_f32), (2, 0.025), (1, -0.025), (0, -0.075)] {
        block.set_voxel(
            VoxelIndex::new(4, 4, lz).expect("in range"),
            Voxel {
                sdf: sdf_to_fixed(d, trunc).expect("in range"),
                weight: 1,
                sources: 0b1,
                ..Voxel::default()
            },
        );
    }
    // Observed but all free in the (5, 4) lane: no sign change anywhere.
    for lz in 0..4_u8 {
        block.set_voxel(
            VoxelIndex::new(5, 4, lz).expect("in range"),
            Voxel {
                sdf: sdf_to_fixed(0.15, trunc).expect("in range"),
                weight: 1,
                sources: 0b1,
                ..Voxel::default()
            },
        );
    }
    map.record_observation(old_id, old_stamp);

    // --- the fresh block ----------------------------------------------
    let new_id = BlockId::new(1, 0, 0);
    let new_stamp = Timestamp::from_nanos(NEW_NS);
    let block = map.allocate(new_id, new_stamp).expect("allocates");
    for (lz, d) in [(3_u8, 0.075_f32), (2, 0.025), (1, -0.025), (0, -0.075)] {
        block.set_voxel(
            VoxelIndex::new(4, 4, lz).expect("in range"),
            Voxel {
                sdf: sdf_to_fixed(d, trunc).expect("in range"),
                weight: 1,
                sources: 0b1,
                ..Voxel::default()
            },
        );
    }
    map.record_observation(new_id, new_stamp);
    map
}

fn fixture_patch(map: &Map) -> DemPatch {
    let mut view = DemView::new(
        DemViewParams {
            stale_after: STALE_AFTER,
            sigma: DemSigmaInputs::new(0.0, 0.0, 0.0).expect("stated zeros"),
        },
        Timestamp::from_nanos(NEW_NS),
    )
    .expect("valid view params");
    let dirty = DirtySet::from_blocks(map.iter_sorted().map(|(id, _, _)| id).collect());
    view.update(map, &dirty)
}

/// Reads one layer out of a `GridMap` by name.
fn layer<'g>(grid: &'g GridMap, name: &str) -> &'g [f32] {
    let index = grid
        .layers
        .iter()
        .position(|l| l == name)
        .unwrap_or_else(|| panic!("layer {name} must be published"));
    &grid.data[index].data
}

/// An empty result means the message is
/// honest; each entry names the cell and what was wrong.
///
/// This is the instrument. It is applied unchanged to the real message and
/// to deliberately corrupted copies of it, so its non-vacuity is shown on
/// exactly the path the argument uses it from.
fn violations(grid: &GridMap) -> Vec<String> {
    let mut out = Vec::new();
    let elevation = layer(grid, LAYER_ELEVATION);
    let variance = layer(grid, LAYER_VARIANCE);
    let state = layer(grid, LAYER_STATE);
    let age = layer(grid, LAYER_AGE);
    for i in 0..state.len() {
        let Some(cell_state) = CellState::from_code(state[i]) else {
            out.push(format!("cell {i}: state {} is not a code", state[i]));
            continue;
        };
        if cell_state.is_measured() {
            for (what, v) in [
                (LAYER_ELEVATION, elevation[i]),
                (LAYER_VARIANCE, variance[i]),
                (LAYER_AGE, age[i]),
            ] {
                if !v.is_finite() {
                    out.push(format!("cell {i}: measured but {what} = {v}"));
                }
            }
            if variance[i] <= 0.0 {
                out.push(format!(
                    "cell {i}: measured but variance {} <= 0",
                    variance[i]
                ));
            }
        } else {
            for (what, v) in [
                (LAYER_ELEVATION, elevation[i]),
                (LAYER_VARIANCE, variance[i]),
                (LAYER_AGE, age[i]),
            ] {
                if !v.is_nan() {
                    out.push(format!(
                        "cell {i}: state {cell_state:?} but {what} = {v} (must be NaN, \
                         and zero is specifically forbidden)"
                    ));
                }
            }
        }
    }
    out
}

#[test]
fn unobserved_elevation_is_nan_under_a_mandatory_state_layer() {
    let map = fixture_map();
    let patch = fixture_patch(&map);

    // The patch really does contain all three DemCell variants — assert it
    // before asserting anything about the encoding of them.
    let mut variants: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut reasons: BTreeMap<&'static str, usize> = BTreeMap::new();
    for (_, cell) in patch.cells() {
        let name = match cell {
            DemCell::Observed { .. } => "Observed",
            DemCell::Stale { .. } => "Stale",
            DemCell::Unobserved { reason } => {
                *reasons
                    .entry(match reason {
                        UnobservedReason::NeverObserved => "NeverObserved",
                        UnobservedReason::NoCrossing => "NoCrossing",
                        _ => "other",
                    })
                    .or_default() += 1;
                "Unobserved"
            }
        };
        *variants.entry(name).or_default() += 1;
    }
    for variant in ["Observed", "Stale", "Unobserved"] {
        assert!(
            variants.get(variant).copied().unwrap_or_default() > 0,
            "the fixture patch must contain a {variant} cell, or the sweep below is vacuous \
             (saw {variants:?})"
        );
    }
    assert!(
        reasons.get("NeverObserved").copied().unwrap_or_default() > 0
            && reasons.get("NoCrossing").copied().unwrap_or_default() > 0,
        "both unobserved reasons must be present (saw {reasons:?})"
    );

    // A window one cell wider than the patch in +x and +y, so the fourth
    // state (`NotExtracted`) is present too.
    let tight = DemWindow::covering(patch.cells(), f64::from(VOXEL_SIZE))
        .expect("valid")
        .expect("non-empty patch");
    let window = DemWindow::new(
        tight.min(),
        tight.size_x() + 1,
        tight.size_y() + 1,
        f64::from(VOXEL_SIZE),
    )
    .expect("valid window");
    let c = census(&window, patch.cells());
    assert_eq!(c.outside_window, 0, "the window must cover the whole patch");
    assert_eq!(
        c.cells,
        c.observed + c.stale + c.unobserved + c.not_extracted,
        "the census must partition the window"
    );
    assert_eq!(c.observed, variants["Observed"]);
    assert_eq!(c.stale, variants["Stale"]);
    assert_eq!(c.unobserved, variants["Unobserved"]);
    assert!(c.not_extracted > 0, "the padded ring must be NotExtracted");

    let grid = grid_map(
        &window,
        patch.cells(),
        header(Timestamp::from_nanos(NEW_NS), "map").expect("valid header"),
    )
    .expect("encodes");

    assert_eq!(
        grid.outer_start_index, 0,
        "grid map has no outer buffer wrap"
    );
    assert_eq!(
        grid.inner_start_index, 0,
        "grid map has no inner buffer wrap"
    );

    assert_eq!(grid.layers, LAYERS.map(String::from).to_vec());
    assert_eq!(grid.data.len(), LAYERS.len());
    assert_eq!(
        grid.basic_layers,
        vec![LAYER_ELEVATION.to_owned()],
        "elevation is the validity layer, so a NaN cell is invalid to a stock consumer"
    );
    for l in &grid.data {
        assert_eq!(l.data.len(), window.cells());
    }

    // --- the sweep ----------------------------------------------------
    assert_eq!(violations(&grid), Vec::<String>::new());

    let state = layer(&grid, LAYER_STATE);
    let elevation = layer(&grid, LAYER_ELEVATION);
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    let mut unobserved_elevations = 0_usize;
    for i in 0..state.len() {
        let s = CellState::from_code(state[i]).expect("every state code is a code");
        *seen.entry(format!("{s:?}")).or_default() += 1;
        assert!(state[i].is_finite(), "the state layer is never NaN");
        if s == CellState::Unobserved {
            assert!(
                elevation[i].is_nan(),
                "cell {i}: Unobserved elevation must be NaN"
            );
            assert!(
                elevation[i] != 0.0,
                "cell {i}: Unobserved elevation must not be zero"
            );
            unobserved_elevations += 1;
        }
    }
    assert_eq!(seen.len(), 4, "all four states appear: {seen:?}");
    assert_eq!(unobserved_elevations, c.unobserved);

    let mut zeroed = grid.clone();
    let idx = state
        .iter()
        .position(|s| CellState::from_code(*s) == Some(CellState::Unobserved))
        .expect("an Unobserved cell exists");
    let elev_layer = grid
        .layers
        .iter()
        .position(|l| l == LAYER_ELEVATION)
        .expect("elevation is published");
    zeroed.data[elev_layer].data[idx] = 0.0;
    let fired = violations(&zeroed);
    assert!(
        fired.iter().any(|v| v.contains("must be NaN")),
        "the sweep must reject a zero-encoded unknown, got {fired:?}"
    );

    // (2) a state code that claims a measurement the layers do not have.
    let mut relabelled = grid.clone();
    let state_layer = grid
        .layers
        .iter()
        .position(|l| l == LAYER_STATE)
        .expect("state is published");
    relabelled.data[state_layer].data[idx] = CellState::Observed.code();
    let fired = violations(&relabelled);
    assert!(
        fired.iter().any(|v| v.contains("measured but")),
        "the sweep must reject a state code with no measurement behind it, got {fired:?}"
    );

    println!(
        "grid_map: {} cells over {}x{} at {} m; layers {:?}; states {:?}; \
         every non-measured cell has NaN elevation/variance/age under a finite state code, \
         and the same predicate rejects both a zero-encoded unknown and a relabelled cell",
        window.cells(),
        window.size_x(),
        window.size_y(),
        window.resolution_m(),
        grid.layers,
        seen,
    );
}

#[test]
fn an_unobserved_cell_contributes_no_point_to_the_cloud() {
    let map = fixture_map();
    let patch = fixture_patch(&map);
    let window = DemWindow::covering(patch.cells(), f64::from(VOXEL_SIZE))
        .expect("valid")
        .expect("non-empty patch");
    let c = census(&window, patch.cells());
    let measured = c.measured().expect("fixture census total fits");
    assert!(measured > 0, "the fixture must measure something");
    assert!(c.unobserved > 0, "and must leave something unmeasured");

    let supplied_header = header(Timestamp::from_nanos(NEW_NS), "map").expect("valid header");
    let cloud = point_cloud2(&window, patch.cells(), supplied_header.clone()).expect("encodes");

    assert_eq!(
        cloud.header, supplied_header,
        "the supplied header is preserved"
    );
    assert_eq!(
        cloud.width as usize, measured,
        "exactly the measured cells become points"
    );
    assert_eq!(cloud.height, 1);
    assert!(!cloud.is_bigendian, "point bytes are little-endian");
    assert!(
        cloud.fields.iter().all(|field| field.count == 1),
        "every point field contains one value"
    );
    assert_eq!(
        cloud.data.len(),
        cloud.width as usize * cloud.point_step as usize
    );
    assert!(cloud.is_dense, "no non-finite point is ever written");

    // The (x, y) of every point, and the (x, y) of every column that has no
    // measurement. The two sets must be disjoint — not "mostly", exactly.
    let step = cloud.point_step as usize;
    let read = |i: usize, off: usize| {
        let b = i * step + off;
        f32::from_le_bytes([
            cloud.data[b],
            cloud.data[b + 1],
            cloud.data[b + 2],
            cloud.data[b + 3],
        ])
    };
    let mut point_xy: Vec<(i64, i64)> = Vec::new();
    for i in 0..cloud.width as usize {
        let (x, y) = (f64::from(read(i, 0)), f64::from(read(i, 4)));
        let z = read(i, 8);
        assert!(z.is_finite(), "point {i} has a non-finite height");
        assert!(read(i, 12) > 0.0, "point {i} has a non-positive variance");
        let s = CellState::from_code(read(i, 16)).expect("point state is a code");
        assert!(s.is_measured(), "point {i} claims state {s:?}");
        // Back to the lattice: column c has centre (c + 0.5)·resolution.
        let res = window.resolution_m();
        point_xy.push(((x / res).floor() as i64, (y / res).floor() as i64));
    }

    let mut unmeasured: Vec<(i64, i64)> = Vec::new();
    for (column, cell) in patch.cells() {
        if cell.estimate().is_none() {
            unmeasured.push((column.x, column.y));
        }
    }
    assert!(!unmeasured.is_empty());
    for u in &unmeasured {
        assert!(
            !point_xy.contains(u),
            "column {u:?} has no measurement but a point was emitted at its centre"
        );
    }

    // Non-vacuity of the disjointness check: the same containment test on a
    // column that IS measured finds it.
    let measured_column = patch
        .cells()
        .iter()
        .find(|(_, cell)| cell.estimate().is_some())
        .map(|(c, _)| (c.x, c.y))
        .expect("a measured column exists");
    assert!(
        point_xy.contains(&measured_column),
        "the disjointness test must be able to find a point at all"
    );

    println!(
        "point_cloud2: {} points from {} measured cells of {} ({} unobserved, {} not extracted); \
         {} unmeasured column centres checked, none carries a point; the same test does find \
         the point at measured column {:?}",
        cloud.width,
        c.measured().expect("fixture census total fits"),
        c.cells,
        c.unobserved,
        c.not_extracted,
        unmeasured.len(),
        measured_column,
    );
}

#[test]
fn the_encoder_refuses_a_measurement_it_cannot_represent_honestly() {
    // Not reachable from `auga_fusion`'s extraction (σ is PositiveFinite and
    // the height is a finite interpolation) — so it is constructed here, per
    // the "write the fixture that reaches for it" rule.
    use auga_core::{NonEmptySourceMask, PositiveFinite, SurfaceEstimate};
    let window = DemWindow::new(DemColumn::new(0, 0), 1, 1, 0.05).expect("valid");
    let cells = [(
        DemColumn::new(0, 0),
        DemCell::Observed {
            estimate: SurfaceEstimate {
                height: f32::NAN,
                sigma: PositiveFinite::new(0.01).expect("positive"),
                sources: NonEmptySourceMask::new(0b1).expect("non-empty"),
            },
            age: Duration::ZERO,
        },
    )];
    let h = || header(Timestamp::ORIGIN, "map").expect("valid header");
    assert!(
        grid_map(&window, &cells, h()).is_err(),
        "a NaN height under a measured state must be refused, not published"
    );
    assert!(
        point_cloud2(&window, &cells, h()).is_err(),
        "a NaN point must never enter a cloud declared dense"
    );
    // The same call with a finite height succeeds — so the refusal is about
    // the value, not about the shape of the call.
    let ok = [(
        DemColumn::new(0, 0),
        DemCell::Observed {
            estimate: SurfaceEstimate {
                height: 1.0,
                sigma: PositiveFinite::new(0.01).expect("positive"),
                sources: NonEmptySourceMask::new(0b1).expect("non-empty"),
            },
            age: Duration::ZERO,
        },
    )];
    assert!(grid_map(&window, &ok, h()).is_ok());
    assert_eq!(point_cloud2(&window, &ok, h()).expect("encodes").width, 1);
}

#[test]
fn finite_ros_inputs_that_overflow_derived_geometry_are_refused() {
    let h = || header(Timestamp::ORIGIN, "map").expect("valid header");
    let overflow_extent = DemWindow::new(DemColumn::new(0, 0), 2, 1, f64::MAX)
        .expect("finite resolution and dimensions");
    assert!(grid_map(&overflow_extent, &[], h()).is_err());

    let overflow_pose = DemWindow::new(DemColumn::new(1, 0), 1, 1, f64::MAX)
        .expect("finite resolution and dimensions");
    assert!(grid_map(&overflow_pose, &[], h()).is_err());

    use auga_core::{NonEmptySourceMask, PositiveFinite, SurfaceEstimate};
    let cells = [(
        DemColumn::new(1, 0),
        DemCell::Observed {
            estimate: SurfaceEstimate {
                height: 1.0,
                sigma: PositiveFinite::new(0.01).expect("positive"),
                sources: NonEmptySourceMask::new(0b1).expect("non-empty"),
            },
            age: Duration::ZERO,
        },
    )];
    assert!(point_cloud2(&overflow_pose, &cells, h()).is_err());

    let ordinary = DemWindow::new(DemColumn::new(1, 0), 1, 1, 0.05).expect("valid");
    assert!(grid_map(&ordinary, &[], h()).is_ok());
    assert_eq!(
        point_cloud2(&ordinary, &cells, h())
            .expect("representable")
            .width,
        1
    );
}

/// Determinism: the three messages are a pure function of the map,
/// the classification instant and the window. Two independent runs produce
/// byte-identical encodings, and the pinned digest below fixes them against
/// silent drift.
///
/// The digest is over a canonical dump written **in this test**, not over
/// any container format — the same rule the map-state golden follows: a message-representation change must show up here
/// deliberately, not be papered over by a serialiser.
#[test]
fn the_published_messages_are_deterministic_and_pinned() {
    let dump = || {
        let patch = fixture_patch(&fixture_map());
        let window = DemWindow::covering(patch.cells(), f64::from(VOXEL_SIZE))
            .expect("valid")
            .expect("non-empty patch");
        let h = || header(Timestamp::from_nanos(NEW_NS), "map").expect("valid header");
        let grid = grid_map(&window, patch.cells(), h()).expect("encodes");
        let cloud = point_cloud2(&window, patch.cells(), h()).expect("encodes");
        let status = auga_io::ros::dem_status("auga: dem window", census(&window, patch.cells()))
            .expect("fixture census total fits");
        let array = auga_io::ros::diagnostic_array(h(), vec![status]);

        let mut out: Vec<u8> = Vec::new();
        let push_str = |out: &mut Vec<u8>, s: &str| {
            out.extend_from_slice(&(s.len() as u64).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        };
        // grid_map
        out.extend_from_slice(&grid.header.stamp.sec.to_le_bytes());
        out.extend_from_slice(&grid.header.stamp.nanosec.to_le_bytes());
        push_str(&mut out, &grid.header.frame_id);
        for v in [
            grid.info.resolution,
            grid.info.length_x,
            grid.info.length_y,
            grid.info.pose.position.x,
            grid.info.pose.position.y,
            grid.info.pose.position.z,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for name in &grid.layers {
            push_str(&mut out, name);
        }
        for name in &grid.basic_layers {
            push_str(&mut out, name);
        }
        for l in &grid.data {
            for d in &l.layout.dim {
                push_str(&mut out, &d.label);
                out.extend_from_slice(&d.size.to_le_bytes());
                out.extend_from_slice(&d.stride.to_le_bytes());
            }
            for v in &l.data {
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
        // point cloud
        out.extend_from_slice(&cloud.width.to_le_bytes());
        out.extend_from_slice(&cloud.height.to_le_bytes());
        out.extend_from_slice(&cloud.point_step.to_le_bytes());
        out.extend_from_slice(&cloud.row_step.to_le_bytes());
        for f in &cloud.fields {
            push_str(&mut out, &f.name);
            out.extend_from_slice(&f.offset.to_le_bytes());
            out.push(f.datatype);
        }
        out.extend_from_slice(&cloud.data);
        // diagnostics
        for s in &array.status {
            out.push(s.level);
            push_str(&mut out, &s.name);
            push_str(&mut out, &s.message);
            push_str(&mut out, &s.hardware_id);
            for kv in &s.values {
                push_str(&mut out, &kv.key);
                push_str(&mut out, &kv.value);
            }
        }
        out
    };

    let a = dump();
    let b = dump();
    assert_eq!(a, b, "two independent runs must produce identical bytes");
    let digest = blake3::hash(&a).to_hex().to_string();
    // NaN is written through `to_bits`, so a NaN payload change would move
    // this digest — which is the point: the unknown's encoding is pinned too.
    assert_eq!(
        digest, "69a361460ee47ba9b69a9476739a1132c1de788eeff922520fb805ace820486b",
        "compatibility encoding changed; update this pin deliberately"
    );
    println!("determinism: {} bytes, blake3 {digest}", a.len());
}
