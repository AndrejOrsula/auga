//! Asked-about columns match the blocks from
//! the exclusion-disabled control. The setup is repeated because Rust cannot
//! import helpers from another test binary; these assertions check ROS
//! encoding.
//!
//! The repeated map-state hash is the empty-map hash;
//! it confirms that nothing was written, but does not verify fixture geometry.

#![cfg(feature = "ros")]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "tests may panic on violated preconditions"
)]

use auga_bench::analytic::{AnalyticScene, EvidenceCtx, InclinedPlane, SigmaModel};
use auga_core::hull::{BoxShape, GeometryProvenance, Hull, HullPart, InflationPolicy, Primitive};
use auga_core::map::{BlockId, Map, MapParams};
use auga_core::{
    Body, BodyId, Buf, DemCell, DerivedView, DirtySet, Duration, FrameInstance, FrameRef,
    GeometryEvidence, GeometryObs, Pose, PoseBuffer, PoseSource, PositiveFinite, ProviderId,
    RigidBodySample, Rotation, Timestamp, ValidityMask, World,
};
use auga_fusion::cpu::{CpuIntegrator, IntegratorParams};
use auga_fusion::dem::{DemPatch, DemSigmaInputs, DemView, DemViewParams};
use auga_fusion::dynamics::{GapPolicy, HullMask, HullPolicyParams, MocapHull};
use auga_io::ros::msg::{DIAGNOSTIC_OK, GridMap};
use auga_io::ros::{
    CellState, DemCensus, DemWindow, LAYER_ELEVATION, LAYER_STATE, census, dem_status,
    diagnostic_array, grid_map, header, point_cloud2, sink_status,
};

const VOXEL_SIZE: f32 = 0.05;
const TRUNC_VOXELS: f32 = 4.0;
const ENTITY_X: (f64, f64) = (0.20, 0.80);
const ENTITY_Y: (f64, f64) = (0.15, 0.65);
const ENTITY_STEP: f64 = 0.05;
const ENTITY_MS: f64 = 20.0;
const ENTITY: BodyId = BodyId::new(3);
const ENVELOPE: [f64; 4] = [5.0, 5.0, 5.0, 5.0];
const MEAN_MARKER_ERROR_M: f64 = 0.000_5;
const ENTITY_ORIGIN: [f64; 3] = [0.50, 0.40, 0.95];
const ENTITY_HALF: [f64; 3] = [0.45, 0.35, 0.20];

fn ts(ms: f64) -> Timestamp {
    #[allow(clippy::cast_possible_truncation)]
    Timestamp::from_nanos((ms * 1e6) as i64)
}

fn new_map() -> Map {
    Map::new(MapParams {
        voxel_size: VOXEL_SIZE,
        truncation_voxels: TRUNC_VOXELS,
        block_capacity: 4096,
        bounds: None,
    })
    .expect("valid map params")
}

fn new_integrator() -> CpuIntegrator {
    CpuIntegrator::new(IntegratorParams {
        w_max: 64,
        w_provider: 1,
    })
    .expect("valid integrator params")
}

/// The entity's own top surface, `z = 0.03x + 0.01y + 0.90`.
fn entity_top() -> InclinedPlane {
    InclinedPlane::new(0.03, 0.01, 0.90).expect("non-vacuous plane")
}

fn truth_ctx(provider: u32, stamp: Timestamp) -> EvidenceCtx {
    let sigma = SigmaModel::truth().expect("constants valid");
    EvidenceCtx {
        provider: ProviderId::new(provider),
        stamp,
        frame: sigma.frame_uncertainty().expect("diagonal covariance"),
        sigma,
    }
}

fn entity_obs() -> GeometryObs {
    let plane = entity_top();
    let ctx = truth_ctx(2, ts(ENTITY_MS));
    let (mut xyz, mut normals) = (Vec::new(), Vec::new());
    #[allow(clippy::cast_possible_truncation)]
    let nx = ((ENTITY_X.1 - ENTITY_X.0) / ENTITY_STEP).round() as i64;
    #[allow(clippy::cast_possible_truncation)]
    let ny = ((ENTITY_Y.1 - ENTITY_Y.0) / ENTITY_STEP).round() as i64;
    for i in 0..=nx {
        for j in 0..=ny {
            #[allow(clippy::cast_precision_loss)]
            let (px, py) = (
                ENTITY_STEP.mul_add(i as f64, ENTITY_X.0),
                ENTITY_STEP.mul_add(j as f64, ENTITY_Y.0),
            );
            let (p, n) = plane.surface_point_and_normal(px, py);
            #[allow(clippy::cast_possible_truncation)]
            xyz.push([p[0] as f32, p[1] as f32, p[2] as f32]);
            #[allow(clippy::cast_possible_truncation)]
            normals.push([n[0] as f32, n[1] as f32, n[2] as f32]);
        }
    }
    let n = xyz.len();
    GeometryObs {
        provider: ctx.provider,
        stamp: ctx.stamp,
        evidence: GeometryEvidence::OrientedSurfacePoints {
            xyz: Buf::from_vec(xyz),
            normals: Buf::from_vec(normals),
            frame: FrameRef {
                instance: FrameInstance::World,
            },
            uncertainty: auga_core::OrientedPointUncertainty {
                position_covariance: Buf::from_vec(vec![
                    ctx.sigma
                        .position_covariance()
                        .expect("diagonal covariance");
                    n
                ]),
                normal_angular_std_dev: Buf::from_vec(vec![ctx.sigma.normal_angle_std_rad; n]),
                frame: ctx.frame,
            },
        },
        validity: ValidityMask::from_bools(&vec![true; n]),
    }
}

fn element_count(obs: &GeometryObs) -> usize {
    match &obs.evidence {
        GeometryEvidence::OrientedSurfacePoints { xyz, .. } => xyz.len(),
        _ => panic!("this fixture emits oriented surface points only"),
    }
}

fn entity_poses() -> PoseBuffer {
    let mut poses = PoseBuffer::new().with_motion_envelope(
        PositiveFinite::new(ENVELOPE[0]).unwrap(),
        PositiveFinite::new(ENVELOPE[1]).unwrap(),
        PositiveFinite::new(ENVELOPE[2]).unwrap(),
        PositiveFinite::new(ENVELOPE[3]).unwrap(),
    );
    for ms in [0.0, 20.0, 40.0] {
        poses
            .ingest(RigidBodySample {
                body: ENTITY,
                stamp: ts(ms),
                pose: Pose::<Body, World>::from_parts(
                    ENTITY,
                    (),
                    ENTITY_ORIGIN,
                    Rotation::identity(),
                )
                .expect("finite pose"),
                mean_marker_error: MEAN_MARKER_ERROR_M,
            })
            .expect("valid pose sample");
    }
    poses
}

fn entity_mask(occupied_weight_q16: u32) -> HullMask {
    let hulls = [Hull::new(
        ENTITY,
        "entity",
        vec![
            HullPart::new(
                "body",
                Primitive::Box(BoxShape::new(ENTITY_HALF).unwrap()),
                [0.0; 3],
                Rotation::identity(),
                GeometryProvenance::Assumed,
            )
            .unwrap(),
        ],
        InflationPolicy::new(0.02, 0.0, 1.0).unwrap(),
    )
    .unwrap()];
    let poses = entity_poses();
    let params = HullPolicyParams::new(
        Duration::from_millis(10),
        64,
        GapPolicy::DropCoverage,
        occupied_weight_q16,
    )
    .unwrap();
    let mut policy = MocapHull::new(&hulls, &poses, params);
    policy.plan(ts(0.0), ts(40.0))
}

fn dem_over(map: &Map, footprint: &[BlockId]) -> DemPatch {
    let mut view = DemView::new(
        DemViewParams {
            stale_after: Duration::from_secs(60),
            sigma: DemSigmaInputs::new(0.0, 0.0, 0.0).expect("stated zeros"),
        },
        ts(ENTITY_MS),
    )
    .expect("valid view params");
    view.update(map, &DirtySet::from_blocks(footprint.to_vec()))
}

/// Everything the compatibility view says about one arm.
struct Published {
    census: DemCensus,
    grid: GridMap,
    points: u32,
}

fn publish(patch: &DemPatch) -> (DemWindow, Published) {
    let window = DemWindow::covering(patch.cells(), f64::from(VOXEL_SIZE))
        .expect("valid")
        .expect("non-empty patch");
    let h = || header(ts(ENTITY_MS), "map").expect("valid header");
    let grid = grid_map(&window, patch.cells(), h()).expect("encodes");
    let points = point_cloud2(&window, patch.cells(), h())
        .expect("encodes")
        .width;
    let census = census(&window, patch.cells());
    (
        window,
        Published {
            census,
            grid,
            points,
        },
    )
}

fn layer<'g>(grid: &'g GridMap, name: &str) -> &'g [f32] {
    let i = grid
        .layers
        .iter()
        .position(|l| l == name)
        .expect("layer is published");
    &grid.data[i].data
}

// The measurement

#[test]
fn a_mocap_only_run_publishes_no_positive_terrain_cell() {
    let mut control = new_map();
    let mut integrator = new_integrator();
    integrator
        .integrate_masked(&mut control, &entity_obs(), &HullMask::empty())
        .expect("integrates");
    let footprint: Vec<BlockId> = control.iter_sorted().map(|(id, _, _)| id).collect();
    assert!(!footprint.is_empty(), "the control must allocate blocks");

    let control_patch = dem_over(&control, &footprint);
    let (_, control_published) = publish(&control_patch);
    assert!(
        control_published.census.observed > 0,
        "the control must publish Observed cells, or the mocap-only result below is a \
         property of the window rather than of exclusion"
    );
    assert!(
        control_published.points > 0,
        "the control must publish points, or the empty cloud below proves nothing"
    );

    // --- the mocap-only run --------------------------------------------
    let empty_reference = new_map().state_hash().to_hex();
    let mut map = new_map();
    let mut integrator = new_integrator();
    let stats = integrator
        .integrate_masked(
            &mut map,
            &entity_obs(),
            &entity_mask(HullPolicyParams::SUPPRESS),
        )
        .expect("integrates");

    // Pin the footprint independently of the empty-map hash. At
    // ENTITY_STEP = 0.10, the expected count is 42 elements, not 143.
    let offered = element_count(&entity_obs());
    assert_eq!(
        offered, 143,
        "Mocap-only footprint is x in [0.20, 0.80] by y in [0.15, 0.65] at 0.05 m = \
         13 x 11 = 143 elements; a different count means this restatement has drifted from \
         crates/auga_fusion/tests/exclusion.rs"
    );
    assert_eq!(
        stats.excluded_elements, offered,
        "every one of the {offered} offered elements must be refused by exclusion"
    );

    assert_eq!(map.len(), 0, "no block may be allocated");
    assert_eq!(
        map.state_hash().to_hex(),
        empty_reference,
        "the map must be byte-identical to an untouched map; the empty-map hash anchors that no cell was written, while the element-count assertions above pin the geometry"
    );

    let patch = dem_over(&map, &footprint);
    assert!(!patch.is_empty(), "the patch must cover the asked columns");
    let (window, published) = publish(&patch);

    // --- what the compatibility view says -------------------------------
    assert_eq!(
        published.census.measured(),
        Some(0),
        "no cell in the published rectangle may carry a height"
    );
    assert_eq!(published.census.observed, 0);
    assert_eq!(published.census.stale, 0);
    assert_eq!(published.census.unobserved, published.census.cells);
    assert_eq!(published.points, 0, "no point may be published");

    let state = layer(&published.grid, LAYER_STATE);
    let elevation = layer(&published.grid, LAYER_ELEVATION);
    assert_eq!(state.len(), window.cells());
    for i in 0..state.len() {
        assert_eq!(
            CellState::from_code(state[i]),
            Some(CellState::Unobserved),
            "cell {i} must report Unobserved"
        );
        assert!(elevation[i].is_nan(), "cell {i} elevation must be NaN");
        assert!(elevation[i] != 0.0, "cell {i} elevation must not be zero");
    }
    // And the two arms differ on exactly the thing under test.
    let control_state = layer(&control_published.grid, LAYER_STATE);
    assert!(
        control_state
            .iter()
            .any(|s| CellState::from_code(*s) == Some(CellState::Observed)),
        "the control's own state layer must contain Observed, or the arms are not comparable"
    );

    // --- and the health message reports it, without calling it a fault ---
    let status = dem_status("auga: dem window", published.census)
        .expect("published census counts fit in usize");
    assert_eq!(
        status.level, DIAGNOSTIC_OK,
        "an honestly empty DEM is not an error"
    );
    let measured = status
        .values
        .iter()
        .find(|kv| kv.key == "measured")
        .expect("the measured count is published");
    assert_eq!(measured.value, "0");
    let array = diagnostic_array(
        header(ts(ENTITY_MS), "map").expect("valid header"),
        vec![
            status,
            sink_status(
                "auga: dem sink",
                auga_io::ros::SinkStats::default(),
                auga_core::Rate::from_hz(1.0).expect("positive"),
            ),
        ],
    );
    assert_eq!(array.status.len(), 2);
    assert!(
        array.status.iter().all(|s| s.hardware_id.is_empty()),
        "hardware_id should be empty"
    );

    println!(
        "mocap-only: {} elements offered, {} refused, 0 blocks allocated, map-state hash equal \
         to an untouched map; the compatibility view over {} cells ({}x{}) publishes \
         {} Observed, {} Stale, {} Unobserved and {} points — the exclusion-disabled control \
         over the same window publishes {} Observed and {} points",
        offered,
        stats.excluded_elements,
        published.census.cells,
        window.size_x(),
        window.size_y(),
        published.census.observed,
        published.census.stale,
        published.census.unobserved,
        published.points,
        control_published.census.observed,
        control_published.points,
    );
}

#[test]
fn provider_provenance_and_the_unobserved_reason_are_absent_from_the_topic() {
    let mut map = new_map();
    let mut integrator = new_integrator();
    integrator
        .integrate_masked(&mut map, &entity_obs(), &HullMask::empty())
        .expect("integrates");
    let footprint: Vec<BlockId> = map.iter_sorted().map(|(id, _, _)| id).collect();
    let patch = dem_over(&map, &footprint);
    let (_, published) = publish(&patch);

    // The canonical side genuinely has both facts…
    let (sources, reason) = patch
        .cells()
        .iter()
        .fold((0_u8, 0_usize), |(s, r), (_, c)| match c {
            DemCell::Observed { estimate, .. } | DemCell::Stale { estimate, .. } => {
                (s | estimate.sources.bits(), r)
            }
            DemCell::Unobserved { .. } => (s, r + 1),
        });
    assert_ne!(sources, 0, "the canonical cells carry provider provenance");
    assert!(reason > 0, "and unobserved cells carry a reason");

    // …and the compatibility topic publishes neither as a layer.
    for forbidden in ["sources", "provenance", "provider", "reason"] {
        assert!(
            !published.grid.layers.iter().any(|l| l == forbidden),
            "layer {forbidden:?} must not exist on the compatibility topic "
        );
    }
    assert_eq!(published.grid.layers.len(), 4);

    // The absence is stated on the topic itself.
    let status = dem_status("auga: dem window", published.census)
        .expect("published census counts fit in usize");
    let note = status
        .values
        .iter()
        .find(|kv| kv.key == auga_io::ros::PROVENANCE_ABSENCE_KEY)
        .expect("the absence clause must be published");
    assert!(note.value.contains("provider provenance"));
    assert!(note.value.contains("reason a cell is unobserved"));
    assert!(note.value.contains("canonical auga session/API"));

    println!(
        "absence: canonical cells carry provider mask 0b{sources:b} and {reason} unobserved \
         reasons; the topic publishes {:?} and nothing else, plus the note {:?}",
        published.grid.layers, note.value,
    );
}

/// Source provenance is not a compatibility-layer value. In particular,
/// changing only the source mask must not alter the published `age` value.
#[test]
fn different_source_masks_encode_identical_grid_map_cells() {
    use auga_core::{NonEmptySourceMask, SurfaceEstimate};

    let window = DemWindow::new(auga_core::DemColumn::new(0, 0), 2, 1, 0.05).expect("valid window");
    let age = Duration::from_nanos(250_000_000);
    let cells = [
        (
            auga_core::DemColumn::new(0, 0),
            DemCell::Observed {
                estimate: SurfaceEstimate {
                    height: 1.25,
                    sigma: PositiveFinite::new(0.02).expect("positive sigma"),
                    sources: NonEmptySourceMask::new(0b01).expect("non-empty sources"),
                },
                age,
            },
        ),
        (
            auga_core::DemColumn::new(1, 0),
            DemCell::Observed {
                estimate: SurfaceEstimate {
                    height: 1.25,
                    sigma: PositiveFinite::new(0.02).expect("positive sigma"),
                    sources: NonEmptySourceMask::new(0b10).expect("non-empty sources"),
                },
                age,
            },
        ),
    ];
    let grid = grid_map(
        &window,
        &cells,
        header(Timestamp::ORIGIN, "map").expect("valid header"),
    )
    .expect("encodes");

    let first = window
        .data_index(auga_core::DemColumn::new(0, 0))
        .expect("covered");
    let second = window
        .data_index(auga_core::DemColumn::new(1, 0))
        .expect("covered");
    for (name, layer) in grid.layers.iter().zip(&grid.data) {
        assert_eq!(
            layer.data[first], layer.data[second],
            "source mask must not affect encoded {name}"
        );
    }
    let ages = layer(&grid, auga_io::ros::LAYER_AGE);
    assert_eq!(ages[first], 0.25);
    assert_eq!(ages[second], 0.25);
}
