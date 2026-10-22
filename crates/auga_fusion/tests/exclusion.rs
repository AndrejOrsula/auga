//! Tests use closed-form analytic geometry and a synthetic pose buffer.
//!
//! Run with `--nocapture` for the evidence lines.
//!
//! # The exclusion comparison, and why it takes three arms
//!
//! The test is a *comparison*: an analytic
//! positive-geometry fixture must **enter** the static map with exclusion
//! disabled and be **absent** with it enabled. One arm proves nothing —
//! a fixture absent in both arms is a broken fixture, and one present in
//! both is a broken gate. So [`the_entity_enters_the_static_map_with_exclusion_disabled`]
//! and [`the_entity_is_absent_from_the_static_map_with_exclusion_enabled`]
//! are two halves of one measurement over **one** fixture and **one**
//! integrator call, differing in exactly one argument.
//!
//! So what removes the entity is the suppression currency,
//! not the presence of a mask, and not the fixture.
//!
//! # What the green comparison result does **not** establish
//!
//! It shows the exclusion mechanism works on a fixture **where the
//! policy's bound holds**.
//!
//! - [`an_observation_inside_a_reported_gap_window_is_suppressed`] — the
//!   `GapPolicy::DropCoverage` residual, now suppressed over its report.
//! - [`a_falsified_bracket_is_reported_and_its_observation_suppressed`] — the
//!   interval gate reports the falsification and emits no bound; the
//!   boundary-render union still misses the entity.
//!
//! These tests also make clear that the CPU consumer suppresses the whole
//! observation, not just the entity's spatial returns.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "tests may panic on violated preconditions"
)]

use auga_bench::analytic::generate::{depth_map, free_space_rays};
use auga_bench::analytic::{AnalyticScene, EvidenceCtx, InclinedPlane, SampleRegion, SigmaModel};
use auga_core::hull::{
    BoxShape, CylinderShape, GeometryProvenance, Hull, HullPart, InflationPolicy, PlacedHull,
    Primitive, SphereShape,
};
use auga_core::map::{BlockId, Map, MapParams};
use auga_core::{
    Body, BodyId, Buf, DemCell, DemColumn, DerivedView, DirtySet, Duration, FrameInstance,
    FrameRef, GeometryEvidence, GeometryObs, Pose, PoseBuffer, PoseError, PoseSample, PoseSource,
    PositiveFinite, ProviderId, RigidBodySample, Rotation, Timestamp, UnobservedReason,
    ValidityMask, World,
};
use auga_fusion::cpu::{CpuIntegrator, IntegrateStats, IntegratorParams};
use auga_fusion::dem::{DemSigmaInputs, DemView, DemViewParams};
use auga_fusion::dynamics::{GapPolicy, HullMask, HullPolicyParams, MocapHull};

// The lattice and the two closed-form surfaces

/// 50 mm voxels, truncation 4 voxels = 0.20 m, block edge 0.40 m.
const VOXEL_SIZE: f32 = 0.05;
const TRUNC_VOXELS: f32 = 4.0;
const TRUNC_M: f64 = 0.20;

/// The **terrain**: `z = 0.05x + 0.02y + 0.30`. `InclinedPlane` rejects
/// `a = 0`, `a = b` and `c = 0`, so this scene can see an x/y swap, a
/// half-voxel shift and a sign flip (its own non-vacuity contract).
fn terrain() -> InclinedPlane {
    InclinedPlane::new(0.05, 0.02, 0.30).expect("non-vacuous plane")
}

/// The **entity's own top surface**: `z = 0.03x + 0.01y + 0.90`. A second
/// non-vacuous plane, 0.55 m above the terrain — far enough that the two
/// truncation bands are disjoint, so an arm that keeps the entity cannot
/// be confused with an arm that merely perturbed the terrain.
fn entity_top() -> InclinedPlane {
    InclinedPlane::new(0.03, 0.01, 0.90).expect("non-vacuous plane")
}

/// Terrain sample rectangle: reaches to x = 1.6, well past the entity and
/// past its dilated exclusion volume, so the far columns are a **control**
/// every arm must reproduce identically.
const TERRAIN_X: (f64, f64) = (0.0, 1.6);
const TERRAIN_Y: (f64, f64) = (0.0, 0.8);
const TERRAIN_STEP: f64 = 0.10;

/// The entity's sampled footprint, strictly inside the hull.
const ENTITY_X: (f64, f64) = (0.20, 0.80);
const ENTITY_Y: (f64, f64) = (0.15, 0.65);
const ENTITY_STEP: f64 = 0.05;

/// Column centres compared arm to arm: inset from the entity footprint by
/// one truncation distance, so every one of them has full support in the
/// exclusion-disabled arm.
const CORE_X: (f64, f64) = (0.25, 0.75);
const CORE_Y: (f64, f64) = (0.20, 0.60);

/// Column centres no arm may disagree about: beyond the entity's influence
/// (max sampled x 0.80 + trunc 0.20 = 1.00) and beyond its dilated volume.
const CONTROL_X: (f64, f64) = (1.10, 1.50);
const CONTROL_Y: (f64, f64) = (0.10, 0.70);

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

fn ts(ms: f64) -> Timestamp {
    #[allow(clippy::cast_possible_truncation)]
    Timestamp::from_nanos((ms * 1e6) as i64)
}

/// The terrain observation's instant: the map is built **before** the
/// entity arrives, exactly as a scene is surveyed before a machine drives
/// onto it.
const TERRAIN_MS: f64 = 0.0;
/// The entity observation's instant, inside the policy's planned window.
const ENTITY_MS: f64 = 20.0;

// Evidence construction (deterministic grids — no RNG on any arm)

fn truth_ctx(provider: u32, stamp: Timestamp) -> EvidenceCtx {
    let sigma = SigmaModel::truth().expect("constants valid");
    EvidenceCtx {
        provider: ProviderId::new(provider),
        stamp,
        frame: sigma.frame_uncertainty().expect("diagonal covariance"),
        sigma,
    }
}

/// A `GeometryObs` of exact surface points with their exact free-side
/// normals, on a **regular grid** — deterministic and fully covering, so
/// which columns are supported is a property of the geometry, not of a
/// seed.
fn plane_points_obs(
    plane: &InclinedPlane,
    provider: u32,
    stamp: Timestamp,
    x: (f64, f64),
    y: (f64, f64),
    step: f64,
) -> GeometryObs {
    let (mut xyz, mut normals) = (Vec::new(), Vec::new());
    let nx = ((x.1 - x.0) / step).round() as i64;
    let ny = ((y.1 - y.0) / step).round() as i64;
    for i in 0..=nx {
        for j in 0..=ny {
            let (px, py) = (step.mul_add(i as f64, x.0), step.mul_add(j as f64, y.0));
            let (p, n) = plane.surface_point_and_normal(px, py);
            #[allow(clippy::cast_possible_truncation)]
            xyz.push([p[0] as f32, p[1] as f32, p[2] as f32]);
            #[allow(clippy::cast_possible_truncation)]
            normals.push([n[0] as f32, n[1] as f32, n[2] as f32]);
        }
    }
    points_obs(provider, stamp, xyz, normals)
}

fn points_obs(
    provider: u32,
    stamp: Timestamp,
    xyz: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
) -> GeometryObs {
    let ctx = truth_ctx(provider, stamp);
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

fn terrain_obs() -> GeometryObs {
    plane_points_obs(
        &terrain(),
        1,
        ts(TERRAIN_MS),
        TERRAIN_X,
        TERRAIN_Y,
        TERRAIN_STEP,
    )
}

fn entity_obs() -> GeometryObs {
    plane_points_obs(
        &entity_top(),
        2,
        ts(ENTITY_MS),
        ENTITY_X,
        ENTITY_Y,
        ENTITY_STEP,
    )
}

fn element_count(obs: &GeometryObs) -> usize {
    match &obs.evidence {
        GeometryEvidence::OrientedSurfacePoints { xyz, .. } => xyz.len(),
        GeometryEvidence::FreeSpaceRays { rays, .. } => rays.len(),
        _ => panic!("this fixture emits points and rays only"),
    }
}

// The tracked entity: hull, pose buffer, policy

const ENTITY: BodyId = BodyId::new(3);

/// Declared motion envelope (m/s, rad/s, m/s², rad/s²). Nothing asserted here rests on them beyond the
/// bridging dilation, which is measured, not predicted.
const ENVELOPE: [f64; 4] = [5.0, 5.0, 5.0, 5.0];

/// Assumed tracker residual, metres — stated so `σ_t` is never zero.
const MEAN_MARKER_ERROR_M: f64 = 0.000_5;

/// Body-frame origin of the hull, world metres. The entity is **stationary**
/// over the window: the exclusion volume is then the placed hull plus the
/// bridging dilation, and every face of it is hand-checkable.
const ENTITY_ORIGIN: [f64; 3] = [0.50, 0.40, 0.95];
/// Half-extents of the single box part, metres. World box:
/// x ∈ [0.05, 0.95], y ∈ [0.05, 0.75], z ∈ [0.75, 1.15].
const ENTITY_HALF: [f64; 3] = [0.45, 0.35, 0.20];

fn envelope_buffer() -> PoseBuffer {
    PoseBuffer::new().with_motion_envelope(
        PositiveFinite::new(ENVELOPE[0]).unwrap(),
        PositiveFinite::new(ENVELOPE[1]).unwrap(),
        PositiveFinite::new(ENVELOPE[2]).unwrap(),
        PositiveFinite::new(ENVELOPE[3]).unwrap(),
    )
}

/// Samples at 0, 20 and 40 ms, all at [`ENTITY_ORIGIN`] — a stationary
/// body, so the declared envelope holds over every bracket by inspection
/// (0 m/s ≤ 5 m/s, 0 rad/s ≤ 5 rad/s).
fn entity_poses() -> PoseBuffer {
    let mut poses = envelope_buffer();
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

fn entity_hull() -> Hull {
    Hull::new(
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
    .unwrap()
}

/// The mask the exclusion-enabled arms use: `MocapHull` over `[0, 40] ms`
/// in 10 ms sub-steps, `DropCoverage`, and the given suppression strength.
fn entity_mask(occupied_weight_q16: u32) -> HullMask {
    let hulls = [entity_hull()];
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

// One run of the pipeline, parameterised by exactly one argument

/// Everything one arm produced. The three arms differ **only** in the
/// `HullMask` handed to [`CpuIntegrator::integrate_masked`].
struct Arm {
    map: Map,
    hash_after_terrain: String,
    hash_after_entity: String,
    blocks_after_terrain: usize,
    blocks_after_entity: usize,
    terrain_stats: IntegrateStats,
    entity_stats: IntegrateStats,
}

fn run_arm(mask: &HullMask) -> Arm {
    let mut map = new_map();
    let mut integrator = new_integrator();

    let terrain_stats = integrator
        .integrate_masked(&mut map, &terrain_obs(), mask)
        .expect("terrain evidence integrates");
    let hash_after_terrain = map.state_hash().to_hex();
    let blocks_after_terrain = map.len();

    let entity_stats = integrator
        .integrate_masked(&mut map, &entity_obs(), mask)
        .expect("entity evidence integrates");
    let hash_after_entity = map.state_hash().to_hex();
    let blocks_after_entity = map.len();

    Arm {
        map,
        hash_after_terrain,
        hash_after_entity,
        blocks_after_terrain,
        blocks_after_entity,
        terrain_stats,
        entity_stats,
    }
}

/// The DEM of an arm's map, classified at `now`, with zero-valued σ inputs
/// stated term by term (analytic truth genuinely has no pose or
/// calibration error).
fn dem_of(map: &Map, now: Timestamp) -> (DemView, auga_fusion::dem::DemPatch) {
    let mut view = DemView::new(
        DemViewParams {
            stale_after: Duration::from_secs(60),
            sigma: DemSigmaInputs::new(0.0, 0.0, 0.0).expect("stated zeros"),
        },
        now,
    )
    .expect("valid view params");
    let patch = view.rebuild(map);
    (view, patch)
}

/// The world-space centre of a DEM column, metres.
fn column_centre(c: DemColumn) -> (f64, f64) {
    let v = f64::from(VOXEL_SIZE);
    ((c.x as f64 + 0.5) * v, (c.y as f64 + 0.5) * v)
}

fn in_rect(c: DemColumn, x: (f64, f64), y: (f64, f64)) -> bool {
    let (cx, cy) = column_centre(c);
    cx >= x.0 && cx <= x.1 && cy >= y.0 && cy <= y.1
}

/// The measured heights of every column of `patch` whose centre lies in the
/// rectangle, paired with the column, in ascending column order.
fn heights_in(
    patch: &auga_fusion::dem::DemPatch,
    x: (f64, f64),
    y: (f64, f64),
) -> Vec<(DemColumn, f32)> {
    patch
        .cells()
        .iter()
        .filter(|(c, _)| in_rect(*c, x, y))
        .filter_map(|(c, cell)| cell.estimate().map(|e| (*c, e.height)))
        .collect()
}

/// Worst absolute deviation of a set of measured heights from a closed-form
/// plane evaluated at the same column centres, metres.
fn worst_error(measured: &[(DemColumn, f32)], plane: &InclinedPlane) -> f64 {
    measured.iter().fold(0.0_f64, |worst, (c, h)| {
        let (cx, cy) = column_centre(*c);
        worst.max((f64::from(*h) - plane.dem_height(cx, cy)).abs())
    })
}

// Exclusion off — the fixture ENTERS the static map with exclusion off

/// This arm is what makes arm two a
/// measurement rather than an empty map.
#[test]
fn the_entity_enters_the_static_map_with_exclusion_disabled() {
    let arm = run_arm(&HullMask::empty());
    let entity_elements = element_count(&entity_obs());

    // Nothing was refused and nothing was suppressed: the counters are
    // silent on this arm, which is what makes their firing on arm two
    // evidence rather than decoration.
    assert_eq!(
        arm.entity_stats.excluded_elements, 0,
        "no mask: no element may be refused"
    );
    assert_eq!(
        arm.entity_stats.suppressed_voxels, 0,
        "no mask: no voxel may be suppressed"
    );
    assert!(
        arm.entity_stats.fused_updates > 0,
        "the fixture must actually fuse: {:?}",
        arm.entity_stats
    );
    assert!(
        arm.blocks_after_entity > arm.blocks_after_terrain,
        "the entity must allocate new blocks: {} -> {}",
        arm.blocks_after_terrain,
        arm.blocks_after_entity
    );
    assert_ne!(
        arm.hash_after_terrain, arm.hash_after_entity,
        "the entity must change the map state"
    );

    let (_, patch) = dem_of(&arm.map, ts(ENTITY_MS));
    let core = heights_in(&patch, CORE_X, CORE_Y);
    assert!(
        !core.is_empty(),
        "the core rectangle must contain columns, or this arm measures nothing"
    );
    let err_entity = worst_error(&core, &entity_top());
    let err_terrain = worst_error(&core, &terrain());
    assert!(
        err_entity < 1e-4,
        "every core column must report the ENTITY surface: worst error {err_entity:.7} m over \
         {} columns",
        core.len()
    );
    assert!(
        err_terrain > 0.5,
        "and must be nowhere near the terrain surface: worst error {err_terrain:.4} m"
    );

    println!(
        "Exclusion off (exclusion DISABLED): {entity_elements} entity elements, \
         {} fused updates, blocks {} -> {}, {} core columns report the entity \
         to {err_entity:.7} m (terrain is {err_terrain:.4} m away)",
        arm.entity_stats.fused_updates,
        arm.blocks_after_terrain,
        arm.blocks_after_entity,
        core.len(),
    );
}

// Exclusion enabled — the same fixture is ABSENT with exclusion on

/// **Exclusion enabled.** Same fixture, same integrator, same call — one
/// argument changed to the `MocapHull` mask at
/// [`HullPolicyParams::SUPPRESS`]. The entity's every element is refused
/// **in the mark phase**, so:
///
/// - no block is allocated for it (`blocks` unchanged),
/// - no voxel update runs (`fused_updates == 0`),
/// - the map-state hash is **byte-identical** to the hash before the entity
///   observation was offered — the entity was not fused and filtered, it
///   was never written,
/// - and the DEM over the entity's footprint falls back to the terrain it
///   was surveyed with.
///
/// A failure would print the surviving counter and the two hashes: e.g.
/// `excluded_elements 0 of 143`, `fused_updates 5120`, or two differing
/// 64-hex-digit map-state hashes.
#[test]
fn the_entity_is_absent_from_the_static_map_with_exclusion_enabled() {
    let arm = run_arm(&entity_mask(HullPolicyParams::SUPPRESS));
    let entity_elements = element_count(&entity_obs());

    assert_eq!(
        arm.entity_stats.excluded_elements, entity_elements,
        "every entity element must be refused: {} of {entity_elements}",
        arm.entity_stats.excluded_elements
    );
    assert_eq!(
        arm.entity_stats.fused_updates, 0,
        "no voxel update may run for a fully excluded observation"
    );
    assert_eq!(
        arm.entity_stats.updated_blocks, 0,
        "no block may record the excluded observation"
    );
    assert_eq!(
        arm.blocks_after_entity, arm.blocks_after_terrain,
        "the excluded observation must allocate nothing: {} -> {}",
        arm.blocks_after_terrain, arm.blocks_after_entity
    );
    assert_eq!(
        arm.hash_after_entity, arm.hash_after_terrain,
        "the map state must be byte-identical before and after the excluded \
         observation — exclusion happens BEFORE the update, not after it"
    );

    // The terrain half of the same call is untouched: the gate refuses what
    // it should and passes what it should.
    assert_eq!(
        arm.terrain_stats.excluded_elements, 0,
        "no terrain element may be refused"
    );

    let (_, patch) = dem_of(&arm.map, ts(ENTITY_MS));
    let core = heights_in(&patch, CORE_X, CORE_Y);
    assert!(!core.is_empty(), "the core rectangle must contain columns");
    let err_terrain = worst_error(&core, &terrain());
    let err_entity = worst_error(&core, &entity_top());
    assert!(
        err_terrain < 1e-4,
        "every core column must report the TERRAIN surface: worst error {err_terrain:.7} m"
    );
    assert!(
        err_entity > 0.5,
        "and must be nowhere near the entity surface: worst error {err_entity:.4} m"
    );

    println!(
        "Exclusion enabled (exclusion ENABLED, SUPPRESS): {} of {entity_elements} elements refused \
         in the mark phase, {} fused updates, blocks {} -> {}, map-state hash unchanged \
         ({}), {} core columns report the terrain to {err_terrain:.7} m",
        arm.entity_stats.excluded_elements,
        arm.entity_stats.fused_updates,
        arm.blocks_after_terrain,
        arm.blocks_after_entity,
        &arm.hash_after_entity[..16],
        core.len(),
    );
}

/// The two arms are the same fixture: the columns outside the entity's
/// reach are **byte-identical** between them, so arm two is not "the gate
/// deleted everything" and arm one is not "the entity is everywhere".
#[test]
fn the_two_arms_differ_only_where_the_entity_is() {
    let off = run_arm(&HullMask::empty());
    let on = run_arm(&entity_mask(HullPolicyParams::SUPPRESS));

    assert_eq!(
        off.hash_after_terrain, on.hash_after_terrain,
        "the terrain observation must fuse identically in both arms — the \
         exclusion volume touches none of its evidence"
    );
    assert_eq!(
        off.terrain_stats.fused_updates, on.terrain_stats.fused_updates,
        "and to the same number of voxel updates"
    );

    let (_, patch_off) = dem_of(&off.map, ts(ENTITY_MS));
    let (_, patch_on) = dem_of(&on.map, ts(ENTITY_MS));
    let ctrl_off = heights_in(&patch_off, CONTROL_X, CONTROL_Y);
    let ctrl_on = heights_in(&patch_on, CONTROL_X, CONTROL_Y);
    assert!(
        !ctrl_off.is_empty(),
        "the control rectangle must contain columns, or this test is vacuous"
    );
    assert_eq!(
        ctrl_off, ctrl_on,
        "control columns beyond the entity must be bit-identical across arms"
    );

    let core_off = heights_in(&patch_off, CORE_X, CORE_Y);
    let core_on = heights_in(&patch_on, CORE_X, CORE_Y);
    assert_eq!(
        core_off.len(),
        core_on.len(),
        "both arms must report the same core columns — with different heights"
    );
    assert_ne!(
        core_off, core_on,
        "…and the heights must actually differ, or the arms are the same arm"
    );

    let separation = core_off
        .iter()
        .zip(&core_on)
        .fold(f64::INFINITY, |m, ((_, a), (_, b))| {
            m.min(f64::from(*a) - f64::from(*b))
        });
    assert!(
        separation > 0.5,
        "the entity must sit clearly above the terrain everywhere: {separation:.4} m"
    );

    println!(
        "Exclusion separation: {} core columns, minimum arm-one − arm-two height difference \
         {separation:.4} m; {} control columns identical to the bit; terrain-phase \
         map-state hash identical across arms",
        core_off.len(),
        ctrl_off.len(),
    );

    // Counter non-vacuity, both directions, on the path the comparison checks:
    // `integrate_masked`. Silent with no mask, exact with one.
    assert_eq!(off.entity_stats.excluded_elements, 0);
    assert_eq!(
        on.entity_stats.excluded_elements,
        element_count(&entity_obs())
    );
}

/// The entity comes back, and the resulting
/// map is byte-identical to the no-mask arm.
///
/// This is what separates "the suppression currency removed the entity"
/// from "having a mask at all removed the entity", and it is why arm two's
/// result is attributable to the gate rather than to the fixture. It is
/// also the honest statement of the contract: the strength is the policy's
/// configured claim, and this integrator honours it rather than silently
/// overriding it.
#[test]
fn a_report_only_mask_is_byte_identical_to_no_mask_at_all() {
    let none = run_arm(&HullMask::empty());
    let report_only = run_arm(&entity_mask(HullPolicyParams::NO_ATTENUATION));
    let suppress = run_arm(&entity_mask(HullPolicyParams::SUPPRESS));

    // The report-only mask really does carry the same volumes.
    let mask = entity_mask(HullPolicyParams::NO_ATTENUATION);
    let suppressing = entity_mask(HullPolicyParams::SUPPRESS);
    assert_eq!(
        mask.exclusions().len(),
        suppressing.exclusions().len(),
        "the two masks must differ only in suppression strength"
    );
    assert!(
        !mask.exclusions().is_empty(),
        "a mask with no exclusions would make this test vacuous"
    );
    let probe = [0.5_f32, 0.4, 0.93];
    assert!(
        suppressing.occupied(probe, ts(ENTITY_MS)),
        "the entity's own surface must lie inside the exclusion volume, or \
         arm two proves nothing"
    );
    assert!(
        mask.occupied(probe, ts(ENTITY_MS)),
        "…and inside the report-only mask's identical volume"
    );

    assert_eq!(
        none.hash_after_entity, report_only.hash_after_entity,
        "a report-only mask must leave the map exactly as no mask does"
    );
    assert_eq!(report_only.entity_stats.excluded_elements, 0);
    assert_eq!(report_only.entity_stats.suppressed_voxels, 0);
    assert_ne!(
        suppress.hash_after_entity, report_only.hash_after_entity,
        "and SUPPRESS must not"
    );

    println!(
        "Report-only mask: identical volumes ({} exclusions, entity centre inside both), \
         NO_ATTENUATION map-state hash == no-mask hash ({}), SUPPRESS hash differs ({})",
        mask.exclusions().len(),
        &report_only.hash_after_entity[..16],
        &suppress.hash_after_entity[..16],
    );
}

/// The exclusion is **time-indexed**: the identical mask applied to an
/// observation stamped outside every emitted `[from, until]` refuses
/// nothing, however close in space the entity is.
///
/// The second half of the element gate's non-vacuity: it must miss what it
/// should miss for the right reason, not because the geometry happens to
/// disagree.
#[test]
fn the_gate_is_time_indexed_not_merely_spatial() {
    let mask = entity_mask(HullPolicyParams::SUPPRESS);
    let (from, until) = mask.window();
    let outside = ts(90.0);
    assert!(
        outside > until,
        "the probe instant must lie beyond the planned window [{}, {}] ns",
        from.as_nanos(),
        until.as_nanos()
    );

    let mut map = new_map();
    let mut integrator = new_integrator();
    let mut obs = entity_obs();
    obs.stamp = outside;
    let stats = integrator
        .integrate_masked(&mut map, &obs, &mask)
        .expect("integrates");

    assert_eq!(
        stats.excluded_elements, 0,
        "an observation outside every exclusion interval must be untouched"
    );
    assert!(stats.fused_updates > 0, "…and must fuse normally");

    // Same evidence, same mask, in-window: everything is refused.
    let mut in_window = new_map();
    let mut integrator = new_integrator();
    let stats_in = integrator
        .integrate_masked(&mut in_window, &entity_obs(), &mask)
        .expect("integrates");
    assert_eq!(stats_in.excluded_elements, element_count(&entity_obs()));
    assert_eq!(stats_in.fused_updates, 0);

    println!(
        "time-indexing: at {} ms (outside [{}, {}] ms) 0 elements refused and {} updates \
         fused; at {ENTITY_MS} ms (inside) {} refused and {} fused",
        outside.as_nanos() / 1_000_000,
        from.as_nanos() / 1_000_000,
        until.as_nanos() / 1_000_000,
        stats.fused_updates,
        stats_in.excluded_elements,
        stats_in.fused_updates,
    );
}

/// The element test runs in the **update** pass too, and that copy is
/// load-bearing — not defensive duplication.
///
/// Fixture: one admitted point at `x = 1.20` (outside the dilated volume)
/// and one refused point at `x = 0.94` (inside it). The admitted point
/// marks blocks that also hold voxels within one truncation distance of the
/// refused point but **outside** the exclusion volume, so the per-voxel
/// weight gate cannot reach them. The only thing that keeps the refused
/// point out of those voxels is the update pass's own element test.
///
/// Measured as an identity, not as an argument: the two-point map with the
/// mask must be byte-identical to the one-point map without it, while the
/// two-point map *without* the mask differs.
#[test]
fn an_excluded_element_is_refused_again_in_the_update_pass() {
    let mask = entity_mask(HullPolicyParams::SUPPRESS);
    let volume = mask.bounding_volume().expect("the mask has volumes");
    let plane = entity_top();

    let point_at = |x: f64| {
        let (p, n) = plane.surface_point_and_normal(x, 0.40);
        #[allow(clippy::cast_possible_truncation)]
        (
            [p[0] as f32, p[1] as f32, p[2] as f32],
            [n[0] as f32, n[1] as f32, n[2] as f32],
        )
    };
    let (admitted_p, admitted_n) = point_at(1.20);
    let (refused_p, refused_n) = point_at(0.94);

    assert!(
        !mask.occupied(admitted_p, ts(ENTITY_MS)),
        "the admitted point must be outside the volume: {admitted_p:?} vs x_max {}",
        volume.max()[0]
    );
    assert!(
        mask.occupied(refused_p, ts(ENTITY_MS)),
        "the refused point must be inside the volume: {refused_p:?}"
    );
    // The refused point's influence ball reaches beyond the volume, so
    // some of the voxels it would write are NOT covered by the per-voxel
    // gate. Without that, this test would be measuring the voxel gate.
    let reach_beyond = f64::from(refused_p[0]) + TRUNC_M - f64::from(volume.max()[0]);
    assert!(
        reach_beyond > 0.05,
        "the refused point must reach {reach_beyond:.4} m past the volume's x face, \
         or the update-pass element test is not what this measures"
    );

    let both = points_obs(
        2,
        ts(ENTITY_MS),
        vec![admitted_p, refused_p],
        vec![admitted_n, refused_n],
    );
    let admitted_only = points_obs(2, ts(ENTITY_MS), vec![admitted_p], vec![admitted_n]);

    let run = |obs: &GeometryObs, mask: &HullMask| {
        let mut map = new_map();
        let mut integrator = new_integrator();
        let stats = integrator
            .integrate_masked(&mut map, obs, mask)
            .expect("integrates");
        (map.state_hash().to_hex(), stats)
    };

    let (h_both_masked, stats_masked) = run(&both, &mask);
    let (h_admitted, _) = run(&admitted_only, &HullMask::empty());
    let (h_both_open, _) = run(&both, &HullMask::empty());

    assert_eq!(stats_masked.excluded_elements, 1, "exactly one refusal");
    assert_eq!(
        h_both_masked, h_admitted,
        "the masked two-point map must equal the one-point map exactly"
    );
    assert_ne!(
        h_both_open, h_admitted,
        "…and the unmasked two-point map must not, or the refused point \
         wrote nothing anywhere and this test is vacuous"
    );

    println!(
        "update-pass element test: refused point reaches {reach_beyond:.4} m past the \
         volume's x face ({:.4} m); masked two-point hash {} == one-point hash {}, \
         unmasked two-point hash {} differs",
        volume.max()[0],
        &h_both_masked[..16],
        &h_admitted[..16],
        &h_both_open[..16],
    );
}

/// A hand-built `FreeSpaceRays` observation in the `World` frame.
fn rays_obs(provider: u32, stamp: Timestamp, rays: Vec<auga_core::RaySegment>) -> GeometryObs {
    let ctx = truth_ctx(provider, stamp);
    let n = rays.len();
    GeometryObs {
        provider: ctx.provider,
        stamp: ctx.stamp,
        evidence: GeometryEvidence::FreeSpaceRays {
            rays: Buf::from_vec(rays),
            frame: FrameRef {
                instance: FrameInstance::World,
            },
            uncertainty: auga_core::RayUncertainty {
                confidence: Buf::from_vec(vec![ctx.sigma.ray_confidence; n]),
                frame: ctx.frame,
            },
        },
        validity: ValidityMask::from_bools(&vec![true; n]),
    }
}

/// The **ray** path's update-pass element test, reached by the fixture that
/// reaches for it — the same construction as
/// [`an_excluded_element_is_refused_again_in_the_update_pass`], for the
/// evidence kind whose measured location is its far end.
///
/// Two collinear rays down one voxel lane. The admitted one ends outside
/// the exclusion volume and marks the block that also holds the refused
/// one's band; part of that band lies **outside** the volume, so the
/// per-voxel weight gate cannot reach it. Only the update pass's own
/// element test keeps the refused ray out of those voxels.
#[test]
fn an_excluded_ray_is_refused_again_in_the_update_pass() {
    use auga_core::RaySegment;

    let mask = entity_mask(HullPolicyParams::SUPPRESS);
    let volume = mask.bounding_volume().expect("the mask has volumes");
    // A lane on exact voxel centres, so the band's tube test is not
    // decided at its boundary.
    let (lane_y, lane_z) = (0.425_f32, 0.925_f32);

    let refused = RaySegment::new([-1.0, lane_y, lane_z], [0.10, lane_y, lane_z]).expect("finite");
    let admitted =
        RaySegment::new([-1.5, lane_y, lane_z], [-0.20, lane_y, lane_z]).expect("finite");
    assert!(
        mask.occupied(refused.end(), ts(ENTITY_MS)),
        "the refused ray must terminate inside the volume: {:?}",
        refused.end()
    );
    assert!(
        !mask.occupied(admitted.end(), ts(ENTITY_MS)),
        "the admitted ray must terminate outside it: {:?} vs x_min {}",
        admitted.end(),
        volume.min()[0]
    );
    // The refused ray's band (its last truncation distance) starts at
    // x = -0.10, which is beyond the volume's x face: those voxels are
    // outside the per-voxel gate's reach.
    let band_start = f64::from(refused.end()[0]) - TRUNC_M;
    let outside_by = f64::from(volume.min()[0]) - band_start;
    assert!(
        outside_by > 0.05,
        "the refused ray's band must reach {outside_by:.4} m beyond the volume, \
         or this measures the voxel gate instead"
    );

    let run = |segments: Vec<RaySegment>, m: &HullMask| {
        let mut map = new_map();
        let mut integrator = new_integrator();
        let obs = rays_obs(4, ts(ENTITY_MS), segments);
        let stats = integrator
            .integrate_masked(&mut map, &obs, m)
            .expect("integrates");
        (map.state_hash().to_hex(), stats)
    };

    let (h_both_masked, stats_masked) = run(vec![admitted, refused], &mask);
    let (h_admitted, _) = run(vec![admitted], &HullMask::empty());
    let (h_both_open, _) = run(vec![admitted, refused], &HullMask::empty());

    assert_eq!(stats_masked.excluded_elements, 1, "exactly one ray refused");
    assert_eq!(
        h_both_masked, h_admitted,
        "the masked two-ray map must equal the one-ray map exactly"
    );
    assert_ne!(
        h_both_open, h_admitted,
        "…and the unmasked two-ray map must not, or the refused ray wrote \
         nothing anywhere and this test is vacuous"
    );

    println!(
        "ray update-pass element test: refused ray's band starts {outside_by:.4} m beyond \
         the volume's x face ({:.4} m); masked two-ray hash {} == one-ray hash {}, \
         unmasked two-ray hash {} differs",
        volume.min()[0],
        &h_both_masked[..16],
        &h_admitted[..16],
        &h_both_open[..16],
    );
}

/// **Rule 2, on its own path.** An element the mask *admits* — its measured
/// location is outside every active volume — can still reach voxels that
/// are inside one, because a surface sample influences everything within a
/// truncation distance. Those voxels are masked by the per-voxel weight
/// rule, and nothing else in this file reaches that rule: in the exclusion comparison
/// every entity element is refused before a candidate block exists.
///
/// Three suppression strengths over one admitted point, and three distinct
/// map-state hashes: `NO_ATTENUATION` (nothing masked), a half factor
/// (weights halved inside the volume — so the rule is a *factor*, not a
/// switch), and `SUPPRESS` (those voxels skipped entirely). The masked run
/// writes no voxel whose centre is inside the volume; the open run does.
#[test]
fn an_admitted_element_is_still_masked_where_it_reaches_into_the_volume() {
    use auga_core::map::{VOXELS_PER_BLOCK, VoxelIndex, voxel_center};

    let mask = entity_mask(HullPolicyParams::SUPPRESS);
    let volume = mask.bounding_volume().expect("the mask has volumes");
    let plane = entity_top();
    let (p, n) = plane.surface_point_and_normal(1.10, 0.40);
    #[allow(clippy::cast_possible_truncation)]
    let point = [p[0] as f32, p[1] as f32, p[2] as f32];
    #[allow(clippy::cast_possible_truncation)]
    let normal = [n[0] as f32, n[1] as f32, n[2] as f32];

    assert!(
        !mask.occupied(point, ts(ENTITY_MS)),
        "the element must be ADMITTED, or this measures rule 1 again"
    );
    let reach_into = f64::from(volume.max()[0]) - (f64::from(point[0]) - TRUNC_M);
    assert!(
        reach_into > 0.05,
        "its influence ball must reach {reach_into:.4} m into the volume"
    );

    let obs = points_obs(2, ts(ENTITY_MS), vec![point], vec![normal]);
    let run = |occupied_q16: Option<u32>, w_provider: u16| {
        let mut map = new_map();
        let mut integrator = CpuIntegrator::new(IntegratorParams {
            w_max: 64,
            w_provider,
        })
        .expect("valid params");
        let m = occupied_q16.map_or_else(HullMask::empty, entity_mask);
        let stats = integrator
            .integrate_masked(&mut map, &obs, &m)
            .expect("integrates");
        (map, stats)
    };

    let (open, open_stats) = run(None, 4);
    let (half, half_stats) = run(Some(auga_fusion::response::RESP_ONE / 2), 4);
    let (suppressed, suppressed_stats) = run(Some(HullPolicyParams::SUPPRESS), 4);

    assert_eq!(open_stats.excluded_elements, 0);
    assert_eq!(half_stats.excluded_elements, 0);
    assert_eq!(suppressed_stats.excluded_elements, 0);
    assert_eq!(
        open_stats.suppressed_voxels, 0,
        "no mask: nothing may be suppressed"
    );
    assert_eq!(
        half_stats.suppressed_voxels, 0,
        "a non-zero factor attenuates; it does not skip"
    );
    assert!(
        suppressed_stats.suppressed_voxels > 0,
        "SUPPRESS must skip voxels inside the volume: {suppressed_stats:?}"
    );

    let h_open = open.state_hash().to_hex();
    let h_half = half.state_hash().to_hex();
    let h_suppressed = suppressed.state_hash().to_hex();
    assert_ne!(
        h_open, h_half,
        "a half factor must change the map — the rule is a factor, not a switch"
    );
    assert_ne!(
        h_half, h_suppressed,
        "…and full suppression must differ again"
    );
    assert_ne!(h_open, h_suppressed);
    assert!(
        open_stats.fused_updates > suppressed_stats.fused_updates
            && suppressed_stats.fused_updates > 0,
        "suppression must remove some updates and keep the rest: {} vs {}",
        open_stats.fused_updates,
        suppressed_stats.fused_updates
    );

    // Spatial exactness: count observed voxels whose centre is inside the
    // volume, in each map.
    let inside_count = |map: &Map| {
        let mut n = 0_u64;
        for (id, _, block) in map.iter_sorted() {
            for linear in 0..VOXELS_PER_BLOCK {
                let Some(vi) = VoxelIndex::from_linear(linear) else {
                    continue;
                };
                if block.voxel(vi).weight != 0
                    && mask.occupied(voxel_center(id, vi, VOXEL_SIZE), ts(ENTITY_MS))
                {
                    n += 1;
                }
            }
        }
        n
    };
    let open_inside = inside_count(&open);
    let suppressed_inside = inside_count(&suppressed);
    assert!(
        open_inside > 0,
        "the open run must write voxels inside the volume, or there is \
         nothing for rule 2 to mask"
    );
    assert_eq!(
        suppressed_inside, 0,
        "the suppressed run must write none: {suppressed_inside} remain"
    );

    println!(
        "rule 2: one ADMITTED point reaching {reach_into:.4} m into the volume; \
         NO-MASK {} updates ({open_inside} voxels inside the volume, hash {}), \
         half factor hash {}, SUPPRESS {} updates ({suppressed_inside} inside, \
         {} voxels skipped, hash {})",
        open_stats.fused_updates,
        &h_open[..16],
        &h_half[..16],
        suppressed_stats.fused_updates,
        suppressed_stats.suppressed_voxels,
        &h_suppressed[..16],
    );
}

/// The gate on the **`DepthMap`** path, where the element's measured
/// location has to be reconstructed rather than read: the pixel-centre ray
/// at the measured range, through the evidence's own view pose.
///
/// The camera sees far more than the entity, so the refusal is **partial** —
/// which is what makes it a discriminating measurement rather than an
/// on/off switch. The expected refusal count is computed here by an
/// independent back-projection (the same closed form `auga_bench`'s
/// `depth_map` uses to *render* the pixel, run backwards) and compared with
/// the integrator's own counter, so the half-pixel convention is checked and
/// not assumed.
#[test]
fn the_gate_refuses_exactly_the_depth_pixels_that_landed_on_the_entity() {
    let plane = entity_top();
    let ctx = truth_ctx(6, ts(ENTITY_MS));
    let intrinsics = auga_core::Intrinsics::new(
        32,
        32,
        PositiveFinite::new(20.0).unwrap(),
        PositiveFinite::new(20.0).unwrap(),
        16.0,
        16.0,
    )
    .expect("valid intrinsics");
    let view = Pose::<auga_core::Sensor, World>::from_parts(
        auga_core::SourceId::new(1),
        (),
        [0.5, 0.4, 2.0],
        Rotation::from_axis_angle([1.0, 0.0, 0.0], core::f64::consts::PI).expect("unit axis"),
    )
    .expect("finite pose");
    let obs = depth_map(&plane, &ctx, &intrinsics, &view, 10.0).expect("depth map");

    let GeometryEvidence::DepthMap { depth, .. } = &obs.evidence else {
        panic!("depth_map emits DepthMap evidence");
    };
    let mask = entity_mask(HullPolicyParams::SUPPRESS);

    // Independent oracle: back-project every valid pixel centre and ask the
    // mask directly.
    let pixels = depth.as_slice();
    let (mut expected_refusals, mut valid) = (0_usize, 0_usize);
    let mut admitted_pixels = vec![false; pixels.len()];
    for v in 0..32_usize {
        for u in 0..32_usize {
            let idx = v * 32 + u;
            if obs.validity.get(idx) != Some(true) {
                continue;
            }
            valid += 1;
            let d = f64::from(pixels[idx]);
            let p = view.transform_point([
                (u as f64 + 0.5 - 16.0) / 20.0 * d,
                (v as f64 + 0.5 - 16.0) / 20.0 * d,
                d,
            ]);
            #[allow(clippy::cast_possible_truncation)]
            if mask.occupied([p[0] as f32, p[1] as f32, p[2] as f32], ts(ENTITY_MS)) {
                expected_refusals += 1;
            } else {
                admitted_pixels[idx] = true;
            }
        }
    }
    assert!(
        expected_refusals > 0 && expected_refusals < valid,
        "the refusal must be PARTIAL to discriminate: {expected_refusals} of {valid}"
    );

    let mut masked = new_map();
    let mut integrator = new_integrator();
    let stats = integrator
        .integrate_masked(&mut masked, &obs, &mask)
        .expect("integrates");
    assert_eq!(
        stats.excluded_elements, expected_refusals,
        "the integrator's refusals must match the independent back-projection"
    );
    assert!(
        stats.fused_updates > 0,
        "the admitted pixels must still fuse"
    );

    // Update-phase state proof: keep only pixels whose measured hit is
    // admitted, then integrate that observation under the same mask. The
    // mark phase is identical, while the reference cannot update from a
    // refused pixel even if an admitted neighbour marked its block. This
    // also checks that refused pixels do not leave depth state outside the
    // exclusion volume through their truncation slabs.
    let mut admitted_only = obs.clone();
    admitted_only.validity = ValidityMask::from_bools(&admitted_pixels);
    let mut reference = new_map();
    let mut integrator = new_integrator();
    integrator
        .integrate_masked(&mut reference, &admitted_only, &mask)
        .expect("admitted-pixel reference integrates");
    assert_eq!(
        masked.state_hash(),
        reference.state_hash(),
        "masked depth state must equal the same map with refused pixels removed, \
         including voxels outside the volume in blocks marked by admitted pixels"
    );

    // The column through the entity's centre: entity terrain with the mask
    // off, nothing at all with it on.
    let centre = DemColumn::new(10, 8);
    let mut open = new_map();
    let mut integrator = new_integrator();
    integrator
        .integrate_masked(&mut open, &obs, &HullMask::empty())
        .expect("integrates");

    let (_, patch_open) = dem_of(&open, ts(ENTITY_MS));
    let (_, patch_masked) = dem_of(&masked, ts(ENTITY_MS));
    let (cx, cy) = column_centre(centre);
    let open_cell = patch_open.get(centre).expect("covered");
    let estimate = open_cell.estimate().unwrap_or_else(|| {
        panic!("with the mask off the centre column must be measured: {open_cell:?}")
    });
    let err = (f64::from(estimate.height) - plane.dem_height(cx, cy)).abs();
    assert!(
        err < 2e-3,
        "…and must report the entity's own surface: error {err:.6} m"
    );
    assert_eq!(
        patch_masked.get(centre),
        Some(&DemCell::Unobserved {
            reason: UnobservedReason::NeverObserved
        }),
        "with the mask on the centre column must be Unobserved, not a plausible height"
    );

    println!(
        "depth path: {valid} valid pixels, {} refused (independent back-projection \
         predicted {expected_refusals}), {} updates fused from the admitted remainder; \
         centre column {centre:?} reports the entity to {err:.6} m with the mask off and \
         Unobserved/NeverObserved with it on",
        stats.excluded_elements, stats.fused_updates,
    );
}

// The mocap-only fixture: never-measured terrain stays Unobserved

/// A **mocap-only** run: the tracked body is present, its hull sweeps the
/// region, a sensor even returns surface samples there — and every one of
/// them is the entity's, so the terrain under it was **never measured**.
///
/// The dirty set is not chosen by hand: it is exactly the set of blocks the
/// **same** observation allocated in the exclusion-disabled control, so the
/// columns asked about are precisely the ones the entity would have
/// created.
#[test]
fn a_mocap_only_run_leaves_never_measured_terrain_unobserved() {
    // Control: the same evidence with no policy, to learn which blocks the
    // entity would have created — and to prove those columns are not
    // vacuously unobservable.
    let mut control = new_map();
    let mut integrator = new_integrator();
    integrator
        .integrate_masked(&mut control, &entity_obs(), &HullMask::empty())
        .expect("integrates");
    let footprint: Vec<BlockId> = control.iter_sorted().map(|(id, _, _)| id).collect();
    assert!(
        !footprint.is_empty(),
        "the control must allocate blocks, or the dirty set is empty"
    );

    let mut view = DemView::new(
        DemViewParams {
            stale_after: Duration::from_secs(60),
            sigma: DemSigmaInputs::new(0.0, 0.0, 0.0).expect("stated zeros"),
        },
        ts(ENTITY_MS),
    )
    .expect("valid view params");
    let control_patch = view.update(&control, &DirtySet::from_blocks(footprint.clone()));
    let control_observed = control_patch
        .cells()
        .iter()
        .filter(|(_, c)| matches!(c, DemCell::Observed { .. }))
        .count();
    assert!(
        control_observed > 0,
        "the control must report Observed cells over this footprint, or \
         `Unobserved` below is a property of the dirty set, not of the gate"
    );

    // The mocap-only run: same evidence, same footprint, exclusion enabled.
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
    assert_eq!(stats.excluded_elements, element_count(&entity_obs()));
    assert_eq!(map.len(), 0, "no block may be allocated");
    assert_eq!(
        map.state_hash().to_hex(),
        empty_reference,
        "the map must be byte-identical to a map that received nothing"
    );

    let mut view = DemView::new(
        DemViewParams {
            stale_after: Duration::from_secs(60),
            sigma: DemSigmaInputs::new(0.0, 0.0, 0.0).expect("stated zeros"),
        },
        ts(ENTITY_MS),
    )
    .expect("valid view params");
    let patch = view.update(&map, &DirtySet::from_blocks(footprint.clone()));
    assert!(!patch.is_empty(), "the patch must cover the asked columns");
    for (column, cell) in patch.cells() {
        assert_eq!(
            *cell,
            DemCell::Unobserved {
                reason: UnobservedReason::NeverObserved
            },
            "column {column:?} of never-measured terrain must be Unobserved/NeverObserved"
        );
        assert!(cell.estimate().is_none(), "and carry no estimate");
        assert!(cell.age().is_none(), "and no age");
    }

    println!(
        "mocap-only: {} elements offered, {} refused, 0 blocks allocated, map-state hash \
         equal to an untouched map; {} columns over {} entity-footprint blocks are all \
         Unobserved/NeverObserved (the same columns hold {control_observed} Observed cells \
         in the exclusion-disabled control)",
        element_count(&entity_obs()),
        stats.excluded_elements,
        patch.len(),
        footprint.len(),
    );
}

// Neither exclusion nor free-space evidence becomes a zero crossing

/// Two claims, measured together on one fixture:
///
/// 1. **Exclusion writes nothing.** A run whose every element is refused
///    leaves the map byte-identical to an untouched one — an excluded
///    region receives no update, which is not the same as receiving a
///    positive one.
/// 2. **Free-space evidence cannot become an occupied zero crossing.**
///    The same rays with exclusion disabled *do* fuse, and every voxel they
///    write is on the free side (`sdf >= 0`), so no column reports a
///    surface: `Unobserved { NoCrossing }` throughout.
///
/// Non-vacuity for claim 2: the identical geometry delivered as
/// `OrientedSurfacePoints` **does** produce `Observed` columns there
/// ([`the_entity_enters_the_static_map_with_exclusion_disabled`]), so the
/// absence of a crossing is a property of the evidence kind, not of the
/// scene.
#[test]
fn neither_exclusion_nor_free_space_evidence_creates_a_zero_crossing() {
    let plane = entity_top();
    let ctx = truth_ctx(4, ts(ENTITY_MS));
    let region = SampleRegion::new(ENTITY_X.0, ENTITY_X.1, ENTITY_Y.0, ENTITY_Y.1)
        .expect("valid sample region");
    let rays = free_space_rays(&plane, &ctx, [0.5, 0.4, 2.0], &region, 200, 0x5115).expect("rays");
    let n_rays = element_count(&rays);
    assert!(n_rays > 0, "the fixture must emit rays");

    // 1 · Exclusion refuses every ray: the map is untouched.
    let empty_reference = new_map().state_hash().to_hex();
    let mut excluded = new_map();
    let mut integrator = new_integrator();
    let stats = integrator
        .integrate_masked(
            &mut excluded,
            &rays,
            &entity_mask(HullPolicyParams::SUPPRESS),
        )
        .expect("integrates");
    assert_eq!(
        stats.excluded_elements, n_rays,
        "every ray ends on the entity, so every ray must be refused"
    );
    assert_eq!(excluded.state_hash().to_hex(), empty_reference);
    assert_eq!(excluded.len(), 0);

    // 2 · The same rays with no mask: they fuse, and only toward free.
    let mut carved = new_map();
    let mut integrator = new_integrator();
    let open = integrator
        .integrate_masked(&mut carved, &rays, &HullMask::empty())
        .expect("integrates");
    assert!(
        open.fused_updates > 0,
        "the rays must fuse without a mask, or claim 2 is vacuous"
    );

    let (mut observed, mut min_sdf, mut negatives, mut zeroes) = (0_u64, i16::MAX, 0_u64, 0_u64);
    for (_, _, block) in carved.iter_sorted() {
        for (sdf, weight) in block.sdf().iter().zip(block.weight().iter()) {
            if *weight == 0 {
                continue;
            }
            observed += 1;
            min_sdf = min_sdf.min(*sdf);
            if *sdf < 0 {
                negatives += 1;
            }
            if *sdf == 0 {
                zeroes += 1;
            }
        }
    }
    assert!(observed > 0, "the carve must observe voxels");
    assert_eq!(
        negatives, 0,
        "no voxel these rays wrote may be on the occupied side \
         (min stored sdf {min_sdf} over {observed} observed voxels)"
    );

    let (_, patch) = dem_of(&carved, ts(ENTITY_MS));
    let mut no_crossing = 0_u64;
    for (column, cell) in patch.cells() {
        assert!(
            cell.estimate().is_none(),
            "column {column:?} must have no surface estimate from free-space evidence \
             alone, got {cell:?}"
        );
        if matches!(
            cell,
            DemCell::Unobserved {
                reason: UnobservedReason::NoCrossing
            }
        ) {
            no_crossing += 1;
        }
    }
    assert!(
        no_crossing > 0,
        "some column must be NoCrossing rather than NeverObserved, or the rays \
         observed nothing in any scanned column"
    );

    println!(
        "free space: {n_rays} rays; excluded run refused all {n_rays} and left the map \
         byte-identical to an untouched one; open run fused {} updates over {observed} \
         observed voxels with min stored sdf {min_sdf} ({negatives} negative, {zeroes} \
         exactly zero) and {no_crossing} NoCrossing columns, 0 surface estimates",
        open.fused_updates,
    );
}

// Cell-state honesty: Observed | Stale | Unobserved, and age-driven σ

/// The three-way transition on one column, and the age term's exact
/// arithmetic.
///
/// The same stored column is `Observed` inside the caller's staleness
/// threshold and `Stale` outside it — never promoted back — while a column
/// in a dirtied footprint the map has no data for is
/// `Unobserved { NeverObserved }`. σ grows with age by exactly the plumbed
/// rate, in quadrature: `σ(age)² − σ(0)² = (rate·age)²`.
#[test]
fn cell_states_transition_and_sigma_inflates_with_age() {
    const AGE_RATE_M_PER_S: f64 = 0.004;
    let arm = run_arm(&entity_mask(HullPolicyParams::SUPPRESS));

    let stale_after = Duration::from_secs(2);
    let mut fresh = DemView::new(
        DemViewParams {
            stale_after,
            sigma: DemSigmaInputs::new(0.0, 0.0, 0.0).expect("stated zeros"),
        },
        ts(TERRAIN_MS),
    )
    .expect("valid view params");
    let mut aging = DemView::new(
        DemViewParams {
            stale_after,
            sigma: DemSigmaInputs::new(0.0, 0.0, AGE_RATE_M_PER_S).expect("stated rate"),
        },
        ts(TERRAIN_MS),
    )
    .expect("valid view params");

    // A dirty set that includes one footprint the map has no block for:
    // the honest `NeverObserved` arm, in the same patch as the measured
    // ones rather than in a separate fixture.
    let mut blocks: Vec<BlockId> = arm.map.iter_sorted().map(|(id, _, _)| id).collect();
    let never = BlockId::new(64, 64, 0);
    assert!(
        arm.map.block(never).is_none(),
        "the never-observed footprint must genuinely be absent"
    );
    blocks.push(never);
    let dirty = DirtySet::from_blocks(blocks);

    let patch0 = fresh.update(&arm.map, &dirty);
    let aged0 = aging.update(&arm.map, &dirty);

    // Pick one measured column in the control rectangle to follow.
    let probe = patch0
        .cells()
        .iter()
        .find(|(c, cell)| in_rect(*c, CONTROL_X, CONTROL_Y) && cell.estimate().is_some())
        .map(|(c, _)| *c)
        .expect("a measured control column exists");

    let observed = patch0.get(probe).expect("in patch");
    let DemCell::Observed { estimate, age } = observed else {
        panic!("a column at the evidence's own instant must be Observed, got {observed:?}");
    };
    assert_eq!(*age, Duration::ZERO, "age at the evidence instant is zero");
    let sigma0 = estimate.sigma.get();
    let height0 = estimate.height;
    assert!(sigma0 > 0.0 && sigma0.is_finite());

    // Advance past the threshold: same estimate, Stale, σ inflated by the
    // age term and by nothing else.
    let age_s = 5.0_f64;
    let later = ts(TERRAIN_MS + age_s * 1e3);
    fresh.set_now(later);
    aging.set_now(later);
    let scanned_before = fresh.columns_scanned();
    let stale_cell = fresh.cell(probe).expect("stored");
    assert_eq!(
        fresh.columns_scanned(),
        scanned_before,
        "re-classification must not rescan"
    );
    let DemCell::Stale { estimate, age } = stale_cell else {
        panic!("past the threshold the cell must be Stale, got {stale_cell:?}");
    };
    assert!(
        age > stale_after,
        "the Stale arm must be past the threshold: {age:?} vs {stale_after:?}"
    );
    assert_eq!(
        estimate.height, height0,
        "Stale keeps the last honest estimate, it does not re-measure"
    );
    assert!(
        estimate.sigma.get() > 0.0 && estimate.sigma.get().is_finite(),
        "a Stale estimate still carries a finite positive σ"
    );

    // The plumbed age rate, exactly: σ(age)² − σ(0)² = (rate · age)².
    let aged_probe = aged0.get(probe).expect("same column in the aged view");
    let sigma_a0 = f64::from(aged_probe.estimate().expect("measured").sigma.get());
    let aged_later = aging.cell(probe).expect("stored");
    let sigma_a1 = f64::from(aged_later.estimate().expect("measured").sigma.get());
    let expected = AGE_RATE_M_PER_S * age_s;
    let measured = (sigma_a1 * sigma_a1 - sigma_a0 * sigma_a0).max(0.0).sqrt();
    assert!(
        (measured - expected).abs() < 1e-6,
        "age-driven σ inflation must be exactly rate·age in quadrature: \
         expected {expected:.9} m, measured {measured:.9} m"
    );
    assert!(
        sigma_a1 > sigma_a0,
        "…and must actually grow: {sigma_a0:.9} -> {sigma_a1:.9}"
    );
    // Non-vacuity of the rate input: with rate 0 the same age changes σ by
    // nothing at all, so the growth above is the term and not the clock.
    assert!(
        (f64::from(
            fresh
                .cell(probe)
                .expect("stored")
                .estimate()
                .expect("measured")
                .sigma
                .get()
        ) - f64::from(sigma0))
        .abs()
            < 1e-12,
        "a stated zero age rate must leave σ unchanged as the cell ages"
    );

    // The Unobserved arm, in the same patch.
    let never_column = DemColumn::new(64 * 8, 64 * 8);
    let never_cell = patch0.get(never_column).expect("footprint was dirtied");
    assert_eq!(
        *never_cell,
        DemCell::Unobserved {
            reason: UnobservedReason::NeverObserved
        }
    );

    println!(
        "cell states: column {probe:?} Observed at age 0 (σ {sigma0:.9} m, h {height0:.6} m) \
         -> Stale at age {age:?} with the same height; plumbed age rate \
         {AGE_RATE_M_PER_S} m/s over {age_s} s inflates σ by {measured:.9} m \
         (expected {expected:.9} m); the never-allocated footprint reports \
         Unobserved/NeverObserved"
    );
}

/// The sweep asserts its own non-vacuity: it must see all three variants,
/// or it proves nothing about the ones it never met.
#[test]
fn no_cell_ever_carries_data_its_variant_may_not_carry() {
    let mut patches = Vec::new();

    for mask in [
        HullMask::empty(),
        entity_mask(HullPolicyParams::SUPPRESS),
        entity_mask(HullPolicyParams::NO_ATTENUATION),
    ] {
        let arm = run_arm(&mask);
        let mut blocks: Vec<BlockId> = arm.map.iter_sorted().map(|(id, _, _)| id).collect();
        blocks.push(BlockId::new(64, 64, 0)); // a never-observed footprint
        let mut view = DemView::new(
            DemViewParams {
                stale_after: Duration::from_millis(1),
                sigma: DemSigmaInputs::new(0.001, 0.002, 0.004).expect("stated inputs"),
            },
            ts(ENTITY_MS),
        )
        .expect("valid view params");
        patches.push(view.update(&arm.map, &DirtySet::from_blocks(blocks.clone())));
        view.set_now(ts(60_000.0)); // far past the 1 ms threshold: Stale
        patches.push(view.snapshot());
    }

    let (mut n_observed, mut n_stale, mut n_unobserved) = (0_u64, 0_u64, 0_u64);
    for patch in &patches {
        for (column, cell) in patch.cells() {
            match cell {
                DemCell::Observed { estimate, .. } | DemCell::Stale { estimate, .. } => {
                    if matches!(cell, DemCell::Observed { .. }) {
                        n_observed += 1;
                    } else {
                        n_stale += 1;
                    }
                    let sigma = estimate.sigma.get();
                    assert!(
                        sigma.is_finite() && sigma > 0.0,
                        "measured column {column:?} has σ {sigma}, which is not finite \
                         and positive"
                    );
                    assert!(
                        estimate.sources.bits() != 0,
                        "measured column {column:?} has an empty source mask"
                    );
                    assert!(
                        estimate.height.is_finite(),
                        "measured column {column:?} has a non-finite height"
                    );
                }
                DemCell::Unobserved { reason } => {
                    n_unobserved += 1;
                    // The type carries no height/σ/source field at all; these
                    // are the only two readers that exist, and both refuse.
                    assert!(cell.estimate().is_none(), "column {column:?}: {reason:?}");
                    assert!(cell.age().is_none(), "column {column:?}: {reason:?}");
                }
            }
        }
    }

    assert!(
        n_observed > 0 && n_stale > 0 && n_unobserved > 0,
        "the sweep must meet all three variants to say anything: \
         Observed {n_observed}, Stale {n_stale}, Unobserved {n_unobserved}"
    );
    println!(
        "Sweep over {} patches: {n_observed} Observed, {n_stale} Stale, \
         {n_unobserved} Unobserved — every measured cell has finite positive σ and a \
         non-empty source mask; every Unobserved cell yields no estimate and no age",
        patches.len(),
    );
}

// Determinism

/// The whole masked pipeline is a pure function of its inputs: two runs
/// agree on the map-state hash and on every DEM cell, and the hash is
/// pinned to a literal so a silent change is a failing test rather than a
/// diff nobody reads.
#[test]
fn the_masked_pipeline_is_deterministic_and_pinned() {
    /// Map-state hash after terrain + excluded entity, `SUPPRESS`.
    const PINNED: &str = "2655a80ce5df933b146bdd226be17ecf22e6ef6640f2cd2b5dc0cb72ffe85ac0";

    let a = run_arm(&entity_mask(HullPolicyParams::SUPPRESS));
    let b = run_arm(&entity_mask(HullPolicyParams::SUPPRESS));
    assert_eq!(a.hash_after_entity, b.hash_after_entity);
    assert_eq!(a.entity_stats, b.entity_stats);
    assert_eq!(a.terrain_stats, b.terrain_stats);

    let (_, pa) = dem_of(&a.map, ts(ENTITY_MS));
    let (_, pb) = dem_of(&b.map, ts(ENTITY_MS));
    assert_eq!(pa, pb, "the DEM patch must be reproducible cell for cell");

    assert_eq!(
        a.hash_after_entity, PINNED,
        "the pinned map-state hash moved; if the change is intended, this \
         literal is the record of it"
    );
    println!(
        "determinism: map-state hash {} reproduced across runs over {} DEM cells",
        a.hash_after_entity,
        pa.len(),
    );
}

// What the passing comparison does NOT establish — reported coverage losses

fn rover_parts() -> Vec<HullPart> {
    vec![
        HullPart::new(
            "mast",
            Primitive::Sphere(SphereShape::new(0.03).unwrap()),
            [0.0, 0.0, 0.20],
            Rotation::identity(),
            GeometryProvenance::Assumed,
        )
        .unwrap(),
        HullPart::new(
            "chassis",
            Primitive::Box(BoxShape::new([0.45, 0.30, 0.12]).unwrap()),
            [0.0, 0.0, 0.0],
            Rotation::identity(),
            GeometryProvenance::PublishedSpec,
        )
        .unwrap(),
        HullPart::new(
            "wheel",
            Primitive::Cylinder(CylinderShape::new(0.09, 0.05).unwrap()),
            [0.15, 0.15, -0.06],
            Rotation::from_axis_angle([1.0, 0.0, 0.0], core::f64::consts::FRAC_PI_2).unwrap(),
            GeometryProvenance::Assumed,
        )
        .unwrap(),
    ]
}

const ROVER: BodyId = BodyId::new(7);
/// The excursion the falsified-bracket fixture makes inside one sub-step:
/// 5 m across a 10 ms bracket is 500 m/s against a declared 5 m/s.
const EXCURSION_M: f64 = 5.0;

fn rover_hull() -> Hull {
    Hull::new(
        ROVER,
        "rover",
        rover_parts(),
        InflationPolicy::new(0.02, 0.05, 3.0).unwrap(),
    )
    .unwrap()
}

fn rover_truth_hull() -> Hull {
    Hull::new(
        ROVER,
        "rover-truth",
        rover_parts(),
        InflationPolicy::new(0.0, 0.0, 1.0).unwrap(),
    )
    .unwrap()
}

fn ingest_rover(poses: &mut PoseBuffer, ms: f64, x: f64) {
    poses
        .ingest(RigidBodySample {
            body: ROVER,
            stamp: ts(ms),
            pose: Pose::<Body, World>::from_parts(ROVER, (), [x, 0.0, 0.30], Rotation::identity())
                .expect("finite pose"),
            mean_marker_error: MEAN_MARKER_ERROR_M,
        })
        .expect("valid pose sample");
}

fn render_union(mask: &HullMask, poses: &PoseBuffer) -> ([f64; 3], [f64; 3]) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for r in mask.renders() {
        let (dlo, dhi) = rover_truth_hull()
            .place_at(poses, r.stamp)
            .unwrap()
            .bounds_f64();
        let d = r.total_dilation_m();
        for ax in 0..3 {
            lo[ax] = lo[ax].min(dlo[ax] - d);
            hi[ax] = hi[ax].max(dhi[ax] + d);
        }
    }
    (lo, hi)
}

/// Surface points on the top face of the rover's chassis at its **true**
/// pose at `t`, as an `OrientedSurfacePoints` observation: what a sensor
/// looking at the entity would hand the integrator.
fn entity_surface_obs(placed: &PlacedHull, stamp: Timestamp) -> GeometryObs {
    let (lo, hi) = placed.bounds_f64();
    let top = hi[2];
    let (mut xyz, mut normals) = (Vec::new(), Vec::new());
    for i in 0..=8_i32 {
        for j in 0..=8_i32 {
            let x = f64::from(i).mul_add((hi[0] - lo[0]) / 8.0, lo[0]);
            let y = f64::from(j).mul_add((hi[1] - lo[1]) / 8.0, lo[1]);
            #[allow(clippy::cast_possible_truncation)]
            xyz.push([x as f32, y as f32, top as f32]);
            normals.push([0.0, 0.0, 1.0]);
        }
    }
    points_obs(5, stamp, xyz, normals)
}

#[test]
fn a_falsified_bracket_is_reported_and_its_observation_suppressed() {
    let mut poses = envelope_buffer();
    for ms in [0.0, 20.0] {
        ingest_rover(&mut poses, ms, 0.0);
    }
    ingest_rover(&mut poses, 10.0, EXCURSION_M);

    // The seam answers the three sample instants and refuses the interior.
    for ms in [0.0, 10.0, 20.0] {
        let s = poses
            .at(ROVER, ts(ms))
            .unwrap_or_else(|e| panic!("sample instant {ms} ms must answer: {e:?}"));
        assert!(!s.interpolated, "{ms} ms must be an exact-sample hit");
    }
    for ms in [2.5, 5.0, 7.5, 12.5, 15.0, 17.5] {
        assert!(
            poses.at(ROVER, ts(ms)).is_err(),
            "interior instant {ms} ms must be refused, or the fixture is not \
             the case under test"
        );
    }

    let hulls = [rover_hull()];
    let params = HullPolicyParams::new(
        Duration::from_millis(20),
        64,
        GapPolicy::DropCoverage,
        HullPolicyParams::SUPPRESS,
    )
    .unwrap();
    let mut policy = MocapHull::new(&hulls, &poses, params);
    let mask = policy.plan(ts(0.0), ts(20.0));

    assert!(
        mask.exclusions().is_empty(),
        "no bound over a falsified interval"
    );
    assert_eq!(mask.renders().len(), 2, "two answered boundaries");
    let [window] = mask.uncovered() else {
        panic!("one reported window");
    };
    assert_eq!(window.body, ROVER);
    assert_eq!((window.from, window.until), (ts(0.0), ts(20.0)));
    assert_eq!(
        window.reason,
        auga_fusion::dynamics::UncoveredReason::Interval(auga_core::GapReason::Falsified)
    );

    let truth_at_10 = rover_truth_hull().place_at(&poses, ts(10.0)).unwrap();
    let (truth_lo, _) = truth_at_10.bounds_f64();
    let (_, union_hi) = render_union(&mask, &poses);
    let union_gap = truth_lo[0] - union_hi[0];
    let dilation = mask.renders()[0].total_dilation_m();
    // Renders still describe the answered boundaries. They make no claim
    // over the reported window. Retain their independently measured pins.
    assert!((union_gap - 3.9498).abs() < 1e-3, "{union_gap}");
    assert!((dilation - 0.149_201).abs() < 1e-5, "{dilation}");

    // The CPU suppresses the full observation over the reported window.
    let obs = entity_surface_obs(&truth_at_10, ts(10.0));
    let mut map = new_map();
    let before = map.state_hash();
    let mut integrator = new_integrator();
    let stats = integrator
        .integrate_masked(&mut map, &obs, &mask)
        .expect("integrates");
    assert_eq!(map.state_hash(), before, "suppression leaves map unchanged");
    assert_eq!(stats.suppressed_observations, 1);
    assert_eq!(stats.suppression_reason, Some(window.reason));

    // The conformant control: the identical hull, policy and gate on a
    // 2 m/s straight line refuses everything.
    let mut straight = envelope_buffer();
    for i in 0..3_i32 {
        let ms = 10.0 * f64::from(i);
        ingest_rover(&mut straight, ms, 2.0 * ms * 1e-3);
    }
    let mut control_policy = MocapHull::new(&hulls, &straight, params);
    let control_mask = control_policy.plan(ts(0.0), ts(20.0));
    let control_truth = rover_truth_hull().place_at(&straight, ts(10.0)).unwrap();
    let control_obs = entity_surface_obs(&control_truth, ts(10.0));
    let mut control_map = new_map();
    let mut integrator = new_integrator();
    let control_stats = integrator
        .integrate_masked(&mut control_map, &control_obs, &control_mask)
        .expect("integrates");
    assert_eq!(
        control_stats.excluded_elements,
        element_count(&control_obs),
        "on a conformant trajectory the same gate refuses every element"
    );
    assert_eq!(control_stats.fused_updates, 0);
}

/// **The gap residual, re-measured through the CPU masked integrator.** Over
/// a window the pose buffer will not answer, `GapPolicy::DropCoverage` emits
/// no volume and reports the loss through [`HullMask::uncovered`]. The
/// whole observation is suppressed over that reported interval.
#[test]
fn an_observation_inside_a_reported_gap_window_is_suppressed() {
    // A tracking **dropout**: two clusters 60 ms apart, wider than the
    // 20 ms `max_extrapolation`. That is documented cause 1 of
    // `PoseError::Gap` — not `Extrapolation`, which is a different refusal
    // with a different residual owner.
    let mut poses = envelope_buffer();
    for ms in [
        0.0, 10.0, 20.0, 30.0, 40.0, 100.0, 110.0, 120.0, 130.0, 140.0,
    ] {
        ingest_rover(&mut poses, ms, 0.0);
    }
    assert_eq!(
        poses.max_extrapolation(),
        Duration::from_millis(20),
        "the fixture's dropout must be wider than this"
    );
    for ms in [50.0, 60.0, 70.0] {
        assert_eq!(
            poses.at(ROVER, ts(ms)).unwrap_err(),
            PoseError::Gap,
            "the window must be refused with Gap at {ms} ms"
        );
    }
    // Non-vacuity: the surrounding stretches DO answer, so this is a
    // dropout rather than an empty buffer.
    assert!(poses.at(ROVER, ts(35.0)).is_ok());
    assert!(poses.at(ROVER, ts(105.0)).is_ok());

    let hulls = [rover_hull()];
    let params = HullPolicyParams::new(
        Duration::from_millis(10),
        64,
        GapPolicy::DropCoverage,
        HullPolicyParams::SUPPRESS,
    )
    .unwrap();
    let mut policy = MocapHull::new(&hulls, &poses, params);
    let mask = policy.plan(ts(50.0), ts(70.0));

    assert!(
        mask.exclusions().is_empty(),
        "no volume may be emitted over a refused window"
    );
    assert!(!mask.uncovered().is_empty(), "the loss must be reported");
    assert_eq!(
        mask.uncovered()
            .iter()
            .map(|window| (window.from, window.until))
            .collect::<Vec<_>>(),
        [(ts(50.0), ts(60.0)), (ts(60.0), ts(70.0))],
        "10 ms substeps over the 40–100 ms tracking dropout emit these two windows"
    );

    // The entity is still where it was; the gate admits its returns.
    let placed = rover_truth_hull()
        .place_with(&PoseSample {
            pose: Pose::<Body, World>::from_parts(
                ROVER,
                (),
                [0.0, 0.0, 0.30],
                Rotation::identity(),
            )
            .expect("finite pose"),
            sigma_t: PositiveFinite::new(1e-9).unwrap(),
            sigma_r: PositiveFinite::new(1e-9).unwrap(),
            interpolated: false,
        })
        .unwrap();
    let obs = entity_surface_obs(&placed, ts(60.0));
    let mut map = new_map();
    let before = map.state_hash();
    let mut integrator = new_integrator();
    let stats = integrator
        .integrate_masked(&mut map, &obs, &mask)
        .expect("integrates");

    assert_eq!(map.state_hash(), before, "suppression leaves map unchanged");
    assert_eq!(stats.suppressed_observations, 1);
    assert_eq!(
        stats.suppression_reason,
        Some(auga_fusion::dynamics::UncoveredReason::Interval(
            auga_core::GapReason::Dropout
        ))
    );

    // Whole-observation suppression applies before evidence dispatch, for
    // every supported evidence kind, including free-space carving.
    let ctx = truth_ctx(6, ts(60.0));
    let region = SampleRegion::new(ENTITY_X.0, ENTITY_X.1, ENTITY_Y.0, ENTITY_Y.1)
        .expect("valid sample region");
    let rays =
        free_space_rays(&entity_top(), &ctx, [0.5, 0.4, 2.0], &region, 32, 0x5115).expect("rays");
    let intrinsics = auga_core::Intrinsics::new(
        32,
        32,
        PositiveFinite::new(20.0).unwrap(),
        PositiveFinite::new(20.0).unwrap(),
        16.0,
        16.0,
    )
    .expect("valid intrinsics");
    let view = Pose::<auga_core::Sensor, World>::from_parts(
        auga_core::SourceId::new(6),
        (),
        [0.5, 0.4, 2.0],
        Rotation::from_axis_angle([1.0, 0.0, 0.0], core::f64::consts::PI).expect("unit axis"),
    )
    .expect("finite pose");
    let depth = depth_map(&entity_top(), &ctx, &intrinsics, &view, 10.0).expect("depth map");
    let evidence_templates = [obs.clone(), rays, depth];
    for evidence_obs in evidence_templates.iter().cloned() {
        let mut evidence_obs = evidence_obs;
        evidence_obs.stamp = ts(60.0);
        let mut unchanged = new_map();
        let hash = unchanged.state_hash();
        let evidence_stats = new_integrator()
            .integrate_masked(&mut unchanged, &evidence_obs, &mask)
            .expect("reported-window evidence suppressed");
        assert_eq!(unchanged.state_hash(), hash);
        assert_eq!(evidence_stats.suppressed_observations, 1);
        assert_eq!(
            evidence_stats.suppression_reason,
            Some(auga_fusion::dynamics::UncoveredReason::Interval(
                auga_core::GapReason::Dropout
            ))
        );
    }

    // The reported window is closed at both ends. Check every emitted
    // dropout interval's endpoints against a byte-identical empty map.
    for evidence_obs in &evidence_templates {
        for window in mask.uncovered() {
            for stamp in [window.from, window.until] {
                let mut endpoint_obs = evidence_obs.clone();
                endpoint_obs.stamp = stamp;
                let mut endpoint_map = new_map();
                let endpoint_before = endpoint_map.state_hash();
                let endpoint_stats = new_integrator()
                    .integrate_masked(&mut endpoint_map, &endpoint_obs, &mask)
                    .expect("endpoint observation suppressed");
                assert_eq!(endpoint_map.state_hash(), endpoint_before);
                assert_eq!(endpoint_stats.suppressed_observations, 1);
                assert_eq!(endpoint_stats.suppression_reason, Some(window.reason));
            }
        }
    }

    // Empty-mask calls preserve each evidence kind's exact map state and
    // statistics because `integrate` is the empty-mask entry point.
    for evidence_obs in &evidence_templates {
        let mut masked_empty_map = new_map();
        let mut integrate_map = new_map();
        let empty_stats = new_integrator()
            .integrate_masked(&mut masked_empty_map, evidence_obs, &HullMask::empty())
            .expect("empty-mask observation integrates");
        let integrate_stats = new_integrator()
            .integrate(&mut integrate_map, evidence_obs)
            .expect("integrate observation");
        assert_eq!(empty_stats, integrate_stats);
        assert_eq!(masked_empty_map.state_hash(), integrate_map.state_hash());
    }

    let outside_obs = entity_surface_obs(&placed, ts(80.0));
    let mut masked_outside = new_map();
    let mut open_reference = new_map();
    let outside_stats = new_integrator()
        .integrate_masked(&mut masked_outside, &outside_obs, &mask)
        .expect("outside observation integrates");
    new_integrator()
        .integrate(&mut open_reference, &outside_obs)
        .expect("open reference integrates");
    assert_eq!(outside_stats.suppressed_observations, 0);
    assert_eq!(outside_stats.suppression_reason, None);
    assert_eq!(masked_outside.state_hash(), open_reference.state_hash());

    // Two hulls produce two differently reasoned windows at the same time.
    // Policy order is hull declaration order; the CPU reports the first.
    let unknown_body = BodyId::new(8);
    let second_hull = Hull::new(
        unknown_body,
        "unknown-body",
        rover_parts(),
        InflationPolicy::new(0.02, 0.05, 3.0).unwrap(),
    )
    .unwrap();
    let ordered_hulls = [rover_hull(), second_hull];
    let mut ordered_policy = MocapHull::new(&ordered_hulls, &poses, params);
    let ordered_mask = ordered_policy.plan(ts(50.0), ts(60.0));
    assert_eq!(ordered_mask.uncovered().len(), 2);
    assert_eq!(
        ordered_mask.uncovered()[0].reason,
        auga_fusion::dynamics::UncoveredReason::Interval(auga_core::GapReason::Dropout)
    );
    assert_eq!(
        ordered_mask.uncovered()[1].reason,
        auga_fusion::dynamics::UncoveredReason::UnknownBody
    );
    let mut ordered_obs = obs.clone();
    ordered_obs.stamp = ts(55.0);
    let mut ordered_map = new_map();
    let ordered_stats = new_integrator()
        .integrate_masked(&mut ordered_map, &ordered_obs, &ordered_mask)
        .expect("ordered-window observation suppressed");
    assert_eq!(
        ordered_stats.suppression_reason,
        Some(ordered_mask.uncovered()[0].reason)
    );

    println!(
        "reported gap suppression: {} uncovered windows over [50, 70] ms \
         (reasons {:?}); observation suppressed with {:?}",
        mask.uncovered().len(),
        mask.uncovered()
            .iter()
            .map(|w| w.reason)
            .collect::<Vec<_>>(),
        stats.suppression_reason,
    );
}
