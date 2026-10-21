//! ROS sink tests use an in-process stalled queue and synthetic geometry.
//!
//! Run with `--nocapture` for the evidence lines.

#![cfg(feature = "ros")]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "tests may panic on violated preconditions"
)]

use auga_bench::analytic::{AnalyticScene, EvidenceCtx, InclinedPlane, SigmaModel};
use auga_core::map::{Map, MapParams};
use auga_core::{
    Buf, DerivedView, DirtySet, Duration, FrameInstance, FrameRef, GeometryEvidence, GeometryObs,
    ProductKind, ProviderId, Rate, Timestamp, ValidityMask,
};
use auga_fusion::cpu::{CpuIntegrator, IntegratorParams};
use auga_fusion::dem::{DemSigmaInputs, DemView, DemViewParams};
use auga_io::ros::msg::DIAGNOSTIC_WARN;
use auga_io::ros::{
    BoundedQueuePublisher, DemWindow, EmitOutcome, PublishError, RosMessage, RosPublisher, RosSink,
    grid_map, header, point_cloud2, sink_status,
};

const VOXEL_SIZE: f32 = 0.05;
const TRUNC_VOXELS: f32 = 4.0;
/// Number of integrator steps in the stall experiment.
const STEPS: usize = 12;
/// Session time between steps, milliseconds.
const STEP_MS: i64 = 100;

fn ts_ms(ms: i64) -> Timestamp {
    Timestamp::from_nanos(ms * 1_000_000)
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

fn terrain() -> InclinedPlane {
    InclinedPlane::new(0.05, 0.02, 0.30).expect("non-vacuous plane")
}

/// Step `k`'s evidence: a fresh 0.20 m strip of the plane, so every step
/// genuinely allocates and fuses rather than re-fusing the same voxels.
fn strip_obs(k: usize) -> GeometryObs {
    #[allow(clippy::cast_precision_loss)]
    let x0 = k as f64 * 0.20;
    let sigma = SigmaModel::truth().expect("constants valid");
    #[allow(clippy::cast_possible_truncation)]
    let ctx = EvidenceCtx {
        provider: ProviderId::new(1),
        stamp: ts_ms(k as i64 * STEP_MS),
        frame: sigma.frame_uncertainty().expect("diagonal covariance"),
        sigma,
    };
    let plane = terrain();
    let (mut xyz, mut normals) = (Vec::new(), Vec::new());
    for i in 0..=4 {
        for j in 0..=8 {
            let (px, py) = (f64::from(i) * 0.05 + x0, f64::from(j) * 0.05);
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

/// What one arm of the stall experiment produced.
struct Run {
    /// Cumulative `fused_updates` after each step.
    fused: Vec<u64>,
    /// Map-state hash after each step.
    hashes: Vec<String>,
    /// The sink's counters at the end.
    stats: auga_io::ros::SinkStats,
    /// `try_publish` calls the publisher saw.
    attempts: u64,
    /// Points published in the last step's cloud (evidence that the DEM
    /// really carried terrain while the sink was stalled).
    last_points: u32,
}

/// Runs the integrator → DEM → sink loop. `capacity` is the peer's queue
/// depth; `drain` says whether the peer is consuming. The two arms differ in
/// exactly those two arguments.
fn run_loop(capacity: usize, drain: bool) -> Run {
    let mut map = new_map();
    let mut integrator = new_integrator();
    let mut view = DemView::new(
        DemViewParams {
            stale_after: Duration::from_secs(60),
            sigma: DemSigmaInputs::new(0.0, 0.0, 0.0).expect("stated zeros"),
        },
        Timestamp::ORIGIN,
    )
    .expect("valid view params");
    // 1 kHz: every 100 ms step is due, so nothing here is decimated and the
    // drop count is the whole story.
    let mut sink = RosSink::new(
        "auga: dem sink",
        ProductKind::Dem,
        Rate::from_hz(1000.0).expect("positive"),
        BoundedQueuePublisher::new(capacity),
    );

    let (mut fused, mut hashes) = (Vec::new(), Vec::new());
    let mut total = 0_u64;
    let mut last_points = 0_u32;
    for k in 0..STEPS {
        #[allow(clippy::cast_possible_wrap)]
        let t = ts_ms(k as i64 * STEP_MS);
        let stats = integrator
            .integrate(&mut map, &strip_obs(k))
            .expect("integrates");
        total += stats.fused_updates;
        fused.push(total);
        hashes.push(map.state_hash().to_hex());

        view.set_now(t);
        let dirty = DirtySet::from_blocks(map.iter_sorted().map(|(id, _, _)| id).collect());
        let patch = view.update(&map, &dirty);
        let window = DemWindow::covering(patch.cells(), f64::from(VOXEL_SIZE))
            .expect("valid")
            .expect("non-empty patch");
        let h = || header(t, "map").expect("valid header");
        let message = RosMessage::GridMap(grid_map(&window, patch.cells(), h()).expect("encodes"));
        last_points = point_cloud2(&window, patch.cells(), h())
            .expect("encodes")
            .width;

        // The one call the integrator's thread makes into the sink.
        let outcome = sink.offer(&message, t);
        if drain {
            assert_eq!(outcome, EmitOutcome::Emitted, "step {k}");
            sink.publisher_mut().drain_all();
        }
    }

    Run {
        fused,
        hashes,
        stats: sink.stats(),
        attempts: sink.publisher().attempts(),
        last_points,
    }
}

#[test]
fn a_stalled_subscriber_never_stalls_fusion_and_the_drop_is_counted() {
    // Capacity 0, never drained: the harshest possible peer.
    let stalled = run_loop(0, false);
    // The control: a peer that consumes everything.
    let healthy = run_loop(STEPS, true);

    // --- the integrator made progress, step by step ---------------------
    assert_eq!(stalled.fused.len(), STEPS);
    for k in 1..STEPS {
        assert!(
            stalled.fused[k] > stalled.fused[k - 1],
            "fusion stopped at step {k}: {} -> {}",
            stalled.fused[k - 1],
            stalled.fused[k]
        );
        assert_ne!(
            stalled.hashes[k],
            stalled.hashes[k - 1],
            "the map did not change at step {k}"
        );
    }
    assert!(
        stalled.last_points > 0,
        "the DEM carried terrain throughout"
    );

    // --- and it made exactly the progress it makes with no stall --------
    assert_eq!(
        stalled.fused, healthy.fused,
        "a stalled sink must not change how much fusion happens"
    );
    assert_eq!(
        stalled.hashes, healthy.hashes,
        "a stalled sink must not change WHAT fusion produces (byte-identical map state)"
    );

    // --- the drop is counted, not silent --------------------------------
    let s = stalled.stats;
    assert_eq!(s.offered, STEPS as u64);
    assert_eq!(s.emitted, 0, "a peer at capacity 0 takes nothing");
    assert_eq!(s.dropped, STEPS as u64, "every lost update is counted");
    assert_eq!(s.skipped_by_rate, 0, "at 1 kHz nothing is decimated");
    assert!(s.accounts_for_every_offer(), "the accounting must close");
    assert_eq!(
        stalled.attempts, STEPS as u64,
        "one hand-off attempt per due offer — no retry loop, no waiting"
    );

    // The control shows the counters are not stuck at these values.
    let h = healthy.stats;
    assert_eq!(h.dropped, 0, "a draining peer loses nothing");
    assert_eq!(h.emitted, STEPS as u64);
    assert!(h.accounts_for_every_offer());

    // --- and the health topic says so ------------------------------------
    let status = sink_status(
        "auga: dem sink",
        s,
        Rate::from_hz(1000.0).expect("positive"),
    );
    assert_eq!(status.level, DIAGNOSTIC_WARN);
    assert_eq!(
        status
            .values
            .iter()
            .find(|kv| kv.key == "dropped")
            .expect("published")
            .value,
        STEPS.to_string()
    );

    println!(
        "stall: {STEPS} steps, sink peer capacity 0 and never drained. Integrator fused \
         {:?} cumulative voxel updates and produced {} distinct map states; the same run with \
         a draining peer produced an identical fused sequence and identical map-state hashes. \
         Sink: {} offered, {} emitted, {} dropped (counted), {} publish attempts \
         (= one per due offer), accounting closed = {}. Control sink: {} emitted, {} dropped.",
        stalled.fused,
        stalled.hashes.len(),
        s.offered,
        s.emitted,
        s.dropped,
        stalled.attempts,
        s.accounts_for_every_offer(),
        h.emitted,
        h.dropped,
    );
}

// independent per-sink rates, measured

/// Offers one message at every tick of a 100 Hz session clock for one
/// second (101 offers, `t = 0 … 1000 ms`) and returns how many each sink
/// emitted.
fn drive(sinks: &mut [RosSink<BoundedQueuePublisher>]) -> Vec<u64> {
    let message = RosMessage::DiagnosticArray(auga_io::ros::diagnostic_array(
        header(Timestamp::ORIGIN, "map").expect("valid header"),
        Vec::new(),
    ));
    for k in 0..=100_i64 {
        let t = ts_ms(k * 10);
        for sink in sinks.iter_mut() {
            sink.offer(&message, t);
            sink.publisher_mut().drain_all();
        }
    }
    sinks.iter().map(|s| s.stats().emitted).collect()
}

fn sink_at(hz: f64) -> RosSink<BoundedQueuePublisher> {
    RosSink::new(
        format!("sink@{hz}Hz"),
        ProductKind::Health,
        Rate::from_hz(hz).expect("positive"),
        BoundedQueuePublisher::new(8),
    )
}

#[derive(Debug, Default)]
struct FailedPublisher {
    attempts: u64,
}

impl RosPublisher for FailedPublisher {
    fn try_publish(&mut self, _message: &RosMessage) -> Result<(), PublishError> {
        self.attempts += 1;
        Err(PublishError::Failed(
            "injected transport failure".to_owned(),
        ))
    }
}

#[test]
fn hard_transport_failure_is_reported_and_counted_separately_from_a_drop() {
    let mut sink = RosSink::new(
        "failing transport",
        ProductKind::Health,
        Rate::from_hz(1.0).expect("positive"),
        FailedPublisher::default(),
    );
    let message = RosMessage::DiagnosticArray(auga_io::ros::diagnostic_array(
        header(Timestamp::ORIGIN, "map").expect("valid header"),
        Vec::new(),
    ));

    assert_eq!(
        sink.offer(&message, Timestamp::ORIGIN),
        EmitOutcome::TransportFailed
    );

    let stats = sink.stats();
    assert_eq!(stats.offered, 1);
    assert_eq!(stats.emitted, 0);
    assert_eq!(stats.dropped, 0, "hard failure is not backpressure");
    assert_eq!(stats.transport_failures, 1);
    assert_eq!(
        sink.publisher().attempts,
        1,
        "one attempt for one due offer"
    );
    assert!(stats.accounts_for_every_offer());
}

#[test]
fn two_sinks_over_one_stream_emit_at_their_own_rates() {
    // Closed-form prediction for the 100 Hz tick sequence above: a sink of
    // period P emits at t = 0 and then every time P has elapsed, so a 10 Hz
    // sink (P = 100 ms) emits at 0, 100 … 1000 ms = 11 times, and a 2 Hz
    // sink (P = 500 ms) at 0, 500, 1000 ms = 3 times.
    let mut pair = vec![sink_at(10.0), sink_at(2.0)];
    let together = drive(&mut pair);
    assert_eq!(together, vec![11, 3], "measured emissions per sink");

    // Not vacuous in either direction: neither sink emitted on every offer
    // (which would mean the rate does nothing), and neither emitted nothing.
    for (sink, emitted) in pair.iter().zip(&together) {
        assert!(
            *emitted > 0 && *emitted < 101,
            "{}: {emitted} of 101 offers",
            sink.name()
        );
        assert_eq!(sink.stats().offered, 101);
        assert_eq!(sink.stats().dropped, 0, "the peer drained every message");
        assert!(sink.stats().accounts_for_every_offer());
    }
    assert_ne!(
        together[0], together[1],
        "the two rates must produce different emission counts"
    );

    // Independence: each sink alone over the same offers emits exactly what
    // it emitted alongside the other.
    let mut alone_fast = vec![sink_at(10.0)];
    let mut alone_slow = vec![sink_at(2.0)];
    assert_eq!(drive(&mut alone_fast), vec![together[0]]);
    assert_eq!(drive(&mut alone_slow), vec![together[1]]);

    // Independence under failure too: a third sink at the fast rate whose
    // peer never drains loses everything, and the healthy fast sink beside
    // it is unaffected.
    let mut mixed = vec![
        sink_at(10.0),
        RosSink::new(
            "stalled@10Hz",
            ProductKind::Health,
            Rate::from_hz(10.0).expect("positive"),
            BoundedQueuePublisher::new(0),
        ),
    ];
    let mixed_emitted = drive(&mut mixed);
    assert_eq!(
        mixed_emitted[0], together[0],
        "the healthy sink is untouched"
    );
    assert_eq!(mixed_emitted[1], 0);
    assert_eq!(
        mixed[1].stats().dropped,
        together[0] as u64,
        "same due count, all lost"
    );

    println!(
        "rates: 101 offers over 1.000 s of session time (100 Hz ticks). \
         10 Hz sink emitted {} (period {} ns), 2 Hz sink emitted {} (period {} ns); \
         run alone they emit {} and {}. A stalled 10 Hz sink beside the healthy one emitted \
         0 and dropped {}, while the healthy one still emitted {}.",
        together[0],
        pair[0].gate().period().as_nanos(),
        together[1],
        pair[1].gate().period().as_nanos(),
        alone_fast[0].stats().emitted,
        alone_slow[0].stats().emitted,
        mixed[1].stats().dropped,
        mixed_emitted[0],
    );
}
