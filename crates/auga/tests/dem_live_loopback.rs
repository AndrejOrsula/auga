//! The depths are exact (noiseless), so this is a deterministic tolerance
//! check, not a statistical coverage test. The tolerance is
//! `3·sqrt(variance + sigma_m²)`: the published cell variance is the TSDF's
//! own (voxel spread and interpolation) and does not include the frame's
//! range σ — the documented demonstrator limitation of `auga::dem_live` —
//! so the per-cell variance alone (≈1e-6 m for exact synthetic depth) would
//! be no error budget, and the frame's `sigma_m` (an axial range σ, added
//! here as if it were a height σ) sets the scale.
#![cfg(feature = "ros")]
#![allow(
    clippy::unwrap_used,
    reason = "integration fixtures may panic on a failed contract"
)]

use std::net::TcpListener;
use std::time::Duration;

use auga::dem_live::{DemLive, DemLiveParams, count_cells};
use auga_io::ext_depth::{
    ExtDepthFrame, ExtDepthPublisher, ExtDepthSubscriber, KEY_EXPR, decode, encode, session_config,
};
use auga_io::ros::{POINT_CLOUD2, RosMessage, RosPublisher as _, RosSession, RosTopic};

/// Height of the synthetic terrain in auga `World` (z up): `z = A + B·x`.
const A: f64 = 0.10;
const B: f64 = 0.05;
const W: u32 = 64;
const H: u32 = 48;
const F: f64 = 60.0;
const SIGMA: f32 = 0.002;
const RESOLUTION: f32 = 0.02;
/// Bounded waits without reading a clock: at most this many
/// receive timeouts of `POLL` each.
const ROUNDS: usize = 100;
const POLL: Duration = Duration::from_millis(200);

/// `World` (x right, y forward, z up) to Motive (x right, y up, z toward the
/// operator): `(x, y, z) ↦ (x, z, −y)`.
fn motive_from_world(v: [f64; 3]) -> [f64; 3] {
    [v[0], v[2], -v[1]]
}

fn mat_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

/// A camera at `centre` (World) looking down, tilted by `tilt` rad about
/// World x, rendering the plane exactly.
fn plane_frame(serial: u32, seq: u64, centre: [f64; 3], tilt: f64) -> ExtDepthFrame {
    // Nadir camera: optical x = +X, y = −Y, z = −Z.
    let nadir = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
    let (s, c) = tilt.sin_cos();
    let rx = [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]];
    let r_world = mat_mul(&rx, &nadir);
    let (cx, cy) = (f64::from(W) / 2.0, f64::from(H) / 2.0);
    let mut depth = Vec::new();
    for v in 0..H {
        for u in 0..W {
            // auga convention: the centre of pixel (u, v) is (u + 0.5, v + 0.5).
            let d_o = [
                (f64::from(u) + 0.5 - cx) / F,
                (f64::from(v) + 0.5 - cy) / F,
                1.0,
            ];
            let d: Vec<f64> = (0..3)
                .map(|i| (0..3).map(|k| r_world[i][k] * d_o[k]).sum())
                .collect();
            let t = (A + B * centre[0] - centre[2]) / (d[2] - B * d[0]);
            depth.push(t as f32);
        }
    }
    // Motive rotation: columns are the optical axes expressed in Motive.
    let mut r_motive = [0.0; 9];
    for j in 0..3 {
        let column = motive_from_world([r_world[0][j], r_world[1][j], r_world[2][j]]);
        for i in 0..3 {
            r_motive[3 * i + j] = column[i];
        }
    }
    ExtDepthFrame {
        serial,
        seq,
        stamp_ns: 1_000_000_000 + i64::try_from(seq).unwrap() * 100_000_000,
        width: W,
        height: H,
        fx: F,
        fy: F,
        cx,
        cy,
        r_world_from_opt: r_motive,
        centre: motive_from_world(centre),
        sigma_m: SIGMA,
        provenance: format!("loopback test serial {serial}"),
        depth,
    }
}

fn params() -> DemLiveParams {
    DemLiveParams {
        resolution_m: RESOLUTION,
        truncation_voxels: 4.0,
        block_capacity: 4096,
        w_max: 100,
        stale_after: None,
        contradiction_lambda: 1.0,
        change_reset: false,
    }
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

#[test]
fn all_invalid_frame_adds_no_cells() {
    let mut live = DemLive::new(params()).unwrap();
    let mut frame = plane_frame(1, 0, [0.0, 0.0, 1.0], 0.0);
    for (i, z) in frame.depth.iter_mut().enumerate() {
        *z = if i % 2 == 0 { f32::NAN } else { -1.0 };
    }
    let outcome = live.integrate(&frame).unwrap();
    assert_eq!(outcome.valid_pixels, 0);
    assert_eq!(outcome.stats.fused_updates, 0);
    assert_eq!(live.blocks(), 0);
    assert!(live.dem().unwrap().is_empty());
    assert!(live.point_cloud(&[], "map").unwrap().is_none());
}

#[test]
fn tilted_plane_crosses_zenoh_and_publishes_within_tolerance() {
    let port = free_port();
    let endpoint = format!("tcp/127.0.0.1:{port}");
    let producer = RosSession::open(
        session_config("peer", &[], std::slice::from_ref(&endpoint)).unwrap(),
        0,
    )
    .unwrap();
    let consumer = RosSession::open(
        session_config("peer", std::slice::from_ref(&endpoint), &[]).unwrap(),
        0,
    )
    .unwrap();

    let frames = [
        plane_frame(101, 0, [0.0, 0.0, 1.0], 0.0),
        plane_frame(102, 1, [0.1, -0.2, 1.1], 0.2),
    ];
    let publishers: Vec<_> = frames
        .iter()
        .map(|f| {
            ExtDepthPublisher::declare(
                producer.zenoh(),
                &format!("auga/ext/depth/test/{}", f.serial),
            )
            .unwrap()
        })
        .collect();
    let subscriber = ExtDepthSubscriber::declare(consumer.zenoh(), KEY_EXPR, 16).unwrap();

    // Re-put until both serials have arrived: declaration propagation over
    // the link is asynchronous. Bounded by ROUNDS; never skipped.
    let mut live = DemLive::new(params()).unwrap();
    let mut received = [false; 2];
    let mut rounds = 0;
    while !received.iter().all(|r| *r) {
        rounds += 1;
        assert!(rounds <= ROUNDS, "depth frames never arrived");
        for (f, p) in frames.iter().zip(&publishers) {
            p.put(encode(f).unwrap()).unwrap();
        }
        while let Some((key, payload)) =
            subscriber.recv_timeout(Duration::from_millis(200)).unwrap()
        {
            let frame = decode(&payload).unwrap();
            assert!(key.ends_with(&frame.serial.to_string()));
            let index = usize::from(frame.serial == 102);
            if !received[index] {
                received[index] = true;
                let outcome = live.integrate(&frame).unwrap();
                assert!(outcome.valid_pixels > 0);
                assert!(outcome.stats.fused_updates > 0);
            }
        }
    }
    assert_eq!(live.frames(), 2);

    let cells = live.dem().unwrap();
    let counts = count_cells(&cells);
    assert!(counts.observed > 1000, "{counts:?}");
    let cloud = live.point_cloud(&cells, "map").unwrap().unwrap();
    assert_eq!(cloud.header.frame_id, "map");
    let points = usize::try_from(cloud.width).unwrap();
    assert_eq!(points, counts.observed + counts.stale);
    assert_eq!(cloud.data.len(), points * 20);
    let mut errors = Vec::new();
    let mut signed: Vec<f64> = Vec::new();
    for point in cloud.data.chunks_exact(20) {
        let f = |o: usize| f32::from_le_bytes(point[o..o + 4].try_into().unwrap());
        let (x, z, variance, state) = (f(0), f(8), f(12), f(16));
        assert_eq!(state, 1.0, "only Observed cells in a fresh map");
        let truth = A + B * f64::from(x);
        let tolerance = 3.0 * (f64::from(variance) + f64::from(SIGMA).powi(2)).sqrt();
        errors.push((f64::from(z) - truth).abs());
        signed.push(f64::from(z) - truth);
        assert!(
            (f64::from(z) - truth).abs() <= tolerance,
            "x={x} z={z} truth={truth} tolerance={tolerance}"
        );
    }

    // Exact synthetic depth: the typical TSDF discretisation error is far
    // below the range σ (the tolerance above covers every point).
    errors.sort_by(f64::total_cmp);
    let median = errors[errors.len() / 2];
    let p99 = errors[errors.len() * 99 / 100];
    let max = errors[errors.len() - 1];
    eprintln!("points={points} error_m median={median:.6} p99={p99:.6} max={max:.6}");
    assert!(median < f64::from(SIGMA) / 2.0, "median error {median}");
    // A half-pixel principal-point convention error shows up as a
    // systematic height bias (≈ −1 mm here); the pixel-centre convention
    // pinned by `auga_io::ext_depth` leaves none.
    let bias = signed.iter().sum::<f64>() / signed.len() as f64;
    assert!(bias.abs() < 2.5e-4, "mean signed error {bias}");

    // The cloud crosses the link back on the ROS key, byte-identical to its
    // CDR encoding.
    let topic = RosTopic::new(0, "/auga/cloud", POINT_CLOUD2).unwrap();
    let cloud_rx = ExtDepthSubscriber::declare(producer.zenoh(), &topic.key_expr(), 4).unwrap();
    let mut publisher = consumer.declare(&topic).unwrap();
    let message = RosMessage::PointCloud2(cloud);
    let expected = auga_io::ros::encode(&message).unwrap();
    let mut rounds = 0;
    let payload = loop {
        rounds += 1;
        assert!(rounds <= ROUNDS, "point cloud never arrived");
        publisher.try_publish(&message).unwrap();
        if let Some((_, payload)) = cloud_rx.recv_timeout(POLL).unwrap() {
            break payload;
        }
    };
    assert_eq!(payload, expected);
    assert!(publisher.drain(Duration::from_secs(5)));
    publisher.finish().unwrap();
    drop(subscriber);
    drop(cloud_rx);
    drop(publishers);
    consumer.close().unwrap();
    producer.close().unwrap();
}

fn baseline_depth_cloud(frames: &[ExtDepthFrame]) -> Vec<u8> {
    use auga_core::map::{Map, MapParams};
    use auga_core::{Duration as CoreDuration, Timestamp};
    use auga_fusion::cpu::{CpuIntegrator, IntegratorParams};
    use auga_fusion::dem::{DemSigmaInputs, DemView, DemViewParams};
    let p = params();
    let mut map = Map::new(MapParams {
        voxel_size: p.resolution_m,
        truncation_voxels: p.truncation_voxels,
        block_capacity: p.block_capacity,
        bounds: None,
    })
    .unwrap();
    let mut integrator = CpuIntegrator::new(IntegratorParams {
        w_max: p.w_max,
        w_provider: 1,
    })
    .unwrap();
    let mut newest = Timestamp::ORIGIN;
    for f in frames {
        let observation = auga::dem_live::observation_from_frame(f).unwrap();
        integrator.integrate(&mut map, &observation).unwrap();
        newest = newest.max(observation.stamp);
    }
    let mut view = DemView::new(
        DemViewParams {
            stale_after: CoreDuration::from_secs(i64::MAX / 1_000_000_000),
            sigma: DemSigmaInputs::new(0.0, 0.0, 0.0).unwrap(),
        },
        newest,
    )
    .unwrap();
    let cells = view.rebuild(&map);
    let window = auga_io::ros::DemWindow::covering(cells.cells(), f64::from(RESOLUTION))
        .unwrap()
        .unwrap();
    let cloud = auga_io::ros::point_cloud2(
        &window,
        cells.cells(),
        auga_io::ros::header(newest, "map").unwrap(),
    )
    .unwrap();
    auga_io::ros::encode(&RosMessage::PointCloud2(cloud)).unwrap()
}

#[test]
fn change_loopback_preserves_baseline_cloud_bytes_and_only_marks_covered_points() {
    use auga_core::{DemCell, DemColumn, GeometryEvidence};
    use auga_io::ext_change::{self, ExtChangeReport, ExtChangeSubscriber};
    let endpoint = format!("tcp/127.0.0.1:{}", free_port());
    let producer = RosSession::open(
        session_config("peer", &[], std::slice::from_ref(&endpoint)).unwrap(),
        0,
    )
    .unwrap();
    let consumer = RosSession::open(
        session_config("peer", std::slice::from_ref(&endpoint), &[]).unwrap(),
        0,
    )
    .unwrap();
    let depth_rx = ExtDepthSubscriber::declare(consumer.zenoh(), KEY_EXPR, 16).unwrap();
    // Both input subscribers share this one consumer session.
    let change_rx =
        ExtChangeSubscriber::declare(consumer.zenoh(), ext_change::KEY_EXPR, 16).unwrap();
    let depth_tx = ExtDepthPublisher::declare(producer.zenoh(), "auga/ext/depth/test/101").unwrap();
    let change_tx =
        ExtDepthPublisher::declare(producer.zenoh(), "auga/ext/change/test/42").unwrap();
    let frame = plane_frame(101, 0, [0.0, 0.0, 1.0], 0.0);
    let mut live = DemLive::new(params()).unwrap();
    let mut arrived = false;
    for _ in 0..ROUNDS {
        depth_tx.put(encode(&frame).unwrap()).unwrap();
        if let Some((_, payload)) = depth_rx.recv_timeout(POLL).unwrap() {
            live.integrate(&decode(&payload).unwrap()).unwrap();
            arrived = true;
            break;
        }
    }
    assert!(arrived, "depth never arrived");
    assert!(change_rx.recv_timeout(Duration::ZERO).unwrap().is_none());
    let before = live.dem().unwrap();
    let original = live.point_cloud(&before, "map").unwrap().unwrap();
    let bytes = auga_io::ros::encode(&RosMessage::PointCloud2(original.clone())).unwrap();
    assert_eq!(
        bytes,
        baseline_depth_cloud(std::slice::from_ref(&frame)),
        "no-report cloud must match the expected result"
    );
    // Pick an extracted Observed column actually hit by a pixel, so the
    // subsequent later frame is a real re-observation of this column.
    let obs = auga::dem_live::observation_from_frame(&frame).unwrap();
    let GeometryEvidence::DepthMap {
        intrinsics, view, ..
    } = &obs.evidence
    else {
        panic!("depth");
    };
    let column = frame
        .depth
        .iter()
        .enumerate()
        .find_map(|(i, &z)| {
            let u = (i % W as usize) as f64 + 0.5;
            let v = (i / W as usize) as f64 + 0.5;
            let p = view
                .transform_point([
                    (u - intrinsics.cx()) / intrinsics.fx() * f64::from(z),
                    (v - intrinsics.cy()) / intrinsics.fy() * f64::from(z),
                    f64::from(z),
                ])
                .map(|c| c as f32);
            let s = f64::from(RESOLUTION);
            let col = DemColumn::new(
                (f64::from(p[0]) / s).floor() as i64,
                (f64::from(p[1]) / s).floor() as i64,
            );
            before
                .iter()
                .any(|(c, cell)| *c == col && matches!(cell, DemCell::Observed { .. }))
                .then_some(col)
        })
        .unwrap();
    let s = f64::from(RESOLUTION);
    let x = (column.x as f64 + 0.5) * s;
    let y = (column.y as f64 + 0.5) * s;
    let b = [x - s * 0.25, x + s * 0.25, -y - s * 0.25, -y + s * 0.25];
    let report = ExtChangeReport {
        source: 42,
        seq: 1,
        stamp_ns: frame.stamp_ns + 1,
        provenance: "loopback change".into(),
        boxes: vec![b],
    };
    let mut arrived = false;
    for _ in 0..ROUNDS {
        change_tx.put(ext_change::encode(&report).unwrap()).unwrap();
        if let Some((_, payload)) = change_rx.recv_timeout(POLL).unwrap() {
            live.apply_change(&ext_change::decode(&payload).unwrap())
                .unwrap();
            arrived = true;
            break;
        }
    }
    assert!(arrived, "change never arrived");
    let after = live.dem().unwrap();
    let changed = live.point_cloud(&after, "map").unwrap().unwrap();
    assert_eq!(before.len(), after.len());
    for ((c, a), (d, b)) in before.iter().zip(&after) {
        assert_eq!(c, d);
        if *c == column {
            let DemCell::Observed { estimate, age } = *a else {
                panic!("observed");
            };
            assert_eq!(*b, DemCell::Stale { estimate, age });
        } else {
            assert_eq!(a, b);
        }
    }
    assert_eq!(live.change_stale_cells(), 1);
    let mut changed_points = 0;
    for (a, b) in original
        .data
        .chunks_exact(20)
        .zip(changed.data.chunks_exact(20))
    {
        assert_eq!(&a[..16], &b[..16], "geometry and variance preserved");
        let f = |bytes: &[u8]| f32::from_le_bytes(bytes.try_into().unwrap());
        let covered = (f64::from(f(&a[0..4])) - x).abs() < s * 0.25
            && (f64::from(f(&a[4..8])) - y).abs() < s * 0.25;
        assert_eq!(f(&b[16..20]), if covered { 2.0 } else { 1.0 });
        changed_points += usize::from(covered);
    }
    assert_eq!(changed_points, 1);
    let mut later = frame.clone();
    later.stamp_ns = report.stamp_ns + 1;
    later.seq += 1;
    // Drain any propagation retries before sending the later frame.
    while depth_rx.recv_timeout(Duration::ZERO).unwrap().is_some() {}
    let mut arrived = false;
    for _ in 0..ROUNDS {
        depth_tx.put(encode(&later).unwrap()).unwrap();
        if let Some((_, payload)) = depth_rx.recv_timeout(POLL).unwrap() {
            let received = decode(&payload).unwrap();
            if received.stamp_ns == later.stamp_ns {
                live.integrate(&received).unwrap();
                arrived = true;
                break;
            }
        }
    }
    assert!(arrived, "later depth never arrived");
    assert_eq!(live.change_marked_columns(), 0);
    assert!(matches!(
        live.dem()
            .unwrap()
            .iter()
            .find(|(c, _)| *c == column)
            .unwrap()
            .1,
        DemCell::Observed { .. }
    ));
    drop(change_rx);
    drop(depth_rx);
    drop(change_tx);
    drop(depth_tx);
    consumer.close().unwrap();
    producer.close().unwrap();
}

#[test]
fn change_subscriber_refuses_oversize_and_remains_usable() {
    use auga_io::ext_change::{self, ExtChangeReport, ExtChangeSubscriber};
    let endpoint = format!("tcp/127.0.0.1:{}", free_port());
    let producer = RosSession::open(
        session_config("peer", &[], std::slice::from_ref(&endpoint)).unwrap(),
        0,
    )
    .unwrap();
    let consumer = RosSession::open(
        session_config("peer", std::slice::from_ref(&endpoint), &[]).unwrap(),
        0,
    )
    .unwrap();
    let rx = ExtChangeSubscriber::declare(consumer.zenoh(), ext_change::KEY_EXPR, 2).unwrap();
    let tx = ExtDepthPublisher::declare(producer.zenoh(), "auga/ext/change/oversize/1").unwrap();
    let mut refused = false;
    for _ in 0..ROUNDS {
        tx.put(vec![0; ext_change::MAX_REPORT_BYTES + 1]).unwrap();
        assert!(rx.recv_timeout(POLL).unwrap().is_none());
        if rx
            .with_pending(|payloads, count| {
                assert_eq!(payloads.count(), 0, "oversize payload was retained");
                count
            })
            .unwrap()
            > 0
        {
            refused = true;
            break;
        }
    }
    assert!(refused, "oversize report never arrived");
    let report = ExtChangeReport {
        source: 1,
        seq: 1,
        stamp_ns: 1,
        provenance: "empty".into(),
        boxes: vec![],
    };
    let mut accepted = false;
    for _ in 0..ROUNDS {
        tx.put(ext_change::encode(&report).unwrap()).unwrap();
        if let Some((_, payload)) = rx.recv_timeout(POLL).unwrap() {
            assert_eq!(ext_change::decode(&payload).unwrap(), report);
            accepted = true;
            break;
        }
    }
    assert!(accepted, "subscriber did not recover");
    drop(rx);
    drop(tx);
    consumer.close().unwrap();
    producer.close().unwrap();
}
