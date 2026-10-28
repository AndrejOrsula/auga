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
