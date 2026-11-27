//! Real CLI loopback: a change-only input republishes Stale cells and a
//! later depth input restores them. No clock or lab service is used.
#![allow(clippy::unwrap_used, reason = "integration fixture contracts")]

use std::net::TcpListener;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use auga::dem_live::{DemLive, DemLiveParams};
use auga_io::ext_change::{self, ExtChangeReport};
use auga_io::ext_depth::{self, ExtDepthFrame, ExtDepthPublisher, ExtDepthSubscriber};
use auga_io::ros::{POINT_CLOUD2, RosMessage, RosSession, RosTopic};

struct Process(Option<Child>);
impl Drop for Process {
    fn drop(&mut self) {
        if let Some(child) = &mut self.0 {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

#[test]
fn change_only_input_republishes_and_summary_counts_reports() {
    change_case(Some("auga/test/change/**"), false);
}

#[test]
fn default_change_key_republishes_and_summary_counts_reports() {
    change_case(None, false);
}

#[test]
fn no_change_ignores_reports_and_preserves_cloud_bytes() {
    change_case(None, true);
}

fn change_case(change_key: Option<&str>, no_change: bool) {
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let endpoint = format!("tcp/127.0.0.1:{port}");
    let session = RosSession::open(
        ext_depth::session_config("peer", &[], std::slice::from_ref(&endpoint)).unwrap(),
        0,
    )
    .unwrap();
    let topic = RosTopic::new(0, "/auga/cloud", POINT_CLOUD2).unwrap();
    let clouds = ExtDepthSubscriber::declare(session.zenoh(), &topic.key_expr(), 16).unwrap();
    let depth = ExtDepthPublisher::declare(session.zenoh(), "auga/ext/depth/cli/1").unwrap();
    let change = ExtDepthPublisher::declare(
        session.zenoh(),
        if change_key.is_some() {
            "auga/test/change/42"
        } else {
            "auga/ext/change/cli/42"
        },
    )
    .unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_auga"));
    command.args([
        "dem-live",
        "--connect",
        &endpoint,
        "--resolution",
        "0.125",
        "--block-capacity",
        "128",
        "--settle-ms",
        "10",
        "--idle-exit-s",
        "10",
        "--max-clouds",
        if no_change { "2" } else { "3" },
    ]);
    if let Some(key) = change_key {
        command.args(["--change-key", key]);
    }
    if no_change {
        command.arg("--no-change");
    }
    let mut child = Process(Some(
        command
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap(),
    ));
    let frame = ExtDepthFrame {
        serial: 1,
        seq: 0,
        stamp_ns: 10,
        width: 1,
        height: 1,
        fx: 8.0,
        fy: 8.0,
        cx: 0.5,
        cy: 0.5,
        r_world_from_opt: [1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0],
        centre: [0.3125, 1.0625, -0.4375],
        sigma_m: 0.001,
        provenance: "CLI loopback".into(),
        depth: vec![1.0],
    };
    let mut live = DemLive::new(DemLiveParams {
        resolution_m: 0.125,
        truncation_voxels: 4.0,
        block_capacity: 128,
        w_max: 100,
        stale_after: None,
        contradiction_lambda: 1.0,
        change_reset: false,
    })
    .unwrap();
    live.integrate(&frame).unwrap();
    let expected = |live: &mut DemLive| {
        let cells = live.dem().unwrap();
        let cloud = live.point_cloud(&cells, "map").unwrap().unwrap();
        auga_io::ros::encode(&RosMessage::PointCloud2(cloud)).unwrap()
    };
    let receive = |publisher: &ExtDepthPublisher, payload: &[u8], expected: &[u8]| {
        for _ in 0..100 {
            publisher.put(payload.to_vec()).unwrap();
            if let Some((_, bytes)) = clouds.recv_timeout(Duration::from_millis(100)).unwrap() {
                assert_eq!(bytes, expected);
                return;
            }
        }
        panic!("CLI cloud did not arrive");
    };
    receive(
        &depth,
        &ext_depth::encode(&frame).unwrap(),
        &expected(&mut live),
    );
    // Refused reports must be counted, without creating a cloud.
    change.put(vec![0]).unwrap();
    let report = ExtChangeReport {
        source: 42,
        seq: 1,
        stamp_ns: 20,
        provenance: "CLI change".into(),
        boxes: vec![[0.3125, 0.3125, -0.4375, -0.4375]],
    };
    if no_change {
        // Both malformed and valid reports must count nowhere and alter no
        // cloud bytes. Compare the next depth cloud against a run without a report.
        change.put(ext_change::encode(&report).unwrap()).unwrap();
        assert!(
            clouds
                .recv_timeout(Duration::from_millis(100))
                .unwrap()
                .is_none()
        );
    } else {
        live.apply_change(&report).unwrap();
        receive(
            &change,
            &ext_change::encode(&report).unwrap(),
            &expected(&mut live),
        );
        assert_eq!(live.change_stale_cells(), 1);
    }
    let mut later = frame;
    later.stamp_ns = 21;
    later.seq = 1;
    live.integrate(&later).unwrap();
    receive(
        &depth,
        &ext_depth::encode(&later).unwrap(),
        &expected(&mut live),
    );
    // Publication three terminates the child; bound process completion by
    // receive timeouts, with Drop ensuring cleanup on a failed assertion.
    let mut exited = false;
    for _ in 0..200 {
        if child.0.as_mut().unwrap().try_wait().unwrap().is_some() {
            exited = true;
            break;
        }
        clouds.recv_timeout(Duration::from_millis(50)).unwrap();
    }
    assert!(exited, "CLI did not exit after three clouds");
    let output = child.0.take().unwrap().wait_with_output().unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(output.status.success(), "{stdout}\n{stderr}");
    let expected_count = u8::from(!no_change);
    assert!(
        stdout.contains(&format!("change_reports_accepted={expected_count}")),
        "{stdout}"
    );
    assert!(
        stdout.contains(&format!("change_reports_refused={expected_count}")),
        "{stdout}"
    );
    assert!(stdout.contains("change_marked_columns=0"), "{stdout}");
    assert!(stdout.contains("change_stale_cells=0"), "{stdout}");
    assert!(
        stdout.contains(if no_change {
            "clouds_offered=2"
        } else {
            "clouds_offered=3"
        }),
        "{stdout}"
    );
    if no_change {
        assert!(stderr.contains("change_key=disabled"), "{stderr}");
        for line in stderr.lines().filter(|line| line.starts_with("cloud=")) {
            assert!(line.contains("change_reports_accepted=0 change_reports_refused=0 change_marked_columns=0 change_stale_cells=0"), "{line}");
        }
    } else {
        assert!(stderr.contains("change_stale_cells=1"), "{stderr}");
    }
    drop(clouds);
    drop(change);
    drop(depth);
    session.close().unwrap();
}

#[test]
fn help_names_both_change_options_and_default_key() {
    let output = Command::new(env!("CARGO_BIN_EXE_auga"))
        .args(["dem-live", "--help"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let help = String::from_utf8(output.stdout).unwrap();
    assert!(help.contains("--change-key"));
    assert!(help.contains("auga/ext/change/**"));
    assert!(help.contains("--no-change"));
    assert!(help.contains("--node-name"));
    assert!(help.contains("auga_dem_live"));
    assert!(help.contains("--no-graph"));
}

#[test]
fn dem_live_graph_name_is_validated_and_opt_out_uses_legacy_path() {
    for no_graph in [false, true] {
        let mut command = Command::new(env!("CARGO_BIN_EXE_auga"));
        command.args([
            "dem-live",
            "--listen",
            "tcp/127.0.0.1:0",
            "--node-name",
            "/invalid",
            "--no-change",
            "--idle-exit-s",
            "1",
        ]);
        if no_graph {
            command.arg("--no-graph");
        }
        let output = command.output().unwrap();
        assert_eq!(output.status.success(), no_graph, "{output:?}");
        if no_graph {
            assert!(String::from_utf8_lossy(&output.stdout).contains("clouds_offered=0"));
        } else {
            assert!(String::from_utf8_lossy(&output.stderr).contains("invalid ROS node name"));
        }
    }
}
