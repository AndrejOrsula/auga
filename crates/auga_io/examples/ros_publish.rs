//! `ros2 topic echo`, `rclpy`, and `rclcpp` need only upstream
//! message packages; no `auga` message definition is required.
//!
//! This example opens a network session and requires a running `rmw_zenohd`.
//! The workspace and crate ROS test commands compile it; run it separately:
//! `cargo test --workspace --all-targets --all-features` and
//! `cargo test -p auga_io --all-targets --features ros`.
//!
//! # Running it
//!
//! ```text
//! # GridMap mode sends a hand-authored DEM fixture, not measured terrain.
//! # Terminal 1: start the router.
//! rmw_zenohd
//!
//! # Terminal 2: name the message type because graph discovery is off by
//! # default. Pass --node-name auga_probe to enable graph discovery.
//! ros2 topic echo --no-daemon /auga/dem grid_map_msgs/msg/GridMap
//!
//! # Terminal 3: publish the GridMap fixture.
//! cargo run --example ros_publish --features ros -- --kind gridmap
//! ```
//!
//! # Modes and measured consumer results
//!
//! Each control mode changes one thing from `publish`. Results were measured
//! with `rmw_zenoh_cpp` 0.2.0 and
//! `libzenohc` 1.2.1 for all three topics. That publisher used the historical
//! 77-byte attachment. This example targets Jazzy `rmw_zenoh_cpp` 0.2.11 and
//! uses the 33-byte format introduced in 0.2.4.
//!
//! | `--mode` | change from `publish` | consumer result |
//! |---|---|---|
//! | `publish` | — | decoded every field; `echo` stayed alive |
//! | `nopub` | publishes nothing | 0 records; `echo` stayed alive |
//! | `malformed` | changes the 4-byte `frame_id` length to `0x7fffffff` | 0 records; `echo` exited 1 through Fast-CDR and `rcl`, no core |
//! | `badattach` | replaces the attachment with 3 garbage bytes | 0 records; `echo` exited 134 with SIGABRT and a core dump |
//! | `noattach` | omits the attachment | 0 records; `Unable to obtain attachment`; `echo` stayed alive |
//!
//! # Publication paths
//!
//! `--kind gridmap --mode publish` builds a [`Product::Dem`](auga_core::Product)
//! and sends it through [`Sink::emit`](auga_core::Sink::emit),
//! [`DemRosSink`](auga_io::ros::sink::DemRosSink), then the Zenoh publisher.
//! This path applies the sink's rate limit and drop accounting.
//!
//! `--kind health --mode publish` calls
//! [`RosSink::emit_message`](auga_io::ros::sink::RosSink::emit_message) on the
//! same publisher. It uses that sink's [`stats`](auga_io::ros::sink::RosSink::stats)
//! because `Product` has no health-message variant. Counters rise during the
//! run; each message reports counts from before its own offer, so the first
//! has `offered: 0` and the last has `offered: n − 1`.
//!
//! `--kind cloud` and all control modes call [`RosPublisher::try_publish`] or
//! `publish_encoded` directly. `Product` currently has only a `Dem` variant,
//! so no cloud product can pass through `emit`. Health counters on these paths
//! come from the publish loop.
//!
//! The wire `rate_hz` is the sink's configured rate, ten times the offer rate.
//! `skipped_by_rate` should therefore remain zero.

#![forbid(unsafe_code)]

use std::time::{Duration, Instant};

use auga_core::{
    DemCell, DemColumn, DemProduct, Duration as CoreDuration, NonEmptySourceMask, PositiveFinite,
    Product, ProductKind, Rate, Sink, SurfaceEstimate, Timestamp,
};
use auga_io::ros::sink::{DemRosSink, RosMessage, RosPublisher, RosSink, SinkStats};
use auga_io::ros::transport::{
    RosSession, RosTopic, SourceTimestamp, ZenohRosPublisher, type_support_for,
};
use auga_io::ros::{DemWindow, census, cloud, diagnostics, grid_map, header, msg};
use zenoh::Wait;

const USAGE: &str = "\
usage: cargo run --example ros_publish --features ros -- [options]

  GridMap mode publishes a hand-authored DEM fixture; values are not measurements.

  --kind      gridmap | cloud | health          (default: health)
  --mode      publish | nopub | malformed | badattach | noattach
                                                (default: publish)
  --topic     ROS topic name                    (default: per kind)
  --hz        publish rate                      (default: 5)
  --seconds   how long to publish               (default: 15)
  --router    zenoh endpoint to connect to      (default: tcp/localhost:7447)
  --domain    ROS domain id                     (default: 0)
  --node-name ROS graph node name               (default: no graph tokens)
  --fixed-timestamp NANOS
              pin the attachment's source_timestamp instead of reading the
              host clock; this does not pin timestamps or other bytes in
              the ROS message body
";

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Hand-authored DEM fixture with illustrative values, not terrain
/// measurements. Its four cells are in ascending [`DemColumn`] order, as
/// required by [`DemProduct::new`].
///
/// Includes two `Observed` cells, one `Stale`, and one `Unobserved`. On the
/// wire, an unobserved elevation is `NaN`. Zero is a valid height.
fn cells() -> Vec<(DemColumn, DemCell)> {
    let sigma = PositiveFinite::new(0.05_f32).expect("0.05 is positive and finite");
    let sources = NonEmptySourceMask::new(0b1).expect("one source bit is non-empty");
    let other = NonEmptySourceMask::new(0b10).expect("one source bit is non-empty");
    vec![
        (
            DemColumn::new(0, 0),
            DemCell::Observed {
                estimate: SurfaceEstimate {
                    height: 0.25,
                    sigma,
                    sources,
                },
                age: CoreDuration::ZERO,
            },
        ),
        (
            DemColumn::new(0, 1),
            DemCell::Stale {
                estimate: SurfaceEstimate {
                    height: -0.125,
                    sigma,
                    sources: other,
                },
                age: CoreDuration::from_nanos(2_000_000_000),
            },
        ),
        (
            DemColumn::new(1, 0),
            DemCell::Observed {
                estimate: SurfaceEstimate {
                    height: 0.5,
                    sigma,
                    sources,
                },
                age: CoreDuration::ZERO,
            },
        ),
        (
            DemColumn::new(1, 1),
            DemCell::Unobserved {
                reason: auga_core::UnobservedReason::NoCrossing,
            },
        ),
    ]
}

fn window() -> DemWindow {
    DemWindow::new(DemColumn::new(0, 0), 2, 2, 0.5).expect("a 2x2 window at 0.5 m is valid")
}

/// Builds the health message with sink counters and the transport's drop
/// reporting capability.
///
/// `sink_status` reports refusals counted by the sink. A zero drop count does
/// not rule out Zenoh losses because `ZenohRosPublisher` cannot report them.
/// This function adds the publisher's `reports_congestion_drops` capability;
/// adding it to generic `sink_status` would require changing `RosPublisher`.
///
/// In `--kind health --mode publish`, the caller passes the live sink's own
/// stats. Counters therefore rise with offers, and each record reports the
/// totals from before its offer: the first has `offered: 0`, and the n-th has
/// `offered: n − 1`. Only the pre-loop probe and `--mode nopub` use
/// [`SinkStats::default`]. The control modes bypass the sink because they
/// alter the payload or attachment; their counters come from the publish loop.
/// The default value in `Route::stats` also supplies fields that direct-route
/// counters cannot change.
///
/// `rate_hz` reports the sink's configured rate, set to ten times the offer
/// rate. The wire's `skipped_by_rate` field should stay zero.
fn health(t: Timestamp, rate_hz: f64, stats: SinkStats, reports_drops: Option<bool>) -> RosMessage {
    let head = header(t, "map").expect("frame_id is not empty");
    let w = window();
    let cs = cells();
    let mut sink = diagnostics::sink_status(
        "auga_ros_sink",
        stats,
        Rate::from_hz(rate_hz).expect("rate is positive and finite"),
    );
    if let Some(reports) = reports_drops
        && !reports
    {
        sink.values.push(msg::KeyValue::new(
            "congestion_drops_uncounted",
            // The stock-subscriber test checks these exact bytes. "Congestion
            // drop" means a Zenoh transport discard; handoff refusals count
            // as `dropped` under backpressure.
            "true: this publisher cannot report a congestion drop, so `dropped` \
             and `accounting_closed` are silent about transport loss \
             (auga_io::ros::transport)",
        ));
    }
    let dem_status = diagnostics::dem_status("auga_dem", census(&w, &cs))
        .expect("bounded DEM census counts fit in usize");
    let statuses = vec![dem_status, sink];
    RosMessage::DiagnosticArray(diagnostics::diagnostic_array(head, statuses))
}

fn message(
    kind: &str,
    t: Timestamp,
    rate_hz: f64,
    stats: SinkStats,
    reports_drops: Option<bool>,
) -> RosMessage {
    let w = window();
    let cs = cells();
    let head = header(t, "map").expect("frame_id is not empty");
    match kind {
        "gridmap" => RosMessage::GridMap(grid_map(&w, &cs, head).expect("the window covers them")),
        "cloud" => RosMessage::PointCloud2(
            cloud::point_cloud2(&w, &cs, head).expect("the window covers them"),
        ),
        "health" => health(t, rate_hz, stats, reports_drops),
        other => panic!("unknown --kind {other}; {USAGE}"),
    }
}

/// How a sample reaches the publisher. Health messages use counters from a
/// sink that ran.
enum Route {
    /// `auga_core::Sink::emit` -> `DemRosSink` -> `ZenohRosPublisher`.
    Seam(Box<DemRosSink<ZenohRosPublisher>>),
    /// `RosSink::emit_message` -> `ZenohRosPublisher` for health messages.
    /// It applies the same rate limit and drop accounting as the DEM path.
    /// `Product` has no health variant, so its counters come from this sink.
    Counted(Box<RosSink<ZenohRosPublisher>>),
    /// `RosPublisher::try_publish` -> `ZenohRosPublisher`. Boxed only to
    /// keep the variants the same size.
    Direct(Box<ZenohRosPublisher>),
}

impl Route {
    /// Counters accumulated by this route.
    ///
    /// Sink counters for sink routes; publish-loop counters for direct routes
    /// (`cloud` and the four control modes). Before the first offer, counters
    /// are zero.
    fn stats(&self, published: u64, errors: u64) -> SinkStats {
        match self {
            Self::Seam(sink) => sink.stats(),
            Self::Counted(sink) => sink.stats(),
            Self::Direct(_) => SinkStats {
                offered: published + errors,
                emitted: published,
                transport_failures: errors,
                ..SinkStats::default()
            },
        }
    }
}

struct Options {
    kind: String,
    mode: String,
    topic: String,
    hz: f64,
    seconds: u64,
    router: String,
    domain: u32,
    fixed_timestamp: Option<i64>,
    node_name: Option<String>,
}

fn options() -> Options {
    let mut kind = "health".to_owned();
    let mut mode = "publish".to_owned();
    let mut topic: Option<String> = None;
    let mut hz = 5.0_f64;
    let mut seconds = 15_u64;
    let mut router = "tcp/localhost:7447".to_owned();
    let mut domain = 0_u32;
    let mut fixed_timestamp = None;
    let mut node_name = None;

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        if flag == "-h" || flag == "--help" {
            println!("{USAGE}");
            std::process::exit(0);
        }
        let value = args
            .get(i + 1)
            .unwrap_or_else(|| panic!("{flag} needs a value\n{USAGE}"))
            .clone();
        match flag {
            "--kind" => kind = value,
            "--mode" => mode = value,
            "--topic" => topic = Some(value),
            "--hz" => hz = value.parse().expect("--hz takes a number"),
            "--seconds" => seconds = value.parse().expect("--seconds takes an integer"),
            "--router" => router = value,
            "--domain" => domain = value.parse().expect("--domain takes an integer"),
            "--node-name" => node_name = Some(value),
            "--fixed-timestamp" => {
                fixed_timestamp = Some(value.parse().expect("--fixed-timestamp takes an i64"));
            }
            other => panic!("unknown argument {other}\n{USAGE}"),
        }
        i += 2;
    }
    let topic = topic.unwrap_or_else(|| {
        match kind.as_str() {
            "gridmap" => "/auga/dem",
            "cloud" => "/auga/cloud",
            "health" => "/auga/health",
            other => panic!("unknown --kind {other}; {USAGE}"),
        }
        .to_owned()
    });
    Options {
        kind,
        mode,
        topic,
        hz,
        seconds,
        router,
        domain,
        fixed_timestamp,
        node_name,
    }
}

#[allow(clippy::too_many_lines)] // one program, printed end to end
fn main() {
    let opt = options();
    println!(
        "[ros_publish] kind={} mode={} topic={} hz={} seconds={} domain={}",
        opt.kind, opt.mode, opt.topic, opt.hz, opt.seconds, opt.domain
    );

    // The `nopub` control: the consumer runs against nothing at all. No
    // session is opened, so this leg cannot publish by accident.
    if opt.mode == "nopub" {
        // Nothing has been offered and nothing ever will be on this leg, so
        // `SinkStats::default()` here is the measurement, not a stand-in.
        let support = type_support_for(&message(
            &opt.kind,
            Timestamp::ORIGIN,
            opt.hz,
            SinkStats::default(),
            None,
        ));
        let would_be = RosTopic::new(opt.domain, &opt.topic, support).expect("valid topic");
        println!("[ros_publish] control `nopub`: nothing is published on this key");
        println!("[ros_publish] KEY = {}", would_be.key_expr());
        std::thread::sleep(Duration::from_secs(opt.seconds));
        println!("[ros_publish] PUBLISHED=0 ERRORS=0 mode=nopub");
        return;
    }

    let mut config = zenoh::Config::default();
    for (path, value) in [
        ("mode", "\"client\"".to_owned()),
        ("connect/endpoints", format!("[\"{}\"]", opt.router)),
        ("scouting/multicast/enabled", "false".to_owned()),
    ] {
        config
            .insert_json5(path, &value)
            .expect("a literal json5 override");
    }
    // Every override is passed here, at runtime: no configuration file is read
    // or written by this example.
    let session = RosSession::open(config, opt.domain).expect("open a zenoh session");
    println!(
        "[ros_publish] zid={} source_gid={}",
        session.zenoh().zid(),
        hex(&session.source_gid())
    );

    // The pre-loop probe: nothing has been offered yet, so zeros are true.
    let first = message(
        &opt.kind,
        Timestamp::ORIGIN,
        opt.hz,
        SinkStats::default(),
        None,
    );
    let support = type_support_for(&first);
    let topic = RosTopic::new(opt.domain, &opt.topic, support).expect("valid topic");
    println!("[ros_publish] KEY  = {}", topic.key_expr());
    println!("[ros_publish] TYPE = {}", support.type_name);

    let node = opt
        .node_name
        .as_ref()
        .map(|name| session.declare_node(name).expect("declare node"));
    let mut publisher = node
        .as_ref()
        .map_or_else(|| session.declare(&topic), |node| node.declare(&topic))
        .expect("declare a publisher");
    println!(
        "[ros_publish] publisher_gid={}",
        hex(&publisher.source_gid())
    );
    if let Some(nanos) = opt.fixed_timestamp {
        publisher.set_source_timestamp(SourceTimestamp::Fixed(nanos));
    }
    let reports_drops = publisher.reports_congestion_drops();
    println!("[ros_publish] reports_congestion_drops={reports_drops}");

    // The two attachment controls need a raw zenoh publisher on the same key:
    // `ZenohRosPublisher` always attaches its own well-formed current-format
    // attachment, which is the behavior under test.
    let raw = session
        .zenoh()
        .declare_publisher(topic.key_expr())
        .congestion_control(zenoh::qos::CongestionControl::Drop)
        .wait()
        .expect("declare the control publisher");

    // Set the sink rate to ten times the offer rate so every offer is due.
    // The final and health-topic `skipped_by_rate` counts should be zero.
    let sink_rate_hz = opt.hz * 10.0;
    let sink_rate = Rate::from_hz(sink_rate_hz).expect("rate is positive and finite");

    // Use the core Sink path for DEM. Health messages use RosSink so their
    // published counters come from a running sink.
    let mut route = if opt.kind == "gridmap" && opt.mode == "publish" {
        let sink = DemRosSink::new("auga_dem", sink_rate, window(), "map", publisher)
            .expect("frame_id is not empty");
        println!("[ros_publish] route = auga_core::Sink::emit -> DemRosSink -> ZenohRosPublisher");
        Route::Seam(Box::new(sink))
    } else if opt.kind == "health" && opt.mode == "publish" {
        let sink = RosSink::new("auga_ros_sink", ProductKind::Health, sink_rate, publisher);
        println!("[ros_publish] route = RosSink::emit_message -> ZenohRosPublisher");
        Route::Counted(Box::new(sink))
    } else {
        println!("[ros_publish] route = RosPublisher::try_publish -> ZenohRosPublisher");
        Route::Direct(Box::new(publisher))
    };

    let period = Duration::from_secs_f64(1.0 / opt.hz);
    let started = Instant::now();
    let mut published = 0_u64;
    let mut errors = 0_u64;
    let mut printed_first = false;

    while started.elapsed() < Duration::from_secs(opt.seconds) {
        let elapsed = i64::try_from(started.elapsed().as_nanos()).expect("under 292 years");
        let t = Timestamp::from_nanos(elapsed);
        let stats = route.stats(published, errors);
        let msg = message(&opt.kind, t, sink_rate_hz, stats, Some(reports_drops));
        let payload = auga_io::ros::cdr::encode(&msg).expect("the encoder accepts it");

        if !printed_first {
            printed_first = true;
            println!("[ros_publish] payload_len = {}", payload.len());
            println!("[ros_publish] payload_hex = {}", hex(&payload));
            let attachment = match &route {
                Route::Seam(sink) => sink.publisher().next_attachment(),
                Route::Counted(sink) => sink.publisher().next_attachment(),
                Route::Direct(p) => p.next_attachment(),
            };
            println!(
                "[ros_publish] attachment  = {}",
                hex(&attachment.expect("the host clock is after the Unix epoch"))
            );
        }

        let outcome: Result<(), String> = match opt.mode.as_str() {
            "publish" => match &mut route {
                Route::Seam(sink) => {
                    let product = Product::Dem(
                        DemProduct::new(cells()).expect("the cells are ascending and unique"),
                    );
                    sink.emit(&product, t).map_err(|e| e.to_string())
                }
                Route::Counted(sink) => sink.emit_message(&msg, t).map_err(|e| e.to_string()),
                Route::Direct(p) => p.try_publish(&msg).map_err(|e| e.to_string()),
            },
            // Same key, same well-formed attachment, a body no CDR
            // reader can parse: `header.frame_id`'s length prefix, at body
            // offset 12, claims 0x7fffffff bytes. Offset 12 is the same for
            // all three types because all three begin with a `Header`.
            "malformed" => {
                let mut bad = payload.clone();
                bad[12] = 0xff;
                bad[13] = 0xff;
                bad[14] = 0xff;
                bad[15] = 0x7f;
                match &mut route {
                    Route::Seam(sink) => sink
                        .publisher_mut()
                        .publish_encoded(bad)
                        .map_err(|e| e.to_string()),
                    Route::Counted(sink) => sink
                        .publisher_mut()
                        .publish_encoded(bad)
                        .map_err(|e| e.to_string()),
                    Route::Direct(p) => p.publish_encoded(bad).map_err(|e| e.to_string()),
                }
            }
            // Same key, same well-formed payload, three garbage attachment
            // bytes: the malformed attachment shape that aborts the peer.
            "badattach" => raw
                .put(payload.clone())
                .attachment(vec![0xaa, 0xbb, 0xcc])
                .wait()
                .map_err(|e| e.to_string()),
            // Same key, same well-formed payload, no attachment at all.
            "noattach" => raw.put(payload.clone()).wait().map_err(|e| e.to_string()),
            other => panic!("unknown --mode {other}\n{USAGE}"),
        };

        match outcome {
            Ok(()) => published += 1,
            Err(why) => {
                errors += 1;
                if errors <= 3 {
                    println!("[ros_publish] publish error: {why}");
                }
            }
        }
        std::thread::sleep(period);
    }

    let publisher = match &route {
        Route::Seam(sink) => sink.publisher(),
        Route::Counted(sink) => sink.publisher(),
        Route::Direct(p) => p,
    };
    if !publisher.drain(Duration::from_secs(2)) {
        errors += 1;
        println!("[ros_publish] publish error: publisher did not drain within 2 s");
    }

    println!(
        "[ros_publish] PUBLISHED={published} ERRORS={errors} elapsed_s={:.4}",
        started.elapsed().as_secs_f64()
    );
    let tail = match &route {
        Route::Seam(sink) => Some((sink.stats(), sink.refused())),
        Route::Counted(sink) => Some((sink.stats(), 0)),
        Route::Direct(_) => None,
    };
    if let Some((s, refused)) = tail {
        println!(
            "[ros_publish] sink stats: offered={} emitted={} dropped={} transport_failures={} \
             skipped_by_rate={} skipped_non_monotonic={} accounting_closed={} refused={}",
            s.offered,
            s.emitted,
            s.dropped,
            s.transport_failures,
            s.skipped_by_rate,
            s.skipped_non_monotonic,
            s.accounts_for_every_offer(),
            refused
        );
    }
    // The attachment controls put through `raw`, so the route's publisher is
    // idle there; every `Ok` outcome counted in `published` is a raw put zenoh
    // accepted.
    match &route {
        _ if matches!(opt.mode.as_str(), "badattach" | "noattach") => {
            println!("[ros_publish] publisher accepted puts: {published}");
        }
        Route::Seam(sink) => println!(
            "[ros_publish] publisher accepted puts: {}",
            sink.publisher().published()
        ),
        Route::Counted(sink) => println!(
            "[ros_publish] publisher accepted puts: {}",
            sink.publisher().published()
        ),
        Route::Direct(p) => println!("[ros_publish] publisher accepted puts: {}", p.published()),
    }
}
