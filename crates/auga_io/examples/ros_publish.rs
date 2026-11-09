//! It is an **example and not a test** on purpose. It opens a network session
//! and needs a running `rmw_zenohd`; as a `#[test]` it would make the workspace
//! test gates depend on a router being up, and a gate that silently passes when
//! the router is absent is a vacuous oracle. As an example it is *compiled* by
//! `cargo test --workspace --all-targets --all-features` and by
//! `cargo test -p auga_io --all-targets --features ros`, so it cannot rot, and
//! it *runs* only when invoked.
//!
//! # Running it
//!
//! ```text
//! # The GridMap mode publishes a hand-authored DEM fixture, not measured terrain.
//! # one terminal: the router (no workspace files are written)
//! rmw_zenohd
//!
//! # another: a stock consumer, with the type named explicitly because this
//! # example defaults to token-free publication (see `ros::transport`);
//! # pass --node-name auga_probe to enable graph discovery
//! ros2 topic echo --no-daemon /auga/dem grid_map_msgs/msg/GridMap
//!
//! # another: this example
//! cargo run --example ros_publish --features ros -- --kind gridmap
//! ```
//!
//! # Transport modes
//!
//! Each mode changes one transport condition and exercises a
//! distinct consumer response.
//!
//! # What the positive goes through
//!
//! `--kind gridmap --mode publish` drives the **frozen `auga_core::Sink`
//! seam**: it builds a [`Product::Dem`](auga_core::Product) and calls
//! [`Sink::emit`](auga_core::Sink::emit) on a
//! [`DemRosSink`](auga_io::ros::sink::DemRosSink) wrapping the zenoh
//! publisher, so the rate gate and the drop accounting are on the path.
//!
//! `--kind health --mode publish` goes through
//! [`RosSink::emit_message`](auga_io::ros::sink::RosSink::emit_message) on the
//! same publisher — the same rate gate and the same accounting, for a message
//! kind `Product` has no variant for — **and the health message it publishes
//! carries that sink's own [`stats`](auga_io::ros::sink::RosSink::stats)**.
//! That is deliberate and it is the point: a health record whose counters were
//! a hard-coded default would read `offered: 0, emitted: 0,
//! accounting_closed: true` from a process publishing at 5 Hz, and a sink
//! that offered every sample of a run and one that offered none would print
//! the same row. Here they do not: `offered` and `emitted` rise across the run, each
//! record carrying the counters as of the offer before it, so the first record
//! is `offered: 0` and the last is `offered: n − 1`.
//!
//! `--kind cloud` and every control mode call [`RosPublisher::try_publish`] or
//! `publish_encoded` directly, because `Product` has only a `Dem` variant today
//! and no cloud product can be handed to `emit` at all; on those legs the
//! counters in a health message are the publish loop's own running totals.
//!
//! The `rate_hz` on the wire is the **sink's configured rate** — ten times the
//! offer rate, so the gate is not what decides the run — and the published
//! `skipped_by_rate` is the check on that.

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

/// Hand-authored DEM fixture; its fixed values are illustrative, not terrain
/// measurements. The four cells are in strictly ascending [`DemColumn`]
/// order, which is what [`DemProduct::new`] requires.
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

/// The health message, including the caveat this transport can carry and the
/// generic `sink_status` cannot.
///
/// `sink_status` is generic over publishers and reports what *this sink*
/// counted; `dropped: 0` and `accounting_closed: true` therefore mean *"no
/// refusal was reported to me"*, which on `ZenohRosPublisher` is not *"nothing
/// was lost"* — that publisher cannot report zenoh's internal congestion drops.
/// Hand-off queue refusals are counted. A caller that
/// knows its publisher's type can read
/// `ZenohRosPublisher::reports_congestion_drops` and say so **on the wire**,
/// and this function does. Making `sink_status` itself say it would need the
/// capability on the `RosPublisher` seam.
///
/// **Where `stats` comes from, because a counter nobody incremented is a
/// vacuous oracle.** Under `--kind health --mode publish` the caller passes
/// the live [`RosSink`]'s own [`stats`](RosSink::stats) — the sink these
/// messages are actually offered to — so `offered` and `emitted` rise with
/// the run and a leg that published nothing prints zeros for the whole run
/// rather than for one record. Each record carries the counters **as of the
/// offer before it**, so the first record of a run is `offered: 0` and the
/// n-th is `offered: n − 1`; that is the ordering, not a synthetic value.
/// The two places a zero is the measurement are the pre-loop probe (nothing
/// has been offered) and `--mode nopub` (nothing ever is), and those are the
/// only two message builds handed [`SinkStats::default`]. The token occurs
/// once more in this file, as the struct-update base in `Route::stats`, where
/// every field it supplies is one no direct-route counter can move. On the four control
/// modes the sink is bypassed on purpose — the bytes are corrupted or the
/// attachment is wrong — and the counters passed are the publish loop's own
/// running totals, which are still counts of something that happened.
///
/// `rate_hz` is the **sink's own configured rate**, not the offer rate: the
/// example sets it to ten times the offer rate so the rate gate is not what
/// decides the run, and `skipped_by_rate` on the wire is the check on that.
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
            // Pinned byte for byte by the stock-subscriber gate. "Congestion
            // drop" here is zenoh's transport discard; hand-off refusals are
            // counted as `dropped` under backpressure.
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

/// Which of the three paths a sample takes, so that the one the frozen seam
/// defines is exercised rather than only compiled against, and so that the
/// counters a health message publishes come from a sink that ran.
enum Route {
    /// `auga_core::Sink::emit` -> `DemRosSink` -> `ZenohRosPublisher`.
    Seam(Box<DemRosSink<ZenohRosPublisher>>),
    /// `RosSink::emit_message` -> `ZenohRosPublisher`, for the health leg:
    /// the same rate gate and drop accounting as the seam route, over a
    /// message kind `auga_core::Product` has no variant for. Its
    /// `stats()` are what the published health message carries, so the
    /// counters on the wire come from a sink that ran.
    Counted(Box<RosSink<ZenohRosPublisher>>),
    /// `RosPublisher::try_publish` -> `ZenohRosPublisher`. Boxed only to
    /// keep the variants the same size.
    Direct(Box<ZenohRosPublisher>),
}

impl Route {
    /// The counters this route has actually accumulated.
    ///
    /// For the two sink routes these are the sink's own; for the direct
    /// route — the four control modes and the `cloud` positive — they are
    /// the publish loop's running totals, since no sink is on that path.
    /// Nothing here is a default except before the first offer.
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

    // Ten times the offer rate, so a sink's own gate is not what decides this
    // run: every offer is due, and the `skipped_by_rate` printed at the end
    // (and published on the health topic) is the check on that.
    let sink_rate_hz = opt.hz * 10.0;
    let sink_rate = Rate::from_hz(sink_rate_hz).expect("rate is positive and finite");

    // The seam route, for the one product kind `Product` has today; the
    // counted route for the health leg, so the counters it publishes come
    // from a sink that ran rather than from a default.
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
