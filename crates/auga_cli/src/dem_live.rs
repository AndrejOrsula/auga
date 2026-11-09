//! The command reads no clock. Accepted frames and change
//! reports trigger publication after queue silence of `settle`, or when
//! the newest accepted input stamp is `period` past the last published input.
//! After each depth wait, change input is drained immediately before deciding
//! whether to publish. The change queue stays locked through publication: a
//! report delivered to it before that lock is handled first (unless dropped
//! on overflow). Callbacks blocked during publication, and reports delivered
//! after it, are handled for the next publication. This is a queue-delivery
//! guarantee, not a network-arrival deadline. Cloud/map stamps remain depth
//! stamps. Every wait is a receive timeout.

use std::collections::BTreeMap;
use std::io::Write as _;
use std::time::Duration;

use auga::dem_live::{DemLive, DemLiveParams, count_cells};
use auga_io::ext_change::{self, ExtChangeSubscriber};
use auga_io::ext_depth::{
    ExtDepthSubscriber, SubscribeError, decode, env_session_config, session_config,
};
use auga_io::ros::{POINT_CLOUD2, RosMessage, RosPublisher as _, RosSession, RosTopic};

/// Parsed `dem-live` options.
#[derive(Debug, Clone)]
pub(super) struct Options {
    pub resolution_m: f32,
    pub truncation_voxels: f32,
    pub block_capacity: usize,
    pub w_max: u16,
    pub contradiction_lambda: f32,
    pub change_reset: bool,
    pub period: Duration,
    pub stale_after: Option<Duration>,
    pub topic: String,
    pub frame_id: String,
    pub domain: u32,
    pub node_name: Box<str>,
    pub no_graph: bool,
    pub key: String,
    pub change_key: String,
    pub no_change: bool,
    pub mode: String,
    pub connect: Vec<String>,
    pub listen: Vec<String>,
    pub queue: usize,
    pub settle: Duration,
    pub max_frames: Option<u64>,
    pub max_clouds: Option<u64>,
    pub idle_exit: Option<Duration>,
}

/// Running totals for the stderr period lines and the stdout summary.
#[derive(Debug, Default)]
struct Totals {
    accepted: u64,
    changes_accepted: u64,
    changes_refused: u64,
    newest_input: Option<i64>,
    refused: BTreeMap<&'static str, u64>,
    integrate_failed: u64,
    seq_gaps: u64,
    published: u64,
    publish_dropped: u64,
    pending: u64,
    last_seq: BTreeMap<u32, u64>,
    serials_untracked: u64,
    provenance: Option<String>,
}

/// Serials whose sequence numbers are tracked for gap counting; frames from
/// further serials are still integrated but counted as untracked, so the
/// table cannot grow with the wire.
const MAX_TRACKED_SERIALS: usize = 1024;

pub(super) fn run(options: &Options) -> Result<(), String> {
    let mut live = DemLive::new(DemLiveParams {
        resolution_m: options.resolution_m,
        truncation_voxels: options.truncation_voxels,
        block_capacity: options.block_capacity,
        w_max: options.w_max,
        contradiction_lambda: options.contradiction_lambda,
        change_reset: options.change_reset,
        stale_after: options
            .stale_after
            .map(|d| {
                i64::try_from(d.as_nanos())
                    .map(auga_core::Duration::from_nanos)
                    .map_err(|_| "--stale-after-ms is out of range".to_owned())
            })
            .transpose()?,
    })
    .map_err(|e| e.to_string())?;

    let session = if options.connect.is_empty() && options.listen.is_empty() {
        let config = env_session_config().map_err(|e| {
            format!("cannot read ZENOH_CONFIG ({e}); set ZENOH_CONFIG or pass --connect/--listen")
        })?;
        RosSession::open(config, options.domain).map_err(|e| {
            format!(
                "cannot open ROS domain {} session from ZENOH_CONFIG ({e})",
                options.domain
            )
        })?
    } else {
        let config = session_config(&options.mode, &options.connect, &options.listen)
            .map_err(|e| e.to_string())?;
        RosSession::open(config, options.domain).map_err(|e| e.to_string())?
    };
    let result = run_session(options, &session, &mut live);
    let close = session.close().map_err(|e| e.to_string());
    match (result, close) {
        (Ok(()), Ok(())) => Ok(()),
        (Err(e), Ok(())) => Err(e),
        (Ok(()), Err(c)) => Err(format!("session close failed: {c}")),
        (Err(e), Err(c)) => Err(format!("{e}; session close failed: {c}")),
    }
}

fn run_session(options: &Options, session: &RosSession, live: &mut DemLive) -> Result<(), String> {
    let subscriber = ExtDepthSubscriber::declare(session.zenoh(), &options.key, options.queue)
        .map_err(|e| e.to_string())?;
    let change_subscriber = if options.no_change {
        None
    } else {
        Some(
            ExtChangeSubscriber::declare(session.zenoh(), &options.change_key, options.queue)
                .map_err(|e| e.to_string())?,
        )
    };
    let topic =
        RosTopic::new(options.domain, &options.topic, POINT_CLOUD2).map_err(|e| e.to_string())?;
    let node = if options.no_graph {
        None
    } else {
        Some(
            session
                .declare_node(&options.node_name)
                .map_err(|e| e.to_string())?,
        )
    };
    let mut publisher = node
        .as_ref()
        .map_or_else(|| session.declare(&topic), |node| node.declare(&topic))
        .map_err(|e| e.to_string())?;
    eprintln!(
        "dem-live listening key={} change_key={} publishing {} resolution_m={} frame_id={}",
        options.key,
        if options.no_change {
            "disabled"
        } else {
            &options.change_key
        },
        topic.key_expr(),
        live.resolution_m(),
        options.frame_id
    );

    let mut totals = Totals::default();
    let period_ns = i64::try_from(options.period.as_nanos()).unwrap_or(i64::MAX);
    let mut last_published: Option<i64> = None;
    let mut idle = Duration::ZERO;
    let mut cloud_index = 0_u64;
    loop {
        if options.max_frames.is_some_and(|m| totals.accepted >= m)
            || options.max_clouds.is_some_and(|m| totals.published >= m)
        {
            break;
        }
        let mut depth_activity = false;
        let received = match subscriber.recv_timeout(options.settle) {
            Ok(received) => received,
            Err(error @ (SubscribeError::Oversize { .. } | SubscribeError::Allocation { .. })) => {
                let reason = if matches!(error, SubscribeError::Oversize { .. }) {
                    "oversize"
                } else {
                    "allocation"
                };
                let count = totals.refused.entry(reason).or_default();
                if *count == 0 {
                    eprintln!("frame refused ({reason}, first of its kind): {error}");
                }
                *count += 1;
                depth_activity = true;
                None
            }
            Err(error) => return Err(error.to_string()),
        };
        let depth_activity = depth_activity || received.is_some();
        if let Some((_key, payload)) = received
            && receive(live, &mut totals, &payload)
        {
            idle = Duration::ZERO;
        }
        let accepted_changes = totals.changes_accepted;
        let exit = with_changes(
            change_subscriber.as_ref(),
            live,
            &mut totals,
            |live, totals, change_activity| {
                let activity = depth_activity || change_activity;
                if totals.changes_accepted > accepted_changes {
                    idle = Duration::ZERO;
                }
                let due = if activity {
                    match (totals.newest_input, last_published) {
                        (Some(n), Some(l)) => n.saturating_sub(l) >= period_ns,
                        _ => false,
                    }
                } else {
                    idle = idle.saturating_add(options.settle);
                    if options.idle_exit.is_some_and(|limit| idle >= limit) {
                        return true;
                    }
                    true
                };
                if due && totals.pending > 0 {
                    cloud_index += 1;
                    publish(options, live, &mut publisher, totals, cloud_index);
                    last_published = totals.newest_input;
                }
                false
            },
        )?;
        if exit {
            break;
        }
    }
    if totals.pending > 0 {
        with_changes(
            change_subscriber.as_ref(),
            live,
            &mut totals,
            |live, totals, _| {
                cloud_index += 1;
                publish(options, live, &mut publisher, totals, cloud_index);
            },
        )?;
    }
    let _ = publisher.drain(Duration::from_secs(5));
    let accepted_puts = publisher.finish().map_err(|e| e.to_string())?;

    let mut stdout = std::io::stdout().lock();
    writeln!(
        stdout,
        "frames_accepted={} frames_refused={} integrate_failed={} seq_gaps={} serials_untracked={} clouds_offered={} clouds_dropped={} accepted_puts={} blocks={} resolution_m={} change_reports_accepted={} change_reports_refused={} change_marked_columns={} change_stale_cells={}",
        totals.accepted,
        totals.refused.values().sum::<u64>(),
        totals.integrate_failed,
        totals.seq_gaps,
        totals.serials_untracked,
        totals.published,
        totals.publish_dropped,
        accepted_puts,
        live.blocks(),
        live.resolution_m(),
        totals.changes_accepted,
        totals.changes_refused,
        live.change_marked_columns(),
        live.change_stale_cells(),
    )
    .map_err(|e| e.to_string())
}

/// Handle the bounded queue snapshot and publish in the same critical section.
/// Continuous traffic cannot extend this drain: callbacks wait for its return.
fn with_changes<R>(
    subscriber: Option<&ExtChangeSubscriber>,
    live: &mut DemLive,
    totals: &mut Totals,
    handle: impl FnOnce(&mut DemLive, &mut Totals, bool) -> R,
) -> Result<R, String> {
    let Some(subscriber) = subscriber else {
        return Ok(handle(live, totals, false));
    };
    subscriber
        .with_pending(|payloads, refused| {
            totals.changes_refused = totals.changes_refused.saturating_add(refused);
            let mut activity = refused > 0;
            for (_key, payload) in payloads {
                activity = true;
                receive_change(live, totals, &payload);
            }
            handle(live, totals, activity)
        })
        .map_err(|e| e.to_string())
}

/// Decodes and integrates one payload, counting every outcome; `true` when
/// the frame was integrated.
fn receive(live: &mut DemLive, totals: &mut Totals, payload: &[u8]) -> bool {
    let frame = match decode(payload) {
        Ok(frame) => frame,
        Err(error) => {
            let count = totals.refused.entry(error.reason()).or_default();
            if *count == 0 {
                eprintln!(
                    "frame refused ({}, first of its kind): {error}",
                    error.reason()
                );
            }
            *count += 1;
            return false;
        }
    };
    if totals.last_seq.len() >= MAX_TRACKED_SERIALS && !totals.last_seq.contains_key(&frame.serial)
    {
        totals.serials_untracked = totals.serials_untracked.saturating_add(1);
    } else if let Some(last) = totals.last_seq.insert(frame.serial, frame.seq)
        && frame.seq > last.saturating_add(1)
    {
        totals.seq_gaps = totals.seq_gaps.saturating_add(frame.seq - last - 1);
    }
    match live.integrate(&frame) {
        Ok(_) => {
            totals.accepted += 1;
            totals.newest_input = Some(
                totals
                    .newest_input
                    .map_or(frame.stamp_ns, |n| n.max(frame.stamp_ns)),
            );
            totals.pending += 1;
            if totals.provenance.as_deref() != Some(frame.provenance.as_str()) {
                eprintln!("provenance serial={} {:?}", frame.serial, frame.provenance);
                totals.provenance = Some(frame.provenance);
            }
            true
        }
        Err(error) => {
            totals.integrate_failed += 1;
            eprintln!(
                "integrate refused serial={} seq={}: {error}",
                frame.serial, frame.seq
            );
            false
        }
    }
}

/// Accepts a report as publish-triggering input, including empty reports.
fn receive_change(live: &mut DemLive, totals: &mut Totals, payload: &[u8]) -> bool {
    let report = match ext_change::decode(payload) {
        Ok(report) => report,
        Err(error) => {
            totals.changes_refused += 1;
            eprintln!("change report refused ({}): {error}", error.reason());
            return false;
        }
    };
    if let Err(error) = live.apply_change(&report) {
        totals.changes_refused += 1;
        eprintln!(
            "change report refused source={} seq={}: {error}",
            report.source, report.seq
        );
        return false;
    }
    totals.changes_accepted += 1;
    totals.pending += 1;
    totals.newest_input = Some(
        totals
            .newest_input
            .map_or(report.stamp_ns, |n| n.max(report.stamp_ns)),
    );
    eprintln!(
        "change provenance source={} {:?}",
        report.source, report.provenance
    );
    true
}

/// Rebuilds the DEM, publishes its cloud and prints one period line.
fn publish(
    options: &Options,
    live: &mut DemLive,
    publisher: &mut auga_io::ros::ZenohRosPublisher,
    totals: &mut Totals,
    cloud_index: u64,
) {
    totals.pending = 0;
    let cells = match live.dem() {
        Ok(cells) => cells,
        Err(error) => {
            eprintln!("cloud={cloud_index} dem rebuild refused: {error}");
            return;
        }
    };
    let counts = count_cells(&cells);
    let points = match live.point_cloud(&cells, &options.frame_id) {
        Ok(Some(cloud)) => {
            let points = u64::from(cloud.width) * u64::from(cloud.height);
            match publisher.try_publish(&RosMessage::PointCloud2(cloud)) {
                Ok(()) => totals.published += 1,
                Err(error) => {
                    totals.publish_dropped += 1;
                    eprintln!("cloud publish dropped: {error}");
                }
            }
            points
        }
        Ok(None) => 0,
        Err(error) => {
            eprintln!("cloud encode refused: {error}");
            0
        }
    };
    let refused = totals
        .refused
        .iter()
        .map(|(reason, n)| format!("{reason}:{n}"))
        .collect::<Vec<_>>()
        .join(",");
    eprintln!(
        "cloud={cloud_index} stamp_ns={} frames={} refused=[{refused}] integrate_failed={} seq_gaps={} observed={} stale={} unobserved={} points={points} blocks={} change_reports_accepted={} change_reports_refused={} change_marked_columns={} change_stale_cells={} change_reset_columns={}",
        live.newest().map_or(0, auga_core::Timestamp::as_nanos),
        totals.accepted,
        totals.integrate_failed,
        totals.seq_gaps,
        counts.observed,
        counts.stale,
        counts.unobserved,
        live.blocks(),
        totals.changes_accepted,
        totals.changes_refused,
        live.change_marked_columns(),
        live.change_stale_cells(),
        live.reset_columns(),
    );
}
