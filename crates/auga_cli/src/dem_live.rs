//! The command reads no clock. A cloud is published when new
//! frames have been integrated and either the receive queue has been quiet
//! for `settle` (a producer's batch is complete) or the newest frame stamp
//! is at least `period` past the last published one. Every stamp in the map
//! and on the wire is a frame stamp; every wait is a bounded receive timeout.

use std::collections::BTreeMap;
use std::io::Write as _;
use std::time::Duration;

use auga::dem_live::{DemLive, DemLiveParams, count_cells};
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
    pub period: Duration,
    pub stale_after: Option<Duration>,
    pub topic: String,
    pub frame_id: String,
    pub domain: u32,
    pub key: String,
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
    let topic =
        RosTopic::new(options.domain, &options.topic, POINT_CLOUD2).map_err(|e| e.to_string())?;
    let mut publisher = session.declare(&topic).map_err(|e| e.to_string())?;
    eprintln!(
        "dem-live listening key={} publishing {} resolution_m={} frame_id={}",
        options.key,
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
                continue;
            }
            Err(error) => return Err(error.to_string()),
        };
        let due = if let Some((_key, payload)) = received {
            // Only an integrated frame ends an idle spell: refused traffic
            // must not keep the command alive.
            if receive(live, &mut totals, &payload) {
                idle = Duration::ZERO;
            }
            let newest = live.newest().map(auga_core::Timestamp::as_nanos);
            match (newest, last_published) {
                (Some(n), Some(l)) => n.saturating_sub(l) >= period_ns,
                (Some(_), None) => false,
                (None, _) => false,
            }
        } else {
            idle = idle.saturating_add(options.settle);
            if options.idle_exit.is_some_and(|limit| idle >= limit) {
                break;
            }
            true
        };
        if due && totals.pending > 0 {
            cloud_index += 1;
            publish(options, live, &mut publisher, &mut totals, cloud_index);
            last_published = live.newest().map(auga_core::Timestamp::as_nanos);
        }
    }
    if totals.pending > 0 {
        cloud_index += 1;
        publish(options, live, &mut publisher, &mut totals, cloud_index);
    }
    let _ = publisher.drain(Duration::from_secs(5));
    let accepted_puts = publisher.finish().map_err(|e| e.to_string())?;

    let mut stdout = std::io::stdout().lock();
    writeln!(
        stdout,
        "frames_accepted={} frames_refused={} integrate_failed={} seq_gaps={} serials_untracked={} clouds_offered={} clouds_dropped={} accepted_puts={} blocks={} resolution_m={}",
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
    )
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
        "cloud={cloud_index} stamp_ns={} frames={} refused=[{refused}] integrate_failed={} seq_gaps={} observed={} stale={} unobserved={} points={points} blocks={}",
        live.newest().map_or(0, auga_core::Timestamp::as_nanos),
        totals.accepted,
        totals.integrate_failed,
        totals.seq_gaps,
        counts.observed,
        counts.stale,
        counts.unobserved,
        live.blocks(),
    );
}
