//! Finite publication of validated replay snapshots on the stock ROS topics.

use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

use auga::pipeline::{ReplayTimeline, replay_timeline};
use auga_io::ros::transport::{DIAGNOSTIC_ARRAY, GRID_MAP, POINT_CLOUD2, RosSession, RosTopic};

/// Reads and validates a complete timeline before opening the ROS transport.
pub(super) fn run(session_path: &Path) -> Result<(), String> {
    let bytes = fs::read(session_path)
        .map_err(|error| format!("cannot read {}: {error}", session_path.display()))?;
    let timeline = replay_timeline(&bytes).map_err(|error| error.to_string())?;
    let first_stamp = validate_timeline(&timeline)?;

    let session = RosSession::open_from_env(0).map_err(|_| {
        "cannot open ROS domain 0 session; set ZENOH_CONFIG to a readable Zenoh JSON5 configuration file and check its endpoints".to_owned()
    })?;
    let publication = publish_timeline(&session, &timeline, first_stamp);
    let close = session.close().map_err(|error| error.to_string());

    match (publication, close) {
        (Ok(counts), Ok(())) => print_summary(&timeline, counts),
        (Err(failure), Ok(())) => Err(failure.message()),
        (Ok(counts), Err(close_error)) => Err(format!(
            "publication completed with accepted puts dem={} cloud={} health={}; session close failed: {close_error}",
            counts.dem, counts.cloud, counts.health
        )),
        (Err(failure), Err(close_error)) => Err(format!(
            "{}; session close failed: {close_error}",
            failure.message()
        )),
    }
}

/// Recorded offsets from the first corrected stamp, checked before transport.
fn validate_timeline(timeline: &ReplayTimeline) -> Result<i64, String> {
    let Some(first) = timeline.snapshots.first() else {
        return Err("validated replay timeline has no snapshots".to_owned());
    };
    let first_stamp = first.stamp.as_nanos();
    let mut previous = None;
    for snapshot in &timeline.snapshots {
        if snapshot.ros_products.serialized.len() != 3 {
            return Err(format!(
                "validated replay snapshot has {} serialized ROS products; expected 3",
                snapshot.ros_products.serialized.len()
            ));
        }
        let stamp = snapshot.stamp.as_nanos();
        if previous.is_some_and(|value| stamp <= value) {
            return Err("replay timeline snapshot stamps are not strictly increasing".to_owned());
        }
        let elapsed = i128::from(stamp) - i128::from(first_stamp);
        u64::try_from(elapsed)
            .map_err(|_| "replay timeline duration does not fit monotonic clock".to_owned())?;
        previous = Some(stamp);
    }
    Ok(first_stamp)
}

#[derive(Debug, Default, Clone, Copy)]
struct AcceptedPuts {
    dem: usize,
    cloud: usize,
    health: usize,
}

#[derive(Debug)]
struct PublishFailure {
    counts: AcceptedPuts,
    cause: String,
}

impl PublishFailure {
    fn message(self) -> String {
        format!(
            "publication failed after accepted puts dem={} cloud={} health={}: {}",
            self.counts.dem, self.counts.cloud, self.counts.health, self.cause
        )
    }
}

/// Declares the established topics and sends each snapshot's stored CDR.
fn publish_timeline(
    session: &RosSession,
    timeline: &ReplayTimeline,
    first_stamp: i64,
) -> Result<AcceptedPuts, PublishFailure> {
    let declare = |topic: &str, support| {
        RosTopic::new(0, topic, support)
            .map_err(|error| error.to_string())
            .and_then(|topic| session.declare(&topic).map_err(|error| error.to_string()))
    };
    let mut dem = declare("/auga/dem", GRID_MAP).map_err(|cause| PublishFailure {
        counts: AcceptedPuts::default(),
        cause: format!("cannot declare DEM publisher: {cause}"),
    })?;
    let mut cloud = declare("/auga/cloud", POINT_CLOUD2).map_err(|cause| PublishFailure {
        counts: AcceptedPuts::default(),
        cause: format!("cannot declare cloud publisher: {cause}"),
    })?;
    let mut health = declare("/auga/health", DIAGNOSTIC_ARRAY).map_err(|cause| PublishFailure {
        counts: AcceptedPuts::default(),
        cause: format!("cannot declare health publisher: {cause}"),
    })?;

    // Transport setup is complete; recorded time now maps to process-local time.
    let origin = Instant::now();
    let mut counts = AcceptedPuts::default();
    for (index, snapshot) in timeline.snapshots.iter().enumerate() {
        let elapsed = i128::from(snapshot.stamp.as_nanos()) - i128::from(first_stamp);
        let offset = u64::try_from(elapsed)
            .map(Duration::from_nanos)
            .map_err(|_| PublishFailure {
                counts,
                cause: format!("snapshot {index} duration does not fit monotonic clock"),
            })?;
        let deadline = origin.checked_add(offset).ok_or_else(|| PublishFailure {
            counts,
            cause: format!("snapshot {index} deadline exceeds monotonic clock range"),
        })?;
        std::thread::sleep(deadline.saturating_duration_since(Instant::now()));

        if let Err(error) = dem.publish_encoded(snapshot.ros_products.serialized[0].clone()) {
            return Err(PublishFailure {
                counts,
                cause: format!("DEM put for snapshot {index} failed: {error}"),
            });
        }
        counts.dem += 1;
        if let Err(error) = cloud.publish_encoded(snapshot.ros_products.serialized[1].clone()) {
            return Err(PublishFailure {
                counts,
                cause: format!("cloud put for snapshot {index} failed: {error}"),
            });
        }
        counts.cloud += 1;
        if let Err(error) = health.publish_encoded(snapshot.ros_products.serialized[2].clone()) {
            return Err(PublishFailure {
                counts,
                cause: format!("health put for snapshot {index} failed: {error}"),
            });
        }
        counts.health += 1;
    }
    Ok(counts)
}

/// Prints timeline accounting separately from successful transport puts.
fn print_summary(timeline: &ReplayTimeline, counts: AcceptedPuts) -> Result<(), String> {
    use std::io::Write as _;

    let mut stdout = std::io::stdout().lock();
    writeln!(
        stdout,
        "snapshots={} scheduled_samples={} skipped_deadlines={} gap_observations={} accepted_puts_dem={} accepted_puts_cloud={} accepted_puts_health={} subscriber_receipts=unmeasured",
        timeline.snapshots.len(),
        timeline.scheduled_samples,
        timeline.skipped_deadlines,
        timeline.gap_observations,
        counts.dem,
        counts.cloud,
        counts.health,
    )
    .map_err(|error| error.to_string())
}
