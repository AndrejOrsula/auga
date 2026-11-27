//! Publish a validated replay timeline once on the stock ROS topics.

use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

use auga::pipeline::{ReplayTimeline, replay_timeline};
use auga_io::ros::transport::{DIAGNOSTIC_ARRAY, GRID_MAP, POINT_CLOUD2, RosSession, RosTopic};

/// Read and validate the full timeline before opening ROS transport.
pub(super) fn run(session_path: &Path, node_name: &str, no_graph: bool) -> Result<(), String> {
    let bytes = fs::read(session_path)
        .map_err(|error| format!("cannot read {}: {error}", session_path.display()))?;
    let timeline = replay_timeline(&bytes).map_err(|error| error.to_string())?;
    let first_stamp = validate_timeline(&timeline)?;

    let session = RosSession::open_from_env(0).map_err(|_| {
        "cannot open a ROS session on domain 0. Set ZENOH_CONFIG to a readable Zenoh configuration (.json, .json5, .yaml, or .yml) and check its endpoints.".to_owned()
    })?;
    let counts = publish_and_close(
        session,
        |session| publish_timeline(session, &timeline, first_stamp, node_name, no_graph),
        |session| session.close().map_err(|error| error.to_string()),
    )?;
    print_summary(&timeline, counts)
}

/// Publish once, then close the owned session.
fn publish_and_close<S>(
    session: S,
    publish: impl FnOnce(&S) -> Result<AcceptedPuts, PublishFailure>,
    close: impl FnOnce(S) -> Result<(), String>,
) -> Result<AcceptedPuts, String> {
    let publication = publish(&session);
    let close = close(session);
    match (publication, close) {
        (Ok(counts), Ok(())) => Ok(counts),
        (Err(failure), Ok(())) => Err(failure.message()),
        (Ok(counts), Err(close_error)) => Err(format!(
            "publication finished with accepted puts dem={} cloud={} health={}; could not close the session: {close_error}",
            counts.dem, counts.cloud, counts.health
        )),
        (Err(failure), Err(close_error)) => Err(format!(
            "{}; could not close the session: {close_error}",
            failure.message()
        )),
    }
}

/// Validate recorded offsets from the first corrected stamp before transport.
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

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct AcceptedPuts {
    dem: u64,
    cloud: u64,
    health: u64,
}

#[derive(Debug)]
struct PublishFailure {
    counts: AcceptedPuts,
    cause: String,
}

impl PublishFailure {
    fn message(self) -> String {
        format!(
            "publication failed after these accepted puts dem={} cloud={} health={}: {}",
            self.counts.dem, self.counts.cloud, self.counts.health, self.cause
        )
    }
}

/// Declare the standard topics and send each snapshot's stored CDR.
fn publish_timeline(
    session: &RosSession,
    timeline: &ReplayTimeline,
    first_stamp: i64,
    node_name: &str,
    no_graph: bool,
) -> Result<AcceptedPuts, PublishFailure> {
    let node = if no_graph {
        None
    } else {
        Some(
            session
                .declare_node(node_name)
                .map_err(|error| PublishFailure {
                    counts: AcceptedPuts::default(),
                    cause: format!("cannot declare ROS node: {error}"),
                })?,
        )
    };
    let declare = |topic: &str, support| {
        RosTopic::new(0, topic, support)
            .map_err(|error| error.to_string())
            .and_then(|topic| {
                node.as_ref()
                    .map_or_else(|| session.declare(&topic), |node| node.declare(&topic))
                    .map_err(|error| error.to_string())
            })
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

    // Map recorded offsets to process-local deadlines after transport setup.
    let origin = Instant::now();
    let publication = (|| -> Result<(), String> {
        for (index, snapshot) in timeline.snapshots.iter().enumerate() {
            let elapsed = i128::from(snapshot.stamp.as_nanos()) - i128::from(first_stamp);
            let offset = u64::try_from(elapsed)
                .map(Duration::from_nanos)
                .map_err(|_| format!("snapshot {index} duration does not fit monotonic clock"))?;
            let deadline = origin.checked_add(offset).ok_or_else(|| {
                format!("snapshot {index} deadline exceeds monotonic clock range")
            })?;
            std::thread::sleep(deadline.saturating_duration_since(Instant::now()));

            for (name, publisher, payload) in [
                ("DEM", &mut dem, &snapshot.ros_products.serialized[0]),
                ("cloud", &mut cloud, &snapshot.ros_products.serialized[1]),
                ("health", &mut health, &snapshot.ros_products.serialized[2]),
            ] {
                publisher
                    .publish_encoded_blocking(payload.clone())
                    .map_err(|error| format!("{name} put for snapshot {index} failed: {error}"))?;
            }
        }
        Ok(())
    })();

    let mut counts = AcceptedPuts::default();
    let mut failure = None;
    for (name, publisher, count) in [
        ("DEM", dem, &mut counts.dem),
        ("cloud", cloud, &mut counts.cloud),
        ("health", health, &mut counts.health),
    ] {
        // Drain and finish every publisher so accepted counts survive failures.
        let _ = publisher.drain(Duration::MAX);
        *count = publisher.published();
        match publisher.finish() {
            Ok(accepted) => *count = accepted,
            Err(error) => {
                failure.get_or_insert_with(|| format!("{name} put failed: {error}"));
            }
        }
    }
    if let Some(cause) = failure.or_else(|| publication.err()) {
        return Err(PublishFailure { counts, cause });
    }
    Ok(counts)
}

/// Print timeline accounting separately from accepted transport puts.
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

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;

    use super::{AcceptedPuts, PublishFailure, publish_and_close};

    fn counts() -> AcceptedPuts {
        AcceptedPuts {
            dem: 2,
            cloud: 1,
            health: 0,
        }
    }

    fn assert_close_behavior(
        publication: Result<AcceptedPuts, PublishFailure>,
        close_result: Result<(), String>,
        expected: Result<AcceptedPuts, String>,
    ) {
        let calls = Rc::new(RefCell::new(Vec::new()));
        let publish_calls = Rc::clone(&calls);
        let close_calls = Rc::clone(&calls);
        let actual = publish_and_close(
            (),
            move |()| {
                publish_calls.borrow_mut().push("publish");
                publication
            },
            move |()| {
                close_calls.borrow_mut().push("close");
                close_result
            },
        );
        assert_eq!(actual, expected);
        assert_eq!(*calls.borrow(), ["publish", "close"]);
    }

    #[test]
    fn success_and_close_success_returns_counts_and_closes_once() {
        assert_close_behavior(Ok(counts()), Ok(()), Ok(counts()));
    }

    #[test]
    fn publication_error_closes_once_and_preserves_partial_counts() {
        assert_close_behavior(
            Err(PublishFailure {
                counts: counts(),
                cause: "publish failed".to_owned(),
            }),
            Ok(()),
            Err(
                "publication failed after these accepted puts dem=2 cloud=1 health=0: publish failed"
                    .to_owned(),
            ),
        );
    }

    #[test]
    fn close_error_after_publication_preserves_counts_and_cause() {
        assert_close_behavior(
            Ok(counts()),
            Err("close failed".to_owned()),
            Err("publication finished with accepted puts dem=2 cloud=1 health=0; could not close the session: close failed".to_owned()),
        );
    }

    #[test]
    fn publication_and_close_errors_are_both_preserved() {
        assert_close_behavior(
            Err(PublishFailure {
                counts: counts(),
                cause: "publish failed".to_owned(),
            }),
            Err("close failed".to_owned()),
            Err("publication failed after these accepted puts dem=2 cloud=1 health=0: publish failed; could not close the session: close failed".to_owned()),
        );
    }
}
