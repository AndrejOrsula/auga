//! One scripted session drives every check in this file.
//!
//! Every number asserted below is hand-derived from the schedule in
//! [`SCHEDULE`], not read back out of the implementation.

use auga_core::config::ConfigHash;
use auga_core::{
    Body, BodyId, Capability, CapabilitySet, ClockModel, DeviceProvenance, Duration, HealthState,
    Observation, Payload, Pose, PositiveFinite, Probability, Recorder, Replayer, Rotation,
    SessionEvent, SourceDescriptor, SourceId, Timestamp, World,
};
use auga_io::mocap::health::{
    HealthPolicy, MarkerCount, MocapHealthMonitor, Residual, SourceMocapHealth, TrackingValidity,
};
use auga_io::session::{SessionHeader, SessionRecorder, SessionReplayer};
use auga_io::synthetic::{PlannedMarkerSet, PlannedTracking, SyntheticNatNetSource};
use natnet::Version;

const SOURCE: u32 = 1;
const ROVER: u32 = 3;
const TOOL: u32 = 4;

/// Synthetic fixture cadence: 120 frames/s.
const RATE_HZ: f64 = 120.0;

/// Nominal residual the tracker reports for a well-fitted body, metres.
/// `f32` because that is the wire type — `f32` → `f64` is lossless, so the
/// decoded value is exactly `f64::from(NOMINAL_RESIDUAL)` and the assertions
/// need no tolerance.
const NOMINAL_RESIDUAL: f32 = 0.002;

/// The injected spike, metres: an order of magnitude above nominal and nearly
/// ten times the declared threshold.
const SPIKE_RESIDUAL: f32 = 0.047;

/// The declared spike threshold, metres.
const SPIKE_THRESHOLD: f64 = 5e-3;

/// One scripted frame: its NatNet frame number, whether the tool is tracked,
/// the rover's reported residual, and how many wand markers the frame carries.
struct Scripted {
    frame: i32,
    tool_tracked: bool,
    rover_residual: f32,
    wand_markers: usize,
}

/// The schedule. Frame numbers **4 and 5 are never emitted** (a two-frame
/// drop); the tool is a scheduled dropout on frames 7, 8 and 9 (a three-frame
/// tracking gap); the rover's residual spikes on frame 11; frame 9 carries no
/// markers at all (a reported empty marker frame, which is not the same as
/// never reporting one).
const SCHEDULE: [Scripted; 10] = [
    Scripted {
        frame: 1,
        tool_tracked: true,
        rover_residual: NOMINAL_RESIDUAL,
        wand_markers: 3,
    },
    Scripted {
        frame: 2,
        tool_tracked: true,
        rover_residual: NOMINAL_RESIDUAL,
        wand_markers: 3,
    },
    Scripted {
        frame: 3,
        tool_tracked: true,
        rover_residual: NOMINAL_RESIDUAL,
        wand_markers: 3,
    },
    // frames 4 and 5 dropped on the wire
    Scripted {
        frame: 6,
        tool_tracked: true,
        rover_residual: NOMINAL_RESIDUAL,
        wand_markers: 3,
    },
    Scripted {
        frame: 7,
        tool_tracked: false,
        rover_residual: NOMINAL_RESIDUAL,
        wand_markers: 3,
    },
    Scripted {
        frame: 8,
        tool_tracked: false,
        rover_residual: NOMINAL_RESIDUAL,
        wand_markers: 3,
    },
    Scripted {
        frame: 9,
        tool_tracked: false,
        rover_residual: NOMINAL_RESIDUAL,
        wand_markers: 0,
    },
    Scripted {
        frame: 10,
        tool_tracked: true,
        rover_residual: NOMINAL_RESIDUAL,
        wand_markers: 3,
    },
    Scripted {
        frame: 11,
        tool_tracked: true,
        rover_residual: SPIKE_RESIDUAL,
        wand_markers: 3,
    },
    Scripted {
        frame: 12,
        tool_tracked: true,
        rover_residual: NOMINAL_RESIDUAL,
        wand_markers: 3,
    },
];

fn descriptor() -> SourceDescriptor {
    SourceDescriptor {
        source: SourceId::new(SOURCE),
        // Deployment identity lives here and nowhere else. Nothing
        // below reads it; `device_provenance_cannot_reach_a_health_value`
        // in the unit tests proves it cannot.
        provenance: DeviceProvenance {
            vendor: Some("SYNTHETIC".to_owned()),
            model: Some("fictional marker tracker".to_owned()),
            firmware: Some("fixture-only".to_owned()),
            deployment: Some("synthetic test".to_owned()),
            ..DeviceProvenance::default()
        },
        capabilities: CapabilitySet::from_slice(&[
            Capability::OpticalTracking,
            Capability::Pose,
            Capability::Markers,
        ]),
        nominal_rate_hz: None,
        calibration: None,
        shutter: None,
    }
}

fn policy() -> HealthPolicy {
    HealthPolicy::new(
        SPIKE_THRESHOLD,
        // Two consecutive missed pose frames degrade the source: at the
        // fixture's 120 Hz cadence that is ~17 ms of unexplained absence.
        2,
        // Half a second with no evidence of a claimed kind is "down".
        Duration::from_nanos(500_000_000),
        // 12 ms: 1.44 nominal periods, so a single skipped frame is late.
        Duration::from_nanos(12_000_000),
    )
    .expect("declared thresholds are valid")
}

fn monitor() -> MocapHealthMonitor {
    MocapHealthMonitor::new(&descriptor(), policy()).expect("a mocap tracking descriptor")
}

fn pose(body: u32, x: f64) -> Pose<Body, World> {
    Pose::<Body, World>::from_parts(BodyId::new(body), (), [x, 0.0, 0.5], Rotation::identity())
        .expect("finite pose")
}

/// The observation pair one scripted frame produces: the poses payload and
/// the markers payload, both decoded from the *same* datagram by the frozen
/// strict negotiated decoder.
fn observations(src: &SyntheticNatNetSource, s: &Scripted) -> [Observation; 2] {
    let true_time = f64::from(s.frame) / RATE_HZ;
    let rover = PlannedTracking::tracked(BodyId::new(ROVER), pose(ROVER, 1.0), s.rover_residual);
    let tool = if s.tool_tracked {
        PlannedTracking::tracked(BodyId::new(TOOL), pose(TOOL, 2.0), NOMINAL_RESIDUAL)
    } else {
        PlannedTracking::dropout(BodyId::new(TOOL))
    };
    // Three wand markers, at coordinates exactly representable in `f32`.
    let wand = [[0.5, -1.0, 2.0], [0.25, 0.125, -0.5], [0.0, 0.0, 1.5]];
    let sets: Vec<PlannedMarkerSet<'_>> = if s.wand_markers == 0 {
        Vec::new()
    } else {
        vec![PlannedMarkerSet {
            name: "SYNTHETIC wand",
            markers: &wand[..s.wand_markers],
        }]
    };
    let datagram = src
        .planned_datagram(s.frame, true_time, &[rover, tool], &sets)
        .expect("checked synthetic datagram");
    [
        src.decode(&datagram).expect("real wire bytes decode"),
        src.decode_markers(&datagram)
            .expect("real wire bytes decode"),
    ]
}

/// Every observation the scripted session produces, in production order.
fn session_observations() -> Vec<Observation> {
    let src = SyntheticNatNetSource::new(SourceId::new(SOURCE), Version::V4_1, 1_000_000, 0.0);
    SCHEDULE
        .iter()
        .flat_map(|s| observations(&src, s))
        .collect()
}

fn record_then_replay(events: &[SessionEvent]) -> (SourceMocapHealth, u64, Vec<u8>) {
    let header = SessionHeader::new(
        ConfigHash::from_bytes([0x33; 32]),
        "[mocap]\nrate_hz = 120.0\n".to_owned(),
    );
    let mut recorder = SessionRecorder::new(header).expect("header fits the container");
    for event in events {
        recorder.record(event).expect("within the declared bounds");
    }
    let bytes = recorder.finish().expect("event count fits");

    let mut replayer = SessionReplayer::open(&bytes).expect("a valid container");
    let mut monitor = monitor();
    while let Some(event) = replayer.next() {
        monitor
            .observe_event(&event)
            .expect("the replayed stream is this source's own");
    }
    (monitor.report(), monitor.digest(), bytes)
}

/// The four health products, checked against the hand-derived schedule.
fn assert_schedule_facts(r: &SourceMocapHealth) {
    // -- frame / drop / gap ----------------------------------------------
    // Ten scripted frames, two payloads each.
    assert_eq!(r.continuity.observations, 20);
    assert_eq!(r.continuity.frames, 10);
    assert_eq!(
        r.continuity.repeated, 10,
        "the markers payload shares its frame number"
    );
    assert_eq!(r.continuity.first_seq, Some(1));
    assert_eq!(r.continuity.last_seq, Some(12));
    // Frame numbers 4 and 5 were never emitted.
    assert_eq!(r.continuity.dropped, 2);
    assert_eq!(r.continuity.longest_drop_run, 2);
    assert_eq!(r.continuity.out_of_order, 0);
    assert_eq!(r.continuity.foreign_payloads, 0);
    // Both scripted bodies carry distinct non-negative streaming ids, so no
    // frame names one of them twice.
    assert_eq!(r.continuity.duplicate_bodies, 0);
    // 12 frame numbers span the session; 2 of them never arrived.
    assert_eq!(r.continuity.expected_frames(), Some(12));
    let drop_fraction = r.continuity.drop_fraction().expect("two frames or more");
    assert!(
        (drop_fraction - 2.0 / 12.0).abs() < 1e-12,
        "drop fraction {drop_fraction}"
    );
    // The 3 → 6 step spans three nominal periods: 3/120 s = 25 ms. The
    // decoder truncates an f64 second count to whole nanoseconds, so the
    // assertion is a hand-derived ±2 ns band rather than an exact literal.
    let longest = r.continuity.longest_interval().expect("two frames or more");
    assert!(
        (24_999_998..=25_000_000).contains(&longest.as_nanos()),
        "longest interval {} ns, expected ~25 ms",
        longest.as_nanos()
    );
    assert_eq!(
        r.continuity.late_frames, 1,
        "only the 3 -> 6 step exceeds 12 ms"
    );

    // -- marker count ----------------------------------------------------
    assert_eq!(
        r.markers.total,
        MarkerCount::Reported {
            latest: 3,
            min: 0,
            max: 3,
            frames: 10,
            empty_frames: 1,
        }
    );
    assert_eq!(
        r.markers.unlabelled,
        MarkerCount::Reported {
            latest: 3,
            min: 0,
            max: 3,
            frames: 10,
            empty_frames: 1,
        }
    );
    assert_eq!(
        r.markers.labelled,
        MarkerCount::Reported {
            latest: 0,
            min: 0,
            max: 0,
            frames: 10,
            empty_frames: 10,
        }
    );
    assert_eq!(r.markers.distinct_labels_latest, Some(0));

    // -- tracking validity -----------------------------------------------
    let tool = r.body(BodyId::new(TOOL)).expect("the tool was seen");
    assert_eq!(tool.pose_frames, 10);
    assert_eq!(tool.valid_frames, 7);
    assert_eq!(
        tool.gap_frames, 3,
        "frames 7, 8 and 9 were scheduled dropouts"
    );
    assert_eq!(tool.longest_gap_frames, 3);
    assert_eq!(tool.valid_fraction(), Some(0.7));
    // It recovered on frame 10 and is valid at the end of the session.
    assert!(matches!(
        tool.validity,
        TrackingValidity::Valid { seq: 12, .. }
    ));

    let rover = r.body(BodyId::new(ROVER)).expect("the rover was seen");
    assert_eq!(rover.pose_frames, 10);
    assert_eq!(rover.valid_frames, 10);
    assert_eq!(rover.gap_frames, 0);
    assert_eq!(rover.longest_gap_frames, 0);
    assert_eq!(rover.valid_fraction(), Some(1.0));

    // A body that never appeared has no row at all — not a 0 % row.
    assert!(r.body(BodyId::new(99)).is_none());
    assert_eq!(r.bodies.len(), 2);

    // -- residual --------------------------------------------------------
    // Exactly the planned f32 values, widened losslessly to f64.
    assert_eq!(
        rover.residual,
        Residual::Reported(f64::from(NOMINAL_RESIDUAL))
    );
    assert_eq!(
        rover.max_residual,
        Residual::Reported(f64::from(SPIKE_RESIDUAL))
    );
    assert_eq!(rover.residual_spikes, 1, "frame 11 only");
    assert_eq!(rover.malformed_residuals, 0);
    // The tool never spiked, and its dropout frames produced no residual at
    // all rather than a zero.
    assert_eq!(tool.residual_spikes, 0);
    assert_eq!(
        tool.max_residual,
        Residual::Reported(f64::from(NOMINAL_RESIDUAL))
    );
    assert_eq!(
        r.worst_residual(),
        Residual::Reported(f64::from(SPIKE_RESIDUAL))
    );
    assert!(
        f64::from(SPIKE_RESIDUAL) > SPIKE_THRESHOLD,
        "the spike must actually exceed the declared threshold"
    );

    // -- the rolled-up state ---------------------------------------------
    // Frame 12 is clean: no drop on the 11 -> 12 step, no gap, no spike.
    let state = r.state.expect("the session was observed");
    assert_eq!(state.state, HealthState::Ok);
    assert!(
        !r.reasons.any(),
        "clean at the end of the session: {:?}",
        r.reasons
    );
    assert!(r.bodies_in_gap().is_empty());
}

/// The synthetic frame sequence contains a dropout and a residual spike;
/// the health output reports both.
#[test]
fn a_dropout_and_a_residual_spike_reach_health_output() {
    let mut monitor = monitor();
    for obs in session_observations() {
        monitor.observe(&obs).expect("this source's own stream");
    }
    assert_schedule_facts(&monitor.report());
}

/// The gap and the spike are visible **while they are happening**, not only
/// as end-of-session counters — a report that only ever showed totals would
/// pass the test above without ever having reported a degraded source.
#[test]
fn the_gap_and_the_spike_degrade_the_source_while_they_last() {
    let src = SyntheticNatNetSource::new(SourceId::new(SOURCE), Version::V4_1, 1_000_000, 0.0);
    let mut monitor = monitor();
    let mut states = Vec::new();
    for s in &SCHEDULE {
        for obs in observations(&src, s) {
            monitor.observe(&obs).expect("this source's own stream");
        }
        let r = monitor.report();
        states.push((
            s.frame,
            r.state.expect("observed").state,
            r.reasons.tracking_gap,
            r.reasons.residual_spike,
            r.body(BodyId::new(TOOL))
                .expect("seen")
                .validity
                .gap_frames(),
        ));
    }

    // Hand-derived, frame by frame:
    //   1,2,3   clean
    //   6       two frame numbers missing and a 25 ms interval  -> Degraded
    //   7       tool gap = 1, below the declared two-frame bound -> Ok
    //   8,9     tool gap = 2, 3                                  -> Degraded
    //   10      tool valid again                                 -> Ok
    //   11      rover residual 47 mm > 5 mm                      -> Degraded
    //   12      clean                                            -> Ok
    let expected = [
        (1, HealthState::Ok, false, false, 0),
        (2, HealthState::Ok, false, false, 0),
        (3, HealthState::Ok, false, false, 0),
        (6, HealthState::Degraded, false, false, 0),
        (7, HealthState::Ok, false, false, 1),
        (8, HealthState::Degraded, true, false, 2),
        (9, HealthState::Degraded, true, false, 3),
        (10, HealthState::Ok, false, false, 0),
        (11, HealthState::Degraded, false, true, 0),
        (12, HealthState::Ok, false, false, 0),
    ];
    assert_eq!(states, expected);
}

/// A delayed poses payload for a closed frame is continuity evidence, but it
/// cannot make a body valid again or reset its current gap.
#[test]
fn a_delayed_closed_frame_pose_does_not_clear_the_current_body_gap() {
    let src = SyntheticNatNetSource::new(SourceId::new(SOURCE), Version::V4_1, 1_000_000, 0.0);
    let mut monitor = monitor();

    let frame_1 = Scripted {
        frame: 1,
        tool_tracked: true,
        rover_residual: NOMINAL_RESIDUAL,
        wand_markers: 3,
    };
    let frame_2 = Scripted {
        frame: 2,
        tool_tracked: false,
        rover_residual: NOMINAL_RESIDUAL,
        wand_markers: 3,
    };
    let frame_1_observations = observations(&src, &frame_1);
    for obs in &frame_1_observations {
        monitor.observe(obs).expect("frame 1 folds");
    }
    for obs in observations(&src, &frame_2) {
        monitor.observe(&obs).expect("frame 2 folds");
    }

    // The delayed observation carries the original frame 1 stamp and valid
    // tool pose, after frame 2 already established a one-frame gap.
    monitor
        .observe(&frame_1_observations[0])
        .expect("closed-frame continuity is counted");

    let report = monitor.report();
    let tool = report.body(BodyId::new(TOOL)).expect("tool was seen");
    assert_eq!(tool.validity.gap_frames(), 1);
    assert_eq!(tool.pose_frames, 2);
    assert_eq!(tool.valid_frames, 1);
    assert_eq!(tool.gap_frames, 1);
    assert_eq!(tool.last_valid, frame_1_observations[0].stamp);
    assert_eq!(report.continuity.observations, 5);
    assert_eq!(report.continuity.frames, 2);
    assert_eq!(report.continuity.last_seq, Some(2));
    assert_eq!(report.continuity.out_of_order, 1);
    assert!(report.reasons.out_of_order);
}

/// A delayed marker payload contributes stream continuity evidence without
/// replacing the newest marker counts or timestamp.
#[test]
fn a_delayed_closed_frame_marker_does_not_replace_latest_marker_health() {
    let src = SyntheticNatNetSource::new(SourceId::new(SOURCE), Version::V4_1, 1_000_000, 0.0);
    let mut monitor = monitor();
    let frame_1 = Scripted {
        frame: 1,
        tool_tracked: true,
        rover_residual: NOMINAL_RESIDUAL,
        wand_markers: 1,
    };
    let frame_2 = Scripted {
        frame: 2,
        tool_tracked: true,
        rover_residual: NOMINAL_RESIDUAL,
        wand_markers: 3,
    };
    let mut old_markers = observations(&src, &frame_1)
        .into_iter()
        .find(|obs| matches!(obs.payload, Payload::Markers(_)))
        .expect("frame 1 marker payload");
    if let Payload::Markers(markers) = &mut old_markers.payload {
        for marker in markers {
            marker.label = Some(10);
        }
    }
    let mut frame_2_observations = observations(&src, &frame_2);
    if let Payload::Markers(markers) = &mut frame_2_observations[1].payload {
        for (marker, label) in markers.iter_mut().zip([20, 21, 22]) {
            marker.label = Some(label);
        }
    }
    for obs in observations(&src, &frame_1)
        .into_iter()
        .chain(frame_2_observations)
    {
        monitor.observe(&obs).expect("current frames fold");
    }
    let latest = monitor.report().markers;
    assert_eq!(latest.total.latest(), Some(3));
    assert_eq!(latest.distinct_labels_latest, Some(3));
    assert!(
        latest
            .latest_stamp
            .is_some_and(|stamp| stamp.as_nanos() > old_markers.stamp.as_nanos())
    );

    monitor
        .observe(&old_markers)
        .expect("closed-frame marker remains continuity evidence");

    let report = monitor.report();
    assert_eq!(report.markers.total.latest(), latest.total.latest());
    assert_eq!(report.markers.labelled.latest(), latest.labelled.latest());
    assert_eq!(
        report.markers.unlabelled.latest(),
        latest.unlabelled.latest()
    );
    assert_eq!(
        report.markers.distinct_labels_latest,
        latest.distinct_labels_latest
    );
    assert_eq!(report.markers.latest_stamp, latest.latest_stamp);
    assert_eq!(report.markers.distinct_labels_latest, Some(3));
    assert_eq!(
        report.markers.total,
        MarkerCount::Reported {
            latest: 3,
            min: 1,
            max: 3,
            frames: 3,
            empty_frames: 0,
        }
    );
    assert_eq!(report.continuity.out_of_order, 1);
    assert!(report.reasons.out_of_order);
}

#[test]
fn a_first_delayed_marker_payload_initializes_marker_latest_fields() {
    let src = SyntheticNatNetSource::new(SourceId::new(SOURCE), Version::V4_1, 1_000_000, 0.0);
    let mut monitor = monitor();
    let frame_1 = Scripted {
        frame: 1,
        tool_tracked: true,
        rover_residual: NOMINAL_RESIDUAL,
        wand_markers: 2,
    };
    let frame_2 = Scripted {
        frame: 2,
        tool_tracked: true,
        rover_residual: NOMINAL_RESIDUAL,
        wand_markers: 0,
    };
    let first = observations(&src, &frame_1);
    let delayed = &first[1];
    let mut delayed = delayed.clone();
    if let Payload::Markers(markers) = &mut delayed.payload {
        for (marker, label) in markers.iter_mut().zip([40, 41]) {
            marker.label = Some(label);
        }
    }
    let Payload::Markers(delayed_labels) = &delayed.payload else {
        panic!("the delayed observation contains markers");
    };
    assert_eq!(
        delayed_labels
            .iter()
            .filter_map(|marker| marker.label)
            .collect::<Vec<_>>(),
        [40, 41]
    );

    monitor.observe(&first[0]).expect("frame 1 pose folds");
    let second = observations(&src, &frame_2);
    monitor.observe(&second[0]).expect("newer frame pose folds");
    assert_eq!(monitor.report().markers.latest_stamp, None);
    assert_eq!(monitor.report().markers.distinct_labels_latest, None);

    monitor
        .observe(&delayed)
        .expect("first marker payload initializes marker evidence");

    let markers = monitor.report().markers;
    assert_eq!(
        markers.total,
        MarkerCount::Reported {
            latest: 2,
            min: 2,
            max: 2,
            frames: 1,
            empty_frames: 0,
        }
    );
    assert_eq!(
        markers.labelled,
        MarkerCount::Reported {
            latest: 2,
            min: 2,
            max: 2,
            frames: 1,
            empty_frames: 0,
        }
    );
    assert_eq!(
        markers.unlabelled,
        MarkerCount::Reported {
            latest: 0,
            min: 0,
            max: 0,
            frames: 1,
            empty_frames: 1,
        }
    );
    assert_eq!(markers.distinct_labels_latest, Some(2));
    assert_eq!(markers.latest_stamp, Some(delayed.stamp));
    assert_eq!(monitor.report().continuity.frames, 2);
    assert_eq!(monitor.report().continuity.out_of_order, 1);
}

#[test]
fn a_withheld_closed_frame_marker_updates_cumulative_counts_only() {
    let src = SyntheticNatNetSource::new(SourceId::new(SOURCE), Version::V4_1, 1_000_000, 0.0);
    let mut monitor = monitor();
    let frame_1 = Scripted {
        frame: 1,
        tool_tracked: true,
        rover_residual: NOMINAL_RESIDUAL,
        wand_markers: 0,
    };
    let frame_2 = Scripted {
        frame: 2,
        tool_tracked: true,
        rover_residual: NOMINAL_RESIDUAL,
        wand_markers: 3,
    };
    let first = observations(&src, &frame_1);
    let second = observations(&src, &frame_2);
    for obs in [&first[0], &second[0], &second[1]] {
        monitor.observe(obs).expect("available payload folds");
    }
    let latest = monitor.report().markers;
    let withheld = &first[1];
    assert_eq!(latest.total.latest(), Some(3));
    assert_eq!(
        latest.total,
        MarkerCount::Reported {
            latest: 3,
            min: 3,
            max: 3,
            frames: 1,
            empty_frames: 0,
        }
    );

    monitor
        .observe(withheld)
        .expect("withheld old marker payload contributes evidence");

    let markers = monitor.report().markers;
    assert_eq!(
        markers.total,
        MarkerCount::Reported {
            latest: 3,
            min: 0,
            max: 3,
            frames: 2,
            empty_frames: 1,
        }
    );
    assert_eq!(
        markers.labelled,
        MarkerCount::Reported {
            latest: 0,
            min: 0,
            max: 0,
            frames: 2,
            empty_frames: 2,
        }
    );
    assert_eq!(
        markers.unlabelled,
        MarkerCount::Reported {
            latest: 3,
            min: 0,
            max: 3,
            frames: 2,
            empty_frames: 1,
        }
    );
    assert_eq!(
        markers.distinct_labels_latest,
        latest.distinct_labels_latest
    );
    assert_eq!(markers.latest_stamp, latest.latest_stamp);
    assert_eq!(monitor.report().continuity.out_of_order, 1);
}

/// Repeated delivery through real wire bytes: a datagram delivered twice decodes to two
/// poses payloads sharing one frame number. Each body it names is one
/// duplicate and one pose frame, so the body rows match a single delivery.
#[test]
fn a_datagram_delivered_twice_counts_each_named_body_once_per_frame() {
    let src = SyntheticNatNetSource::new(SourceId::new(SOURCE), Version::V4_1, 1_000_000, 0.0);
    let frame = |frame: i32, tool_tracked: bool| Scripted {
        frame,
        tool_tracked,
        rover_residual: NOMINAL_RESIDUAL,
        wand_markers: 3,
    };
    let [poses_1, markers_1] = observations(&src, &frame(1, true));
    let [poses_2, markers_2] = observations(&src, &frame(2, false));
    assert_eq!(poses_1.seq, 1, "a decoded poses payload names its frame");

    let fold = |stream: &[&Observation]| {
        let mut monitor = monitor();
        for obs in stream {
            monitor
                .observe(obs)
                .expect("this source's own payloads fold");
        }
        monitor.report()
    };
    let twice = fold(&[&poses_1, &poses_1, &markers_1, &poses_2, &markers_2]);
    let once = fold(&[&poses_1, &markers_1, &poses_2, &markers_2]);

    // Frame 1 names the rover and the tool, each a second time in the
    // repeated payload: two duplicates. Frame 2 names the rover only (the
    // tool is a scheduled dropout there).
    assert_eq!(twice.continuity.duplicate_bodies, 2);
    assert_eq!(once.continuity.duplicate_bodies, 0);
    assert_eq!(twice.continuity.frames, 2);
    // Frame 1: the repeated poses payload and its markers payload; frame 2:
    // its markers payload.
    assert_eq!(twice.continuity.repeated, 3);
    let rover = twice.body(BodyId::new(ROVER)).expect("rover seen");
    assert_eq!(
        (rover.pose_frames, rover.valid_frames, rover.gap_frames),
        (2, 2, 0)
    );
    let tool = twice.body(BodyId::new(TOOL)).expect("tool seen");
    assert_eq!(
        (tool.pose_frames, tool.valid_frames, tool.gap_frames),
        (2, 1, 1)
    );
    assert_eq!(twice.bodies, once.bodies, "the repeat changes no body row");
}

#[test]
fn inclusive_frame_count_returns_none_when_range_exceeds_u64() {
    use auga_io::mocap::health::FrameContinuity;

    let continuity = FrameContinuity {
        frames: 2,
        first_seq: Some(0),
        last_seq: Some(u64::MAX),
        ..FrameContinuity::default()
    };
    assert_eq!(continuity.expected_frames(), None);
}

#[test]
fn the_dropout_and_the_spike_survive_record_then_replay() {
    let observations = session_observations();

    let mut direct = monitor();
    for obs in &observations {
        direct.observe(obs).expect("this source's own stream");
    }
    let direct_report = direct.report();
    let direct_digest = direct.digest();

    // A clock-model update is recorded alongside the observations, and must
    // not disturb the fold (it is not tracking evidence).
    let mut events: Vec<SessionEvent> = observations
        .iter()
        .cloned()
        .map(SessionEvent::Observation)
        .collect();
    events.push(SessionEvent::Clock {
        source: SourceId::new(SOURCE),
        model: ClockModel {
            offset: Duration::from_nanos(-1_200_000),
            drift_ppm: 3.5,
            confidence: Probability::new(0.9).expect("in [0, 1]"),
            updated: Timestamp::from_nanos(0),
        },
    });

    let (replayed_report, replayed_digest, bytes) = record_then_replay(&events);

    // The four products survive, checked against the schedule and against the
    // direct report — not merely against each other.
    assert_schedule_facts(&replayed_report);
    assert_eq!(replayed_report, direct_report);
    assert_eq!(replayed_digest, direct_digest);

    let mut reversed = events.clone();
    reversed.reverse();
    let (reversed_report, reversed_digest, reversed_bytes) = record_then_replay(&reversed);
    assert_eq!(reversed_report, direct_report);
    assert_eq!(reversed_digest, direct_digest);
    assert_eq!(
        reversed_bytes, bytes,
        "the container image is a function of the event multiset"
    );

    // The digest is pinned: a change in any product moves it, and a reader
    // can compare this number across machines and builds.
    assert_eq!(direct_digest, PINNED_HEALTH_DIGEST);
}

/// The determinism pin for the scripted session's health report.
///
/// FNV-1a 64 over every product, every body row, the rolled-up state and
/// every reason flag — see `MocapHealthMonitor::digest`. It is a pure
/// function of the recorded values, so it is stable across runs, builds and
/// machines; any change to the fold, the schedule or the report shape must
/// move it, and moving it deliberately means updating this literal.
///
/// FNV-1a 64 digest of every product, body row, rolled-up state and reason
/// flag in the fixed schedule. The literal keeps the schedule deterministic.
const PINNED_HEALTH_DIGEST: u64 = 3_219_520_874_727_925_565;

/// The end-to-end form of the invariant, through the real container where the
/// tie-break actually lives: **a state held across a frame boundary for a
/// frame-scoped reason survives record → replay.**
///
/// The schedule below holds the
/// rover's residual above the declared spike threshold on *every* frame, so
/// the source is `Degraded` continuously across three frame boundaries for a
/// reason that is frame-scoped. A state machine latched per payload rather
/// than per frame reports that state as entered at the **last** frame when
/// replayed and at the **first** when live, and the two digests part company.
///
/// The acceptance schedule cannot see this: its only reason that spans a frame
/// boundary is `tracking_gap`, which is derived from persistent body state and
/// so survives a markers-first evaluation regardless.
#[test]
fn a_state_held_across_a_frame_boundary_survives_the_canonical_replay_order() {
    /// Four consecutive frames, the rover spiking on every one of them.
    const SPIKING: [Scripted; 4] = [
        Scripted {
            frame: 1,
            tool_tracked: true,
            rover_residual: SPIKE_RESIDUAL,
            wand_markers: 3,
        },
        Scripted {
            frame: 2,
            tool_tracked: true,
            rover_residual: SPIKE_RESIDUAL,
            wand_markers: 3,
        },
        Scripted {
            frame: 3,
            tool_tracked: true,
            rover_residual: SPIKE_RESIDUAL,
            wand_markers: 3,
        },
        Scripted {
            frame: 4,
            tool_tracked: true,
            rover_residual: SPIKE_RESIDUAL,
            wand_markers: 3,
        },
    ];

    let src = SyntheticNatNetSource::new(SourceId::new(SOURCE), Version::V4_1, 1_000_000, 0.0);
    // Production order: the poses payload of a frame, then its markers.
    let produced: Vec<Observation> = SPIKING.iter().flat_map(|s| observations(&src, s)).collect();

    let mut direct = monitor();
    for obs in &produced {
        direct.observe(obs).expect("this source's own stream");
    }
    let direct_report = direct.report();
    let direct_digest = direct.digest();

    let events: Vec<SessionEvent> = produced
        .iter()
        .cloned()
        .map(SessionEvent::Observation)
        .collect();
    let (replayed_report, replayed_digest, bytes) = record_then_replay(&events);

    let mut replayer = SessionReplayer::open(&bytes).expect("a valid container");
    let mut order: Vec<(u64, &'static str)> = Vec::new();
    while let Some(event) = replayer.next() {
        if let SessionEvent::Observation(o) = event {
            order.push((
                o.seq,
                match o.payload {
                    Payload::Markers(_) => "markers",
                    Payload::Poses(_) => "poses",
                    _ => "other",
                },
            ));
        }
    }
    assert_eq!(
        order,
        vec![
            (1, "markers"),
            (1, "poses"),
            (2, "markers"),
            (2, "poses"),
            (3, "markers"),
            (3, "poses"),
            (4, "markers"),
            (4, "poses"),
        ],
        "the canonical replay order must reverse each frame for this test to bite"
    );

    // Degraded throughout, entered at frame 1 — 1/120 s, truncated to whole
    // nanoseconds by the decoder's f64-seconds conversion.
    let state = direct_report.state.expect("the session was observed");
    assert_eq!(state.state, HealthState::Degraded);
    assert!(direct_report.reasons.residual_spike);
    assert_eq!(state.since, Timestamp::from_nanos(8_333_333));
    assert_eq!(
        direct_report
            .body(BodyId::new(ROVER))
            .expect("seen")
            .residual_spikes,
        4,
        "every frame spiked, so the state never lapsed"
    );

    // The whole report, field for field, and the digest.
    assert_eq!(replayed_report, direct_report);
    assert_eq!(replayed_digest, direct_digest);
}

/// That arrival ordering is not hypothetical, and it is not the one a hand-written
/// test naturally reaches for. All three payloads of a frame tie on
/// `(stamp, source, seq, kind)`, so `SessionRecorder::finish` breaks the tie on
/// record bytes — and the `Illumination` record, whose payload is a single tag
/// byte, sorts **first**. So the canonical replay order of the frame that
/// carries it is `foreign, markers, poses`, the exact reverse of the order the
/// pipeline produces. A monitor that attributed the foreign payload to
/// whichever frame happened to be open when it was evaluated would put it in
/// frame *N−1*, have `fold_frame` wipe it at the boundary, and — worse — commit
/// a baseline that a payload of the *new* frame had already perturbed, so
/// `state.since` and the digest part company between the live session and its
/// own replay.
#[test]
fn a_foreign_payload_lands_in_its_own_frame_through_the_canonical_replay_order() {
    /// Three ordinary frames; the second also carries a foreign payload.
    const THREE: [Scripted; 3] = [
        Scripted {
            frame: 1,
            tool_tracked: true,
            rover_residual: NOMINAL_RESIDUAL,
            wand_markers: 3,
        },
        Scripted {
            frame: 2,
            tool_tracked: true,
            rover_residual: NOMINAL_RESIDUAL,
            wand_markers: 3,
        },
        Scripted {
            frame: 3,
            tool_tracked: true,
            rover_residual: NOMINAL_RESIDUAL,
            wand_markers: 3,
        },
    ];

    let src = SyntheticNatNetSource::new(SourceId::new(SOURCE), Version::V4_1, 1_000_000, 0.0);
    // Production order: a frame's poses payload, then its markers, and — on
    // frame 2 only — an image-illumination payload carrying the same frame
    // number and the same instant, which is what makes it tie.
    let mut produced: Vec<Observation> = Vec::new();
    for s in &THREE {
        let pair = observations(&src, s);
        let stamp = pair[0].stamp;
        let seq = pair[0].seq;
        produced.extend(pair);
        if s.frame == 2 {
            produced.push(Observation {
                source: SourceId::new(SOURCE),
                seq,
                stamp,
                payload: Payload::Illumination(auga_core::IlluminationSample::new()),
            });
        }
    }

    let mut direct = monitor();
    for obs in &produced {
        direct.observe(obs).expect("this source's own stream");
    }
    let direct_report = direct.report();
    let direct_digest = direct.digest();

    let events: Vec<SessionEvent> = produced
        .iter()
        .cloned()
        .map(SessionEvent::Observation)
        .collect();
    let (replayed_report, replayed_digest, bytes) = record_then_replay(&events);

    let mut replayer = SessionReplayer::open(&bytes).expect("a valid container");
    let mut order: Vec<(u64, &'static str)> = Vec::new();
    while let Some(event) = replayer.next() {
        if let SessionEvent::Observation(o) = event {
            order.push((
                o.seq,
                match o.payload {
                    Payload::Markers(_) => "markers",
                    Payload::Poses(_) => "poses",
                    _ => "foreign",
                },
            ));
        }
    }
    assert_eq!(
        order,
        vec![
            (1, "markers"),
            (1, "poses"),
            (2, "foreign"),
            (2, "markers"),
            (2, "poses"),
            (3, "markers"),
            (3, "poses"),
        ],
        "the foreign payload must replay first within its frame for this test to bite"
    );

    // The foreign payload degraded frame 2 and frame 2 only, so after the
    // complete frame 3 the source is `Ok`, entered at frame 3's own instant —
    // 3/120 s exactly. Attributing the foreign payload to frame 1 instead
    // reports frame 2's instant, 2/120 s truncated to whole nanoseconds.
    let state = direct_report.state.expect("the session was observed");
    assert_eq!(state.state, HealthState::Ok);
    assert_eq!(state.since, Timestamp::from_nanos(25_000_000));
    assert!(!direct_report.reasons.foreign_payload, "frame 3 is clean");
    assert_eq!(direct_report.continuity.foreign_payloads, 1);
    assert_eq!(
        direct_report.continuity.frames, 3,
        "a foreign payload is not a frame"
    );
    assert_eq!(direct_report.continuity.observations, 6);

    // The whole report, field for field, and the digest.
    assert_eq!(replayed_report, direct_report);
    assert_eq!(replayed_digest, direct_digest);
}

/// A dropout is a **gap**, not a stale repeat: the pose seam refuses to
/// answer inside it, and the health report says the same thing in
/// its own currency. Two independent instruments, one fact.
#[test]
fn the_health_gap_and_the_pose_seam_agree_about_the_dropout() {
    use auga_core::{PoseBuffer, PoseError, PoseSource};

    // Both bounds are **declared**, not inherited from the defaults.
    //
    // Motion envelope: scripted bodies are static, so any positive
    // envelope bounds their motion. These conservative test values keep
    // interpolation uncertainty nontrivial; they describe no real rover.
    //
    // Extrapolation/bridging bound: 20 ms, which is 2.4 frames at the
    // synthetic fixture's 120 Hz cadence.
    // The tool's dropout leaves a 4-period (33.3 ms)
    // hole, so the bound must be under it for the seam to call the hole a
    // gap — and 2.4 frames is the operational meaning of "the tracker missed
    // more than a couple of frames", not a number reverse-engineered from
    // this schedule.
    let envelope = |v: f64| PositiveFinite::new(v).expect("positive finite");
    let mut buffer = PoseBuffer::new()
        .with_max_extrapolation(Duration::from_nanos(20_000_000))
        .with_motion_envelope(envelope(1.0), envelope(1.0), envelope(2.0), envelope(2.0));

    let src = SyntheticNatNetSource::new(SourceId::new(SOURCE), Version::V4_1, 1_000_000, 0.0);
    let mut monitor = monitor();
    for s in &SCHEDULE {
        for obs in observations(&src, s) {
            monitor.observe(&obs).expect("this source's own stream");
            if let Payload::Poses(samples) = &obs.payload {
                for sample in samples {
                    // Only tracking-valid samples exist here: the decoder
                    // omitted the dropouts, which is exactly what makes the
                    // hole a gap rather than a stale repeat.
                    buffer.ingest(*sample).expect("valid pose sample");
                }
            }
        }
    }

    // Frame 8, mid-dropout: 8/120 s.
    #[allow(clippy::cast_possible_truncation)]
    let inside_gap = Timestamp::from_nanos((8.0 / RATE_HZ * 1.0e9) as i64);
    let err = buffer
        .at(BodyId::new(TOOL), inside_gap)
        .expect_err("the pose seam must refuse inside a dropout");
    assert_eq!(err, PoseError::Gap, "expected a gap, got {err:?}");

    // ...and the rover, tracked throughout, is answerable at the same instant.
    buffer
        .at(BodyId::new(ROVER), inside_gap)
        .expect("the rover never dropped out");

    // The health report reaches the same conclusion from the same evidence.
    let report = monitor.report();
    assert_eq!(
        report
            .body(BodyId::new(TOOL))
            .expect("seen")
            .longest_gap_frames,
        3
    );
}
