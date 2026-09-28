//! Nothing here shortcuts the wire. The synthetic server shifts the *software*
//! timestamp by the injected offset while leaving the camera mid-exposure
//! ticks on the true timeline, so the two channels genuinely disagree by that
//! offset on the bytes, and the estimator has to find it — through a jitter
//! distribution that would defeat any estimator built on a mean.
//!
//! Three properties are checked:
//!
//! 1. the injected offset is recovered, with a measured residual;
//! 2. every source's tier is reported;
//! 3. a source with no usable stamp carries an inflated σ and **no offset** —
//!    even when it is handed the very samples that would produce one.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "tests may panic on violated preconditions"
)]

use auga_bench::analytic::{CircleTrajectory, SplitMix64, SyntheticPoseSession};
use auga_core::{
    BodyId, Duration, PoseBuffer, PoseSource, PositiveFinite, RigidBodySample, SessionEvent,
    SourceId, Timestamp, seed_for,
};
use auga_io::{
    ClockDeclaration, ClockEstimator, ClockRegistry, ClockTier, DelaySample, FiducialAligner,
    FiducialObservation, OffsetBasis, SourceClockReport, StampEvidence, SyntheticNatNetSource,
    Unestimable, natnet_delay_sample, natnet_stamp_evidence,
};
use natnet::{Decoder, FrameOfData, Message, Version};

/// The deliberately injected software-clock offset, seconds.
const INJECTED_OFFSET_SECS: f64 = 0.030;
/// Camera high-resolution clock: 1 MHz ⇒ a 1 µs tick.
const CLOCK_HZ: u64 = 1_000_000;
/// Live-verified Motive cadence: 120 Hz. Deliberately **not** a whole number
/// of camera ticks, so the mid-exposure quantisation residual varies frame to
/// frame instead of cancelling — the fit has to cope with real sub-tick
/// scatter, not a constant.
const DT_NS: i64 = 8_333_333;
/// Two seconds of stream.
const N_FRAMES: usize = 240;
/// A scheduled tracking dropout, in frame indices.
const DROPOUT: core::ops::Range<usize> = 100..104;

/// One-way latency bound for the unstamped source, in seconds.
const LATENCY_BOUND_SECS: f64 = 50e-3;
/// Declared 1-σ of PTP synchronisation, seconds (a LAN grandmaster).
const SYNC_SIGMA_SECS: f64 = 1e-6;

// Determinism pin — filled from the first green run. A change to the
// trajectory, the schedule, the wire encoding, the jitter stream, the tier
// classification or any reported number moves it, LOUDLY.
const PINNED_REPORT_DIGEST: u64 = 1_368_619_530_446_738_594;

// Fixtures

/// Synthetic circular rover trajectory: radius 0.6 m and angular rate
/// 0.5 rad/s, giving a tangential speed of 0.3 m/s.
fn trajectory() -> CircleTrajectory {
    CircleTrajectory::new(BodyId::new(3), [0.0, 0.0, 0.5], 0.6, 0.5, 0.0, 0.2).unwrap()
}

fn session() -> SyntheticPoseSession {
    SyntheticPoseSession::from_circle(
        &trajectory(),
        Timestamp::ORIGIN,
        Duration::from_nanos(DT_NS),
        N_FRAMES,
        DROPOUT,
        Duration::from_nanos((INJECTED_OFFSET_SECS * 1e9) as i64),
    )
    .unwrap()
}

fn declaration() -> ClockDeclaration {
    ClockDeclaration::new(SYNC_SIGMA_SECS, LATENCY_BOUND_SECS).unwrap()
}

/// Positive-only arrival jitter, seconds, for frame `i`.
///
/// Host scheduling and network queueing can only ever make an observation
/// *later*. Three frames in four are delayed by up to 20 ms; the remaining
/// quarter arrive on the fast path. The stream is a seeded [`SplitMix64`]
/// (the harness's own PRNG — no `rand`, and the sequence is a frozen
/// commitment), so the whole test is reproducible bit for bit.
fn jitter_stream() -> Vec<f64> {
    let mut rng = SplitMix64::new(seed_for(&[0x2b; 32], "io/clock/arrival-jitter"));
    (0..N_FRAMES)
        .map(|_| {
            let u = rng.next_f64_unit();
            if u < 0.25 {
                0.0
            } else {
                rng.next_f64_in(0.0, 20e-3)
            }
        })
        .collect()
}

/// Emits the whole session to real NatNet bytes and returns, per frame, the
/// parsed frame and the modelled local-receive instant (the decoder's stamp
/// plus that frame's arrival jitter).
fn wire_stream() -> Vec<(FrameOfData, Timestamp)> {
    let sess = session();
    let src = SyntheticNatNetSource::new(
        SourceId::new(2),
        Version::V4_1,
        CLOCK_HZ,
        INJECTED_OFFSET_SECS,
    );
    let jitter = jitter_stream();
    sess.frames()
        .iter()
        .zip(&jitter)
        .map(|(f, j)| {
            let dg = src
                .datagram(f.frame_number, f.true_time.as_secs_f64(), &f.bodies)
                .expect("checked synthetic datagram");
            let observation = src.decode(&dg).expect("emitted bytes decode");
            let decoded = Decoder::new(Version::V4_1)
                .expect("supported NatNet layout")
                .parse(&dg)
                .expect("strictly parse emitted bytes");
            let frame = match decoded.into_message() {
                Message::FrameOfData(frame) => *frame,
                other => panic!("expected FrameOfData, got {other:?}"),
            };
            let local = observation.stamp + Duration::from_nanos((j * 1e9).round() as i64);
            (frame, local)
        })
        .collect()
}

/// A tier-2 estimator fed the whole wire stream.
fn tier2_estimator() -> ClockEstimator {
    let stream = wire_stream();
    let evidence = stream
        .first()
        .map(|(f, _)| natnet_stamp_evidence(f, CLOCK_HZ))
        .expect("frames");
    let mut est = ClockEstimator::new(SourceId::new(2), evidence, declaration())
        .with_window(N_FRAMES)
        .unwrap();
    for (frame, local) in &stream {
        est.observe_natnet(frame, *local, CLOCK_HZ);
    }
    est
}

/// The same delay samples, but from a source whose stream carries no stamp
/// channel at all.
fn tier3_estimator_fed_the_same_samples() -> ClockEstimator {
    let mut est = ClockEstimator::new(SourceId::new(3), StampEvidence::default(), declaration())
        .with_window(N_FRAMES)
        .unwrap();
    for (frame, local) in &wire_stream() {
        if let Some(sample) = natnet_delay_sample(frame, *local, CLOCK_HZ) {
            est.observe(sample);
        }
    }
    est
}

/// A source that advertises a clock but whose "source stamp" is its own
/// arrival time — the degenerate case the estimator documentation warns about.
fn degenerate_estimator() -> ClockEstimator {
    let mut est = ClockEstimator::new(
        SourceId::new(4),
        StampEvidence {
            hardware_sync: false,
            source_clock_period_secs: Some(1.0 / CLOCK_HZ as f64),
        },
        declaration(),
    );
    for (_, local) in &wire_stream() {
        est.observe(DelaySample {
            local_receive: *local,
            source_stamp_secs: local.as_secs_f64(),
        });
    }
    est
}

/// A PTP-synchronised source: the same stream with the NatNet ≥ 4.1
/// precision timestamp populated.
fn tier1_estimator() -> ClockEstimator {
    let stream = wire_stream();
    let (mut frame, local) = stream.into_iter().next().expect("frames");
    frame.timing.precision_timestamp_secs = 1_700_000_000;
    frame.timing.precision_timestamp_fractional_secs = 500_000_000;
    let evidence = natnet_stamp_evidence(&frame, CLOCK_HZ);
    assert_eq!(evidence.tier(), ClockTier::HardwareSync);
    let mut est = ClockEstimator::new(SourceId::new(1), evidence, declaration());
    est.observe_natnet(&frame, local, CLOCK_HZ);
    est
}

fn registry() -> ClockRegistry {
    let mut reg = ClockRegistry::new();
    reg.insert(tier1_estimator());
    reg.insert(tier2_estimator());
    reg.insert(tier3_estimator_fed_the_same_samples());
    reg.insert(degenerate_estimator());
    reg
}
// Injected delay recovery

#[test]
fn the_injected_offset_is_recovered_from_the_wire() {
    let est = tier2_estimator();
    let fit = est.fit().expect("a usable camera clock fits");
    let residual = (fit.min_delay_secs - INJECTED_OFFSET_SECS).abs();

    // Tolerance: one camera tick (1 µs at the 1 MHz high-resolution clock).
    // The mid-exposure stamp is quantised to a whole tick, so the lowest
    // delay in the window sits up to half a tick below the true offset, and
    // no estimator reading that channel can do better than the channel's own
    // resolution.
    let tolerance = 1.0 / CLOCK_HZ as f64;
    assert!(
        residual <= tolerance,
        "recovered {} s, injected {INJECTED_OFFSET_SECS} s, residual {residual:e} s > {tolerance:e} s",
        fit.min_delay_secs
    );

    // Non-vacuous: the mean delay is milliseconds away, so an estimator that
    // averaged — or that took any central statistic — fails the assertion
    // above by three orders of magnitude.
    let jitter = jitter_stream();
    let mean_jitter = jitter.iter().sum::<f64>() / (jitter.len() as f64);
    assert!(
        mean_jitter > 1e-3,
        "the contamination must be large: mean jitter {mean_jitter:e} s"
    );

    println!(
        "recovered offset  : {:.12} s (injected {INJECTED_OFFSET_SECS} s)\n\
         residual          : {residual:e} s  (tolerance {tolerance:e} s = 1 camera tick)\n\
         drift             : {:e} ppm\n\
         window            : {} samples over {:.6} s of source clock\n\
         support pair      : {:?}, sensitivity {:e} s\n\
         mean arrival jitter: {mean_jitter:e} s (what a mean-based fit would add)",
        fit.min_delay_secs,
        fit.drift * 1e6,
        fit.samples,
        fit.span_secs,
        fit.support,
        fit.support_sensitivity_secs,
    );
}

#[test]
fn the_recovered_model_puts_the_stream_back_on_the_camera_timeline() {
    let report = tier2_estimator().report();
    // The model carries the *correction*, i.e. the negation of the delay.
    assert_eq!(
        report.model.offset,
        Duration::from_nanos(-29_999_587),
        "the model carries the correction, not the delay"
    );

    let mut worst = 0.0_f64;
    for (frame, _) in &wire_stream() {
        let delivered = frame.timing.timestamp;
        let camera = natnet_delay_sample(frame, Timestamp::ORIGIN, CLOCK_HZ)
            .unwrap()
            .source_stamp_secs;
        let mapped = report.session_stamp(delivered).as_secs_f64();
        worst = worst.max((mapped - camera).abs());
    }
    // One camera tick: the mid-exposure stamp is quantised to a whole tick,
    // so no correction can land closer than the channel's own resolution.
    let tolerance = 1.0 / CLOCK_HZ as f64;
    assert!(
        worst <= tolerance,
        "worst residual after correction {worst:e} s > {tolerance:e} s"
    );
    println!("worst post-correction residual over 240 frames: {worst:e} s");
}
// Source tier reporting

#[test]
fn every_source_reports_its_tier() {
    let reports = registry().reports();
    let table: Vec<(u32, u8)> = reports
        .iter()
        .map(|r| (r.source.get(), r.tier.number()))
        .collect();
    assert_eq!(
        table,
        vec![(1, 1), (2, 2), (3, 3), (4, 3)],
        "source 4 advertises a clock but is proven arrival-only, so it is \
         reported as tier 3"
    );

    for r in &reports {
        println!(
            "source {:>2} | tier {} | {:<28} | offset {:>12} | drift {:>10.3} ppm | σ {:>12.4e} s | confidence {:.6}",
            r.source.get(),
            r.tier.number(),
            basis_name(r),
            r.estimated_offset()
                .map_or_else(|| "none".to_owned(), |d| format!("{} ns", d.as_nanos())),
            r.model.drift_ppm,
            r.stamp_std_dev.get(),
            r.model.confidence.get(),
        );
    }

    // And each report is emitted as the frozen session event that makes
    // replay use the identical mapping.
    let events = registry().session_events();
    assert_eq!(events.len(), 4);
    assert!(matches!(events[0], SessionEvent::Clock { .. }));
}

fn basis_name(r: &SourceClockReport) -> String {
    match r.basis {
        OffsetBasis::HardwareSync => "hardware sync".to_owned(),
        OffsetBasis::MinDelayEnvelope(_) => "min-delay envelope".to_owned(),
        OffsetBasis::FiducialAlignment(_) => "fiducial alignment".to_owned(),
        OffsetBasis::Unestimated(u) => format!("unestimated: {u:?}"),
        other => format!("{other:?}"),
    }
}
// Behavior without usable source stamps

#[test]
fn a_source_with_no_usable_stamp_carries_inflated_sigma_and_no_offset() {
    let tier2 = tier2_estimator().report();
    let tier3 = tier3_estimator_fed_the_same_samples().report();

    // The tier-2 source *does* recover the injected offset from exactly the
    // same delay samples — so the samples are not the reason tier 3 declines.
    assert_eq!(tier2.tier, ClockTier::SourceClock);
    let recovered = tier2
        .estimated_offset()
        .expect("tier 2 estimates")
        .as_nanos();
    assert!(
        (recovered + 30_000_000).abs() < 1_000,
        "tier 2 correction {recovered} ns (should be about −30 ms)"
    );

    // Tier 3, handed the identical samples, must still refuse.
    assert_eq!(tier3.tier, ClockTier::ArrivalOnly);
    assert_eq!(
        tier3.estimated_offset(),
        None,
        "an unestimable source must have NO offset to read"
    );
    assert_eq!(tier3.unestimable(), Some(Unestimable::NoSourceStamp));
    assert!(!tier3.is_estimated());
    // The identity mapping, and nothing that looks like an estimate.
    assert_eq!(tier3.model.offset, Duration::ZERO);
    assert_eq!(tier3.model.drift_ppm, 0.0);

    // The inflated σ: the RMS of a latency uniform on [0, D] about a
    // zero-offset mapping.
    let expected_sigma = LATENCY_BOUND_SECS / 3.0_f64.sqrt();
    assert!(
        (tier3.stamp_std_dev.get() - expected_sigma).abs() < 1e-12,
        "σ {} s, expected {expected_sigma} s",
        tier3.stamp_std_dev.get()
    );
    // …and it is genuinely an *inflation*: four orders of magnitude above the
    // estimated source's, and it drags confidence down with it.
    let ratio = tier3.stamp_std_dev.get() / tier2.stamp_std_dev.get();
    assert!(ratio > 1e4, "inflation ratio only {ratio:e}");
    assert!(tier3.model.confidence.get() < 0.2);
    assert!(tier2.model.confidence.get() > 0.99);

    println!(
        "tier 2: offset {:>10} ns, σ {:.6e} s, confidence {:.6}\n\
         tier 3: offset {:>10}, σ {:.6e} s, confidence {:.6}, reason {:?}\n\
         inflation ratio: {ratio:.4e}",
        recovered,
        tier2.stamp_std_dev.get(),
        tier2.model.confidence.get(),
        "none",
        tier3.stamp_std_dev.get(),
        tier3.model.confidence.get(),
        tier3.unestimable().unwrap(),
    );
}

#[test]
fn the_degenerate_regression_is_detected_and_reported() {
    // Without a source stamp, regression would fit arrival time to itself.
    let r = degenerate_estimator().report();
    assert_eq!(r.unestimable(), Some(Unestimable::DegenerateScatter));
    assert_eq!(r.estimated_offset(), None);
    // Reclassified to what the evidence proves it is, not what it advertised.
    assert_eq!(r.tier, ClockTier::ArrivalOnly);
    assert!(r.stamp_std_dev.get() > 28e-3);
}

// Tier 3 with a converged fiducial alignment

/// A reference pose buffer built from the trajectory, with a **declared**
/// motion envelope.
///
/// Declared: `max_speed` 1.0 m/s, `max_angular_rate` 2.0 rad/s,
/// `max_acceleration` 2.0 m/s², `max_angular_acceleration` 2.0 rad/s².
/// The synthetic circular trajectory has speed 0.3 m/s, angular rate
/// 0.5 rad/s, centripetal acceleration 0.15 m/s², and zero angular
/// acceleration. The declared limits give 3–13× headroom for nonzero values —
/// over-declaring is the safe direction (σ is monotone in the declaration)
/// and under-declaring would be out of contract, not merely loose.
fn reference_buffer() -> (PoseBuffer, BodyId) {
    let traj = trajectory();
    let mut buf = PoseBuffer::new().with_motion_envelope(
        PositiveFinite::new(1.0).unwrap(),
        PositiveFinite::new(2.0).unwrap(),
        PositiveFinite::new(2.0).unwrap(),
        PositiveFinite::new(2.0).unwrap(),
    );
    for i in 0..N_FRAMES {
        let t = Timestamp::from_nanos(i as i64 * DT_NS);
        buf.ingest(RigidBodySample {
            body: traj.body(),
            stamp: t,
            pose: traj.pose_at(t).unwrap(),
            mean_marker_error: 0.0,
        });
    }
    (buf, traj.body())
}

#[test]
fn continuous_fiducial_alignment_times_a_tier_three_source() {
    let (buf, body) = reference_buffer();
    let traj = trajectory();
    let latency = Duration::from_millis(30);
    let observations: Vec<FiducialObservation> = (20..(N_FRAMES - 20))
        .map(|i| {
            let t = Timestamp::from_nanos(i as i64 * DT_NS);
            FiducialObservation {
                stamp: t + latency,
                pose: traj.pose_at(t).unwrap(),
                sigma_t: PositiveFinite::new(1e-6).unwrap(),
                sigma_r: PositiveFinite::new(1e-6).unwrap(),
            }
        })
        .collect();

    let estimate = FiducialAligner::new()
        .align(&observations, &buf, body)
        .expect("a body moving at 0.3 m/s times its observer");
    let residual = (estimate.offset_secs - 0.030).abs();
    assert!(residual < 1e-4, "residual {residual:e} s");

    // Fed into the estimator, it turns a tier-3 source from "no offset,
    // inflated σ" into a timed one — without changing its tier.
    let mut est = ClockEstimator::new(SourceId::new(9), StampEvidence::default(), declaration());
    let before = est.report();
    assert_eq!(before.estimated_offset(), None);
    est.set_fiducial(Ok(estimate));
    let after = est.report();
    assert_eq!(after.tier, ClockTier::ArrivalOnly, "still tier 3");
    assert_eq!(after.estimated_offset(), Some(Duration::from_millis(-30)));
    assert!(after.stamp_std_dev.get() < before.stamp_std_dev.get() / 1000.0);

    println!(
        "fiducial: offset {:.9} s, residual {residual:e} s, σ {:.4e} s, m = {}\n\
         σ before {:.4e} s → after {:.4e} s",
        estimate.offset_secs,
        estimate.sigma_secs,
        estimate.observations,
        before.stamp_std_dev.get(),
        after.stamp_std_dev.get(),
    );
}

#[test]
fn a_failed_alignment_keeps_the_inflated_sigma() {
    let (buf, body) = reference_buffer();
    let traj = trajectory();
    // Too few observations to align: the aligner refuses, and the refusal is
    // recorded rather than silently discarded.
    let few: Vec<FiducialObservation> = (20..23)
        .map(|i| {
            let t = Timestamp::from_nanos(i as i64 * DT_NS);
            FiducialObservation {
                stamp: t,
                pose: traj.pose_at(t).unwrap(),
                sigma_t: PositiveFinite::new(1e-6).unwrap(),
                sigma_r: PositiveFinite::new(1e-6).unwrap(),
            }
        })
        .collect();
    let outcome = FiducialAligner::new().align(&few, &buf, body);
    let failure = outcome.expect_err("three observations cannot time anything");

    let mut est = ClockEstimator::new(SourceId::new(9), StampEvidence::default(), declaration());
    est.set_fiducial(Err(failure));
    let r = est.report();
    assert_eq!(r.estimated_offset(), None);
    assert_eq!(
        r.unestimable(),
        Some(Unestimable::FiducialNotConverged(failure))
    );
    assert!((r.stamp_std_dev.get() - LATENCY_BOUND_SECS / 3.0_f64.sqrt()).abs() < 1e-12);
}

// Determinism

#[test]
fn the_report_table_is_deterministic() {
    let a = registry().digest();
    let b = registry().digest();
    assert_eq!(a, b, "same inputs, same reports");
    assert_eq!(
        a, PINNED_REPORT_DIGEST,
        "clock-report digest moved (left = observed, right = pinned)"
    );
}
