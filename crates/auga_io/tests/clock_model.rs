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
    Body, BodyId, Duration, Pose, PoseBuffer, PoseSource, PositiveFinite, RigidBodySample,
    Rotation, SessionEvent, SourceId, Timestamp, World, seed_for,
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
/// Fixture cadence: 120 Hz. Deliberately **not** a whole number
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
const PINNED_REPORT_DIGEST: u64 = 12_563_004_998_375_011_373;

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

fn source_evidence() -> StampEvidence {
    StampEvidence {
        hardware_sync: false,
        source_clock_period_secs: Some(1.0 / CLOCK_HZ as f64),
    }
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
    let mut evidence = natnet_stamp_evidence(&frame, CLOCK_HZ);
    assert!(frame.timing.precision_timestamp_secs != 0);
    assert!(frame.timing.precision_timestamp_fractional_secs != 0);
    assert!(!evidence.hardware_sync);
    // A populated NatNet precision field is inspectable evidence, not a
    // source/session mapping. Tier 1 requires the explicit external mapping.
    evidence.hardware_sync = true;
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
    // The model is an affine source-domain map. Its intercept is the local
    // delay at source zero, so the sign is the sign of the fitted delay.
    assert!(
        (report.model.offset.as_secs_f64() - INJECTED_OFFSET_SECS).abs() < 1e-6,
        "the model offset is {} s",
        report.model.offset.as_secs_f64()
    );

    // Applied to the camera mid-exposure source stamp, the model lands every
    // frame on the local session receive domain represented by Motive's
    // software stamp.
    let mut worst = 0.0_f64;
    for (frame, _) in &wire_stream() {
        let camera = natnet_delay_sample(frame, Timestamp::ORIGIN, CLOCK_HZ)
            .unwrap()
            .source_stamp_secs;
        let mapped = report.session_stamp(camera).as_secs_f64();
        worst = worst.max((mapped - frame.timing.timestamp).abs());
    }
    // One camera tick: the mid-exposure stamp is quantised to a whole tick,
    // so no affine mapping can land closer than the channel's own resolution.
    let tolerance = 1.0 / CLOCK_HZ as f64;
    assert!(
        worst <= tolerance,
        "worst residual after affine mapping {worst:e} s > {tolerance:e} s"
    );
    println!("worst post-mapping residual over 240 frames: {worst:e} s");
}

#[test]
fn independent_epochs_keep_source_mapping_and_move_with_local_rebase() {
    let mut original = ClockEstimator::new(SourceId::new(15), source_evidence(), declaration());
    let mut rebased = ClockEstimator::new(SourceId::new(16), source_evidence(), declaration());
    const LOCAL_REBASE_NS: i64 = 123_456_789;
    for i in 0..8_i64 {
        let source = 5_000.0 + i as f64;
        let local = 20_000_000_000 + i * 1_001_000_000;
        original.observe(DelaySample {
            local_receive: Timestamp::from_nanos(local),
            source_stamp_secs: source,
        });
        rebased.observe(DelaySample {
            local_receive: Timestamp::from_nanos(local + LOCAL_REBASE_NS),
            source_stamp_secs: source,
        });
    }
    let first = original.report();
    let second = rebased.report();
    assert_eq!(first.model.drift_ppm, second.model.drift_ppm);
    assert_eq!(
        second.model.offset.as_nanos() - first.model.offset.as_nanos(),
        LOCAL_REBASE_NS
    );
    let first_mapped = first
        .try_session_stamp(5_003.0)
        .expect("original source epoch maps");
    let second_mapped = second
        .try_session_stamp(5_003.0)
        .expect("rebased local epoch maps");
    assert_eq!(
        second_mapped.as_nanos() - first_mapped.as_nanos(),
        LOCAL_REBASE_NS
    );
}

#[test]
fn finite_software_epoch_changes_do_not_enter_camera_mapping() {
    let stream = wire_stream();
    let evidence = stream
        .first()
        .map(|(frame, _)| natnet_stamp_evidence(frame, CLOCK_HZ))
        .expect("frames");
    let mut original = ClockEstimator::new(SourceId::new(17), evidence, declaration())
        .with_window(N_FRAMES)
        .expect("window");
    let mut software_rebased = ClockEstimator::new(SourceId::new(18), evidence, declaration())
        .with_window(N_FRAMES)
        .expect("window");
    for ((frame, local), _) in stream.iter().zip(0..N_FRAMES) {
        original.observe_natnet(frame, *local, CLOCK_HZ);
        let mut shifted = frame.clone();
        shifted.timing.timestamp += 1_000.0;
        software_rebased.observe_natnet(&shifted, *local, CLOCK_HZ);
    }
    let first = original.report();
    let second = software_rebased.report();
    assert_eq!(first.model, second.model);
    assert_eq!(first.basis, second.basis);
    assert_eq!(
        first.try_session_stamp(12_345.0).expect("original mapping"),
        second
            .try_session_stamp(12_345.0)
            .expect("software-rebased mapping")
    );
}

#[test]
fn declared_latency_changes_tier_two_sigma_without_changing_the_fit() {
    let small_latency = ClockDeclaration::new(SYNC_SIGMA_SECS, 1e-3).expect("declaration");
    let large_latency = ClockDeclaration::new(SYNC_SIGMA_SECS, 50e-3).expect("declaration");
    let mut small = ClockEstimator::new(SourceId::new(19), source_evidence(), small_latency);
    let mut large = ClockEstimator::new(SourceId::new(20), source_evidence(), large_latency);
    for i in 0..8_i64 {
        let sample = DelaySample {
            local_receive: Timestamp::from_nanos(20_000_000_000 + i * 1_001_000_000),
            source_stamp_secs: i as f64,
        };
        small.observe(sample);
        large.observe(sample);
    }
    let small_report = small.report();
    let large_report = large.report();
    assert_eq!(small_report.model.offset, large_report.model.offset);
    assert_eq!(small_report.model.drift_ppm, large_report.model.drift_ppm);
    assert!(large_report.stamp_std_dev > small_report.stamp_std_dev);
    let expected_delta_sq = (50e-3_f64.powi(2) - 1e-3_f64.powi(2)) / 3.0;
    let actual_delta_sq =
        large_report.stamp_std_dev.get().powi(2) - small_report.stamp_std_dev.get().powi(2);
    assert!((actual_delta_sq - expected_delta_sq).abs() < 1e-18);
}

#[test]
fn an_unrepresentable_fitted_mapping_falls_back_honestly() {
    let mut estimator = ClockEstimator::new(SourceId::new(21), source_evidence(), declaration());
    for i in 0..8_i64 {
        estimator.observe(DelaySample {
            local_receive: Timestamp::from_nanos(20_000_000_000 + i * 1_000_000_000),
            source_stamp_secs: 1_000_000_000_000.0 + i as f64,
        });
    }

    let report = estimator.report();
    assert_eq!(report.tier, ClockTier::SourceClock);
    assert_eq!(
        report.unestimable(),
        Some(Unestimable::MappingOutOfRange),
        "a fitted but unrepresentable affine model must be refused"
    );
    assert_eq!(report.estimated_offset(), None);
    assert_eq!(report.model.offset, Duration::ZERO);
    assert_eq!(report.model.drift_ppm, 0.0);
    let arrival_sigma = LATENCY_BOUND_SECS / 3.0_f64.sqrt();
    assert!(
        (report.stamp_std_dev.get() - arrival_sigma).abs() < 1e-12,
        "fallback sigma {} must retain honest arrival uncertainty {arrival_sigma}",
        report.stamp_std_dev.get()
    );
}

#[test]
fn mapping_out_of_range_recovers_after_window_turnover() {
    let mut estimator = ClockEstimator::new(SourceId::new(22), source_evidence(), declaration())
        .with_window(8)
        .expect("non-zero window");

    // The fit is valid in floating point but its intercept is about -10^12 s,
    // outside the signed nanosecond session domain. It must remain an honest
    // identity fallback until the bounded window no longer contains it.
    for i in 0..8_i64 {
        estimator.observe(DelaySample {
            local_receive: Timestamp::from_nanos(20_000_000_000 + i * 1_000_000_000),
            source_stamp_secs: 1_000_000_000_000.0 + i as f64,
        });
    }
    let fallback = estimator.report();
    assert_eq!(fallback.unestimable(), Some(Unestimable::MappingOutOfRange));
    assert_eq!(fallback.estimated_offset(), None);
    assert_eq!(fallback.model.offset, Duration::ZERO);
    assert!((fallback.stamp_std_dev.get() - LATENCY_BOUND_SECS / 3.0_f64.sqrt()).abs() < 1e-12);

    // Eight representable samples turn the bounded window over. The same
    // estimator must then recover a real source-clock model, not remain stuck
    // in the earlier refusal state.
    for i in 0..8_i64 {
        estimator.observe(DelaySample {
            local_receive: Timestamp::from_nanos(30_000_000_000 + i * 1_000_000_000),
            source_stamp_secs: i as f64,
        });
    }
    let recovered = estimator.report();
    assert_eq!(recovered.unestimable(), None);
    assert_eq!(recovered.estimated_offset(), Some(Duration::from_secs(30)));
    assert_eq!(recovered.model.offset, Duration::from_secs(30));
}

#[test]
fn observed_source_extrema_bound_reordered_mapping() {
    // The newest sample is the reference at 9_223_372_000 s, while a
    // reordered maximum at +50 s maps just below i64::MIN under the fitted
    // negative-slope model. The old `reference - span` probe checks a lower
    // unobserved point instead and therefore misses this endpoint.
    let source_secs = [
        9_223_371_910.0,
        9_223_371_920.0,
        9_223_371_930.0,
        9_223_371_940.0,
        9_223_371_950.0,
        9_223_371_960.0,
        9_223_372_050.0,
        9_223_372_000.0,
    ];
    let local_nanos = [
        -9_223_371_910_000_000_000_i64,
        -9_223_371_920_000_000_000,
        -9_223_371_930_000_000_000,
        -9_223_371_940_000_000_000,
        -9_223_371_950_000_000_000,
        -9_223_371_960_000_000_000,
        -9_223_372_035_000_000_000,
        -9_223_372_000_000_000_000,
    ];
    let mut estimator = ClockEstimator::new(SourceId::new(23), source_evidence(), declaration());
    for (source_stamp_secs, local_nanos) in source_secs.into_iter().zip(local_nanos) {
        estimator.observe(DelaySample {
            source_stamp_secs,
            local_receive: Timestamp::from_nanos(local_nanos),
        });
    }
    let report = estimator.report();
    assert_eq!(report.unestimable(), Some(Unestimable::MappingOutOfRange));
    assert_eq!(report.estimated_offset(), None);
    assert_eq!(report.model.offset, Duration::ZERO);
    assert_eq!(report.model.drift_ppm, 0.0);

    // The same affine trend with shuffled source observations remains valid
    // when the actual maximum is the newest sample and all extrema map.
    let mut reordered = ClockEstimator::new(SourceId::new(24), source_evidence(), declaration());
    for source_stamp_secs in [3.0, 1.0, 6.0, 0.0, 4.0, 2.0, 5.0, 7.0] {
        reordered.observe(DelaySample {
            source_stamp_secs,
            local_receive: Timestamp::from_nanos(
                20_000_000_000 + (source_stamp_secs as i64) * 1_000_000_000,
            ),
        });
    }
    let valid = reordered.report();
    assert_eq!(valid.unestimable(), None);
    for source_stamp_secs in 0..=7 {
        let mapped = valid
            .try_session_stamp(source_stamp_secs as f64)
            .expect("valid reordered extrema must map");
        assert_eq!(
            mapped,
            Timestamp::from_nanos(20_000_000_000 + source_stamp_secs * 1_000_000_000)
        );
    }
}

#[test]
fn a_time_reversing_fitted_mapping_is_refused() {
    let mut estimator = ClockEstimator::new(SourceId::new(25), source_evidence(), declaration());
    for i in 0..8_i64 {
        estimator.observe(DelaySample {
            local_receive: Timestamp::from_nanos(20_000_000_000 - i * 1_000_000_000),
            source_stamp_secs: i as f64,
        });
    }
    let report = estimator.report();
    assert_eq!(report.unestimable(), Some(Unestimable::MappingOutOfRange));
    assert_eq!(report.estimated_offset(), None);
    assert_eq!(report.model.offset, Duration::ZERO);
    assert_eq!(report.model.drift_ppm, 0.0);
}

#[test]
fn a_non_positive_rate_model_is_refused_at_use() {
    // A model can also arrive from a recorded session; the checked operational
    // stamp must refuse a zero or reversed rate rather than map through it.
    let valid = tier2_estimator().report();
    assert!(valid.try_session_stamp(5_003.0).is_ok());
    for drift_ppm in [-1e6, -2e6] {
        let mut reversed = valid;
        reversed.model.drift_ppm = drift_ppm;
        assert!(
            reversed.try_session_stamp(5_003.0).is_err(),
            "drift_ppm {drift_ppm} must be refused"
        );
    }
}

#[test]
fn monotonic_local_reordered_source_max_falls_back_before_report() {
    // Endpoint case: receives are monotonic and
    // all fit in signed nanoseconds; the source maximum arrives second and
    // is not the serialized newest-sample reference.
    let source_secs = [
        372_501_i64,
        831_477,
        153_573,
        91_718,
        271_787,
        108_202,
        98_126,
        723_111,
    ];
    let local_secs = [
        24_116_514_i64,
        2_730_359_736,
        4_816_948_167,
        5_711_867_517,
        7_126_708_712,
        8_393_486_441,
        9_100_000_000,
        9_200_000_000,
    ];
    assert!(local_secs.windows(2).all(|pair| pair[0] <= pair[1]));

    let mut estimator = ClockEstimator::new(SourceId::new(91), source_evidence(), declaration())
        .with_window(source_secs.len())
        .expect("nonzero window");
    for (&source, &local) in source_secs.iter().zip(local_secs.iter()) {
        estimator.observe(DelaySample {
            local_receive: Timestamp::from_nanos(
                local
                    .checked_mul(1_000_000_000)
                    .expect("representable local time"),
            ),
            source_stamp_secs: source as f64,
        });
    }

    let report = estimator.report();
    assert_eq!(report.tier, ClockTier::SourceClock);
    assert_eq!(
        report.unestimable(),
        Some(Unestimable::MappingOutOfRange),
        "the actual source maximum must refuse the fit before publication"
    );
    assert_eq!(report.estimated_offset(), None);
    assert_eq!(report.model.offset, Duration::ZERO);
    assert_eq!(report.model.drift_ppm, 0.0);
    assert!((report.stamp_std_dev.get() - LATENCY_BOUND_SECS / 3.0_f64.sqrt()).abs() < 1e-12);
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

    // The tier-2 source *does* recover the injected delay from exactly the
    // same delay samples — so the samples are not the reason tier 3 declines.
    assert_eq!(tier2.tier, ClockTier::SourceClock);
    let recovered = tier2
        .estimated_offset()
        .expect("tier 2 estimates")
        .as_nanos();
    assert!(
        (recovered - 30_000_000).abs() < 1_000,
        "tier 2 affine offset {recovered} ns (should be about +30 ms)"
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
    // Tier 2 retains the declared latency RMS in addition to tick and fit
    // terms, so it cannot claim more certainty than arrival-only fallback.
    let ratio = tier3.stamp_std_dev.get() / tier2.stamp_std_dev.get();
    assert!(ratio <= 1.0, "tier-2 σ dropped below arrival σ: {ratio:e}");
    assert!(tier3.model.confidence.get() >= tier2.model.confidence.get());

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
        })
        .expect("valid pose sample");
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

/// Translation-only motion pins the translational part of χ² independently
/// of any orientation signal. Constant velocity gives `Δp = v·(τ−τ₀)`;
/// every observation therefore has its unique minimum at the injected 30 ms.
#[test]
fn fiducial_alignment_recovers_offset_from_translation_only() {
    let body = BodyId::new(31);
    let mut buf = PoseBuffer::new().with_motion_envelope(
        PositiveFinite::new(1.0).unwrap(),
        PositiveFinite::new(2.0).unwrap(),
        PositiveFinite::new(2.0).unwrap(),
        PositiveFinite::new(2.0).unwrap(),
    );
    let pose_at = |t: Timestamp| {
        Pose::<Body, World>::from_parts(
            body,
            (),
            [0.3 * t.as_secs_f64(), 0.0, 0.0],
            Rotation::identity(),
        )
        .expect("finite pose")
    };
    for i in 0..N_FRAMES {
        let t = Timestamp::from_nanos(i as i64 * DT_NS);
        buf.ingest(RigidBodySample {
            body,
            stamp: t,
            pose: pose_at(t),
            mean_marker_error: 0.0,
        })
        .expect("valid pose sample");
    }
    let observations: Vec<_> = (20..(N_FRAMES - 20))
        .map(|i| {
            let t = Timestamp::from_nanos(i as i64 * DT_NS);
            FiducialObservation {
                stamp: t + Duration::from_millis(30),
                pose: pose_at(t),
                sigma_t: PositiveFinite::new(1e-6).unwrap(),
                sigma_r: PositiveFinite::new(1e-6).unwrap(),
            }
        })
        .collect();

    let estimate = FiducialAligner::new()
        .align(&observations, &buf, body)
        .unwrap();
    assert!(
        (estimate.offset_secs - 0.030).abs() < 1e-4,
        "offset {} s",
        estimate.offset_secs
    );
}

/// Rotation-only motion pins the rotational part of χ² independently of
/// translation. At constant angular velocity, the relative rotation angle
/// is `ω·|τ−τ₀|`, so the unique minimum is again the injected 30 ms.
#[test]
fn fiducial_alignment_recovers_offset_from_rotation_only() {
    let body = BodyId::new(32);
    let mut buf = PoseBuffer::new().with_motion_envelope(
        PositiveFinite::new(1.0).unwrap(),
        PositiveFinite::new(2.0).unwrap(),
        PositiveFinite::new(2.0).unwrap(),
        PositiveFinite::new(2.0).unwrap(),
    );
    let pose_at = |t: Timestamp| {
        Pose::<Body, World>::from_parts(
            body,
            (),
            [0.0; 3],
            Rotation::from_axis_angle([0.0, 0.0, 1.0], 0.5 * t.as_secs_f64()).unwrap(),
        )
        .expect("finite pose")
    };
    for i in 0..N_FRAMES {
        let t = Timestamp::from_nanos(i as i64 * DT_NS);
        buf.ingest(RigidBodySample {
            body,
            stamp: t,
            pose: pose_at(t),
            mean_marker_error: 0.0,
        })
        .expect("valid pose sample");
    }
    let observations: Vec<_> = (20..(N_FRAMES - 20))
        .map(|i| {
            let t = Timestamp::from_nanos(i as i64 * DT_NS);
            FiducialObservation {
                stamp: t + Duration::from_millis(30),
                pose: pose_at(t),
                sigma_t: PositiveFinite::new(1e-6).unwrap(),
                sigma_r: PositiveFinite::new(1e-6).unwrap(),
            }
        })
        .collect();

    let estimate = FiducialAligner::new()
        .align(&observations, &buf, body)
        .unwrap();
    assert!(
        (estimate.offset_secs - 0.030).abs() < 1e-4,
        "offset {} s",
        estimate.offset_secs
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
