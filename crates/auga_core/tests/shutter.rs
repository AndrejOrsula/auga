use auga_core::{
    Capability, CapabilitySet, Covariance6, DeviceProvenance, Duration, FrameTransformUncertainty,
    Intrinsics, Pose, ResolvedView, RollingShutter, RowOrder, Sensor, Shutter, ShutterError,
    SourceDescriptor, SourceId, Timestamp, World,
};

fn descriptor(shutter: Option<Shutter>) -> SourceDescriptor {
    SourceDescriptor {
        source: SourceId::new(1),
        provenance: DeviceProvenance::default(),
        capabilities: CapabilitySet::from_slice(&[Capability::SceneRgb]),
        nominal_rate_hz: None,
        shutter,
        calibration: None,
    }
}

fn resolved_view(shutter: Option<Shutter>, stamp: Timestamp) -> Result<ResolvedView, ShutterError> {
    let descriptor = descriptor(shutter);
    let uncertainty = FrameTransformUncertainty {
        pose_covariance: Covariance6::from_row_major([0.0; 36]).expect("zero covariance"),
        calibration_covariance: Covariance6::from_row_major([0.0; 36]).expect("zero covariance"),
        stamp_std_dev: auga_core::PositiveFinite::new(f64::MIN_POSITIVE)
            .expect("positive timestamp uncertainty"),
    };
    ResolvedView::from_descriptor(
        &descriptor,
        stamp,
        Pose::<Sensor, World>::identity(descriptor.source, ()),
        uncertainty,
        None::<Intrinsics>,
    )
}

fn rolling(readout_ns: i64, order: RowOrder) -> Shutter {
    Shutter::Rolling(
        RollingShutter::new(Duration::from_nanos(readout_ns), order).expect("positive readout"),
    )
}

#[test]
fn rolling_shutter_rejects_nonpositive_readout() {
    assert_eq!(
        RollingShutter::new(Duration::ZERO, RowOrder::TopFirst),
        Err(ShutterError::InvalidReadout)
    );
    assert_eq!(
        RollingShutter::new(Duration::from_nanos(-1), RowOrder::BottomFirst),
        Err(ShutterError::InvalidReadout)
    );
}

#[test]
fn descriptor_must_declare_a_shutter_and_global_shutter_keeps_stamp() {
    assert!(matches!(
        resolved_view(None, Timestamp::ORIGIN),
        Err(ShutterError::Undeclared)
    ));

    let stamp = Timestamp::from_nanos(42);
    let view = resolved_view(Some(Shutter::Global), stamp).expect("declared global shutter");
    for row in [0, 1, 47] {
        assert_eq!(view.row_time(row, 48), Ok(stamp));
    }
    assert_eq!(view.row_time(0, 0), Err(ShutterError::ZeroHeight));
}

#[test]
fn one_row_rolling_shutter_has_the_frame_stamp() {
    let stamp = Timestamp::from_nanos(123);
    let view = resolved_view(Some(rolling(10_000_000, RowOrder::TopFirst)), stamp)
        .expect("declared rolling shutter");
    assert_eq!(view.row_time(0, 1), Ok(stamp));
}

#[test]
fn two_row_readout_places_rows_two_point_five_milliseconds_apart_from_center() {
    let stamp = Timestamp::from_nanos(100_000_000);
    let view = resolved_view(Some(rolling(10_000_000, RowOrder::TopFirst)), stamp)
        .expect("declared rolling shutter");
    assert_eq!(view.row_time(0, 2), Ok(Timestamp::from_nanos(97_500_000)));
    assert_eq!(view.row_time(1, 2), Ok(Timestamp::from_nanos(102_500_000)));
}

#[test]
fn odd_height_has_a_center_row_and_even_height_ties_round_away_from_zero() {
    // At H=3 and R=3 ns, the row offsets are hand-derived as
    // (-1, 0, +1) ns: the middle row is exactly the frame stamp.
    let odd = resolved_view(
        Some(rolling(3, RowOrder::TopFirst)),
        Timestamp::from_nanos(20),
    )
    .expect("declared rolling shutter");
    assert_eq!(odd.row_time(0, 3), Ok(Timestamp::from_nanos(19)));
    assert_eq!(odd.row_time(1, 3), Ok(Timestamp::from_nanos(20)));
    assert_eq!(odd.row_time(2, 3), Ok(Timestamp::from_nanos(21)));

    // For H=4 and R=4 ns, row 0 has offset -12/8 = -1.5 ns and row 3
    // has offset +12/8 = +1.5 ns. Nearest-nanosecond rounding sends both
    // ties away from the frame stamp.
    let ties = resolved_view(Some(rolling(4, RowOrder::TopFirst)), Timestamp::ORIGIN)
        .expect("declared rolling shutter");
    assert_eq!(ties.row_time(0, 4), Ok(Timestamp::from_nanos(-2)));
    assert_eq!(ties.row_time(3, 4), Ok(Timestamp::from_nanos(2)));
}

#[test]
fn bottom_first_mirrors_top_first_rows() {
    let stamp = Timestamp::from_nanos(1_000);
    let top = resolved_view(Some(rolling(17, RowOrder::TopFirst)), stamp)
        .expect("declared top-first shutter");
    let bottom = resolved_view(Some(rolling(17, RowOrder::BottomFirst)), stamp)
        .expect("declared bottom-first shutter");
    for row in 0..9 {
        assert_eq!(
            bottom.row_time(row, 9),
            top.row_time(8 - row, 9),
            "bottom-first row {row} mirrors top-first row {}",
            8 - row
        );
    }
}

#[test]
fn symmetric_rows_remain_symmetric_across_readouts_and_heights() {
    for readout in [1, 2, 17, 101, i64::MAX] {
        for order in [RowOrder::TopFirst, RowOrder::BottomFirst] {
            let view = resolved_view(Some(rolling(readout, order)), Timestamp::ORIGIN)
                .expect("declared rolling shutter");
            for height in 1..=64 {
                let last = height - 1;
                for row in 0..height {
                    let left = view.row_time(row, height).expect("valid row").as_nanos();
                    let right = view
                        .row_time(last - row, height)
                        .expect("mirrored valid row")
                        .as_nanos();
                    assert_eq!(
                        i128::from(left) + i128::from(right),
                        0,
                        "readout {readout} ns, order {order:?}, height {height}, row {row}"
                    );
                }
            }

            // Keep boundary samples at the largest representable image height.
            let height = u32::MAX;
            let last = height - 1;
            for row in [0, 1, last / 2, last - 1, last] {
                let left = view
                    .row_time(row, height)
                    .expect("valid extreme row")
                    .as_nanos();
                let right = view
                    .row_time(last - row, height)
                    .expect("valid mirrored extreme row")
                    .as_nanos();
                assert_eq!(
                    i128::from(left) + i128::from(right),
                    0,
                    "readout {readout} ns, order {order:?}, height {height}, row {row}"
                );
            }
        }
    }
}

#[test]
fn row_times_outside_timestamp_range_are_refused() {
    let earliest = resolved_view(
        Some(rolling(i64::MAX, RowOrder::TopFirst)),
        Timestamp::from_nanos(i64::MIN),
    )
    .expect("declared rolling shutter");
    assert_eq!(earliest.row_time(0, 2), Err(ShutterError::OutOfRange));

    let latest = resolved_view(
        Some(rolling(i64::MAX, RowOrder::TopFirst)),
        Timestamp::from_nanos(i64::MAX),
    )
    .expect("declared rolling shutter");
    assert_eq!(latest.row_time(1, 2), Err(ShutterError::OutOfRange));
}

#[test]
fn row_at_or_beyond_height_is_refused() {
    let view = resolved_view(Some(rolling(10, RowOrder::TopFirst)), Timestamp::ORIGIN)
        .expect("declared rolling shutter");
    assert_eq!(
        view.row_time(3, 3),
        Err(ShutterError::RowOutOfBounds { row: 3, height: 3 })
    );
}
