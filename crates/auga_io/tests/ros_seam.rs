//! The frozen output seam, driven end to end.
//!
//! Until `auga_core::Product` gained its `Dem` variant, `Sink::emit` could
//! be implemented but never *called*: the enum had no variants, so no
//! caller anywhere could construct an argument for it. These tests are the
//! evidence that this is over — a **real** DEM produced by the **real**
//! `auga_fusion` extraction crosses the **real** trait and arrives at a
//! sink, which can show what it received.
//!
//! Nothing here reaches a network.

#![cfg(feature = "ros")]

use auga_core::map::{BlockId, Map, MapParams, Voxel, VoxelIndex, sdf_to_fixed};
use auga_core::{
    DemCell, DemColumn, DemProduct, DemProductError, DerivedView, DirtySet, Duration,
    NonEmptySourceMask, PositiveFinite, Product, ProductKind, Rate, Sink, SinkError,
    SurfaceEstimate, Timestamp,
};
use auga_fusion::dem::{DemSigmaInputs, DemView, DemViewParams};
use auga_io::ros::grid_map::CellState;
use auga_io::ros::{
    BoundedQueuePublisher, DemRosSink, DemWindow, LAYER_ELEVATION, LAYER_STATE, LAYER_VARIANCE,
    PublishError, RosMessage, RosPublisher,
};

/// The map's voxel size. `MapParams` takes `f32`; the ROS window takes
/// `f64` metres, so the one value is widened at the single use site.
const VOXEL_SIZE: f32 = 0.05;
/// The column the fixture below observes: global voxel (4, 4).
const OBSERVED: DemColumn = DemColumn::new(4, 4);
/// The crossing sits midway between the voxel centres at z = 0.075 and
/// 0.125 (the same fixture `auga_fusion::dem::DemView` documents).
const EXPECTED_HEIGHT: f32 = 0.1;

/// One real map with one observed column, extracted by the real DEM view.
/// Returns the patch's cells exactly as `auga_fusion` produced them — same
/// order, same values, nothing re-derived here.
fn fused_dem_cells() -> Vec<(DemColumn, DemCell)> {
    let mut map = Map::new(MapParams {
        voxel_size: VOXEL_SIZE,
        truncation_voxels: 4.0,
        block_capacity: 8,
        bounds: None,
    })
    .expect("valid map params");
    let trunc = map.truncation_distance();
    let stamp = Timestamp::from_nanos(1_000);
    let id = BlockId::new(0, 0, 0);
    let block = map.allocate(id, stamp).expect("allocation");
    // Free above (+), material below (−): one zero crossing.
    for (lz, d) in [(3_u8, 0.075_f32), (2, 0.025), (1, -0.025), (0, -0.075)] {
        let vi = VoxelIndex::new(4, 4, lz).expect("in-block index");
        block.set_voxel(
            vi,
            Voxel {
                sdf: sdf_to_fixed(d, trunc).expect("in range"),
                weight: 1,
                sources: 0b1,
                ..Voxel::default()
            },
        );
    }
    map.record_observation(id, stamp);

    let mut view = DemView::new(
        DemViewParams {
            stale_after: Duration::from_secs(60),
            sigma: DemSigmaInputs::new(0.0, 0.0, 0.0).expect("valid sigma inputs"),
        },
        stamp,
    )
    .expect("valid view params");
    view.update(&map, &DirtySet::from_blocks(vec![id]))
        .cells()
        .to_vec()
}

/// The window this fixture publishes: the tight rectangle around the
/// fused patch, on the map's own voxel lattice.
fn window(cells: &[(DemColumn, DemCell)]) -> DemWindow {
    DemWindow::covering(cells, f64::from(VOXEL_SIZE))
        .expect("valid window")
        .expect("the fixture patch is not empty")
}

fn sink(
    cells: &[(DemColumn, DemCell)],
    hz: f64,
    capacity: usize,
) -> DemRosSink<BoundedQueuePublisher> {
    DemRosSink::new(
        "dem-compat",
        Rate::from_hz(hz).expect("positive"),
        window(cells),
        "map",
        BoundedQueuePublisher::new(capacity),
    )
    .expect("non-empty frame_id")
}

fn layer<'a>(message: &'a RosMessage, name: &str) -> &'a [f32] {
    let RosMessage::GridMap(grid) = message else {
        panic!(
            "a DEM sink must publish a GridMap, got {}",
            message.type_name()
        );
    };
    let index = grid
        .layers
        .iter()
        .position(|l| l == name)
        .expect("the layer is declared");
    &grid
        .data
        .get(index)
        .expect("one Float32MultiArray per declared layer")
        .data
}

/// A hand-built product, for the arms the analytic fixture cannot reach.
fn product_of(cells: Vec<(DemColumn, DemCell)>) -> Product {
    Product::Dem(DemProduct::new(cells).expect("ascending columns"))
}

fn observed(height: f32) -> DemCell {
    DemCell::Observed {
        estimate: SurfaceEstimate {
            height,
            sigma: PositiveFinite::new(0.01_f32).expect("positive"),
            sources: NonEmptySourceMask::new(0b1).expect("non-empty"),
        },
        age: Duration::ZERO,
    }
}

#[test]
fn a_measured_sigma_whose_variance_overflows_is_refused_by_the_ros_encoder() {
    let cells = fused_dem_cells();
    let mut s = sink(&cells, 1.0, 100);
    // σ = f32::MAX is a valid estimate at the DEM seam, but σ² overflows the
    // f32 `variance` layer: the encoder refuses rather than write infinity
    // under a "measured" state.
    let huge = DemCell::Observed {
        estimate: SurfaceEstimate {
            height: 0.25,
            sigma: PositiveFinite::new(f32::MAX).expect("positive finite sigma"),
            sources: NonEmptySourceMask::new(0b1).expect("non-empty"),
        },
        age: Duration::ZERO,
    };
    let err = Sink::emit(
        &mut s,
        &product_of(vec![(OBSERVED, huge)]),
        Timestamp::ORIGIN,
    )
    .expect_err("an unrepresentable variance must not be published");
    assert!(
        err.to_string().contains("variance"),
        "the refusal names the layer: {err}"
    );
    assert!(
        matches!(&err, SinkError::Encode(message) if message.contains("nothing was published")),
        "an encoder refusal is neither a drop nor a transport failure: {err:?}"
    );
    assert_eq!(s.refused(), 1);
    assert_eq!(
        s.publisher().attempts(),
        0,
        "the transport was never reached"
    );

    // Non-vacuity: the same column with an ordinary σ publishes.
    Sink::emit(
        &mut s,
        &product_of(vec![(OBSERVED, observed(0.25))]),
        Timestamp::ORIGIN,
    )
    .expect("a representable variance publishes");
    assert_eq!(s.refused(), 1, "the clean path adds no refusal");
    assert_eq!(s.stats().emitted, 1);
}

/// Compare every field of two GridMap messages, including NaN-bearing layer
/// data (whose ordinary `PartialEq` semantics make equal NaNs compare unequal).
fn assert_grid_maps_bit_identical(a: &RosMessage, b: &RosMessage) {
    let (RosMessage::GridMap(a), RosMessage::GridMap(b)) = (a, b) else {
        panic!("both deterministic outputs must be GridMaps");
    };
    assert_eq!(a.header, b.header);
    assert_eq!(a.info.resolution.to_bits(), b.info.resolution.to_bits());
    assert_eq!(a.info.length_x.to_bits(), b.info.length_x.to_bits());
    assert_eq!(a.info.length_y.to_bits(), b.info.length_y.to_bits());
    assert_eq!(
        a.info.pose.position.x.to_bits(),
        b.info.pose.position.x.to_bits()
    );
    assert_eq!(
        a.info.pose.position.y.to_bits(),
        b.info.pose.position.y.to_bits()
    );
    assert_eq!(
        a.info.pose.position.z.to_bits(),
        b.info.pose.position.z.to_bits()
    );
    assert_eq!(
        a.info.pose.orientation.x.to_bits(),
        b.info.pose.orientation.x.to_bits()
    );
    assert_eq!(
        a.info.pose.orientation.y.to_bits(),
        b.info.pose.orientation.y.to_bits()
    );
    assert_eq!(
        a.info.pose.orientation.z.to_bits(),
        b.info.pose.orientation.z.to_bits()
    );
    assert_eq!(
        a.info.pose.orientation.w.to_bits(),
        b.info.pose.orientation.w.to_bits()
    );
    assert_eq!(a.layers, b.layers);
    assert_eq!(a.basic_layers, b.basic_layers);
    assert_eq!(a.data.len(), b.data.len());
    for (a_array, b_array) in a.data.iter().zip(&b.data) {
        assert_eq!(a_array.layout, b_array.layout);
        assert_eq!(
            a_array
                .data
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            b_array
                .data
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }
    assert_eq!(a.outer_start_index, b.outer_start_index);
    assert_eq!(a.inner_start_index, b.inner_start_index);
}

// The headline: constructed, emitted, received, measured.

#[test]
fn a_fused_dem_crosses_the_frozen_seam_and_arrives_at_the_publisher() {
    let cells = fused_dem_cells();
    // The fixture is only evidence if fusion really measured something.
    let fused_estimate = cells
        .iter()
        .find_map(|(column, cell)| (*column == OBSERVED).then(|| cell.estimate()).flatten())
        .expect("the fixture column must carry a measured estimate");
    let fused_height = fused_estimate.height;
    assert!(
        (f64::from(fused_height) - f64::from(EXPECTED_HEIGHT)).abs() < 1e-4,
        "auga_fusion measured {fused_height} m, not the analytic crossing"
    );

    let mut s = sink(&cells, 1.0, 4);
    let t = Timestamp::from_nanos(2_000);
    let product = product_of(cells.clone());

    {
        // Through the trait object: this is the frozen seam, not the
        // concrete type's mirror methods.
        let seam: &mut dyn Sink = &mut s;
        assert_eq!(seam.accepts(), ProductKind::Dem);
        assert_eq!(seam.rate().hz(), 1.0);
        seam.emit(&product, t)
            .expect("a draining publisher loses nothing");
    }

    // Received.
    let published = s.publisher_mut().drain_all();
    assert_eq!(published.len(), 1, "one emit, one message");
    let message = published.first().expect("one message");
    assert_eq!(message.type_name(), "grid_map_msgs/msg/GridMap");
    assert_eq!(message.product_kind(), ProductKind::Dem);

    // Measured: the height fusion computed is the height that arrived, and
    // it landed in the cell the column names.
    let index = window(&cells)
        .data_index(OBSERVED)
        .expect("the covering window contains the observed column");
    let elevation = layer(message, LAYER_ELEVATION);
    assert_eq!(
        elevation.get(index).copied(),
        Some(fused_height),
        "the published elevation is the fused estimate, bit for bit"
    );
    let variance = layer(message, LAYER_VARIANCE);
    let fused_variance = fused_estimate.sigma.get() * fused_estimate.sigma.get();
    assert!(fused_variance > 0.0, "the fixture exercises nonzero σ²");
    assert_eq!(
        variance.get(index).copied(),
        Some(fused_variance),
        "the published variance is σ², not σ"
    );
    let state = layer(message, LAYER_STATE);
    assert_eq!(state.get(index).copied(), Some(CellState::Observed.code()));

    // And every other cell in the rectangle asserts no terrain.
    let measured = elevation.iter().filter(|e| e.is_finite()).count();
    assert_eq!(measured, 1, "exactly one cell carries a height");

    // Accounting.
    assert_eq!(s.stats().emitted, 1);
    assert_eq!(s.stats().dropped, 0);
    assert_eq!(s.refused(), 0);
    assert!(s.stats().accounts_for_every_offer());
}

// The seam reports what its contract says it must.

#[test]
fn a_stalled_publisher_becomes_a_counted_drop_on_the_frozen_seam() {
    let cells = fused_dem_cells();
    let mut s = sink(&cells, 1.0, 0); // capacity 0: every hand-off refused
    let product = product_of(cells);

    let err = Sink::emit(&mut s, &product, Timestamp::ORIGIN)
        .expect_err("a full publisher must report the drop");
    assert_eq!(err, SinkError::Dropped { dropped: 1 });
    assert_eq!(s.publisher().attempts(), 1, "one attempt, no retry");
    assert_eq!(s.refused(), 0, "a drop is not an encode refusal");
    assert!(s.stats().accounts_for_every_offer());
}

#[test]
fn rate_decimation_through_the_seam_is_not_an_error_and_publishes_nothing() {
    let cells = fused_dem_cells();
    let mut s = sink(&cells, 1.0, 100); // 1 Hz, offered at 10 Hz
    let product = product_of(cells);

    for k in 0..11_i64 {
        Sink::emit(&mut s, &product, Timestamp::from_nanos(k * 100_000_000))
            .expect("decimation is not an error");
    }
    let stats = s.stats();
    assert_eq!(stats.offered, 11);
    assert_eq!(stats.emitted, 2, "t = 0 and t = 1 s");
    assert_eq!(stats.skipped_by_rate, 9);
    assert_eq!(stats.dropped, 0);
    assert_eq!(s.publisher().len(), 2, "only the due offers were published");
    assert!(stats.accounts_for_every_offer());
}

#[test]
fn one_product_fans_out_to_two_sinks_that_decimate_independently() {
    let cells = fused_dem_cells();
    let product = product_of(cells.clone());
    let mut fast = sink(&cells, 10.0, 100);
    let mut slow = sink(&cells, 1.0, 100);

    for k in 0..11_i64 {
        let t = Timestamp::from_nanos(k * 100_000_000);
        Sink::emit(&mut fast, &product, t).expect("draining");
        Sink::emit(&mut slow, &product, t).expect("draining");
    }
    assert_eq!(fast.stats().emitted, 11, "10 Hz sink takes every offer");
    assert_eq!(slow.stats().emitted, 2, "1 Hz sink takes t = 0 and t = 1 s");
    // Fan-out is composition: neither sink can see or affect the
    // other's gate, and both read the same immutable product.
    assert!(fast.stats().accounts_for_every_offer());
    assert!(slow.stats().accounts_for_every_offer());
}

// Refusals: the sink never fabricates a message it cannot honestly encode.

#[test]
fn a_non_finite_measured_height_is_refused_at_the_dem_seam_and_nothing_is_published() {
    let cells = fused_dem_cells();
    let mut s = sink(&cells, 1.0, 100);

    // A *measured* cell whose height is not a number is rejected at product
    // construction, before any sink can encode or publish it.
    let err = DemProduct::new(vec![(OBSERVED, observed(f32::NAN))])
        .expect_err("a non-finite measurement cannot enter the DEM seam");
    assert!(matches!(
        err,
        DemProductError::InvalidObservedCell {
            what: "height must be finite",
            ..
        }
    ));
    assert_eq!(
        s.publisher().attempts(),
        0,
        "the invalid product was never published"
    );
    assert_eq!(s.refused(), 0);
    assert_eq!(s.stats().offered, 0, "an invalid product was never offered");
    assert!(s.stats().accounts_for_every_offer());

    // Non-vacuity: the same sink, the same column, a finite height — the
    // refusal is about the value, not about the fixture.
    let clean = product_of(vec![(OBSERVED, observed(0.25))]);
    Sink::emit(&mut s, &clean, Timestamp::ORIGIN).expect("a finite measurement publishes");
    assert_eq!(s.refused(), 0, "the clean path adds no refusal");
    assert_eq!(s.stats().emitted, 1);
}

#[test]
fn a_session_instant_outside_ros_time_is_refused_rather_than_truncated() {
    let cells = fused_dem_cells();
    let mut s = sink(&cells, 1.0, 100);
    let product = product_of(cells);

    // Whole seconds must fit i32; this instant's do not.
    let far = Timestamp::from_nanos(i64::MAX);
    let err = Sink::emit(&mut s, &product, far).expect_err("an unrepresentable stamp is refused");
    assert!(matches!(err, SinkError::Encode(_)));
    assert_eq!(s.refused(), 1);
    assert_eq!(s.publisher().attempts(), 0);

    // Non-vacuity: a representable instant on the same sink publishes.
    Sink::emit(&mut s, &product, Timestamp::ORIGIN).expect("a representable stamp publishes");
    assert_eq!(s.refused(), 1);
    assert_eq!(s.stats().emitted, 1);
}

#[test]
fn a_publisher_failure_remains_a_transport_error() {
    struct FailedPublisher;

    impl RosPublisher for FailedPublisher {
        fn try_publish(&mut self, _message: &RosMessage) -> Result<(), PublishError> {
            Err(PublishError::Failed("test transport failure".to_owned()))
        }
    }

    let cells = fused_dem_cells();
    let mut s = DemRosSink::new(
        "dem-compat",
        Rate::from_hz(1.0).expect("positive rate"),
        window(&cells),
        "map",
        FailedPublisher,
    )
    .expect("valid sink");
    let product = product_of(cells);

    let err = Sink::emit(&mut s, &product, Timestamp::ORIGIN)
        .expect_err("publisher failure must reach the caller");

    assert!(matches!(err, SinkError::Transport(_)));
    assert_eq!(s.refused(), 0, "encoding succeeded");
    assert_eq!(s.stats().transport_failures, 1);
}

#[test]
fn a_publisher_encoding_refusal_remains_an_encode_error() {
    struct EncodingRefusal;

    impl RosPublisher for EncodingRefusal {
        fn try_publish(&mut self, _message: &RosMessage) -> Result<(), PublishError> {
            Err(PublishError::Encode(
                "CDR string contains an interior NUL".to_owned(),
            ))
        }
    }

    let cells = fused_dem_cells();
    let mut s = DemRosSink::new(
        "dem-compat",
        Rate::from_hz(1.0).expect("positive rate"),
        window(&cells),
        "map",
        EncodingRefusal,
    )
    .expect("valid sink");
    let product = product_of(cells);

    let err = Sink::emit(&mut s, &product, Timestamp::ORIGIN)
        .expect_err("publisher encoding refusal must reach the caller");

    assert_eq!(
        err,
        SinkError::Encode("CDR string contains an interior NUL".to_owned())
    );
    assert_eq!(s.refused(), 0, "publisher refusal is not DEM encoding");
    assert_eq!(s.stats().encoding_failures, 1);
    assert_eq!(s.stats().transport_failures, 0);
    assert!(s.stats().accounts_for_every_offer());
}

#[test]
fn a_sink_without_a_tf_frame_is_refused_at_construction() {
    let cells = fused_dem_cells();
    assert!(
        DemRosSink::new(
            "dem-compat",
            Rate::from_hz(1.0).expect("positive"),
            window(&cells),
            "",
            BoundedQueuePublisher::new(1),
        )
        .is_err(),
        "guessing a TF frame would be fabrication"
    );
}

#[test]
fn a_sink_with_nul_in_its_tf_frame_is_refused_with_a_typed_error() {
    let cells = fused_dem_cells();
    let err = DemRosSink::new(
        "dem-compat",
        Rate::from_hz(1.0).expect("positive"),
        window(&cells),
        "map\0frame",
        BoundedQueuePublisher::new(1),
    )
    .expect_err("CDR strings cannot contain NUL bytes");

    assert_eq!(err, auga_io::ros::RosEncodeError::NulFrameId);
}

#[test]
fn an_unobserved_column_publishes_no_height_through_the_seam() {
    let cells = vec![
        (DemColumn::new(0, 0), observed(0.5)),
        (
            DemColumn::new(0, 1),
            DemCell::Unobserved {
                reason: auga_core::UnobservedReason::NoCrossing,
            },
        ),
    ];
    let mut s = sink(&cells, 1.0, 4);
    Sink::emit(&mut s, &product_of(cells.clone()), Timestamp::ORIGIN).expect("draining");

    let published = s.publisher_mut().drain_all();
    let message = published.first().expect("one message");
    let w = window(&cells);
    let elevation = layer(message, LAYER_ELEVATION);
    let state = layer(message, LAYER_STATE);

    let measured = w.data_index(DemColumn::new(0, 0)).expect("in window");
    let unobserved = w.data_index(DemColumn::new(0, 1)).expect("in window");
    assert_eq!(elevation.get(measured).copied(), Some(0.5_f32));
    assert!(
        elevation
            .get(unobserved)
            .copied()
            .expect("in window")
            .is_nan(),
        "an unobserved column must not publish a number"
    );
    assert_eq!(
        state.get(unobserved).copied(),
        Some(CellState::Unobserved.code()),
        "and it must say so explicitly, not by NaN alone"
    );
}

#[test]
fn an_empty_dem_publishes_a_rectangle_that_asserts_nothing() {
    // A window the caller configured, and a product reporting no column at
    // all — the incremental extraction's answer for an empty dirty set.
    let w =
        DemWindow::new(DemColumn::new(0, 0), 2, 2, f64::from(VOXEL_SIZE)).expect("valid window");
    let mut s = DemRosSink::new(
        "dem-compat",
        Rate::from_hz(1.0).expect("positive"),
        w,
        "map",
        BoundedQueuePublisher::new(4),
    )
    .expect("non-empty frame_id");

    let empty = product_of(Vec::new());
    Sink::emit(&mut s, &empty, Timestamp::ORIGIN).expect("an empty DEM is not a failure");
    assert_eq!(s.refused(), 0);

    let published = s.publisher_mut().drain_all();
    let message = published.first().expect("one message");
    let elevation = layer(message, LAYER_ELEVATION);
    let state = layer(message, LAYER_STATE);
    assert_eq!(elevation.len(), 4);
    assert!(
        elevation.iter().all(|e| e.is_nan()),
        "no cell may carry a height"
    );
    assert!(
        state
            .iter()
            .all(|c| (*c - CellState::NotExtracted.code()).abs() < f32::EPSILON),
        "every cell says it was never scanned — not 'unobserved', which is a scan result"
    );
}

// Determinism: the same product emits the same complete message, every time.

#[test]
fn the_same_product_emits_an_identical_message_every_time() {
    let cells = fused_dem_cells();
    let product = product_of(cells.clone());
    let t = Timestamp::from_nanos(7_500_000_000);

    let mut first = sink(&cells, 1.0, 4);
    Sink::emit(&mut first, &product, t).expect("draining");
    let a = first.publisher_mut().drain_all();

    // A second sink, a second product value built from the same cells.
    let mut second = sink(&cells, 1.0, 4);
    Sink::emit(&mut second, &product_of(cells), t).expect("draining");
    let b = second.publisher_mut().drain_all();

    assert_eq!(a.len(), b.len());
    assert!(
        !a.is_empty(),
        "the comparison is not over two empty vectors"
    );
    for (first, second) in a.iter().zip(&b) {
        assert_grid_maps_bit_identical(first, second);
    }
}
