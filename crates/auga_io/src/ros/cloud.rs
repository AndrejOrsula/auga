//! DEM → `sensor_msgs/msg/PointCloud2`.
//!
//! # The one rule that matters
//!
//! **A cell with no measurement contributes no point.** An
//! [`Unobserved`](auga_core::DemCell::Unobserved) column and a column the
//! view never scanned are simply absent from the cloud — not a point at
//! `z = 0`, not a NaN point, not a point with a huge σ. A point in this
//! cloud is a claim that a surface was measured there, and `auga` does not
//! make that claim without evidence.
//!
//! [`DemCell::Stale`] **does** contribute: it is
//! a real past measurement. It is distinguishable, because every point
//! carries the same `state` code the `grid_map` `state` layer uses
//! ([`CellState`]), so nothing in the cloud silently
//! promotes a stale estimate to a current one.
//!
//! # Point layout
//!
//! Five `FLOAT32` fields, little-endian, `point_step = 20`:
//!
//! | Field | Offset | Meaning |
//! |---|---|---|
//! | `x` | 0 | column centre x, metres |
//! | `y` | 4 | column centre y, metres |
//! | `z` | 8 | measured surface height, metres |
//! | `variance` | 12 | σ², m² — the composed 1-σ, squared |
//! | `state` | 16 | `1.0` current, `2.0` stale (never `0.0`/`-1.0`) |
//!
//! `x`, `y`, `z` first and in that order is what makes the cloud readable by
//! a stock consumer that knows nothing about `auga`; `variance` and `state`
//! are ordinary extra `PointField`s, not a new message type.
//!
//! `height = 1`, `width = points`, `is_bigendian = false`, `is_dense = true`
//! — and `is_dense` is honest because a non-finite measurement is refused
//! ([`RosEncodeError::NonFiniteMeasurement`]), never written.
//!
//! Points are emitted in ascending [`DemColumn`] order, so the byte buffer
//! is a deterministic function of the window and the cell set.

use auga_core::{DemCell, DemColumn};

use super::RosEncodeError;
use super::grid_map::{CellState, DemWindow};
use super::msg::{Header, POINT_FIELD_FLOAT32, PointCloud2, PointField};

/// Bytes per point.
pub const CLOUD_POINT_STEP: u32 = 20;

/// The five `PointField`s of the emitted cloud, in offset order.
pub const CLOUD_FIELDS: [(&str, u32); 5] = [
    ("x", 0),
    ("y", 4),
    ("z", 8),
    ("variance", 12),
    ("state", 16),
];

/// Encodes the **measured** cells of a window as `sensor_msgs/msg/PointCloud2`
/// (module docs).
///
/// # Errors
///
/// [`RosEncodeError::NonFiniteMeasurement`] when a measured cell carries a
/// non-finite height or σ. The cloud declares `is_dense = true`, so the
/// encoder refuses such a cell instead of writing a NaN point under that
/// declaration. [`RosEncodeError::WindowTooLarge`] when the measured points'
/// `row_step` bytes do not fit `u32`.
pub fn point_cloud2(
    window: &DemWindow,
    cells: &[(DemColumn, DemCell)],
    header: Header,
) -> Result<PointCloud2, RosEncodeError> {
    let (placed, _) = window.place(cells);
    // Refuse an unrepresentable row before building any point data: every
    // placed cell with an estimate becomes one point below.
    let measured = placed
        .iter()
        .filter(|cell| cell.and_then(|c| c.estimate()).is_some())
        .count();
    row_step(
        u32::try_from(measured).map_err(|_| RosEncodeError::WindowTooLarge { cells: measured })?,
    )?;

    let mut data: Vec<u8> = Vec::new();
    let mut points = 0_u32;
    // Ascending DemColumn order: x outer, y inner (DemColumn's own `Ord`).
    for dx in 0..window.size_x() {
        for dy in 0..window.size_y() {
            #[allow(clippy::cast_possible_wrap)]
            // both < size, and DemWindow::new proved the sum fits i64
            let column = DemColumn::new(window.min().x + dx as i64, window.min().y + dy as i64);
            let Some(index) = window.data_index(column) else {
                continue; // unreachable: the loop bounds are the window
            };
            let state = CellState::of(placed[index]);
            // `estimate()` IS the pattern match: an unobserved cell
            // has nothing to read, so it never reaches the writer below.
            let Some(estimate) = placed[index].and_then(|c| c.estimate()) else {
                continue;
            };
            debug_assert!(state.is_measured());
            let sigma = estimate.sigma.get();
            let variance = sigma * sigma;
            if !estimate.height.is_finite() {
                return Err(RosEncodeError::NonFiniteMeasurement {
                    x: column.x,
                    y: column.y,
                    what: "height",
                });
            }
            if !variance.is_finite() {
                return Err(RosEncodeError::NonFiniteMeasurement {
                    x: column.x,
                    y: column.y,
                    what: "variance",
                });
            }
            let (cx, cy) = window.column_centre_m(column);
            #[allow(clippy::cast_possible_truncation)] // f32 point precision by contract
            let (cx, cy) = (cx as f32, cy as f32);
            if !cx.is_finite() {
                return Err(RosEncodeError::NonFiniteMeasurement {
                    x: column.x,
                    y: column.y,
                    what: "point-cloud x coordinate after f32 conversion",
                });
            }
            if !cy.is_finite() {
                return Err(RosEncodeError::NonFiniteMeasurement {
                    x: column.x,
                    y: column.y,
                    what: "point-cloud y coordinate after f32 conversion",
                });
            }
            for value in [cx, cy, estimate.height, variance, state.code()] {
                data.extend_from_slice(&value.to_le_bytes());
            }
            points = points.saturating_add(1);
        }
    }

    let fields = CLOUD_FIELDS
        .iter()
        .map(|(name, offset)| PointField {
            name: (*name).to_owned(),
            offset: *offset,
            datatype: POINT_FIELD_FLOAT32,
            count: 1,
        })
        .collect();

    Ok(PointCloud2 {
        header,
        height: 1,
        width: points,
        fields,
        is_bigendian: false,
        point_step: CLOUD_POINT_STEP,
        row_step: row_step(points)?,
        data,
        is_dense: true,
    })
}

/// `row_step` of a one-row cloud of `points` points, refused when it does not
/// fit `u32`: a saturated value would describe fewer bytes than `data` holds.
fn row_step(points: u32) -> Result<u32, RosEncodeError> {
    CLOUD_POINT_STEP
        .checked_mul(points)
        .ok_or(RosEncodeError::WindowTooLarge {
            cells: usize::try_from(points).unwrap_or(usize::MAX),
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use auga_core::{
        Duration, NonEmptySourceMask, PositiveFinite, SurfaceEstimate, UnobservedReason,
    };

    fn measured(height: f32, sigma: f32, age_s: i64, stale: bool) -> DemCell {
        let estimate = SurfaceEstimate {
            height,
            sigma: PositiveFinite::new(sigma).expect("positive"),
            sources: NonEmptySourceMask::new(0b1).expect("non-empty"),
        };
        let age = Duration::from_secs(age_s);
        if stale {
            DemCell::Stale { estimate, age }
        } else {
            DemCell::Observed { estimate, age }
        }
    }

    #[test]
    fn field_offsets_tile_the_point_step_without_gap_or_overlap() {
        let mut expected = 0_u32;
        for (name, offset) in CLOUD_FIELDS {
            assert_eq!(offset, expected, "field {name} offset");
            expected += 4; // FLOAT32
        }
        assert_eq!(expected, CLOUD_POINT_STEP);
    }

    #[test]
    fn only_measured_cells_become_points() {
        let window = DemWindow::new(DemColumn::new(0, 0), 2, 2, 0.5).expect("valid");
        let cells = [
            (DemColumn::new(0, 0), measured(1.25, 0.1, 0, false)),
            (
                DemColumn::new(0, 1),
                DemCell::Unobserved {
                    reason: UnobservedReason::NeverObserved,
                },
            ),
            (
                DemColumn::new(1, 0),
                DemCell::Unobserved {
                    reason: UnobservedReason::NoCrossing,
                },
            ),
            // (1, 1) deliberately absent: NotExtracted.
        ];
        let cloud = point_cloud2(&window, &cells, header()).expect("encodes");
        assert_eq!(cloud.width, 1, "one measured cell, one point");
        assert_eq!(cloud.data.len(), CLOUD_POINT_STEP as usize);
        assert_eq!(cloud.row_step, CLOUD_POINT_STEP);
        // Column (0, 0) centre at 0.5 m cells is (0.25, 0.25).
        let f = |i: usize| {
            f32::from_le_bytes([
                cloud.data[i],
                cloud.data[i + 1],
                cloud.data[i + 2],
                cloud.data[i + 3],
            ])
        };
        assert!((f(0) - 0.25).abs() < 1e-6);
        assert!((f(4) - 0.25).abs() < 1e-6);
        assert!((f(8) - 1.25).abs() < 1e-6);
        assert!((f(12) - 0.01).abs() < 1e-6, "variance = sigma^2");
        assert_eq!(f(16), CellState::Observed.code());
    }

    #[test]
    fn multiple_points_follow_x_outer_y_inner_order() {
        let window = DemWindow::new(DemColumn::new(0, 0), 2, 2, 0.5).expect("valid");
        // Deliberately supply cells out of order. The cloud order comes from
        // the window traversal: x outer, y inner.
        let cells = [
            (DemColumn::new(1, 1), measured(4.0, 0.1, 0, false)),
            (DemColumn::new(0, 1), measured(2.0, 0.1, 0, false)),
            (DemColumn::new(1, 0), measured(3.0, 0.1, 0, false)),
            (DemColumn::new(0, 0), measured(1.0, 0.1, 0, false)),
        ];
        let cloud = point_cloud2(&window, &cells, header()).expect("encodes");
        let read = |point: usize, offset: usize| {
            let start = point * CLOUD_POINT_STEP as usize + offset;
            f32::from_le_bytes(
                cloud.data[start..start + 4]
                    .try_into()
                    .expect("field is four bytes"),
            )
        };

        assert_eq!(cloud.width, 4);
        assert_eq!(
            (0..cloud.width as usize)
                .map(|i| (read(i, 0), read(i, 4), read(i, 8)))
                .collect::<Vec<_>>(),
            [
                (0.25, 0.25, 1.0),
                (0.25, 0.75, 2.0),
                (0.75, 0.25, 3.0),
                (0.75, 0.75, 4.0),
            ],
            "x ascends outside y, independent of input cell order"
        );
    }

    #[test]
    fn a_dem_with_no_measurement_yields_an_empty_but_well_formed_cloud() {
        let window = DemWindow::new(DemColumn::new(0, 0), 2, 2, 0.5).expect("valid");
        let cells = [(
            DemColumn::new(0, 0),
            DemCell::Unobserved {
                reason: UnobservedReason::NeverObserved,
            },
        )];
        let cloud = point_cloud2(&window, &cells, header()).expect("encodes");
        assert_eq!((cloud.width, cloud.height), (0, 1));
        assert!(cloud.data.is_empty());
        assert_eq!(cloud.row_step, 0);
        assert_eq!(cloud.fields.len(), 5, "the layout is still declared");
    }

    #[test]
    fn stale_contributes_a_point_that_says_it_is_stale() {
        let window = DemWindow::new(DemColumn::new(0, 0), 1, 1, 0.5).expect("valid");
        let cells = [(DemColumn::new(0, 0), measured(2.0, 0.5, 99, true))];
        let cloud = point_cloud2(&window, &cells, header()).expect("encodes");
        assert_eq!(cloud.width, 1);
        let state = f32::from_le_bytes([
            cloud.data[16],
            cloud.data[17],
            cloud.data[18],
            cloud.data[19],
        ]);
        assert_eq!(state, CellState::Stale.code());
        assert_ne!(state, CellState::Observed.code());
    }

    fn header() -> Header {
        super::super::header(auga_core::Timestamp::ORIGIN, "map").expect("valid header")
    }

    #[test]
    fn row_step_is_exact_until_it_no_longer_fits_u32() {
        assert_eq!(row_step(0), Ok(0));
        assert_eq!(row_step(3), Ok(3 * CLOUD_POINT_STEP));
        let largest = u32::MAX / CLOUD_POINT_STEP;
        assert_eq!(row_step(largest), Ok(largest * CLOUD_POINT_STEP));
        assert_eq!(
            row_step(largest + 1),
            Err(RosEncodeError::WindowTooLarge {
                cells: usize::try_from(largest + 1).expect("fits usize")
            })
        );
        assert_eq!(
            row_step(largest + 1)
                .expect_err("row_step overflow")
                .to_string(),
            format!(
                "too large for ROS message layout: {} grid cells or cloud points",
                largest + 1
            )
        );
        assert!(row_step(u32::MAX).is_err());
    }
}
