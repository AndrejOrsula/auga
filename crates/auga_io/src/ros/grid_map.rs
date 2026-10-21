//! # The four layers, cell by cell
//!
//! | Layer | `Observed` | `Stale` | `Unobserved` | not extracted |
//! |---|---|---|---|---|
//! | `elevation` | height, m | height, m | **NaN** | **NaN** |
//! | `variance` | σ², m² | σ², m² | **NaN** | **NaN** |
//! | `state` | `1.0` | `2.0` | `0.0` | `-1.0` |
//! | `age` | age, s | age, s | **NaN** | **NaN** |
//!
//! Three properties of that table are the whole point:
//!
//! 1. **Nothing without a measurement gets a number.** Not zero, not a
//!    neighbour's value, not an interpolation — NaN, in every float layer
//!    that could otherwise be mistaken for data.
//! 2. **`state` is total and always finite.** It is the layer that carries
//!    the meaning, so a consumer that reads only `state` is never left
//!    guessing what a NaN meant. `basic_layers = ["elevation"]` additionally
//!    makes `grid_map`'s own validity notion agree: a NaN-elevation cell is
//!    an invalid cell to any stock `grid_map` consumer.
//!
//! Another code, [`CellState::NotExtracted`] (`-1.0`), exists because a
//! rectangle and a sparse map disagree: a published window can contain
//! columns the `auga_fusion::dem::DemView` has never scanned.
//!
//! # Index convention
//!
//! `grid_map` stores a rectangle whose index `(0, 0)` is the **maximum-x,
//! maximum-y** corner: the row index grows as x *decreases*, the column
//! index grows as y *decreases*. `Float32MultiArray::data` is column-major
//! (`data[col * n_rows + row]`), with
//! `dim = [{"column_index", n_cols, n_rows·n_cols}, {"row_index", n_rows, n_rows}]`.
//! [`DemWindow::data_index`] is that rule, and its unit tests pin all four
//! corners by hand.
//!
//! This is the convention as documented by `grid_map`.
//!
//! The round-trip checks stock-consumer deserialization and NaN preservation. It does not validate index orientation against upstream `grid_map`; `DemWindow::data_index` unit tests are the only check of that convention.

use auga_core::{DemCell, DemColumn};

use super::RosEncodeError;
use super::msg::{
    Float32MultiArray, GridMap, GridMapInfo, Header, MultiArrayDimension, MultiArrayLayout, Point,
    Pose, Quaternion,
};

/// The `elevation` layer name.
pub const LAYER_ELEVATION: &str = "elevation";
/// The `variance` layer name.
pub const LAYER_VARIANCE: &str = "variance";
/// The `state` layer name — **mandatory**.
pub const LAYER_STATE: &str = "state";
/// The `age` layer name.
pub const LAYER_AGE: &str = "age";

/// Maximum bytes in the four dense `f32` GridMap layers.
pub const MAX_GRID_MAP_DATA_BYTES: usize = 16 * 1024 * 1024;

/// Largest dense grid accepted by the ROS GridMap encoder.
///
/// Four `f32` layers use 16 MiB at this limit; temporary cell placement adds
/// at most another 8 MiB on 64-bit targets. [`DemWindow::new`] checks this
/// aggregate cell-count cap when constructing the window, before any
/// input-sized allocation. ROS sink configuration validates its dimensions
/// separately; those per-dimension checks do not replace this aggregate cap.
pub const MAX_GRID_MAP_CELLS: usize = MAX_GRID_MAP_DATA_BYTES / (4 * std::mem::size_of::<f32>());

/// Exactly these, no more: a fifth
/// layer would be an `auga` extension a stock consumer has no contract for.
pub const LAYERS: [&str; 4] = [LAYER_ELEVATION, LAYER_VARIANCE, LAYER_STATE, LAYER_AGE];

/// What the mandatory `state` layer says about one cell.
///
/// The codes are finite floats, never NaN — `state` is the layer a consumer
/// falls back to when every other layer is NaN, so it must always decide.
///
/// ```
/// use auga_io::ros::CellState;
///
/// assert_eq!(CellState::Unobserved.code(), 0.0);
/// assert!(!CellState::Unobserved.is_measured());
/// assert!(CellState::Stale.is_measured());
/// assert_eq!(CellState::from_code(2.0), Some(CellState::Stale));
/// assert_eq!(CellState::from_code(f32::NAN), None);
/// assert_eq!(CellState::from_code(0.5), None);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CellState {
    /// The window covers this column but the view has never scanned it —
    /// there is not even an evaluated answer here. Code `-1.0`.
    NotExtracted,
    /// Evaluated, and there is no estimate
    /// ([`DemCell::Unobserved`]). Code `0.0`.
    Unobserved,
    /// A current measurement ([`DemCell::Observed`]). Code `1.0`.
    Observed,
    /// A past measurement, older than the producer's staleness threshold
    /// ([`DemCell::Stale`]). Code `2.0`.
    Stale,
}

impl CellState {
    /// The `state` layer code. Always finite.
    #[must_use]
    pub const fn code(self) -> f32 {
        match self {
            Self::NotExtracted => -1.0,
            Self::Unobserved => 0.0,
            Self::Observed => 1.0,
            Self::Stale => 2.0,
        }
    }

    /// The state a code denotes, or `None` for anything that is not one of
    /// the four codes (including NaN).
    #[must_use]
    pub fn from_code(code: f32) -> Option<Self> {
        [
            Self::NotExtracted,
            Self::Unobserved,
            Self::Observed,
            Self::Stale,
        ]
        .into_iter()
        // NaN compares unequal to every code, so it falls out as `None`
        // without a special case.
        .find(|state| code == state.code())
    }

    /// Whether this state carries a height in the `elevation` layer.
    /// `Stale` does (it is a real past measurement); the other two do not.
    #[must_use]
    pub const fn is_measured(self) -> bool {
        matches!(self, Self::Observed | Self::Stale)
    }

    /// The state of a supplied cell (`None` = the window covers the column
    /// but no cell was supplied for it).
    #[must_use]
    pub const fn of(cell: Option<&DemCell>) -> Self {
        match cell {
            None => Self::NotExtracted,
            Some(DemCell::Unobserved { .. }) => Self::Unobserved,
            Some(DemCell::Observed { .. }) => Self::Observed,
            Some(DemCell::Stale { .. }) => Self::Stale,
        }
    }
}

/// The rectangle of DEM columns one `GridMap` message publishes.
///
/// A DEM is sparse and a `grid_map` is a rectangle, so the caller states
/// which rectangle it is publishing. [`DemWindow::covering`] derives the
/// tight bounding rectangle of a patch when that is what is wanted.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DemWindow {
    min: DemColumn,
    size_x: usize,
    size_y: usize,
    resolution_m: f64,
}

impl DemWindow {
    /// A window of `size_x × size_y` columns whose minimum-(x, y) corner is
    /// `min`, on a lattice of `resolution_m` metre cells (the map's voxel
    /// size).
    ///
    /// # Errors
    ///
    /// [`RosEncodeError::InvalidWindow`] for a zero dimension or an extent
    /// that leaves the `i64` column lattice;
    /// [`RosEncodeError::InvalidResolution`] for a non-finite or
    /// non-positive resolution;
    /// [`RosEncodeError::WindowTooLarge`] when the cell count exceeds the
    /// practical dense-grid limit or what a `Float32MultiArray` layout can
    /// describe (`u32` sizes and strides).
    pub fn new(
        min: DemColumn,
        size_x: usize,
        size_y: usize,
        resolution_m: f64,
    ) -> Result<Self, RosEncodeError> {
        if !(resolution_m.is_finite() && resolution_m > 0.0) {
            return Err(RosEncodeError::InvalidResolution);
        }
        if size_x == 0 || size_y == 0 {
            return Err(RosEncodeError::InvalidWindow {
                what: "both dimensions must be > 0",
            });
        }
        let (Ok(sx), Ok(sy)) = (i64::try_from(size_x), i64::try_from(size_y)) else {
            return Err(RosEncodeError::InvalidWindow {
                what: "dimension does not fit i64",
            });
        };
        if min.x.checked_add(sx - 1).is_none() || min.y.checked_add(sy - 1).is_none() {
            return Err(RosEncodeError::InvalidWindow {
                what: "extent leaves the i64 column lattice",
            });
        }
        let cells = size_x
            .checked_mul(size_y)
            .ok_or(RosEncodeError::WindowTooLarge { cells: usize::MAX })?;
        let layer_bytes = cells.checked_mul(4 * std::mem::size_of::<f32>());
        if layer_bytes.is_none_or(|bytes| bytes > MAX_GRID_MAP_DATA_BYTES)
            || u32::try_from(cells).is_err()
        {
            return Err(RosEncodeError::WindowTooLarge { cells });
        }
        Ok(Self {
            min,
            size_x,
            size_y,
            resolution_m,
        })
    }

    /// The tight bounding rectangle of `cells`, or `None` when `cells` is
    /// empty (an empty DEM has no rectangle, and inventing one would be a
    /// fabricated extent).
    ///
    /// # Errors
    ///
    /// As [`DemWindow::new`].
    pub fn covering(
        cells: &[(DemColumn, DemCell)],
        resolution_m: f64,
    ) -> Result<Option<Self>, RosEncodeError> {
        let Some(((first, _), rest)) = cells.split_first() else {
            return Ok(None);
        };
        let (mut min_x, mut max_x, mut min_y, mut max_y) = (first.x, first.x, first.y, first.y);
        for (column, _) in rest {
            min_x = min_x.min(column.x);
            max_x = max_x.max(column.x);
            min_y = min_y.min(column.y);
            max_y = max_y.max(column.y);
        }
        let (Some(span_x), Some(span_y)) = (
            max_x.checked_sub(min_x).and_then(|d| d.checked_add(1)),
            max_y.checked_sub(min_y).and_then(|d| d.checked_add(1)),
        ) else {
            return Err(RosEncodeError::InvalidWindow {
                what: "column span overflows i64",
            });
        };
        let (Ok(sx), Ok(sy)) = (usize::try_from(span_x), usize::try_from(span_y)) else {
            return Err(RosEncodeError::InvalidWindow {
                what: "column span does not fit usize",
            });
        };
        Self::new(DemColumn::new(min_x, min_y), sx, sy, resolution_m).map(Some)
    }

    /// Minimum-(x, y) corner column.
    #[must_use]
    pub const fn min(&self) -> DemColumn {
        self.min
    }

    /// Number of columns along world x (`grid_map`'s row count).
    #[must_use]
    pub const fn size_x(&self) -> usize {
        self.size_x
    }

    /// Number of columns along world y (`grid_map`'s column count).
    #[must_use]
    pub const fn size_y(&self) -> usize {
        self.size_y
    }

    /// Cell edge length, metres.
    #[must_use]
    pub const fn resolution_m(&self) -> f64 {
        self.resolution_m
    }

    /// Number of cells in the rectangle.
    #[must_use]
    pub const fn cells(&self) -> usize {
        self.size_x * self.size_y
    }

    /// Whether the window covers `column`.
    #[must_use]
    pub fn contains(&self, column: DemColumn) -> bool {
        self.data_index(column).is_some()
    }

    /// The index of `column` in a layer's column-major `data` vector, or
    /// `None` when the window does not cover it.
    ///
    /// `grid_map` index `(0, 0)` is the maximum-x, maximum-y corner, so
    /// `row = max_x − x`, `col = max_y − y`, and the column-major offset is
    /// `col · n_rows + row` (module docs).
    #[must_use]
    pub fn data_index(&self, column: DemColumn) -> Option<usize> {
        let dx = column.x.checked_sub(self.min.x)?;
        let dy = column.y.checked_sub(self.min.y)?;
        let (Ok(dx), Ok(dy)) = (usize::try_from(dx), usize::try_from(dy)) else {
            return None;
        };
        if dx >= self.size_x || dy >= self.size_y {
            return None;
        }
        // row grows as x decreases; col grows as y decreases.
        let row = self.size_x - 1 - dx;
        let col = self.size_y - 1 - dy;
        Some(col * self.size_x + row)
    }

    /// World-space centre of the rectangle, metres — `grid_map`'s
    /// `info.pose.position`.
    #[must_use]
    pub fn centre_m(&self) -> (f64, f64) {
        #[allow(clippy::cast_precision_loss)]
        // lattice coordinates are far inside f64's exact range in any real map
        let (min_x, min_y) = (self.min.x as f64, self.min.y as f64);
        #[allow(clippy::cast_precision_loss)]
        let (sx, sy) = (self.size_x as f64, self.size_y as f64);
        (
            (min_x + sx / 2.0) * self.resolution_m,
            (min_y + sy / 2.0) * self.resolution_m,
        )
    }

    /// World-space centre of one column, metres:
    /// `((x + 0.5)·resolution, (y + 0.5)·resolution)`.
    #[must_use]
    pub fn column_centre_m(&self, column: DemColumn) -> (f64, f64) {
        #[allow(clippy::cast_precision_loss)]
        let (x, y) = (column.x as f64, column.y as f64);
        ((x + 0.5) * self.resolution_m, (y + 0.5) * self.resolution_m)
    }

    /// Places `cells` into a window-shaped vector, reporting how many input
    /// cells the window does not cover. Later duplicates of one column
    /// overwrite earlier ones, so the result is a function of the window and
    /// the last entry per column — never a double count.
    pub(super) fn place<'c>(
        &self,
        cells: &'c [(DemColumn, DemCell)],
    ) -> (Vec<Option<&'c DemCell>>, usize) {
        let mut placed: Vec<Option<&DemCell>> = vec![None; self.cells()];
        let mut outside = 0_usize;
        for (column, cell) in cells {
            match self.data_index(*column) {
                Some(index) => placed[index] = Some(cell),
                None => outside += 1,
            }
        }
        (placed, outside)
    }
}

/// What one window's worth of DEM actually contains, by state.
///
/// This is the instrument the "no positive terrain cells" claim is made
/// with: `measured() == Some(0)` says no cell in the published rectangle
/// carries a height. It counts the **grid**, not the input, so a duplicated
/// input column cannot inflate a count. `None` reports overflow for a
/// manually constructed census.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DemCensus {
    /// Cells in the window (`size_x · size_y`).
    pub cells: usize,
    /// Cells with a current measurement.
    pub observed: usize,
    /// Cells with a past measurement.
    pub stale: usize,
    /// Evaluated cells with no estimate.
    pub unobserved: usize,
    /// Cells the view never scanned.
    pub not_extracted: usize,
    /// Input cells the window does not cover (they contribute to no layer).
    pub outside_window: usize,
}

impl DemCensus {
    /// Cells carrying a height in the `elevation` layer — `observed +
    /// stale`. `None` means the count overflowed. Zero means the published
    /// rectangle asserts no terrain anywhere.
    #[must_use]
    pub const fn measured(&self) -> Option<usize> {
        self.observed.checked_add(self.stale)
    }
}

/// Counts what a window's worth of cells contains, by [`CellState`].
#[must_use]
pub fn census(window: &DemWindow, cells: &[(DemColumn, DemCell)]) -> DemCensus {
    let (placed, outside_window) = window.place(cells);
    let mut c = DemCensus {
        cells: window.cells(),
        outside_window,
        ..DemCensus::default()
    };
    for cell in &placed {
        match CellState::of(*cell) {
            CellState::NotExtracted => c.not_extracted += 1,
            CellState::Unobserved => c.unobserved += 1,
            CellState::Observed => c.observed += 1,
            CellState::Stale => c.stale += 1,
        }
    }
    c
}

/// Cells outside `window` are ignored; [`census`] reports how many, so a
/// caller can refuse a window that silently loses data.
///
/// # Errors
///
/// [`RosEncodeError::NonFiniteMeasurement`] when a cell reported as
/// measured carries a non-finite height or σ — the encoder refuses rather
/// than writing a NaN under a `state` code that says "measured".
/// [`RosEncodeError::WindowTooLarge`] when the layout's strides do not fit
/// `u32`.
/// [`RosEncodeError::InvalidWindow`] when the finite window inputs derive a
/// non-finite extent or pose.
pub fn grid_map(
    window: &DemWindow,
    cells: &[(DemColumn, DemCell)],
    header: Header,
) -> Result<GridMap, RosEncodeError> {
    #[allow(clippy::cast_precision_loss)]
    let (sx, sy) = (window.size_x as f64, window.size_y as f64);
    let (length_x, length_y) = (sx * window.resolution_m, sy * window.resolution_m);
    let (cx, cy) = window.centre_m();
    if ![length_x, length_y, cx, cy].into_iter().all(f64::is_finite) {
        return Err(RosEncodeError::InvalidWindow {
            what: "derived grid extent or pose is not finite",
        });
    }
    let (placed, _) = window.place(cells);

    let n = window.cells();
    let mut elevation = vec![f32::NAN; n];
    let mut variance = vec![f32::NAN; n];
    let mut state = vec![CellState::NotExtracted.code(); n];
    let mut age = vec![f32::NAN; n];

    for (index, cell) in placed.iter().enumerate() {
        let cell_state = CellState::of(*cell);
        state[index] = cell_state.code();
        // Only the measured arms have anything to read; `estimate()` IS the
        // pattern match, so there is no path that reads a height off
        // an unobserved cell.
        let (Some(cell), Some(estimate)) = (cell, cell.and_then(|c| c.estimate())) else {
            continue;
        };
        let column = column_of(window, index);
        let sigma = estimate.sigma.get();
        if !estimate.height.is_finite() {
            return Err(RosEncodeError::NonFiniteMeasurement {
                x: column.x,
                y: column.y,
                what: "height",
            });
        }
        let var = sigma * sigma;
        if !var.is_finite() {
            return Err(RosEncodeError::NonFiniteMeasurement {
                x: column.x,
                y: column.y,
                what: "variance",
            });
        }
        elevation[index] = estimate.height;
        variance[index] = var;
        #[allow(clippy::cast_possible_truncation)] // f32 layer precision by contract
        {
            age[index] = cell.age().map_or(f32::NAN, |a| a.as_secs_f64() as f32);
        }
    }

    let layout = layout_for(window)?;
    let data = [elevation, variance, state, age]
        .into_iter()
        .map(|data| Float32MultiArray {
            layout: layout.clone(),
            data,
        })
        .collect();

    Ok(GridMap {
        header,
        info: GridMapInfo {
            resolution: window.resolution_m,
            length_x,
            length_y,
            pose: Pose {
                position: Point {
                    x: cx,
                    y: cy,
                    z: 0.0,
                },
                orientation: Quaternion::identity(),
            },
        },
        layers: LAYERS.iter().map(|s| (*s).to_owned()).collect(),
        // A cell is valid to a stock `grid_map` consumer exactly when it has
        // a finite elevation — which is exactly when `state` says measured.
        basic_layers: vec![LAYER_ELEVATION.to_owned()],
        data,
        outer_start_index: 0,
        inner_start_index: 0,
    })
}

/// Inverse of [`DemWindow::data_index`] — used only to name a column in an
/// error, so a refusal says *which* cell was wrong.
fn column_of(window: &DemWindow, index: usize) -> DemColumn {
    let row = index % window.size_x;
    let col = index / window.size_x;
    DemColumn::new(
        window.min.x + (window.size_x - 1 - row) as i64,
        window.min.y + (window.size_y - 1 - col) as i64,
    )
}

/// The shared `MultiArrayLayout` of every layer (module docs).
fn layout_for(window: &DemWindow) -> Result<MultiArrayLayout, RosEncodeError> {
    let too_large = || RosEncodeError::WindowTooLarge {
        cells: window.cells(),
    };
    let n_rows = u32::try_from(window.size_x).map_err(|_| too_large())?;
    let n_cols = u32::try_from(window.size_y).map_err(|_| too_large())?;
    let total = u32::try_from(window.cells()).map_err(|_| too_large())?;
    Ok(MultiArrayLayout {
        dim: vec![
            MultiArrayDimension {
                label: "column_index".to_owned(),
                size: n_cols,
                stride: total,
            },
            MultiArrayDimension {
                label: "row_index".to_owned(),
                size: n_rows,
                stride: n_rows,
            },
        ],
        data_offset: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn window() -> DemWindow {
        // 3 columns along x, 2 along y, minimum corner (10, 20).
        DemWindow::new(DemColumn::new(10, 20), 3, 2, 0.05).expect("valid window")
    }

    #[test]
    fn index_pins_all_four_corners_by_hand() {
        let w = window();
        // n_rows = 3, n_cols = 2. row = max_x - x = 12 - x, col = 21 - y.
        // index = col * n_rows + row.
        assert_eq!(w.data_index(DemColumn::new(12, 21)), Some(0)); // row 0, col 0
        assert_eq!(w.data_index(DemColumn::new(10, 21)), Some(2)); // row 2, col 0
        assert_eq!(w.data_index(DemColumn::new(12, 20)), Some(3)); // row 0, col 1
        assert_eq!(w.data_index(DemColumn::new(10, 20)), Some(5)); // row 2, col 1
        // Distinctness over the whole rectangle.
        let mut seen: Vec<usize> = (10..=12)
            .flat_map(|x| (20..=21).map(move |y| DemColumn::new(x, y)))
            .map(|c| w.data_index(c).expect("covered"))
            .collect();
        seen.sort_unstable();
        assert_eq!(seen, (0..6).collect::<Vec<_>>());
    }

    #[test]
    fn index_refuses_columns_outside_the_window() {
        let w = window();
        for outside in [
            DemColumn::new(9, 20),
            DemColumn::new(13, 20),
            DemColumn::new(10, 19),
            DemColumn::new(10, 22),
            DemColumn::new(i64::MIN, 20),
        ] {
            assert_eq!(w.data_index(outside), None, "{outside:?} is outside");
            assert!(!w.contains(outside));
        }
    }

    #[test]
    fn column_of_inverts_data_index() {
        let w = window();
        for x in 10..=12 {
            for y in 20..=21 {
                let c = DemColumn::new(x, y);
                let i = w.data_index(c).expect("covered");
                assert_eq!(column_of(&w, i), c);
            }
        }
    }

    #[test]
    fn window_refuses_degenerate_parameters() {
        let m = DemColumn::new(0, 0);
        assert_eq!(
            DemWindow::new(m, 0, 1, 0.05),
            Err(RosEncodeError::InvalidWindow {
                what: "both dimensions must be > 0"
            })
        );
        assert_eq!(
            DemWindow::new(m, 1, 0, 0.05),
            Err(RosEncodeError::InvalidWindow {
                what: "both dimensions must be > 0"
            })
        );
        assert_eq!(
            DemWindow::new(m, 1, 1, 0.0),
            Err(RosEncodeError::InvalidResolution)
        );
        assert_eq!(
            DemWindow::new(m, 1, 1, f64::NAN),
            Err(RosEncodeError::InvalidResolution)
        );
        assert_eq!(
            DemWindow::new(DemColumn::new(i64::MAX, 0), 2, 1, 0.05),
            Err(RosEncodeError::InvalidWindow {
                what: "extent leaves the i64 column lattice"
            })
        );
    }

    #[test]
    fn window_refuses_practical_dense_grid_limit_before_allocation() {
        let cells = MAX_GRID_MAP_CELLS + 1;
        assert_eq!(
            DemWindow::new(DemColumn::new(0, 0), cells, 1, 0.05),
            Err(RosEncodeError::WindowTooLarge { cells })
        );
    }

    #[test]
    fn covering_is_none_for_an_empty_dem_and_tight_otherwise() {
        assert_eq!(DemWindow::covering(&[], 0.05), Ok(None));
        let cells = [
            (
                DemColumn::new(4, 7),
                DemCell::Unobserved {
                    reason: auga_core::UnobservedReason::NeverObserved,
                },
            ),
            (
                DemColumn::new(6, 9),
                DemCell::Unobserved {
                    reason: auga_core::UnobservedReason::NoCrossing,
                },
            ),
        ];
        let w = DemWindow::covering(&cells, 0.05)
            .expect("valid")
            .expect("non-empty");
        assert_eq!(
            (w.min(), w.size_x(), w.size_y()),
            (DemColumn::new(4, 7), 3, 3)
        );
    }

    #[test]
    fn state_codes_are_finite_and_distinct() {
        let codes: Vec<f32> = [
            CellState::NotExtracted,
            CellState::Unobserved,
            CellState::Observed,
            CellState::Stale,
        ]
        .iter()
        .map(|s| s.code())
        .collect();
        for (i, a) in codes.iter().enumerate() {
            assert!(a.is_finite(), "state code {a} must be finite");
            for b in &codes[i + 1..] {
                assert!((a - b).abs() > 0.0, "state codes must be distinct");
            }
        }
        assert_eq!(CellState::from_code(-1.0), Some(CellState::NotExtracted));
        assert_eq!(CellState::from_code(3.0), None);
    }

    /// The dense-grid limits are the documented 16 MiB across the four `f32`
    /// layers: 16 · 1024 · 1024 = 16,777,216 bytes, and at 4 layers × 4 bytes
    /// per cell that is 16,777,216 / 16 = 1,048,576 = 1024 × 1024 cells. The
    /// window constructor accepts exactly that many and refuses one more.
    #[test]
    fn dense_grid_limit_is_sixteen_mebibytes_of_four_f32_layers() {
        assert_eq!(MAX_GRID_MAP_DATA_BYTES, 16_777_216);
        assert_eq!(MAX_GRID_MAP_CELLS, 1_048_576);

        let at_limit =
            DemWindow::new(DemColumn::new(0, 0), 1024, 1024, 0.05).expect("exactly at the limit");
        assert_eq!(at_limit.cells(), 1_048_576);
        assert!(DemWindow::new(DemColumn::new(0, 0), 1_048_576, 1, 0.05).is_ok());
        assert_eq!(
            DemWindow::new(DemColumn::new(0, 0), 1_048_577, 1, 0.05),
            Err(RosEncodeError::WindowTooLarge { cells: 1_048_577 })
        );
        assert_eq!(
            DemWindow::new(DemColumn::new(0, 0), 1025, 1024, 0.05),
            Err(RosEncodeError::WindowTooLarge { cells: 1_049_600 })
        );
    }

    /// `contains` is true on every column of the window, not merely false
    /// off it.
    #[test]
    fn contains_is_true_on_every_covered_column() {
        let w = window();
        for x in 10..=12 {
            for y in 20..=21 {
                assert!(w.contains(DemColumn::new(x, y)), "({x}, {y}) is covered");
            }
        }
    }

    /// A census counts the input cells the window does not cover, and only
    /// the covered ones reach the grid. Expected counts by hand: the 3 × 2
    /// window holds one observed and one unobserved cell; three inputs lie
    /// outside it; the other four grid cells were never extracted.
    #[test]
    fn census_counts_cells_outside_the_window() {
        let observed = DemCell::Observed {
            estimate: auga_core::SurfaceEstimate {
                height: 0.25,
                sigma: auga_core::PositiveFinite::new(0.01_f32).expect("positive"),
                sources: auga_core::NonEmptySourceMask::new(0b1).expect("non-empty"),
            },
            age: auga_core::Duration::ZERO,
        };
        let unobserved = DemCell::Unobserved {
            reason: auga_core::UnobservedReason::NoCrossing,
        };
        let cells = [
            (DemColumn::new(10, 20), observed),
            (DemColumn::new(9, 20), observed),
            (DemColumn::new(12, 21), unobserved),
            (DemColumn::new(13, 21), unobserved),
            (DemColumn::new(11, 22), unobserved),
        ];
        assert_eq!(
            census(&window(), &cells),
            DemCensus {
                cells: 6,
                observed: 1,
                stale: 0,
                unobserved: 1,
                not_extracted: 4,
                outside_window: 3,
            }
        );
    }

    #[test]
    fn centre_is_the_rectangle_midpoint() {
        // min (10, 20), 3 x 2 cells of 0.05 m: x spans [0.50, 0.65],
        // y spans [1.00, 1.10]; centres 0.575 and 1.05.
        let w = window();
        let (cx, cy) = w.centre_m();
        assert!((cx - 0.575).abs() < 1e-12, "cx = {cx}");
        assert!((cy - 1.05).abs() < 1e-12, "cy = {cy}");
    }
}
